#!/usr/bin/env python3
"""zeiban の Python の実装。Rust の実行ファイル（rs/）と同じ入力・同じ応答を返す。

一式（zeiban.bin・zeiban.json）から、語の一致の索引・節のベクトル・木・税率・確度の係数を読む。
3 層のエンコーダは、transformers で読む（リリースの zeiban-encoder。ふつうの 3 層の ModernBERT。config.json・model.safetensors・tokenizer.json）。
エンコーダの重みは、一式と同じ値（int8 に丸めた値を fp32 で持ったもの）なので、答えは Rust の実行ファイルと同じになる。

使い方:
  echo '{"name": "Mens crew neck t-shirt"}' | python3 py/zeiban.py bundle zeiban-encoder

コードから:
  from zeiban import Zeiban
  z = Zeiban('bundle', 'zeiban-encoder')
  print(z.classify({'name': 'Mens crew neck t-shirt', 'material': '100% cotton, knitted'})['hsCode'])

要るもの: numpy・torch・transformers（tokenizers は transformers と一緒に入る）。
"""
import argparse
import json
import math
import sys
import unicodedata
from pathlib import Path

import numpy as np

D, NONE, LEVELS = 256, 0xFFFF, 5
QN = 30                                                # 質問を作る候補の葉の数（応答に出す上位 k 件とは別。rs/src/main.rs の QN と同じ）


def build(item):
    """入力の 1 件 → (モデルに渡す文, 語の一致に使う文)。text があればそのまま。無ければ name・material・categories・description から組み立てる。"""
    if isinstance(item.get('text'), str):
        return item['text'], item['lex'] if isinstance(item.get('lex'), str) else item['text']
    field = lambda k: (item[k].strip() or None) if isinstance(item.get(k), str) else None
    cats = item.get('categories')
    cats = (' '.join(x for x in cats if isinstance(x, str)) or None) if isinstance(cats, list) else field('categories')
    name = field('name')
    if not name:
        raise ValueError('text か name が要る')
    text, lex = f'title: {name}', name
    for k, x in (('material', field('material')), ('category', cats), ('description', field('description'))):
        if x:
            text += f' | {k}: {x}'
            lex += ' ' + x
    return text, lex


def lex_norm(text):
    """語の一致に使う文の前処理: NFKC → 小文字 → 空白を 1 つにそろえ、先頭に空白を足す。"""
    return ' ' + ' '.join(unicodedata.normalize('NFKC', text).lower().split())


def is_ja(lex, share):
    """切り替えの決まり: 空白でない字のうち、かな・漢字（ひらがな・カタカナ・半角カタカナ・漢字）が share 以上か。"""
    body = [c for c in lex if c not in ' \t\n\r\x0b\x0c\u3000']
    ja = sum('\u3040' <= c <= '\u30ff' or '\uff66' <= c <= '\uff9f' or '\u3400' <= c <= '\u4dbf' or '\u4e00' <= c <= '\u9fff' or '\uf900' <= c <= '\ufaff' for c in body)
    return len(body) > 0 and ja >= share * len(body)


def unpack4(b):
    """int4 の区画（1 バイトに 2 個。値 −7〜7 に 8 を足したもの。下の 4 ビットが先）[行, n ÷ 2] → int8 [行, n]"""
    out = np.empty((b.shape[0], b.shape[1] * 2), np.int8)
    out[:, 0::2], out[:, 1::2] = (b & 15).astype(np.int8) - 8, (b >> 4).astype(np.int8) - 8
    return out


def unpack4_lin(b):
    """線形の層の int4 の区画 [出力 ÷ 16, 入力, 8] → int8 [出力, 入力]"""
    n, i, _ = b.shape
    return np.ascontiguousarray(unpack4(np.asarray(b).reshape(-1, 8)).reshape(n, i, 16).transpose(0, 2, 1)).reshape(n * 16, i)


def unpack2_lin(b):
    """線形の層の 2-bit block16 区画 [出力 ÷ 16, 入力, 4] → int8 [-3, -1, 1, 3] [出力, 入力]"""
    b = np.asarray(b)
    n, i, _ = b.shape
    raw = b.reshape(-1, 4)
    cols = [((raw >> (2 * r)) & 3).astype(np.int8) * 2 - 3 for r in range(4)]
    u = np.stack(cols, axis=2).reshape(-1, 16)
    return np.ascontiguousarray(u.reshape(n, i, 16).transpose(0, 2, 1)).reshape(n * 16, i)


def unpack2_k128(b):
    """線形の層の 2-bit k128 区画 [出力, 入力 ÷ 128, 32] → int8 [-3, -1, 1, 3] [出力, 入力]"""
    b = np.asarray(b)
    out, blk, _ = b.shape
    parts = [((b >> (2 * s)) & 3).astype(np.int8) * 2 - 3 for s in range(4)]
    return np.concatenate(parts, axis=2).reshape(out, blk * 128)


def unpack4_k64(b):
    """線形の層の 4-bit k64 区画 [出力, 入力 ÷ 64, 32] → int8 [-7..7] [出力, 入力]"""
    b = np.asarray(b)
    out, blk, _ = b.shape
    lo = (b & 15).astype(np.int8) - 8
    hi = (b >> 4).astype(np.int8) - 8
    return np.concatenate((lo, hi), axis=2).reshape(out, blk * 64)


def g6_state(sec, enc_meta):
    """6 層 / 24 層混合 2/4-bit の読み手（enc.kind が g6 または g24m）: トークンの番号 → 状態 [768] を返す。"""
    import torch
    import torch.nn.functional as F
    H, HEADS = 512, 4
    layers = int(enc_meta['layers'])
    wlayout = enc_meta.get('weight_layout', 'block16')
    k128_all = (wlayout == 'k128_v1')
    hybrid = (wlayout == 'hybrid_k128_v1')
    layer_bits = enc_meta.get('layer_bits') or [int(enc_meta.get('bits', 4))] * layers
    full_attn = set(enc_meta.get('full_attn_layers') or ([layers - 1] if layers else []))

    def lin(k, bits=4, use_k128=False):
        raw = sec(k)
        if bits == 2:
            arr = unpack2_k128(raw) if use_k128 else unpack2_lin(raw)
        elif bits == 4:
            arr = unpack4_k64(raw) if use_k128 else unpack4_lin(raw)
        else:
            raise ValueError(f'非対応ビット幅: {bits}')
        return torch.from_numpy(arr.astype(np.float32) * sec(k + '.s')[:, None])

    vec = lambda k: torch.from_numpy(np.array(sec(k), np.float32))
    emb, emb_s = sec('g.emb'), sec('g.emb.s')
    W = {'ple': lin('g.ple', 4, k128_all), 'ple.norm': vec('g.ple.norm'), 'norm': vec('g.norm'), 'eproj': lin('g.eproj', 4, False)}
    for i in range(layers):
        b = int(layer_bits[i])
        uk = k128_all or (hybrid and b == 2)
        W.update({f'{i}.{k}': lin(f'g.l{i}.{k}', b, uk) for k in ('q', 'k', 'v', 'o', 'gate', 'up', 'down', 'pg', 'pp')})
        W.update({f'{i}.{k}': vec(f'g.l{i}.{k}') for k in ('n_in', 'n_q', 'n_k', 'n_att', 'n_pre', 'n_ff', 'n_ple', 'scalar')})
    rms = lambda x, w=None: (lambda y: y if w is None else y * w)(x * torch.pow(x.pow(2).mean(-1, keepdim=True) + 1e-6, -0.5))
    gelu = lambda x: F.gelu(x, approximate='tanh')

    def rot(x, n, dim, theta):
        f = torch.arange(n, dtype=torch.float32)[:, None] * (1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)))
        e = torch.cat((f, f), -1)
        return x * e.cos() + torch.cat((-x[..., dim // 2:], x[..., :dim // 2]), -1) * e.sin()

    def state(ids):
        with torch.no_grad():
            n = len(ids)
            x = torch.from_numpy(unpack4(emb[ids]).astype(np.float32) * emb_s[ids][:, None]) * (H ** 0.5)
            ple = rms(((x @ W['ple'].T) * H ** -0.5).view(n, layers, H), W['ple.norm'])
            for i in range(layers):
                hd, kv, theta = (512, 1, 1e6) if i in full_attn else (256, 2, 1e4)
                h = rms(x, W[f'{i}.n_in'])
                q = rot(rms((h @ W[f'{i}.q'].T).view(n, HEADS, hd).transpose(0, 1), W[f'{i}.n_q']), n, hd, theta)
                k = rot(rms((h @ W[f'{i}.k'].T).view(n, kv, hd).transpose(0, 1), W[f'{i}.n_k']), n, hd, theta).repeat_interleave(HEADS // kv, 0)
                v = rms((h @ W[f'{i}.v'].T).view(n, kv, hd).transpose(0, 1)).repeat_interleave(HEADS // kv, 0)
                a = (torch.softmax(q @ k.transpose(1, 2), -1) @ v).transpose(0, 1).reshape(n, HEADS * hd) @ W[f'{i}.o'].T
                x = x + rms(a, W[f'{i}.n_att'])
                h = rms(x, W[f'{i}.n_pre'])
                x = x + rms((gelu(h @ W[f'{i}.gate'].T) * (h @ W[f'{i}.up'].T)) @ W[f'{i}.down'].T, W[f'{i}.n_ff'])
                g = (gelu(x @ W[f'{i}.pg'].T) * ple[:, i]) @ W[f'{i}.pp'].T
                x = (x + rms(g, W[f'{i}.n_ple'])) * W[f'{i}.scalar']
            return (rms(x, W['norm']) @ W['eproj'].T).mean(0).numpy().astype(np.float64)
    return state


def entropy(probs):
    """自然対数エントロピー（Rust の entropy と同一計算）。"""
    return -sum(float(p) * math.log(float(p)) for p in probs if p > 1e-12)


def diff_labels(seqs):
    """共通する親階層を除いた差分ラベルを返す。"""
    if not seqs:
        return []
    if len(seqs) == 1:
        return [' > '.join(seqs[0])]
    min_l = min(len(s) for s in seqs)
    lcp = 0
    while lcp < min_l and len({s[lcp] for s in seqs}) == 1:
        lcp += 1
    return [' > '.join(s[lcp:]) if lcp < len(s) else (s[-1] if s else '') for s in seqs]


def join_nonempty(parts):
    """空でない文を ' > ' でつなぐ。全部空なら None（Rust の join_nonempty と同じ）。"""
    return ' > '.join(x for x in parts if x) or None


def ja_option_label(l2, l1):
    """6 桁の選択肢の日本語の名前: 号の文。空なら（6 桁に分かれていない項）項の文。どちらも空なら None。"""
    return l2 or l1 or None


def read_labels_ja(man, sec, n_nodes):
    """2・4・6 桁の節ごとの日本語の文（区画 label_ja。関税定率法の別表の文）。区画の無い一式では空の並び。"""
    if 'label_ja' not in man['sections']:
        return []
    lines = bytes(sec('label_ja')).decode('utf-8').split('\n')
    if len(lines) != sum(n_nodes[:3]):
        raise ValueError('日本語の文の数が 2・4・6 桁の節の数と合わない')
    return lines


def apply_leaf_attr_filters(score, leaf_attr, schema, temp, filters, attr_mode='wsoft'):
    """全葉の対数スコア配列へ wsoft/soft/hard 属性フィルタを適用する。"""
    if not filters or leaf_attr is None or len(leaf_attr) != len(score):
        return score
    alpha = float(schema.get('alpha', 0.35))
    pen = np.float32(temp * math.log(alpha)) if attr_mode == 'wsoft' and alpha > 0 else np.float32(0.0)
    out = score.copy()
    for a_idx, accepted in filters:
        d = schema['attrs'][a_idx]
        mask = (1 << int(d['bits'])) - 1
        vals = (leaf_attr >> int(d['shift'])) & mask
        alive = out > -np.inf
        exact = np.isin(vals, accepted)
        if attr_mode == 'hard':
            keep = exact
        else:
            unsp = vals == int(d['unspec'])
            keep = exact | unsp
        if not (alive & keep).any():
            continue
        out[alive & ~keep] = np.float32(-np.inf)
        if attr_mode != 'hard' and pen != 0.0:
            upd = alive & ~exact & (vals == int(d['unspec']))
            out[upd] = out[upd] + pen
    return out


def pick_best_ig(pool_idxs, pw, leaf_attr, schema, asked, attr_mode='wsoft'):
    """情報利得（IG）最大の属性を 1 つ選ぶ（最大 maxOptions 択・超過分はその他）。"""
    h_pool = entropy(pw)
    if h_pool <= 1e-6 or len(pool_idxs) <= 1 or leaf_attr is None:
        return None
    alpha = float(schema.get('alpha', 0.35))
    ig_min = float(schema.get('igMin', 0.10))
    max_opt = int(schema.get('maxOptions', 6))
    best = None
    for a_idx, d in enumerate(schema['attrs']):
        if a_idx in asked:
            continue
        n_vals = len(d['values'])
        vals = (leaf_attr[pool_idxs] >> int(d['shift'])) & ((1 << int(d['bits'])) - 1)
        by_val = [[] for _ in range(n_vals)]
        mass_by_val = [0.0] * n_vals
        for pos, (v, q) in enumerate(zip(vals, pw)):
            vi = int(v)
            if vi < n_vals:
                by_val[vi].append(pos)
                mass_by_val[vi] += float(q)
        unspec = int(d['unspec'])
        exp_vals = sorted([v for v in range(n_vals) if v != unspec and by_val[v]], key=lambda v: (-mass_by_val[v], v))
        if len(exp_vals) < 2:
            continue
        if len(exp_vals) > max_opt:
            split_at = max(max_opt - 1, 0)
            shown, other = exp_vals[:split_at], exp_vals[split_at:]
        else:
            shown, other = exp_vals, []
        unspec_pos = by_val[unspec]
        p_unspec = mass_by_val[unspec]
        exp_ent = p_unspec * h_pool

        def eval_group(v_list, m_v):
            if m_v <= 1e-12:
                return 0.0
            sub = [float(pw[pos]) for v in v_list for pos in by_val[v]]
            if attr_mode == 'soft':
                sub.extend(float(pw[pos]) for pos in unspec_pos)
            elif attr_mode == 'wsoft':
                sub.extend(float(pw[pos]) * alpha for pos in unspec_pos)
            s = sum(sub)
            if s <= 0.0:
                return 0.0
            return m_v * entropy([x / s for x in sub])

        for v in shown:
            exp_ent += eval_group([v], mass_by_val[v])
        if other:
            exp_ent += eval_group(other, sum(mass_by_val[v] for v in other))
        ig = h_pool - exp_ent
        if ig >= ig_min and (best is None or ig > best['ig']):
            best = {'attr_idx': a_idx, 'ig': float(ig), 'shown': shown, 'other': other, 'mass': mass_by_val}
    return best


class Zeiban:
    def __init__(self, bundle, encoder=None):
        """bundle: zeiban.bin と zeiban.json のあるフォルダ。encoder: transformers で読むエンコーダのフォルダ
        （日本語の入力を読む 2 つ目の層のある一式では、その中の ja/ に 2 つ目のエンコーダが要る）。"""
        import torch
        from tokenizers import Tokenizer
        bundle = Path(bundle)
        man = self.man = json.loads((bundle / 'zeiban.json').read_text(encoding='utf-8'))
        raw = np.memmap(bundle / man['file'], mode='r')
        if raw.size != man['bytes']:
            raise ValueError('一式の大きさが目録と合わない')

        def sec(name):
            s = man['sections'][name]
            return np.frombuffer(raw, s['dtype'], int(np.prod(s['shape'])), s['offset']).reshape(s['shape'])

        self.n_nodes = man['n_nodes']
        self.offs = np.concatenate([[0], np.cumsum(self.n_nodes)])
        g6 = man.get('enc') if (man.get('enc') or {}).get('kind') in ('g6', 'g24m') else None   # g6 / g24m の読み手の一式（読み手は 1 つ。エンコーダのフォルダは要らない）
        if not g6 and encoder is None:
            raise ValueError('この一式には、エンコーダのフォルダが要る')
        encoder = None if g6 else Path(encoder)
        # 節のベクトル: 番号のまま fp32 で持つ（約 39 MB）。node_s は、番号に掛けて長さ 1 のベクトルとの内積にする数
        self.node, self.node_s = (unpack4(sec('node4')).astype(np.float32), sec('node4.n')) if g6 else (sec('node').astype(np.float32), sec('node.s'))
        torch.set_num_threads(2)                                                      # 小さいモデルなので、スレッドを増やすと待ち合わせでかえって遅くなる

        def reader(pre, folder, calib, calib_prefix):
            """文を読む層ひとつ分: 問いの射影・目盛り・確度の係数と、エンコーダ（先頭トークンの状態を返す関数）。語の埋め込みと節のベクトルは、どの層でも同じ。"""
            from transformers import AutoModel
            w = sec(pre + 'q_proj')                                                   # [16 出力ごとのブロック, 入力, 16] → [出力, 入力]
            model = AutoModel.from_pretrained(folder).eval()

            def state(ids):
                """トークンの番号 → 先頭トークンの状態（最後の正規化のあと）[256]"""
                with torch.no_grad():
                    return model(input_ids=torch.tensor([ids])).last_hidden_state[0, 0].numpy().astype(np.float64)
            return {'q_w': w.transpose(0, 2, 1).reshape(-1, D).astype(np.float32) * sec(pre + 'q_proj.s')[:, None], 'q_b': sec(pre + 'q_proj.b'), 'scale': sec(pre + 'scale'), 'lam': sec(pre + 'lam'),
                    'state': state, 'calib': calib, 'calibPrefix': calib_prefix}

        if g6:
            self.base = {'q_w': unpack4_lin(sec('g.q_proj')).astype(np.float32) * sec('g.q_proj.s')[:, None], 'q_b': sec('g.q_proj.b'), 'scale': sec('g.scale'), 'lam': sec('g.lam'),
                         'state': g6_state(sec, g6), 'calib': man.get('calib'), 'calibPrefix': man.get('calibPrefix')}
            self.gtk, self.gid = Tokenizer.from_file(str(bundle / g6['tokenizer'])), sec('g.tok.id').astype(np.int64)      # 読み手の語の区切り（絞った語彙。番号はもとのまま）と、もとの番号 → 語の表の行
            self.gtk.no_padding()
            self.gtk.enable_truncation(max_length=man['q_len'])
        else:
            self.base = reader('', encoder, man.get('calib'), man.get('calibPrefix'))
        self.g6 = g6
        self.ja, self.ja_share = None, None                                           # 日本語の入力を読む 2 つ目の層（目録の route.ja。無い一式では、全部の入力をもとの層で読む）
        route = (man.get('route') or {}).get('ja')
        if route:
            if not (encoder / 'ja' / 'config.json').exists():
                raise ValueError(f'この一式には日本語用の 2 つ目の層がある。エンコーダのフォルダに ja/ が要る: {encoder / "ja"}')
            self.ja, self.ja_share = reader(route['prefix'], encoder / 'ja', route.get('calib'), route.get('calibPrefix')), route['share']
        self.leaf_path = sec('leaf_path').astype(np.int64)
        self.codes = np.array([bytes(r).decode('ascii') for r in sec('leaves')])
        self.labels = bytes(sec('label')).decode('utf-8').split('\n')
        self.labels_ja = read_labels_ja(man, sec, self.n_nodes)
        self.duty = [dict(zip(('general', 'special', 'other'), (line.split('\t') + ['', '', ''])[:3])) for line in bytes(sec('duty')).decode('utf-8').split('\n')]
        self.leaf_duty = sec('leaf_duty')
        # 数量の単位（関税表の「Unit of Quantity」の欄。公式の文字のまま）。単位の区画の無い一式では None
        self.units = [[u for u in line.split('\t') if u] for line in bytes(sec('units')).decode('utf-8').split('\n')] if 'units' in man['sections'] else None
        self.leaf_units = sec('leaf_units') if self.units is not None else None
        self.attr_schema = man.get('attrSchema')
        self.leaf_attr = sec('leaf_attr').astype(np.uint32) if 'leaf_attr' in man['sections'] else None
        if (self.leaf_attr is None) != (self.attr_schema is None):
            raise ValueError('leaf_attr 区画と attrSchema の片方だけが在る')
        if self.leaf_attr is not None and len(self.leaf_attr) != self.n_nodes[4]:
            raise ValueError('leaf_attr の数が葉の数と合わない')
        self.term = sec('tok.term')
        self.ptr, self.doc, self.dlen = sec('bmx.ptr').astype(np.int64), sec('bmx.doc').astype(np.int64), sec('bmx.len').astype(np.float64)
        self.tf = sec('bmx.tf').astype(np.float64)                                    # 回数。0 は bmx.big（位置, 回数）にある
        big = sec('bmx.big')
        self.tf[big[:, 0]] = big[:, 1]
        self.idf, self.ent = sec('bmx.idf'), sec('bmx.ent')
        self.avgdl, self.alpha, self.beta, self.norm1 = (float(x) for x in sec('bmx.const'))
        self.tk = Tokenizer.from_file(str(bundle / g6['bmx_tokenizer'] if g6 else encoder / 'tokenizer.json'))      # 語の一致（BMX）の語の区切り
        self.tk.no_padding()
        self.tk.no_truncation()

    def bmx_top(self, lex):
        """語の一致の点（BMX）の上位の葉 → (葉の番号, 点)。点の高い順、同じ点は番号の小さい順。"""
        terms = list(dict.fromkeys(int(t) for t in self.term[self.tk.encode(lex_norm(lex), add_special_tokens=False).ids] if t != NONE))
        if not terms:
            return np.zeros(0, np.int64), np.zeros(0, np.float32)
        ent = self.ent[terms]
        e = ent / ent.max() if ent.max() > 0 else np.zeros(len(terms))
        m, ebar, a = len(terms), e.mean(), self.alpha
        acc = np.zeros((3, self.n_nodes[4]))
        for w, ew in zip(terms, e):
            d, f = self.doc[self.ptr[w]:self.ptr[w + 1]], self.tf[self.ptr[w]:self.ptr[w + 1]]
            acc[0, d] += self.idf[w] * f * (a + 1) / (f + a * self.dlen[d] / self.avgdl + a * ebar)
            acc[1, d] += 1
            acc[2, d] += ew
        hit = np.flatnonzero(acc[1])
        s = acc[0, hit] + self.beta * acc[2, hit] * acc[1, hit] / m
        o = np.lexsort((hit, -s))[:self.man['k']]
        return hit[o], (s[o] / (m * self.norm1)).astype(np.float32)

    def predict(self, text, lex, k=5, prefix='', full=False, attr_filters=(), attr_mode='wsoft', skip=()):
        """→ 上位 k 件の (葉の番号, 葉の点, 読んだ層)。full なら、4 つ目に (葉の点の全部, prefix の中の葉の番号) を足す（質問の候補を、枝の中から取り直すのに使う）。葉の点 = 5 段の log softmax(scale × cos + λ × BMX) を、道筋に沿って足したもの。
        日本語の入力（is_ja）は、2 つ目の層のある一式では、その層で読む。"""
        r = self.ja if self.ja is not None and is_ja(lex, self.ja_share) else self.base
        if self.g6:                                                                   # 文の頭に決まった文を付け、前後に印を付けて、q_len までに切る。もとの番号 → 語の表の行
            raw = np.asarray(self.gtk.encode(self.g6['text_prefix'] + text).ids, np.int64)
            ids = np.searchsorted(self.gid, raw)
            assert (self.gid[ids] == raw).all()
        else:
            ids = [self.man['tok']['bos']] + self.tk.encode(text, add_special_tokens=False).ids[:self.man['q_len'] - 2] + [self.man['tok']['eos']]
        q = (r['q_w'].astype(np.float64) @ r['state'](ids) + r['q_b']).reshape(LEVELS, D)
        q = (q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)).astype(np.float32)
        leaf, val = self.bmx_top(lex)
        score = np.zeros(self.n_nodes[4], np.float32)
        for t in range(LEVELS):
            at, n = self.offs[t], self.n_nodes[t]
            bm = np.zeros(n, np.float32)
            np.maximum.at(bm, self.leaf_path[leaf, t], val)                           # 節の BMX の点は、その下の葉の点の最大
            s = (r['scale'][t] * ((self.node[at:at + n] @ q[t]) * self.node_s[at:at + n]) + r['lam'][t] * bm).astype(np.float64)
            score += (s - (s.max() + math.log(np.exp(s - s.max()).sum()))).astype(np.float32)[self.leaf_path[:, t]]
        if prefix:
            score[~np.char.startswith(self.codes, prefix)] = np.float32(-np.inf)
        for c in skip:                                                                # skip の頭の桁の葉は、候補から外す（呼び手が「どれでもない」と答えた分）
            score[np.char.startswith(self.codes, c)] = np.float32(-np.inf)
        if attr_filters and self.attr_schema is not None:
            score = apply_leaf_attr_filters(score, self.leaf_attr, self.attr_schema, self.man['temp'], attr_filters, attr_mode)
        idx = np.flatnonzero(score > -np.inf) if (prefix or attr_filters or skip) else np.arange(self.n_nodes[4])
        top = idx[np.lexsort((idx, -score[idx]))[:k]]
        return (top, score[top], r, (score, idx)) if full else (top, score[top], r)

    def respond(self, top, score, fixed=0, reader=None, wide=None, full=None, confirm=False, guided=None, attr_mode='wsoft', asked_attrs=(), cpool=None, skip=()):
        """上位の候補 → 応答。fixed は、呼び手がもう答えた段の数（prefix の桁 ÷ 2）。reader は predict の返す「読んだ層」（確度の係数を持つ。無ければ、もとの層）。
        wide は、質問を作る広い候補の (葉の番号, 葉の点)（top を頭に含む、点の高い順の QN 葉。無ければ top と同じ）。full は predict の返す (葉の点の全部, prefix の中の葉の番号)。"""
        reader = reader or self.base
        man, lp = self.man, self.leaf_path
        label = lambda leaf, t: self.labels[self.offs[t] + lp[leaf, t]]
        desc = lambda leaf: ' > '.join(x for x in (label(leaf, t) for t in range(LEVELS)) if x)
        label_ja = lambda leaf, t: self.labels_ja[self.offs[t] + lp[leaf, t]] if self.labels_ja and t < 3 else ''     # 8・10 桁の段には日本語が無い
        desc_ja = lambda leaf: join_nonempty([label_ja(leaf, t) for t in range(3)])
        with_ja = lambda d, **kv: {**d, **{k: v for k, v in kv.items() if v}}         # 日本語の欄は、文があるときだけ足す
        duty = lambda leaf: self.duty[self.leaf_duty[leaf]]
        units = lambda leaf: {} if self.units is None else {'units': list(self.units[self.leaf_units[leaf]])}
        code = lambda leaf: str(self.codes[leaf])
        out = {'codes': [code(i) for i in top], 'scores': [float(x) for x in score], 'htsRelease': man['htsRelease']}
        if not len(top):
            return out
        first, best = int(top[0]), float(score[0])
        p = np.exp((score.astype(np.float64) - best) / man['temp'])
        p /= p.sum()
        conf = None
        if reader['calib']:                                                           # 段 t の確度 = σ(a + b·logit(m) + c·1 位の点 + d·答えた段の数)。m は、候補の確率のうち 1 位と同じ節の分
            # 目録に calib2 があれば、最初の応答（prefix なし・もとの層）はそちらを使う: 広い候補（cpool = 点の高い順の pool 葉）で数えた m2 の項 e·logit(m2) が足される
            c2 = man.get('calib2') if (not fixed and reader is self.base and cpool is not None and len(cpool[0])) else None
            c, conf = (c2['coef'] if c2 else reader['calibPrefix' if fixed else 'calib']), [0.0] * LEVELS
            lg = lambda m: (lambda m: math.log(m) - math.log1p(-m))(min(max(float(m), 1e-3), 1 - 1e-3))
            if c2:
                ct, pc = np.asarray(cpool[0]), np.exp((np.asarray(cpool[1], np.float64) - best) / man['temp'])
                pc /= pc.sum()
            for t in reversed(range(LEVELS)):
                z = c[t][0] + c[t][1] * lg(p[lp[top, t] == lp[first, t]].sum()) + c[t][2] * best + c[t][3] * fixed
                if c2:
                    z += c[t][4] * lg(pc[lp[ct, t] == lp[first, t]].sum())
                x = 1 / (1 + math.exp(-z))
                conf[t] = x if t == LEVELS - 1 else max(x, conf[t + 1])               # 上の桁の確度は、下の桁より低くしない
            conf[:fixed] = [1.0] * fixed
        out.update({'hsCode': with_ja({'code': code(first), 'description': desc(first)}, descriptionJa=desc_ja(first)), 'sixDigit': code(first)[:6], 'confidenceScore': conf[4] if conf else float(p[0])})
        if conf:
            out['sixDigitConfidence'] = conf[2]
        out['dutyRate'] = duty(first)
        out.update(units(first))
        out['alternates'] = [with_ja({'code': code(i), 'description': desc(i), 'probabilityMass': float(q), 'dutyRate': duty(i), **units(i)}, descriptionJa=desc_ja(i)) for i, q in zip(top[1:], p[1:])]
        out['questions'] = []
        if guided is None:
            guided = self.attr_schema is not None
        if guided and self.attr_schema is not None:
            schema = self.attr_schema
            wt, ws = (np.asarray(wide[0]), np.asarray(wide[1])) if wide is not None else (np.asarray(top), np.asarray(score))
            pool_n = min(len(wt), int(schema.get('poolSize', 50)))
            wt, ws = wt[:pool_n], ws[:pool_n]
            pw = np.exp((ws.astype(np.float64) - best) / man['temp'])
            pw /= pw.sum()

            emitted = False
            if fixed == 0 and not asked_attrs and not skip and len(wt) > 1:           # skip つき（「どれでもない」のあと）は、属性の質問を挟まない
                best_attr = pick_best_ig(wt, pw, self.leaf_attr, schema, asked_attrs, attr_mode)
                if best_attr is not None:
                    d = schema['attrs'][best_attr['attr_idx']]
                    options = []
                    for vid in best_attr['shown']:
                        v = d['values'][vid]
                        options.append({'value': v['id'], 'label': v['label'], 'labelJa': v['labelJa'], 'probabilityMass': float(best_attr['mass'][vid])})
                    if best_attr['other']:
                        options.append({
                            'value': [d['values'][vid]['id'] for vid in best_attr['other']],
                            'isOther': True,
                            'label': 'Other',
                            'labelJa': 'その他',
                            'probabilityMass': float(sum(best_attr['mass'][vid] for vid in best_attr['other'])),
                        })
                    c = conf[4] if conf else float(pw[0])
                    out['questions'].append({
                        'kind': 'attribute',
                        'attr': d['name'],
                        'prompt': d['prompt'],
                        'promptJa': d['promptJa'],
                        'informationGain': best_attr['ig'],
                        'ask': c < man['tau'],
                        'confidence': c,
                        'options': options,
                    })
                    emitted = True

            shortlist = int(schema.get('shortlist', 5))
            if not emitted and fixed < 3:
                reps, by6, more = [], {}, False                                       # more: 候補に、5 択に入りきらない 6 桁が残っているか
                for i, q in zip(wt, pw):
                    c6 = code(int(i))[:6]
                    if c6 in by6:
                        by6[c6][2] += float(q)
                    elif len(reps) < shortlist:
                        rec = [c6, int(i), float(q)]
                        by6[c6] = rec
                        reps.append(rec)
                    else:
                        more = True
                if len(reps) > 1:
                    seqs = [[x for x in (label(lf, t) for t in range(3)) if x] for _, lf, _ in reps]
                    diffs = diff_labels(seqs)
                    seqs_ja = [[x for x in (label_ja(lf, t) for t in range(3)) if x] for _, lf, _ in reps]
                    diffs_ja = diff_labels(seqs_ja)
                    c = conf[2] if conf else reps[0][2]
                    ask = (conf[2] < man['tau'] or conf[4] < man['tau']) if conf else (reps[0][2] < man['tau'])
                    out['questions'].append({
                        'kind': 'heading6',
                        'digits': 6,
                        'prompt': 'Which 6-digit product category best matches?',
                        'promptJa': '最も近い製品区分（6桁）はどれですか？',
                        'ask': ask,
                        'confidence': c,
                        'options': [with_ja({'prefix': c6, 'label': label(lf, 2), 'diffLabel': diff, 'code': code(lf), 'probabilityMass': q, 'dutyRate': duty(lf)},
                                            labelJa=ja_option_label(label_ja(lf, 2), label_ja(lf, 1)), diffLabelJa=dja if sja else None)
                                    for (c6, lf, q), diff, sja, dja in zip(reps, diffs, seqs_ja, diffs_ja)],
                    })
                    if more:                                                          # 5 択のどれでもないとき用: この skip を付けて呼び直すと、次の候補が出る
                        out['questions'][-1]['noneOfThese'] = {'label': 'None of these', 'labelJa': 'どれでもない', 'skip': list(skip) + [r[0] for r in reps]}
                    emitted = True

            if not emitted and fixed < 5:
                leaves5 = wt[:shortlist]
                if len(leaves5) > 1:
                    seqs = [[x for x in (label(int(lf), t) for t in range(LEVELS)) if x] for lf in leaves5]
                    diffs = diff_labels(seqs)
                    c = conf[4] if conf else float(pw[0])
                    out['questions'].append({
                        'kind': 'leaf10',
                        'digits': 10,
                        'prompt': 'Which specific 10-digit item description matches?',
                        'promptJa': '最も近い詳細な品目（10桁）はどれですか？',
                        'ask': c < man['tau'],
                        'confidence': c,
                        'options': [{'prefix': code(int(lf)), 'label': label(int(lf), 4), 'diffLabel': diff, 'code': code(int(lf)), 'probabilityMass': float(q), 'dutyRate': duty(int(lf))}
                                    for lf, q, diff in zip(leaves5, pw, diffs)],
                    })

            if reader is self.ja:
                out['reader'] = 'ja'
            return out

        # 質問: 確度が tau より低い最初の段 t0 を聞く（自信のある段は飛ばす）。候補は、1 位と t0 の上まで同じ葉のうち、点の高い QN 葉。その候補の頭の桁が分かれる最初の段が質問になる。
        # どの段も確度が tau 以上のとき（と、合わせ込みの無い一式）は、広い候補（上位 QN 葉）が分かれる最初の段。確率は、候補の中での割合
        wtop, wscore = wide if wide is not None else (top, score)
        split = lambda pool, start: next((t for t in range(start, LEVELS) if (lp[pool, t] != lp[first, t]).any()), None)
        t, t0 = None, next((t for t in range(fixed, LEVELS) if conf[t] < man['tau']), None) if conf and not confirm else None      # confirm: 自信のある段も飛ばさず、上の段から順に聞く
        if t0 is not None:
            wt, ws = np.asarray(wtop), np.asarray(wscore)
            if t0 and full is not None:                                               # 1 位と t0 の上まで同じ葉から、点の高い QN 葉を取り直す
                ix = full[1][lp[full[1], t0 - 1] == lp[first, t0 - 1]]
                pool = ix[np.lexsort((ix, -full[0][ix]))[:QN]]
                psc = full[0][pool]
            else:                                                                     # t0 が一番上の段か、葉の点の全部が無い: 広い候補のうち、枝の中のもの
                keep = lp[wt, t0 - 1] == lp[first, t0 - 1] if t0 else np.ones(len(wt), bool)
                pool, psc = wt[keep], ws[keep]
            t = split(pool, t0)
            if t is not None:
                wtop, wscore = pool, psc
        if t is None:
            t = split(wtop, 0)
        pw = np.exp((np.asarray(wscore, np.float64) - best) / man['temp'])
        pw /= pw.sum()
        if t is not None:
            opts = {}
            for i, q in zip(wtop, pw):
                o = opts.setdefault(int(lp[i, t]), [int(i), 0.0])
                o[1] += float(q)
            c = conf[t] if conf else next(iter(opts.values()))[1]
            out['questions'].append({'digits': 2 * t + 2, 'ask': c < man['tau'], 'confidence': c, 'options': [
                with_ja({'prefix': code(i)[:2 * t + 2], 'label': label(i, t), 'code': code(i), 'probabilityMass': q, 'dutyRate': duty(i)},
                        labelJa=ja_option_label(label_ja(i, t), label_ja(i, 1) if t == 2 else '')) for i, q in opts.values()]})
        if reader is self.ja:
            out['reader'] = 'ja'                                                      # 2 つ目の層（日本語）で読んだ印。もとの層で読んだ応答には付けない
        return out

    def classify(self, item, k=5):
        """入力の 1 件（name・material・categories・description・prefix・skip・attrs・questionMode・attrMode）→ 応答。"""
        if not isinstance(item, dict):
            raise ValueError('text か name が要る')
        prefix = '' if item.get('prefix') is None else item['prefix']
        if not (isinstance(prefix, str) and (prefix == '' or prefix.isascii() and prefix.isdigit() and len(prefix) in (2, 4, 6, 8, 10))):
            raise ValueError('prefix は 2・4・6・8・10 桁の数字')
        skip = [] if item.get('skip') is None else item['skip']
        if not (isinstance(skip, list) and all(isinstance(c, str) and c.isascii() and c.isdigit() and len(c) in (2, 4, 6, 8, 10) for c in skip)):
            raise ValueError('skip は 2・4・6・8・10 桁の数字の並び')
        attr_mode = item.get('attrMode')
        if attr_mode is None:
            attr_mode = 'wsoft'
        elif attr_mode not in ('wsoft', 'soft', 'hard'):
            raise ValueError(f'不明な attrMode: {attr_mode}')
        q_mode = item.get('questionMode')
        if q_mode is None or q_mode == 'guided':
            guided = self.attr_schema is not None
        elif q_mode == 'prefix':
            guided = False
        else:
            raise ValueError(f'不明な questionMode: {q_mode}')

        asked_attrs, attr_filters = [], []
        av = item.get('attrs')
        if av is not None:
            if not isinstance(av, dict):
                raise ValueError('attrs は JSON オブジェクトである必要がある')
            if av:
                if self.attr_schema is None:
                    raise ValueError('この一式には属性表がない')
                by_name = {d['name']: (i, d) for i, d in enumerate(self.attr_schema['attrs'])}
                for ak, val in av.items():
                    if ak not in by_name:
                        raise ValueError(f'不明な属性: {ak}')
                    a_idx, d = by_name[ak]
                    asked_attrs.append(a_idx)
                    id2vid = {u['id']: idx for idx, u in enumerate(d['values'])}
                    unspec = int(d['unspec'])
                    if val is None:
                        continue
                    if isinstance(val, str):
                        if val and val != 'skip':
                            if val not in id2vid:
                                raise ValueError(f'不明な属性値: {ak}={val}')
                            if id2vid[val] != unspec:
                                attr_filters.append((a_idx, [id2vid[val]]))
                    elif isinstance(val, list):
                        vids = []
                        for s in val:
                            if not isinstance(s, str):
                                raise ValueError(f'attrs の値が不正: {ak}')
                            if not s or s == 'skip':
                                continue
                            if s not in id2vid:
                                raise ValueError(f'不明な属性値: {ak}={s}')
                            vid = id2vid[s]
                            if vid != unspec and vid not in vids:
                                vids.append(vid)
                        if vids:
                            attr_filters.append((a_idx, vids))
                    else:
                        raise ValueError(f'attrs の値が不正: {ak}')
                attr_filters.sort(key=lambda x: x[0])

        text, lex = build(item)
        pool_size = max(QN, int(self.attr_schema.get('poolSize', 50))) if (guided and self.attr_schema is not None) else QN
        cal = int((self.man.get('calib2') or {}).get('pool', 0)) if not prefix else 0   # 確度の式が広い候補を使う一式では、その数まで取る
        top, score, reader, full = self.predict(text, lex, max(k, pool_size, cal), prefix, full=True, attr_filters=attr_filters, attr_mode=attr_mode, skip=skip)
        wn = max(k, pool_size)                                                        # 質問を作る広い候補の件数は、calib2 の無い一式と同じ
        return self.respond(top[:k], score[:k], len(prefix) // 2, reader, (top[:wn], score[:wn]), full, item.get('confirm') is True, guided=guided, attr_mode=attr_mode, asked_attrs=asked_attrs,
                            cpool=(top[:cal], score[:cal]), skip=skip)


def demo():
    assert build({'name': ' cotton t-shirt ', 'material': 'cotton', 'categories': ['apparel', 'tops']}) == ('title: cotton t-shirt | material: cotton | category: apparel tops', 'cotton t-shirt cotton apparel tops')
    assert build({'text': 'title: a', 'lex': 'a'}) == ('title: a', 'a') and build({'text': 'x'}) == ('x', 'x')
    assert lex_norm('Ｃｏｔｔｏｎ\tＴシャツ  100％') == ' cotton tシャツ 100%' and lex_norm('') == ' '
    assert is_ja('綿のTシャツ', 0.1) and is_ja('調製食料品', 0.1) and not is_ja('Cotton T-shirt', 0.1) and not is_ja('LED lamp for car 新品 12V 6000K waterproof bulb', 0.1) and not is_ja(' \u3000', 0.1)
    # 2-bit k128 / 4-bit k64 / 2-bit block16 パック展開整合
    rng = np.random.default_rng(0)
    c2k = rng.choice(np.array([-3, -1, 1, 3], dtype=np.int8), size=(16, 256))
    u2k = ((c2k.reshape(16, 2, 4, 32) + 3) >> 1).astype(np.uint8)
    p2k = u2k[:, :, 0] | (u2k[:, :, 1] << 2) | (u2k[:, :, 2] << 4) | (u2k[:, :, 3] << 6)
    assert np.array_equal(unpack2_k128(p2k), c2k)
    c4k = rng.integers(-7, 8, (16, 128), dtype=np.int8)
    u4k = (c4k.reshape(16, 2, 2, 32) + 8).astype(np.uint8)
    p4k = u4k[:, :, 0] | (u4k[:, :, 1] << 4)
    assert np.array_equal(unpack4_k64(p4k), c4k)
    c2b = rng.choice(np.array([-3, -1, 1, 3], dtype=np.int8), size=(32, 12))
    u2b = ((c2b.reshape(2, 16, 12).transpose(0, 2, 1) + 3) >> 1).astype(np.uint8)
    p2b = np.stack([u2b[:, :, 4 * s] | (u2b[:, :, 4 * s + 1] << 2) | (u2b[:, :, 4 * s + 2] << 4) | (u2b[:, :, 4 * s + 3] << 6) for s in range(4)], axis=2)
    assert np.array_equal(unpack2_lin(p2b), c2b)
    # 属性質問エンジン・差分ラベル・wsoft 全葉フィルタの整合
    assert diff_labels([['Ch1', 'Sub', 'Cotton'], ['Ch1', 'Sub', 'Polyester']]) == ['Cotton', 'Polyester']
    assert diff_labels([['Ch1', 'Sub'], ['Ch1', 'Sub']]) == ['Sub', 'Sub']
    assert abs(entropy([0.5, 0.5]) - math.log(2.0)) < 1e-12
    # 日本語の品名（6 桁まで）: Rust と同じ決まり
    assert join_nonempty(['類', '', '号']) == '類 > 号' and join_nonempty(['', '', '']) is None
    assert ja_option_label('絵画', '印刷物') == '絵画' and ja_option_label('', '人髪') == '人髪' and ja_option_label('', '') is None
    assert read_labels_ja({'sections': {}}, None, [1, 1, 1, 2, 3]) == []                        # 区画の無い一式では空
    ja_sec = lambda k: np.frombuffer('類\n項\n'.encode('utf-8'), np.uint8)
    assert read_labels_ja({'sections': {'label_ja': {}}}, ja_sec, [1, 1, 1, 2, 3]) == ['類', '項', '']
    try:
        read_labels_ja({'sections': {'label_ja': {}}}, ja_sec, [1, 2, 1, 2, 3])
        raise SystemExit('日本語の文の数の違いを見逃した')
    except ValueError:
        pass
    demo_schema = {
        'alpha': 0.35, 'igMin': 0.10, 'maxOptions': 6, 'shortlist': 5, 'poolSize': 50,
        'attrs': [
            {'name': 'material', 'shift': 0, 'bits': 4, 'unspec': 8, 'prompt': 'mat', 'promptJa': 'mat',
             'values': [{'id': f'm{i}', 'label': f'm{i}', 'labelJa': f'm{i}'} for i in range(8)] + [{'id': 'unspecified', 'label': 'u', 'labelJa': 'u'}]},
            {'name': 'role', 'shift': 4, 'bits': 2, 'unspec': 2, 'prompt': 'role', 'promptJa': 'role',
             'values': [{'id': 'complete', 'label': 'c', 'labelJa': 'c'}, {'id': 'parts', 'label': 'p', 'labelJa': 'p'}, {'id': 'unspecified', 'label': 'u', 'labelJa': 'u'}]},
        ],
    }
    la = np.array([0, 1, 8 | (1 << 4), 2 | (1 << 4)], np.uint32)
    sc0 = np.array([0.0, -1.0, -0.5, -2.0], np.float32)
    fw = apply_leaf_attr_filters(sc0, la, demo_schema, 2.0, [(0, [0])], 'wsoft')
    assert abs(float(fw[0]) - 0.0) < 1e-6 and fw[1] == -np.inf and abs(float(fw[2]) - (-0.5 + 2.0 * math.log(0.35))) < 1e-5
    fh = apply_leaf_attr_filters(sc0, la, demo_schema, 2.0, [(0, [5])], 'hard')
    assert np.isfinite(fh).all()
    la8 = np.arange(8, dtype=np.uint32)
    pool8 = np.arange(8, dtype=np.int64)
    w8 = np.exp(-(np.arange(8, dtype=np.float64) * 0.2) / 2.0)
    bi = pick_best_ig(pool8, w8 / w8.sum(), la8, demo_schema, [], 'wsoft')
    assert bi is not None and bi['attr_idx'] == 0 and len(bi['shown']) == 5 and len(bi['other']) == 3
    print('demo ok')


def main():
    ap = argparse.ArgumentParser(description='zeiban: 商品の文から米国 HTS の 10 桁を出す（標準入力に 1 行 1 件の JSON）')
    ap.add_argument('bundle', help='zeiban.bin と zeiban.json のあるフォルダ。demo と書くと自己確認だけ')
    ap.add_argument('encoder', nargs='?', help='transformers で読むエンコーダのフォルダ（リリースの zeiban-encoder。先頭 6 層の読み手の一式では要らない）')
    ap.add_argument('-k', type=int, default=5, help='上位の件数')
    a = ap.parse_args()
    if a.bundle == 'demo':
        return demo()
    z = Zeiban(a.bundle, a.encoder)
    for line in sys.stdin:
        if line.strip():
            try:                                            # 不正な行で止まらない: その行の代わりに {"error": 理由} を返して、次の行へ
                o = z.classify(json.loads(line), a.k)
            except Exception as e:
                o = {'error': str(e) or type(e).__name__}
            print(json.dumps(o, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
