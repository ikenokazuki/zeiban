#!/usr/bin/env python3
"""zeiban の Python の実装。Rust の実行ファイル（rs/）と同じ入力・同じ応答を返す（点は、Rust の FP32 の計算と小数の下の桁で違うことがある）。

一式は 2 つの形を読む:
  分けた形（v0.8.0 から）: コア（zeiban.bin・zeiban.json。6 桁まで）と、国の小包（tariff-<国>.json・.bin。8・10 桁）。
    小包は、コアのフォルダと環境変数 ZEIBAN_TARIFFS（OS のパスの並び）から探す。要求の "tariff" で国を選ぶ（"us"・"eu"、または並び）。
    tariff が無い要求は、小包が 1 つならそれ、無ければ 6 桁だけの答え、2 つ以上ならエラー。
  前の 1 つの一式（v0.7.0 まで）: そのまま読む（小包は探さない。答えは前の版と同じ）。
読み手は一式の中にある（24 層・6 層の読み手）。3 層の読み手の古い一式（v0.2.x）だけ、エンコーダのフォルダ（transformers で読む zeiban-encoder）が要る。

使い方:
  echo '{"name": "Mens crew neck t-shirt", "tariff": "us"}' | python3 py/zeiban.py <一式のフォルダ>

コードから:
  from zeiban import Zeiban
  z = Zeiban('bundle')
  print(z.classify({'name': 'Mens crew neck t-shirt', 'material': '100% cotton, knitted', 'tariff': 'us'})['hsCode'])

要るもの: numpy・torch・tokenizers（3 層の読み手の古い一式では transformers も）。
"""
import argparse
import json
import math
import os
import re
import struct
import sys
import unicodedata
import zlib
from pathlib import Path

import numpy as np

D, NONE, LEVELS = 256, 0xFFFF, 5
QN = 30                                                # 質問を作る候補の葉の数（応答に出す上位 k 件とは別。rs/src/main.rs の QN と同じ）


def build(item):
    """入力の 1 件 → (モデルに渡す文, 語の一致に使う文)。text があればそのまま。無ければ name・material・categories・description から組み立てる。"""
    if item.get('imageBase64') is not None:
        raise ValueError('写真（imageBase64）は、この Python の実装では使えない（実行ファイルだけ）')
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


def plain(text):
    """読み手に渡す前の直し（rs/src/tok.rs の widen・calm と同じ）。半角カナの続きは全角に。全部大文字の文は小文字に（大文字・小文字の別がある字が 4 つ以上で、その 8 割以上が大文字の文だけ。別の無い字〔日本語など〕があれば、そのまま）。"""
    text = re.sub('[\uff61-\uff9f]+', lambda m: unicodedata.normalize('NFKC', m[0]), text)
    a = [c for p in text.split(' | ') for c in re.sub('^(title|material|category|description): ', '', p) if c.isalpha()]
    return text.lower() if len(a) >= 4 and sum(map(str.isupper, a)) * 5 >= len(a) * 4 and all(c.isupper() or c.islower() for c in a) else text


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


def rank_single_h6(wt, pw, code6_fn, shortlist):
    """単国 Stage 2 の 6 桁候補を合計確率質量降順（同率は 6 桁昇順）で並べ替え、1 位の 6 桁を shortlist 内に保護する。"""
    reps, by6 = [], {}
    for i, q in zip(wt, pw):
        lf = int(i)
        c6 = code6_fn(lf)
        if c6 in by6:
            by6[c6][2] += float(q)
        else:
            rec = [c6, lf, float(q)]
            by6[c6] = rec
            reps.append(rec)
    more = len(reps) > shortlist
    if len(reps) <= 1 or shortlist <= 0:
        return [], more
    top1_c6 = reps[0][0]
    reps.sort(key=lambda r: (-r[2], r[0]))
    if more:
        if not any(r[0] == top1_c6 for r in reps[:shortlist]):
            top1_rec = next(r for r in reps if r[0] == top1_c6)
            reps[shortlist - 1] = top1_rec
        reps = reps[:shortlist]
    return reps, more


def rank_multi_h6_maxp(parts, code6_of, shortlist):
    """複数国の 6 桁確率を max(p_t) 降順（同率は Σ p_t 降順 → 6 桁昇順）で並べ替え、各国の 1 位 6 桁を shortlist 内に保護する。"""
    by_h = {}
    for part in parts:
        for h, q in part['probs']:
            if h in by_h:
                if q > by_h[h][1]:
                    by_h[h][1] = q
                by_h[h][2] += q
            else:
                by_h[h] = [h, q, q]
    union = list(by_h.values())
    more = len(union) > shortlist
    if len(union) <= 1 or shortlist <= 0:
        return [], more
    total_max = sum(x[1] for x in union)
    union.sort(key=lambda x: (-x[1], -x[2], code6_of(x[0])))
    shown = [list(x) for x in union[:shortlist]]
    protected = []
    for part in parts:
        top1_h = part['top1_h']
        if not any(x[0] == top1_h for x in shown):
            cand = next((x for x in union if x[0] == top1_h), None)
            if cand is not None:
                for rep_idx in range(len(shown) - 1, -1, -1):
                    if shown[rep_idx][0] not in protected:
                        shown[rep_idx] = list(cand)
                        break
        if top1_h not in protected and any(x[0] == top1_h for x in shown):
            protected.append(top1_h)
    return [(x[0], (x[1] / total_max) if total_max > 0.0 else 0.0) for x in shown], more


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


JA6_SHARE = 0.2      # 分けた形の一式では、かな・漢字がこの割合以上の入力は、どの木でも 6 桁をコアの決め方（hs6・calib6）にする（rs/src/main.rs の JA6_SHARE と同じ）


class MissingTariff(Exception):
    """要求された国の小包が無い（応答は {"error", "missingTariff": 国}。呼び手が取って置けば、次の要求で読む）。"""

    def __init__(self, tid):
        super().__init__(f'国 {tid} の小包（tariff-{tid}.json・.bin）が無い')
        self.id = tid


def huff_rows(lens, ptr, data, width):
    """行ごとの Huffman の流れ → uint8 [行, width]。lens は 256 個の符号の長さ（12 ビットまで。0 は使わない記号）、行 i の流れは data[ptr[i]:ptr[i + 1]]。
    符号は正準（長さ・記号の順）で、下のビットから読む。全部の行を同時に 1 記号ずつ進める。"""
    if len(lens) != 256 or lens.max() > 12 or len(ptr) < 1 or ptr[0] != 0 or ptr[-1] != len(data) or (np.diff(ptr.astype(np.int64)) < 0).any():
        raise ValueError('語の埋め込みの区画が壊れている')
    tab, code, last = np.zeros(1 << 12, np.int64), 0, 0
    for n, i in sorted((int(n), i) for i, n in enumerate(lens) if n):
        code <<= n - last
        last = n
        if code >> n:
            raise ValueError('語の埋め込みの符号の表が壊れている')
        tab[int(format(code, f'0{n}b')[::-1], 2)::1 << n] = i << 8 | n
        code += 1
    buf = np.concatenate([data, np.zeros(3 + 2 * width, np.uint8)]).astype(np.int64)
    pos, bad = ptr[:-1].astype(np.int64) * 8, np.zeros(len(ptr) - 1, bool)
    out = np.empty((len(pos), width), np.uint8)
    for j in range(width):
        at = pos >> 3
        e = tab[(buf[at] | buf[at + 1] << 8 | buf[at + 2] << 16) >> (pos & 7) & 4095]
        out[:, j] = e >> 8
        bad |= e == 0
        pos += e & 255
    if bad.any() or ((pos + 7) // 8 != ptr[1:]).any():
        raise ValueError('語の埋め込みの区画が壊れている')
    return out


def ans_many(encs, sizes):
    """読み手の重みの区画（書き手は hts/ans4.py の encode_many）の並びと、もとの大きさの並び → もとのバイトの並びの並び。全部の流れを、同時に番号 1 つずつ進める。"""
    tabs, parts, start, stop, cnt, tid, x0, at = [], [], [], [], [], [], [], 0
    for t, (enc, n) in enumerate(zip(encs, sizes)):
        k = -(-n // 8192)
        if len(enc) < 32 + 4 * k:
            raise ValueError('重みの区画が壊れている')
        q = np.frombuffer(bytes(enc[:32]), '<u2').astype(np.int64)
        head = np.frombuffer(bytes(enc[32:32 + 4 * k]), '<u2').reshape(k, 2).astype(np.int64)
        if q.sum() != 2048 or 32 + 4 * k + head[:, 1].sum() != len(enc) or (head[:, 0] >= 2048).any():
            raise ValueError('重みの区画が壊れている')
        sym, step = np.empty(2048, np.int64), np.empty(2048, np.int64)
        sym[np.arange(2048) * 1283 % 2048] = np.repeat(np.arange(16), q)
        for s in np.flatnonzero(q):
            step[sym == s] = q[s] + np.arange(q[s])
        nb = 11 - np.floor(np.log2(step)).astype(np.int64)
        tabs.append(sym | nb << 4 | (step << nb) - 2048 << 8)                 # 状態 → 番号・読むビット数・次の状態の元
        end = at + np.cumsum(head[:, 1])
        start += [*(end - head[:, 1])]
        stop += [*end]
        cnt += [16384] * (k - 1) + [2 * n - 16384 * (k - 1)]
        tid += [t] * k
        x0 += [*head[:, 0]]
        parts.append(enc[32 + 4 * k:])
        at = int(end[-1])
    tab, pos, stop, cnt, tid, x = np.stack(tabs), np.array(start) * 8, np.array(stop), np.array(cnt), np.array(tid), np.array(x0)
    buf = np.concatenate([*parts, np.zeros(3, np.uint8)])
    order = np.argsort(-cnt, kind='stable')                     # 長い流れから。終わった流れは、うしろから外れていく
    pos, tid, x, left, last = pos[order], tid[order], x[order], np.searchsorted(-cnt[order], -np.arange(cnt.max()), side='left'), at * 8
    grid = np.empty((len(cnt), int(cnt.max())), np.uint8)
    for j, live in enumerate(left):
        e, p = tab[tid[:live], x[:live]], pos[:live]
        n, i = e >> 4 & 15, p >> 3
        if (p + n > last).any():
            raise ValueError('重みの区画が壊れている')
        grid[:live, j] = e & 15
        x[:live] = (e >> 8) + ((buf[i] | buf[i + 1].astype(np.int64) << 8 | buf[i + 2].astype(np.int64) << 16) >> (p & 7) & (1 << n) - 1)
        p += n
    if x.any() or ((pos + 7) // 8 != stop[order]).any():
        raise ValueError('重みの区画が壊れている')
    back, out, a = np.argsort(order), [], 0
    for n in sizes:
        k = -(-n // 8192)
        s = np.concatenate([grid[back[a + i], :cnt[a + i]] for i in range(k)])
        out.append(s[0::2] | s[1::2] << 4)
        a += k
    return out


def ctx4_open(enc, side, n_ctx):
    """hts/ctx4.py の頭 → (割り当ての前にある中身, 場合ごとの表, 流れ, 始めの状態)。表は、状態 → (番号, 読むビット数, 次の状態の元)"""
    enc = bytes(enc)
    k, x = struct.unpack_from('<IH', enc)
    head = zlib.decompress(enc[6:6 + k])
    if len(head) != side + n_ctx * 32 or x >= 2048:
        raise ValueError('縮めた区画が壊れている')
    q = np.frombuffer(head, np.uint8, offset=side).reshape(2, n_ctx, 16)
    tabs = [None] * n_ctx
    for c, f in enumerate(q[0].astype(np.int64) | q[1].astype(np.int64) << 8):
        if not f.any():
            continue
        if f.sum() != 2048:
            raise ValueError('縮めた区画が壊れている')
        sym, step = np.empty(2048, np.int64), np.empty(2048, np.int64)
        sym[np.arange(2048) * 1283 % 2048] = np.repeat(np.arange(16), f)
        for s in np.flatnonzero(f):
            step[sym == s] = f[s] + np.arange(f[s])
        nb = 11 - np.floor(np.log2(step)).astype(np.int64)
        tabs[c] = list(zip(sym.tolist(), nb.tolist(), ((step << nb) - 2048).tolist()))
    return head[:side], tabs, enc[6 + k:], x


class Bits:
    """流れを前から読む（ビットは下から）"""

    def __init__(self, b):
        self.b, self.at, self.w, self.n = b, 0, 0, 0

    def take(self, k):
        while self.n < k:
            if self.at >= len(self.b):
                raise ValueError('縮めた区画が途中で切れている')
            self.w |= int.from_bytes(self.b[self.at:self.at + 8], 'little') << self.n
            self.n += 8 * min(8, len(self.b) - self.at)
            self.at += 8
        v = self.w & (1 << k) - 1
        self.w >>= k
        self.n -= k
        return v

    def end(self, x):
        if x or self.w or self.n > 7 or self.at < len(self.b):
            raise ValueError('縮めた区画が壊れている')


def read_near4(enc, shape):
    """番号のベクトルの表（書き手は hts/ctx4.py の near4）→ uint8 [行, 幅]。1 つずつ読むので、大きい表では数秒かかる（配る実行ファイルの読み手は rs/src/ctx4.rs）"""
    n, w = shape[0], shape[1] * 2
    side, tabs, body, x = ctx4_open(enc, 3 * n, 13 * 16)
    go, cls, r, rows = np.frombuffer(side, np.uint8, 2 * n).reshape(2, n).astype(np.int64), side[2 * n:], Bits(body), []
    for i, back in enumerate((go[0] | go[1] << 8).tolist()):
        if not (0 < back <= i or i == back == 0) or cls[i] >= 13:
            raise ValueError('縮めた区画が壊れている')
        tab, row = tabs[cls[i] * 16:cls[i] * 16 + 16], []
        for y in rows[i - back] if back else [0] * w:
            t = tab[y]
            if t is None:
                raise ValueError('縮めた区画が壊れている')
            s, k, base = t[x]
            x = base + r.take(k)
            row.append(s)
        rows.append(row)
    r.end(x)
    v = np.array(rows, np.uint8).reshape(n, w)
    return v[:, 0::2] | v[:, 1::2] << 4


def read_near8(enc, shape):
    """1 バイトの番号のベクトルの表（書き手は hts/ctx4.py の near8）→ int8 [行, 幅]"""
    n, w = shape
    side, tabs, body, x = ctx4_open(enc, 3 * n, 13 * 6)
    go, cls, r, rows = np.frombuffer(side, np.uint8, 2 * n).reshape(2, n).astype(np.int64), side[2 * n:], Bits(body), []
    for i, back in enumerate((go[0] | go[1] << 8).tolist()):
        if back > i or cls[i] >= 13 * 6 or tabs[cls[i]] is None:
            raise ValueError('縮めた区画が壊れている')
        tab, low, row = tabs[cls[i]], cls[i] // 13, []
        for y in rows[i - back] if back else [0] * w:
            s, k, base = tab[x]
            x = base + r.take(k)
            row.append(y + (s - 8 << low) + r.take(low))
        rows.append(row)
    r.end(x)
    v = np.array(rows, np.int64)
    if np.abs(v + .5).max() > 128:
        raise ValueError('縮めた区画が壊れている')
    return v.astype(np.int8)


def read_post4(enc, ptr, size):
    """語の索引（書き手は hts/ctx4.py の post4）→ hts/pack_core.py の postings の並び（read_postings が読む）"""
    _, tabs, body, x = ctx4_open(enc, 0, 17 * 17 + 17 * 16)
    r, out = Bits(body), bytearray()

    def num(c):
        nonlocal x
        if tabs[c] is None:
            raise ValueError('縮めた区画が壊れている')
        s, k, base = tabs[c][x]
        x = base + r.take(k)
        return s, s + 1 if s < 3 else (1 << s - 1) + r.take(s - 1)

    for stop in np.asarray(ptr)[1:].tolist():
        g1, g2, t1 = 16, 16, 16
        while len(out) < stop:
            g, gap = num(g1 * 17 + g2)
            t, tf = num(289 + t1 * 16 + g)
            v = gap - (g1 == 16) << 1 | (tf != 1)
            while True:
                out.append(v & 127 | (v > 127) << 7)
                v >>= 7
                if not v:
                    break
            if tf != 1:
                out += bytes([tf]) if tf < 256 else b'\0' + tf.to_bytes(4, 'little')
            g1, g2, t1 = g, g1, t
        if len(out) != stop:
            raise ValueError('縮めた区画が壊れている')
    r.end(x)
    if len(out) != size:
        raise ValueError('縮めた区画が壊れている')
    return np.frombuffer(bytes(out), np.uint8)


def read_splits(enc, chars, n):
    """語の区切りの決まり（書き手は hts/ctx4.py の splits）→ uint32 [n, 4]（左・右・順位・つないだ語。左、右の小さい順）"""
    b = zlib.decompress(bytes(enc))
    if len(b) % 4 != 2:
        raise ValueError('語の区切りの区画が壊れている')
    first, a = b[0] | b[1] << 8, np.frombuffer(b, np.uint8, offset=2).reshape(2, 2, -1).astype(np.int64)
    pairs, text = (a[:, 0] | a[:, 1] << 8).T.tolist(), {int(i): chr(int(c)) for c, i in chars}
    left = {first + i: p for i, p in enumerate(pairs)}
    for c in left:                                             # 左か右が後ろの番号の語のこともあるので、要るものから順に作る
        todo = [c]
        while todo and len(todo) < 1000:
            k = todo[-1]
            if k in text:
                todo.pop()
                continue
            need = [p for p in left.get(k, (-1,)) if p not in text]
            if any(p not in left for p in need):
                raise ValueError('語の区切りの区画が壊れている')
            if need:
                todo += need
            else:
                text[k] = text[left[k][0]] + text[left[k][1]]
                todo.pop()
        if todo:
            raise ValueError('語の区切りの区画が壊れている')
    ids, out = {s: i for i, s in text.items()}, []
    for c in left:
        s = text[c]
        for k in range(len(s) - 1, 0, -1):
            x, y = ids.get(s[:k]), ids.get(s[k:])
            if x is not None and y is not None:
                out.append((x, y, len(out), c))
    if len(out) != n:
        raise ValueError('語の区切りの区画が壊れている')
    return np.array(sorted(out), np.uint32)


def read_postings(ptr, post):
    """圧縮した索引（語 w の行は post[ptr[w]:ptr[w + 1]]）→ もとの 4 つの区画 {bmx.ptr, bmx.doc, bmx.tf, bmx.big}。
    1 件は、可変長の数（7 ビットずつ、下から）(前の文書の番号との差) * 2 + (回数が 1 でない)。回数が 1 でなければ、続けて回数の 1 バイト。それが 0 なら、続けて u32 の回数。"""
    b, end, ptr = post.tobytes(), len(post), ptr.tolist()
    doc, tf, big, out_ptr, p = [], [], [], [0], 0
    if ptr[0] != 0 or ptr[-1] != end:
        raise ValueError('語の索引の区画が壊れている')
    try:
        for stop in ptr[1:]:
            d = 0
            while p < stop:
                v = b[p]
                p += 1
                if v > 127:
                    v = v & 127 | b[p] << 7
                    p += 1
                    if v > 16383:
                        v = v & 16383 | b[p] << 14
                        p += 1
                d += v >> 1
                f = 1
                if v & 1:
                    f = b[p]
                    p += 1
                    if f == 0:
                        big.append((len(doc), int.from_bytes(b[p:p + 4], 'little')))
                        p += 4
                doc.append(d)
                tf.append(f)
            if p != stop:
                raise ValueError('語の索引の区画が壊れている')
            out_ptr.append(len(doc))
    except IndexError:
        raise ValueError('語の索引の区画が壊れている') from None
    if doc and max(doc) >= NONE:
        raise ValueError('語の索引の区画が壊れている')
    return {'bmx.ptr': np.array(out_ptr, np.uint32), 'bmx.doc': np.array(doc, np.uint16), 'bmx.tf': np.array(tf, np.uint8), 'bmx.big': np.array(big, np.uint32).reshape(-1, 2)}


def read_sections(man, raw):
    """目録と中身 → 区画の名前から並びを読む関数。圧縮した一式（書き手は hts/pack_core.py。コアの目録の "format": 2〜5）も、もとの区画の名前と並びで読める。
    圧縮していない区画は写さない。圧縮した区画は、初めて読むときに展開して覚えておく。関数の names は、もとの区画の名前の並び。"""
    if man.get('format') not in (None, 2, 3, 4, 5, 'zeiban-tariff'):
        raise ValueError(f"この版の zeiban では読めない一式（format {man['format']}）。zeiban を新しくする")
    ss, cache = man['sections'], {}

    def stored(name):
        """置いてある区画の並び（zlib で縮めた区画は、展開して、もとの型と形にしたもの）"""
        s = ss[name]
        if s.get('codec') != 'zlib':
            return np.frombuffer(raw, s['dtype'], int(np.prod(s['shape'])), s['offset']).reshape(s['shape'])
        z = zlib.decompressobj()
        b = z.decompress(bytes(raw[s['offset']:s['offset'] + s['size']]), s['raw'])
        if len(b) != s['raw'] or z.decompress(z.unconsumed_tail, 1) or not z.eof:
            raise ValueError(f'区画 {name} が壊れている')
        if 'shuffle' in s:                                                             # 同じ位のバイトを集めて並べてあるので、数ごとに戻す
            b = np.frombuffer(b, np.uint8).reshape(s['shuffle'], -1).T.tobytes()
        a = np.frombuffer(b, s['dtype'])
        return a if man.get('format') == 2 else a.reshape(s['shape'])                  # format 2 の品名の shape は、縮めたあとの大きさ

    coded = lambda k: raw[ss[k]['offset']:ss[k]['offset'] + ss[k]['size']]

    def sec(name):
        if name in cache:
            return cache[name]
        if name in ('bmx.ptr', 'bmx.doc', 'bmx.tf', 'bmx.big') and 'bmx.post' in ss:
            ptr, s = stored('bmx.ptr'), ss['bmx.post']
            cache.update(read_postings(ptr, read_post4(coded('bmx.post'), ptr, s['raw']) if s.get('codec') == 'post4' else stored('bmx.post')))
            return cache[name]
        codec = ss[name].get('codec')
        if codec is None:
            return stored(name)
        if codec == 'zlib':
            cache[name] = stored(name)
        elif codec == 'ans4':                                                            # 読み手の重みは、全部をまとめて展開する
            ks = [k for k, x in ss.items() if x.get('codec') == 'ans4']
            enc = [np.frombuffer(raw, np.uint8, ss[k]['size'], ss[k]['offset']) for k in ks]
            cache.update((k, a.reshape(ss[k]['shape'])) for k, a in zip(ks, ans_many(enc, [ss[k]['raw'] for k in ks])))
        elif codec == 'near4':
            cache[name] = read_near4(coded(name), ss[name]['shape'])
        elif codec == 'near8':
            cache[name] = read_near8(coded(name), ss[name]['shape'])
        elif codec == 'splits':
            cache[name] = read_splits(coded(name), stored('g.tok.char'), ss[name]['shape'][0])
        elif codec == 'huff8-rows':
            n = ss[name + '.s']['shape'][0]
            cache[name] = huff_rows(stored(name + '.len'), stored(name + '.ptr'), stored(name), ss[name]['raw'] // n)
        else:
            raise ValueError(f'区画 {name} の圧縮の形 {codec} を、この版の zeiban では読めない')
        return cache[name]

    names = []
    for k in ss:
        if k == 'bmx.post':
            names += ['bmx.doc', 'bmx.tf', 'bmx.big']
        elif k not in ('g.emb.len', 'g.emb.ptr'):
            names.append(k)
    sec.names = names
    return sec


def open_bundle(folder, stem):
    """目録 <stem>.json と中身（目録の file）→ (目録, 区画を読む関数 read_sections)。"""
    man = json.loads((Path(folder) / f'{stem}.json').read_text(encoding='utf-8'))
    raw = np.memmap(Path(folder) / man['file'], mode='r')
    if raw.size != man['bytes']:
        raise ValueError('一式の大きさが目録と合わない')
    return man, read_sections(man, raw)


def lines_of(man, sec, name):
    """改行で区切った文の区画 → 文の並び。区画の無い一式では空の並び。"""
    return bytes(sec(name)).decode('utf-8').split('\n') if name in man['sections'] else []


def group_lse(x, h, n6):
    """葉ごとの値 x（float32）を、6 桁の節 h ごとにまとめた (最大, Σ exp(x − 最大))。-inf の葉は数えない（Rust の group_lse と同じ足し方の順）。"""
    mx = np.full(n6, -np.inf, np.float32)
    np.maximum.at(mx, h, x)
    sm = np.zeros(n6)
    ok = x > -np.inf
    np.add.at(sm, h[ok], np.exp((x[ok] - mx[h[ok]]).astype(np.float64)))
    return mx, sm


def six_of_leaves(leaf, h, n6):
    """葉の点を 6 桁の節 h ごとにまとめた候補 (点, 節)（Zeiban.six と同じ形。点は、同じ 6 桁の葉の確率の和の対数）。絞りの無い葉の点からは、six と同じ点になる。"""
    mx, sm = group_lse(leaf, h, n6)
    idx = np.flatnonzero(mx > -np.inf)
    sc = (mx[idx].astype(np.float64) + np.log(sm[idx])).astype(np.float32)
    o = np.lexsort((idx, -sc))
    return sc[o], idx[o]


def pick(leaf, n, keep=None):
    """葉の点（-inf は対象の外）から、keep の葉の上位 n 件の番号（点の高い順、同じ点は番号の小さい順）。"""
    ok = leaf > -np.inf
    idx = np.flatnonzero(ok if keep is None else ok & keep)
    return idx[np.lexsort((idx, -leaf[idx]))[:n]]


def level_conf(c, m, m2, best, fixed):
    """段 t の確度 = σ(a + b·logit(m) + c·1 位の点 + d·答えた段の数 [+ e·logit(m2)])。上の桁は下の桁より低くしない。答えた段は 1。"""
    lg = lambda x: (lambda x: math.log(x) - math.log1p(-x))(min(max(float(x), 1e-3), 1 - 1e-3))
    v = [0.0] * LEVELS
    for t in reversed(range(LEVELS)):
        z = c[t][0] + c[t][1] * lg(m[t]) + c[t][2] * best + c[t][3] * fixed
        if m2 is not None:
            z += c[t][4] * lg(m2[t])
        x = 1 / (1 + math.exp(-z))
        v[t] = x if t == LEVELS - 1 else max(x, v[t + 1])
    v[:fixed] = [1.0] * fixed
    return v


def decode_hs6(man):
    """目録の decode: 無ければ False、"hs6" なら True（6 桁を 2・4・6 桁の段だけで決める）。"""
    dec = man.get('decode')
    if dec not in (None, 'hs6'):
        raise ValueError(f'目録の decode が不明: {dec}')
    return dec == 'hs6'


def lam_long_of(man):
    """目録の lamLong（無ければ None）→ (語の数の下限, 倍率)"""
    v = man.get('lamLong')
    if v is None:
        return None
    n, x = (v.get('terms'), v.get('mul')) if isinstance(v, dict) else (None, None)
    if type(n) is not int or n < 1:
        raise ValueError('目録の lamLong.terms（1 以上の整数）')
    if type(x) not in (int, float) or not 0 < x < 1e38:
        raise ValueError('目録の lamLong.mul（0 より大きい数）')
    return n, np.float32(x)


def lam_of(base, long, terms, ja):
    """この文で使う 5 段の λ。terms は、語の一致に使う語（重複なし・索引にある語）の数。日本語の入力には倍率を掛けない。"""
    return base * long[1] if long and not ja and terms >= long[0] else base


# 語の部品（目録の words。書き手は hts/words.py、実行ファイルでは rs/src/words.rs）-----------------------------------------------
W_CAP, W_TITLE, W_GAIN, W_DIM = 3000, 2.0, 8.0, 128                                   # 読む文字の数の上限・題に出る語の重みの倍率・文のベクトルの倍率・次元
# 小文字にしたあとの、記号つきの字・合字 → もとの字（ラテン文字・ギリシャ文字・キリル文字）。語の中に残る見えない字（組み合わせの記号・見えないハイフン・幅の無い字）は落とす。残すと語がそこで切れ、かけらが別の語に当たる
W_FOLD = {c: unicodedata.normalize('NFD', chr(c))[0] for r in (range(0xc0, 0x250), range(0x370, 0x530), range(0x1e00, 0x2000)) for c in r} | str.maketrans({'ß': 'ss', 'æ': 'ae', 'œ': 'oe', 'ø': 'o', 'ł': 'l', 'đ': 'd', 'ħ': 'h', 'ı': 'i', 'ς': 'σ'}) | dict.fromkeys([0xad, *range(0x300, 0x370), 0x200b, 0x200c, 0x200d, 0x2060, 0xfeff])
W_TOK = re.compile('[a-z][a-z0-9]+|[0-9]+(?:\\.[0-9]+)?%?|[\u3005\u3040-\u30ff\u3400-\u9fff]+|[α-ω]{2,}|[а-я]{2,}')


def word_terms(text):
    """題か説明の 1 つの文 → 手がかりの並び（重なりあり）: 単語（5 文字以上の英字の語は、末尾の s を落とす。ss は残す）・7 文字以上の単語の頭と終わりの 5 文字・隣りあう 2 語・日本語の文字の並びの 2 文字と 3 文字。"""
    out, prev = [], None
    for w in W_TOK.findall(unicodedata.normalize('NFKC', text).lower().translate(W_FOLD)):
        if w[0] >= '\u3000':
            out += [w] if len(w) == 1 else [w[i:i + n] for n in (2, 3) for i in range(len(w) - n + 1)]
            prev = None
            continue
        if len(w) > 4 and 'a' <= w[0] <= 'z' and w[-1] == 's' and w[-2] != 's':
            w = w[:-1]
        out.append(w)
        if len(w) >= 7 and w[0] > '9':
            out += [f'^{w[:5]}', f'{w[-5:]}$']
        if prev:
            out.append(f'{prev} {w}')
        prev = w
    return out


def word_ids(text):
    """読み手に渡すのと同じ文（title: … | description: …）→ {語の番号（CRC-32）: 題に出る語か}。出てくる順。"""
    title, desc = '', text[:W_CAP]
    if desc.startswith('title:'):
        title, _, desc = desc[len('title:'):].partition('| description:')
    else:
        desc = desc.removeprefix('description:')
    out = {}
    for part, in_title in ((title, True), (desc, False)):
        for x in word_terms(part):
            out.setdefault(zlib.crc32(x.encode('utf-8')), in_title)
    return out


class WordNodes:
    """語の部品の節: ベクトル（4 ビット × 128）・目盛り・定数。コアでは 2・4・6 桁の節（後ろに、定数の無い代表が続く）、国の小包では 8・10 桁の節。"""

    def __init__(self, man, sec, n):
        self.v = unpack4(sec('w.node4').reshape(-1, W_DIM // 2)).astype(np.float32) * sec('w.node.s')[:, None]
        self.b, self.w = sec('w.node.b'), float(man['words']['w'])
        if not len(self.b) == n <= len(self.v):
            raise ValueError('語の部品の節の数が合わない')
        if not (np.isfinite(self.v).all() and np.isfinite(self.b).all()):
            raise ValueError('語の部品の節に、数でない値がある')

    def add(self, h, at, n):
        """節 at.. の n 個の点に足す分 = w ×（ベクトル・h ＋ 定数）"""
        return (self.w * (self.v[at:at + n] @ h + self.b[at:at + n])).astype(np.float32)


class Words(WordNodes):
    """語の部品: 文に出る単語から、2・4・6 桁の節の点を出す。式の説明は hts/words.py。"""

    def __init__(self, man, sec, n):
        super().__init__(man, sec, n)
        m = man['words']
        self.idf, self.scale, self.force = ((m[k][0] * float(m[k][1]) ** np.arange(c)).astype(np.float32) for k, c in (('idf', 256), ('scale', 256), ('force', 8)))
        self.tidf = float(m['tidf'])                                                  # まれな語と知らない語の idf
        self.ids = [sec('w.head'), sec('w.tail')]                                     # よく効く語・残りの語の番号（CRC-32 の頭 24 ビット。小さい順）
        self.vec, self.code, self.to = sec('w.vec').reshape(-1, W_DIM // 4), sec('w.code').reshape(-1, 2), sec('w.to')
        nh, nt = map(len, self.ids)
        if not (len(self.vec) == len(self.code) == nh and len(self.to) == nt and (self.to & 0x1fff < len(self.v)).all()):
            raise ValueError('語の部品の区画の大きさが合わない')

    def find(self, word_id):
        """語の番号 → (0 = よく効く語・1 = 残りの語, 行)。知らない語は None。"""
        for j, ids in enumerate(self.ids):
            i = int(np.searchsorted(ids, word_id >> 8))
            if i < len(ids) and ids[i] == word_id >> 8:
                return j, i
        return None

    def read(self, text):
        """文 → 文のベクトル h。知っている語が 1 つも無ければ None。"""
        h, total, known = np.zeros(W_DIM, np.float32), 0.0, False
        for word_id, title in word_ids(text).items():
            hit, w = self.find(word_id), (W_TITLE if title else 1.0) * self.tidf
            if hit and hit[0] == 0:
                i = hit[1]
                w = w / self.tidf * self.idf[self.code[i, 0]]
                q = np.stack([self.vec[i] >> 2 * j & 3 for j in range(4)], 1).reshape(-1)
                h += np.float32(w * self.scale[self.code[i, 1]]) * (q - np.float32(1.5))
            elif hit:
                x = int(self.to[hit[1]])
                h += np.float32(w * self.force[x >> 13]) * self.v[x & 0x1fff]
            known = known or hit is not None
            total += float(w) ** 2
        return h * np.float32(W_GAIN / math.sqrt(total)) if known else None


class Tree:
    """国ごとの木: 8・10 桁の節と葉。前の 1 つの一式では、その一式の後ろの分（skip = 2・4・6 桁の節の数）。分けた形では、小包 tariff-<国>.json・.bin。"""

    def __init__(self, man, sec, core, skip=0):
        has = lambda k: k in man['sections']
        if skip:
            self.n_fine = [int(man['n_nodes'][3]), int(man['n_nodes'][4])]
        else:
            nf = man.get('n_fine')
            if not (isinstance(nf, list) and len(nf) == 2):
                raise ValueError('目録の n_fine は 2 つ')
            self.n_fine = [int(nf[0]), int(nf[1])]
            if not core.core_id or man.get('coreTreeId') != core.core_id:
                raise ValueError(f"小包 {man.get('tariff', '?')} は、このコアの木（treeId）に合わない")
            # 節のベクトルと係数は、コアの重みに合わせて作ってある。木が同じでも、重みの違う版のコアとは組まない（印のあるコアは、指紋の無い前の版の小包も受けない）
            sha = man.get('coreSha256')
            if core.hs6 if sha is None else sha != core.core_sha:
                raise ValueError(f"小包 {man.get('tariff', '?')} と本体の版が違う（同じ版の zeiban-bundle と zeiban-tariff を使う）")
        fine = sum(self.n_fine)
        self.id = man.get('tariff') or 'us'                                           # 前の 1 つの一式は、目録に tariff が無ければ米国
        self.release = man.get('htsRelease') or ''
        n4 = has('node4')
        self.node = unpack4(sec('node4')[skip:]).astype(np.float32) if n4 else sec('node')[skip:].astype(np.float32)
        self.node_s = sec('node4.n' if n4 else 'node.s')[skip:]
        self.node_bias = sec('node.bias')[skip:] if has('node.bias') else None
        self.hs6 = decode_hs6(man)                                                    # 6 桁を 2・4・6 桁の段だけで決め、質問は 8 桁を先に聞く
        self.leaf_path = sec('leaf_path').astype(np.int64).reshape(-1, LEVELS)
        self.codes = np.array([bytes(r).decode('ascii') for r in sec('leaves').reshape(-1, 10)])
        self.labels = lines_of(man, sec, 'label')[skip:]
        self.duty = [dict(zip(('general', 'special', 'other'), (line.split('\t') + ['', '', ''])[:3])) for line in lines_of(man, sec, 'duty')]
        self.leaf_duty = sec('leaf_duty') if has('leaf_duty') else None
        self.units = [[u for u in line.split('\t') if u] for line in lines_of(man, sec, 'units')] if has('units') else None
        self.leaf_units = sec('leaf_units') if has('leaf_units') else None
        self.attr_schema = man.get('attrSchema')
        self.leaf_attr = sec('leaf_attr').astype(np.uint32) if has('leaf_attr') else None
        self.doc_leaf = sec('doc_leaf').astype(np.int64) if has('doc_leaf') else None   # コアの BMX の文書 → この木の葉（NONE は無し）。無ければ文書 = 葉
        pack = not skip
        self.calib = [man['calib'], man['calibPrefix']] if pack and man.get('calib') else None
        self.calib2 = man.get('calib2') if pack else None
        self.words = WordNodes(man, sec, fine) if pack and man.get('words') is not None else None  # 語の部品の 8・10 桁の節
        n = len(self.codes)
        if len(self.node) != fine or len(self.node_s) != fine or len(self.leaf_path) != n or n != self.n_fine[1]:
            raise ValueError('節・葉の数が目録と合わない')
        if (self.leaf_path[:, :3] >= np.array(core.n_nodes)).any() or (self.leaf_path[:, 3] >= self.n_fine[0]).any() or (self.leaf_path[:, 4] >= self.n_fine[1]).any():
            raise ValueError('葉の道筋が節の数を超える（小包とコアが合わない）')
        if self.node_bias is not None and len(self.node_bias) != fine:
            raise ValueError('node.bias の数が節の数と合わない')
        if self.doc_leaf is None:                                                     # BMX の文書がそのまま葉（コアを作ったときの国）
            bad = n != core.n_docs
        else:
            bad = len(self.doc_leaf) != core.n_docs or ((self.doc_leaf != NONE) & (self.doc_leaf >= n)).any()
        if bad:
            raise ValueError('葉か doc_leaf の数がコアの BMX の文書の数と合わない')
        if (self.leaf_attr is None) != (self.attr_schema is None):
            raise ValueError('leaf_attr 区画と attrSchema の片方だけが在る')
        if self.leaf_attr is not None and len(self.leaf_attr) != n:
            raise ValueError('leaf_attr の数が葉の数と合わない')
        if self.labels and len(self.labels) != fine:
            raise ValueError('公式の文の数が節の数と合わない')

    def duty_rate(self, leaf):
        """葉の税率の欄（関税表の基本の税率。第 99 類の追加の関税・脚注は入らない）。税率の区画の無い一式では None。"""
        return self.duty[self.leaf_duty[leaf]] if self.duty and self.leaf_duty is not None else None

    def units_of(self, leaf):
        """葉の数量の単位（関税表の「Unit of Quantity」の欄）。単位の区画の無い一式では None。"""
        return list(self.units[self.leaf_units[leaf]]) if self.units is not None and self.leaf_units is not None else None


class Zeiban:
    def __init__(self, bundle, encoder=None):
        """bundle: zeiban.bin と zeiban.json のあるフォルダ。分けた形の一式（コア）では、国の小包 tariff-<国>.json・.bin を、
        このフォルダと環境変数 ZEIBAN_TARIFFS（OS のパスの並び）から探す。前の 1 つの一式（v0.7.0 まで）は、そのまま読む（小包は探さない）。
        encoder: transformers で読むエンコーダのフォルダ（3 層の読み手の古い一式だけ。日本語の 2 つ目の層のある一式では、その中の ja/ も要る）。"""
        import torch
        from tokenizers import Tokenizer
        self.dir = bundle = Path(bundle)
        man, sec = open_bundle(bundle, 'zeiban')
        self.man = man
        n_all = man['n_nodes']
        if len(n_all) not in (3, 5):
            raise ValueError('目録の n_nodes は 5 段か 3 段')
        mono = len(n_all) == 5                                                        # 5 段なら前の 1 つの一式（コアと木 1 つ）、3 段なら分けた形のコア（木は小包）
        self.n_nodes = [int(x) for x in n_all[:3]]
        base = sum(self.n_nodes)
        self.offs = [0, self.n_nodes[0], self.n_nodes[0] + self.n_nodes[1]]
        g6 = man.get('enc') if (man.get('enc') or {}).get('kind') in ('g6', 'g24m') else None   # g6 / g24m の読み手の一式（読み手は 1 つ。エンコーダのフォルダは要らない）
        if not g6 and encoder is None:
            raise ValueError('この一式には、エンコーダのフォルダが要る')
        encoder = None if g6 else Path(encoder)
        self.g6 = g6
        # 2・4・6 桁の節のベクトル（node4 なら 4 ビット、node なら 1 バイトの番号）: 番号のまま fp32 で持つ。node_s は、番号に掛けて長さ 1 のベクトルとの内積にする数
        n4 = 'node4' in man['sections']
        self.node = unpack4(sec('node4')[:base]).astype(np.float32) if n4 else sec('node')[:base].astype(np.float32)
        self.node_s = sec('node4.n' if n4 else 'node.s')[:base]
        self.node_bias = sec('node.bias')[:base] if 'node.bias' in man['sections'] else None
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
                    'state': state, 'calib': [calib, calib_prefix] if calib else None}

        if g6:
            self.base = {'q_w': unpack4_lin(sec('g.q_proj')).astype(np.float32) * sec('g.q_proj.s')[:, None], 'q_b': sec('g.q_proj.b'), 'scale': sec('g.scale'), 'lam': sec('g.lam'),
                         'state': g6_state(sec, g6), 'calib': None}
            self.gtk, self.gid = Tokenizer.from_file(str(bundle / g6['tokenizer'])), sec('g.tok.id').astype(np.int64)      # 読み手の語の区切り（絞った語彙。番号はもとのまま）と、もとの番号 → 語の表の行
            self.gtk.no_padding()
            self.gtk.enable_truncation(max_length=man['q_len'])
        else:
            self.base = reader('', encoder, None, None)
        self.ja, self.ja_share = None, None                                           # 日本語の入力を読む 2 つ目の層（目録の route.ja。無い一式では、全部の入力をもとの層で読む）
        route = (man.get('route') or {}).get('ja')
        if route:
            if not (encoder / 'ja' / 'config.json').exists():
                raise ValueError(f'この一式には日本語用の 2 つ目の層がある。エンコーダのフォルダに ja/ が要る: {encoder / "ja"}')
            self.ja, self.ja_share = reader(route['prefix'], encoder / 'ja', route.get('calib'), route.get('calibPrefix')), route['share']
        self.calib = [man['calib'], man['calibPrefix']] if man.get('calib') else None   # 確度の係数（[0] は最初の応答、[1] は prefix つきの呼び直し）。無ければ、合わせ込みをしない
        self.calib2 = man.get('calib2')
        self.calib6 = man.get('calib6')                                               # 6 桁の確度の係数（分けた形のコア）。prefix の無い応答で、6 桁を hs6 で決めるときだけに使う（日本語用の 2 つ目の層で読んだ入力には使わない）
        self.core_id = '' if mono else man['treeId']
        self.core_sha = man.get('rawSha256') or man.get('sha256') or ''               # 本体の中身の指紋（縮めた本体では、縮める前のもの）。小包の coreSha256 と照らす
        self.hs6 = decode_hs6(man)                                                    # コアの目録の印: どの木でも、6 桁を 2・4・6 桁の段だけで決める
        if self.hs6 and not mono and not self.calib6:
            raise ValueError('目録の decode が hs6 のコアには、6 桁の確度の係数 calib6 が要る')
        self.lam_long = lam_long_of(man)                                              # 語の多い文での λ の倍率
        self.words = Words(man, sec, base) if man.get('words') is not None else None
        # BMX の文書ごとの 2・4・6 桁の節の番号。前の 1 つの一式では、葉の道筋（文書 = 葉）
        self.doc_path = (sec('leaf_path').reshape(-1, LEVELS)[:, :3] if mono else sec('doc_path').reshape(-1, 3)).astype(np.int64)
        self.labels = lines_of(man, sec, 'label')[:base]
        self.labels_ja = read_labels_ja(man, sec, self.n_nodes)
        self.hs6_up = np.full((self.n_nodes[2], 2), -1, np.int64)                      # 6 桁の節 → その 2・4 桁の節の番号
        self.hs6_up[self.doc_path[:, 2]] = self.doc_path[:, :2]
        if 'code6' in man['sections']:
            self.code6 = np.array([bytes(r).decode('ascii') for r in sec('code6').reshape(-1, 6)])
        elif mono:                                                                    # 前の 1 つの一式: 文書 = 葉なので、葉のコードの頭 6 桁
            c = np.empty(self.n_nodes[2], object)
            c[self.doc_path[:, 2]] = [bytes(r[:6]).decode('ascii') for r in sec('leaves').reshape(-1, 10)]
            self.code6 = c.astype(str)
        else:
            raise ValueError('コアに code6 区画が無い')
        if len(self.code6) != self.n_nodes[2] or (self.hs6_up < 0).any():
            raise ValueError('6 桁の節のコード・道筋が合わない（文書の無い 6 桁の節がある）')
        self.term = sec('tok.term')
        self.ptr, self.doc, self.dlen = sec('bmx.ptr').astype(np.int64), sec('bmx.doc').astype(np.int64), sec('bmx.len').astype(np.float64)
        self.n_docs = len(self.dlen)
        if len(self.doc_path) != self.n_docs:
            raise ValueError('段の目盛り・BMX の文書の数が目録と合わない')
        self.tf = sec('bmx.tf').astype(np.float64)                                    # 回数。0 は bmx.big（位置, 回数）にある
        big = sec('bmx.big')
        self.tf[big[:, 0]] = big[:, 1]
        self.idf, self.ent = sec('bmx.idf'), sec('bmx.ent')
        self.avgdl, self.alpha, self.beta, self.norm1 = (float(x) for x in sec('bmx.const'))
        self.tk = Tokenizer.from_file(str(bundle / g6['bmx_tokenizer'] if g6 else encoder / 'tokenizer.json'))      # 語の一致（BMX）の語の区切り
        self.tk.no_padding()
        self.tk.no_truncation()
        self.trees = [Tree(man, sec, self, skip=base)] if mono else []                # 分けた形では、要求で初めて名前が出たときに小包を読む

    # 国の木 ------------------------------------------------------------------------------------------------
    def pack_dirs(self):
        """小包を探すフォルダ: コアのフォルダと、環境変数 ZEIBAN_TARIFFS（OS のパスの並び）。前の 1 つの一式では探さない。"""
        if not self.core_id:
            return []
        return [self.dir] + [Path(d) for d in os.environ.get('ZEIBAN_TARIFFS', '').split(os.pathsep) if d]

    def installed(self):
        """使える国（読んだ木と、探すフォルダにある小包）。名前の順。"""
        ids = {t.id for t in self.trees}
        for d in self.pack_dirs():
            ids.update(f.name[len('tariff-'):-len('.json')] for f in d.glob('tariff-*.json'))
        return sorted(ids)

    def tree(self, tid):
        """国の木。まだ読んでいない小包は、探すフォルダの tariff-<国>.json・.bin から読む。無ければ MissingTariff。"""
        for t in self.trees:
            if t.id == tid:
                return t
        if not (1 <= len(tid) <= 16 and all(c.isascii() and (c.islower() or c.isdigit()) for c in tid)):
            raise ValueError(f'tariff の名前が不正: {tid}')
        for d in self.pack_dirs():
            if (d / f'tariff-{tid}.json').is_file():
                t = Tree(*open_bundle(d, f'tariff-{tid}'), self)
                if t.id != tid:
                    raise ValueError(f'小包 tariff-{tid} の目録の tariff が {t.id}')
                self.trees.append(t)
                return t
        raise MissingTariff(tid)

    def default_tree(self):
        """tariff の無い要求の木: 前の 1 つの一式ではその木。分けた形では、小包が 1 つならそれ、無ければ None（6 桁だけの答え）、2 つ以上ならエラー。"""
        if not self.core_id:
            return self.trees[0]
        ids = self.installed()
        if len(ids) > 1:
            raise ValueError(f"国の小包が 2 つ以上ある（{'・'.join(ids)}）。tariff で選ぶ")
        return self.tree(ids[0]) if ids else None

    # 読む・点を付ける -------------------------------------------------------------------------------------
    def terms(self, lex):
        """語の一致に使う語（重複なし・索引にある語）の番号。出てくる順。"""
        return list(dict.fromkeys(int(t) for t in self.term[self.tk.encode(lex_norm(lex), add_special_tokens=False).ids] if t != NONE))

    def bmx_top(self, terms):
        """語の一致の点（BMX）の上位の文書 → (文書の番号, 点)。点の高い順、同じ点は番号の小さい順。"""
        if not terms:
            return np.zeros(0, np.int64), np.zeros(0, np.float32)
        ent = self.ent[terms]
        e = ent / ent.max() if ent.max() > 0 else np.zeros(len(terms))
        m, ebar, a = len(terms), e.mean(), self.alpha
        acc = np.zeros((3, self.n_docs))
        for w, ew in zip(terms, e):
            d, f = self.doc[self.ptr[w]:self.ptr[w + 1]], self.tf[self.ptr[w]:self.ptr[w + 1]]
            acc[0, d] += self.idf[w] * f * (a + 1) / (f + a * self.dlen[d] / self.avgdl + a * ebar)
            acc[1, d] += 1
            acc[2, d] += ew
        hit = np.flatnonzero(acc[1])
        s = acc[0, hit] + self.beta * acc[2, hit] * acc[1, hit] / m
        o = np.lexsort((hit, -s))[:self.man['k']]
        return hit[o], (s[o] / (m * self.norm1)).astype(np.float32)

    def read(self, text, lex):
        """文を読む（国によらない分）→ 問いのベクトル・BMX の上位・読んだ層・2・4・6 桁の段の対数確率。日本語の入力（is_ja）は、2 つ目の層のある一式では、その層で読む。"""
        r = self.ja if self.ja is not None and is_ja(lex, self.ja_share) else self.base
        if self.g6:                                                                   # 文の頭に決まった文を付け、前後に印を付けて、q_len までに切る。もとの番号 → 語の表の行
            raw = np.asarray(self.gtk.encode(self.g6['text_prefix'] + plain(text)).ids, np.int64)
            ids = np.searchsorted(self.gid, raw)
            assert (self.gid[ids] == raw).all()
        else:
            ids = [self.man['tok']['bos']] + self.tk.encode(text, add_special_tokens=False).ids[:self.man['q_len'] - 2] + [self.man['tok']['eos']]
        q = (r['q_w'].astype(np.float64) @ r['state'](ids) + r['q_b']).reshape(LEVELS, D)
        q = (q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)).astype(np.float32)
        terms = self.terms(lex)
        docs, vals = self.bmx_top(terms)
        lam = lam_of(r['lam'], self.lam_long, len(terms), is_ja(lex, JA6_SHARE))
        words = self.words.read(text) if self.words else None
        s = np.zeros(sum(self.n_nodes), np.float32)
        for t in range(3):
            at, n = self.offs[t], self.n_nodes[t]
            bm = np.zeros(n, np.float32)
            np.maximum.at(bm, self.doc_path[docs, t], vals)                           # 節の BMX の点は、その下の文書の点の最大
            x = r['scale'][t] * ((self.node[at:at + n] @ q[t]) * self.node_s[at:at + n]) + lam[t] * bm
            if self.node_bias is not None:
                x = x + self.node_bias[at:at + n]
            if words is not None:
                x = x + self.words.add(words, at, n)
            x = x.astype(np.float64)
            s[at:at + n] = (x - (x.max() + math.log(np.exp(x - x.max()).sum()))).astype(np.float32)
        return {'q': q, 'docs': docs, 'vals': vals, 'r': r, 'lam': lam, 'ja': r is self.ja, 's': s, 'words': words}

    def by_core(self, tr, ja):
        """6 桁を 2・4・6 桁の段だけで決めるか: コアか木の目録の decode が hs6、または分けた形の一式への日本語の入力。"""
        return self.hs6 or tr.hs6 or (ja and bool(self.core_id))

    def score(self, rd, tr, hs6, n, prefix='', skip=(), attr_filters=(), attr_mode='wsoft'):
        """国ごとの点 → (上位 n 件の葉の番号, 葉の点の全部)。hs6 なら、6 桁を 2・4・6 桁の段だけで決める（8・10 桁の段は、同じ 6 桁の葉の中で正規化する）。"""
        r, q, lp = rd['r'], rd['q'], tr.leaf_path
        f, at = [], 0
        for u in range(2):
            t, n_u = u + 3, tr.n_fine[u]
            bm = np.zeros(n_u, np.float32)
            if len(rd['docs']):                                                       # 8・10 桁の節の BMX の点: コアの文書 → この木の葉 → その葉の道筋の節
                lv = rd['docs'] if tr.doc_leaf is None else tr.doc_leaf[rd['docs']]
                ok = lv != NONE
                np.maximum.at(bm, lp[lv[ok], t], rd['vals'][ok])
            x = r['scale'][t] * ((tr.node[at:at + n_u] @ q[t]) * tr.node_s[at:at + n_u]) + rd['lam'][t] * bm
            if tr.node_bias is not None:
                x = x + tr.node_bias[at:at + n_u]
            if tr.words and rd['words'] is not None:
                x = x + tr.words.add(rd['words'], at, n_u)
            if not hs6:
                x = x.astype(np.float64)
                x = x - (x.max() + math.log(np.exp(x - x.max()).sum()))
            f.append(x.astype(np.float32))
            at += n_u
        s, o = rd['s'], self.offs
        c = s[o[0] + lp[:, 0]] + s[o[1] + lp[:, 1]] + s[o[2] + lp[:, 2]]
        if hs6:                                                                       # 葉の点 = 2・4・6 桁の対数確率の和 + log p(葉 | 6 桁)
            g = f[0][lp[:, 3]] + f[1][lp[:, 4]]
            gmx, gsum = group_lse(g, lp[:, 2], self.n_nodes[2])
            leaf = c + ((g - gmx[lp[:, 2]]).astype(np.float64) - np.log(gsum[lp[:, 2]])).astype(np.float32)
        else:
            leaf = c + f[0][lp[:, 3]] + f[1][lp[:, 4]]
        if prefix:
            leaf[~np.char.startswith(tr.codes, prefix)] = np.float32(-np.inf)
        for x in skip:                                                                # skip の頭の桁の葉は、候補から外す（呼び手が「どれでもない」と答えた分）
            leaf[np.char.startswith(tr.codes, x)] = np.float32(-np.inf)
        if tr.attr_schema is not None:
            leaf = apply_leaf_attr_filters(leaf, tr.leaf_attr, tr.attr_schema, self.man['temp'], attr_filters, attr_mode)
        top = pick(leaf, n)
        if hs6 and len(top):                                                          # 1 位は、6 桁ごとの確率の和が最大の 6 桁の中で、点が最大の葉
            mx, sm = group_lse(leaf, lp[:, 2], self.n_nodes[2])
            alive = np.flatnonzero(mx > -np.inf)
            h6 = alive[np.argmax(mx[alive].astype(np.float64) + np.log(sm[alive]))]
            first = pick(leaf, 1, lp[:, 2] == h6)[0]
            if top[0] != first:
                top = np.array([first] + [x for x in top if x != first][:len(top) - 1], np.int64)
        return top, leaf

    # 6 桁（コア）-------------------------------------------------------------------------------------------
    def node6(self, h, t):
        """6 桁の節 h の段 t（0〜2）の節の番号。"""
        return h if t == 2 else self.hs6_up[h, t]

    def label6(self, h, t, ja=False):
        v = self.labels_ja if ja else self.labels
        j = self.offs[t] + int(self.node6(h, t))
        return v[j] if j < len(v) else ''

    def six(self, rd, prefix='', skip=()):
        """6 桁の候補 (点, 節) の並び（点の高い順、同点は番号の小さい順）。点 = 2・4・6 桁の段の対数確率の和。prefix・skip の 6 桁までの分で絞る。"""
        s, o, up = rd['s'], self.offs, self.hs6_up
        sc = s[o[0] + up[:, 0]] + s[o[1] + up[:, 1]] + s[o[2] + np.arange(self.n_nodes[2])]
        keep = np.char.startswith(self.code6, prefix[:6])
        for x in skip:
            if len(x) <= 6:
                keep &= ~np.char.startswith(self.code6, x)
        idx = np.flatnonzero(keep)
        idx = idx[np.lexsort((idx, -sc[idx]))]
        return sc[idx], idx

    def six_conf(self, cand):
        """6 桁の確度（コアの係数 calib6）: 段 t ごとに σ(a + b·logit(上位 5 件の m) + c·1 位の点 + e·logit(上位 pool 件の m))。上の段は下の段より低くしない。"""
        sc, hs = cand
        if not self.calib6 or not len(hs):
            return None
        pool, c = int(self.calib6['pool']), self.calib6['coef']
        best, first = sc[0], int(hs[0])
        w = np.exp((sc[:pool] - best).astype(np.float64) / self.man['temp'])
        lg = lambda x: (lambda x: math.log(x) - math.log1p(-x))(min(max(float(x), 1e-3), 1 - 1e-3))

        def m(n, t):
            same = np.array([self.node6(int(h), t) == self.node6(first, t) for h in hs[:min(n, len(w))]])
            return w[:len(same)][same].sum() / w[:len(same)].sum()
        v = [0.0] * 3
        for t in reversed(range(3)):
            z = c[t][0] + c[t][1] * lg(m(5, t)) + c[t][2] * float(best) + c[t][3] * lg(m(pool, t))
            x = 1 / (1 + math.exp(-z))
            v[t] = max(x, v[t + 1]) if t < 2 else x
        return v

    def respond6(self, cand, k, fixed, c6):
        """6 桁だけの答え（国の小包が無いとき）: 候補（6 桁）・確度・6 桁までの質問。確率は、候補の点 / temp の softmax。"""
        sc, hs = cand
        out = {'codes': [str(self.code6[h]) for h in hs[:k]], 'scores': [float(x) for x in sc[:k]]}
        if not len(hs):
            return out
        best, first, temp, tau = sc[0], int(hs[0]), self.man['temp'], self.man['tau']

        def soft(s):
            w = np.exp((s - best).astype(np.float64) / temp)
            return w / w.sum()
        desc = lambda h, ja=False: join_nonempty([self.label6(h, t, ja) for t in range(3)])
        with_ja = lambda d, **kv: {**d, **{k: v for k, v in kv.items() if v}}
        p = soft(sc[:k])
        out['hsCode'] = with_ja({'code': str(self.code6[first]), 'description': desc(first) or ''}, descriptionJa=desc(first, True))
        out['sixDigit'] = str(self.code6[first])
        out['confidenceScore'] = c6[2] if c6 else float(p[0])
        if c6:
            out['sixDigitConfidence'] = c6[2]
        out['alternates'] = [with_ja({'code': str(self.code6[h]), 'description': desc(int(h)) or '', 'probabilityMass': float(q)}, descriptionJa=desc(int(h), True)) for h, q in zip(hs[1:k], p[1:])]
        # 質問（respond の prefix の質問と同じ決まり）: 確度が tau より低い最初の段 t0 の、1 位と t0 の上まで同じ候補が分かれる段。無ければ、広い候補が分かれる最初の段
        wide = (sc[:QN], hs[:QN])
        split = lambda pool, start: next((t for t in range(start, 3) if any(self.node6(int(h), t) != self.node6(first, t) for h in pool[1])), None)
        focus = None
        t0 = next((t for t in range(min(fixed, 3), 3) if c6[t] < tau), None) if c6 else None
        if t0 is not None:
            if t0 == 0:
                pool = wide
            else:
                keep = np.array([self.node6(int(h), t0 - 1) == self.node6(first, t0 - 1) for h in hs], bool)
                pool = (sc[keep][:QN], hs[keep][:QN])
            t = split(pool, t0)
            focus = (t, pool) if t is not None else None
        if focus is None:
            t = split(wide, 0)
            focus = (t, wide) if t is not None else None
        qs = []
        if focus:
            t, pool = focus
            opts = {}
            for h, q in zip(pool[1], soft(pool[0])):
                o = opts.setdefault(int(self.node6(int(h), t)), [int(h), 0.0])
                o[1] += float(q)
            d = 2 * t + 2
            c = c6[t] if c6 else next(iter(opts.values()))[1]
            qs.append({'digits': d, 'ask': c < tau, 'confidence': c, 'options': [
                with_ja({'prefix': str(self.code6[h])[:d], 'label': self.label6(h, t), 'code': str(self.code6[h]), 'probabilityMass': q},
                        labelJa=ja_option_label(self.label6(h, t, True), self.label6(h, 1, True) if t == 2 else '')) for h, q in opts.values()]})
        out['questions'] = qs
        return out

    # 応答（国の木）-----------------------------------------------------------------------------------------
    def respond(self, tr, six, top, leaf, wide, cpool, fixed=0, skip=(), ja=False, confirm=False, guided=False, attr_mode='wsoft', asked_attrs=(), h6_out=None):
        """上位の候補（葉の番号。点は leaf）→ 応答の欄。fixed は呼び手がもう答えた段の数（prefix の桁 ÷ 2）。wide は質問を作る広い候補、cpool は確度の式の m2 を数える広い候補（calib2 の pool 件）。
        six は、6 桁の確度（prefix の無い応答で、6 桁を hs6 で決めるとき）。あれば 2・4・6 桁の段の確度はこれにし、8・10 桁の段は 6 桁の確度を超えないようにする。"""
        temp, tau, lp = self.man['temp'], self.man['tau'], tr.leaf_path
        out = {}
        if not len(top):
            return out
        first, best = int(top[0]), float(leaf[top[0]])
        soft = lambda idx: (lambda w: w / w.sum())(np.exp((leaf[idx].astype(np.float64) - best) / temp))

        def label(lf, t):
            v = self.labels if t < 3 else tr.labels
            j = (self.offs[t] if t < 3 else (tr.n_fine[0] if t == 4 else 0)) + int(lp[lf, t])
            return v[j] if j < len(v) else ''
        label_ja = lambda lf, t: self.labels_ja[self.offs[t] + lp[lf, t]] if self.labels_ja and t < 3 else ''     # 8・10 桁の段には日本語が無い
        desc = lambda lf: ' > '.join(x for x in (label(lf, t) for t in range(LEVELS)) if x)
        desc_ja = lambda lf: join_nonempty([label_ja(lf, t) for t in range(3)])
        with_ja = lambda d, **kv: {**d, **{k: v for k, v in kv.items() if v}}         # 日本語の欄は、文があるときだけ足す
        units = lambda lf: {} if tr.units_of(lf) is None else {'units': tr.units_of(lf)}
        code = lambda lf: str(tr.codes[lf])
        p = soft(top)
        # 段 t の確度 = σ(a + b·logit(m) + c·1 位の点 + d·答えた段の数)。m は、候補の確率のうち 1 位と同じ節の分
        calib = self.ja['calib'] if ja else (tr.calib or self.calib)
        mass = lambda idx, pr: [float(pr[lp[idx, t] == lp[first, t]].sum()) for t in range(LEVELS)]
        conf = None
        if calib:
            c2 = (tr.calib2 or self.calib2) if (not fixed and not ja and len(cpool)) else None
            conf = level_conf(c2['coef'], mass(top, p), mass(cpool, soft(cpool)), best, fixed) if c2 else \
                level_conf([r + [0.0] for r in calib[1 if fixed else 0]], mass(top, p), None, best, fixed)
            if six:
                conf[:3] = list(six)
                conf[3] = min(conf[3], conf[2])
                conf[4] = min(conf[4], conf[3])
        out['hsCode'] = with_ja({'code': code(first), 'description': desc(first)}, descriptionJa=desc_ja(first))
        out['sixDigit'] = code(first)[:6]
        out['confidenceScore'] = conf[4] if conf else float(p[0])
        if conf:
            out['sixDigitConfidence'] = conf[2]
        if tr.duty:
            out['dutyRate'] = tr.duty_rate(first)
        out.update(units(first))
        out['alternates'] = [with_ja({'code': code(i), 'description': desc(i), 'probabilityMass': float(q), 'dutyRate': tr.duty_rate(i), **units(i)}, descriptionJa=desc_ja(i)) for i, q in zip(top[1:], p[1:])]
        qs = out['questions'] = []
        schema = tr.attr_schema
        if guided and schema is not None:
            wt = np.asarray(wide)[:int(schema.get('poolSize', 50))]
            pw = soft(wt)
            shortlist = int(schema.get('shortlist', 5))
            if h6_out is not None and fixed < 3 and len(wt):
                p6_map = {}
                for i, q in zip(wt, pw):
                    h = int(lp[int(i), 2])
                    p6_map[h] = p6_map.get(h, 0.0) + float(q)
                probs = list(p6_map.items())
                top1_h, top1_mass = probs[0]
                h6_out.append({
                    'probs': probs,
                    'top1_h': top1_h,
                    'conf6': conf[2] if conf else top1_mass,
                    'ask': (conf[2] < tau or conf[4] < tau) if conf else (top1_mass < tau),
                    'shortlist': shortlist,
                })
            emitted = False
            # Stage 1: 属性の質問（最初の 1 回だけ）。skip つき（6 桁の「どれでもない」のあと）は挟まない
            if fixed == 0 and not asked_attrs and not skip and len(wt) > 1:
                ba = pick_best_ig(wt, pw, tr.leaf_attr, schema, asked_attrs, attr_mode)
                if ba is not None:
                    d = schema['attrs'][ba['attr_idx']]
                    options = [{'value': d['values'][v]['id'], 'label': d['values'][v]['label'], 'labelJa': d['values'][v]['labelJa'], 'probabilityMass': float(ba['mass'][v])} for v in ba['shown']]
                    if ba['other']:
                        options.append({'value': [d['values'][v]['id'] for v in ba['other']], 'isOther': True, 'label': 'Other', 'labelJa': 'その他',
                                        'probabilityMass': float(sum(ba['mass'][v] for v in ba['other']))})
                    c = conf[4] if conf else float(pw[0])
                    qs.append({'kind': 'attribute', 'attr': d['name'], 'prompt': d['prompt'], 'promptJa': d['promptJa'], 'informationGain': ba['ig'], 'ask': c < tau, 'confidence': c, 'options': options})
                    emitted = True
            # Stage 2: 6 桁（合計確率質量降順・1 位保護・最大 5 択・差分の文つき）
            if not emitted and fixed < 3:
                reps, more = rank_single_h6(wt, pw, lambda lf: code(lf)[:6], shortlist)
                if len(reps) > 1:
                    seqs = [[x for x in (label(lf, t) for t in range(3)) if x] for _, lf, _ in reps]
                    seqs_ja = [[x for x in (label_ja(lf, t) for t in range(3)) if x] for _, lf, _ in reps]
                    c = conf[2] if conf else reps[0][2]
                    q6 = {'kind': 'heading6', 'digits': 6, 'prompt': 'Which 6-digit product category best matches?', 'promptJa': '最も近い製品区分（6桁）はどれですか？',
                          'ask': (conf[2] < tau or conf[4] < tau) if conf else reps[0][2] < tau, 'confidence': c,
                          'options': [with_ja({'prefix': c6, 'label': label(lf, 2), 'diffLabel': diff, 'code': code(lf), 'probabilityMass': q, 'dutyRate': tr.duty_rate(lf)},
                                              labelJa=ja_option_label(label_ja(lf, 2), label_ja(lf, 1)), diffLabelJa=dja if sja else None)
                                      for (c6, lf, q), diff, sja, dja in zip(reps, diff_labels(seqs), seqs_ja, diff_labels(seqs_ja))]}
                    if more:                                                          # 5 択のどれでもないとき用: この skip を付けて呼び直すと、次の候補が出る
                        q6['noneOfThese'] = {'label': 'None of these', 'labelJa': 'どれでもない', 'skip': list(skip) + [r[0] for r in reps]}
                    qs.append(q6)
                    emitted = True
            # Stage 3（木の目録に decode の印が無い国。米国の小包・前の 1 つの一式）: v0.7.0 と同じ（上位 5 葉・どれでもないは無し）
            if not emitted and fixed < 5 and not tr.hs6:
                leaves5 = wt[:shortlist]
                if len(leaves5) > 1:
                    seqs = [[x for x in (label(int(lf), t) for t in range(LEVELS)) if x] for lf in leaves5]
                    c = conf[4] if conf else float(pw[0])
                    qs.append({'kind': 'leaf10', 'digits': 10, 'prompt': 'Which specific 10-digit item description matches?', 'promptJa': '最も近い詳細な品目（10桁）はどれですか？',
                               'ask': c < tau, 'confidence': c,
                               'options': [{'prefix': code(int(lf)), 'label': label(int(lf), 4), 'diffLabel': diff, 'code': code(int(lf)), 'probabilityMass': float(q), 'dutyRate': tr.duty_rate(int(lf))}
                                           for lf, q, diff in zip(leaves5, pw, diff_labels(seqs))]})
            # Stage 3（hs6 の木。EU）: 決まった頭の桁（6 桁。8 桁を答えたあとは 8 桁）の下の葉の全部から。8 桁の節が 2 つ以上で葉が 5 つを超えるなら、8 桁を先に聞く
            if not emitted and fixed < 5 and tr.hs6:
                c1 = code(first)
                six_leaves = np.flatnonzero(np.char.startswith(tr.codes, c1[:6]))
                ask8 = fixed < 4 and len(six_leaves) > shortlist and (lp[six_leaves, 3] != lp[six_leaves[0], 3]).any()
                cands = pick(leaf, len(leaf), np.char.startswith(tr.codes, c1[:8 if fixed >= 4 else 6]))
                reps = []                                                             # (代表の葉, 確率の合計)。8 桁なら 8 桁の節ごと（代表は点の一番高い葉）
                for x, q in zip(cands, soft(cands)):
                    y = next((y for y in reps if ask8 and lp[y[0], 3] == lp[x, 3]), None)
                    if y:
                        y[1] += float(q)
                    else:
                        reps.append([int(x), float(q)])
                more = len(reps) > shortlist
                reps = reps[:shortlist]
                if len(reps) > 1 or more:
                    t, d = (3, 8) if ask8 else (4, 10)
                    seqs = [[x for x in (label(lf, u) for u in range(t + 1)) if x] for lf, _ in reps]
                    c = conf[t] if conf else reps[0][1]
                    q = {'kind': 'heading8', 'digits': 8, 'prompt': 'Which 8-digit subheading best matches?', 'promptJa': '最も近い 8 桁の区分はどれですか？'} if ask8 else \
                        {'kind': 'leaf10', 'digits': 10, 'prompt': 'Which specific 10-digit item description matches?', 'promptJa': '最も近い詳細な品目（10桁）はどれですか？'}
                    q['ask'] = (conf[3] < tau or conf[4] < tau) if (ask8 and conf) else c < tau     # 8 桁の質問は、8 桁か 10 桁の確度が低いとき聞く
                    q['confidence'] = c
                    q['options'] = [{'prefix': code(lf)[:d], 'label': label(lf, t), 'diffLabel': diff, 'code': code(lf), 'probabilityMass': pq, 'dutyRate': tr.duty_rate(lf)}
                                    for (lf, pq), diff in zip(reps, diff_labels(seqs))]
                    if more:
                        q['noneOfThese'] = {'label': 'None of these', 'labelJa': 'どれでもない', 'skip': list(skip) + [code(lf)[:d] for lf, _ in reps]}
                    qs.append(q)
            return out
        # 質問: 確度が tau より低い最初の段 t0 を聞く（自信のある段は飛ばす）。候補は、1 位と t0 の上まで同じ葉のうち、点の高い QN 葉。その候補の頭の桁が分かれる最初の段が質問になる。
        # どの段も確度が tau 以上のとき（と、合わせ込みの無い一式）は、広い候補（上位 QN 葉）が分かれる最初の段。確率は、候補の中での割合
        split = lambda pool, start: next((t for t in range(start, LEVELS) if (lp[pool, t] != lp[first, t]).any()), None)
        focus = None
        t0 = next((t for t in range(min(fixed, LEVELS), LEVELS) if conf[t] < tau), None) if conf and not confirm else None      # confirm: 自信のある段も飛ばさず、上の段から順に聞く
        if t0 is not None:
            pool = np.asarray(wide) if t0 == 0 else pick(leaf, QN, lp[:, t0 - 1] == lp[first, t0 - 1])
            t = split(pool, t0)
            focus = (t, pool) if t is not None else None
        if focus is None:
            t = split(np.asarray(wide), 0)
            focus = (t, np.asarray(wide)) if t is not None else None
        if focus:
            t, pool = focus
            opts = {}
            for i, q in zip(pool, soft(pool)):
                o = opts.setdefault(int(lp[i, t]), [int(i), 0.0])
                o[1] += float(q)
            c = conf[t] if conf else next(iter(opts.values()))[1]
            qs.append({'digits': 2 * t + 2, 'ask': c < tau, 'confidence': c, 'options': [
                with_ja({'prefix': code(i)[:2 * t + 2], 'label': label(i, t), 'code': code(i), 'probabilityMass': q, 'dutyRate': tr.duty_rate(i)},
                        labelJa=ja_option_label(label_ja(i, t), label_ja(i, 1) if t == 2 else '')) for i, q in opts.values()]})
        return out

    def attr_req(self, item, tr):
        """要求の questionMode・attrs → (誘導の質問か, 答えた属性, 属性の絞り込み)。属性表は国の木ごと。"""
        q_mode = item.get('questionMode')
        if q_mode is None or q_mode == 'guided':
            guided = tr.attr_schema is not None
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
                if tr.attr_schema is None:
                    raise ValueError('この一式には属性表がない')
                by_name = {d['name']: (i, d) for i, d in enumerate(tr.attr_schema['attrs'])}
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
        return guided, asked_attrs, attr_filters

    def classify(self, item, k=5):
        """入力の 1 件（name・material・categories・description・prefix・skip・attrs・questionMode・attrMode・tariff）→ 応答。
        tariff は国の名前（"us"・"eu"）か、名前の並び（国ごとの答えを "tariffs" に入れる）。無ければ、小包が 1 つならそれ、無ければ 6 桁だけの答え。"""
        if not isinstance(item, dict):
            raise ValueError('text か name が要る')
        text, lex = build(item)
        prefix = '' if item.get('prefix') is None else item['prefix']
        if not (isinstance(prefix, str) and (prefix == '' or prefix.isascii() and prefix.isdigit() and len(prefix) in (2, 4, 6, 8, 10))):
            raise ValueError('prefix は 2・4・6・8・10 桁の数字')
        skip = [] if item.get('skip') is None else item['skip']
        if not (isinstance(skip, list) and all(isinstance(c, str) and c.isascii() and c.isdigit() and len(c) in (2, 4, 6, 8, 10) for c in skip)):
            raise ValueError('skip は 2・4・6・8・10 桁の数字の並び')
        attr_mode = 'wsoft' if item.get('attrMode') is None else item['attrMode']
        if attr_mode not in ('wsoft', 'soft', 'hard'):
            raise ValueError(f'不明な attrMode: {attr_mode}')
        tv = item.get('tariff')
        named, multi = tv is not None, isinstance(tv, list)
        if tv is None:
            trees = [t for t in [self.default_tree()] if t is not None]
        elif isinstance(tv, str):
            trees = [self.tree(tv)]
        elif isinstance(tv, list) and tv:
            trees = []
            for x in tv:
                if not isinstance(x, str):
                    raise ValueError('tariff は国の名前か、名前の並び')
                t = self.tree(x)
                if t not in trees:
                    trees.append(t)
        else:
            raise ValueError('tariff は国の名前か、名前の並び')
        rd = self.read(text, lex)
        cand = self.six(rd, prefix, skip)
        c6 = self.six_conf(cand) if not prefix and not rd['ja'] else None             # 6 桁の確度の係数は、prefix の無い応答だけ（日本語用の 2 つ目の層で読んだ入力には使わない）
        ja6 = is_ja(lex, JA6_SHARE)
        o = self.respond6(cand, k, len(prefix) // 2, c6) if not trees else {}
        outs = {}
        h6_parts = []
        all_guided = True
        for tr in trees:
            guided, asked_attrs, attr_filters = self.attr_req(item, tr)
            pool_size = max(QN, int(tr.attr_schema.get('poolSize', 50))) if guided else QN
            c2 = tr.calib2 or self.calib2
            cal = int(c2['pool']) if (c2 and not prefix) else 0                       # 確度の式が広い候補を使う一式では、その数まで取る
            hs6 = self.by_core(tr, ja6)
            top, leaf = self.score(rd, tr, hs6, max(k, pool_size, cal), prefix, skip, attr_filters, attr_mode)
            t = {'codes': [str(tr.codes[i]) for i in top[:k]], 'scores': [float(leaf[i]) for i in top[:k]], 'htsRelease': tr.release}
            all_guided = all_guided and guided
            six = c6 if hs6 else None
            # 属性の答え・8 桁からの skip で葉を絞ったときと、コアの 1 位の 6 桁が国の表に無いときは、残った葉から出し直す（絞る前の確度を、別の 6 桁に付けない）
            if six and self.hs6 and len(top) and (attr_filters or any(len(x) > 6 for x in skip) or tr.leaf_path[top[0], 2] != cand[1][0]):
                six = self.six_conf(six_of_leaves(leaf, tr.leaf_path[:, 2], self.n_nodes[2]))
            t.update(self.respond(tr, six, top[:k], leaf, top[:max(k, pool_size)], top[:cal], len(prefix) // 2, skip, rd['ja'],
                                  item.get('confirm') is True, guided, attr_mode, asked_attrs, h6_out=h6_parts))
            if multi:
                outs[tr.id] = t
            else:
                if named or self.core_id:                                             # 国の名前は、要求が挙げたときと分けた形のときに足す
                    t['tariff'] = tr.id
                o = t
        if multi:                                                                     # 国ごとの答えと、共通の 6 桁の欄、および 6 桁確定前の共通質問（U_noattr_maxp。noneOfThese 対応前提）
            shared_qs = []
            if len(trees) >= 2 and len(prefix) < 6 and all_guided and len(h6_parts) == len(trees):
                shortlist = min(p['shortlist'] for p in h6_parts)
                shown, more = rank_multi_h6_maxp(h6_parts, lambda h: str(self.code6[h]), shortlist)
                if len(shown) > 1:
                    seqs = [[x for x in (self.label6(h, t) for t in range(3)) if x] for h, _ in shown]
                    seqs_ja = [[x for x in (self.label6(h, t, True) for t in range(3)) if x] for h, _ in shown]
                    with_ja = lambda d, **kv: {**d, **{fk: fv for fk, fv in kv.items() if fv}}
                    q6 = {
                        'kind': 'heading6',
                        'digits': 6,
                        'prompt': 'Which 6-digit product category best matches?',
                        'promptJa': '最も近い製品区分（6桁）はどれですか？',
                        'ask': any(p['ask'] for p in h6_parts),
                        'confidence': min(p['conf6'] for p in h6_parts),
                        'options': [
                            with_ja({'prefix': str(self.code6[h]), 'label': self.label6(h, 2), 'diffLabel': diff, 'probabilityMass': q},
                                    labelJa=ja_option_label(self.label6(h, 2, True), self.label6(h, 1, True)),
                                    diffLabelJa=dja if (sja and dja) else None)
                            for (h, q), diff, sja, dja in zip(shown, diff_labels(seqs), seqs_ja, diff_labels(seqs_ja))
                        ],
                    }
                    if more:
                        q6['noneOfThese'] = {'label': 'None of these', 'labelJa': 'どれでもない', 'skip': list(skip) + [str(self.code6[h]) for h, _ in shown]}
                    shared_qs.append(q6)
            o = {'tariffs': outs, 'questions': shared_qs}
            if len(cand[1]):
                o['sixDigit'] = str(self.code6[cand[1][0]])
            if c6:
                o['sixDigitConfidence'] = c6[2]
        if rd['ja']:
            o['reader'] = 'ja'                                                        # 2 つ目の層（日本語）で読んだ印
        return o


def toy_words():
    """語 9 つ・節 5 つ・代表 2 つの小さな部品（rs/src/words.rs の試験の toy と同じもの）"""
    def keys(ws):
        v = sorted((zlib.crc32(w.encode()) >> 8, i) for i, w in enumerate(ws))
        return np.array([c for c, _ in v], np.uint32), [i for _, i in v]
    (h, hi), (t, ti) = keys(['steel', 'bolt', '綿の', 'steel hex']), keys(['zinc', 'hex bolt', 'schlauch', 'シャツ', 'резина'])
    c, r = np.arange(W_DIM), np.arange(7)[:, None]
    q = (np.array(hi)[:, None] * 3 + c * (c + 1)) % 4
    n4 = (r * 7 + c * 5 + r * c) % 15 + 1
    S = {'w.head': h, 'w.vec': (q[:, 0::4] | q[:, 1::4] << 2 | q[:, 2::4] << 4 | q[:, 3::4] << 6).astype(np.uint8), 'w.code': np.array([[40 * i + 10, 30 * i + 5] for i in hi], np.uint8),
         'w.tail': t, 'w.to': np.array([i % 7 | (i + 1) % 8 << 13 for i in ti], np.uint16),
         'w.node4': (n4[:, 0::2] | n4[:, 1::2] << 4).astype(np.uint8), 'w.node.s': np.arange(1, 8, dtype=np.float32) * np.float32(0.01), 'w.node.b': np.arange(5, dtype=np.float32) * np.float32(0.1) - np.float32(0.2)}
    return Words({'words': {'w': 0.7, 'idf': [1.0, 1.01], 'scale': [0.001, 1.02], 'force': [0.5, 1.5], 'tidf': 9.0}}, S.__getitem__, 5)


# (文, 文のベクトルの 1・2・128 番目, 節の点)。rs/src/words.rs の試験 same_as_py と同じ
TOY_WORDS = [
    ('title: Steel hex bolts | description: a zinc steel bolt, M8', [-0.11709, 0.56480, -0.32667], [0.10492, 3.02559, -0.86449, 0.28499, 3.98441]),
    ('綿のシャツ steel', [-0.32731, 2.29320, -1.64033], [0.36395, 0.12236, 7.24442, 22.17387, -4.40959]),
    ('Schlauch aus резина, steel', [4.21953, -0.14286, -3.79152], [-0.56294, 7.74535, 7.09649, -1.66819, 43.69258]),
    ('title: БОЛТ Kautschuk schlauch | description: zinc zinc bolt резина', [2.24282, -0.14541, -1.94640], [-0.26577, 3.03542, 6.26771, 1.21919, 19.35391]),
    ('unknown steel words in a long text about something else', [-0.00036, 0.00012, -0.00036], [-0.13975, -0.06995, -0.00003, 0.07013, 0.14000]),
]


def demo_words():
    assert word_terms("Men's 100% cotton T-shirts, 5.5 oz") == ['men', '100%', 'men 100%', 'cotton', '100% cotton', 'shirt', 'cotton shirt', '5.5', 'shirt 5.5', 'oz', '5.5 oz']
    assert word_terms('a 5. x2 b glass 3.a 7%%') == ['5', 'x2', '5 x2', 'glass', 'x2 glass', '3', 'glass 3', '7%', '3 7%']
    assert word_terms('Hose clamps stainless 12345678') == ['hose', 'clamp', 'hose clamp', 'stainless', '^stain', 'nless$', 'clamp stainless', '12345678', 'stainless 12345678']
    assert word_terms('Café ﬁt ＡＢＳ Μπλούζα Памучна綿Tシャツ 灯') == ['cafe', 'fit', 'cafe fit', 'abs', 'fit abs', 'μπλουζα', '^μπλου', 'λουζα$', 'abs μπλουζα', 'памучна', '^памуч', 'мучна$', 'μπλουζα памучна', '綿', 'シャ', 'ャツ', 'シャツ', '灯']
    assert word_terms('Ti\xadtel Kunst\u200bstoff MİKROFON sách tiếng tħin') == ['titel', 'kunststoff', '^kunst', 'stoff$', 'titel kunststoff', 'mikrofon', '^mikro', 'rofon$', 'kunststoff mikrofon', 'sach', 'mikrofon sach', 'tieng', 'sach tieng', 'thin', 'tieng thin']
    assert list(word_ids('title: steel bolt | description: a steel hex bolt').values()) == [True] * 3 + [False] * 3 and len(word_ids('綿' * (W_CAP + 5))) == 2
    w = toy_words()
    for text, h, p in TOY_WORDS:
        t = w.read(text)
        got = [*t[[0, 1, 127]], *w.add(t, 0, 1), *w.add(t, 1, 4)]
        assert np.allclose(got, [*h, *p], rtol=2e-5, atol=2e-5), (text, got)
    assert w.read('unknown things only') is None and w.read('') is None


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
    # 国の木: 6 桁ごとの LSE・上位の選び方・確度の式（Rust の group_lse・pick・level_conf と同じ決まり）
    gx = np.array([0.0, -1.0, -np.inf, 2.0], np.float32)
    gm, gs = group_lse(gx, np.array([0, 0, 1, 2]), 4)
    assert list(gm[:3]) == [0.0, -np.inf, 2.0] and abs(gs[0] - (1 + math.exp(-1))) < 1e-12 and gs[1] == 0 and gm[3] == -np.inf
    ss, sh = six_of_leaves(gx, np.array([0, 0, 1, 2]), 4)                             # 葉の無い 6 桁・全部外した 6 桁は、候補に入らない
    assert list(sh) == [2, 0] and ss[0] == 2.0 and abs(ss[1] - math.log(1 + math.exp(-1))) < 1e-6
    assert list(pick(np.array([1.0, 3.0, 3.0, -np.inf], np.float32), 3)) == [1, 2, 0]
    assert list(pick(np.array([1.0, 3.0, 3.0, -np.inf], np.float32), 5, np.array([True, False, True, True]))) == [2, 0]
    lc = level_conf([[0.0, 1.0, 0.0, 0.0, 0.0]] * 5, [0.9, 0.8, 0.7, 0.6, 0.5], None, 0.0, 2)
    assert lc[:2] == [1.0, 1.0] and abs(lc[4] - 0.5) < 1e-9 and lc[2] >= lc[3] >= lc[4]
    # 目録の印（decode）と、語の多い文での λ の倍率（lamLong）: Rust の test_decode_hs6・test_lam_long と同じ値
    assert not decode_hs6({}) and decode_hs6({'decode': 'hs6'})
    lam5 = np.array([1, 2, 3, 4, 5], np.float32)
    ll = lam_long_of({'lamLong': {'terms': 20, 'mul': 1.5}})
    assert lam_long_of({}) is None and ll == (20, 1.5)
    assert list(lam_of(lam5, None, 99, False)) == list(lam_of(lam5, ll, 19, False)) == list(lam_of(lam5, ll, 99, True)) == [1, 2, 3, 4, 5]
    assert list(lam_of(lam5, ll, 20, False)) == [1.5, 3.0, 4.5, 6.0, 7.5]
    for fn, bad in [(decode_hs6, {'decode': 'hs8'})] + [(lam_long_of, {'lamLong': x}) for x in ({'terms': 0, 'mul': 1.5}, {'terms': 20, 'mul': -1.0}, {'terms': 20, 'mul': '1.5'}, {'terms': 20}, [20, 1.5])]:
        try:
            fn(bad)
        except ValueError:
            continue
        raise SystemExit(f'おかしい目録を見逃した: {bad}')
    demo_words()
    # 読み手に渡す前の直し（Rust の widen・calm と同じ決まり）
    for a, b in (('title: STEEL BOLT M8 | material: 100% STEEL', 'title: steel bolt m8 | material: 100% steel'), ('title: ｽﾃﾝﾚｽ製 ﾎﾞﾙﾄ（ＰＣ用）', 'title: ステンレス製 ボルト（ＰＣ用）'), *((t, t) for t in ('title: USB cable', 'title: PLASTIC CASE ケース', 'title: TV', ''))):
        assert plain(a) == b, a
    # 6 桁候補の合計確率降順（sum6）と複数国 max_p6 統合・1 位保護
    s_codes = ['300001', '300002', '300002', '300003', '300003', '300004', '300005', '300006', '300007']
    s_reps, s_more = rank_single_h6(list(range(len(s_codes))), [0.06, 0.15, 0.15, 0.14, 0.14, 0.10, 0.09, 0.09, 0.08], lambda i: s_codes[i], 5)
    assert s_more and [r[0] for r in s_reps] == ['300002', '300003', '300004', '300005', '300001'] and abs(s_reps[0][2] - 0.30) < 1e-12
    assert rank_single_h6([0], [1.0], lambda _: '300001', 5) == ([], False)
    m_codes = ['100001', '100002', '100003', '100005', '100006', '200001']
    m_us = {'probs': [(0, 0.30), (1, 0.24), (2, 0.24), (3, 0.14), (4, 0.08)], 'top1_h': 0}
    m_eu = {'probs': [(1, 0.31), (2, 0.31), (5, 0.30), (4, 0.08)], 'top1_h': 5}
    m_shown, m_more = rank_multi_h6_maxp([m_us, m_eu], lambda h: m_codes[h], 5)
    assert m_more and [m_codes[h] for h, _ in m_shown] == ['100002', '100003', '100001', '200001', '100005']
    assert all(0.0 < q <= 1.0 for _, q in m_shown) and sum(q for _, q in m_shown) <= 1.0 + 1e-12
    m2_codes = ['111111', '222222', '100001', '100002', '100003', '100004', '100005']
    m2_us = {'probs': [(0, 0.05), (2, 0.20), (3, 0.20), (4, 0.19), (5, 0.18), (6, 0.18)], 'top1_h': 0}
    m2_eu = {'probs': [(1, 0.05), (2, 0.20), (3, 0.20), (4, 0.19), (5, 0.18), (6, 0.18)], 'top1_h': 1}
    m2_shown, m2_more = rank_multi_h6_maxp([m2_us, m2_eu], lambda h: m2_codes[h], 5)
    assert m2_more and {'111111', '222222'}.issubset({m2_codes[h] for h, _ in m2_shown})
    print('demo ok')


def main():
    ap = argparse.ArgumentParser(description='zeiban: 商品の文から HS の 6 桁と、国の関税表の 8・10 桁を出す（標準入力に 1 行 1 件の JSON）')
    ap.add_argument('bundle', help='zeiban.bin と zeiban.json のあるフォルダ。demo と書くと自己確認だけ')
    ap.add_argument('encoder', nargs='?', help='transformers で読むエンコーダのフォルダ（3 層の読み手の古い一式だけ。いまの一式では要らない）')
    ap.add_argument('-k', type=int, default=5, help='上位の件数')
    a = ap.parse_args()
    if a.bundle == 'demo':
        return demo()
    z = Zeiban(a.bundle, a.encoder)
    for line in sys.stdin:
        if line.strip():
            try:                                            # 不正な行で止まらない: その行の代わりに {"error": 理由} を返して、次の行へ
                o = z.classify(json.loads(line), a.k)
            except MissingTariff as e:                      # 国の小包が無い: 呼び手が取って置けば、次の要求で読む
                o = {'error': str(e), 'missingTariff': e.id}
            except Exception as e:
                o = {'error': str(e) or type(e).__name__}
            print(json.dumps(o, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
