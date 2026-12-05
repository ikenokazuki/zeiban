# 同じ入力で、実行系ごとの速さ・メモリ・答えを比べる（標準ライブラリだけ）。
#   python run.py --bin <zeiban の実行ファイル> --bundle <一式のフォルダ> --wasm <zeiban.wasm> --mjs <js/zeiban.mjs> --wpy <wasmtime の入った python> --out <出力のフォルダ>
# 出すもの: <out>/stats.json と、標準出力の Markdown の表。応答は <out>/*.jsonl。
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MB = (1 << 20) if sys.platform == 'darwin' else (1 << 10)      # ru_maxrss の単位: macOS はバイト、Linux は kB


def run(cmd, out, env=None):
    """コマンドを inputs.jsonl で回す → (stderr の最後の行, 常駐メモリの最大 MB)。"""
    with open(HERE / 'inputs.jsonl', 'rb') as fi, open(out, 'wb') as fo:
        p = subprocess.Popen([str(c) for c in cmd], stdin=fi, stdout=fo, stderr=subprocess.PIPE, env={**os.environ, **(env or {})})
        err = p.stderr.read().decode('utf-8', 'replace')
        _, status, ru = os.wait4(p.pid, 0)
    if status:
        raise SystemExit(f'失敗: {cmd}\n{err[-2000:]}')
    return (err.strip().splitlines() or [''])[-1], round(ru.ru_maxrss / MB, 1)


def q(v, p):
    v = sorted(v)
    return round(v[min(len(v) - 1, int(p * len(v)))], 1)


def native(a, name, env=None):
    _, rss = run([a.bin, a.bundle, 'bench'], a.out / f'{name}_bench.json', env)
    b = json.loads((a.out / f'{name}_bench.json').read_text())
    ms = [u / 1e3 for _, u in b['items']]
    run([a.bin, a.bundle], a.out / f'{name}.jsonl', env)
    tok = [t for t, _ in b['items']]
    return {'runtime': f"native（{b['path']}・{b['threads']} スレッド）", 'path': b['path'], 'load_ms': round(b['load_ms'], 1), 'n': len(ms), 'median_ms': q(ms, 0.5), 'p95_ms': q(ms, 0.95),
            'max_ms': q(ms, 1.0), 'maxrss_mb': rss, 'tokens': {'median': q(tok, 0.5), 'p95': q(tok, 0.95)}}


def load(p):
    return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]


def digest(rows):
    return hashlib.sha256('\n'.join(json.dumps(r, sort_keys=True, ensure_ascii=False, separators=(',', ':')) for r in rows).encode('utf-8')).hexdigest()


def agree(a, b):
    """(1 位の 10 桁が同じ件数, 上位 5 件の並びが同じ件数, 最初の質問の種類が同じ件数, 確度の差の最大)。"""
    kind = lambda o: ((o.get('questions') or [{}])[0]).get('kind')
    return {'n': len(a), 'top1': sum(x['codes'][0] == y['codes'][0] for x, y in zip(a, b)), 'top5': sum(x['codes'] == y['codes'] for x, y in zip(a, b)),
            'question': sum(kind(x) == kind(y) for x, y in zip(a, b)), 'max_conf_diff': round(max(abs(x['confidenceScore'] - y['confidenceScore']) for x, y in zip(a, b)), 6)}


def main():
    ap = argparse.ArgumentParser()
    for k in ('bin', 'bundle', 'wasm', 'mjs', 'wpy', 'out'):
        ap.add_argument(f'--{k}', type=Path, required=True)
    a = ap.parse_args()
    a.out = a.out.resolve()                                    # wasmtime の置き場は、絶対パスでないと受け付けない
    a.out.mkdir(parents=True, exist_ok=True)
    rows = [native(a, 'native')]
    if rows[0]['path'] != 'portable':
        rows.append(native(a, 'portable', {'ZEIBAN_PORTABLE': '1'}))
    s, rss = run(['node', HERE / 'bench_node.mjs', a.mjs, a.wasm, a.bundle], a.out / 'node.jsonl')
    rows.append({**json.loads(s), 'maxrss_mb': rss, 'runtime': 'WebAssembly（' + json.loads(s)['runtime'] + '）'})
    cache = {'XDG_CACHE_HOME': str(a.out / 'cache'), 'HOME': str(a.out / 'cache')}      # wasmtime の置き場を空から始める（1 回目 = 置き場なし、2 回目 = 置き場あり）
    for label in ('1 回目', '2 回目'):
        s, rss = run([a.wpy, HERE / 'bench_wasmtime.py', HERE.parent / 'py', a.wasm, a.bundle, 'cache'], a.out / 'wasmtime.jsonl', cache)
        rows.append({**json.loads(s), 'maxrss_mb': rss, 'runtime': f'WebAssembly（Python の wasmtime・{label}）'})
    nat, node, wt = load(a.out / 'native.jsonl'), load(a.out / 'node.jsonl'), load(a.out / 'wasmtime.jsonl')
    res = {'machine': {'system': platform.system(), 'machine': platform.machine(), 'cpus': os.cpu_count(), 'python': platform.python_version()}, 'rows': rows,
           'wasm_same_node_wasmtime': node == wt, 'wasm_digest': digest(node), 'native_digest': digest(nat), 'native_vs_wasm': agree(nat, node)}
    if (a.out / 'portable.jsonl').exists():
        res['portable_digest'], res['portable_vs_wasm'] = digest(load(a.out / 'portable.jsonl')), agree(load(a.out / 'portable.jsonl'), node)
    (a.out / 'stats.json').write_text(json.dumps(res, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    m = res['machine']
    md = [f"### {m['system']} {m['machine']}（{m['cpus']} CPU）", '', f"入力 {rows[0]['n']} 件（トークン数の中央値 {rows[0]['tokens']['median']}・p95 {rows[0]['tokens']['p95']}）", '',
          '| 実行系 | 読み込み ms | 1 件 中央値 ms | p95 ms | 最大 ms | 常駐メモリの最大 MB |', '|---|---|---|---|---|---|']
    md += [f"| {r['runtime']} | {r['load_ms']} | {r['median_ms']} | {r['p95_ms']} | {r['max_ms']} | {r['maxrss_mb']} |" for r in rows]
    md += ['', f"- WebAssembly の応答は Node と wasmtime で同じ: **{res['wasm_same_node_wasmtime']}**（まとめた sha256 `{res['wasm_digest'][:16]}`）",
           f"- native と WebAssembly: {json.dumps(res['native_vs_wasm'], ensure_ascii=False)}（native の sha256 `{res['native_digest'][:16]}`）"]
    if 'portable_vs_wasm' in res:
        md.append(f"- portable と WebAssembly: {json.dumps(res['portable_vs_wasm'], ensure_ascii=False)}（portable の sha256 `{res['portable_digest'][:16]}`）")
    print('\n'.join(md))


if __name__ == '__main__':
    main()
