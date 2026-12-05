# 速さを測るための公開してよい入力を作る: 一式の中の HTS の品名（USITC の公式の文字）から、葉を等間隔に 64 個取り、
# 偶数番めは短い文（4 桁の項の品名＋いちばん深い品名）、奇数番めは長い文（章から 10 桁までの品名をつないだもの）を name にする。
# 実務の入力の長さの幅に寄せるため。評価用の品は使わない。
# 使い方: python3 make_inputs.py <一式のフォルダ> > inputs.jsonl
import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
man = json.loads((d / 'zeiban.json').read_text())
raw = (d / 'zeiban.bin').read_bytes()
sec = lambda k: raw[man['sections'][k]['offset']:man['sections'][k]['offset'] + man['sections'][k]['size']]
labels = sec('label').decode('utf-8').split('\n')
n = man['n_nodes']
offs = [sum(n[:t]) for t in range(5)]
lp = memoryview(sec('leaf_path')).cast('H')
for i, leaf in enumerate(range(0, n[4], n[4] // 64)[:64]):
    parts = [x for x in (labels[offs[t] + lp[leaf * 5 + t]] for t in range(5)) if x]
    if i % 2 == 0:
        parts = [parts[1], parts[-1]] if len(parts) > 2 else parts[-2:]
    print(json.dumps({'name': ' '.join(parts)}, ensure_ascii=False))
