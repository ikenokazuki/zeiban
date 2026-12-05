# 速さとメモリを測る: python bench_wasmtime.py <zeiban_wasm.py のフォルダ> <zeiban.wasm> <一式のフォルダ> [cache] < inputs.jsonl > 応答.jsonl（統計は stderr に 1 行）
import json
import resource
import sys
import time

sys.path.insert(0, sys.argv[1])
from zeiban_wasm import Zeiban  # noqa: E402

t0 = time.perf_counter()
z = Zeiban(sys.argv[2], sys.argv[3], cache=len(sys.argv) > 4)
load = time.perf_counter() - t0
lines = [l for l in sys.stdin if l.strip()]
ts, out = [], []
for line in lines:
    t = time.perf_counter()
    try:
        o = z.classify(json.loads(line))
    except Exception as e:
        o = {'error': str(e)}
    ts.append(time.perf_counter() - t)
    out.append(json.dumps(o, ensure_ascii=False, separators=(',', ':')))
sys.stdout.write('\n'.join(out) + '\n')
ts.sort()
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20 if sys.platform == 'darwin' else 1 << 10)
q = lambda p: round(1e3 * ts[min(len(ts) - 1, int(p * len(ts)))], 1)
print(json.dumps({'runtime': 'wasmtime-py', 'load_ms': round(1e3 * load, 1), 'n': len(ts), 'median_ms': q(0.5), 'p95_ms': q(0.95), 'max_ms': q(1.0), 'maxrss_mb': round(rss, 1)}), file=sys.stderr)
