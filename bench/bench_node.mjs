// 速さとメモリを測る: node bench_node.mjs <zeiban.mjs> <zeiban.wasm> <一式のフォルダ> < inputs.jsonl > 応答.jsonl（統計は stderr に 1 行）
import { readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
const [mjs, wasm, dir] = process.argv.slice(2);
const { load } = await import(pathToFileURL(mjs).href);
const t0 = performance.now();
const z = await load(readFileSync(wasm), readFileSync(`${dir}/zeiban.json`), readFileSync(`${dir}/zeiban.bin`));
const loadMs = performance.now() - t0;
const ts = [];
const out = readFileSync(0, 'utf8').split('\n').filter((l) => l.trim()).map((l) => {
  const t = performance.now();
  let o;
  try { o = z.classify(JSON.parse(l)); } catch (e) { o = { error: String(e?.message ?? e) }; }
  ts.push(performance.now() - t);
  return JSON.stringify(o);
});
writeFileSync(1, `${out.join('\n')}\n`);
ts.sort((a, b) => a - b);
const q = (p) => Math.round(10 * ts[Math.min(ts.length - 1, Math.floor(p * ts.length))]) / 10;
console.error(JSON.stringify({ runtime: `node ${process.version}`, load_ms: Math.round(10 * loadMs) / 10, n: ts.length, median_ms: q(0.5), p95_ms: q(0.95), max_ms: q(1), maxrss_mb: Math.round(process.resourceUsage().maxRSS / 102.4) / 10 }));
