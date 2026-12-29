// モデルの読み込みと計算。画面を止めないように別のスレッドで動かす。入力した文は、このブラウザの外に出さない
import { load } from './zeiban.mjs';
import { next } from './flow.mjs';

const get = async (url, cache) => {
  const r = await fetch(url, { cache });
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r;
};

async function open() {
  // 目録はいつも新しいものを見る。大きいファイルは、目録の sha256 を付けた名前で取って置き、中身が同じなら取り直さない
  const [wasm, ...mans] = await Promise.all(['zeiban.wasm', 'zeiban.json', 'tariff-us.json', 'tariff-eu.json'].map(async (f) => new Uint8Array(await (await get(f, 'no-cache')).arrayBuffer())));
  const files = mans.map((m) => JSON.parse(new TextDecoder().decode(m))).map(({ file, bytes, sha256 }) => ({ bytes, sha256, url: new URL(`${file}?${sha256.slice(0, 16)}`, location.href).href }));
  const store = await caches.open('zeiban').catch(() => null); // 使えないブラウザ・モードでは、毎回取る
  const kept = await Promise.all(files.map(({ url }) => store?.match(url)));
  const total = files.reduce((s, { bytes }, i) => s + (kept[i] ? 0 : bytes), 0); // 進み具合に出すのは、これから取る分だけ
  let got = 0;
  const bins = await Promise.all(files.map(async ({ url, bytes, sha256 }, i) => {
    const body = (kept[i] ?? (await get(url, 'no-store'))).body.getReader();
    const b = new Uint8Array(bytes);
    let n = 0;
    for (let r; !(r = await body.read().catch(() => ({ done: true }))).done; n += r.value.length) {
      b.set(r.value, n);
      if (!kept[i]) postMessage({ got: (got += r.value.length), total });
    }
    // 途中で切れたもの・ページの入れ替わりで食い違ったもの・置き場で壊れたものは使わない（やり直しで、それだけ取り直す）
    const sum = [...new Uint8Array(await crypto.subtle.digest('SHA-256', b))].map((x) => x.toString(16).padStart(2, '0')).join('');
    if (sum !== sha256) {
      await store?.delete(url);
      throw new Error(`${url}: sha256`);
    }
    if (!kept[i]) await store?.put(url, new Response(b)).catch(() => {}); // 置けなくても、今回は動く
    return b;
  }));
  for (const k of (await store?.keys()) ?? []) if (!files.some((f) => f.url === k.url)) await store.delete(k); // 前の版
  const z = await load(wasm, mans[0], bins[0]);
  z.addTariff(mans[1], bins[1]);
  z.addTariff(mans[2], bins[2]);
  return z;
}

let model; // 初めて使うときに 1 回だけ読む
const answer = async (data) => {
  const z = await (model ??= open());
  return next((r) => z.classify(r), data);
};
onmessage = async ({ data }) => {
  try {
    // だめだったら、読み込みから 1 回だけやり直す（取ってあるファイルは取り直さない）。Safari と同じエンジンでは、ごくまれに計算が途中で止まる
    postMessage({ out: await answer(data).catch(() => {
      model = undefined;
      return answer(data);
    }) });
  } catch (e) {
    model = undefined;
    postMessage({ error: String(e?.message ?? e) });
  }
};
