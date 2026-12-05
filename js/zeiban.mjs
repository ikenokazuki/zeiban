#!/usr/bin/env node
// zeiban.wasm を読む小さな包み（Node 18 以上・Bun・Deno・ブラウザ。依存なし）。答えは Rust の実行ファイルと同じ。
//   import { load } from './zeiban.mjs';
//   const z = await load(wasm, manifest, bundle);   // 3 つとも Uint8Array（zeiban.wasm・zeiban.json・zeiban.bin の中身）
//   const r = z.classify({ name: 'Mens crew neck t-shirt', material: '100% cotton' });   // 入力と応答は README の「使い方」と同じ
// npm で入れたとき（zeiban.wasm と一式が隣に入っている）: import { open } from 'zeiban'; const z = await open();
//   別の一式を使うときは open('<一式のフォルダ>')
// コマンドとして: node js/zeiban.mjs [zeiban.wasm] [一式のフォルダ] [k]   （標準入力に 1 行 1 件の JSON → 標準出力に 1 行 1 件の JSON）
//   zeiban.wasm・一式のフォルダを省くと、この包みの隣のものを使う（npm で入れたときは `npx zeiban`。k だけ渡すなら `npx zeiban 3`）
export async function load(wasm, manifest, bundle) {
  const { instance } = await WebAssembly.instantiate(wasm, {});
  const ex = instance.exports;
  // wasm のメモリは伸びると付け替わるので、使うたびに ex.memory.buffer を取り直す
  const put = (b) => {
    const p = ex.zb_alloc(b.length);
    new Uint8Array(ex.memory.buffer, p, b.length).set(b);
    return p;
  };
  const out = () => new TextDecoder().decode(new Uint8Array(ex.memory.buffer, ex.zb_out_ptr(), ex.zb_out_len()));
  const mp = put(manifest);
  const rc = ex.zb_load(mp, manifest.length, put(bundle), bundle.length); // 一式の場所は、wasm の側が持ち続ける
  ex.zb_free(mp, manifest.length);
  if (rc !== 0) throw new Error(`zeiban: ${out()}`);
  const enc = new TextEncoder();
  return {
    /** req: {name, material?, categories?, description?, prefix?, skip?, confirm?, attrs?, questionMode?, attrMode?} → 応答。k は上位の件数（確度は 5 で合わせてある） */
    classify(req, k = 5) {
      const b = enc.encode(JSON.stringify(req));
      const p = put(b);
      const rc = ex.zb_classify(p, b.length, k);
      ex.zb_free(p, b.length);
      const s = out();
      if (rc !== 0) throw new Error(`zeiban: ${s}`);
      return JSON.parse(s);
    },
  };
}

// 一式の 2 つのファイルの場所。dir を省くと、この包みの隣（npm のパッケージに入っている一式）
const bundleFiles = (dir) => (dir ? [`${dir}/zeiban.json`, `${dir}/zeiban.bin`] : [new URL('./zeiban.json', import.meta.url), new URL('./zeiban.bin', import.meta.url)]);

/** Node・Bun・Deno 用: 一式（zeiban.json・zeiban.bin）を読んで load する。dir・wasm を省くと、この包みの隣のものを使う */
export async function open(dir, wasm = new URL('./zeiban.wasm', import.meta.url)) {
  const { readFile } = await import('node:fs/promises');
  const [manifest, bundle] = bundleFiles(dir);
  return load(await readFile(wasm), await readFile(manifest), await readFile(bundle));
}

// コマンドとして呼ばれたとき（npm の bin はリンクなので、リンクの先の場所で比べる）
const main = async () => {
  if (typeof process === 'undefined' || !process.argv?.[1]) return false;
  const { realpathSync } = await import('node:fs');
  try {
    return import.meta.url === (await import('node:url')).pathToFileURL(realpathSync(process.argv[1])).href;
  } catch {
    return false;
  }
};
if (await main()) {
  const { readFileSync, writeFileSync } = await import('node:fs');
  const args = process.argv.slice(2);
  const wasm = args[0]?.endsWith('.wasm') ? args.shift() : new URL('./zeiban.wasm', import.meta.url);
  const dir = args.length && !/^\d+$/.test(args[0]) ? args.shift() : undefined; // 数だけなら k（一式は隣のもの）
  const [k] = args;
  const [manifest, bundle] = bundleFiles(dir);
  let z;
  try {
    z = await load(readFileSync(wasm), readFileSync(manifest), readFileSync(bundle));
  } catch (e) {
    if (e?.code !== 'ENOENT') throw e;
    throw new Error(`一式が見つからない: ${e.path}\n使い方: zeiban [zeiban.wasm] [一式のフォルダ] [k]`);
  }
  // 不正な行で止まらない: その行の代わりに {"error": 理由} を返して、次の行へ
  const one = (line) => {
    try {
      return z.classify(JSON.parse(line), Number(k) || 5);
    } catch (e) {
      return { error: String(e?.message ?? e).replace(/^zeiban: /, '') };
    }
  };
  const out = readFileSync(0, 'utf8').split('\n').filter((line) => line.trim()).map((line) => JSON.stringify(one(line)));
  // まとめて 1 回で書く（Bun 1.3 は、パイプへの console.log を続けると、まれに改行を落とす）
  if (out.length) writeFileSync(1, `${out.join('\n')}\n`);
}
