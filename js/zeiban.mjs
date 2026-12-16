#!/usr/bin/env node
// zeiban.wasm を読む小さな包み（Node 18 以上・Bun・Deno・ブラウザ。依存なし）。答えは Rust の実行ファイルと同じ。
//   import { load } from './zeiban.mjs';
//   const z = await load(wasm, manifest, bundle);   // 3 つとも Uint8Array（zeiban.wasm・zeiban.json・zeiban.bin の中身）
//   const r = z.classify({ name: 'Mens crew neck t-shirt', material: '100% cotton' });   // 入力と応答は README の「使い方」と同じ
// npm で入れたとき（zeiban.wasm と一式が隣に入っている）: import { open } from 'zeiban'; const z = await open();
//   別の一式を使うときは open('<一式のフォルダ>')
// 国の小包（8・10 桁）: 一式（コア）は 6 桁まで。国の 8・10 桁は小包 tariff-<国>.json・.bin（npm の zeiban-tariff-<国>）。要求の tariff で国を選ぶ。
//   load の答えに addTariff(manifest, bin) で渡す。open は、要求で初めて名前が出たときに、一式のフォルダ・ZEIBAN_TARIFFS・入れた zeiban-tariff-<国>・取って置いた分から読む。
//   小包を取りに行くのは、open(dir, wasm, { download: true }) のときだけ（classifyAsync か ensure(['eu']) で取る。sha256 はコアの目録 tariffs で確かめる）。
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
  // 目録と中身を渡す（中身の場所は、wasm の側が持ち続ける）
  const give = (fn, m, b) => {
    const mp = put(m);
    const rc = fn(mp, m.length, put(b), b.length);
    ex.zb_free(mp, m.length);
    if (rc !== 0) throw new Error(`zeiban: ${out()}`);
  };
  give(ex.zb_load, manifest, bundle);
  const enc = new TextEncoder();
  return {
    /** 国の小包（tariff-<国>.json・.bin の中身）を足す */
    addTariff(m, b) {
      give(ex.zb_load_tariff, m, b);
    },
    /** req: {name, material?, categories?, description?, prefix?, skip?, confirm?, attrs?, questionMode?, attrMode?} → 応答。k は上位の件数（確度は 5 で合わせてある） */
    classify(req, k = 5) {
      const b = enc.encode(JSON.stringify(req));
      const p = put(b);
      const rc = ex.zb_classify(p, b.length, k);
      ex.zb_free(p, b.length);
      const s = out();
      // 2: 要求された国の小包がまだ無い（s は国の名前）
      if (rc === 2) throw Object.assign(new Error(`zeiban: 国 ${s} の小包が無い`), { missingTariff: s });
      if (rc !== 0) throw new Error(`zeiban: ${s}`);
      return JSON.parse(s);
    },
  };
}

// 一式の 2 つのファイルの場所。dir を省くと、この包みの隣（npm のパッケージに入っている一式）
const bundleFiles = (dir) => (dir ? [`${dir}/zeiban.json`, `${dir}/zeiban.bin`] : [new URL('./zeiban.json', import.meta.url), new URL('./zeiban.bin', import.meta.url)]);

export const PACK_URL = 'https://github.com/ikenokazuki/zeiban/releases/download/{release}/tariff-{name}.{ext}';

/** Node・Bun・Deno 用: 一式（zeiban.json・zeiban.bin）を読んで load する。dir・wasm を省くと、この包みの隣のものを使う。
 *  国の小包は、要求で初めて名前が出たときにディスクから読む。download: true のときだけ、無い小包を取りに行く（classifyAsync・ensure） */
export async function open(dir, wasm = new URL('./zeiban.wasm', import.meta.url), { download = false } = {}) {
  const { readFile } = await import('node:fs/promises');
  const [manifest, bundle] = bundleFiles(dir);
  const m = await readFile(manifest);
  return withPacks(await load(await readFile(wasm), m, await readFile(bundle)), JSON.parse(new TextDecoder().decode(m)), dir, download);
}

// 小包を探す場所: 一式のフォルダ・ZEIBAN_TARIFFS（パスの並び）・取って置いた分（ZEIBAN_CACHE か ~/.cache/zeiban の、コアの木ごとのフォルダ）・入れた npm の zeiban-tariff-<国>
async function withPacks(z, man, dir, download) {
  const fs = await import('node:fs');
  const path = await import('node:path');
  const os = await import('node:os');
  const { fileURLToPath } = await import('node:url');
  const { createRequire } = await import('node:module');
  const req = createRequire(import.meta.url);
  const cache = man.treeId ? path.join(process.env.ZEIBAN_CACHE || path.join(os.homedir(), '.cache', 'zeiban'), man.treeId.slice(0, 16)) : null;
  const here = path.dirname(fileURLToPath(import.meta.url));
  const base = () => [dir ? String(dir) : here, ...(process.env.ZEIBAN_TARIFFS || '').split(path.delimiter).filter(Boolean), ...(cache ? [cache] : [])];
  const ls = (d) => {
    try {
      return fs.readdirSync(d);
    } catch {
      return [];
    }
  };
  const dirs = (name) => {
    const v = base();
    try {
      v.push(path.dirname(req.resolve(`zeiban-tariff-${name}/package.json`)));
    } catch {}
    return v;
  };
  const loaded = new Set();
  const fromDisk = (name) => {
    if (loaded.has(name)) return true;
    if (!man.treeId || !/^[a-z0-9]{1,16}$/.test(name)) return false;
    const d = dirs(name).find((x) => fs.existsSync(path.join(x, `tariff-${name}.json`)));
    if (!d) return false;
    const pm = fs.readFileSync(path.join(d, `tariff-${name}.json`));
    const pj = JSON.parse(new TextDecoder().decode(pm));
    if (pj.tariff !== name) throw new Error(`zeiban: tariff-${name}.json の目録の tariff が ${pj.tariff}`);
    z.addTariff(pm, fs.readFileSync(path.join(d, pj.file)));
    loaded.add(name);
    return true;
  };
  const fetchPack = async (name) => {
    const pin = man.tariffs?.[name];
    if (!pin || !cache) throw Object.assign(new Error(`zeiban: 国 ${name} の小包は取れない（この一式の目録に無い）`), { missingTariff: name });
    const { createHash } = await import('node:crypto');
    const get = async (ext, sha) => {
      const url = PACK_URL.replace('{release}', pin.release).replace('{name}', name).replace('{ext}', ext);
      const r = await fetch(url);
      if (!r.ok) throw new Error(`zeiban: ${url}: ${r.status}`);
      const b = new Uint8Array(await r.arrayBuffer());
      if (createHash('sha256').update(b).digest('hex') !== sha) throw new Error(`zeiban: ${url}: sha256 が目録と合わない`);
      return b;
    };
    const pj = await get('json', pin.sha256);
    const pb = await get('bin', JSON.parse(new TextDecoder().decode(pj)).sha256);
    fs.mkdirSync(cache, { recursive: true });
    for (const [ext, b] of [['bin', pb], ['json', pj]]) {
      // 中身を先に（目録があれば中身もある）。別の名前に書いてから置き換える
      const tmp = path.join(cache, `.tariff-${name}.${ext}.part`);
      fs.writeFileSync(tmp, b);
      fs.renameSync(tmp, path.join(cache, `tariff-${name}.${ext}`));
    }
  };
  // 使える国（読んだ分と、探す場所にある小包。npm はこの包みの隣の zeiban-tariff-<国>）。名前の順
  const installed = () => {
    const v = new Set(loaded);
    for (const d of base()) for (const f of ls(d)) v.add(/^tariff-([a-z0-9]{1,16})\.json$/.exec(f)?.[1]);
    for (const f of ls(path.dirname(here))) v.add(/^zeiban-tariff-([a-z0-9]{1,16})$/.exec(f)?.[1]);
    v.delete(undefined);
    return [...v].sort();
  };
  const classify = (r, k) => {
    // tariff の無い要求（実行ファイルと同じ決まり）: 小包が 1 つならそれ、無ければ 6 桁だけ、2 つ以上ならエラー
    if (man.treeId && r?.tariff == null) {
      const names = installed();
      if (names.length > 1) throw new Error(`zeiban: 国の小包が 2 つ以上ある（${names.join('・')}）。tariff で選ぶ`);
      if (names.length === 1) fromDisk(names[0]);
    }
    try {
      return z.classify(r, k);
    } catch (e) {
      if (!e.missingTariff || !fromDisk(e.missingTariff)) throw e;
      return classify(r, k);
    }
  };
  return {
    addTariff(m, b) {
      z.addTariff(m, b);
      loaded.add(JSON.parse(new TextDecoder().decode(m)).tariff);
    },
    classify,
    /** 名前の国の小包を読む（ディスクに無ければ、download: true のときだけ取る） */
    async ensure(names) {
      for (const n of names) {
        if (fromDisk(n)) continue;
        if (!download) throw Object.assign(new Error(`zeiban: 国 ${n} の小包が無い`), { missingTariff: n });
        await fetchPack(n);
        if (!fromDisk(n)) throw new Error(`zeiban: 国 ${n} の小包を読めない`);
      }
    },
    /** classify と同じ。小包が無ければ、download: true のときだけ取ってから答える */
    async classifyAsync(r, k) {
      for (;;) {
        try {
          return classify(r, k);
        } catch (e) {
          if (!e.missingTariff || !download) throw e;
          await this.ensure([e.missingTariff]);
        }
      }
    },
  };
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
    const m = readFileSync(manifest);
    z = await withPacks(await load(readFileSync(wasm), m, readFileSync(bundle)), JSON.parse(new TextDecoder().decode(m)), dir, false);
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
