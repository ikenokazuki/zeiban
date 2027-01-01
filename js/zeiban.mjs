#!/usr/bin/env node
// zeiban の JS の包み（Node 18 以上・Bun・Deno・ブラウザ。依存なし）。
// Node・Bun・Deno（open・コマンド）: OS・CPU に合う実行ファイル（npm の zeiban-bin-<os>-<cpu>。optionalDependencies で 1 つだけ入る）があればそれを動かし、
//   無ければ zeiban.wasm（WebAssembly）で動かす。実行ファイルは WebAssembly より約 5 倍速く、メモリも少ない。答えはほぼ同じ（計算の細部が違うので完全には一致しない）。
//   import { open } from 'zeiban'; const z = await open(); const r = z.classify({ name: 'Mens crew neck t-shirt', material: '100% cotton', tariff: 'us' });
//   別の一式を使うときは open('<一式のフォルダ>')。open(dir, wasm, { engine: 'wasm' }) で WebAssembly に決める（'native' は実行ファイルが無ければエラー）。z.engine に使っている方。
// ブラウザ・低い層: import { load } from './zeiban.mjs'; const z = await load(wasm, manifest, bundle);   // 3 つとも Uint8Array（zeiban.wasm・zeiban.json・zeiban.bin の中身）
// 国の小包（8・10 桁）: 一式（コア）は 6 桁まで。国の 8・10 桁は小包 tariff-<国>.json・.bin（npm の zeiban-tariff-<国>）。要求の tariff で国を選ぶ。
//   open は、要求で初めて名前が出たときに、一式のフォルダ・ZEIBAN_TARIFFS・入れた zeiban-tariff-<国>・取って置いた分から読む。load では addTariff(manifest, bin) で渡す。
//   小包を取りに行くのは、open(dir, wasm, { download: true }) のときだけ（classifyAsync か ensure(['eu']) で取る。sha256 はコアの目録 tariffs で確かめる）。
//   open(dir, wasm, { update: true }) なら、パッケージを更新しなくても、公開ずみのいちばん新しい関税表で答える（zeiban-update.mjs）。
// 写真: 画像パック（npm の zeiban-vision）を入れると、z.classify(req, 5, { image: 'photo.jpg' })（パスか、JPEG・PNG・WebP の中身の Uint8Array）で、写真も合わせて答える。
//   実行ファイルだけ（WebAssembly では使えない）。image は要求の欄ではなく引数にしてある（外から来た要求で、手元のファイルを読まれないように）。
// コマンドとして: node js/zeiban.mjs [zeiban.wasm] [一式のフォルダ] [k]   （標準入力に 1 行 1 件の JSON → 標準出力に 1 行 1 件の JSON）
//   zeiban.wasm を渡すと WebAssembly で動かす。一式のフォルダを省くと、この包みの隣のもの（npm で入れたときは `npx zeiban`。k だけ渡すなら `npx zeiban 3`）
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
  // 目録と中身を渡す（中身の場所は、成功すれば wasm の側が持ち続ける。失敗なら返す）
  const give = (fn, m, b) => {
    const mp = put(m);
    const bp = put(b);
    const rc = fn(mp, m.length, bp, b.length);
    ex.zb_free(mp, m.length);
    if (rc === 0) return;
    ex.zb_free(bp, b.length);
    throw new Error(`zeiban: ${out()}`);
  };
  give(ex.zb_load, manifest, bundle);
  const enc = new TextEncoder();
  return {
    /** 国の小包（tariff-<国>.json・.bin の中身）を足す */
    addTariff(m, b) {
      give(ex.zb_load_tariff, m, b);
    },
    /** req: {name, material?, categories?, description?, prefix?, skip?, confirm?, attrs?, questionMode?, attrMode?} → 応答。k は上位の件数（確度は 5 で合わせてある） */
    classify(req, k = 5, { image } = {}) {
      if (image != null) throw new Error('zeiban: 写真は、WebAssembly では使えない（実行ファイルだけ）');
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

// npm のパッケージを探す node_modules（この包みの中・隣・今のフォルダ。npm・pnpm・yarn・bun の置き方）。
// require.resolve は使わない（Bun 1.3.3 は、実行ファイルの番のスレッドがあるときに、見つからない resolve で落ちる。1.4.4 では直っている）
async function nodeModules() {
  const path = await import('node:path');
  const here = path.dirname((await import('node:url')).fileURLToPath(import.meta.url));
  return [path.join(here, 'node_modules'), path.dirname(here), path.join(process.cwd(), 'node_modules')];
}

/** この OS・CPU の実行ファイルの場所（ZEIBAN_BIN、または npm の zeiban-bin-<os>-<cpu>）。無い・動かないときは null */
export async function findBin() {
  if (typeof process === 'undefined' || !process.versions?.node) return null;
  const path = await import('node:path');
  const { existsSync } = await import('node:fs');
  const { spawnSync } = await import('node:child_process');
  const exe = process.platform === 'win32' ? 'zeiban.exe' : 'zeiban';
  // Windows の包みは zeiban-bin-windows-x64（zeiban-bin-win32-x64 は npm のスパム検知に名前で断られた）
  const os = process.platform === 'win32' ? 'windows' : process.platform;
  const bin = process.env.ZEIBAN_BIN || (await nodeModules()).map((nm) => path.join(nm, `zeiban-bin-${os}-${process.arch}`, exe)).find((f) => existsSync(f));
  if (!bin) return null;
  // 引数なしで起こすと使い方を出してすぐ終わる。起動そのものの失敗（無い・形式が違う・権限）だけを見る
  return spawnSync(bin, [], { stdio: 'ignore', timeout: 10000 }).error ? null : bin;
}

/** Node・Bun・Deno 用: 一式（zeiban.json・zeiban.bin）を開く。dir・wasm を省くと、この包みの隣のものを使う。
 *  engine: 'auto'（実行ファイルがあればそれ、無ければ WebAssembly）・'native'・'wasm'。download: true のときだけ、無い小包を取りに行く（classifyAsync・ensure）。
 *  update: true のときだけ、入っている小包より新しい関税表が公開されていないかを見て（開くときに 15 秒まで待ち、そのあとは裏で 1 日 1 回）、あれば取って使う */
export async function open(dir, wasm = new URL('./zeiban.wasm', import.meta.url), { download = false, update = false, engine = 'auto' } = {}) {
  const { readFile } = await import('node:fs/promises');
  if (dir) dir = (await import('node:path')).resolve(String(dir));
  const [manifest, bundle] = bundleFiles(dir);
  const m = await readFile(manifest);
  const man = JSON.parse(new TextDecoder().decode(m));
  const P = await packs(man, dir);
  const bin = engine === 'wasm' ? null : await findBin();
  if (engine === 'native' && !bin) throw new Error('zeiban: この OS・CPU の実行ファイルが無い（npm の zeiban-bin-<os>-<cpu> か ZEIBAN_BIN）');
  if (update) {
    const at = (f) => (f instanceof URL ? P.fileURLToPath(f) : P.path.resolve(String(f)));
    (await import('./zeiban-update.mjs')).keepUp(P, { bin, core: dir || P.here, manifest: at(manifest), bundle: at(bundle), wasm: at(wasm), home: P.path.join(P.home, 'update') });
    await P.look();
  }
  if (bin) return native(bin, dir || P.here, P, download);
  const make = async () => load(await readFile(wasm), m, await readFile(bundle));
  return withPacks(await make(), man, P, download, make);
}

// 小包を探す場所と取り方（実行ファイル・WebAssembly で共通）: 一式のフォルダ・ZEIBAN_TARIFFS（パスの並び）・取って置いた分（ZEIBAN_CACHE か ~/.cache/zeiban の、
// 目録に留めた sha256 ごとのフォルダ。違う版のために取った小包は使わない）・入れた npm の zeiban-tariff-<国>（この包みからと、今のフォルダから探す）
async function packs(man, dir) {
  const fs = await import('node:fs');
  const path = await import('node:path');
  const os = await import('node:os');
  const { fileURLToPath } = await import('node:url');
  const here = path.dirname(fileURLToPath(import.meta.url));
  const nms = await nodeModules();
  const home = path.resolve(process.env.ZEIBAN_CACHE || path.join(os.homedir(), '.cache', 'zeiban'));
  const cached = Object.fromEntries(Object.entries(man.tariffs || {}).map(([n, p]) => [n, path.join(home, p.sha256.slice(0, 16))]));
  const ls = (d) => {
    try {
      return fs.readdirSync(d);
    } catch {
      return [];
    }
  };
  const base = () => [dir ? String(dir) : here, ...(process.env.ZEIBAN_TARIFFS || '').split(path.delimiter).filter(Boolean), ...Object.values(cached)];
  const npmAll = () => nms.flatMap((nm) => ls(nm).filter((f) => /^zeiban-(tariff-[a-z0-9]{1,16}|vision)$/.test(f)).map((f) => path.join(nm, f)));
  const P = {
    fs,
    path,
    fileURLToPath,
    here,
    home,
    newer: {}, // update で取った、入っている小包より新しい小包（国 → フォルダ）。ほかのどの場所よりも先に使う
    // 小包のある場所（無ければ undefined）
    find: (name) => (man.treeId && /^[a-z0-9]{1,16}$/.test(name) ? [...Object.values(P.newer), ...P.dirs()].find((d) => fs.existsSync(path.join(d, `tariff-${name}.json`))) : undefined),
    // 使える国（探す場所にある小包）
    names: () => [...new Set([...base(), ...npmAll()].flatMap((d) => ls(d)).map((f) => /^tariff-([a-z0-9]{1,16})\.json$/.exec(f)?.[1]).filter(Boolean))].sort(),
    dirs: () => (man.treeId ? [...new Set([...base(), ...npmAll()])] : []),
    async fetch(name) {
      const pin = man.tariffs?.[name];
      const cache = cached[name];
      if (!pin) throw Object.assign(new Error(`zeiban: 国 ${name} の小包は取れない（この一式の目録に無い）`), { missingTariff: name });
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
    },
  };
  return P;
}

const stay = (e) => console.warn(`zeiban: 新しい関税表に替えられなかったので、いまのもので続ける: ${e?.message ?? e}`);

// 小包の取得（ensure・classifyAsync）と update は、実行ファイル・WebAssembly で同じ。changeOver: 使う小包が替わっていたら、読み直す
function fetching(api, P, download, have, changeOver) {
  if (P.look) {
    const { classify, close } = api;
    let seen = P.looks;
    api.classify = (r, k, opt) => {
      if (P.looks !== seen) {
        seen = P.looks;
        changeOver();
      }
      return classify(r, k, opt);
    };
    api.close = () => {
      P.stop();
      close();
    };
    P.owner = new WeakRef(api);
  }
  api.ensure = async (names) => {
    const missing = names.filter((n) => !have(n));
    for (const n of missing) {
      if (!download) throw Object.assign(new Error(`zeiban: 国 ${n} の小包が無い`), { missingTariff: n });
      await P.fetch(n);
    }
    if (missing.length) await P.look?.(); // 取ったのはこの版の小包なので、もっと新しいものがあるかを見る
    for (const n of missing) if (!have(n)) throw new Error(`zeiban: 国 ${n} の小包を読めない`);
  };
  api.classifyAsync = async (r, k, opt) => {
    for (;;) {
      try {
        return api.classify(r, k, opt);
      } catch (e) {
        if (!e.missingTariff || !download) throw e;
        await api.ensure([e.missingTariff]);
      }
    }
  };
  return api;
}

// image（パスか、画像ファイルの中身）→ 要求の imageBase64
function withImage(fs, req, image) {
  if (image == null) return req;
  if (req?.imageBase64 != null) throw new Error('zeiban: image と imageBase64 は、どちらか一方だけ');
  return { ...req, imageBase64: Buffer.from(image instanceof Uint8Array ? image : fs.readFileSync(image)).toString('base64') };
}

// 実行ファイルで動かす: 番をするスレッド（zeiban-native.mjs）が実行ファイルを立てたままにし、classify は Atomics.wait で応答を待つ（同期のまま）。
// k ごとに 1 つ（実行ファイルは起こすときに k を決める）。小包は実行ファイルが ZEIBAN_TARIFFS から探す
async function native(bin, coreDir, P, download) {
  const { Worker, MessageChannel, receiveMessageOnPort } = await import('node:worker_threads');
  let procs = new Map();
  const start = (k) => {
    const { port1, port2 } = new MessageChannel();
    const flag = new Int32Array(new SharedArrayBuffer(4));
    const env = { ...process.env, ZEIBAN_TARIFFS: P.dirs().join(P.path.delimiter), ZEIBAN_TARIFFS_FIRST: Object.values(P.newer).join(P.path.delimiter) };
    // execArgv: [] — 受け継ぐと、node -e のコードを番のスレッドでも動かし、主のスレッドの Atomics.wait と互いに待って止まる
    const w = new Worker(new URL('./zeiban-native.mjs', import.meta.url), { execArgv: [], workerData: { bin, args: [coreDir, String(k)], env, flag, port: port2 }, transferList: [port2] });
    w.on('error', () => {}); // 番のファイルが読めないとき。主のスレッドは止めず、下の時間切れで知る
    w.unref();
    return { w, port1, flag };
  };
  const send = (k, req, limit) => {
    let p = procs.get(k);
    if (!p) procs.set(k, (p = start(k)));
    Atomics.store(p.flag, 0, 0);
    p.port1.postMessage(JSON.stringify(req));
    Atomics.wait(p.flag, 0, 0, limit);
    const m = receiveMessageOnPort(p.port1)?.message;
    if (typeof m !== 'string') {
      // 実行ファイルが落ちた: 捨てて、次の要求で立て直す
      procs.delete(k);
      p.port1.close();
      p.w.terminate();
      throw new Error(`zeiban: ${m?.exit ?? '実行ファイルの応答が無い'}`);
    }
    return JSON.parse(m);
  };
  // 実行ファイルが終わるのを、番のスレッドに待たせる（待たずにスレッドごと止めると、終わった子プロセスの残骸が残る）
  const stop = (ps) => {
    for (const p of ps.values()) p.port1.postMessage(null);
  };
  let used = JSON.stringify(P.newer);
  return fetching(
    {
      engine: 'native',
      /** req → 応答（入力と応答は README の「使い方」と同じ）。k は上位の件数。image は写真（パスか、JPEG・PNG・WebP の中身の Uint8Array） */
      classify(req, k = 5, { image } = {}) {
        const o = send(Number(k) || 5, withImage(P.fs, req, image));
        // 実行ファイルは、不正な要求に {"error", "missingTariff"?, "missingVision"?} だけを返す
        if (typeof o.error === 'string' && Object.keys(o).every((x) => ['error', 'missingTariff', 'missingVision'].includes(x))) {
          const { error, ...why } = o;
          throw Object.assign(new Error(`zeiban: ${error}`), why);
        }
        return o;
      },
      /** 実行ファイルを止める（呼ばなくても、プログラムの終わりで止まる） */
      close() {
        stop(procs);
        procs.clear();
      },
    },
    P,
    download,
    (n) => !!P.find(n),
    () => {
      const now = JSON.stringify(P.newer);
      if (now === used) return;
      // 新しい小包の場所を渡したものを起こし、答えるのを見てから、いまのものを止める。できなければ、いまのものを戻す
      const old = procs;
      let gone = old;
      procs = new Map();
      try {
        for (const k of old.keys()) send(k, {}, 30_000);
        used = now;
      } catch (e) {
        gone = procs;
        procs = old;
        stay(e);
      }
      stop(gone);
    },
  );
}

// WebAssembly で動かす: 国の小包は、要求で初めて名前が出たときに探して addTariff する。make は、コアだけを読んだものをもう 1 つ作る（update で使う）
function withPacks(z, man, P, download, make) {
  const { fs, path } = P;
  const loaded = new Map(); // 国 → 読んだフォルダ（addTariff で渡されたものは、渡された中身。update の読み直しで、もう一度渡す）
  const read = (to, name, d) => {
    const pm = fs.readFileSync(path.join(d, `tariff-${name}.json`));
    const pj = JSON.parse(new TextDecoder().decode(pm));
    if (pj.tariff !== name) throw new Error(`zeiban: tariff-${name}.json の目録の tariff が ${pj.tariff}`);
    to.addTariff(pm, fs.readFileSync(path.join(d, pj.file)));
  };
  const fromDisk = (name) => {
    if (loaded.has(name)) return true;
    const d = P.find(name);
    if (!d) return false;
    read(z, name, d);
    loaded.set(name, d);
    return true;
  };
  // 読み終えてから入れ替える。できなければ、いまのまま続ける（次の見直しのあとに、また試す）
  let turn = Promise.resolve(); // 1 つずつ替える（重ねると、その数だけメモリを使う）
  const changeOver = async () => {
    const now = () => [...loaded].map(([n, d]) => [n, Array.isArray(d) ? d : P.find(n)]);
    if (now().every(([n, d]) => d === loaded.get(n))) return;
    const next = await make();
    const all = now(); // 待っているあいだに足された小包も入れる
    for (const [n, d] of all) Array.isArray(d) ? next.addTariff(...d) : read(next, n, d);
    z = next;
    for (const [n, d] of all) loaded.set(n, d);
  };
  const classify = (r, k, opt) => {
    // tariff の無い要求（実行ファイルと同じ決まり）: 小包が 1 つならそれ、無ければ 6 桁だけ、2 つ以上ならエラー
    if (man.treeId && r?.tariff == null) {
      const names = [...new Set([...loaded.keys(), ...P.names()])].sort();
      if (names.length > 1) throw new Error(`zeiban: 国の小包が 2 つ以上ある（${names.join('・')}）。tariff で選ぶ`);
      if (names.length === 1) fromDisk(names[0]);
    }
    try {
      return z.classify(r, k, opt);
    } catch (e) {
      if (!e.missingTariff || !fromDisk(e.missingTariff)) throw e;
      return classify(r, k, opt);
    }
  };
  return fetching(
    {
      engine: 'wasm',
      addTariff(m, b) {
        z.addTariff(m, b);
        loaded.set(JSON.parse(new TextDecoder().decode(m)).tariff, P.look && [m, b]);
      },
      classify,
      close() {},
    },
    P,
    download,
    fromDisk,
    () => (turn = turn.then(changeOver).catch(stay)),
  );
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
  const wasmArg = args[0]?.endsWith('.wasm') ? args.shift() : null;
  const dir = args.length && !/^\d+$/.test(args[0]) ? args.shift() : undefined; // 数だけなら k（一式は隣のもの）
  const [k] = args;
  const [manifest, bundle] = bundleFiles(dir);
  let man;
  try {
    man = JSON.parse(readFileSync(manifest, 'utf8'));
  } catch (e) {
    if (e?.code !== 'ENOENT') throw e;
    throw new Error(`一式が見つからない: ${e.path}\n使い方: zeiban [zeiban.wasm] [一式のフォルダ] [k]`);
  }
  const P = await packs(man, dir);
  const bin = wasmArg ? null : await findBin();
  if (bin) {
    // 実行ファイルに、標準入出力をそのまま渡す
    const { spawn } = await import('node:child_process');
    const c = spawn(bin, [dir ?? P.here, ...(k ? [k] : [])], { stdio: 'inherit', env: { ...process.env, ZEIBAN_TARIFFS: P.dirs().join(P.path.delimiter) } });
    c.on('exit', (code, sig) => process.exit(sig ? 1 : (code ?? 1)));
  } else {
    const z = withPacks(await load(readFileSync(wasmArg ?? new URL('./zeiban.wasm', import.meta.url)), readFileSync(manifest), readFileSync(bundle)), man, P, false);
    // 不正な行で止まらない: その行の代わりに {"error": 理由} を返して、次の行へ
    const one = (line) => {
      try {
        return z.classify(JSON.parse(line), Number(k) || 5);
      } catch (e) {
        return { error: String(e?.message ?? e).replace(/^zeiban: /, ''), ...(e?.missingTariff ? { missingTariff: e.missingTariff } : {}) };
      }
    };
    const out = readFileSync(0, 'utf8').split('\n').filter((line) => line.trim()).map((line) => JSON.stringify(one(line)));
    // まとめて 1 回で書く（Bun 1.3 は、パイプへの console.log を続けると、まれに改行を落とす）
    if (out.length) writeFileSync(1, `${out.join('\n')}\n`);
  }
}
