// open({ update: true }) の中身: 入っている国の小包より新しいものを探して取る。決まりと置き場の形は、pip の python/zeiban/_update.py と同じ。
//   開いたとき・そのあと 1 日 1 回・失敗したら 1 時間後に見直す。見直しは、1 回ごとに起こす別のスレッドで行う
//   （主のスレッドは classify のあいだ止まるので、そこで通信すると、混んだサーバーでは時間切れになる）。要求は待たせない。
//   一覧（いちばん新しいリリースの tariffs.json。hts/pack_index.py が作る）: {本体のリリース: {国: [{release, sha256}, …古い順]}}
//   置き場（ZEIBAN_CACHE の中の update）: tariffs.json（一覧）・小包ごとのフォルダ（名前は sha256 の頭）・failed-node など（前の見直しが失敗したわけ。
//   通信の設定〔プロキシなど〕は実行系ごとに違うので、片方の失敗で、もう片方まで見に行かなくならないように分けてある）
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { clearTimeout, setTimeout } from 'node:timers';
import { parentPort, Worker, workerData } from 'node:worker_threads';
import { load, PACK_URL } from './zeiban.mjs';

const LIST_URL = 'https://github.com/ikenokazuki/zeiban/releases/latest/download/tariffs.json';
const HOUR = 3_600_000;
const DAY = 24 * HOUR;
const START_WAIT = 15_000; // 開くときに、見直しを待つ長さの上限
const HERE = import.meta.url; // new Worker(new URL('…', import.meta.url)) と直に書くと、Vite・webpack がこのファイルを別に組もうとする（Vite 8 では、load を使うだけのアプリの組み立てが止まる）

/** 見直しを始める。P.look() は、いま見直す（待つのは 15 秒まで。そのあとに見つかったものは、見つかってから使う）。
 *  見つけた小包のフォルダは P.newer（国 → フォルダ）に入り、見直しのたびに P.looks が増える。files: この一式のファイルの場所 */
export function keepUp(P, files) {
  let timer;
  let running = Promise.resolve();
  const once = async (asked) => {
    const r = await new Promise((ok) => {
      const lost = (e) => ok({ wait: HOUR, warnings: [`最新の関税表を探せなかったので、手元のもので続ける: ${e?.message ?? '探すスレッドが止まった'}`] });
      try {
        // 名前で指す: 1 つのファイルにまとめたアプリの中では、HERE はアプリ自身なので、それを起こすとアプリが 2 つ動く
        const w = new Worker(new URL('./zeiban-update.mjs', HERE), { execArgv: [], workerData: { zeibanUpdate: { ...files, dirs: P.dirs(), asked } } });
        w.once('message', ok);
        w.once('error', lost);
        w.once('exit', lost);
        w.unref();
      } catch (e) {
        lost(e);
      }
    });
    for (const m of r.warnings) console.warn(`zeiban: ${m}`);
    if (r.newer) P.newer = r.newer;
    P.looks += 1;
    clearTimeout(timer);
    timer = setTimeout(() => {
      if (P.owner?.deref()) running = running.then(() => once(false)); // close したあと・close を呼ばずに捨てたあとは、続けない
    }, r.wait);
    timer.unref();
  };
  P.looks = 0;
  P.look = () => {
    running = running.then(() => once(true));
    return new Promise((ok) => {
      const late = setTimeout(() => {
        console.warn(`zeiban: 最新の関税表の確認が ${START_WAIT / 1000} 秒で終わらないので、手元のもので続ける（あとで取れたら、そのときに替える）`);
        ok();
      }, START_WAIT);
      running.then(() => {
        clearTimeout(late);
        ok();
      });
    });
  };
  P.stop = () => {
    P.owner = undefined;
    clearTimeout(timer);
  };
}

// ---- ここから下は、見直しのスレッドの中 ----
const sha256 = (b) => createHash('sha256').update(b).digest('hex');
const quiet = (f) => {
  try {
    return f();
  } catch {
    return undefined;
  }
};
const age = (f) => Date.now() - quiet(() => fs.statSync(f).mtimeMs); // 無ければ NaN（どの比べも偽）
const recent = (f, ms) => age(f) >= 0 && age(f) < ms; // 先の時刻（時計を戻した）は数えない

async function get(url, sha) {
  let b;
  try {
    const r = await fetch(url, { signal: AbortSignal.timeout(120_000) });
    if (!r.ok) throw new Error(r.status);
    b = new Uint8Array(await r.arrayBuffer());
  } catch (e) {
    throw new Error(`${url}: ${e?.cause?.message || e?.message || e}`);
  }
  if (sha && sha256(b) !== sha) throw new Error(`${url}: sha256 が一覧と合わない`);
  return b;
}

// 一覧の値は URL と道筋の一部になるので、ここで形を確かめる
const parse = (b) => {
  const index = JSON.parse(b);
  for (const r of Object.values(index).flatMap((packs) => Object.values(packs).flat())) {
    if (!/^v[\w.-]+$/.test(r.release) || !/^[0-9a-f]{64}$/.test(r.sha256)) throw new Error(`公開ずみの小包の一覧に、おかしい行がある: ${JSON.stringify(r)}`);
  }
  return index;
};

// asked: 呼んだ側が待っている（前の見直しが失敗したばかりなら、また待たせない）。1 日ごとの見直しでは false
async function look({ home, bin, core, manifest, bundle, wasm, dirs, asked }) {
  const man = JSON.parse(fs.readFileSync(manifest, 'utf8'));
  const installed = Object.keys(man.tariffs ?? {}).map((n) => [n, dirs.map((d) => path.join(d, `tariff-${n}.json`)).find((f) => fs.existsSync(f))]).filter(([, f]) => f);
  const newer = {};
  const warnings = [];
  if (!installed.length) return { newer, wait: DAY, warnings };

  const kept = path.join(home, 'tariffs.json');
  const failed = path.join(home, `failed-${['bun', 'deno'].find((x) => process.versions[x]) ?? 'node'}`);
  // 失敗したことを、次の起動に残す（1 時間ほどは、通信を待たない）
  const note = (why) => quiet(() => (fs.mkdirSync(home, { recursive: true }), fs.writeFileSync(failed, why)));
  const late = setTimeout(() => note(`${START_WAIT / 1000} 秒たっても終わらない`), START_WAIT);
  late.unref();
  // 取ったものを置く新しいフォルダ。残せないものを取っても無駄なので、取る前に作る
  const part = async (use) => {
    let tmp;
    try {
      fs.mkdirSync(home, { recursive: true });
      tmp = fs.mkdtempSync(path.join(home, 'part-'));
    } catch (e) {
      throw new Error(`${e.message}（書けるフォルダを ZEIBAN_CACHE に指定する）`);
    }
    try {
      return await use(tmp);
    } finally {
      quiet(() => fs.rmSync(tmp, { recursive: true, force: true }));
    }
  };
  // 小包が、壊れずに揃っているか
  const whole = (folder, name, row) =>
    quiet(() => {
      const j = fs.readFileSync(path.join(folder, `tariff-${name}.json`));
      return sha256(j) === row.sha256 && sha256(fs.readFileSync(path.join(folder, `tariff-${name}.bin`))) === JSON.parse(j).sha256;
    });
  // 替える前に 1 件だけ答えさせる（この版で読めない小包に替えると、答えが全部止まる）
  const answer = async (folder, name, pj, pb) => {
    const req = { name: 'shirt', tariff: name };
    if (bin) {
      const r = spawnSync(bin, [core, '1'], { input: `${JSON.stringify(req)}\n`, env: { ...process.env, ZEIBAN_TARIFFS_FIRST: folder }, timeout: 120_000 });
      return JSON.parse(String(r.stdout ?? '') || '{"error":"応答が無い"}');
    }
    const z = await load(fs.readFileSync(wasm), fs.readFileSync(manifest), fs.readFileSync(bundle));
    z.addTariff(pj, pb);
    return z.classify(req, 1);
  };
  const fetchPack = (name, row, folder) =>
    part(async (tmp) => {
      const url = PACK_URL.replace('{release}', row.release).replace('{name}', name);
      const pj = await get(url.replace('{ext}', 'json'), row.sha256);
      const pack = JSON.parse(new TextDecoder().decode(pj));
      if (pack.tariff !== name || pack.coreSha256 !== (man.rawSha256 ?? man.sha256)) throw new Error(`${row.release} の ${name} の小包は、この版のものでない`);
      const pb = await get(url.replace('{ext}', 'bin'), pack.sha256);
      fs.writeFileSync(path.join(tmp, `tariff-${name}.json`), pj);
      fs.writeFileSync(path.join(tmp, `tariff-${name}.bin`), pb);
      const r = await answer(tmp, name, pj, pb);
      if (r.htsRelease !== pack.htsRelease) throw new Error(`${row.release} の ${name} の小包は、この版では使えない: ${r.error}`);
      fs.mkdirSync(folder, { recursive: true });
      try {
        // 中身を先に（目録があれば中身もある）
        for (const ext of ['bin', 'json']) fs.renameSync(path.join(tmp, `tariff-${name}.${ext}`), path.join(folder, `tariff-${name}.${ext}`));
      } catch (e) {
        if (!whole(folder, name, row)) throw e; // Windows では、ほかのプロセスが同じ小包を置いて使い始めていると断られる
      }
    });

  const skip = asked && recent(failed, HOUR * 0.9);
  const wrong = skip ? [quiet(() => fs.readFileSync(failed, 'utf8')) || '前の見直しが失敗した'] : [];
  const fresh = recent(kept, DAY - HOUR); // 読む前に見る（読んだあとだと、そのあいだにほかのプロセスが置き換えた一覧の時刻で、古い中身を新しいと取り違える）
  let index = quiet(() => parse(fs.readFileSync(kept, 'utf8')));
  let online = !skip;
  let fetched = false;
  if (online && !(index && fresh)) {
    try {
      index = await part(async (tmp) => {
        const b = await get(LIST_URL);
        const got = parse(new TextDecoder().decode(b));
        fs.writeFileSync(path.join(tmp, 'tariffs.json'), b);
        quiet(() => fs.renameSync(path.join(tmp, 'tariffs.json'), kept)); // Windows では、ほかのプロセスが読んでいると断られる（そのときは、そちらが新しくする）
        return got;
      });
      fetched = true;
    } catch (e) {
      online = false;
      wrong.push(e.message);
    }
  }
  for (const [name, file] of installed) {
    const rows = index?.[man.tariffs[name].release]?.[name] ?? [];
    const sha = sha256(fs.readFileSync(file));
    const at = rows.findIndex((r) => r.sha256 === sha);
    if (at < 0) {
      if (fetched) warnings.push(`入っている ${name} の小包は、公開ずみの一覧に無いので、そのまま使う`);
      continue;
    }
    // いちばん新しいもの。取れなければ、前に取ったもののうち、いちばん新しいもの
    for (const row of rows.slice(at + 1).reverse()) {
      const folder = path.join(home, row.sha256.slice(0, 16));
      if (online && row === rows.at(-1) && !whole(folder, name, row)) await fetchPack(name, row, folder).catch((e) => wrong.push(e.message));
      if (!whole(folder, name, row)) continue;
      newer[name] = folder;
      quiet(() => fs.utimesSync(folder, new Date(), new Date())); // まだ使っている印（下を見る）
      break;
    }
  }
  // どのプロセスも 1 か月使っていないものを消す
  for (const d of quiet(() => fs.readdirSync(home)) ?? []) {
    if (/^([0-9a-f]{16}|part-.*)$/.test(d) && age(path.join(home, d)) > 30 * DAY) quiet(() => fs.rmSync(path.join(home, d), { recursive: true, force: true }));
  }
  clearTimeout(late);
  if (!wrong.length) quiet(() => fs.rmSync(failed, { force: true }));
  else {
    warnings.push(`最新の関税表を取れなかったので、手元のもので続ける: ${wrong.join('・')}`);
    if (!skip) note(wrong.join('・'));
  }
  // 1 日後の見直しは少しずつずらす（一緒に起きたプロセスが、いっせいに見に行って、新しい小包をいっせいに試さないように）
  return { newer, wait: wrong.length ? HOUR : DAY + Math.random() * HOUR, warnings };
}

if (workerData?.zeibanUpdate) parentPort.postMessage(await look(workerData.zeibanUpdate));
