// 更新しなくても最新の関税表で答える（update）の確かめ（リポジトリの js/ のものを使う）:
//   node js/tests/update_test.mjs <zeiban の実行ファイル> <zeiban.wasm> <コアと小包 tariff-*.json・.bin のフォルダ> [native か wasm。無ければ両方]
// 手元の HTTP で一覧と新しい改訂を配る。改訂は、中身が同じで目録の版の名前（htsRelease）だけが違うもの。実行ファイル・WebAssembly のそれぞれで確かめる。
// 取り先と待ち時間は、包みの写しで差し替える（見直しは別のスレッドなので、ここから fetch を差し替えても効かない）。配る側も別のスレッド（主のスレッドは classify のあいだ止まる）。
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { Worker } from 'node:worker_threads';

const [BIN, WASM, SRC] = process.argv.slice(2, 5).map((p) => path.resolve(p));
process.chdir(SRC); // 包みは今のフォルダの node_modules も見る。CI では、そこに小包が入っている
const ITEM = { name: 'Mens crew neck t-shirt', material: '100% cotton, knitted', tariff: 'us' };
const LIST = '/latest/download/tariffs.json';
const [NEW1, NEW2] = ['v0-test-hts-NEW1', 'v0-test-hts-NEW2'];
const sha = (b) => createHash('sha256').update(b).digest('hex');
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'zeiban-upd-'));
const [core, packs, cache, www, lib] = ['core', 'packs', 'cache', 'www', 'lib'].map((d) => path.join(tmp, d));
const home = path.join(cache, 'update');
const BASE = fs.readFileSync(path.join(SRC, 'tariff-us.json'));
const DATA = fs.readFileSync(path.join(SRC, 'tariff-us.bin'));
const OLD = JSON.parse(BASE).htsRelease;
const pin = { release: 'v0-test', sha256: sha(BASE) };

// 配る側: www の中のファイルを返す（/ は ~ に置き換えた名前）。無ければ 404。www/hang があるあいだは答えない。来た要求は www/hits に足す
fs.mkdirSync(www);
fs.writeFileSync(
  path.join(tmp, 'serve.mjs'),
  `import fs from 'node:fs';
import http from 'node:http';
import { parentPort, workerData as www } from 'node:worker_threads';
const s = http.createServer(async (q, r) => {
  fs.appendFileSync(www + '/hits', q.url + '\\n');
  while (fs.existsSync(www + '/hang')) await new Promise((ok) => setTimeout(ok, 20));
  const f = www + '/' + q.url.replaceAll('/', '~');
  if (!fs.existsSync(f)) r.statusCode = 404;
  r.end(r.statusCode === 404 ? '' : fs.readFileSync(f));
});
s.listen(0, '127.0.0.1', () => parentPort.postMessage(s.address().port));
`,
);
const server = new Worker(pathToFileURL(path.join(tmp, 'serve.mjs')), { workerData: www });
const HERE = `http://127.0.0.1:${await new Promise((ok) => server.once('message', ok))}`;
server.unref();
const at = (url) => path.join(www, url.replaceAll('/', '~'));
const serve = (url, b) => (b == null ? fs.rmSync(at(url), { force: true }) : fs.writeFileSync(at(url), b));
const hits = () => (fs.existsSync(path.join(www, 'hits')) ? fs.readFileSync(path.join(www, 'hits'), 'utf8').split('\n').slice(0, -1) : []);
// 版の名前だけが違う改訂を、リリース tag として配る → 一覧の 1 行
const revision = (tag, o = {}) => {
  const j = Buffer.from(JSON.stringify({ ...JSON.parse(BASE), htsRelease: tag, ...o }));
  serve(`/download/${tag}/tariff-us.json`, j);
  serve(`/download/${tag}/tariff-us.bin`, DATA);
  return { release: tag, sha256: sha(j) };
};
const listed = (...rows) => serve(LIST, JSON.stringify({ 'v0-other': { us: [{ release: 'v0-other', sha256: '1'.repeat(64) }] }, 'v0-test': { us: rows } }));

// 取り先と待ち時間（1 時間の長さ・開くときに待つ長さ。ミリ秒）を差し替えた包み
const wrapper = async (name, hour = 3_600_000, wait = 60_000) => {
  const d = path.join(lib, name);
  fs.mkdirSync(d, { recursive: true });
  const swap = (s, a, b) => (assert.equal(s.split(a).length, 2, a), s.replace(a, b));
  const js = (f) => fs.readFileSync(path.join(path.dirname(fileURLToPath(import.meta.url)), '..', f), 'utf8');
  const github = 'https://github.com/ikenokazuki/zeiban/releases';
  fs.writeFileSync(path.join(d, 'zeiban.mjs'), swap(js('zeiban.mjs'), `${github}/download/{release}`, `${HERE}/download/{release}`));
  fs.writeFileSync(path.join(d, 'zeiban-native.mjs'), js('zeiban-native.mjs'));
  fs.writeFileSync(path.join(d, 'zeiban-update.mjs'), swap(swap(swap(js('zeiban-update.mjs'), github + LIST, HERE + LIST), 'HOUR = 3_600_000', `HOUR = ${hour}`), 'START_WAIT = 15_000', `START_WAIT = ${wait}`));
  return (await import(pathToFileURL(path.join(d, 'zeiban.mjs')).href)).open;
};
Object.assign(process.env, { ZEIBAN_CACHE: cache, ZEIBAN_BIN: BIN });
const open = await wrapper('usual');
const fast = await wrapper('fast', 20); // 1 日が 0.48 秒
const brief = await wrapper('brief', undefined, 1000); // 開くときに 1 秒だけ待つ
const hourly = await wrapper('hourly', 3000); // 1 時間が 3 秒

const said = [];
console.warn = (m) => said.push(String(m));
const empty = (d) => fs.rmSync(d, { recursive: true, force: true, maxRetries: 20, retryDelay: 50 }); // Windows では、止めた実行ファイルが終わるまで消せない
const names = (d = home) => fs.readdirSync(d).sort();
const until = async (f) => {
  for (let i = 0; i < 600; i++) {
    if (await f()) return;
    await sleep(50);
  }
  assert.fail(`終わらない: ${said}`);
};
const aged = (f, hours) => {
  const t = fs.statSync(f).mtimeMs / 1000 - hours * 3600;
  fs.utimesSync(f, t, t);
};

for (const engine of process.argv[5] ? [process.argv[5]] : ['native', 'wasm']) {
  for (const d of [core, packs, cache]) empty(d);
  for (const d of [core, packs]) fs.mkdirSync(d);
  fs.copyFileSync(path.join(SRC, 'zeiban.bin'), path.join(core, 'zeiban.bin'));
  fs.writeFileSync(path.join(core, 'zeiban.json'), JSON.stringify({ ...JSON.parse(fs.readFileSync(path.join(SRC, 'zeiban.json'), 'utf8')), tariffs: { us: pin } }));
  for (const ext of ['json', 'bin']) fs.copyFileSync(path.join(SRC, `tariff-us.${ext}`), path.join(packs, `tariff-us.${ext}`));
  process.env.ZEIBAN_TARIFFS = packs; // 別に入れた小包の形
  const folder = (r) => path.join(home, r.sha256.slice(0, 16));
  const note = path.join(home, `failed-${['bun', 'deno'].find((x) => process.versions[x]) ?? 'node'}`);
  const ver = (z) => z.classify(ITEM).htsRelease;
  // 開いて 1 件聞く → 応答。n は出るはずの知らせの数、got は外への要求の並び
  const ask = async (opt, n = 0, got = undefined, how = open) => {
    said.length = 0;
    empty(path.join(www, 'hits'));
    const z = await how(core, WASM, { engine, ...opt });
    try {
      return await z.classifyAsync(ITEM);
    } finally {
      z.close();
      assert.equal(said.length, n, `${engine} ${said.join('\n')}`);
      if (got) assert.deepEqual(hits(), got, engine);
    }
  };
  const is = async (version, ...a) => assert.equal((await ask(...a)).htsRelease, version, engine);
  const on = { update: true };
  const r1 = revision(NEW1);
  listed(pin, r1);
  const both = [LIST, `/download/${NEW1}/tariff-us.json`, `/download/${NEW1}/tariff-us.bin`];
  const ok = fs.readFileSync(at(LIST));
  const whole = () => (assert.deepEqual(names(), [path.basename(folder(r1)), 'tariffs.json'].sort()), assert.deepEqual(names(folder(r1)), ['tariff-us.bin', 'tariff-us.json']));

  // 既定では外に出ない。頼んだら、新しい改訂で答える（中身は同じなので、版の名前のほかは同じ答え）
  const r0 = await ask({}, 0, []);
  assert.ok(r0.htsRelease === OLD && !fs.existsSync(cache), engine);
  const r = await ask(on, 0, both);
  assert.equal(r.htsRelease, NEW1, engine);
  assert.deepEqual({ ...r, htsRelease: OLD }, r0);
  assert.ok(fs.readFileSync(path.join(packs, 'tariff-us.json')).equals(BASE), '入れた小包を書き換えた');
  whole();
  // 1 日のあいだは見直さない。頼まなければ、取ってあっても入れた小包のまま
  await is(OLD, {}, 0, []);
  aged(path.join(home, 'tariffs.json'), 22.5);
  await is(NEW1, on, 0, []);
  aged(path.join(home, 'tariffs.json'), 1); // 1 日後の見直しは、一覧を取った時刻から見ると 1 日に少し足りない
  await is(NEW1, on, 0, [LIST]);

  // 一覧が取れなくても、前に取った新しい小包で続ける。失敗したあと 1 時間ほどは、起こし直しても通信しない
  aged(path.join(home, 'tariffs.json'), 48);
  serve(LIST, null);
  await is(NEW1, on, 1, [LIST]);
  assert.match(said[0], /404/);
  serve(LIST, ok);
  await is(NEW1, on, 1, []);
  assert.match(said[0], /404/);
  fs.writeFileSync(note, ''); // ディスクがいっぱいで、わけを書けなかった
  await is(NEW1, on, 1, []);
  assert.match(said[0], /前の見直しが失敗した/);
  aged(note, 2);
  fs.writeFileSync(path.join(home, 'failed-pip'), 'x'); // pip の側の失敗（通信の設定が違うので、こちらは失敗するとは限らない）
  await is(NEW1, on, 0, [LIST]);
  assert.ok(!fs.existsSync(note));
  empty(path.join(home, 'failed-pip'));
  // 一覧を 1 度も取れていなければ、入れた小包で続ける。置き場に書けないなら、取りに行かずに知らせる
  serve(LIST, null);
  process.env.ZEIBAN_CACHE = path.join(tmp, 'never');
  await is(OLD, on, 1, [LIST]);
  empty(path.join(tmp, 'never'));
  serve(LIST, ok);
  process.env.ZEIBAN_CACHE = path.join(core, 'zeiban.bin', 'x');
  await is(OLD, on, 1, []);
  assert.match(said[0], /ZEIBAN_CACHE/);
  process.env.ZEIBAN_CACHE = cache;

  // 置き場のファイルが壊れていたら、取り直す。取り直せなければ、入れた小包で続ける
  for (const net of [ok, null]) {
    empty(path.join(folder(r1), 'tariff-us.bin'));
    fs.writeFileSync(path.join(folder(r1), 'tariff-us.bin'), Buffer.alloc(64));
    fs.writeFileSync(path.join(home, 'tariffs.json'), '{"v0-te');
    serve(LIST, net);
    await is(net ? NEW1 : OLD, on, net ? 0 : 1, net ? both : [LIST]);
  }
  serve(LIST, ok);

  // いくつも同時に始めても、どれも新しい小包で答える
  empty(cache);
  said.length = 0;
  const many = await Promise.all([0, 1, 2].map(() => open(core, WASM, { engine, ...on })));
  for (const x of many) assert.equal(ver(x), NEW1, engine);
  for (const x of many) x.close();
  assert.deepEqual(said, []);
  whole();

  // 新しい改訂に替えても、前のものは、すぐには消さない（ほかのプロセスがまだ使っているかもしれない）。
  // 1 か月使っていなければ消す。使っているもの・zeiban のものでないフォルダは、時刻が古くても消さない
  const r2 = revision(NEW2);
  listed(pin, r1, r2);
  aged(path.join(home, 'tariffs.json'), 24);
  await is(NEW2, on);
  assert.ok(fs.existsSync(folder(r1)));
  fs.mkdirSync(path.join(home, 'mine'));
  for (const x of [folder(r1), folder(r2), path.join(home, 'mine')]) aged(x, 31 * 24);
  await is(NEW2, on);
  assert.deepEqual(names(), [path.basename(folder(r2)), 'mine', 'tariffs.json'].sort());
  listed(pin, r1);

  // 答えの来ない通信では、決めた長さしか待たず、手元のもので始める。次に起こすときは待たない。あとで答えが来たら、そのあとの要求から使う
  empty(cache);
  fs.writeFileSync(path.join(www, 'hang'), '');
  said.length = 0;
  let t = Date.now();
  const slow = await brief(core, WASM, { engine, ...on });
  assert.ok(ver(slow) === OLD && Date.now() - t < 10_000 && said.length === 1, `${engine} ${Date.now() - t} ${said}`);
  await until(() => fs.existsSync(note));
  await is(OLD, on, 1, []);
  empty(path.join(www, 'hang'));
  await until(() => ver(slow) === NEW1);
  slow.close();
  assert.ok(!fs.existsSync(note));

  // 同じ置き場を使うほかのプログラムが失敗し続けていても、動き続けているほうの見直しは見に行く
  fs.writeFileSync(note, 'down');
  aged(path.join(home, 'tariffs.json'), 48);
  empty(path.join(www, 'hits'));
  const other = await hourly(core, WASM, { engine, ...on });
  assert.deepEqual(hits(), []);
  await until(() => (fs.writeFileSync(note, 'down'), aged(note, 1 / 3600), hits().includes(LIST))); // 1 秒前の印（書いた瞬間は、Date.now() の端数の切り捨てで、先の時刻に見えることがある）
  other.close();
  await sleep(1000);
  empty(note);

  // 動き続けているあいだに出た改訂も、見直しのあとの要求から使う。要求が絶え間なく来て、主のスレッドが空かなくても、見直しは終わる
  said.length = 0;
  process.chdir(tmp);
  const bin = path.join(lib, path.basename(BIN)); // あとで隠すので、写しを使う
  fs.copyFileSync(BIN, bin);
  process.env.ZEIBAN_BIN = bin;
  const z = await fast('core', WASM, { engine, ...on }); // 道は、開いたときのフォルダから見たもの
  process.env.ZEIBAN_BIN = BIN;
  process.chdir(SRC);
  assert.equal(ver(z), NEW1, engine);
  listed(pin, r1, r2);
  // WebAssembly は、読むのに時間がかかって、そのあいだに次の見直しが終わっても、重ねて読まない（その数だけメモリを使う）
  const real = WebAssembly.instantiate;
  let loads = 0;
  WebAssembly.instantiate = async (...a) => ((loads += 1), await sleep(1500), real(...a));
  await until(() => {
    for (t = Date.now(); Date.now() - t < 1000; ) ver(z);
    return ver(z) === NEW2;
  });
  assert.deepEqual([said, loads], [[], engine === 'wasm' ? 1 : 0]);
  WebAssembly.instantiate = real;
  // 公開が取り消されたら、その前へ戻る。替えられなくても、いまのまま続け、次の見直しのあとに、また試す
  const needed = engine === 'wasm' ? path.join(core, 'zeiban.bin') : bin;
  fs.renameSync(needed, `${needed}.moved`);
  listed(pin);
  await until(() => ver(z) === NEW2 && said.length > 1);
  fs.renameSync(`${needed}.moved`, needed);
  await until(() => ver(z) === OLD);
  // 取れない改訂・動いているあいだに消えた目録でも、答えは止めない
  empty(folder(r1));
  serve(`/download/${NEW1}/tariff-us.bin`, null);
  listed(pin, r1);
  fs.renameSync(path.join(core, 'zeiban.json'), path.join(core, 'moved'));
  said.length = 0;
  await until(() => ver(z) === OLD && said.length);
  fs.renameSync(path.join(core, 'moved'), path.join(core, 'zeiban.json'));
  said.length = 0;
  await until(() => ver(z) === OLD && said.some((m) => m.includes('404')));
  serve(`/download/${NEW1}/tariff-us.bin`, DATA);
  await until(() => ver(z) === NEW1);
  // WebAssembly は、読み終えてから替える。そのあいだに addTariff で渡された小包も残る
  if (engine === 'wasm') {
    listed(pin, r1, r2);
    const seen = hits().length;
    await until(() => hits().slice(seen).filter((x) => x === LIST).length > 2); // この一覧での見直しが、少なくとも 1 回は終わった
    assert.equal(ver(z), NEW1); // ここから替え始める
    await sleep(1);
    z.addTariff(...['json', 'bin'].map((ext) => fs.readFileSync(path.join(SRC, `tariff-eu.${ext}`))));
    await until(() => ver(z) === NEW2);
    assert.ok(z.classify({ ...ITEM, tariff: 'eu' }).hsCode);
  }
  // close で、見直しも止まる
  z.close();
  await sleep(1000);
  const n = hits().length;
  await sleep(1500);
  assert.equal(hits().length, n, engine);

  // 新しい小包が確かめに落ちたら、知らせて、入れた小包で続ける:
  // 中身が違う・ほかの重みのコアの小包・国が違う・この版では読めない・一覧の行がおかしい（置き場の外を指す）
  const bad = { bytes: {}, core: { coreSha256: '0'.repeat(64) }, country: { tariff: 'eu' }, sections: { sections: {} }, sha256: {}, release: {} };
  for (const [why, o] of Object.entries(bad)) {
    empty(cache);
    const x = revision('v0-test-hts-BAD', o);
    if (why === 'bytes') serve('/download/v0-test-hts-BAD/tariff-us.bin', Buffer.alloc(64));
    listed(pin, { ...x, ...{ sha256: { sha256: '../../../outside' }, release: { release: '../../other/releases/download/x' } }[why] });
    await is(OLD, on, 1);
    assert.deepEqual([names(), names(tmp)], [why === 'sha256' || why === 'release' ? [path.basename(note)] : [path.basename(note), 'tariffs.json'], ['cache', 'core', 'lib', 'packs', 'serve.mjs', 'www']], `${engine} ${why}`);
    await is(OLD, on, 1, []); // 1 時間ほどは、取り直さない
  }

  // 一覧に無い小包（自分で作った）・この版の無い一覧: 知らせて、そのまま使う（失敗ではない）
  for (const rows of [[r1, r2], []]) {
    empty(cache);
    listed(...rows);
    await is(OLD, on, 1, [LIST]);
    assert.match(said[0], /一覧に無い/);
    await is(OLD, on, 0, []);
    assert.ok(!fs.existsSync(note));
  }

  // 小包がコアと同じフォルダにある形でも、新しいほうを使う
  empty(cache);
  listed(pin, r1);
  for (const ext of ['json', 'bin']) fs.copyFileSync(path.join(packs, `tariff-us.${ext}`), path.join(core, `tariff-us.${ext}`));
  empty(packs);
  await is(OLD, {});
  await is(NEW1, on);

  // 入っていない国: update だけでは取らない（一覧も見ない）。download もあれば、いちばん新しいもので答える（取ったあとは、classify でも）
  empty(cache);
  for (const ext of ['json', 'bin']) empty(path.join(core, `tariff-us.${ext}`));
  serve('/download/v0-test/tariff-us.json', BASE);
  serve('/download/v0-test/tariff-us.bin', DATA);
  await assert.rejects(() => ask(on, 0, []), (e) => e.missingTariff === 'us');
  assert.ok(!fs.existsSync(cache));
  await is(NEW1, { ...on, download: true });
  await is(NEW1, { ...on, download: true }, 0, []);
  empty(cache);
  const d = await fast(core, WASM, { engine, ...on, download: true });
  await d.ensure(['us']);
  assert.equal(ver(d), NEW1, engine);
  serve(`/download/${NEW2}/tariff-us.bin`, null);
  listed(pin, r1, r2);
  said.length = 0;
  await until(() => ver(d) === NEW1 && said.length);
  serve(`/download/${NEW2}/tariff-us.bin`, DATA);
  await until(() => ver(d) === NEW2);
  d.close();
}
await server.terminate();
empty(tmp);
console.log('js update test ok');
