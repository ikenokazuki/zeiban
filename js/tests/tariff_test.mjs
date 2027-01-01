// 国の小包と実行ファイルの確かめ（リポジトリの js/zeiban.mjs を使う）:
//   node js/tests/tariff_test.mjs <zeiban の実行ファイル> <zeiban.wasm> <コアと小包 tariff-*.json・.bin のフォルダ>
// 実行ファイル・WebAssembly のそれぞれで: コアだけの答え（6 桁）・入っていない国（missingTariff）・明示したときだけの取得（手元の HTTP で配り、sha256 を確かめる）・
// 取った小包の使い回し・食い違う中身を拒むこと。実行ファイルの答えが直に動かした答えと同じこと。npm で入れた形（zeiban-bin-<os>-<cpu>・zeiban-tariff-<国>）と、
// 実行ファイルが無いときに WebAssembly へ落ちること、コマンドとしての動き。
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const [BIN, WASM, SRC] = process.argv.slice(2).map((p) => path.resolve(p));
const JS = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const ITEM = { name: 'Mens crew neck t-shirt', material: '100% cotton, knitted' };
const names = fs.readdirSync(SRC).map((f) => /^tariff-([a-z0-9]+)\.json$/.exec(f)?.[1]).filter(Boolean).sort();
assert.ok(names.length >= 2, String(names));

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'zeiban-js-'));
// 大きいファイルは、できればリンクで（同じファイルシステムのとき）
const put = (from, to) => {
  fs.mkdirSync(path.dirname(to), { recursive: true });
  try {
    fs.linkSync(from, to);
  } catch {
    fs.copyFileSync(from, to);
  }
};
const core = path.join(tmp, 'core');
const serve = path.join(tmp, 'serve');
const rel = 'v0-test';
put(path.join(SRC, 'zeiban.bin'), path.join(core, 'zeiban.bin'));
const man = JSON.parse(fs.readFileSync(path.join(SRC, 'zeiban.json'), 'utf8'));
man.tariffs = Object.fromEntries(names.map((n) => [n, { release: rel, sha256: createHash('sha256').update(fs.readFileSync(path.join(SRC, `tariff-${n}.json`))).digest('hex') }]));
fs.writeFileSync(path.join(core, 'zeiban.json'), JSON.stringify(man));
fs.mkdirSync(path.join(serve, rel), { recursive: true });
for (const n of names) for (const ext of ['json', 'bin']) fs.copyFileSync(path.join(SRC, `tariff-${n}.${ext}`), path.join(serve, rel, `tariff-${n}.${ext}`));

const srv = http.createServer((q, r) => {
  const f = path.join(serve, decodeURIComponent(new URL(q.url, 'http://x').pathname));
  if (!f.startsWith(serve) || !fs.existsSync(f)) return r.writeHead(404).end();
  r.writeHead(200).end(fs.readFileSync(f));
});
await new Promise((ok) => srv.listen(0, '127.0.0.1', ok));
// 小包の取得先（リリース）を手元の HTTP に向ける
const realFetch = globalThis.fetch;
globalThis.fetch = (u, o) => realFetch(String(u).replace('https://github.com/ikenokazuki/zeiban/releases/download/', `http://127.0.0.1:${srv.address().port}/`), o);
const cache = path.join(tmp, 'cache');
Object.assign(process.env, { ZEIBAN_CACHE: cache, ZEIBAN_TARIFFS: '', ZEIBAN_BIN: BIN });

const { open } = await import(pathToFileURL(path.join(JS, 'zeiban.mjs')).href);
const rejects = async (f, check) => {
  try {
    await f();
  } catch (e) {
    check(e);
    return;
  }
  assert.fail('エラーにならなかった');
};

const answers = {};
for (const engine of ['native', 'wasm']) {
  fs.rmSync(cache, { recursive: true, force: true });
  let z = await open(core, WASM, { engine });
  assert.equal(z.engine, engine);
  let r = z.classify(ITEM);
  assert.ok(r.codes[0].length === 6 && r.sixDigit === r.codes[0] && !('tariff' in r), engine); // 小包なし: 6 桁だけ
  await rejects(() => z.classify({ ...ITEM, tariff: names[0] }), (e) => assert.equal(e.missingTariff, names[0]));
  await rejects(() => z.classifyAsync({ ...ITEM, tariff: names[0] }), (e) => assert.equal(e.missingTariff, names[0]));
  assert.ok(!fs.existsSync(cache), '取得を有効にしていないのに取った');
  z.close();

  z = await open(core, WASM, { engine, download: true });
  r = await z.classifyAsync({ ...ITEM, tariff: names[0] });
  assert.ok(r.tariff === names[0] && r.hsCode.code.length === 10, engine);
  const m = await z.classifyAsync({ ...ITEM, tariff: names });
  assert.deepEqual(Object.keys(m.tariffs).sort(), names);
  assert.ok(Object.values(m.tariffs).every((t) => t.sixDigit === m.sixDigit && t.sixDigitConfidence === m.sixDigitConfidence), engine); // 6 桁と確度は、どの国でも同じ
  // 属性の答えで候補が絞られたら、6 桁の確度も出し直す
  const shirt = (o) => z.classify({ name: ITEM.name, tariff: names, ...o }).tariffs;
  const [s0, s1] = [shirt({}), shirt({ attrs: { material: 'textile_cotton' } })];
  assert.ok(names.every((n) => s0[n].sixDigitConfidence !== s1[n].sixDigitConfidence), engine);
  assert.ok(Array.isArray(m.questions), engine);
  const m2 = z.classify({ name: 'plastic container', tariff: names });
  assert.equal(m2.questions.length, 1, engine);
  const q = m2.questions[0];
  assert.ok(q.kind === 'heading6' && q.digits === 6 && q.options.length >= 2 && q.options.length <= 5, engine);
  assert.ok(q.options.every((o) => /^\d{6}$/.test(o.prefix) && 'label' in o && 'diffLabel' in o && o.probabilityMass > 0 && o.probabilityMass <= 1 && !('dutyRate' in o)), engine);
  assert.ok(q.options.reduce((s, o) => s + o.probabilityMass, 0) <= 1.0 + 1e-9, engine);
  if (q.noneOfThese) {
    const skipped = new Set(q.noneOfThese.skip);
    const mSkip = z.classify({ name: 'plastic container', tariff: names, skip: [...skipped] });
    if (mSkip.questions.length > 0) {
      assert.ok(mSkip.questions[0].options.every((o) => !skipped.has(o.prefix)), engine);
    }
  }
  const mPfx = z.classify({ name: 'plastic container', tariff: names, prefix: q.options[0].prefix });
  assert.deepEqual(mPfx.questions, [], engine);
  assert.deepEqual(Object.keys(mPfx.tariffs).sort(), names, engine);
  assert.deepEqual(z.classify({ name: 'plastic container', tariff: [names[0]] }).questions, [], engine);
  assert.deepEqual(z.classify({ name: 'plastic container', tariff: names, questionMode: 'prefix' }).questions, [], engine);
  await rejects(() => z.classify(ITEM), (e) => assert.ok(!e.missingTariff && /2 つ以上/.test(e.message), e.message)); // 小包が 2 つ以上: 国を選ぶ
  z.close();

  z = await open(core, WASM, { engine }); // 取った小包は、取得を有効にしなくても使う
  assert.deepEqual(z.classify({ ...ITEM, tariff: names[0] }), r);
  const k3 = z.classify({ ...ITEM, tariff: names[0] }, 3);
  assert.equal(k3.codes.length, 3);
  answers[engine] = r;
  z.close();

  // 違う版のために取った小包は使わない（目録に留めた sha256 が違う）。重みの違うコアの小包は、手で置いても断る
  const other = path.join(tmp, `other-${engine}`);
  put(path.join(core, 'zeiban.bin'), path.join(other, 'zeiban.bin'));
  const pins = Object.fromEntries(names.map((n) => [n, { release: rel, sha256: '0'.repeat(64) }]));
  fs.writeFileSync(path.join(other, 'zeiban.json'), JSON.stringify({ ...man, tariffs: pins }));
  z = await open(other, WASM, { engine });
  await rejects(() => z.classify({ ...ITEM, tariff: names[0] }), (e) => assert.equal(e.missingTariff, names[0]));
  z.close();
  const pm = JSON.parse(fs.readFileSync(path.join(SRC, `tariff-${names[0]}.json`), 'utf8'));
  put(path.join(SRC, pm.file), path.join(other, pm.file));
  fs.writeFileSync(path.join(other, `tariff-${names[0]}.json`), JSON.stringify({ ...pm, coreSha256: '0'.repeat(64) }));
  z = await open(other, WASM, { engine });
  await rejects(() => z.classify({ ...ITEM, tariff: names[0] }), (e) => assert.ok(!e.missingTariff && /版が違う/.test(e.message), e.message));
  z.close();
}
// 実行ファイルの経路の答えは、実行ファイルを直に動かした答えと同じ
const direct = spawnSync(BIN, [core, '5'], { input: `${JSON.stringify({ ...ITEM, tariff: names[0] })}\n`, env: { ...process.env, ZEIBAN_TARIFFS: fs.readdirSync(cache).map((d) => path.join(cache, d)).join(path.delimiter) } });
assert.deepEqual(JSON.parse(direct.stdout), answers.native);
// WebAssembly とは計算の細部だけが違う（同じ 10 桁）
assert.equal(answers.wasm.hsCode.code, answers.native.hsCode.code);

// 食い違う中身は拒み、取って置かない
fs.rmSync(cache, { recursive: true, force: true });
fs.writeFileSync(path.join(serve, rel, `tariff-${names[1]}.bin`), Buffer.alloc(64));
const zt = await open(core, WASM, { download: true });
await rejects(() => zt.ensure([names[1]]), (e) => assert.match(e.message, /sha256/));
assert.ok(!fs.existsSync(path.join(cache, man.tariffs[names[1]].sha256.slice(0, 16), `tariff-${names[1]}.json`)));
zt.close();

// 実行ファイルが無い（OS・CPU に合うものが入っていない）: WebAssembly で動かす
process.env.ZEIBAN_BIN = path.join(tmp, 'no-such-zeiban');
const zw = await open(core, WASM);
assert.equal(zw.engine, 'wasm');
await rejects(() => open(core, WASM, { engine: 'native' }), (e) => assert.match(e.message, /実行ファイルが無い/));

// npm で入れた形: node_modules/zeiban（コアつき）・zeiban-bin-<os>-<cpu>・zeiban-tariff-<国>（1 つ）
delete process.env.ZEIBAN_BIN;
const nm = path.join(tmp, 'app', 'node_modules');
for (const f of ['zeiban.mjs', 'zeiban-native.mjs', 'zeiban-update.mjs', 'package.json']) fs.cpSync(path.join(JS, f), path.join(nm, 'zeiban', f));
put(WASM, path.join(nm, 'zeiban', 'zeiban.wasm'));
put(path.join(core, 'zeiban.bin'), path.join(nm, 'zeiban', 'zeiban.bin'));
put(path.join(core, 'zeiban.json'), path.join(nm, 'zeiban', 'zeiban.json'));
const binPkg = path.join(nm, `zeiban-bin-${process.platform === 'win32' ? 'windows' : process.platform}-${process.arch}`);
put(BIN, path.join(binPkg, process.platform === 'win32' ? 'zeiban.exe' : 'zeiban'));
fs.writeFileSync(path.join(binPkg, 'package.json'), JSON.stringify({ name: path.basename(binPkg), version: '0.0.0' }));
const packPkg = path.join(nm, `zeiban-tariff-${names[0]}`);
for (const ext of ['json', 'bin']) put(path.join(SRC, `tariff-${names[0]}.${ext}`), path.join(packPkg, `tariff-${names[0]}.${ext}`));
fs.writeFileSync(path.join(packPkg, 'package.json'), JSON.stringify({ name: path.basename(packPkg), version: '0.0.0', exports: { './package.json': './package.json' } }));
fs.rmSync(cache, { recursive: true, force: true });
const npm = await import(pathToFileURL(path.join(nm, 'zeiban', 'zeiban.mjs')).href);
const zn = await npm.open();
assert.equal(zn.engine, 'native');
const rn = zn.classify(ITEM); // tariff なし・小包が 1 つ: それを使う
assert.equal(rn.tariff, names[0]);
assert.deepEqual(rn, answers.native);
await rejects(() => zn.classify({ ...ITEM, tariff: names[1] }), (e) => assert.equal(e.missingTariff, names[1]));
zn.close();
const zm = await npm.open(undefined, undefined, { engine: 'wasm' });
assert.equal(zm.classify(ITEM).tariff, names[0]);
// コマンドとして（実行ファイルに標準入出力を渡す・WebAssembly を渡せばそれで）
const lines = `${JSON.stringify(ITEM)}\n{"name":\n${JSON.stringify({ ...ITEM, tariff: names[1] })}\n`;
const cli = (args) => spawnSync(process.execPath, [path.join(nm, 'zeiban', 'zeiban.mjs'), ...args], { input: lines, cwd: path.join(tmp, 'app'), encoding: 'utf8' });
const outN = cli([]).stdout.trim().split('\n').map((l) => JSON.parse(l));
const outW = cli([path.join(nm, 'zeiban', 'zeiban.wasm')]).stdout.trim().split('\n').map((l) => JSON.parse(l));
for (const out of [outN, outW]) {
  assert.equal(out.length, 3);
  assert.equal(out[0].tariff, names[0]);
  assert.ok(typeof out[1].error === 'string');
  assert.equal(out[2].missingTariff, names[1]);
}
assert.deepEqual(outN[0], answers.native);
// node -e から使っても止まらない（番のスレッドが -e のコードを受け継ぐと、主のスレッドと互いに待って止まった）
if (!globalThis.Deno) {
  const code = `import { open } from 'zeiban'; const z = await open(); console.log(z.engine, z.classify(${JSON.stringify(ITEM)}).tariff); z.close();`;
  const ev = spawnSync(process.execPath, process.versions.bun ? ['-e', code] : ['--input-type=module', '-e', code], { cwd: path.join(tmp, 'app'), encoding: 'utf8', timeout: 60000 });
  assert.equal(ev.stdout.trim(), `native ${names[0]}`, ev.stderr || `終わらない（${ev.signal}）`);
}

srv.close();
fs.rmSync(tmp, { recursive: true, force: true });
console.log('js tariff test ok');
