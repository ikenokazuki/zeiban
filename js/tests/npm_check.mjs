// npm で入れた zeiban の確かめ（wheels.yml の npm-test から呼ぶ）: zeiban・zeiban-tariff-us・zeiban-tariff-eu を入れたフォルダに写してから、
//   node npm_check.mjs [native|wasm]   （bun・deno でも。期待する動かし方: 既定は native。wasm は、実行ファイルが無いときの予備の確かめ）
// 入れたパッケージを読むよう、この台本は入れたフォルダに置いて動かす（import 'zeiban' は台本の場所から探す）。
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { open } from 'zeiban';

const want = process.argv[2] ?? 'native';
const ITEM = { name: 'Mens crew neck t-shirt', material: '100% cotton, knitted' };
const z = await open();
assert.equal(z.engine, want);
const r = z.classify({ ...ITEM, tariff: 'us' });
assert.ok(r.tariff === 'us' && r.sixDigit === '610910' && /^[0-9]{10}$/.test(r.hsCode.code) && r.codes.length === 5, JSON.stringify(r.codes));
assert.deepEqual(r.units, ['doz.', 'kg']);
const m = z.classify({ ...ITEM, tariff: ['us', 'eu'] });
assert.deepEqual(Object.keys(m.tariffs).sort(), ['eu', 'us']);
assert.ok(m.sixDigit === '610910' && Object.values(m.tariffs).every((t) => t.sixDigit === m.sixDigit && /^[0-9]{10}$/.test(t.hsCode.code)));
assert.equal(m.tariffs.us.hsCode.code, r.hsCode.code);
assert.ok(Array.isArray(m.questions));
const mq = z.classify({ name: 'plastic container', tariff: ['us', 'eu'] });
assert.ok(mq.questions.length === 1 && mq.questions[0].kind === 'heading6' && mq.questions[0].digits === 6 && mq.questions[0].options.length >= 2 && !('dutyRate' in mq.questions[0].options[0]));
assert.deepEqual(z.classify({ name: 'plastic container', tariff: ['us', 'eu'], prefix: mq.questions[0].options[0].prefix }).questions, []);
assert.throws(() => z.classify(ITEM), /2 つ以上/); // 小包が 2 つ: 国を選ぶ
assert.throws(() => z.classify({ ...ITEM, tariff: 'xx' }), (e) => e.missingTariff === 'xx');
const ja = z.classify({ name: 'メンズ 半袖 Tシャツ', material: '綿100%', tariff: 'eu' }); // UTF-8 が、どの OS でもそのまま通るか
assert.equal(ja.hsCode.code.slice(0, 4), '6109');
assert.equal(z.classify({ name: 'Womens tote bag', tariff: 'eu' }, 2).codes.length, 2);
// 直前と同じ文は読み直さない（同じ答えで、速い）。別の文をはさんでも、答えは同じ
const BAG = { name: 'Insulated lunch bag', description: 'woven polyester outer shell, PEVA film lining, polyethylene foam insulation, zipper closure, front pocket, adjustable shoulder strap', tariff: 'us' };
function again(x) {
  const timed = () => { const t = performance.now(); return [x.classify(BAG), performance.now() - t]; };
  const [[first, ms], ...next] = [timed(), timed(), timed(), timed()];
  for (const [o] of next) assert.deepEqual(o, first);
  assert.ok(Math.min(...next.map((n) => n[1])) < ms / 2, `${ms} ${next.map((n) => n[1])}`);
  x.classify({ ...ITEM, tariff: 'us' });
  assert.deepEqual(x.classify(BAG), first);
}
again(z);
z.close();
// WebAssembly でも 6 桁は同じ
const w = await open(undefined, undefined, { engine: 'wasm' });
assert.equal(w.classify({ ...ITEM, tariff: 'us' }).sixDigit, '610910');
again(w);
// コマンドとして（同じ実行系で包みを動かす。不正な行は {"error"} で返して続ける）
const cli = spawnSync(process.execPath, [createRequire(import.meta.url).resolve('zeiban')], { input: '{"name": "Womens tote bag", "tariff": "us"}\n{bad\n', encoding: 'utf8' });
const out = cli.stdout.trim().split('\n').map((l) => JSON.parse(l));
assert.ok(out.length === 2 && out[0].sixDigit === '420292' && typeof out[1].error === 'string', cli.stdout + cli.stderr);
console.log(`npm check ok (${process.versions.bun ? `bun ${process.versions.bun}` : process.versions.deno ? `deno ${process.versions.deno}` : `node ${process.version}`}, ${z.engine})`);
