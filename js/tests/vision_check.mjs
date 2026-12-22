// npm で入れた zeiban と zeiban-vision の確かめ（wheels.yml の npm-test から呼ぶ。zeiban・zeiban-tariff-us・zeiban-tariff-eu・zeiban-vision を入れたフォルダに写してから）:
//   node vision_check.mjs   （bun でも）。写真は、ここで作る合成の画像だけを使う。
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { crc32, deflateSync } from 'node:zlib';
import { load, open } from 'zeiban';

function png(w, h, f) {
  const raw = Buffer.concat(Array.from({ length: h }, (_, y) => Buffer.from([0, ...Array.from({ length: w }, (_, x) => f(x, y)).flat()])));
  const part = (t, d) => {
    const b = Buffer.concat([Buffer.from(t), d]);
    const [n, c] = [Buffer.alloc(4), Buffer.alloc(4)];
    n.writeUInt32BE(d.length);
    c.writeUInt32BE(crc32(b) >>> 0);
    return Buffer.concat([n, b, c]);
  };
  const head = Buffer.alloc(13);
  head.writeUInt32BE(w, 0);
  head.writeUInt32BE(h, 4);
  head.set([8, 2, 0, 0, 0], 8);
  return Buffer.concat([Buffer.from('\x89PNG\r\n\x1a\n', 'latin1'), part('IHDR', head), part('IDAT', deflateSync(raw)), part('IEND', Buffer.alloc(0))]);
}

const photo = png(200, 160, (x, y) => (x > 40 && x < 160 && y > 50 ? [120, 72, 30] : [255, 255, 255]));
const ITEM = { name: 'Tote', tariff: 'us' };
const z = await open();
assert.equal(z.engine, 'native');
const plain = z.classify(ITEM);
const r = z.classify(ITEM, 5, { image: photo });
assert.ok(r.codes.length === 5 && r.hsCode.code.length === 10);
assert.notDeepEqual(r.scores, plain.scores);
writeFileSync('photo.png', photo);
assert.deepEqual(z.classify(ITEM, 5, { image: 'photo.png' }), r);
assert.deepEqual(await z.classifyAsync(ITEM, 5, { image: new Uint8Array(photo) }), r);
assert.deepEqual(z.classify(ITEM), plain); // 前の写真が残らない
assert.deepEqual(z.classify({ ...ITEM, image: 'photo.png' }), plain); // 要求の中の image は見ない
assert.throws(() => z.classify({ ...ITEM, imageBase64: 'AAAA' }, 5, { image: photo }), /どちらか/);
assert.throws(() => z.classify(ITEM, 5, { image: photo.subarray(0, 60) }), /zeiban: /);
z.close();
const w = await open(undefined, undefined, { engine: 'wasm' });
assert.throws(() => w.classify(ITEM, 5, { image: photo }), /WebAssembly/);
assert.throws(() => w.classify({ ...ITEM, imageBase64: photo.toString('base64') }), /WebAssembly/);
const [m, b, x] = ['zeiban.json', 'zeiban.bin', 'zeiban.wasm'].map((f) => readFileSync(fileURLToPath(import.meta.resolve(`zeiban/${f}`))));
const l = await load(x, m, b);
assert.throws(() => l.classify({ name: 'Tote' }, 5, { image: photo }), /WebAssembly/);
console.log('vision check ok');
