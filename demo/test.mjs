// 組んだページ（node demo/test.mjs site）の流れを、本物のモデルで通す。版が変わっても通るよう、番号そのものは、はっきりした品だけで見る
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { answer, BANDS, level, marks, next } from './flow.mjs';
import { gloss } from './gloss.mjs';

const site = path.resolve(process.argv[2]);
const read = (f) => readFileSync(path.join(site, f));
const { load } = await import(pathToFileURL(path.join(site, 'zeiban.mjs')));
const z = await load(read('zeiban.wasm'), read('zeiban.json'), read('zeiban.bin'));
for (const t of ['us', 'eu']) z.addTariff(read(`tariff-${t}.json`), read(`tariff-${t}.bin`));
const lines = new Set(); // 出てきた 8・10 桁の選択肢の公式の英語
const step = (item, answers = {}, eu = true) => {
  const s = next((r) => z.classify(r), { item, eu, answers });
  for (const o of s.question?.options ?? []) if (o.prefix?.length > 6) lines.add(o.diffLabel ?? o.label);
  return s;
};
const finish = (item, pick, answers = {}, eu = true) => {
  for (let n = 0; n < 12; n++) {
    const s = step(item, answers, eu);
    if (!s.question) return { ...s, n, answers };
    answers = answer(answers, s, pick(s));
  }
  throw new Error(`質問が終わらない: ${item.name}`);
};
const first = ({ question: q }) => q.options[0];
const six = (r) => r.hsCode.code.slice(0, 6);

// はっきりした品は、質問なしで結果になる
const leash = finish({ name: '犬用リード', material: 'ナイロン' }, first);
assert.equal(leash.n, 0);
assert.equal(leash.us.sixDigit, '420100');
assert.match(leash.us.hsCode.code, /^420100\d{4}$/);
assert.match(leash.eu.hsCode.code, /^420100\d{4}$/);

// 迷う品は 6 桁から聞く。選んだ 6 桁は、米国と EU の両方に効く
const bag = { name: 'バッグ' };
const q1 = step(bag);
assert.equal(q1.question.kind, 'heading6');
const other = q1.question.options.find((o) => o.prefix !== q1.question.options[0].prefix);
const picked = finish(bag, (s) => (s.question.kind === 'heading6' ? other : first(s)));
assert.equal(six(picked.us), other.prefix);
assert.equal(six(picked.eu), other.prefix);

// 米国が質問なしで決まった品では、EU は 6 桁を聞き直さず、同じ 6 桁の中を聞く
const mug = finish({ name: 'マグカップ', material: '陶器' }, (s) => {
  assert.equal(s.tariff, 'eu');
  assert.ok(s.question.options.every((o) => o.prefix.length > 6 && o.prefix.startsWith('691200')));
  return first(s);
});
assert.ok(mug.n > 0 && six(mug.eu) === '691200' && !mug.answers.prefix);
// 6 桁は聞いていないので、「質問の答えで決定」にはしない。その中で選んだ EU の番号も、6 桁より確かにはならない
const m = marks(mug.answers, mug.us, mug.eu);
assert.ok(level(...m.HS) > 0, '聞いていない 6 桁が、答えで決まったことになっている');
assert.ok(m.EU[1] <= m.HS[1], 'EU の番号が、6 桁より確かになっている');
assert.deepEqual(marks({ prefix: 'x' }, { confidenceScore: 1, sixDigitConfidence: 2 }, { confidenceScore: 3 }), { HTS: ['x', 1], EU: ['x', 3], HS: ['x', 2] });

// 「どれでもない」は、出した選択肢を外して次を出す。「あとで答える」は、いまの 1 位で終わる
const q2 = step(bag, answer({}, q1, 'none'));
const shown = new Set(q1.question.options.map((o) => o.prefix));
assert.ok(q2.question.options.every((o) => !shown.has(o.prefix)));
const later = step(bag, answer({}, q1, 'later'));
assert.ok(later.us && later.eu && !later.question);

// 属性の質問（衣類の性別）と、EU を調べない形
const hoodie = { name: 'イルカ刺繍 パーカー', material: '綿100%' };
const q3 = step(hoodie);
assert.equal(q3.question.attr, 'gender_age');
const women = finish(hoodie, (s) => s.question.options.find((o) => o.value === 'womens_girls') ?? first(s), {}, false);
assert.ok(women.answers.attrs.gender_age === 'womens_girls' && women.us && !women.eu);

// 訳の組み立て: 段ごとに引く・除くものの並び・長くて切れた最後の 1 つ（もとの行が 1 つに決まるときだけ訳す）・表に無い行は英語だけ（空）
const t = { Other: 'その他のもの', 'Of cotton': '綿製のもの', 'Of cotton, dyed': '綿製のもの（浸染したもの）', 'Of wool or fine animal hair': '羊毛製又は繊獣毛製のもの' };
assert.equal(gloss(t, 'Of cotton: > Other'), '綿製のもの > その他のもの');
assert.equal(gloss(t, 'Other (other than: Of cotton; Of wool or …):'), 'その他のもの（綿製のもの、羊毛製又は繊獣毛製のもの以外）');
assert.equal(gloss(t, 'Other (other than: Of cotton ; Of …)'), 'その他のもの（綿製のもの、…以外）');
assert.equal(gloss(t, 'Of cotton > Of silk'), '');
assert.equal(gloss(t, 'Other (other than: Of silk)'), '');
// 改訂で増えた行には訳が無い。ページは止めず、大半が引けない（表か引き方が壊れた）ときだけ落とす
const table = JSON.parse(read('ja.json'));
const plain = [...lines].filter((en) => !gloss(table, en));
assert.ok(lines.size > 5 && plain.length < lines.size / 2, `訳が引けない: ${plain.length}/${lines.size}`);

// ページに書いた正解率は、README（いまの版）にある数か
const rates = (f) => readFileSync(new URL(f, import.meta.url), 'utf8').match(/\d+\.\d%/g);
for (const r of rates('index.html')) assert.ok(rates('../README.md').includes(r), `README に無い正解率: ${r}`);

// 結果の見かた（凡例）の割合は、README の「確度の当たり具合」の表を、品の数で合わせたものか。6 桁と 10 桁の両方を見る
const rows = [...readFileSync(new URL('../README.md', import.meta.url), 'utf8').replaceAll('**', '').matchAll(/^\| .+ \| (6|10) \|((?: (?:[\d.]+|—)（\d+） \|){4})$/gm)];
assert.equal(rows.length, 5, 'README の「確度の当たり具合」の表の形が変わった');
const right = (digits, column) => { // 10 品のうち何品が正解か
  const cells = rows.filter((r) => r[1] === digits).map((r) => r[2].match(/[\d.—]+（\d+）/g)[column].match(/[\d.]+/g).map(Number));
  const [hit, all] = cells.reduce(([h, a], [rate, n]) => (n === undefined ? [h, a] : [h + rate * n, a + n]), [0, 0]);
  return Math.min(9, Math.round((10 * hit) / all)); // 「10 品のうち 10 品」とは書かない
};
const measured = [3, 2, 1, 0].map((column) => [...new Set([right('6', column), right('10', column)])].sort().join('〜'));
assert.deepEqual(BANDS.map(([, n]) => n), measured, '凡例の割合が README の表と違う（flow.mjs の BANDS を直す）');
// 画面に出す％と同じ丸めで分ける
assert.deepEqual([[true, 1], [true, 0.6], [false, 1], [false, 0.895], [false, 0.894], [false, 0.695], [false, 0.694], [false, 0.495], [false, 0.494], [false, 0]].map(([a, p]) => level(a, p)), [0, 3, 1, 1, 2, 2, 3, 3, 4, 4]);

console.log('demo ok', JSON.parse(read('tariff-us.json')).htsRelease, JSON.parse(read('tariff-eu.json')).htsRelease, `訳の無い選択肢 ${plain.length}/${lines.size}`);
