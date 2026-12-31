// デモの画面。入力 → 1 画面に 1 問ずつの質問 → 結果。質問の順番は flow.mjs、モデルの計算は worker.mjs
import { answer, BANDS, level, marks, shown } from './flow.mjs';
import { gloss } from './gloss.mjs';

const EXAMPLES = {
  ja: [['トートバッグ', '綿 キャンバス'], ['メンズ 半袖 Tシャツ', '綿100% ニット'], ['マグカップ', '陶器'], ['折りたたみ傘', 'ポリエステル'], ['犬用リード', 'ナイロン']],
  en: [['Canvas tote bag', 'Cotton'], ["Men's crew neck T-shirt", '100% cotton, knitted'], ['Coffee mug', 'Stoneware'], ['Folding umbrella', 'Polyester'], ['Dog leash', 'Nylon']],
};
const state = { item: { name: '', material: '', description: '' }, eu: true, answers: {}, step: null }; // step が null なら入力の画面
const byId = (id) => document.getElementById(id);

let lang = navigator.language.startsWith('ja') ? 'ja' : 'en';
try { lang = localStorage.getItem('zeiban-lang') ?? lang; } catch { /* 覚えられないだけ */ }
const t = (ja, en) => (lang === 'ja' ? ja : en);

/** 要素を作る。文は、いつも文字として入れる（HTML として読ませない） */
function h(tag, props, ...kids) {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...kids.flat().filter((k) => k != null && k !== ''));
  return e;
}
const button = (label, onclick, className = '') => h('button', { type: 'button', onclick, className }, label);
const dotted = (code) => [code.slice(0, 4), code.slice(4, 6), code.slice(6)].filter(Boolean).join('.');
const percent = (p) => (p < 0.005 ? t('1% 未満', 'under 1%') : `${shown(p)}%`);
const likely = (p) => t(`可能性 ${percent(p)}`, `${percent(p)} likely`);

// ---- 計算（worker.mjs）
let worker;
function ask(input) {
  return new Promise((resolve, reject) => {
    worker ??= new Worker('worker.mjs', { type: 'module' });
    worker.onmessage = ({ data: d }) => {
      if (d.out) resolve(d.out);
      else if (d.error) reject(new Error(d.error));
      else loading(d);
    };
    worker.onerror = (e) => {
      worker = null;
      reject(new Error(e.message ?? 'worker'));
    };
    worker.postMessage(input);
  });
}

function say(text) {
  if (byId('status').textContent !== text) byId('status').textContent = text; // 同じ文を何度も読み上げさせない
}

function loading({ got, total }) {
  const mb = (n) => Math.round(n / 1e6);
  byId('load').hidden = got >= total;
  Object.assign(byId('bar'), { max: total, value: got });
  byId('size').textContent = `${mb(got)} / ${mb(total)} MB`;
  say(got < total ? t('モデルを読み込んでいます', 'Downloading the model') : t('調べています…', 'Working…'));
}

/** 答えの束を渡して、次の質問か結果へ進む */
async function go(answers) {
  const app = byId('app');
  const from = document.activeElement;
  app.inert = true; // 待つあいだは、打ち直しも押し直しも受けない
  byId('error').textContent = '';
  say(t('調べています…', 'Working…'));
  const item = Object.fromEntries(Object.entries(state.item).map(([k, v]) => [k, v.trim()]).filter(([, v]) => v));
  let error;
  try {
    readTable(); // モデルと並べて読み始める
    state.step = await ask({ item, eu: state.eu, answers });
    await readTable();
    state.answers = answers;
    render();
  } catch (e) {
    error = e;
  }
  app.inert = false;
  say('');
  byId('load').hidden = true;
  if (!error) return app.querySelector('h2').focus();
  byId('error').textContent = `${t('うまくいきませんでした。もう一度お試しください', 'Something went wrong. Please try again')} (${error.message})`;
  from.focus();
}

function restart() {
  Object.assign(state, { answers: {}, step: null });
  render();
  byId('name').focus();
}

// ---- 訳。公式の英語の行に付ける参考の訳は、前もって作った表から引く。表は、日本語の画面で初めて要るときに読む
let table = {};
let reading;
/** 読めなければ、英語だけで進む（次に要るときに、もう一度読む）。訳が無くても番号は出せるので、長くは待たない */
const readTable = () => (lang === 'ja' ? (reading ??= fetch('ja.json', { signal: AbortSignal.timeout(10000) }).then((r) => r.json()).then((d) => { table = d; }).catch(() => { reading = null; })) : null);
const credit = () => h('p', { className: 'hint credit' }, '小さい字の日本語は、機械翻訳による参考の訳です');
/** 公式の英語。日本語の画面では、下に訳を付ける */
const english = (en) => [h('span', { lang: 'en' }, en), lang === 'ja' ? h('span', { className: 'gloss' }, gloss(table, en)) : ''];

// ---- 画面
function formScreen() {
  const field = (id, label, maxLength, tag = 'input') => [
    h('label', { htmlFor: id }, label),
    h(tag, { id, maxLength, value: state.item[id], autocomplete: 'off', required: id === 'name', oninput: (e) => { state.item[id] = e.target.value; } }),
  ];
  const example = ([name, material]) => button(name, () => { state.item = { name, material, description: '' }; render(); byId('next').focus(); }, 'small');
  const submit = (e) => {
    e.preventDefault();
    if (state.item.name.trim()) go({});
    else byId('name').focus();
  };
  return [h('form', { onsubmit: submit },
    h('div', { className: 'row' }, h('span', { className: 'hint' }, t('例', 'Examples')), EXAMPLES[lang].map(example)),
    field('name', t('商品名（必須）', 'Product name (required)'), 300),
    field('material', t('素材（分かれば）', 'Material (if known)'), 300),
    field('description', t('説明（なくても構いません）', 'Description (optional)'), 5000, 'textarea'),
    h('label', { className: 'check' }, h('input', { type: 'checkbox', checked: state.eu, onchange: (e) => { state.eu = e.target.checked; } }), t('EU の番号も調べる', 'Also find the EU code')),
    h('div', { className: 'row' }, h('button', { id: 'next', className: 'primary' }, t('次へ', 'Next')), h('span', { className: 'hint' }, t('初めてのときだけ、モデル（約 79 MB）を読み込みます', 'The model (about 79 MB) is downloaded the first time only'))))];
}

const product = () => h('p', { className: 'hint' }, state.item.name, state.item.material && ` / ${state.item.material}`);

function questionScreen() {
  const { tariff, question: q } = state.step;
  const pick = (choice) => () => go(answer(state.answers, state.step, choice));
  const options = q.kind === 'attribute' ? [...q.options] : [...q.options].sort((a, b) => b.probabilityMass - a.probabilityMass);
  // 男女兼用は選択肢に無い。関税率表の注（見分けられない衣類は女性用に分類する。第 61 類の注 9・第 62 類の注 8）に従う
  if (q.attr === 'gender_age' && options.some((o) => o.value === 'womens_girls')) options.push({ value: 'womens_girls', label: "Unisex (classified as women's)", labelJa: '男女兼用（女性用の番号になります）' });
  const option = (o) => button([
    o.prefix ? h('span', { className: 'choice-code' }, dotted(o.prefix), ' ', h('span', { className: 'choice-prob' }, likely(o.probabilityMass))) : '',
    (lang === 'ja' && (o.diffLabelJa ?? o.labelJa)) || english(o.diffLabel ?? o.label),
  ].flat(), pick(o));
  return [
    product(),
    h('h2', { tabIndex: -1 }, tariff === 'eu' ? t('EU：', 'EU: ') : '', t(q.promptJa ?? q.prompt, q.prompt)),
    q.kind === 'attribute' ? '' : h('p', { className: 'hint' }, t('「可能性」は、ここに並ぶ候補どうしを比べた割合で、結果の画面の数字とは別です。低くても、商品に合うものを選んでください。', 'These percentages only compare the options with each other, so they differ from the ones in the result. Pick the option that fits the product, even if its percentage is low.')),
    h('div', { className: 'choices' },
      options.map(option),
      q.noneOfThese ? button(t('どれでもない', 'None of these'), pick('none')) : '',
      button(t('あとで答える（いまいちばん可能性の高い番号で進む）', 'Answer later (use the most likely code for now)'), pick('later'))),
    credit(),
    h('div', { className: 'row' }, button(t('最初からやり直す', 'Start over'), restart)),
  ];
}

function codeBlock(title, code, facts, text) {
  const copy = button(t('コピー', 'Copy'), async () => {
    await navigator.clipboard.writeText(code);
    copy.textContent = t('コピーしました', 'Copied');
    setTimeout(() => { copy.textContent = t('コピー', 'Copy'); }, 1500);
  }, 'small');
  return h('div', { className: 'code-block' }, h('h3', {}, title), h('div', { className: 'row' }, h('span', { className: 'code' }, dotted(code)), copy), h('p', { className: 'hint' }, facts.filter(Boolean).join(t('・', ' · '))), text ? h('p', {}, text) : '');
}

/** 結果の見かた。いまの結果が当たる行には、その番号の名前を添える */
function legend(codes) {
  const right = (i) => t(`テストでは、10 品のうち ${BANDS[i][1]} 品ほどが正解でした。`, `In tests, roughly ${BANDS[i][1].replace('〜', '–')} in 10 were right. `);
  const more = t('素材や説明を足すか、質問に答えると、番号を絞れます。', 'Adding the material or a description, or answering the questions, narrows the code down.');
  const rows = [
    [t('質問の答えで決定', 'Set by your answer'), t('選んだ答えで 1 つに決まりました。選んだものが商品に合っていれば、この番号です。', 'Your answers left one code. It is right if what you picked fits the product.')],
    [t('可能性 90% 以上', '90% likely or more'), right(0)],
    [t('可能性 70〜89%', '70–89% likely'), right(1) + t('番号の下の説明が商品に合うか、確かめてください。', 'Check that the text under the code fits the product.')],
    [t('可能性 50〜69%', '50–69% likely'), right(2) + more],
    [t('可能性 50% 未満', 'Under 50% likely'), right(3) + more],
  ];
  const row = ([name, meaning], i) => {
    const now = Object.keys(codes).filter((k) => level(...codes[k]) === i).join(t('・', ', '));
    return h('li', { className: now && 'now' }, h('b', {}, name, now && h('small', {}, t(`（いまの結果: ${now}）`, ` (this result: ${now})`))), h('span', {}, meaning));
  };
  return h('div', { className: 'code-block' }, h('h3', {}, t('結果の見かた', 'How to read the result')), h('ul', { className: 'legend' }, rows.map(row)),
    h('p', { className: 'hint' }, t('割合は、質問なしで出した番号（米国）を、テスト用の品で確かめたものです。10 桁で 90% 以上が付いた品はまだ少なく、確かな割合とは言えません。90% 以上でも、商品名だけを入れたとき、EU の 10 桁、プラスチック・ゴム・革・木・紙・金属・石・陶磁器・ガラスの商品は、これより外れやすくなります。', 'Measured on test items, for the US code given without questions. Few of them got a 10-digit code at 90% or more, so that share is not firm yet. Even at 90% or more, searches by product name alone, EU 10-digit codes and goods of plastics, rubber, leather, wood, paper, metal, stone, ceramics or glass are wrong more often than this.')));
}

function resultScreen() {
  const { us, eu } = state.step;
  const a = state.answers;
  // 道筋の文は、6 桁までの段（公式の日本語がある）と、その下の国ごとの段（英語だけ）に分ける。段の数は日本語と同じ
  const depth = us.hsCode.descriptionJa.split(' > ').length;
  const part = (r, from, to) => r.hsCode.description.split(' > ').slice(from, to).join(' > ');
  const below = (r) => { const en = part(r, depth); return en && english(en); };
  const codes = marks(a, us, eu);
  const sure = ([answered, p]) => (level(answered, p) ? likely(p) : t('質問の答えで決定', 'Set by your answer'));
  const rate = us.dutyRate?.general;
  return [
    product(),
    h('h2', { tabIndex: -1 }, t('結果', 'Result')),
    a.later ? h('p', {}, t('質問を飛ばしたので、いまいちばん可能性の高い番号です。', 'You skipped a question, so these are the most likely codes for now.')) : '',
    codeBlock(t('HTSコード（米国）', 'HTS code (US)'), us.hsCode.code, [sure(codes.HTS), rate && t(`基本税率 ${rate}`, `General duty rate ${rate}`)], below(us)),
    eu ? codeBlock(t('EUコード（TARIC）', 'EU code (TARIC)'), eu.hsCode.code, [sure(codes.EU), t('CN（8 桁）は ', 'CN (8 digits): ') + dotted(eu.hsCode.code.slice(0, 8))], below(eu)) : '',
    codeBlock(t('HSコード（世界共通の 6 桁）', 'HS code (6 digits, worldwide)'), us.sixDigit, [sure(codes.HS)], t(us.hsCode.descriptionJa, part(us, 0, depth))),
    credit(),
    legend(codes),
    h('p', { className: 'hint' }, t('関税率表の版: ', 'Tariff schedules: '), [us.htsRelease, eu?.htsRelease].filter(Boolean).join(t('・', ', '))),
    h('div', { className: 'row' }, a.later ? button(t('飛ばした質問に答える', 'Answer the skipped question'), () => go({ ...a, later: false })) : '', button(t('最初からやり直す', 'Start over'), restart, 'primary')),
  ];
}

function render() {
  document.documentElement.lang = lang;
  document.title = t('zeiban デモ: 商品名から税番（HTS・EU・HS コード）を調べる', 'zeiban demo: find HTS, TARIC and HS codes from a product name');
  byId('app').replaceChildren(...(!state.step ? formScreen() : state.step.question ? questionScreen() : resultScreen()).filter(Boolean));
}

byId('lang').onclick = async () => {
  lang = lang === 'ja' ? 'en' : 'ja';
  try { localStorage.setItem('zeiban-lang', lang); } catch { /* 覚えられないだけ */ }
  if (state.step) await readTable();
  render();
};
render();
