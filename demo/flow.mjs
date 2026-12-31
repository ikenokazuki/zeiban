// 次の質問か結果を決める。画面には触らない。答えの束（answers）は画面が持ち、毎回まとめて渡す
//   answers: { attrs: 属性の答え, prefix・skip: 選んだ番号と外した番号, euPrefix・euSkip: EU の質問での同じもの, later: 残りの質問を飛ばす }

/** 米国 → EU の順に聞く。返すのは { tariff, question } か { us, eu } */
export function next(classify, { item, eu, answers: a }) {
  const ask = (tariff, prefix, skip) => {
    const r = classify({ ...item, tariff, attrs: a.attrs, prefix, skip });
    const q = r.questions?.[0];
    return { r, q: !a.later && q?.ask && q.options.length ? q : null };
  };
  const us = ask('us', a.prefix, a.skip);
  if (us.q) return { tariff: 'us', question: us.q };
  if (!eu) return { us: us.r };
  const skip = a.euSkip ?? a.skip; // euSkip は、米国で外した分も含む
  let e = ask('eu', a.euPrefix ?? a.prefix?.slice(0, 6), skip);
  // 6 桁は世界共通なので、米国で決まったものにそろえる。EU で 6 桁を聞き直さず、その 6 桁の中だけを聞く
  const moved = e.r.sixDigit !== us.r.sixDigit;
  if (moved) e = ask('eu', us.r.sixDigit, skip);
  else if (e.q?.digits === 6) e.q = ask('eu', us.r.sixDigit, skip).q;
  if (moved || a.euPrefix) e.r.confidenceScore *= us.r.sixDigitConfidence; // 6 桁を決めたときの値なので、その 6 桁の可能性を掛ける
  return e.q ? { tariff: 'eu', question: e.q } : { us: us.r, eu: e.r };
}

/** 答えを足した、新しい束を返す。choice は、質問の選択肢か 'none'（どれでもない）か 'later'（あとで答える） */
export function answer(a, { tariff, question: q }, choice) {
  if (choice === 'later') return { ...a, later: true };
  if (q.kind === 'attribute') return { ...a, attrs: { ...a.attrs, [q.attr]: choice.value } };
  const [prefix, skip] = tariff === 'eu' ? ['euPrefix', 'euSkip'] : ['prefix', 'skip'];
  return choice === 'none' ? { ...a, [skip]: q.noneOfThese.skip } : { ...a, [prefix]: choice.prefix };
}

/** 結果の番号ごとの [質問で選んだ番号, 可能性]。EU の質問は 6 桁の中だけを聞くので、その答えで 6 桁は決まらない */
export const marks = (a, us, eu) => ({ HTS: [a.prefix, us.confidenceScore], ...(eu && { EU: [a.euPrefix ?? a.prefix, eu.confidenceScore] }), HS: [a.prefix, us.sixDigitConfidence] });

/** 結果の「可能性」の帯。[下の端（％）, テスト用の品で、10 品のうち何品が正解だったか（README の「確度の当たり具合」。6 桁と米国の 10 桁）] */
export const BANDS = [[90, '9'], [70, '7'], [50, '5'], [0, '3〜4']];
/** 画面に出す％。見積もりなので、100% とは書かない */
export const shown = (p) => Math.min(99, Math.round(p * 100));
/** 番号が、結果の見かたの何行目に当たるか。0 は質問の答えで決まったもの、1 からは BANDS の順 */
export const level = (answered, p) => (answered && p > 0.995 ? 0 : 1 + BANDS.findIndex(([from]) => shown(p) >= from));
