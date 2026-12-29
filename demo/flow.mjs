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
  if (e.r.sixDigit !== us.r.sixDigit) {
    e = ask('eu', us.r.sixDigit, skip);
    e.r.confidenceScore *= us.r.sixDigitConfidence; // 6 桁を決めたときの値なので、その 6 桁の可能性を掛ける
  } else if (e.q?.digits === 6) e.q = ask('eu', us.r.sixDigit, skip).q;
  return e.q ? { tariff: 'eu', question: e.q } : { us: us.r, eu: e.r };
}

/** 答えを足した、新しい束を返す。choice は、質問の選択肢か 'none'（どれでもない）か 'later'（あとで答える） */
export function answer(a, { tariff, question: q }, choice) {
  if (choice === 'later') return { ...a, later: true };
  if (q.kind === 'attribute') return { ...a, attrs: { ...a.attrs, [q.attr]: choice.value } };
  const [prefix, skip] = tariff === 'eu' ? ['euPrefix', 'euSkip'] : ['prefix', 'skip'];
  return choice === 'none' ? { ...a, [skip]: q.noneOfThese.skip } : { ...a, [prefix]: choice.prefix };
}
