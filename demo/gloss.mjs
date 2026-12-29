/** 公式の英語の行の訳を、表（ja.json）から組み立てる。「 > 」でつないだ段ごとに引き、表に無い段が 1 つでもあれば空にする（英語だけを出す） */
export function gloss(table, en) {
  const line = (s) => table[s.replace(/:$/, '').trim()];
  const item = (s) => {
    if (!s.endsWith('…')) return line(s);
    // 除くものの並びは、長いと途中で切れている。もとの行が 1 つに決まるときだけ、その訳を使う
    const from = Object.keys(table).filter((k) => k.startsWith(s.slice(0, -1).trim()));
    return from.length === 1 ? table[from[0]] : '…';
  };
  const parts = en.split(' > ').map((s) => {
    const other = s.match(/^(.*?) ?\(other than: (.*)\):?$/s);
    if (!other) return line(s);
    const [head, ...rest] = [line(other[1]), ...other[2].split('; ').map(item)];
    return head && rest.every(Boolean) && `${head}（${rest.join('、')}以外）`;
  });
  return parts.every(Boolean) ? parts.join(' > ') : '';
}
