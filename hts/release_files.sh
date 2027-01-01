#!/usr/bin/env bash
# 本体のリリース（下書きでもよい）からファイルを取り、リポジトリの releases/zeiban-<タグ>.sha256 と照らす（wheels.yml から呼ぶ）:
#   hts/release_files.sh <タグ> <置き場> [<ファイル>...]      ファイルを省くと、一覧にあるもの全部
# sha256 の一覧は、リリースのときに一式（コア・小包・画像パック・zeiban.wasm）を作ったあとで書いてコミットする（リリースのファイルではなく、リポジトリの値を信じる）。
# コアの目録の tariffs（小包を取るときに確かめる sha256 と、そのリリース）が、置いてある小包の目録・このリリースと同じかも見る。違えば、split.py pin を、一式を縮めたあとに回し直す。
# （リリースが前の本体のままだと、update が、前の本体のための改訂を見てしまう）
# 要るもの: gh（環境変数 GH_TOKEN。下書きのファイルを取るには、書き込みの権限が要る）
set -euo pipefail
tag=$1 dir=$2
shift 2
sums="$(cd "$(dirname "$0")/.." && pwd)/releases/zeiban-$tag.sha256"
[ $# -gt 0 ] || mapfile -t all < <(awk '{print $2}' "$sums")
[ $# -gt 0 ] || set -- "${all[@]}"
mkdir -p "$dir"
for f in "$@"; do
  line=$(awk -v f="$f" '$2 == f' "$sums")
  [ -n "$line" ] || { echo "$sums に $f が無い" >&2; exit 1; }
  gh release download "$tag" -D "$dir" -p "$f" --clobber
  (cd "$dir" && echo "$line" | sha256sum -c --quiet -)
done
[ ! -f "$dir/zeiban.json" ] || python3 - "$dir" "$tag" <<'PY'
import hashlib, json, pathlib, sys
d = pathlib.Path(sys.argv[1])
pins = json.loads((d / 'zeiban.json').read_text(encoding='utf-8')).get('tariffs', {})
bad = [t for t, p in pins.items() if p['release'] != sys.argv[2] or (f := d / f'tariff-{t}.json').is_file() and hashlib.sha256(f.read_bytes()).hexdigest() != p['sha256']]
sys.exit(f'zeiban.json の tariffs が、{sys.argv[2]} の小包の目録と違う: {bad}' if bad else 0)
PY
