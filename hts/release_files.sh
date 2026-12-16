#!/usr/bin/env bash
# 本体のリリースからファイルを取り、リポジトリの releases/zeiban-<タグ>.sha256 と照らす（wheels.yml から呼ぶ）:
#   hts/release_files.sh <タグ> <置き場> <ファイル>...
# sha256 の一覧は、リリースのときに一式（コア・小包・zeiban.wasm）を作ったあとで書いてコミットする（リリースのファイルではなく、リポジトリの値を信じる）。
set -euo pipefail
tag=$1 dir=$2
shift 2
sums="$(cd "$(dirname "$0")/.." && pwd)/releases/zeiban-$tag.sha256"
mkdir -p "$dir"
for f in "$@"; do
  line=$(awk -v f="$f" '$2 == f' "$sums")
  [ -n "$line" ] || { echo "$sums に $f が無い" >&2; exit 1; }
  curl -fsSL --retry 3 -o "$dir/$f" "https://github.com/ikenokazuki/zeiban/releases/download/$tag/$f"
  (cd "$dir" && echo "$line" | sha256sum -c --quiet -)
done
