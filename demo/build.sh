#!/usr/bin/env bash
# デモページを <出力フォルダ> に組む（使い方: bash demo/build.sh site）。
# モデル・WebAssembly・包みは npm の最新版から取る。git に入れられない大きさで、改訂された関税表もここに出るため
set -euo pipefail
demo=$(cd "$(dirname "$0")" && pwd)
pkg=$(mktemp -d)
trap 'rm -rf -- "$pkg"' EXIT
npm install --prefix "$pkg" --ignore-scripts --omit=optional --no-audit --no-fund zeiban zeiban-tariff-us zeiban-tariff-eu
mkdir -p "$1"
cp "$demo"/{index.html,style.css,app.mjs,flow.mjs,gloss.mjs,worker.mjs,ja.json} "$1"
cp "$pkg"/node_modules/zeiban/zeiban.{mjs,wasm,json,bin} "$pkg"/node_modules/zeiban-tariff-*/tariff-*.{json,bin} "$1"
cp "$demo/../LICENSE" "$1/LICENSE.txt"
cp "$demo/../NOTICE" "$1/NOTICE.txt"
