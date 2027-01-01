# zeiban

Predicts HS codes for a product text: the 6-digit HS code, and with a tariff pack the 8- and 10-digit codes of that tariff (the US HTS, or the EU CN and TARIC). It runs on the CPU inside your own machine: no GPU, no API calls, and the product text is not sent anywhere.

This package is the npm build of [zeiban](https://github.com/ikenokazuki/zeiban): the model data (`zeiban.bin`, 73 MB, and `zeiban.json`), a small wrapper with no dependencies, and two ways to run the model:

- **The native executable** (about 2 MB). npm installs the one for your OS and CPU as an optional dependency (`zeiban-bin-linux-x64`, `-linux-arm64`, `-darwin-x64`, `-darwin-arm64`, `-windows-x64`). It is used when present.
- **WebAssembly** (`zeiban.wasm`, 0.8 MB), the fallback: on other platforms, with `--omit=optional`, and in browsers.

It runs in Node 18+, Bun and Deno, and (WebAssembly only) in browsers.

## Install

```sh
npm install zeiban
```

The download is about 73 MB, because the model data is included. This gives the 6-digit code. For the 8- and 10-digit codes, add the tariff packs you need (each a few MB):

```sh
npm install zeiban-tariff-us    # US HTS
npm install zeiban-tariff-eu    # EU CN (8 digits) and TARIC (10 digits)
npm install zeiban-vision       # product photos (the photo pack, 36 MB)
```

## Use

```js
import { open } from 'zeiban';

const z = await open();
const r = z.classify({ name: 'Mens crew neck t-shirt', material: '100% cotton, knitted', tariff: 'us' });
console.log(r.hsCode.code, r.sixDigitConfidence, r.units);   // 6109100012 ... [ 'doz.', 'kg' ]
```

- `tariff` picks the tariff: `'us'` or `'eu'`. An array (`['us', 'eu']`) answers for several at once: the response then has `tariffs: { us: {...}, eu: {...} }` with the shared `sixDigit` (the core's answer; the first response has the same 6 digits inside every country). It also includes a top-level `questions` array with a unified 6-digit question before `prefix` reaches 6 digits (intended to be used with `noneOfThese`; it becomes `[]` once 6 digits are chosen, after which follow `tariffs[country].questions`). Without `tariff`, the one installed pack is used; with no pack the answer stops at 6 digits; with two or more packs, `tariff` is required.
- A request for a tariff whose pack is not installed throws an error with `missingTariff` set to its name. Packs are looked up next to the model data, in the installed `zeiban-tariff-*` packages, in the folders listed in `ZEIBAN_TARIFFS`, and in the cache below.
- Nothing is downloaded unless you ask for it: with `open(undefined, undefined, { download: true })`, `await z.classifyAsync(request)` (or `await z.ensure(['eu'])`) fetches a missing pack from the GitHub release, checks its SHA-256 against the model data, and keeps it in `ZEIBAN_CACHE` (default `~/.cache/zeiban`).
- **Newest tariff tables without upgrading**: with `open(undefined, undefined, { update: true })`, zeiban looks for tables newer than the installed pack when it opens (it waits 15 seconds at most) and then once a day in the background. A newer table is downloaded from the GitHub release, checked, tried, and used from the next request on. When that fails, zeiban prints a warning, goes on with the table it has, and tries again in an hour. `htsRelease` in the response names the table used. Product texts are never sent. Behind a proxy, start Node.js (22.21 or later) with `NODE_USE_ENV_PROXY=1`: a dispatcher set inside the program does not apply, because the look runs in a thread of its own. Only the 8- and 10-digit codes, duty rates and units become newer: improvements to the 6-digit reading need `npm update`. Add `download: true` to do without the tariff packages altogether. With WebAssembly, changing over takes about twice the memory for a moment. It does not apply to the `zeiban` command or inside a browser.
- `z.engine` tells which way it runs (`'native'` or `'wasm'`). `open(dir, wasm, { engine: 'wasm' })` forces WebAssembly; `engine: 'native'` fails when there is no executable. `ZEIBAN_BIN` points to an executable of your own. `z.close()` stops the executable (it also stops when your program ends).
- Keep `z` and pass the same text (and photo) again for a follow-up answer or another tariff: the result of reading the last one is remembered, so these calls take about 0.02–0.03 s with the executable.
- To use another bundle (for example one built for a newer HTS revision), pass its folder: `open('my-bundle')`.

With `zeiban-vision` installed, pass a photo of the product next to the request, as a path or as a `Uint8Array` with a JPEG, PNG or WebP file:

```js
const r = z.classify({ name: 'Tote bag', tariff: 'us' }, 5, { image: 'photo.jpg' });
```

The photo helps when all you have is a short product name (top-1 at 6 digits on 650 held-out e-commerce products: `0.415` → `0.488`). With a good description the gain is small (`0.535` → `0.563`), and a photo also breaks some answers that were right. [Details and limits](https://github.com/ikenokazuki/zeiban/blob/main/README.en.md#adding-a-photo). Without the pack this throws an error with `missingVision` set. Photos need the native executable; WebAssembly does not read them.

Where there is no file system (a browser, an edge runtime), pass the three files as `Uint8Array`s instead:

```js
import { load } from 'zeiban';

const z = await load(wasmBytes, manifestBytes, bundleBytes);   // zeiban.wasm, zeiban.json, zeiban.bin
z.addTariff(packManifestBytes, packBytes);                       // tariff-us.json, tariff-us.bin
```

The three files ship in the package (`zeiban/zeiban.wasm`, `zeiban/zeiban.json`, `zeiban/zeiban.bin`).

From the command line, one JSON object per line in, one per line out:

```sh
echo '{"name": "Womens tote bag", "tariff": "eu"}' | npx zeiban
```

A line that cannot be answered (broken JSON, a wrong `prefix`) gets `{"error": "reason"}` and the next line is still answered.

## What to expect

- **Input, response and questions**: the fields are the same as the native binary. See the [README](https://github.com/ikenokazuki/zeiban/blob/main/README.en.md), which also covers measured accuracy and the limits. The model proposes a code and, when it is unsure, a question with up to five options. The answers are a reference for classification: they are not legal advice and not a decision of a customs authority, and the duty rates are the basic columns of the tariff schedule (additional duties are not included).
- **Speed and memory**: the native executable is several times faster than WebAssembly and uses less memory. Measured on one x86-64 Linux machine (Node 22, the 64 benchmark inputs, the US pack), the executable took a median of 0.15 s per item and Node plus the executable peaked at about 220 MB resident, against 0.78 s and about 300 MB with WebAssembly, which also needs about 1 s to load. WebAssembly runs on one thread; the executable on two.
- **Answers**: the executable and WebAssembly give almost the same answers; small numeric differences in the computation can change a close ranking. WebAssembly has no imports and gives the same response on every platform.

## License

The code is Apache-2.0. The bundle and the tariff packs contain data from the tariff schedules (the EU pack: data from the UK Trade Tariff for Northern Ireland, under the Open Government Licence v3.0) and third-party model weights that carry their own terms; see [NOTICE](https://github.com/ikenokazuki/zeiban/blob/main/NOTICE).
