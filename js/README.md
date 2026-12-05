# zeiban (WebAssembly build)

Predicts the 10-digit US HTS code for a product text. It runs on the CPU inside your own process: no GPU, no API calls, and the product text is not sent anywhere.

This package is the WebAssembly build of [zeiban](https://github.com/ikenokazuki/zeiban): `zeiban.wasm` (0.6 MB) and a small wrapper with no dependencies. It runs in Node 18+, Bun, Deno and browsers.

## Install

```sh
npm install zeiban
```

The model data (the "bundle", 80 MB) is not in the package. Download it once and check it:

```sh
mkdir bundle && cd bundle
curl -LO https://github.com/ikenokazuki/zeiban/releases/download/v0.6.1/zeiban.bin
curl -LO https://github.com/ikenokazuki/zeiban/releases/download/v0.6.1/zeiban.json
echo "4998c1c7408b69c29f33c69f8d8eeb106fa2fc915703cb2064dd9e6778d51841  zeiban.bin" | sha256sum -c
echo "8e361728f175e67dd02367b9536fae454b224ea1f00366f51a595922c2f944df  zeiban.json" | sha256sum -c
```

## Use

```js
import { open } from 'zeiban';

const z = await open('bundle');   // the folder with zeiban.bin and zeiban.json
const r = z.classify({ name: 'Mens crew neck t-shirt', material: '100% cotton, knitted' });
console.log(r.hsCode.code, r.sixDigitConfidence, r.units);   // 6109100012 ... [ 'doz.', 'kg' ]
```

Where there is no file system (a browser, an edge runtime), pass the three files as `Uint8Array`s instead:

```js
import { load } from 'zeiban';

const z = await load(wasmBytes, manifestBytes, bundleBytes);   // zeiban.wasm, zeiban.json, zeiban.bin
```

`zeiban.wasm` ships in the package (`zeiban/zeiban.wasm`).

From the command line, one JSON object per line in, one per line out:

```sh
echo '{"name": "Womens tote bag"}' | npx zeiban bundle
```

A line that cannot be answered (broken JSON, a wrong `prefix`) gets `{"error": "reason"}` and the next line is still answered.

## What to expect

- **Input, response and questions**: the fields are the same as the native binary. See the [README](https://github.com/ikenokazuki/zeiban/blob/main/README.en.md), which also covers measured accuracy and the limits. The model proposes a code and, when it is unsure, a question with up to five options. The answers are a reference for classification: they are not legal advice and not a decision of a customs authority, and the duty rates are the basic columns of the tariff schedule (additional duties are not included).
- **Speed**: WebAssembly runs on one thread. The median per item was about 0.6 s on x86-64 and 1.0–1.5 s on ARM64 (GitHub-hosted runners, Node 22, 64 inputs with a median of 78 tokens), against 0.10 s for the native binary on the same x86-64 machine and inputs. For throughput on x86-64 Linux, use the [native binary](https://github.com/ikenokazuki/zeiban/releases).
- **Memory**: the bundle is copied into WebAssembly memory. Peak resident memory in Node was about 230 MB.
- **Same answers everywhere**: the module has no imports and gives the same response on every platform.

## License

The code is Apache-2.0. The bundle contains data from the US tariff schedule and third-party model weights that carry their own terms; see [NOTICE](https://github.com/ikenokazuki/zeiban/blob/main/NOTICE).
