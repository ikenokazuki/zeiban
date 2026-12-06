# zeiban (WebAssembly build)

Predicts the 10-digit US HTS code for a product text. It runs on the CPU inside your own process: no GPU, no API calls, and the product text is not sent anywhere.

This package is the WebAssembly build of [zeiban](https://github.com/ikenokazuki/zeiban): `zeiban.wasm` (0.6 MB), the model data (`zeiban.bin`, 80 MB, and `zeiban.json`) and a small wrapper with no dependencies. It runs in Node 18+, Bun, Deno and browsers.

## Install

```sh
npm install zeiban
```

The download is about 62 MB, because the model data is included.

## Use

```js
import { open } from 'zeiban';

const z = await open();
const r = z.classify({ name: 'Mens crew neck t-shirt', material: '100% cotton, knitted' });
console.log(r.hsCode.code, r.sixDigitConfidence, r.units);   // 6109100012 ... [ 'doz.', 'kg' ]
```

To use another bundle (for example one built for a newer HTS revision), pass its folder: `open('my-bundle')`.

Where there is no file system (a browser, an edge runtime), pass the three files as `Uint8Array`s instead:

```js
import { load } from 'zeiban';

const z = await load(wasmBytes, manifestBytes, bundleBytes);   // zeiban.wasm, zeiban.json, zeiban.bin
```

The three files ship in the package (`zeiban/zeiban.wasm`, `zeiban/zeiban.json`, `zeiban/zeiban.bin`).

From the command line, one JSON object per line in, one per line out:

```sh
echo '{"name": "Womens tote bag"}' | npx zeiban
```

A line that cannot be answered (broken JSON, a wrong `prefix`) gets `{"error": "reason"}` and the next line is still answered.

## What to expect

- **Input, response and questions**: the fields are the same as the native binary. See the [README](https://github.com/ikenokazuki/zeiban/blob/main/README.en.md), which also covers measured accuracy and the limits. The model proposes a code and, when it is unsure, a question with up to five options. The answers are a reference for classification: they are not legal advice and not a decision of a customs authority, and the duty rates are the basic columns of the tariff schedule (additional duties are not included).
- **Speed**: WebAssembly runs on one thread. The median per item was about 0.6 s on x86-64 and 1.0–1.5 s on ARM64 (GitHub-hosted runners, Node 22, 64 inputs with a median of 78 tokens), against 0.10 s (x86-64, AVX2) and about 0.3 s (ARM64, NEON) for the native binary on the same machines and inputs. For throughput, use the native binary: `pip install zeiban`, or the [releases](https://github.com/ikenokazuki/zeiban/releases).
- **Memory**: the bundle is copied into WebAssembly memory. Peak resident memory in Node was about 230 MB.
- **Same answers everywhere**: the module has no imports and gives the same response on every platform.

## License

The code is Apache-2.0. The bundle contains data from the US tariff schedule and third-party model weights that carry their own terms; see [NOTICE](https://github.com/ikenokazuki/zeiban/blob/main/NOTICE).
