# zeiban (税番)

[日本語](README.md) | English

A small model that predicts the 10-digit code of the US Harmonized Tariff Schedule (HTS) from a product text (name, material, categories, description). It runs on CPU only and uses no LLM and no network at inference time.

The current version is `v0.7.0`. This file describes the current version only. What changed in each version, comparisons with earlier versions, and experiments that were not adopted are in [CHANGELOG.en.md](CHANGELOG.en.md).

- **Compact**: one `81.2 MB` bundle (`zeiban.bin`, `81,177,432` bytes), about `119 MB` peak resident memory, `0.11 s` median per item (AVX2; p95 `0.42 s`; see [Speed and size](#speed-and-size)).
- **Answers with its doubts**: the 10-digit code, calibrated confidence, alternates, the basic duty rate, and **clarifying questions**: up to 3 steps (attribute → 6 digits → 10 digits, at most 5 options each); the question text, and names up to 6 digits, also come in Japanese (the wording of Japan's tariff schedule; 8 and 10 digits are English only, see [Japanese names](#japanese-names)); when no 6-digit option fits, "none of these" moves on to the next candidates ([Questions and follow-up calls](#questions-and-follow-up-calls)).
- **Follows tariff revisions**: a daily watcher archives every HTS release and diff. The tables inside the model (tree, row texts, duty rates, attributes) are data, not weights, and `hts/rev_update.py` rebuilds them for a new release without retraining ([Following tariff revisions](#following-tariff-revisions)).
- **English and Japanese** product texts, read by one multilingual reader ([Japanese](#japanese)).
- **Three runtimes + optional reference companion**: native Rust binary, WebAssembly, and Python, plus an optional stdlib-only SQLite FTS5 companion (**`zeiban-ref.sqlite`**, `22.2 MB`, `py/zeiban_ref.py`) for offline search of USITC legal notes (`117`) and public CBP rulings (`38,825`).

This file is a shorter English version of the [Japanese README](README.md), which is the complete write-up.

> **Read this first**
>
> - The top-1 10-digit code is not accurate enough to file a customs entry as is. On held-out test items, top-1 accuracy without questions is `49.7%` at 10 digits and `61.4%` at 6 digits for ruling-like text, `32.0%` / `48.3%` for short e-commerce titles, and `92.9%` at 6 digits for everyday goods ([Test results](#test-results)). The intended use is to check the 6-digit code and the confidence, and narrow 10 digits with the alternates and the questions (answering the questions correctly reaches `75.2%` on ruling-like text, `76.8%` on e-commerce titles, and `83.0%` on post-training rulings within 3 questions of about `4.3` options each).
> - Read the confidence mainly at 6 digits. `sixDigitConfidence >= 0.9` is given to `146` of `720` test items and is right `95.2%` of the time. `confidenceScore >= 0.9` (10 digits) is given to `20` of `622` items and is right `80.0%` of the time, short of `90%`. Plastics, base metals and machinery/electrical goods are wrong more often even at a high 6-digit confidence ([Calibration](#calibration)).
> - A 24-layer reader runs on CPU: `0.11 s` median / p95 `0.42 s` per item with AVX2, about `0.3 s` on ARM64 (NEON), `0.92 s` median with neither. If a faster or smaller bundle is needed, the current binary reads the bundles of earlier versions as they are (`v0.2.1`: `6–36 ms` per item, `61.0 MB`; `v0.3.0`: `55.1 MB`; see [CHANGELOG.en.md](CHANGELOG.en.md#using-earlier-bundles)).
> - This is not a customs ruling or legal advice. Duty rates are the basic columns of the tariff schedule; additional duties are not included.

## Contents

- [Usage](#usage)
- [Accuracy](#accuracy)
- [Speed and size](#speed-and-size)
- [How it works](#how-it-works)
- [Data](#data)
- [Following tariff revisions](#following-tariff-revisions)
- [Strengths and limits](#strengths-and-limits)
- [Version history and what did not help](#version-history-and-what-did-not-help)
- [License and attribution](#license-and-attribution)

## Usage

The easiest way is a package. The model data (the bundle, 81 MB) comes with it, so it works right after the install.

```sh
pip install zeiban        # Python: the native binary inside a wheel (no PyTorch, no NumPy)
npm install zeiban        # JavaScript: WebAssembly
```

```python
from zeiban import Zeiban

with Zeiban() as z:
    r = z.classify({'name': 'Mens crew neck t-shirt', 'material': '100% cotton, knitted'})
    print(r['hsCode']['code'], r['sixDigitConfidence'], r['units'])   # 6109100012 ... ['doz.', 'kg']
```

```js
import { open } from 'zeiban';

const z = await open();
const r = z.classify({ name: 'Mens crew neck t-shirt', material: '100% cotton, knitted' });
```

- As commands: `python -m zeiban` and `npx zeiban` (one JSON object per line on standard input, one per line on standard output).
- The **pip** package is the native Rust binary described below plus a thin wrapper that keeps it running and sends it one request per call; speed and memory are those of the binary. Wheels exist for Linux (x86-64 and ARM64, glibc and musl), macOS (Intel and Apple silicon) and Windows (x64). The bundle arrives as a second package, `zeiban-bundle`.
- The **npm** package is WebAssembly (one thread). It gives the same answer everywhere, but takes about 6 times as long as the native binary on x86-64 ([Speed and size](#by-machine-and-runtime-same-inputs)).
- To use another bundle (for example one rebuilt for a newer HTS revision), pass its folder: `Zeiban('bundle-folder')`, `open('bundle-folder')`.

To build it yourself or place the files by hand, there are three ways to run it. Input and response have the same form in all of them.

- **Native Rust binary** (steps 1–3 below): fast and small. Build it with Rust, or take `zeiban-linux-x86_64` from [Releases](https://github.com/ikenokazuki/zeiban/releases/tag/v0.7.0).
- **WebAssembly** ([below](#webassembly)): nothing to build; runs inside a JavaScript runtime without a separate process.
- **Python reference implementation** ([below](#python)): the same computation written in torch and numpy (not the pip package `zeiban`).

### 1. Build the binary

Rust is required (checked with 1.91).

```sh
git clone https://github.com/ikenokazuki/zeiban.git
cd zeiban/rs
cargo build --release
```

This produces `rs/target/release/zeiban` (about `0.9 MB`, `984,016` bytes stripped). Checked on x86-64 Linux. It also builds, passes its tests and runs on ARM64 Linux and macOS (checked on GitHub-hosted runners: see [Speed and size](#by-machine-and-runtime-same-inputs)). x86-64 CPUs with AVX2, and ARM64 (NEON), use dedicated dynamic `int8` (`K=64`) kernels; others fall back to plain Rust automatically (`ZEIBAN_PORTABLE=1` forces plain Rust; `ZEIBAN_FP32=1` forces FP32). A prebuilt `zeiban-linux-x86_64` binary (`glibc`) is also attached to the release (sha256 `c357e5a59c171bbd91d4a28bae062bbf12e9ced244334c227617f9284f21f172`).

### 2. Get the bundle

The bundle (weights, tariff tree, index, attribute table) and its manifest go in one folder.

```sh
mkdir -p ../bundle && cd ../bundle
curl -LO https://github.com/ikenokazuki/zeiban/releases/download/v0.7.0/zeiban.bin
curl -LO https://github.com/ikenokazuki/zeiban/releases/download/v0.7.0/zeiban.json
echo "d117e9fdf841a69a3303675e3afcf10a898bd80bf135e5a9e162f062501ee6bb  zeiban.bin" | sha256sum -c
echo "518f80e7338b9dc0e18abcadd26f5445ddeba534f84100551629776bdb3ed42d  zeiban.json" | sha256sum -c
```

Optionally, download the SQLite FTS5 reference companion pack (`zeiban-ref.sqlite`) for offline USITC legal notes and CBP rulings (not required for inference):

```sh
curl -LO https://github.com/ikenokazuki/zeiban/releases/download/v0.7.0-ref-v60n30/zeiban-ref.sqlite
curl -LO https://github.com/ikenokazuki/zeiban/releases/download/v0.7.0-ref-v60n30/NOTICE.ref-pack.txt
echo "fc6acdef70134626f7604842d8c417f356116ad3cc6944a7cc658df79b8c2c2a  zeiban-ref.sqlite" | sha256sum -c
echo "b65971d8da1973f80a7adedc11943916b84ea608c03bf3ff23304866219f5c5a  NOTICE.ref-pack.txt" | sha256sum -c
```

The bundles and binaries of earlier versions (`v0.1.0`–`v0.6.2`) remain in the releases, and the current binary reads earlier bundles as they are (sizes and sha256 of each: [CHANGELOG.en.md](CHANGELOG.en.md#using-earlier-bundles)).

### 3. Run

One JSON object per line on standard input, one JSON object per line on standard output. A line that cannot be read or answered (broken JSON, a `prefix` with the wrong number of digits, …) gets `{"error": "reason"}` in its place, and the next line is answered as usual.

```sh
echo '{"name": "Womens tote bag"}' | ../rs/target/release/zeiban .
echo '{"name": "メンズ 半袖 Tシャツ", "material": "綿100% ニット"}' | ../rs/target/release/zeiban .
```

Input fields:

| Field | Content |
|---|---|
| `name` | Product name (required) |
| `material` | Material (optional) |
| `categories` | Shop categories: a string or a list of strings (optional) |
| `description` | Description (optional) |
| `prefix` | Leading digits you already know: 2, 4, 6, 8 or 10 digits (optional; see [Questions and follow-up calls](#questions-and-follow-up-calls)) |
| `attrs` | Answers to attribute questions, e.g. `{"material": "textile_cotton"}` or `{"material": ["..."]}` (`null` to skip; optional) |
| `skip` | Leading digits to exclude from the candidates (strings of 2, 4, 6, 8 or 10 digits). After choosing "none of these" on the 6-digit question, pass its `noneOfThese.skip` as is (optional) |
| `questionMode` | `"guided"` (default: attribute → 6-digit → 10-digit questions of at most 5 options) or `"prefix"` (asks the split of the tree directly, up to 30 options; optional) |
| `attrMode` | How an attribute answer is applied: `"wsoft"` (default: weighted penalty on leaves that do not match), `"soft"`, or `"hard"` (optional) |
| `confirm` | With `"questionMode": "prefix"`, `true` asks from the top level without skipping confident levels (optional) |

Material and categories work better in their own fields than inside the description. Input is cut at 256 tokens.

Example response (formatted; long strings shortened with "…", one alternate and two options shown):

```json
{
  "hsCode": {
    "code": "4202924500",
    "description": "ARTICLES OF LEATHER; … > Trunks, suitcases, … > Other: > With outer surface of sheeting of plastics or of textile materials: > Travel, sports and similar bags: > Other (other than: With outer surface of textile materials)",
    "descriptionJa": "革製品及び動物用装着具並びに旅行用具、… > 旅行用バッグ、… > その他のもの（トランク、…以外） > 外面がプラスチックシート製又は紡織用繊維製のもの"
  },
  "sixDigit": "420292",
  "confidenceScore": 0.45,
  "sixDigitConfidence": 0.87,
  "dutyRate": {
    "general": "20%",
    "special": "Free (A,AU,BH,CL,CO,D,IL, JO,KR,MA,NP,OM,P,PA,PE,R,S, SG) 17.5% (E)",
    "other": "45%"
  },
  "units": ["No.", "kg"],
  "alternates": [
    {"code": "4202923131", "description": "… > With outer surface of textile materials: > Of man-made fibers > Other (670)", "descriptionJa": "… > 外面がプラスチックシート製又は紡織用繊維製のもの", "probabilityMass": 0.33, "dutyRate": {"general": "17.6%", "special": "…", "other": "65%"}, "units": ["No.", "kg"]}
  ],
  "questions": [
    {
      "kind": "heading6",
      "digits": 6,
      "prompt": "Which 6-digit product category best matches?",
      "promptJa": "最も近い製品区分（6桁）はどれですか？",
      "ask": true,
      "confidence": 0.87,
      "options": [
        {"prefix": "420292", "label": "Other: > With outer surface of sheeting of plastics or of textile materials:", "diffLabel": "Other: > With outer surface of sheeting of plastics or of textile materials:", "labelJa": "その他のもの（トランク、…以外） > 外面がプラスチックシート製又は紡織用繊維製のもの", "diffLabelJa": "その他のもの（トランク、…以外） > 外面がプラスチックシート製又は紡織用繊維製のもの", "code": "4202924500", "probabilityMass": 0.99, "dutyRate": {"general": "20%", "special": "…", "other": "45%"}},
        {"prefix": "420291", "label": "Other: > With outer surface of leather or of composition leather:", "diffLabel": "Other: > With outer surface of leather or of composition leather:", "labelJa": "その他のもの（トランク、…以外） > 外面が革製又はコンポジションレザー製のもの", "diffLabelJa": "その他のもの（トランク、…以外） > 外面が革製又はコンポジションレザー製のもの", "code": "4202919030", "probabilityMass": 0.007, "dutyRate": {"general": "4.5%", "special": "…", "other": "35%"}}
      ],
      "noneOfThese": {"label": "None of these", "labelJa": "どれでもない", "skip": ["420292", "420291", "420222", "420221", "420229"]}
    }
  ],
  "htsRelease": "2026HTSRev22"
}
```

Response fields:

| Field | Content |
|---|---|
| `hsCode` | The top 10-digit code and its path in the tariff schedule (`description`), with `descriptionJa`, the Japanese names up to 6 digits (see [Japanese names](#japanese-names)) |
| `sixDigit` | The first 6 digits of the top code (the internationally shared part of the HS) |
| `confidenceScore` | Estimated probability that the top 10-digit code is correct (0–1) |
| `sixDigitConfidence` | Estimated probability that the first 6 digits are correct |
| `dutyRate` | Duty columns of the schedule: `general`, `special`, `other` (column 2), in the official wording |
| `units` | Units of quantity of the line (the "Unit of Quantity" column, in the official wording, e.g. `["doz.", "kg"]`; an empty list where the line has none) |
| `alternates` | Up to 4 alternates; `probabilityMass` is the share among the top 5. Each carries its own `dutyRate`, `units` and `descriptionJa` |
| `questions` | Zero or one question at the place where the candidates split |
| `htsRelease` | The HTS release this bundle was built from |
| `codes`, `scores` | The top 5 codes and scores (for checking) |

A second argument to the binary changes the number of top answers (default 5).

### Questions and follow-up calls

When the text alone does not decide the code, the model returns where it is unsure as a question. There are at most 3 steps, each with at most 5 options. The question text comes in English (`prompt`) and Japanese (`promptJa`). Option names come in English (`label`) and Japanese (`labelJa`) for the attribute and 6-digit questions, and in English only for the 10-digit question (US-specific lines with no official Japanese wording).

1. **Attribute (`kind: "attribute"`, first call only)**: asks for the one attribute among seven kept per leaf (`material`, `construction`, `role`, `gender_age`, `power_type`, `domain_use`, `threshold`) that best separates the top candidates (values from the sixth on are merged into one `isOther: true` option). Pass the answer back in `attrs`; leaves that do not match are penalized.
2. **6 digits (`kind: "heading6"`)**: groups the top candidates by their first 6 digits into at most 5 options. Each option carries `diffLabel` (the part of the wording that differs from the other options; `diffLabelJa` in Japanese) and `dutyRate`. Pass the chosen option's `prefix` back. When more candidates remain beyond the options shown, the question carries `noneOfThese` ("none of these"). If no option fits, call again with its `skip` as the input `skip`: the 6-digit codes already shown are excluded and the next options (at most 5) are returned, without an attribute question in between. Choosing it again adds to the excluded codes.
3. **10 digits (`kind: "leaf10"`)**: at most 5 of the remaining 10-digit lines, with `diffLabel` and `dutyRate`.

```sh
echo '{"name": "Mens crew neck t-shirt", "attrs": {"material": "textile_cotton"}}' | ../rs/target/release/zeiban .
echo '{"name": "Mens crew neck t-shirt", "attrs": {"material": "textile_cotton"}, "prefix": "610910"}' | ../rs/target/release/zeiban .

# after choosing "none of these" on the 6-digit question
echo '{"name": "Womens tote bag", "skip": ["420292", "420291", "420222", "420221", "420229"]}' | ../rs/target/release/zeiban .
```

`ask` marks a question worth asking: it is `true` when the 10-digit confidence is below `0.7` (for the 6-digit question, when either the 6-digit or the 10-digit confidence is). `confidence` is the 6-digit confidence on the 6-digit question and the 10-digit confidence on the other two.

`"questionMode": "prefix"` asks the split of the tree directly (a bundle without an attribute table, i.e. one from an earlier version, always answers in this form): going down from the top level, it asks the first level whose confidence is below `0.7`, with up to 30 options. `"confirm": true` asks from the top level without skipping confident levels.

Every call returns an answer and the binary keeps no state. The question is an extra field; it can be ignored if only the top answer is needed.

### Japanese names

Up to 6 digits the HS is shared internationally, so Japan's tariff schedule (the annex of the Customs Tariff Act) has a line with the same number. Responses carry that wording as published.

- `hsCode.descriptionJa` and `alternates[].descriptionJa`: the Japanese names of the chapter, heading and subheading joined with ` > ` (up to 6 digits).
- `labelJa` (the subheading; the heading where it is not divided at 6 digits) and `diffLabelJa` on the options of the 6-digit question, and `labelJa` on the 2-, 4- and 6-digit options of `"questionMode": "prefix"` questions.
- No Japanese field for 8 and 10 digits (US-specific lines) or for the options of the 10-digit question. An absent field is left out, not sent as an empty string.
- For a number whose heading and subheading have no line in Japan's schedule (27.16, electrical energy), `descriptionJa` is the chapter title only ("鉱物性燃料及び鉱物油…"), and its 6-digit option has no `labelJa`.
- The wording is used as published (no translation or rewording). The only additions are ` > ` between parent and child, and, after a subheading named "その他のもの" ("other"), its sibling names as "（…以外）", the same as `Other (other than: …)` in English (cut at 240 characters with "…").
- The table is refetched weekly from e-Gov Law Search ([Following tariff revisions](#following-tariff-revisions)); the current one is the version in force from 2026-06-01.
- Bundles without the Japanese section (up to `v0.6.2`) give no Japanese fields; the other fields are the same.

### Confidence and duty rates

- `confidenceScore` and `sixDigitConfidence` estimate the probability that the top code is right up to that digit. The coefficients were fitted with equal weight on four development sets (e-commerce titles, ruling-like text, post-training rulings, Japan Customs rulings).
- On the first response (no `prefix`), the confidence of level t is `sigmoid(a + b·logit(m_t) + c·score + e·logit(m50_t))`. `m_t` is the share of the top-5 probability that sits on the same node as the top answer, and `m50_t` is the same share counted over the 50 best leaves (`calib2` in the manifest). After an answer (`prefix` given), separate coefficients (`calibPrefix`) are used and the confidence of the answered levels is 1.
- How often a high confidence is right is in [Calibration](#calibration). Read mainly the 6-digit confidence.
- `probabilityMass` is a share among the top candidates, not a calibrated probability.
- `dutyRate` is the basic columns only. Chapter 99 additional duties (Section 232, Section 301, etc.), anti-dumping duties and footnotes are not included. **It is not the amount you will pay.**
- `units` is the unit of quantity of the line (the unit the quantity is reported in), in the official wording (`kg`, `No.`, `doz.`, `m²`, …). Lines with two units return both.

### Routing by confidence

Drawing a line on the confidence in the caller and routing items into **accept as is / ask 1–2 questions / human review** balances effort against correctness.

1. After the first call, accept the answer if the confidence of the digits you need is at or above the line.
2. Otherwise show `questions[0]` up to 1–2 times and call again with the answer. Accept once the confidence reaches the line.
3. If it does not, pass the item to a person together with the top 5 (`alternates`).

Choose the line from the band table in [Calibration](#calibration) (at `sixDigitConfidence >= 0.9`, test items are right `95.2%` of the time). Numbers measured with the confidence of an earlier version at the lines `0.70` (6 digits) and `0.65` (10 digits) are in [CHANGELOG.en.md](CHANGELOG.en.md#3-state-confidence-routing).

### Optional reference companion (CBP rulings & USITC legal notes FTS5)

For low-confidence review and legal verification, [`py/zeiban_ref.py`](py/zeiban_ref.py) (Python 3 stdlib only, zero external packages) queries the optional read-only SQLite FTS5 pack `zeiban-ref.sqlite` (`22.25 MB`, `+0 KB` anonymous RAM):

- **Contents**: `117` USITC `2026HTSRev22` section/chapter legal notes & exclusion clauses (Public Domain) + `38,825` non-reserved training rulings (`< 2025-10-01`; the `38,828` training rows minus 3 rows of 2 rulings revoked or modified in the Customs Bulletin) from `fklc/cbp-rulings-past-2012` (MIT License; strictly isolated from all eval splits).
- **Performance**: `search` p50 `20.1 ms` / p95 `43.5 ms`; `enrich` p50 `19.3 ms` / p95 `47.4 ms`. Completely independent from core `zeiban` inference latency, memory, and scores.

```sh
python3 py/zeiban_ref.py search bundle/zeiban-ref.sqlite "cotton knitted t-shirt" -n 5
python3 py/zeiban_ref.py notes bundle/zeiban-ref.sqlite 61 62 --query "cotton knitted"
```

### Embedding it in another system

The binary answers one line per input line. Keep it running and feed it lines so the bundle load time (about `20 ms`) is paid once. There is no HTTP server inside; add a thin wrapper if needed. An invalid line does not stop the binary: it answers `{"error": "reason"}` for that line only.

### WebAssembly

The same computation is distributed as `zeiban.wasm` (`561,230` bytes, SIMD128, zero imports: it touches no files and no network; the caller reads the bundle and passes it in).

```sh
# in the repository root; bundle/ is the folder from step 2
curl -LO https://github.com/ikenokazuki/zeiban/releases/download/v0.7.0/zeiban.wasm
echo "26d2ac14d095c6fbd89b91ae6dabf10049b9b53afee24a8053fb48196d0b904c  zeiban.wasm" | sha256sum -c

echo '{"name": "Womens tote bag"}' | node js/zeiban.mjs zeiban.wasm bundle
```

The npm package [`zeiban`](https://www.npmjs.com/package/zeiban) holds `zeiban.wasm`, the wrapper and the bundle (`zeiban.json`, `zeiban.bin`); the download is about 62 MB:

```sh
npm install zeiban
echo '{"name": "Womens tote bag"}' | npx zeiban
```

```js
import { open } from 'zeiban';

const z = await open();           // the bundle inside the package; open('bundle-folder') for another one
```

```js
import { readFileSync } from 'node:fs';
import { load } from './js/zeiban.mjs';

const z = await load(readFileSync('zeiban.wasm'), readFileSync('bundle/zeiban.json'), readFileSync('bundle/zeiban.bin'));
const r = z.classify({ name: 'Womens tote bag', material: 'cotton canvas' });
console.log(r.hsCode.code, r.sixDigit, r.dutyRate.general);   // 4202921500 420292 6.3%
```

- It uses WASM SIMD128. The median per item is `0.63 s` on x86-64 and `1.0–1.6 s` on ARM64 (Node 22; on the same inputs the native binary takes `0.10 s` with AVX2 on x86-64 and `0.26–0.28 s` with NEON on ARM64: [table by machine and runtime](#by-machine-and-runtime-same-inputs)). The response is identical on every machine. Against the native binary, on 64 public texts, the 6-digit answer matched on `63` and the top 10-digit answer on `62` (rounding boundaries of the 24-layer dynamic `int8` path).
- WebAssembly runs single-threaded (the `81.2 MB` bundle lives inside wasm memory); use the native AVX2 binary for maximum throughput.
- Build reproducibly with `rs/build-wasm.sh` (Rust `1.91.1`, `wasm32-unknown-unknown`, `wasm-ld` `21.1.7`, `+simd128` enabled by default). Six C-ABI exports: `zb_alloc`, `zb_free`, `zb_load`, `zb_classify`, `zb_out_ptr`, `zb_out_len`.

### Python

`py/zeiban.py` is a reference implementation, separate from the pip package `zeiban` (which ships the native binary: see the top of [Usage](#usage)). It runs the 24-layer reader in torch (FP32) and the rest (lexical scores, tree scoring, confidence, questions) in numpy. Place `tokenizer.json` and `bmx-tokenizer.json` next to the bundle.

```sh
pip install numpy torch tokenizers

# in the repository root; bundle/ is the folder from step 2
curl -L -o bundle/tokenizer.json https://github.com/ikenokazuki/zeiban/releases/download/v0.7.0/tokenizer.json
curl -L -o bundle/bmx-tokenizer.json https://github.com/ikenokazuki/zeiban/releases/download/v0.7.0/bmx-tokenizer.json

echo '{"name": "Womens tote bag"}' | python3 py/zeiban.py bundle
```

```python
import sys
sys.path.insert(0, 'py')
from zeiban import Zeiban

z = Zeiban('bundle')
r = z.classify({'name': 'Womens tote bag', 'material': 'cotton canvas'})
print(r['hsCode']['code'], r['sixDigit'], r['dutyRate']['general'])   # 4202921500 420292 6.3%
```

- Matches the native binary run with `ZEIBAN_FP32=1` on `16/16` items (max score difference `5.9e-5` across first and follow-up calls). The default `AVX2 int8` (`K=64`) path matches on `15/16` top answers and `16/16` questions (scores differ by up to `0.31` from dynamic `int8` rounding). Bundles of earlier versions can be loaded too ([CHANGELOG.en.md](CHANGELOG.en.md#using-earlier-bundles)).
- Checked with Python 3.11, torch 2.9 (CPU), numpy 2.4, tokenizers 0.22.

### Hugging Face

The bundle, the tokenizer definitions, and `zeiban.py` are also hosted in one folder at <https://huggingface.co/ikeno-ada/zeiban>:

```python
import sys
from huggingface_hub import snapshot_download

d = snapshot_download('ikeno-ada/zeiban')
sys.path.insert(0, d)
from zeiban import Zeiban

z = Zeiban(d)
r = z.classify({'name': 'Womens tote bag', 'material': 'cotton canvas'})
print(r['hsCode']['code'], r['sixDigit'], r['dutyRate']['general'])   # 4202921500 420292 6.3%
```

The content is the same as GitHub release `v0.7.0` (same sha256 for `zeiban.bin` and `zeiban.json`). Earlier versions are at revisions `v0.6.2`, `v0.6.1`, `v0.6.0`, `v0.5.1`, `v0.5.0`, `v0.4.0`, and `v0.2.1` (`v0.3.0` is on GitHub Releases only).

## Accuracy

### How it was measured

- **Metric**: top-1 exact match at 10 digits and 6 digits.
- **Test items** (held out for the final scoring):
  - Ruling-like text: ATLAS test 200 items (the main reading uses the 145 items left after removing 55 near-duplicates of training rows).
  - Short e-commerce titles: 422 items of HSCodeComp (a random 2/3 split made before looking at results).
  - Everyday goods: 98 items from Sora's evaluation set (6-digit gold labels).
  - Japan Customs rulings: 1,788 items (6-digit gold labels; [Japanese](#japanese)).
- **Post-training rulings**: 2,997 rows issued after the training data, from `fklc/cbp-rulings-past-2012`. Half (`1,594` rows) is used during development and to fit the confidence; the other half (`1,403` rows, `910` rulings) is used only to score a frozen version ([Rulings issued after the training data](#rulings-issued-after-the-training-data)).
- **Development items** (`134` ATLAS without near-duplicates, `210` HSCodeComp, `52` everyday goods, `858` Japan Customs): used for training choices, fitting the confidence, and choosing the design.
- **Test items are scored once, after a version is frozen.** Weights, coefficients and code are not changed after seeing the result. They have been used five times so far (`v0.1.0`, `v0.3.0`, `v0.4.0`, `v0.5.0`, `v0.5.1`; the Japan Customs test items seven times), and no design or coefficient was ever chosen from a test result. Of the numbers in this file, the answers without questions (top-1, top-5) have not changed since `v0.4.0` (checked item by item), the question flows were scored with `v0.5.0`, and the confidence with `v0.5.1`. `v0.6.0` and `v0.6.1` give the same answers without questions and the same confidence as `v0.5.1`, so the test items were not scored again (the "none of these" added in `v0.6.0` was checked on development items only).
- The sets are small, so differences of a few points are not meaningful. Intervals are 95% from item-level bootstrap resamples.

### Test results

| | Needed at run time | Ruling-like text, 10d / 6d | E-commerce titles, 10d / 6d | Everyday goods, 6d |
|---|---|---|---|---|
| Items | | 145 | 422 | 98 |
| **zeiban (no questions)** | CPU, 81.2 MB | **0.497** / **0.614** | **0.320** / **0.483** | **0.929** |
| – 95% interval | | 0.414–0.579 / 0.538–0.690 | 0.277–0.363 / 0.436–0.531 | 0.878–0.969 |
| – gold code in top 5 | | 0.676 / 0.800 | 0.583 / 0.652 | 0.959 |
| – **after 3 questions answered correctly** (always-ask flow) | CPU, 4.3 options on average | **0.752** / **0.862** | **0.768** / **0.810** | **0.990** |
| Lexical index alone (no model; measured with the index of an earlier version) | CPU | 0.352 / 0.448 | 0.156 / 0.270 | 0.765 |
| Public 6-digit model (`Kenpache`, 570M parameters) | CPU | — / 0.731 | — / 0.353 | 0.786 |

- On all 200 ATLAS test items: `0.545` at 10 digits, `0.660` at 6 digits, `0.695` / `0.810` in the top 5.
- The main English measure (mean 10-digit accuracy across ATLAS 145 and HSCodeComp 422) is `0.408`.

Targets set before development:

| Target | Current version | |
|---|---|---|
| Everyday goods (98), 6 digits ≥ 65% | `92.9%` | met |
| ATLAS test (all 200), 10 digits > 40.0% (Atlas) | `54.5%` | met |
| HSCodeComp test (422), 10 digits ≥ 30% | `32.0%` | met |
| Accuracy ≥ 90% among answers with confidence ≥ 0.9 | 6d `95.2%` (`146` items), 10d `80.0%` (`20` items) | 6d met, 10d not met |
| Bundle size / resident memory / latency (`80 MB` / `200 MB` / p95 `550 ms`) | `81.2 MB`, `118.8 MB`, p95 `0.42 s` | met |

The size, memory and latency target was `60 MB` / `80 MB` / `1 s` at the start; it was revised to the values above when the reader became 24 layers.

### Rulings issued after the training data

Rows from `fklc/cbp-rulings-past-2012` dated 2025-10-01 to 2026-07-23 (2,997 rows) are in neither the training data nor the index. They are split in half by ruling number: one half (`1,594` rows) is used in development and to fit the confidence, the other (`1,403` rows, `910` rulings) only to score a frozen version.

| Rows | Input | 10d top-1 | 6d top-1 | 4d top-1 | Gold 10d code in top 5 |
|---|---|---|---|---|---|
| **Reserved half** (1,403) | Name + description | **0.490** | **0.623** | **0.724** | **0.722** |
| 〃 | Name only | **0.274** | **0.357** | **0.461** | **0.446** |

10 digits are counted on the `1,291` rows whose gold code is a 10-digit line of the current schedule.

- With questions answered correctly (always-ask flow, name + description): 10 digits `0.490 → 0.607 → 0.773 → 0.830` (3 questions; 95% interval `0.809–0.849`; `1.92` questions on average), 6 digits `0.850`.
- The training data contains rulings from the same source up to 2025-09. The similar writing style makes this set easier than text from other sources.
- Accuracy per confidence band (row counts in parentheses):

  | Input | Digits | 0–0.5 | 0.5–0.7 | 0.7–0.9 | ≥ 0.9 |
  |---|---|---|---|---|---|
  | Name + description | 6 | 0.314 (366) | 0.555 (326) | 0.730 (382) | 0.909 (329) |
  | Name + description | 10 | 0.321 (756) | 0.619 (310) | 0.840 (131) | 0.926 (94) |
  | Name only | 6 | 0.136 (616) | 0.285 (239) | 0.474 (285) | 0.814 (263) |
  | Name only | 10 | 0.154 (866) | 0.385 (231) | 0.532 (111) | 0.880 (83) |

### Answering questions

Top-1 accuracy (10 digits; 6 digits for everyday goods) when the questions are answered correctly, on the test items. "Answered correctly" means choosing the option that contains the gold branch or attribute value and calling again; if no option does, the flow stops there.

| Items | Flow | 0 | 1 | 2 | 3 | Questions on average |
|---|---|---|---|---|---|---|
| Ruling-like text (145) | always ask | 0.497 | 0.600 | 0.710 | **0.752** | 1.96 |
| 〃 | follow `ask` | 0.497 | 0.593 | 0.697 | **0.724** | 1.48 |
| E-commerce titles (422) | always ask | 0.320 | 0.462 | 0.640 | **0.768** | 2.02 |
| 〃 | follow `ask` | 0.320 | 0.434 | 0.578 | **0.668** | 1.49 |
| Everyday goods (98, 6d) | always ask | 0.929 | 0.980 | 0.990 | **0.990** | 1.12 |
| 〃 | follow `ask` | 0.929 | 0.969 | 0.980 | **0.980** | 0.69 |
| Main English measure (mean 10d) | always ask | 0.408 | 0.531 | 0.675 | **0.760** (0.719–0.797) | — |
| 〃 | follow `ask` | 0.408 | 0.513 | 0.637 | **0.696** (0.653–0.737) | — |

- A question has `4.3–4.4` options on average. At 6 digits, e-commerce titles reach `0.483 → 0.661 → 0.810` in the always-ask flow (2 questions).
- "Answered correctly" is an upper bound: a user may be unable to choose even after reading the official wording.
- The table above was measured without "none of these". The flow that chooses it when no 6-digit option holds the gold code was measured on development post-training rulings only (not on the test items; always-ask flow, up to 3 questions): 6-digit accuracy rises from `0.634` to `0.690` for plastics/rubber, `0.776` to `0.851` for base metals, `0.871` to `0.945` for machinery/electrical, and `0.870` to `0.923` for other goods, at `0.3–0.4` more questions on average. Right after "none of these", the new top answer is rarely right (`9.9%` at 6 digits, all with a 6-digit confidence below `0.5`), so choose from the next options instead of accepting it.
- Numbers for the form that asks the split of the tree directly (`"questionMode": "prefix"`) are in [CHANGELOG.en.md](CHANGELOG.en.md#v050).

### Japanese

Japanese text is read by the same 24-layer reader as English.

Advance classification rulings published by Japan Customs (9,039 rows processed 2023-11-16 to 2026-11-13; gold labels are the first 6 digits of the Japanese code, which are shared internationally). Before looking at results, 20% of the registration numbers were set aside as test items and 10% as development items; the remaining 70% was added to training. The test set has `1,788` items (`1,787` with non-empty text for "facts only").

| Input | 6d top-1 (95% interval) | 4d / 2d | Gold 6d code in top 5 | Items with `sixDigitConfidence >= 0.9` (accuracy) |
|---|---|---|---|---|
| Product name only | **0.695** (0.673–0.715) | 0.815 / 0.903 | 0.837 | 610 (0.948) |
| Name + summary | **0.842** (0.825–0.858) | 0.911 / 0.949 | 0.924 | 457 (0.989) |
| Facts only (materials, process, use) | **0.677** (0.655–0.697) | 0.755 / 0.827 | 0.801 | 213 (0.930) |

- **Many items resemble past rulings.** `39%` of the test items (`689`) have a near-duplicate (word overlap `0.8` or more) on the training side. Counted separately:

  | Input | With a near-duplicate (689) | Without (1,099) |
  |---|---|---|
  | Product name only | 0.739 | 0.668 |
  | Name + summary | 0.958 | 0.769 |
  | Facts only | 0.888 | 0.544 |

- Whether Japan and the US ever assign the same goods to different 6-digit codes was not examined. Where they do, what was learned from Japanese rulings is an error for the US.

Source: Japan Customs website, "Advance Classification Ruling Cases" (<https://www.customs.go.jp/searchsv/jitsv001.jsp>), listing retrieved 2026-11-16 and processed. The texts themselves are not in this repository.

### Calibration

The yardstick is: at 6 digits, how often a high confidence is right, how many items get one, and how evenly across kinds of goods. Short titles often cannot be decided to 10 digits even by a person, so overall top-1 accuracy mostly reflects how much the input says.

Top-1 accuracy per confidence band on the test items (item counts in parentheses; 10 digits by `confidenceScore`, 6 digits by `sixDigitConfidence`):

| Items | Digits | 0–0.5 | 0.5–0.7 | 0.7–0.9 | ≥ 0.9 |
|---|---|---|---|---|---|
| Ruling-like text (all 200) | 10 | 0.398 (118) | 0.680 (50) | 0.913 (23) | 0.778 (9) |
| Ruling-like text (all 200) | 6 | 0.437 (71) | 0.571 (35) | 0.804 (56) | 0.947 (38) |
| E-commerce titles (422) | 10 | 0.220 (287) | 0.487 (76) | 0.542 (48) | 0.818 (11) |
| E-commerce titles (422) | 6 | 0.297 (155) | 0.495 (99) | 0.545 (121) | 0.915 (47) |
| Everyday goods (98) | 6 | 0.333 (3) | 0.667 (9) | 0.960 (25) | 0.984 (61) |

- **`sixDigitConfidence >= 0.9`**: `146` of `720` test items, right `95.2%` of the time (`139/146`; everyday goods `98.4%`, ruling-like text `94.7%`, e-commerce titles `91.5%`). On the reserved post-training rulings (name + description): `329` rows at `90.9%`.
- **`confidenceScore >= 0.9` (10 digits) is short of 90%**: `20` of `622` test items at `80.0%`. The band is small (`16/20`, 95% interval `0.56–0.94`); the same band on post-training rulings (name + description) is `94` rows at `92.6%`. On e-commerce titles the `0.7–0.9` band at 10 digits is only `0.542`. Do not decide 10 digits on confidence alone; use the candidates and the questions.
- **The high-confidence band is uneven across kinds of goods.** On post-training rulings (development half, `1,447` items, counted out-of-fold), 6-digit accuracy at `>= 0.9` by true section is `0.41` for plastics/rubber (Ch. 39–40), `0.66` for base metals (Ch. 72–83), `0.78` for machinery/electrical (Ch. 84–85), and `0.93–1.00` elsewhere; by predicted section it is `0.58` for plastics/rubber, `0.81` for machinery/electrical, `0.87` for miscellaneous goods, furniture and toys (Ch. 94–97), and `0.92` or more elsewhere. Confusions between chapters defined by material and chapters defined by function happen at high confidence. Check goods of these kinds with the candidates and questions even when the confidence is high.
- **Title-only ruling text** reaches only `81.4%` at `sixDigitConfidence >= 0.9` (`263` rows). No rows of this form were used to fit the confidence. Treat name-only input with care even at a high confidence.

### Other libraries that run locally (same items)

We searched npm and PyPI for packages that handle HS / HTS codes (2026-12-08; the npm registry search and the full list of PyPI project names). Most of what exists is either a front end to an external API or LLM, or a code lookup / validation / duty calculator; few turn a product text into a code on the local machine. The ones we could run were measured on the same items and the same text as zeiban.

Items: `644` development items (`210` e-commerce titles, `134` ruling-like texts, `300` post-training rulings). No test items were used. Numbers are top-1 accuracy.

| | How it works | 2d | 4d | 6d | 10d | Gold 6d in top 5 | Install size |
|---|---|---|---|---|---|---|---|
| **zeiban `v0.6.2`** | small model (up to 10 digits) | **0.865** | **0.744** | **0.635** | **0.475** | **0.795** | 80 MB |
| Hugging Face `ENTUM-AI/hscode-classifier-en` | BERT (up to 6 digits) | 0.432 | 0.241 | 0.121 | — | 0.233 | 863 MB + PyTorch |
| npm `tariff-engine` 0.3.1 | rule tree (up to 6 digits, no AI at run time) | 0.332 | 0.155 | 0.085 | — | 0.138 | 2.6 MB |
| npm `hscode-search` 1.3.0 | fuzzy search over HS descriptions (up to 6 digits) | 0.123 | 0.037 | 0.014 | — | 0.040 | 3.1 MB |

- The order is the same in each group (6 digits; e-commerce titles / ruling-like text / post-training rulings: zeiban `0.562` / `0.657` / `0.677`, `ENTUM-AI/hscode-classifier-en` `0.110` / `0.119` / `0.130`, `tariff-engine` `0.057` / `0.090` / `0.103`).
- **This may favour zeiban.** These development items were used to fit zeiban's confidence and to choose its design (not to train the weights). The other tools' training data is unknown. Their self-reported numbers (`ENTUM-AI/hscode-classifier-en`: `90.1%` at 6 digits on its own validation set; `tariff-engine`: `76%` at 2 digits and `59%` at 4 digits on 144 cases) are on different items and are not lined up here.
- **Some of this is outside the tools' intended use.** `ENTUM-AI/hscode-classifier-en` is right on the wording of the tariff schedule itself but often wrong on the wording of real products. `tariff-engine` currently has rules for 20 chapters. `hscode-search` is a keyword search, and passing a whole product text is not what it is built for (with only the first 6 words: `0.016` at 6 digits, no answer for `14.4%` of the items).
- PyPI `hts-lookup` 0.2.1 was run on the same items but is not in the table. It is a tool for validating codes and looking up rates; its search returns only rows that contain every word, so it returned no candidate for any of the `644` product texts.
- Method: each tool received the same text zeiban receives, as one string. Third-party code ran inside containers with the network cut off. `tariff-engine` 0.3.1 was loaded from `dist/src/index.js` with its package folder as the working directory.
- Speed (same machine, same `60` items, median per item): zeiban `0.12 s` (about `118 MB` resident), `ENTUM-AI/hscode-classifier-en` `1.5 s` (about `1.3 GB` resident), `tariff-engine` `0.02 s`.
- **What zeiban does not beat**: the public 6-digit model (`Kenpache`, 570M parameters) is higher at 6 digits on ruling-like text ([Test results](#test-results)). Systems that call an external API or LLM were not measured on the same items, because evaluation texts are not sent outside.

## Speed and size

Measured with the current bundle and binary (2026-12-15) on an AMD EPYC VM (2 threads; the machine is shared, so runs vary by 20–30%). Input: 128 public texts (64 post-training rulings + 64 e-commerce texts; median `62.0` / p95 `199.6` tokens).

| | AVX2 kernels | Plain Rust (`ZEIBAN_PORTABLE=1`, 64 items) |
|---|---|---|
| Load (until the first item can be read) | `19.78 ms` | `23.64 ms` |
| Latency: median / mean | `114.74 ms` / `143.04 ms` | `915.97 ms` / `1060.18 ms` |
| Latency: **p95** / max | **`424.98 ms`** / `592.01 ms` | `3083.14 ms` / `3904.81 ms` |
| Peak resident memory (`VmHWM`) | **`118.81 MB`** | `116.41 MB` |

(Other runs measured `126.77–165.66 ms` median / `450.24–519.47 ms` p95 with AVX2.)

### By machine and runtime (same inputs)

Measured on GitHub-hosted runners with the same 64 public inputs for every runtime (2026-12-06). The inputs are built from official HTS descriptions and are longer than those of the table above (median `78` tokens, p95 `240`). The scripts are in [`bench/`](bench/); [`.github/workflows/arm64.yml`](.github/workflows/arm64.yml) runs them.

| Machine | Runtime | Load | Median per item | p95 | Peak resident memory |
|---|---|---|---|---|---|
| Linux x86-64 (4 CPUs) | Native binary (AVX2) | `11 ms` | **`100 ms`** | `352 ms` | `111 MB` |
| | Native binary (plain Rust) | `14 ms` | `913 ms` | `2,880 ms` | `105 MB` |
| | WebAssembly (Node 22) | `128 ms` | `633 ms` | `2,209 ms` | `231 MB` |
| Linux ARM64 (4 CPUs) | Native binary (NEON) | `9 ms` | **`283 ms`** | `1,071 ms` | `108 MB` |
| | Native binary (plain Rust) | `9 ms` | `894 ms` | `2,936 ms` | `108 MB` |
| | WebAssembly (Node 22) | `160 ms` | `1,584 ms` | `5,264 ms` | `239 MB` |
| macOS ARM64 (3 CPUs) | Native binary (NEON) | `49 ms` | **`260 ms`** | `752 ms` | `146 MB` |
| | Native binary (plain Rust) | `11 ms` | `784 ms` | `2,284 ms` | `142 MB` |
| | WebAssembly (Node 22) | `181 ms` | `1,038 ms` | `3,068 ms` | `262 MB` |

- **On ARM64 the NEON kernels are about 3 times as fast as plain Rust** (`3.2` times on Linux, `3.0` on macOS). They still take about 3 times as long as AVX2 on x86-64. macOS runners vary a lot between runs (other runs measured NEON medians of `168–406 ms`).
- **How the answers agree**: the WebAssembly response is identical on the three machines. Between native binaries (AVX2 on x86-64, NEON on ARM64 Linux and macOS), the top 10-digit answer and the 6-digit answer matched on `63–64/64` (rounding boundaries, the same kind of difference as between AVX2 and plain Rust on x86-64). Accuracy on the evaluation sets has not been measured on ARM64.

| In `zeiban.bin` | MB |
|---|---|
| 24 layers of the reader (`L0,1,2,23` 4-bit + `L3..L22` 2-bit) | 39.12 |
| Token embeddings (49,106 tokens, 8-bit) | 12.77 |
| Lexical index (BMX, 19,926 leaves) | 12.27 |
| Node vectors (38,276 nodes, 4-bit) | 5.05 |
| Per-layer embeddings (`PLE`, 12,288 entries) | 3.20 |
| Row texts, tree, duty rates | 2.68 |
| Lexical tokenizer tables & NFKC tables | 2.44 |
| Reader BPE tokenizer tables | 1.89 |
| Japanese names (`label_ja`, 2, 4 and 6 digits) | 0.93 |
| Projections, norms, and other | 0.70 |
| Leaf attribute table (`leaf_attr`) | 0.08 |
| Units of quantity (`units`, `leaf_units`) | 0.04 |
| **Total** | **81.18** (`81,177,432` bytes) |

(Optional reference companion `zeiban-ref.sqlite`: `22.25 MB`, `RssAnon +0 KB`.)

- The bundle is memory-mapped, so `81 MB` of the resident footprint is the file itself.
- The latency covers tokenizing, index lookup, the 24-layer reader, scoring and taking the top 5 (not JSON reading and writing).

## How it works

How the files are split (a core up to 6 digits and one pack per tariff for the 8 and 10 digits), why the US and the EU decide the 6 digits differently, the runtimes and packages, and how revisions are rebuilt are described in [docs/architecture.en.md](docs/architecture.en.md). This section covers the reader and the scoring.

```
product text (name, material, categories, description)
   │
   ├─(1) word-match path ─ BMX index over 19,926 leaf documents ─→ top 64 leaves and scores
   │
   └─(2) meaning path ─ tokenizer (BPE, at most 256 tokens)
                        → 24-layer mixed 2/4-bit reader (width 512) → mean of tokens, projected to 768-dim h
                        → five query vectors q_t (2, 4, 6, 8, 10 digits)
                        → cosine with the node vectors e_t
   ▼
(3) level score   s_t = scale_t × cos(q_t, e_t) + λ_t × BMX_t
(4) leaf score    = sum of the five log softmax(s_t) along the path of the leaf
   ▼
top 5 codes → calibrated confidence, question, duty rates
```

- **Reader**: all 24 text layers of [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) (Apache-2.0, width 512, 4 heads, full attention at layers `5, 11, 17, 23`, local attention elsewhere, per-layer embeddings `PLE`), distilled from an unquantized 24-layer teacher (`12,000` steps) using 21,000 total steps of QAT: pure 2-bit across all 24 layers stalled on e-commerce/title-only inputs, so layers `0, 1, 2, 23` (where perturbation sensitivity concentrates) are kept at 4-bit and layers `3–22` at 2-bit (`k128_v1` layout).
- **Dynamic `int8` (`K=64`) kernels**: on x86-64 AVX2, weights and activations are multiplied in `int8` blocks (`vpmaddubsw`), matching `ZEIBAN_FP32=1` / Python within `~0.2–0.3` log-score units (`15/16` top-1 agreement; `ZEIBAN_FP32=1` matches Python `16/16` within `5.9e-5`).
- **Reduced vocabulary & node vectors**: 49,106 of 262,144 tokens (no unknowns; unused tokens split shorter), 38,276 pre-computed 4-bit node vectors, BMX lexical index (arXiv:2408.06643), and `bundle + ec10` training rows. See the [Japanese README](README.md#モデルの作り) for complete training details.

## Data

| Data | Source | License | Use | Size |
|---|---|---|---|---|
| Tariff schedule (HTS) | US International Trade Commission (`2026HTSRev22`) | Work of the US Government | Tree, row texts, duty rates, units of quantity | 19,926 leaves, 38,276 nodes |
| Ruling Q&A (`ATLAS`) | `Dayanand314Krishna/cross_rulings_hts_dataset_for_tariffs` | Apache-2.0 | Training + dev/test eval | 18,233 train rows |
| US CBP ruling rewrites | `orlandowhite/hts-cross-rulings` (LLM product rewrites only) | US Govt rulings | Training and index | 40,007 rewrites |
| CBP extracted product rows | `fklc/cbp-rulings-past-2012` | MIT | Pre-2025-09 train; later eval | 38,815 train, 2,997 eval |
| Synthetic product names | LLM (Claude Haiku 5.5), checked by 2nd LLM call | Own work | Training and index | 350,251 kept |
| E-commerce product texts | Amazon ESCI & `Shopify/product-catalogue` (Gemini-labelled) | Apache-2.0 | Training (`bundle + ec10`) | 23,588 products |
| E-commerce gold benchmark | `ATH-MaaS/HSCodeComp` | Apache-2.0 | Evaluation only | 632 (210 dev / 422 test) |
| Japan Customs rulings | Japan Customs website | Website terms | 70% train / 10% dev / 20% test | 9,039 rows |
| UK Advance Tariff Rulings | HM Revenue & Customs | Open Government Licence v3.0 | Training (6-digit labels) | 6,172 rulings |
| Japanese tariff names | Annex of Japan's Customs Tariff Act (Act No. 54 of 1910), from the e-Gov Law Search API (v2); version in force from 2026-06-01 | Laws are not subject to copyright in Japan (Copyright Act, Art. 13) | Japanese names in responses (up to 6 digits); not used for training | 96 chapters, 1,227 headings, 5,611 subheadings |

Training data, raw rulings, and training scripts are not in this repository; leak guards drop near-duplicate ATLAS/calibration rulings and keep post-2025-10 rulings strictly separated.

## Following tariff revisions

The daily watcher (`.github/workflows/watch.yml`) and weekly Customs Bulletin watcher (`.github/workflows/bulletin.yml`) track HTS updates under `releases/` (through `2026HTSRev24`), `diffs/`, and `bulletins/`. `hts/rev_update.py` rebuilds tree, labels, duties, units of quantity, BMX, and `leaf_attr` from any new USITC release without retraining, initializing newly born leaves via zero-shot **`blend` (parent + reader text mean)**: in simulated 80-leaf birth tests, `blend` recovers **`92.7%` Top-5 / `69.8%` Top-1 / `81.5%` 6d** with zero regression on surviving leaves (`Rev22 -> Rev23` type A: `0.00e+00` diff in `16.4 s`; `Rev22 -> Rev10` type C: `15/15` Native+WASM pass in `62.7 s`). On a type B/C revision, the `rebuild` job in `watch.yml` rebuilds the bundle, runs the checks in `hts/rev_verify.py`, and stages the result as a draft release; publishing stays a manual step, and type A revisions are not rebuilt unless the job is started by hand. The job has passed dry runs against past releases but has not yet run on a real type B/C revision. When the draft release (`<base version>-hts-<HTS release>`) is published, the jobs `rev`, `rev-pypi` and `rev-npm` in `.github/workflows/wheels.yml` put the same bundle into the packages: `zeiban-bundle` on PyPI (version `<base version>.post<n>`, for example `0.6.2.post2026024`) and a staged `zeiban` on npm (version `<base version>-hts.<n>`; it goes public when the owner approves it on npmjs.com). Before that they check the sha256 and the HTS release of the bundle and run it through both packages. `pip install -U zeiban` picks the new bundle up as is; on npm use `npm install zeiban@latest` (a range such as `^0.6.2` in `package.json` does not move to a `-hts.` version by npm's rules). These jobs ran for real on the bundle for `2026HTSRev24` (a type A revision) on 2026-12-08. When a confirmed classification notice in the Customs Bulletin revokes or modifies a ruling that is in the reference database `zeiban-ref.sqlite`, the `triage` job in `bulletin.yml` (`hts/ref_revoke.py`) builds a copy without that ruling's rows and stages it as a draft release (`<base version>-ref-<bulletin issue>`); when the owner publishes it, the download lines in the README (URL, sha256, counts, size) are updated to that release on main and the notice's issue is closed. Issues for notices that change nothing in the release are closed right away. The model bundle and the training rows are corrected at the next retraining. A weekly job (`.github/workflows/ja-labels.yml`, `hts/ja_labels.py`) refetches Japan's tariff schedule from e-Gov and commits `hts/ja/hs6_ja.json` to main only when it changed and passes its checks (counts of chapters, headings and subheadings; the metadata fields; no fewer 6-digit codes of the latest US release with a Japanese name); otherwise it opens an issue and the table stays as it was. Every bundle build recreates the `label_ja` section from that table; a code missing from it gets an empty line, and the US build is never stopped for it.

The bundle of release `v0.7.0` was built from the current `2026HTSRev24` (responses carry `htsRelease: 2026HTSRev24`).

## Strengths and limits

- **Strengths**: CPU-only offline execution (`81.2 MB`, about `119 MB` RAM, `0.11 s` median per item with AVX2), deterministic outputs, calibrated 6d/10d confidences, bilingual clarifying questions (at most 5 options, `diffLabel`, duty rate per option), a WebAssembly build, an optional SQLite FTS5 reference companion (`22.25 MB`), an HTS updater that needs no retraining, and full reporting of negative results.
- **Limits**: Top-1 10-digit is not filing-ready (`32.0%` on short e-commerce titles, `49.7%` on ruling-like text); `confidenceScore >= 0.9` at 10 digits is right `80.0%` of the time (`16/20`, short of `90%`); even at `sixDigitConfidence >= 0.9`, plastics/rubber, base metals and machinery/electrical goods are right only `0.41–0.78` of the time on post-training rulings (dev), and title-only ruling text reaches `81.4%`; US HTS only; the model does not read legal notes (use the `zeiban-ref.sqlite` companion to inspect them); basic duty columns only; about 1 s or more per item on CPUs without AVX2 and in single-threaded WebAssembly; the dynamic `int8` path can swap the top answer on about 1 item in 16 against FP32; ARM64 (Linux, macOS) takes about 3 times as long as AVX2 on x86-64 (about `0.3 s` median per item with the NEON kernels), and accuracy on the evaluation sets has not been measured there.

## Version history and what did not help

[CHANGELOG.en.md](CHANGELOG.en.md) lists what changed in each version, the comparisons with earlier versions measured at the time, how to use the bundles of earlier versions, and the experiments that did not meet the line set before measuring. The Japanese [CHANGELOG.md](CHANGELOG.md) is the complete record.

## License and attribution

- Code and the bundle (which contains weights) are under the Apache License 2.0 (`LICENSE`, `NOTICE`).
- Optional reference companion `zeiban-ref.sqlite` (`NOTICE.ref-pack.txt`) bundles USITC `2026HTSRev22` legal notes (Public Domain) and non-reserved training rulings (`< 2025-10-01`) from `fklc/cbp-rulings-past-2012` under the MIT License (Copyright (c) 2026 Fatih Kilic).
- The tariff schedule, the Customs Bulletin and the rulings are works of the US Government.
- The Japanese names are the text of the annex of Japan's Customs Tariff Act (Act No. 54 of 1910), obtained from e-Gov Law Search. Laws are not subject to copyright in Japan (Copyright Act, Article 13).
- Base model of the reader: [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) (Apache-2.0). All 24 text layers are used at mixed 2/4-bit (`L0, 1, 2, 23` 4-bit, `L3–22` 2-bit), fine-tuned, with the vocabulary reduced to 49,106 tokens (the `v0.3.0` bundle uses the first 6 layers at 4 bits). Upstream model card: "Deployments must adhere to the [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy)".
- Lexical index vocabulary/tokenizer and node-vector starting values (and the base of the reader in bundles up to `v0.2.x`): [`cl-nagoya/ruri-v3-30m`](https://huggingface.co/cl-nagoya/ruri-v3-30m) (Apache-2.0), built on [`sbintuitions/modernbert-ja-30m`](https://huggingface.co/sbintuitions/modernbert-ja-30m) (MIT).
- Data attributions: "CROSS Rulings HTS Dataset for Tariff Classification by Flexify.AI Inc. (https://www.flexify.ai)" (Apache-2.0, modified), Amazon ESCI (Apache-2.0), Shopify `product-catalogue` (Apache-2.0), [`fklc/cbp-rulings-past-2012`](https://huggingface.co/datasets/fklc/cbp-rulings-past-2012) (MIT), Japan Customs Advance Classification Ruling Cases (<https://www.customs.go.jp/>), HM Revenue & Customs Advance Tariff Rulings ([OGL v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/)), Budget-Lab-Yale/tariff-rate-tracker (`releases/LICENSE.Budget-Lab-Yale`, MIT). Part of training data was produced with Anthropic Claude Haiku 5.5 and Google Gemini Decision 1.

The answers of this model are a reference for classification. They are not legal advice and not a decision of a customs authority.

References: ATLAS (arXiv:2509.18400), HSCodeComp (arXiv:2510.19631), BMX (arXiv:2408.06643). The full list is in the [Japanese README](README.md#参考にした研究).
