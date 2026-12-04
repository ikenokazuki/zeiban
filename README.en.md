# zeiban (税番)

[日本語](README.md) | English

A small model that predicts the 10-digit code of the US Harmonized Tariff Schedule (HTS) from a product text (name, material, categories, description). It runs on CPU only and uses no LLM and no network at inference time.

- **Compact**: one `80.2 MB` bundle (`zeiban.bin`, `80,206,488` bytes), about `116 MB` peak resident memory, `0.17 s` median per item (`p95 0.52 s` with AVX2; see [Speed and size](#speed-and-size)).
- **Answers with its doubts**: the 10-digit code, calibrated confidence, alternates, the basic duty rate, and **guided clarifying questions (`Flow B2`, default `"questionMode": "guided"`)**: up to 3 turns (**attribute question -> 6-digit category `diffLabel` -> 10-digit leaf `diffLabel`**, max 5 options per turn, bilingual EN/JA). Supports 3-state confidence routing (`auto` / `ask` / `review`; legacy tree-split mode available via `"questionMode": "prefix"`).
- **Follows tariff revisions**: a daily watcher archives every HTS release and diff, and **`hts/rev_update.py`** rebuilds tree, labels, duties, BMX, and `leaf_attr` without retraining (zero-shot `blend` recovers `92.7%` Top-5 on simulated newly-born leaves).
- **English and Japanese** product texts, read by one multilingual reader.
- **Three runtimes + optional reference companion**: native Rust binary, **WebAssembly with SIMD128 (`5.55x` faster in Node V8)**, and Python (`ZEIBAN_FP32=1` matches Python `16/16`), plus an optional stdlib-only SQLite FTS5 companion (**`zeiban-ref.sqlite`**, `22.01 MB`, `py/zeiban_ref.py`) for offline USITC legal notes (`117`) and public MIT CBP precedent rulings (`38,828`).
- **v0.5.0** keeps 0-turn predictions **bit-identical (`1e-9`) to `v0.4.0`** while lifting held-out guided 10-digit accuracy (`Flow B2`, max 3 turns / <=5 choices) from `40.8%` to **`76.0%`** on the main English measure (`HSCodeComp` `32.0% -> 76.8%`). Earlier `v0.4.0` (`80.1 MB`), `v0.3.0` (`55.1 MB`), and `v0.2.1` (`61.0 MB`) bundles still work with the `v0.5.0` binary (see [Get the bundle](#2-get-the-bundle)).
- **v0.5.1** changes no answer (top-5 codes and scores are identical to `v0.5.0` on every held-out item) and only revises the first-response confidence formula (`calib2` in the manifest; `zeiban.bin` is unchanged). Items with `sixDigitConfidence >= 0.9` grow from `112/720` to **`146/720`** on the test sets (accuracy `95.5% → 95.2%`), from `241` to `329` rows on post-training rulings (name + description, `92.9% → 90.9%`), and from `152` to `457` items on Japan Customs (name + summary, `98.0% → 98.9%`). The 10-digit high-confidence band is unchanged ([Calibration](#calibration)).

This file is a shorter English version of the [Japanese README](README.md), which is the complete write-up (all tables and additional earlier experiments).

> **Read this first**
>
> - The top-1 10-digit code is not accurate enough to file a customs entry as is. On held-out test items (0-turn exact parity with `v0.4.0` + one-shot `v0.5.0` Flow B2 evaluation, 2026-12-03), 0-turn top-1 accuracy is `49.7%` at 10 digits and `61.4%` at 6 digits for ruling-like text, `32.0%` / `48.3%` for short e-commerce titles, and `92.9%` at 6 digits for everyday goods ([Test results](#test-results)). The intended use is to check the 6-digit code and calibrated confidence, and narrow 10 digits with the alternates and guided questions (answering `Flow B2` reaches `75.2%` on ruling-like text, `76.8%` on e-commerce titles, and `83.0%` on post-training rulings in <=3 turns with ~`4.3` options/turn).
> - **v0.4.0 clearly improved on every held-out test set compared to v0.3.0 and v0.2.1.** The main English measure (mean 10-digit accuracy across ATLAS no-near-dups and HSCodeComp) rose from `0.365` (`v0.3.0`) to **`0.408`** (`+4.3 pts`, `95% CI [+1.0, +7.4]`; `+5.3 pts` vs `v0.2.1`). Post-training rulings (10 digits, name + description) rose from `0.387` to **`0.490`** (`+10.3 pts`), and Japan Customs 6-digit accuracy (name + description) rose from `0.739` to **`0.842`** (`+10.3 pts`).
> - Targets set before development: e-commerce 10-digit accuracy met the `30%` target (`32.0%`), everyday goods 6-digit met `65%` (`92.9%`), ATLAS all-200 met `> 40%` (`54.5%`), and **6-digit accuracy at confidence ≥ 0.9 met `≥ 90%` (`95.5%` on 112 items)**. However, **10-digit accuracy at confidence ≥ 0.9 was `81.8%` (`22` of `622` items), missing the `90%` target**.
> - Because 24 layers run on CPU, v0.4.0 is slower than v0.3.0 and v0.2.1 (`0.17 s` median / `p95 0.52 s` with AVX2, `0.98 s` median without AVX2). If maximum speed (`6–36 ms`) or a smaller `55.1 MB` bundle is needed, load the `v0.2.1` or `v0.3.0` bundle with the `v0.4.0` binary.
> - This is not a customs ruling or legal advice. Duty rates are the basic columns of the tariff schedule; additional duties are not included.

## Contents

- [Usage](#usage)
- [Accuracy](#accuracy)
- [Speed and size](#speed-and-size)
- [How it works](#how-it-works)
- [Data](#data)
- [Following tariff revisions](#following-tariff-revisions)
- [Strengths and limits](#strengths-and-limits)
- [What did not help](#what-did-not-help)
- [License and attribution](#license-and-attribution)

## Usage

### 1. Build the binary

Rust is required (checked with 1.91).

```sh
git clone https://github.com/ikenokazuki/zeiban.git
cd zeiban/rs
cargo build --release
```

This produces `rs/target/release/zeiban` (about `0.9 MB`, `971,720` bytes stripped). Checked on x86-64 Linux. CPUs with AVX2 use dedicated dynamic `int8` (`K=64`) kernels; others fall back to plain Rust automatically (`ZEIBAN_PORTABLE=1` forces plain Rust; `ZEIBAN_FP32=1` forces FP32). A prebuilt `zeiban-linux-x86_64` binary (`glibc`) is also attached to [Releases](https://github.com/ikenokazuki/zeiban/releases/tag/v0.5.1) (sha256 `891cc74c5018523361297386ed0417996553bceb4a6b5e5088647300e5d96bfe`).

### 2. Get the bundle

The bundle (weights, tariff tree, index, attribute table) and its manifest go in one folder.

```sh
mkdir -p ../bundle && cd ../bundle
curl -LO https://github.com/ikenokazuki/zeiban/releases/download/v0.5.1/zeiban.bin
curl -LO https://github.com/ikenokazuki/zeiban/releases/download/v0.5.1/zeiban.json
echo "eccd69e03d6c78e48ea2f0df17b6d0c91cf617bfd8600eae4aa349e9428b133d  zeiban.bin" | sha256sum -c
echo "5126028007a81702b0e3e0610ebacb45fa2be1f750fde8bed6cd311e9c9e7819  zeiban.json" | sha256sum -c
```

Optionally, download the SQLite FTS5 reference companion pack (`zeiban-ref.sqlite`) for offline USITC legal notes and CBP precedent rulings (not required for inference):

```sh
curl -LO https://github.com/ikenokazuki/zeiban/releases/download/v0.5.1/zeiban-ref.sqlite
curl -LO https://github.com/ikenokazuki/zeiban/releases/download/v0.5.1/NOTICE.ref-pack.txt
echo "37188c64e51671604759ceeeb89bbae3bd45e6720842052ae2844012fa9cabe7  zeiban-ref.sqlite" | sha256sum -c
echo "b65971d8da1973f80a7adedc11943916b84ea608c03bf3ff23304866219f5c5a  NOTICE.ref-pack.txt" | sha256sum -c
```

Earlier bundles (`v0.1.0`–`v0.5.0`) remain in the releases. The `v0.5.1` binary also reads `v0.5.0` (`80.2 MB`; same `zeiban.bin` as `v0.5.1`, manifest without `calib2`), `v0.4.0` (`80.1 MB`, sha256 `0f9f87623057465ff58b2eea96b1e84efbdbd8b87b2c397eaaa6e8ab12b55fc4`), `v0.3.0` (`55.1 MB`, sha256 `5413a838519cb1cf2d27ea4c9043e37d84aef5dcb85735da28628db9dbd919f1`), and `v0.2.1` (`61.0 MB`, `6–36 ms`, sha256 `ba2f7883e9d37315c2c64137bd3fbe8d420eb0d552aa9e808b6e43b78a9653e0`) bundles (automatically falling back to legacy `"prefix"` questions when `leaf_attr` is absent). Replace `v0.5.1` in the URLs above if needed. A `v0.5.0` binary given the `v0.5.1` bundle ignores `calib2` and answers exactly as `v0.5.0` did.

### 3. Run

One JSON object per line on standard input, one JSON object per line on standard output.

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
| `prefix` | Leading digits you already know: 2, 4, 6, 8 or 10 digits (optional; see below) |
| `attrs` | Attribute answers map, e.g. `{"material": "textile_cotton"}` or `{"material": ["..."]}` (`null` to skip; optional, `v0.5.0`) |
| `questionMode` | `"guided"` (default: `Flow B2` attribute + <=5-choice questions) or `"prefix"` (legacy `v0.4.0` tree splits; optional, `v0.5.0`) |
| `attrMode` | Leaf attribute filter mode: `"wsoft"` (default weighted soft penalty), `"soft"`, or `"hard"` (optional, `v0.5.0`) |
| `confirm` | In `"questionMode": "prefix"`, set `true` to ask from the top level without skipping confident levels (optional) |

Material and categories work better in their own fields than inside the description. Input is cut at 256 tokens.

Example response (long strings shortened with "…"):

```json
{
  "hsCode": {
    "code": "4202921500",
    "description": "ARTICLES OF LEATHER; … > Travel, sports and similar bags: > With outer surface of textile materials: > Of vegetable fibers and not of pile or tufted construction: > Of cotton (369)"
  },
  "sixDigit": "420292",
  "confidenceScore": 0.79,
  "sixDigitConfidence": 0.85,
  "dutyRate": {
    "general": "6.3%",
    "special": "Free (AU,BH,CL,CO,IL,JO,KR,MA,OM,P,PA,PE,S,SG) 4.9% (CA)",
    "other": "40%"
  },
  "alternates": [
    {"code": "4202923131", "description": "… > With outer surface of textile materials: > Of man-made fibers > Other (670)", "probabilityMass": 0.088, "dutyRate": {"general": "17.6%", "special": "…", "other": "65%"}}
  ],
  "questions": [
    {
      "digits": 10,
      "ask": false,
      "confidence": 0.79,
      "options": [
        {"prefix": "4202921500", "label": "Travel, sports and similar bags: > … > Of cotton (369)", "code": "4202921500", "probabilityMass": 0.77, "dutyRate": {"general": "6.3%", "special": "…", "other": "40%"}}
      ]
    }
  ],
  "htsRelease": "2026HTSRev22"
}
```

Response fields:

| Field | Content |
|---|---|
| `hsCode` | The top 10-digit code and its path in the tariff schedule |
| `sixDigit` | The first 6 digits of the top code (the internationally shared part of the HS) |
| `confidenceScore` | Estimated probability that the top 10-digit code is correct (0–1) |
| `sixDigitConfidence` | Estimated probability that the first 6 digits are correct |
| `dutyRate` | Duty columns of the schedule: `general`, `special`, `other` (column 2), in the official wording |
| `alternates` | Up to 4 alternates; `probabilityMass` is the share among the top 5 |
| `questions` | Zero or one question at the place where the candidates split |
| `htsRelease` | The HTS release this bundle was built from |
| `codes`, `scores` | The top 5 codes and scores (for checking) |
| `reader` | Present (`"ja"`) only when running `v0.2.x` bundles with the Japanese second reader |

A second argument to the binary changes the number of top answers (default 5).

### Questions and follow-up calls

When the text alone does not decide the code, the model returns where it is unsure as a question. On `v0.5.0` bundles, `"questionMode": "guided"` (**Flow B2**) is enabled by default, narrowing items in up to 3 concise turns (**<= 5 choices** each). Pass `"questionMode": "prefix"` to use the legacy `v0.4.0` tree-split question mode.

**Guided mode (`"guided"` / Flow B2, default)**:

1. **Attribute (`kind: "attribute"`, turn 1 only when unanswered)**: Picks the attribute (`material`, `construction`, `role`, `gender_age`, `power_type`, `domain_use`, `threshold`) maximizing expected leaf entropy reduction (IG) over the candidate pool, with EN/JA prompts (`prompt`, `promptJa`) and options (`value`, `label`, `labelJa`, collapsing 6+ options into `isOther: true`). Pass the answer back in `attrs`; all 19,926 leaves are soft-penalized (`"wsoft"`, with empty-set safety fallback).
2. **6-digit heading (`kind: "heading6"`)**: Groups candidates into up to 5 6-digit branches with shortest distinguishing **`diffLabel`** and `dutyRate`. Pass the chosen `prefix` back.
3. **10-digit leaf (`kind: "leaf10"`)**: Presents up to 5 final 10-digit items with `diffLabel` and `dutyRate`.

```sh
echo '{"name": "Mens crew neck t-shirt", "attrs": {"material": "textile_cotton"}}' | ../rs/target/release/zeiban .
echo '{"name": "Mens crew neck t-shirt", "attrs": {"material": "textile_cotton"}, "prefix": "610910"}' | ../rs/target/release/zeiban .
```

**Legacy `"prefix"` mode (and `confirm`)**:

Passing `"questionMode": "prefix"` (or loading a pre-`v0.5.0` bundle) reproduces `v0.4.0` questions: find the first level below confidence `0.7` (or top split if `"confirm": true`) and return up to 30 branches. Every call is stateless and returns an answer; `questions` can be ignored if only single-pass predictions are needed.

### Confidence and duty rates

- In `v0.3.0`, `confidenceScore` and `sixDigitConfidence` were fitted on non-training tuning rows (ruling-like text and rewrites). **For `v0.4.0`, they use equal-weight calibration coefficients fitted across the 4 dev sets (`HSCodeComp`, `ATLAS`, new rulings dev half, and Japan Customs 6d)**, eliminating severe overconfidence on short e-commerce titles ([Calibration](#calibration)).
- **`v0.5.1` adds one term to the first-response formula** (`calib2`): the confidence of level t is `sigmoid(a + b·logit(m_t) + c·score + e·logit(m50_t))`, where `m50_t` is the probability mass of the top-1 node counted over the 50 best leaves. Ranking and the after-answer (`prefix`) confidences are unchanged.
- `probabilityMass` is a share among top candidates, not a calibrated probability.
- `dutyRate` is the basic columns only. Chapter 99 additional duties (Section 232, Section 301, etc.), anti-dumping duties, footnotes, and units of quantity are not included. **It is not the amount you will pay.**

### 3-state confidence routing

With the standard `v0.4.0` API (`tau=0.70`, `confirm=false`, zero runtime code changes), callers can route items into **auto-decide / ask 1–2 questions / human review**:

1. After the initial call, accept immediately (`auto`) if `sixDigitConfidence >= 0.70` (6-digit mode) or `confidenceScore >= 0.65` (10-digit mode).
2. Otherwise, prompt `questions[0]` up to `max_q = 2` turns (passing `prefix` back) while `questions[0].digits` is at or above the target level and the user matches an option; decide (`resolved`) if the target confidence reaches the threshold, otherwise route to `review`.
3. For items routed to `review`, display the standard score-ordered top-5 `alternates` (`L5`); alternative 6-digit diversification (`G(λ=1)`) lowered or tied Top-5 recall across all sets.

| Mode (`max_q=2`, `confirm=false`) | Dev 5-fold OOF Macro decided / **acc** (avg q) | Held-out test (`ATLAS` dedup / `HSCodeComp` / `Sora` / `JPC td`) |
|---|---|---|
| **6-digit** (`sixDigitConfidence >= 0.70`) | `89.7%` / **`87.6%`** (`0.45` q) | decided **`91.0% / 82.0% / 95.9% / 97.0%`**, acc **`84.1% / 79.2% / 97.9% / 95.6%`** |
| **10-digit** (`confidenceScore >= 0.65`) | `74.5%` / **`87.7%`** (`0.86` q) | decided **`74.3% / 64.9%`**, acc **`82.2% / 79.9%`** |

### Optional reference companion (CBP rulings & USITC legal notes FTS5)

For low-confidence review and legal verification, [`py/zeiban_ref.py`](py/zeiban_ref.py) (Python 3 stdlib only, zero external packages) queries the optional read-only SQLite FTS5 pack `zeiban-ref.sqlite` (`22.01 MB`, `+0 KB` anonymous RAM):

- **Contents**: `117` USITC `2026HTSRev22` section/chapter legal notes & exclusion clauses (Public Domain) + `38,828` non-reserved training rulings (`< 2025-10-01`) from `fklc/cbp-rulings-past-2012` (MIT License; strictly isolated from all eval splits).
- **Performance**: `search` p50 `20.1 ms` / p95 `43.5 ms`; `enrich` p50 `19.3 ms` / p95 `47.4 ms`. Completely independent from core `zeiban` inference latency, memory, and 0-turn scores.

```sh
python3 py/zeiban_ref.py search bundle/zeiban-ref.sqlite "cotton knitted t-shirt" -n 5
python3 py/zeiban_ref.py notes bundle/zeiban-ref.sqlite 61 62 --query "cotton knitted"
```

### Embedding it in another system

The binary answers one line per input line. Keep it running and feed it lines so the bundle load time (`~23 ms`) is paid once. Add a thin HTTP wrapper if needed.

### WebAssembly

The same computation is distributed as `zeiban.wasm` (`547,698` bytes with SIMD128 enabled, zero imports: touches no files and no network).

```sh
# in the repository root; bundle/ is the folder from step 2
curl -LO https://github.com/ikenokazuki/zeiban/releases/download/v0.5.1/zeiban.wasm
echo "1ebf886dff10a2a12d02f7048be8bf16fb39e64720fc24a9fa11612156a36df4  zeiban.wasm" | sha256sum -c

echo '{"name": "Womens tote bag"}' | node js/zeiban.mjs zeiban.wasm bundle
```

```js
import { readFileSync } from 'node:fs';
import { load } from './js/zeiban.mjs';

const z = await load(readFileSync('zeiban.wasm'), readFileSync('bundle/zeiban.json'), readFileSync('bundle/zeiban.bin'));
const r = z.classify({ name: 'Womens tote bag', material: 'cotton canvas' });
console.log(r.hsCode.code, r.sixDigit, r.dutyRate.general);   // 4202921500 420292 6.3%
```

- **v0.5.0 enables WASM SIMD128 (`core::arch::wasm32::i32x4_dot_i16x8` / `f32x4_*`)**, speeding up Node V8 execution by **`5.55x`** (`8,303 ms -> 1,496 ms` on 5 items; frozen release binary runs 5 items in `1,284.5 ms`, **`256.9 ms/item`** avg, `250.8 ms` load) with `4.77e-6` max score difference (`5/5` Top-5 exact match) vs `v0.4.0` scalar WASM, and `10/10` multi-turn agreement across Native Rust, WASM, and Python (`~0.2` max log-score variance from 24-layer dynamic `int8` rounding boundaries).
- WebAssembly runs single-threaded (`80.2 MB` bundle lives inside wasm memory); use the native AVX2 binary for maximum throughput.
- Build reproducibly with `rs/build-wasm.sh` (Rust `1.91.1`, `wasm32-unknown-unknown`, `wasm-ld` `21.1.7`, `+simd128` enabled by default). Six C-ABI exports: `zb_alloc`, `zb_free`, `zb_load`, `zb_classify`, `zb_out_ptr`, `zb_out_len`.

### Python

`py/zeiban.py` runs the 24-layer reader in torch (FP32) and scoring/BMX/calibration/attribute & guided questions in numpy. Place `tokenizer.json` and `bmx-tokenizer.json` next to the bundle.

```sh
pip install numpy torch tokenizers

# in the repository root; bundle/ is the folder from step 2
curl -L -o bundle/tokenizer.json https://github.com/ikenokazuki/zeiban/releases/download/v0.5.1/tokenizer.json
curl -L -o bundle/bmx-tokenizer.json https://github.com/ikenokazuki/zeiban/releases/download/v0.5.1/bmx-tokenizer.json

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

- Matches Rust `ZEIBAN_FP32=1` `16/16` (max score diff `5.9e-5` across initial + follow-up items). Default `AVX2 int8` (`K=64`) matches `15/16` top-1 and `16/16` questions (max diff `0.31` from dynamic `int8` rounding). Also loads `v0.3.0` (`8/8`) and `v0.2.x` (`Zeiban('bundle', 'zeiban-encoder')`) bundles.
- Checked with Python 3.11, torch 2.9 (CPU), numpy 2.4, tokenizers 0.22.

### Hugging Face

The official bundle, tokenizer definitions, and `zeiban.py` are hosted at <https://huggingface.co/ikeno-ada/zeiban>:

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

Matches GitHub release `v0.5.1` identically. Earlier snapshots are at revisions `v0.5.0`, `v0.4.0`, `v0.3.0` (on GitHub Release), and `v0.2.1`.

## Accuracy

### How it was measured

- **Metric**: top-1 exact match at 10 digits and 6 digits.
- **Test items** (held out):
  - Ruling-like text: ATLAS test 200 items (main reading uses the 145 items left after removing 55 near-duplicates of training rows).
  - Short e-commerce titles: 422 items of HSCodeComp (2/3 held-out random split).
  - Everyday goods: 98 items from Sora's evaluation set (6-digit gold labels).
  - Japan Customs rulings: 1,788 items (6-digit gold labels; `1,787` non-empty for facts-only).
- **v0.5.0 & v0.4.0 were scored on the test items once** (`2026-12-03`). `v0.5.0` was verified to match `v0.4.0` 0-turn predictions within `1e-9` across all EN/JA test sets and post-training rulings, and then evaluated one-shot for `Flow B2` guided questions; nothing was changed afterwards. Prior test evaluations were v0.1.0 (`2026-11-16`) and v0.3.0 (`2026-11-18`); no model or threshold was ever tuned on test results.
- **New rulings**: 2,997 post-2025-10-01 rows from `fklc/cbp-rulings-past-2012`. Half (`1,594`) were used during development and calibration; the other half (`1,403` rows, `910` rulings) was scored once per release.
- **Development items** (`134` ATLAS dedup, `210` HSCodeComp, `52` Sora, `858` Japan Customs): used for architecture/distillation comparisons and §78 calibration, then checked via the pre-registered adoption gate before unsealing test splits.
- **Note on dev EC `holdout` (568 rows)**: where cited (`0.4137 → 0.5070` 10-digit), reference labels are LLM teacher labels (Gemini Decision 1 teacher agreement, **not** human gold).
- Intervals are 95% from 2,000 item-level bootstrap resamples.

### Test results

v0.2.1 and v0.3.0 were evaluated alongside v0.4.0 on the exact same items and verified to match historical records within `1e-9`.

| | Bundle size | Ruling-like text (145), 10d / 6d | E-commerce titles (422), 10d / 6d | Everyday goods (98), 6d |
|---|---|---|---|---|
| **zeiban v0.4.0 / v0.5.0 (0-turn)** | `80.1–80.2 MB` | **0.497** / **0.614** | **0.320** / **0.483** | **0.929** |
| – 95% interval | | 0.414–0.579 / 0.538–0.690 | 0.277–0.363 / 0.436–0.531 | 0.878–0.969 |
| – gold code in top 5 | | 0.676 / 0.800 | 0.583 / 0.652 | 0.959 |
| – **v0.5.0 guided (`Flow B2 always`, 3 q, ~4.3 opts)** | | **0.752** / **0.862** | **0.768** / **0.810** | **0.990** |
| – after 1 `prefix` question (`v0.4.0 always`) | | 0.600 / — | 0.491 / 0.647 | 0.939 |
| zeiban v0.3.0 | `55.1 MB` | 0.462 / 0.545 | 0.268 / 0.419 | 0.908 |
| zeiban v0.1.0–v0.2.1 | `57.5–61.0 MB` | 0.462 / 0.586 | 0.249 / 0.384 | 0.908 |
| **v0.4.0 − v0.3.0** (paired, 95% CI) | | +0.034 [−0.021, +0.090] / **+0.069 [+0.007, +0.131]** | **+0.052 [+0.017, +0.085]** / **+0.064 [+0.024, +0.102]** | +0.020 [−0.010, +0.061] |
| v0.4.0 − v0.2.1 (paired, 95% CI) | | +0.034 [−0.034, +0.103] / +0.028 [−0.048, +0.097] | **+0.071 [+0.031, +0.109]** / **+0.100 [+0.052, +0.142]** | +0.020 [−0.010, +0.061] |
| Lexical index alone (`v0.2.x` BMX) | CPU | 0.352 / 0.448 | 0.156 / 0.270 | 0.765 |
| Public 6-digit model (`Kenpache`, 570M) | CPU | — / 0.731 | — / 0.353 | 0.786 |

On all 200 ATLAS test items, v0.4.0 scores `0.545` / `0.660` (`0.695` / `0.810` top-5), vs v0.3.0 `0.515` / `0.600` and v0.2.1 `0.520` / `0.640`. The main English measure (mean 10-digit across ATLAS 145 and HSCodeComp 422) rose from `0.355` (`v0.2.1`) / `0.365` (`v0.3.0`) to **`0.408`** (`+0.043 [+0.010, +0.074]` vs v0.3.0).

Targets set before development:

| Target | v0.4.0 | | v0.3.0 | v0.1.0 |
|---|---|---|---|---|
| Everyday goods, 6 digits ≥ 65% | `92.9%` | met | `90.8%` met | `90.8%` met |
| ATLAS test (all 200), 10 digits > 40.0% (Atlas) | `54.5%` | met | `51.5%` met | `52.0%` met |
| HSCodeComp test (422), 10 digits ≥ 30% | **`32.0%`** | **met** | `26.8%` not met | `24.9%` not met |
| Accuracy ≥ 90% among answers with confidence ≥ 0.9 | 10d `81.8%` (`22` items), 6d `95.5%` (`112` items) | not met (10d) | `85.7%` / `86.7%` not met | `90.9%` / `95.3%` met |
| Bundle size / resident memory / latency (initial `60 MB / 80 MB / 1 s`; updated 24L budget `80 MB / 200 MB / p95 550 ms`) | `80.1 MB`, `115.5 MB`, `p95 0.52 s` | met (24L budget) | `55.1 MB`, `75.6 MB`, `p95 0.33 s` met | `57.5 MB`, `74.3 MB`, `p95 30 ms` met |

### Rulings issued after the training data

On the reserved half (`1,403` rows, `910` rulings; `1,291` rows have 10-digit leaves in the current schedule) from `fklc/cbp-rulings-past-2012` (dated 2025-10-01 to 2026-07-23, scored once per release):

| Input | v0.2.1 10d | 10d Top-1 (`v0.3.0 → v0.4.0`) | 6d Top-1 (`v0.3.0 → v0.4.0`) | 4d Top-1 (`v0.3.0 → v0.4.0`) | Top-5, 10d (`v0.2.1 → v0.3.0 → v0.4.0`) |
|---|---|---|---|---|---|
| Name + description | `0.270` | `0.387 →` **`0.490`** (`+0.103 [+0.077, +0.130]`) | `0.533 →` **`0.623`** (`+0.090`) | `0.649 →` **`0.724`** | `0.528 → 0.659 →` **`0.722`** |
| Name only | `0.149` | `0.225 →` **`0.274`** (`+0.050 [+0.030, +0.068]`) | `0.316 →` **`0.357`** (`+0.041`) | `0.435 →` **`0.461`** | `0.300 → 0.410 →` **`0.446`** |

- With 3-state confidence routing (`max_q=2, confirm=false`) on name + description: 6-digit decided rate **`88.8%`**, decided accuracy **`86.7%`** (`0.45` avg q); 10-digit (`1,291` rows) decided rate **`76.6%`**, decided accuracy **`91.8%`** (`0.84` avg q).
- **`v0.5.0` (`1e-9` exact 0-turn match with `v0.4.0`) with `Flow B2` guided questions** (avg `4.38–4.46` choices): 10-digit (`1,291` rows) reaches `b2_ask` **`0.490 → 0.603 → 0.743 → 0.787`** (`1.32` avg q) and `b2_always` **`0.490 → 0.607 → 0.773 → 0.830`** (`[0.809, 0.849]`, `1.92` avg q); 6-digit (`1,403` rows) reaches **`0.850`**.

### Development items

| | Items | v0.2.1 | v0.3.0 | **v0.4.0** | `v0.4.0 − v0.3.0` |
|---|---|---|---|---|---|
| Ruling-like text (ATLAS, dedup), 10d | 134 | 0.463 | 0.425 | **0.433** | +0.007 [−0.045, +0.060] |
| 〃 6d | 134 | 0.679 | 0.634 | **0.657** | +0.022 [−0.045, +0.082] |
| Ruling-like text (ATLAS, all), 10d | 200 | 0.525 | 0.485 | **0.500** | +0.015 [−0.025, +0.055] |
| E-commerce titles (HSCodeComp), 10d | 210 | 0.262 | 0.371 | **0.410** | +0.038 [−0.010, +0.090] |
| 〃 6d | 210 | 0.381 | 0.510 | **0.562** | +0.052 [−0.005, +0.110] |
| Everyday goods, 6d | 52 | 0.923 | 0.942 | **0.942** | +0.000 [+0.000, +0.000] |
| Main measure (mean 10d) | | 0.362 | 0.398 | **0.421** | +0.023 [−0.015, +0.062] |

Pre-registered adoption gate passed (`adopt=True`, zero watched drops). On the same dev items, Japan Customs (`858` rows, 6d) scored `t: 0.714`, `td: 0.855`, `f: 0.697` (vs v0.3.0 `0.603`, `0.776`, `0.550`).

### Answering questions

Top-1 accuracy (10 digits; 6 digits for Everyday goods) when questions are answered correctly on held-out test items. `v0.5.0` default **`Flow B2`** (max 3 turns, <= 5 options) vs `v0.4.0` (`prefix`, up to 30 options):

| Items | Flow | 0 | 1 | 2 | 3 | 4 | Avg q / opts |
|---|---|---|---|---|---|---|---|
| Ruling-like text (145) | **v0.5.0 `Flow B2 (ask)`** | 0.497 | 0.593 | 0.697 | **0.724** | — | 1.48 / 4.38 |
| 〃 | **v0.5.0 `Flow B2 (always)`** | 0.497 | 0.600 | 0.710 | **0.752** | — | 1.96 / 4.31 |
| 〃 | v0.4.0 `follow ask` (`prefix`) | 0.497 | 0.600 | 0.641 | 0.662 | 0.662 | 1.34 / ≤30 |
| 〃 | v0.4.0 `always` (`prefix`) | 0.497 | 0.600 | 0.662 | 0.717 | 0.724 | 2.08 / ≤30 |
| 〃 | v0.4.0 `confirm` (`prefix`) | 0.497 | 0.572 | 0.669 | 0.738 | 0.793 | 3.12 / ≤30 |
| E-commerce titles (422) | **v0.5.0 `Flow B2 (ask)`** | 0.320 | 0.434 | 0.583 | **0.673** | — | 1.50 / 4.38 |
| 〃 | **v0.5.0 `Flow B2 (always)`** | 0.320 | 0.462 | 0.640 | **0.768** | — | 2.02 / 4.31 |
| 〃 | v0.4.0 `follow ask` (`prefix`) | 0.320 | 0.469 | 0.566 | 0.581 | 0.585 | 1.25 / ≤30 |
| 〃 | v0.4.0 `always` (`prefix`) | 0.320 | 0.491 | 0.618 | 0.659 | 0.675 | 1.95 / ≤30 |
| 〃 | v0.4.0 `confirm` (`prefix`) | 0.320 | 0.467 | 0.559 | 0.718 | 0.825 | 3.05 / ≤30 |
| Everyday goods (98, 6d) | **v0.5.0 `Flow B2 (ask / always)`** | 0.929 | 0.969 / 0.980 | **0.980 / 0.990** | **0.980 / 0.990** | — | 0.70 / 1.12 |
| Main English measure (10d) | **v0.5.0 `Flow B2 (ask / always)`** | 0.408 | 0.513 / 0.531 | 0.640 / 0.675 | **0.699 / 0.760** | — | 4.38 / 4.31 |

**`Flow B2` shrinks options ~7x (30 -> ~4.3) while raising 3-turn 10-digit accuracy** on the main English measure (`+7.5 pts` for `ask` `0.624 -> 0.699`; `+7.2 pts` for `always` `0.688 -> 0.760`, even exceeding 4-turn `v0.4.0 always` `0.700` and 3-turn `confirm` `0.728`). On HSCodeComp 6 digits, `Flow B2 always` reaches `0.483 → 0.661 → 0.810` (`v0.4.0 always`: `0.704`).

### Japanese

Advance classification rulings published by Japan Customs (`1,788` held-out test items, 6-digit labels; `1,787` for facts-only):

| Input | v0.1.0 | v0.2.1 | v0.3.0 | **v0.4.0** (95% CI) | `v0.4.0 − v0.3.0` | `v0.4.0 − v0.2.1` | Non-near-dup (1,099) |
|---|---|---|---|---|---|---|---|
| Product name only | 0.345 | 0.633 | 0.584 | **0.695** (0.673–0.715) | **+0.111 [+0.093, +0.130]** | +0.063 | 0.575 → **0.668** |
| Name + description | 0.333 | 0.769 | 0.739 | **0.842** (0.825–0.858) | **+0.103 [+0.085, +0.120]** | +0.073 | 0.652 → **0.769** |
| Facts only (materials, process, use) | 0.148 | 0.538 | 0.559 | **0.677** (0.655–0.697) | **+0.118 [+0.096, +0.138]** | +0.138 | 0.423 → **0.544** |

- **v0.4.0 surpasses both v0.3.0 and v0.2.1 (which had a dedicated Japanese reader) across all three input forms**, including `+9–14 pts` on items with no near-duplicate (`Jaccard >= 0.8`) in training.
- On `sixDigitConfidence >= 0.9`, accuracy is `0.954` (390 items) for name-only, `0.980` (152) for name + description, and `0.962` (78) for facts-only.

Source: Japan Customs website, "Advance Classification Ruling Cases" (<https://www.customs.go.jp/searchsv/jitsv001.jsp>), listing retrieved 2026-11-16 and processed.

### Calibration

5-fold OOF ECE across the 4 equal-weight dev sets (`H 210 / A 134 / R 1,447 / J 2,574`, `J` 6d only): `H` 6d/10d `0.082 / 0.046`, `A` `0.064 / 0.043`, `R` `0.051 / 0.020`, `J` 6d `0.060` (down from `0.152 / 0.200` on `H` with the old `v0.3.0` coefficients).

Accuracy and item counts per confidence band on held-out **test** items (`v0.4.0`):

| Items | Digits | 0–0.5 | 0.5–0.7 | 0.7–0.9 | ≥ 0.9 |
|---|---|---|---|---|---|
| Ruling-like text (all 200) | 10 | 0.403 (119) | 0.688 (48) | 0.864 (22) | 0.818 (11) |
| Ruling-like text (all 200) | 6 | 0.441 (68) | 0.528 (36) | 0.820 (61) | 0.943 (35) |
| E-commerce titles (422) | 10 | 0.216 (287) | 0.506 (77) | 0.532 (47) | 0.818 (11) |
| E-commerce titles (422) | 6 | 0.291 (141) | 0.467 (105) | 0.600 (150) | 0.923 (26) |
| Everyday goods (98) | 6 | 0.000 (2) | 0.667 (9) | 0.972 (36) | 0.980 (51) |

- At 6 digits, `112` of `720` items have `sixDigitConfidence >= 0.9` with **`95.5%`** accuracy.
- At 10 digits, `22` of `622` items have `confidenceScore >= 0.9` with `81.8%` accuracy (below `90%`), and the `0.7–0.9` band on e-commerce titles is `0.532`; use questions or 3-state review routing rather than trusting single-shot 10-digit predictions alone.

**`v0.5.1` confidence** (same four dev sets, refitted with the wide-pool term; test items and post-training rulings were scored once after freezing the candidate, 2026-12-04). The yardstick is now: at 6 digits, how often a high confidence is right, how many items get one, and how evenly across kinds of goods. Short titles often cannot be decided to 10 digits even by a person, so overall top-1 accuracy mostly reflects how much the input says.

| Items | Digits | 0–0.5 | 0.5–0.7 | 0.7–0.9 | ≥ 0.9 |
|---|---|---|---|---|---|
| Ruling-like text (all 200) | 10 | 0.398 (118) | 0.680 (50) | 0.913 (23) | 0.778 (9) |
| Ruling-like text (all 200) | 6 | 0.437 (71) | 0.571 (35) | 0.804 (56) | 0.947 (38) |
| E-commerce titles (422) | 10 | 0.220 (287) | 0.487 (76) | 0.542 (48) | 0.818 (11) |
| E-commerce titles (422) | 6 | 0.297 (155) | 0.495 (99) | 0.545 (121) | 0.915 (47) |
| Everyday goods (98) | 6 | 0.333 (3) | 0.667 (9) | 0.960 (25) | 0.984 (61) |

- At 6 digits, `146` of `720` items have `sixDigitConfidence >= 0.9` with **`95.2%`** accuracy (`v0.5.0`: `112`, `95.5%`). Japan Customs test items: title only `390 → 610` (`95.4% → 94.8%`), title + summary `152 → 457` (`98.0% → 98.9%`), facts only `78 → 213` (`96.2% → 93.0%`). Post-training rulings (name + description): `241 → 329` rows (`92.9% → 90.9%`).
- At 10 digits nothing changes: `20` of `622` items at `>= 0.9` with `80.0%` (`16/20`, 95% interval `0.56–0.94`); the same band on post-training rulings is `94` rows at `92.6%`.
- **The high-confidence band is uneven across kinds of goods.** On post-training rulings (dev, out-of-fold, `1,447` items), 6-digit accuracy at `>= 0.9` by true section is `0.41` for plastics/rubber (Ch. 39–40), `0.66` for base metals (Ch. 72–83), `0.78` for machinery/electrical (Ch. 84–85), and `0.93–1.00` elsewhere; by predicted section it is `0.58`, `0.81`, `0.87` (Ch. 94–97) and `>= 0.92` elsewhere. Goods of these kinds should be checked with the candidates and questions even when the confidence is high.
- **Title-only ruling text** reaches `81.4%` at `sixDigitConfidence >= 0.9` (`263` rows; `v0.5.0`: `164` rows, `86.0%`). No rows of this form were used to fit the confidence.

## Speed and size

Measured on an AMD EPYC VM (default 3 threads, 128 items `new_td[:64] + holdout2[:64]`, median `62.0` / p95 `199.6` tokens):

| | AVX2 kernels (`avx2`) | Plain Rust (`ZEIBAN_PORTABLE=1`, 64 items) |
|---|---|---|
| Load | `23.02 ms` | `17.40 ms` |
| Latency: median / mean | `165.66 ms` / `197.28 ms` | `982.22 ms` / `1208.62 ms` |
| Latency: **p95** / max | **`519.47 ms`** / `726.91 ms` | `3362.19 ms` / `4741.03 ms` |
| Peak resident memory (`VmHWM`) | **`115.54 MB`** | `114.82 MB` |

| In `zeiban.bin` (`v0.4.0`) | MB |
|---|---|
| 24 layers of the reader (`L0,1,2,23` 4-bit + `L3..L22` 2-bit) | 39.12 |
| Token embeddings (49,106 tokens, 8-bit) | 12.77 |
| Lexical index (BMX, 19,926 leaves) | 12.27 |
| Node vectors (38,276 nodes, 4-bit) | 5.05 |
| Per-layer embeddings (`PLE`, 12,288 entries) | 3.20 |
| Row texts, tree, duty rates | 2.68 |
| Lexical tokenizer tables & NFKC tables | 2.44 |
| Reader BPE tokenizer tables | 1.89 |
| Projections, norms, and other | 0.70 |
| Leaf attribute index (`leaf_attr`, added in `v0.5.0`) | 0.08 |
| **Total** | **80.21** (`80,206,488` bytes) |

(Optional reference companion `zeiban-ref.sqlite`: `22.01 MB`, `RssAnon +0 KB`.)

The bundle is memory-mapped, so `80 MB` of the resident footprint is the file itself.

## How it works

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

- **Reader**: all 24 text layers of [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) (Apache-2.0, width 512, 4 heads, full attention at layers `5, 11, 17, 23`, local attention elsewhere, per-layer embeddings `PLE`), distilled from an unquantized 24-layer teacher (`12,000` steps) using 21,000 total steps of QAT: pure 2-bit SEQ across all 24 layers stalled on e-commerce/title-only inputs, so layers `0, 1, 2, 23` (where perturbation sensitivity concentrates) are kept at 4-bit and layers `3–22` at 2-bit (`k128_v1` layout).
- **Dynamic `int8` (`K=64`) kernels**: on x86-64 AVX2, weights and activations are multiplied in `int8` blocks (`vpmaddubsw`), matching `ZEIBAN_FP32=1` / Python within `~0.2–0.3` log-score units (`15/16` top-1 agreement; `ZEIBAN_FP32=1` matches Python `16/16` within `5.9e-5`).
- **Reduced vocabulary & node vectors**: 49,106 of 262,144 tokens (no unknowns; unused tokens split shorter), 38,276 pre-computed 4-bit node vectors, BMX lexical index (arXiv:2408.06643), and `bundle + ec10` training rows. See the [Japanese README](README.md#モデルの作り) for complete training details.

## Data

| Data | Source | License | Use | Size |
|---|---|---|---|---|
| Tariff schedule (HTS) | US International Trade Commission (`2026HTSRev22`) | Work of the US Government | Tree, row texts, duty rates | 19,926 leaves, 38,276 nodes |
| Ruling Q&A (`ATLAS`) | `Dayanand314Krishna/cross_rulings_hts_dataset_for_tariffs` | Apache-2.0 | Training + dev/test eval | 18,233 train rows |
| US CBP ruling rewrites | `orlandowhite/hts-cross-rulings` (LLM product rewrites only) | US Govt rulings | Training and index | 40,007 rewrites |
| CBP extracted product rows | `fklc/cbp-rulings-past-2012` | MIT | Pre-2025-09 train; later eval | 38,815 train, 2,997 eval |
| Synthetic product names | LLM (Claude Haiku 5.5), checked by 2nd LLM call | Own work | Training and index | 350,251 kept |
| E-commerce product texts | Amazon ESCI & `Shopify/product-catalogue` (Gemini-labelled) | Apache-2.0 | Training (`bundle + ec10`) | 23,588 products |
| E-commerce gold benchmark | `ATH-MaaS/HSCodeComp` | Apache-2.0 | Evaluation only | 632 (210 dev / 422 test) |
| Japan Customs rulings | Japan Customs website | Website terms | 70% train / 10% dev / 20% test | 9,039 rows |
| UK Advance Tariff Rulings | HM Revenue & Customs | Open Government Licence v3.0 | Training (6-digit labels) | 6,172 rulings |

Training data, raw rulings, and training scripts are not in this repository; leak guards drop near-duplicate ATLAS/calibration rulings and keep post-2025-10 rulings strictly separated.

## Following tariff revisions

The daily watcher (`.github/workflows/watch.yml`) and weekly Customs Bulletin watcher (`.github/workflows/bulletin.yml`) track HTS updates under `releases/` (through `2026HTSRev23`), `diffs/`, and `bulletins/`. `hts/rev_update.py` (`v0.5.0`) rebuilds tree, labels, duties, BMX, and `leaf_attr` from any new USITC release without retraining, initializing newly born leaves via zero-shot **`blend` (parent + reader text mean)**: in simulated 80-leaf birth tests, `blend` recovers **`92.7%` Top-5 / `69.8%` Top-1 / `81.5%` 6d** with zero regression on surviving leaves (`Rev22 -> Rev23` type A: `0.00e+00` diff in `16.4 s`; `Rev22 -> Rev10` type C: `15/15` Native+WASM pass in `62.7 s`). On a type B/C revision, the `rebuild` job in `watch.yml` rebuilds the bundle, runs the checks in `hts/rev_verify.py`, and stages the result as a draft release; publishing stays a manual step, and type A revisions are not rebuilt unless the job is started by hand. The job has passed dry runs against past releases but has not yet run on a real type B/C revision.

## Strengths and limits

- **Strengths**: CPU-only offline execution (`80.2 MB`, `~116 MB` RAM), deterministic outputs, calibrated 6d/10d confidences, bilingual `Flow B2` guided questions (max 5 choices, `diffLabel`, duty deltas), `5.55x` faster WASM SIMD128, optional SQLite FTS5 reference companion (`22.01 MB`), zero-retraining HTS updater, and full negative-result reporting.
- **Limits**: Top-1 10-digit is not filing-ready (`32.0%` on short e-commerce titles, `49.7%` on ruling-like text); `conf >= 0.9` at 10 digits is `80.0%` (`16/20`, `< 90%`); even at `sixDigitConfidence >= 0.9`, plastics/rubber, base metals and machinery/electrical goods are right only `0.41–0.78` of the time on post-training rulings (dev), and title-only ruling text reaches `81.4%`; US HTS only (core model does not read legal notes — use `zeiban-ref.sqlite` companion to inspect legal notes; basic duty columns only); slower than `v0.2.1` (`6–36 ms`) and `v0.3.0` (`55.1 MB`); ARM64 hardware not verified (no `aarch64` sysroot on CI/dev host).

## What did not help

- **v0.3.0 (6-layer reader)**: longer training (`0.414 → 0.419`), example memory (`−0.005` / `−0.020`), chapter/heading margin loss (`±0.000`), and embedding-mean distillation (`0.116`).
- **v0.4.0 (24-layer reader)**:
  - **Uniform 2-bit QAT across all 24 layers** (`b30`/`b31`): matched 24L FP32 on new rulings (`0.473` vs `0.472`) but stalled on e-commerce/title-only inputs (`-0.0269`, missing the `-0.025` gate; resolved by protecting 4 sensitive layers at 4-bit).
  - **Shared-weight Stage-2 Top-3 reranker (`rr12` / `rr24`)**: standalone reranker accuracy trailed Stage-1 on every dataset (e.g. new rulings `0.487 → 0.431`, JPC `0.755 → 0.727`), adding `+250–370 ms` p95 latency for only `+0.018` on new rulings and zero significant gain elsewhere.
  - **Extra collected data + 2-teacher sparse Top-K distillation (`ec12`, `b43` / `b44`)**: `b43` hurt Japan Customs (`-0.0159 [-0.0287, -0.0031]`), and `b44` trailed `b32` on the 4-set dev mean `G` (`-0.0040`, or `-0.0066` in Rust).
  - **Chile customs declaration English translations (`DIN` Ch. 84–85, `9,724` rows, `b45`)**: target `HAR_S16` 6d gained `+0.0053 [-0.0264, +0.0369]` (`p=0.8714`, missing `+0.030`), with `J` `-0.0054`.
  - **Marginalization/hierarchical post-processing (`M1`/`M3`) and 6-digit diversification (`G(λ=1)`) on `review` items**: no gain over `b32` (`G -0.004` to `-0.008`), and `G(λ=1)` lowered Top-5 recall on review-routed items across all sets (e.g. `R` 10d `27.0% → 15.4%`).

- **v0.5.1 (confidence)**, none of which met the pre-set line on dev: per-section offsets in the confidence formula (accuracy at `>= 0.9` fell to `0.89` on post-training rulings); 13 features built from the model's own scores for the 10-digit confidence (log loss `0.577 → 0.591` with all of them); agreement with a second, separately trained model (still `0.65` 6-digit accuracy on plastics, base metals and machinery when both agree); and agreement with lexically retrieved rulings (`0.62 → 0.80` on those sections, short of `0.85`; the right 6-digit code is among the top-5 retrieved rulings for only `15%` of the confident misses).

Older v0.1.0–v0.2.x experiments are listed in the [Japanese README](README.md#試して入れなかったもの).

## License and attribution

- Code and the bundle (which contains weights) are under the Apache License 2.0 (`LICENSE`, `NOTICE`).
- Optional reference companion `zeiban-ref.sqlite` (`NOTICE.ref-pack.txt`) bundles USITC `2026HTSRev22` legal notes (Public Domain) and non-reserved training rulings (`< 2025-10-01`) from `fklc/cbp-rulings-past-2012` under the MIT License (Copyright (c) 2026 Fatih Kilic).
- The tariff schedule, the Customs Bulletin and the rulings are works of the US Government.
- Base model of the reader: [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) (Apache-2.0). In `v0.3.0`, only the first 6 layers were kept at 4 bits; from `v0.4.0`, all 24 text layers are kept at mixed 2/4-bit (`L0, 1, 2, 23` 4-bit, `L3–22` 2-bit), fine-tuned, with vocabulary reduced to 49,106 tokens. Upstream model card: "Deployments must adhere to the [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy)".
- Lexical index vocabulary/tokenizer and node-vector starting values: [`cl-nagoya/ruri-v3-30m`](https://huggingface.co/cl-nagoya/ruri-v3-30m) (Apache-2.0), built on [`sbintuitions/modernbert-ja-30m`](https://huggingface.co/sbintuitions/modernbert-ja-30m) (MIT).
- Data attributions: "CROSS Rulings HTS Dataset for Tariff Classification by Flexify.AI Inc. (https://www.flexify.ai)" (Apache-2.0, modified), Amazon ESCI (Apache-2.0), Shopify `product-catalogue` (Apache-2.0), [`fklc/cbp-rulings-past-2012`](https://huggingface.co/datasets/fklc/cbp-rulings-past-2012) (MIT), Japan Customs Advance Classification Ruling Cases (<https://www.customs.go.jp/>), HM Revenue & Customs Advance Tariff Rulings ([OGL v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/)), Budget-Lab-Yale/tariff-rate-tracker (`releases/LICENSE.Budget-Lab-Yale`, MIT). Part of training data was produced with Anthropic Claude Haiku 5.5 and Google Gemini Decision 1.

The answers of this model are a reference for classification. They are not legal advice and not a decision of a customs authority.

References: ATLAS (arXiv:2509.18400), HSCodeComp (arXiv:2510.19631), BMX (arXiv:2408.06643). The full list is in the [Japanese README](README.md#参考にした研究).
