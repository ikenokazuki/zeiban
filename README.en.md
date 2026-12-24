# zeiban (税番)

[日本語](README.md) | English

A small model that predicts tariff codes from a product text (name, material, categories, description). One core gives the code up to 6 digits (the HS subheading, shared internationally); 8 and 10 digits come from a tariff pack per country. There are two packs: the US Harmonized Tariff Schedule (HTS, 10 digits) and the EU tariff (CN 8 digits, TARIC 10 digits). It runs on CPU only and uses no LLM and no network at inference time.

The current version is `v0.11.0`. This file describes the current version only. What changed in each version, comparisons with earlier versions, and experiments that were not adopted are in [CHANGELOG.en.md](CHANGELOG.en.md). How the core and the packs work is in [docs/architecture.en.md](docs/architecture.en.md).

- **Compact**: a `65.9 MB` core (`zeiban.bin`, `65,895,496` bytes) plus the packs you need (US `6.3 MB`, EU `5.8 MB`); about `118 MB` peak resident memory, `0.12 s` median per item (AVX2; p95 `0.45 s`; see [Speed and size](#speed-and-size)).
- **Choose the country**: `"tariff"` in the request picks `"us"` or `"eu"`; a list (`["us", "eu"]`) returns both in one call. Without a pack, it answers up to 6 digits. **The first answer has the same 6 digits and the same confidence whichever country you pick** ([Countries and packs](#countries-and-packs)).
- **Answers with its doubts**: the code, calibrated confidence, alternates, the basic duty rate (US only), and **clarifying questions**: attribute → 6 digits → 10 digits (for the EU, 8 digits → 10 digits after the 6), at most 5 options each (with several tariffs, the top-level `questions` also offers a unified 6-digit question before the 6 digits are settled); the question text, and names up to 6 digits, also come in Japanese (the wording of Japan's tariff schedule; 8 and 10 digits are English only, see [Japanese names](#japanese-names)); when no option fits, "none of these" moves on to the next candidates ([Questions and follow-up calls](#questions-and-follow-up-calls)).
- **Follows tariff revisions**: watchers archive every US release (daily) and the EU tariff (weekly) with their diffs. The tables (tree, row texts, duty rates, attributes) are data, not weights; on a revision, only that country's pack is rebuilt, without retraining ([Following tariff revisions](#following-tariff-revisions)).
- **English and Japanese** product texts, read by one multilingual reader ([Japanese](#japanese)).
- **Runtimes + optional reference companion**: native Rust binary and WebAssembly (the pip and npm packages wrap one of them), plus an optional stdlib-only SQLite FTS5 companion (**`zeiban-ref.sqlite`**, `22.2 MB`, `py/zeiban_ref.py`) for offline search of USITC legal notes (`117`) and public CBP rulings (`38,824`).

This file is a shorter English version of the [Japanese README](README.md), which is the complete write-up.

> **Read this first**
>
> - **EU 8 and 10 digits are still meant to be settled by questions.** The EU 8- and 10-digit node vectors and structure priors (`Other` and last-branch) are trained on the training side of UK rulings with the core frozen, and the cross-country 8/10-digit `doc_leaf` BMX is disabled. On held-out UK rulings, top-1 without questions is `48.8%` at 8 digits (`74.6%` in top 5) and `47.1%` at 10 digits (`72.3%` in top 5; `70.0%` at 6 digits). After the 6 digits, answering the 8- and 10-digit questions correctly always reaches the 10 digits (“none of these” lets every line below be reached; `1.2` questions on average, at most `7`; [EU results](#eu-results)). The EU pack has no duty rates or units.
> - Even for the US, the top-1 10-digit code is not accurate enough to file a customs entry as is. On held-out test items, top-1 accuracy without questions is `49.7%` at 10 digits and `61.4%` at 6 digits for ruling-like text, `32.0%` / `48.3%` for short e-commerce titles, and `92.9%` at 6 digits for everyday goods ([Test results](#test-results)). The intended use is to check the 6-digit code and the confidence, and narrow 10 digits with the alternates and the questions (answering the questions correctly reaches `75.2%` on ruling-like text, `76.8%` on e-commerce titles, and `83.0%` on post-training rulings within 3 questions of about `4.3` options each).
> - Read the confidence mainly at 6 digits. `sixDigitConfidence >= 0.9` is given to `146` of `720` test items and is right `95.2%` of the time. `confidenceScore >= 0.9` (10 digits) is given to `20` of `622` items and is right `80.0%` of the time, short of `90%`. Plastics, base metals and machinery/electrical goods are wrong more often even at a high 6-digit confidence ([Calibration](#calibration)).
> - A 24-layer reader runs on CPU: `0.12 s` median / p95 `0.45 s` per item with AVX2, about `0.3 s` on ARM64 (NEON), `0.92 s` median with neither. If a faster or smaller bundle is needed, the current binary reads the bundles of earlier versions as they are (`v0.2.1`: `6–36 ms` per item, `61.0 MB`; `v0.3.0`: `55.1 MB`; see [CHANGELOG.en.md](CHANGELOG.en.md#using-earlier-bundles)).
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

The easiest way is a package. The core (the model data, 66 MB) comes with it, so it works right after the install. On its own it answers up to 6 digits; add the pack of each country whose 8 and 10 digits you need (a few MB each).

```sh
pip install zeiban              # Python, up to 6 digits: the native binary inside a wheel (no PyTorch, no NumPy)
pip install "zeiban[us]"        # + US HTS (10 digits)
pip install "zeiban[eu]"        # + EU CN (8 digits) and TARIC (10 digits)
pip install "zeiban[us,eu]"     # both
pip install "zeiban[us,vision]" # US + product photos (the photo pack, 36 MB)

npm install zeiban              # JavaScript, up to 6 digits
npm install zeiban-tariff-us    # + US
npm install zeiban-tariff-eu    # + EU
npm install zeiban-vision       # + product photos (the photo pack)
```

```python
from zeiban import Zeiban

with Zeiban() as z:
    r = z.classify({'name': 'Mens crew neck t-shirt', 'material': '100% cotton, knitted', 'tariff': 'us'})
    print(r['hsCode']['code'], r['sixDigitConfidence'], r['units'])   # 6109100012 ... ['doz.', 'kg']
```

```js
import { open } from 'zeiban';

const z = await open();
const r = z.classify({ name: 'Mens crew neck t-shirt', material: '100% cotton, knitted', tariff: 'us' });
```

- As commands: `python -m zeiban` and `npx zeiban` (one JSON object per line on standard input, one per line on standard output).
- The **pip** package is the native Rust binary described below plus a thin wrapper that keeps it running and sends it one request per call; speed and memory are those of the binary. Wheels exist for Linux (x86-64 and ARM64, glibc and musl), macOS (Intel and Apple silicon) and Windows (x64). The core arrives as a second package, `zeiban-bundle`, and the packs as `zeiban-tariff-us` and `zeiban-tariff-eu`.
- The **npm** package uses the native binary for your OS and CPU when it is installed (`zeiban-bin-<os>-<cpu>`, an optional dependency), and otherwise WebAssembly (one thread; about 6 times as long as the native binary on x86-64, see [Speed and size](#by-machine-and-runtime-same-inputs)). `z.engine` tells which one runs.
- Asking for a country whose pack is not installed is an error (`MissingTariff` in pip, an error carrying `missingTariff` in npm). Packs are downloaded only when you opt in (`Zeiban(download=True)` in pip; `open(undefined, undefined, { download: true })` and `classifyAsync` in npm), and checked against the sha256 in the core's manifest before use.
- To use another bundle (for example one rebuilt for a newer HTS revision), pass its folder: `Zeiban('bundle-folder')`, `open('bundle-folder')`.

To build it yourself or place the files by hand, there are two ways to run it. Input and response have the same form in both.

- **Native Rust binary** (steps 1–3 below): fast and small. Build it with Rust, or take `zeiban-linux-x86_64` from [Releases](https://github.com/ikenokazuki/zeiban/releases/tag/v0.11.0).
- **WebAssembly** ([below](#webassembly)): nothing to build; runs inside a JavaScript runtime without a separate process.
- The Python reference implementation (`py/zeiban.py`, the same computation in torch and numpy) also reads both the core with its packs and the earlier one-file bundles ([below](#python)).

### 1. Build the binary

Rust is required (checked with 1.91).

```sh
git clone https://github.com/ikenokazuki/zeiban.git
cd zeiban/rs
cargo build --release
```

This produces `rs/target/release/zeiban` (about `2.1 MB`; about half of it reads product photos). Checked on x86-64 Linux. It also builds, passes its tests and runs on ARM64 Linux and macOS (checked on GitHub-hosted runners: see [Speed and size](#by-machine-and-runtime-same-inputs)). x86-64 CPUs with AVX2, and ARM64 (NEON), use dedicated dynamic `int8` (`K=64`) kernels; others fall back to plain Rust automatically (`ZEIBAN_PORTABLE=1` forces plain Rust; `ZEIBAN_FP32=1` forces FP32). A prebuilt `zeiban-linux-x86_64` binary (`glibc`) is also attached to the release (sha256 `2d082404b0eab820fc1b37f55827d4c6da9f251c3d36b133441c44ef83f5a659`).

### 2. Get the bundle

Put the core (weights, tokenizer, index, and the nodes and names up to 6 digits in one file, `zeiban.bin`, with its manifest `zeiban.json`) and the packs you need (`tariff-<country>.bin`, `tariff-<country>.json`) in one folder. With the core alone it answers up to 6 digits.

```sh
mkdir -p ../bundle && cd ../bundle
curl -LO https://github.com/ikenokazuki/zeiban/releases/download/v0.11.0/zeiban.bin
curl -LO https://github.com/ikenokazuki/zeiban/releases/download/v0.11.0/zeiban.json
curl -LO https://github.com/ikenokazuki/zeiban/releases/download/v0.11.0/tariff-us.bin    # US (if needed)
curl -LO https://github.com/ikenokazuki/zeiban/releases/download/v0.11.0/tariff-us.json
curl -LO https://github.com/ikenokazuki/zeiban/releases/download/v0.11.0/tariff-eu.bin    # EU (if needed)
curl -LO https://github.com/ikenokazuki/zeiban/releases/download/v0.11.0/tariff-eu.json
curl -LO https://github.com/ikenokazuki/zeiban/releases/download/v0.11.0/vision.bin       # photos (if needed)
curl -LO https://github.com/ikenokazuki/zeiban/releases/download/v0.11.0/vision.json
echo "8d116e78cf698f422413acaf9dbe06df6e3f9563d5ebf1e66b0221ca3e0631fc  zeiban.bin" | sha256sum -c
echo "88c3ef1dc0ed012816c713d2330ebe3071110427fba5435531cdc3f773476b28  zeiban.json" | sha256sum -c
echo "a2283380470beada63974b06710f8a488c165cd73ab9c5fa8d9275348868e77f  tariff-us.bin" | sha256sum -c
echo "f42fc44f600afc942dd370475957f091533cfb5583f3c50fb03bff22d0f851c5  tariff-us.json" | sha256sum -c
echo "599fc9cb3d0ab67087d6f70f2a7c4f8964defcd4728cfa4ada2a8a1e8686e196  tariff-eu.bin" | sha256sum -c
echo "cd4dce52a4d101b3b6b1cf2b75d0a007d66ab076a07eb68233b7f7a68d03a642  tariff-eu.json" | sha256sum -c
echo "248d6699f0f4efe45419e3f9ad5cdd30b6498c584b23e7f56022f1c53e0bc0e3  vision.bin" | sha256sum -c
echo "d9930a85b1d623b40a0708ff5112650b6c92115c2bacd5ead91affcb7f09931f  vision.json" | sha256sum -c
```

A pack is read only when its `coreTreeId` (the tree) and `coreSha256` (the weights) match the core. With the core of another release, it stops with an error.

Optionally, download the SQLite FTS5 reference companion pack (`zeiban-ref.sqlite`) for offline USITC legal notes and CBP rulings (not required for inference):

```sh
curl -LO https://github.com/ikenokazuki/zeiban/releases/download/v0.8.2-ref-v60n41/zeiban-ref.sqlite
curl -LO https://github.com/ikenokazuki/zeiban/releases/download/v0.8.2-ref-v60n41/NOTICE.ref-pack.txt
echo "8f1df7e80a6ff35fce8a261f6f367b3b4a5615c8c0ee7c1b0659a49e9c68ab90  zeiban-ref.sqlite" | sha256sum -c
echo "b65971d8da1973f80a7adedc11943916b84ea608c03bf3ff23304866219f5c5a  NOTICE.ref-pack.txt" | sha256sum -c
```

The bundles and binaries of earlier versions (`v0.1.0`–`v0.10.0`) remain in the releases. The current binary reads them as they are (it looks for no packs with one-file bundles up to `v0.7.0`; with the `v0.7.0` bundle, first-turn top-1, alternates, scores and confidence match the `v0.7.0` binary, while `v0.9.0` changed Stage-2 6-digit question ordering to summed probability mass `sum6`; sizes and sha256 of each: [CHANGELOG.en.md](CHANGELOG.en.md#using-earlier-bundles)).

### 3. Run

One JSON object per line on standard input, one JSON object per line on standard output. A line that cannot be read or answered (broken JSON, a `prefix` with the wrong number of digits, …) gets `{"error": "reason"}` in its place, and the next line is answered as usual.

```sh
echo '{"name": "Womens tote bag", "tariff": "us"}' | ../rs/target/release/zeiban .
echo '{"name": "Womens tote bag", "tariff": "eu"}' | ../rs/target/release/zeiban .
echo '{"name": "Womens tote bag", "tariff": ["us", "eu"]}' | ../rs/target/release/zeiban .
echo '{"name": "メンズ 半袖 Tシャツ", "material": "綿100% ニット", "tariff": "us"}' | ../rs/target/release/zeiban .
```

Input fields:

| Field | Content |
|---|---|
| `name` | Product name (required) |
| `tariff` | Country: `"us"`, `"eu"`, or a list (`["us", "eu"]`). If left out: the one pack in the folder; up to 6 digits when there is none; an error when there are two or more (optional) |
| `material` | Material (optional) |
| `categories` | Shop categories: a string or a list of strings (optional) |
| `description` | Description (optional) |
| `imageBase64` | A photo of the product: the base64 of a JPEG, PNG or WebP file (optional; needs the photo pack, see [Adding a photo](#adding-a-photo)) |
| `prefix` | Leading digits you already know: 2, 4, 6, 8 or 10 digits (optional; see [Questions and follow-up calls](#questions-and-follow-up-calls)) |
| `attrs` | Answers to attribute questions, e.g. `{"material": "textile_cotton"}` or `{"material": ["..."]}` (`null` to skip; optional) |
| `skip` | Leading digits to exclude from the candidates (strings of 2, 4, 6, 8 or 10 digits). After choosing "none of these" on a question, pass its `noneOfThese.skip` as is (optional) |
| `questionMode` | `"guided"` (default: attribute → 6-digit → 10-digit questions of at most 5 options; for the EU, 8 digits → 10 digits after the 6) or `"prefix"` (asks the split of the tree directly, up to 30 options; optional) |
| `attrMode` | How an attribute answer is applied: `"wsoft"` (default: weighted penalty on leaves that do not match), `"soft"`, or `"hard"` (optional) |
| `confirm` | With `"questionMode": "prefix"`, `true` asks from the top level without skipping confident levels (optional) |

Material and categories work better in their own fields than inside the description. Input is cut at 256 tokens.

Example response (`"tariff": "us"`; formatted; long strings shortened with "…", one alternate and two options shown):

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
  "htsRelease": "2026HTSRev24",
  "tariff": "us"
}
```

Response fields:

| Field | Content |
|---|---|
| `hsCode` | The top 10-digit code (an EU CN-only line is the 8 digits followed by `00`) and its path in the tariff schedule (`description`), with `descriptionJa`, the Japanese names up to 6 digits (see [Japanese names](#japanese-names)) |
| `sixDigit` | The first 6 digits of the top code (the internationally shared part of the HS) |
| `confidenceScore` | Estimated probability that the top 10-digit code is correct (0–1) |
| `sixDigitConfidence` | Estimated probability that the first 6 digits are correct |
| `dutyRate` | Duty columns of the schedule: `general`, `special`, `other` (column 2), in the official wording (empty strings for the EU) |
| `units` | Units of quantity of the line (the "Unit of Quantity" column, in the official wording, e.g. `["doz.", "kg"]`; an empty list where the line has none, and for the EU) |
| `alternates` | Up to 4 alternates; `probabilityMass` is the share among the top 5. Each carries its own `dutyRate`, `units` and `descriptionJa` |
| `questions` | Zero or one question at the place where the candidates split |
| `htsRelease` | The tariff release the answer used (`2026HTSRev24` for the US; for the EU, the date the table was fetched, `XI-20261221`) |
| `tariff` | The country answered (`"us"`, `"eu"`) |
| `codes`, `scores` | The top 5 codes and scores (for checking) |

- **Several countries** (`"tariff": ["us", "eu"]`): the response is `{"sixDigit", "sixDigitConfidence", "questions": [...], "tariffs": {"us": {…}, "eu": {…}}}`; each entry of `tariffs` has the single-country form (without `tariff`; `tariffs.<name>.questions` stays intact). The top-level `questions` list returns a unified 6-digit question (`kind: "heading6"`, `digits: 6`, `noneOfThese`, without single-country `code`/`dutyRate`) when `"questionMode"` is `"guided"` and `prefix` has fewer than 6 digits. It expects the caller to use `noneOfThese` (otherwise use `tariffs.<name>.questions`). Once `prefix` reaches 6 digits, top-level `questions` becomes `[]` and you continue with `tariffs.<name>.questions`. The top-level `sixDigit` and `sixDigitConfidence` are the core's answer, and in the first response each country's values are the same ([Countries and packs](#countries-and-packs)).
- **No pack**: the answer up to 6 digits. `hsCode.code` and `codes` have 6 digits and `confidenceScore` equals `sixDigitConfidence`; there is no `dutyRate`, `units`, `htsRelease` or `tariff`. The question asks the split of the tree (2, 4, 6 digits), as with `"questionMode": "prefix"` (no attribute question).
- **A country whose pack is missing** gives `{"error": "…", "missingTariff": "eu"}`.

A second argument to the binary changes the number of top answers (default 5).

### Countries and packs

| | US `tariff-us` | EU `tariff-eu` |
|---|---|---|
| Table | USITC HTS (release `2026HTSRev24`) | Northern Ireland edition of the HMRC Trade Tariff API (the UK's copy of the EU CN and TARIC; fetched 2026-12-21) |
| Codes | 10 digits (HTS) | 8 digits (CN), 10 digits (TARIC; a CN-only line is the 8 digits followed by `00`) |
| 8-digit nodes, 10-digit lines | 11,414 / 19,926 | 9,791 / 16,709 |
| Size | `6.3 MB` | `5.8 MB` |
| How the 6 digits are decided | By the core (the 2-, 4- and 6-digit levels only) | The same |
| 8 and 10 digits | Trained | Trained (training side of UK rulings; used with questions) |
| Duty rates, units | Yes | No |

- **The 6 digits are the same for every country.** The first 6 digits (the HS subheading) are shared internationally, so the core alone decides them. The same item gets the same 6 digits and confidence (first response) for the US, for the EU and with no pack; the 8 and 10 digits are then picked inside those 6 digits. The one exception is a call that answers an attribute question: the attribute tables belong to each country, so the 6 digits can then differ.
- **What changed from `v0.11.0`**: in earlier versions, English input to the US pack was the one case that decided the 6 digits from the 10-digit scores (the US and EU 6 digits differed on `13.3%` of the English development rows). If you load a core from an earlier version, today's executable still answers the earlier way.
- **The EU 8 and 10 digits are trained on the training side of UK rulings only.** With the core frozen, a linear projection + L2-regularized node residuals (`M2`) over the official row embeddings and structure priors ("Other" and last-branch) are trained, and the remapped 8/10-digit `doc_leaf` BMX is disabled. They remain meant to be settled with questions ([EU results](#eu-results)).
- Details (sections, how an answer is formed, confidence, rebuilding a pack) are in [docs/architecture.en.md](docs/architecture.en.md).

### Questions and follow-up calls

When the text alone does not decide the code, the model returns where it is unsure as a question. There are at most 3 steps (4 for the EU), each with at most 5 options. The question text comes in English (`prompt`) and Japanese (`promptJa`). Option names come in English (`label`) and Japanese (`labelJa`) for the attribute and 6-digit questions, and in English only for the 8- and 10-digit questions (country-specific lines with no official Japanese wording).

1. **Attribute (`kind: "attribute"`, first call only)**: asks for the one attribute among seven kept per leaf (`material`, `construction`, `role`, `gender_age`, `power_type`, `domain_use`, `threshold`) that best separates the top candidates (values from the sixth on are merged into one `isOther: true` option). Pass the answer back in `attrs`; leaves that do not match are penalized.
2. **6 digits (`kind: "heading6"`)**: groups the top candidates by their first 6 digits into at most 5 options, ranked by summed 6-digit probability mass descending (ties by 6-digit code ascending, `sum6`). The current answer (`sixDigit`) is always one of the options, but not always the first. Each option carries `diffLabel` (the part of the wording that differs from the other options; `diffLabelJa` in Japanese) and `dutyRate`. Pass the chosen option's `prefix` back. When more candidates remain beyond the options shown, the question carries `noneOfThese` ("none of these"). If no option fits, call again with its `skip` as the input `skip`: the 6-digit codes already shown are excluded and the next options (at most 5) are returned, without an attribute question in between. Choosing it again adds to the excluded codes.
3. **10 digits (`kind: "leaf10"`)**: at most 5 of the remaining 10-digit lines, with `diffLabel` and `dutyRate` (US; as in `v0.7.0`).

With the EU pack, the questions after the 6 digits are settled (by a high confidence or an answer) take this form:

- **8 digits (`kind: "heading8"`)**: if more than 5 10-digit lines lie under the 6 digits and they split into at least 2 8-digit codes, the 8 digits are asked first. Pass the chosen option's `prefix` (8 digits) back.
- **10 digits (`kind: "leaf10"`)**: at most 5 of the 10-digit lines under the settled 6 digits (or 8 digits once answered).
- The candidates are all lines under the settled leading digits; when they do not fit in the options, `noneOfThese` is added as on the 6-digit question.
- Asking 8 digits first was tried for the US as well, but within 3 questions it lowered 10-digit accuracy (`0.720 → 0.681` on development items), so the US keeps the `v0.7.0` form.

**Questions for several countries (top-level `questions`)**: when two or more tariffs are requested (`"tariff": ["us", "eu"]`) with `"questionMode": "guided"` and `prefix` shorter than 6 digits, top-level `questions` skips country-specific attribute questions and returns one unified 6-digit question merged by `max_p` over each country's 6-digit probability sums (keeping every requested country's top-1 6-digit code inside the 5 options; `ask` is the logical OR across countries, `confidence` is the minimum, labels come from the core `label6`/`labelJa`/`diffLabelJa` without single-country `code`/`dutyRate`, with `noneOfThese` when more candidates remain). When `prefix` has 6+ digits, `tariff` has one entry, or `"questionMode": "prefix"`, it returns `[]`, handing off to `tariffs.<name>.questions`. On development sets (vs `v0.8.2`, with `noneOfThese`), total pre-6-digit US+EU questions dropped by `57%–63%`, EU 10-digit rose `+5.8%–+8.3%`, and US 10-digit rose `+0.2%–+0.7%` (without `noneOfThese`, US 10-digit drops `-3.7%`, so use `noneOfThese` with top-level `questions` or fall back to `tariffs.<name>.questions`).

```sh
echo '{"name": "Mens crew neck t-shirt", "tariff": "us", "attrs": {"material": "textile_cotton"}}' | ../rs/target/release/zeiban .
echo '{"name": "Mens crew neck t-shirt", "tariff": "us", "attrs": {"material": "textile_cotton"}, "prefix": "610910"}' | ../rs/target/release/zeiban .

# after choosing "none of these" on the 6-digit question
echo '{"name": "Womens tote bag", "tariff": "us", "skip": ["420292", "420291", "420222", "420221", "420229"]}' | ../rs/target/release/zeiban .
```

`ask` marks a question worth asking: it is `true` when the 10-digit confidence is below `0.7` (for the 6-digit question, when either the 6-digit or the 10-digit confidence is; for the 8-digit question, either the 8-digit or the 10-digit). `confidence` is the 6-digit confidence on the 6-digit question, the 8-digit confidence on the 8-digit question, and the 10-digit confidence on the others.

`"questionMode": "prefix"` asks the split of the tree directly (a bundle without an attribute table, i.e. one from an earlier version, always answers in this form): going down from the top level, it asks the first level whose confidence is below `0.7`, with up to 30 options. `"confirm": true` asks from the top level without skipping confident levels.

Every call returns an answer and the binary keeps no state. The question is an extra field; it can be ignored if only the top answer is needed.

### Adding a photo

With the photo pack (`vision.json` and `vision.bin`, `36.2 MB` together), zeiban uses a photo of the product together with the text. The photo is read on your CPU and is not sent anywhere.

```python
r = z.classify({'name': 'Tote bag', 'tariff': 'us'}, image='photo.jpg')   # a path, or the bytes of a JPEG, PNG or WebP file
```

```js
const r = z.classify({ name: 'Tote bag', tariff: 'us' }, 5, { image: 'photo.jpg' }); // a path or a Uint8Array
```

**It helps most when all you have is a short product name.** Measured with the original photos of 650 e-commerce products not used in training (top-1 at 6 digits; the labels were given by a large language model that read **the text only**, not by people):

| Input | Items | Text only | With the photo | Difference in points (95% interval) |
|---|---|---|---|---|
| Name only | 218 with a reliable label | `0.601` | **`0.752`** | `+15.1` (`+9.2` to `+21.1`) |
| Name only | all 650 | `0.386` | **`0.480`** | `+9.4` (`+6.5` to `+12.5`) |
| Name and description | 218 with a reliable label | `0.771` | `0.835` | `+6.4` (`+0.5` to `+11.9`) |
| Name and description | all 650 | `0.511` | `0.526` | `+1.5` (`−1.9` to `+4.8`) |

- **With a good description the gain is small**, and over all 650 items it is not clear that there is one.
- **A photo also breaks some answers.** Of the 218 items, with the name only it fixed `41` and broke `8`; with a description it fixed `30` and broke `16`.
- With the US pack the photo is used for all ten digits (name only, 10 digits, the 218 items: `0.450` → `0.569`). For other tariffs and without a pack it is used up to 6 digits; its effect on their 8 and 10 digits has not been measured.
- Japanese product names work too, but the effect has not been measured in Japanese.
- One photo adds `0.43 s` (median, AVX2, two threads). Peak resident memory is about `115 MB` with 1000 × 1000 photos (`108 MB` with text only). Large photos need more while they are being opened: about `200 MB` in total above 10 megapixels, and up to `330 MB` at the 25-megapixel limit.
- When you call again to answer a question, pass the same photo again (the last one is remembered and not computed twice).
- One photo per request, up to `20 MB` and `25` megapixels. The name is still required.
- In the request JSON the field is `imageBase64` (the base64 of the file). Paths and URLs are not accepted there, so a request from outside cannot make zeiban read a local file. `image` in Python and JavaScript is an argument of the call, not a field of the request.
- A damaged or cut-off photo is an error. JPEG has no checksum, so damage in the middle of a JPEG can go unnoticed and give a different answer.
- Without the photo pack the answer is `{"error": "…", "missingVision": true}` (`MissingVision` in pip, an error carrying `missingVision` in npm). WebAssembly cannot use photos.

### Japanese names

Up to 6 digits the HS is shared internationally, so Japan's tariff schedule (the annex of the Customs Tariff Act) has a line with the same number. Responses carry that wording as published.

- `hsCode.descriptionJa` and `alternates[].descriptionJa`: the Japanese names of the chapter, heading and subheading joined with ` > ` (up to 6 digits).
- `labelJa` (the subheading; the heading where it is not divided at 6 digits) and `diffLabelJa` on the options of the 6-digit question, and `labelJa` on the 2-, 4- and 6-digit options of `"questionMode": "prefix"` questions.
- No Japanese field for 8 and 10 digits (country-specific lines) or for the options of the 8- and 10-digit questions. An absent field is left out, not sent as an empty string.
- For a number whose heading and subheading have no line in Japan's schedule (27.16, electrical energy), `descriptionJa` is the chapter title only ("鉱物性燃料及び鉱物油…"), and its 6-digit option has no `labelJa`.
- The wording is used as published (no translation or rewording). The only additions are ` > ` between parent and child, and, after a subheading named "その他のもの" ("other"), its sibling names as "（…以外）", the same as `Other (other than: …)` in English (cut at 240 characters with "…").
- The table is refetched weekly from e-Gov Law Search ([Following tariff revisions](#following-tariff-revisions)); the current one is the version in force from 2026-06-01.
- Bundles without the Japanese section (up to `v0.6.2`) give no Japanese fields; the other fields are the same.

### Confidence and duty rates

- `confidenceScore` and `sixDigitConfidence` estimate the probability that the top code is right up to that digit. The coefficients were fitted with equal weight on four development sets (e-commerce titles, ruling-like text, post-training rulings, Japan Customs rulings).
- On the first response (no `prefix`), the confidence of level t is `sigmoid(a + b·logit(m_t) + c·score + e·logit(m50_t))`. `m_t` is the share of the top-5 probability that sits on the same node as the top answer, and `m50_t` is the same share counted over the top 50. The 2-, 4- and 6-digit levels use the core's coefficients (`calib6` in the manifest) over 6-digit candidates, so they are the same for every country. The 8- and 10-digit levels use the pack's coefficients (`calib2`) over 10-digit candidates, capped at the 6-digit confidence.
- After an attribute answer (`attrs`), the same coefficients are applied to the candidates that remain. After choosing 6 or 8 digits (`prefix`), separate coefficients (`calibPrefix`) are used and the confidence of the answered levels is 1.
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

- **Contents**: `117` USITC `2026HTSRev22` section/chapter legal notes & exclusion clauses (Public Domain) + `38,824` non-reserved training rulings (`< 2025-10-01`; the `38,828` training rows minus 4 rows of 3 rulings revoked or modified in the Customs Bulletin) from `fklc/cbp-rulings-past-2012` (MIT License; strictly isolated from all eval splits).
- **Performance**: `search` p50 `20.1 ms` / p95 `43.5 ms`; `enrich` p50 `19.3 ms` / p95 `47.4 ms`. Completely independent from core `zeiban` inference latency, memory, and scores.

```sh
python3 py/zeiban_ref.py search bundle/zeiban-ref.sqlite "cotton knitted t-shirt" -n 5
python3 py/zeiban_ref.py notes bundle/zeiban-ref.sqlite 61 62 --query "cotton knitted"
```

### Embedding it in another system

The binary answers one line per input line. Keep it running and feed it lines so the bundle load time (about `20 ms`) is paid once. There is no HTTP server inside; add a thin wrapper if needed. An invalid line does not stop the binary: it answers `{"error": "reason"}` for that line only.

### WebAssembly

The same computation is distributed as `zeiban.wasm` (`697,954` bytes, SIMD128, zero imports: it touches no files and no network; the caller reads the bundle and passes it in).

```sh
# in the repository root; bundle/ is the folder from step 2
curl -LO https://github.com/ikenokazuki/zeiban/releases/download/v0.11.0/zeiban.wasm
echo "9a6e58cc2a89035449e1d3fbf3960886ada8da6bbd02440a5e44c573dbc6a398  zeiban.wasm" | sha256sum -c

echo '{"name": "Womens tote bag", "tariff": "us"}' | node js/zeiban.mjs zeiban.wasm bundle
```

The npm package [`zeiban`](https://www.npmjs.com/package/zeiban) holds `zeiban.wasm`, the wrapper and the core (`zeiban.json`, `zeiban.bin`); the download is about 56 MB. The packs are `zeiban-tariff-us` and `zeiban-tariff-eu`, and the native binaries `zeiban-bin-<os>-<cpu>` (optional dependencies, used instead of WebAssembly when present):

```sh
npm install zeiban zeiban-tariff-us
echo '{"name": "Womens tote bag"}' | npx zeiban
```

```js
import { open } from 'zeiban';

const z = await open();           // the core inside the package and the installed packs; open('bundle-folder') for another one
```

```js
import { readFileSync } from 'node:fs';
import { load } from './js/zeiban.mjs';

const z = await load(readFileSync('zeiban.wasm'), readFileSync('bundle/zeiban.json'), readFileSync('bundle/zeiban.bin'));
z.addTariff(readFileSync('bundle/tariff-us.json'), readFileSync('bundle/tariff-us.bin'));
const r = z.classify({ name: 'Womens tote bag', material: 'cotton canvas', tariff: 'us' });
console.log(r.hsCode.code, r.sixDigit, r.dutyRate.general);   // 4202921500 420292 6.3%
```

- It uses WASM SIMD128. The median per item is `0.63 s` on x86-64 and `1.0–1.6 s` on ARM64 (measured with the `v0.7.0` bundle; Node 22; on the same inputs the native binary takes `0.10 s` with AVX2 on x86-64 and `0.26–0.28 s` with NEON on ARM64: [table by machine and runtime](#by-machine-and-runtime-same-inputs)). The response is identical on every machine. Against the native binary, on 64 public texts, the 6-digit answer matched on `63` and the top 10-digit answer on `62` (rounding boundaries of the 24-layer dynamic `int8` path).
- WebAssembly runs single-threaded (the core and packs live inside wasm memory); use the native AVX2 binary for maximum throughput.
- Build reproducibly with `rs/build-wasm.sh` (Rust `1.91.1`, `wasm32-unknown-unknown`, `wasm-ld` `21.1.7`, `+simd128` enabled by default). Seven C-ABI exports: `zb_alloc`, `zb_free`, `zb_load`, `zb_load_tariff`, `zb_classify`, `zb_out_ptr`, `zb_out_len`. When the requested country's pack is not loaded yet, `zb_classify` returns 2 (pass it with `zb_load_tariff` and call again). The call order is in the comment before `mod wasm` in `rs/src/main.rs`.

### Python

`py/zeiban.py` is a reference implementation, separate from the pip package `zeiban` (which ships the native binary: see the top of [Usage](#usage)). Like the native binary, it reads both the core with its country packs (`v0.8.0`) and the earlier one-file bundles (up to `v0.7.0`). It looks for packs in the core's folder and in the folders of `ZEIBAN_TARIFFS` (a path list); it does not download a missing pack (`MissingTariff`). The request's `tariff` works as with the native binary. It runs the 24-layer reader in torch (FP32) and the rest (lexical scores, tree scoring, confidence, questions) in numpy. Place `tokenizer.json` and `bmx-tokenizer.json` next to the core.

```sh
pip install numpy torch tokenizers

# in the repository root: the v0.11.0 core (zeiban.bin, zeiban.json), the US pack and the tokenizer definitions in one folder
mkdir -p bundle && cd bundle
for f in zeiban.bin zeiban.json tariff-us.json tariff-us.bin tokenizer.json bmx-tokenizer.json; do curl -LO https://github.com/ikenokazuki/zeiban/releases/download/v0.11.0/$f; done
cd ..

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

- Matches the native binary run with `ZEIBAN_FP32=1` on 200 requests built from 15 development rows (10 English, 5 Japanese): US, EU, both, core only, and the `v0.7.0` bundle, including follow-up calls after answers, leading-digit prefixes and invalid requests. Every field, text and question is the same (max score difference `8.2e-5`). The default `AVX2 int8` (`K=64`) path matches on `15/16` top answers and `16/16` questions (scores differ by up to `0.31` from dynamic `int8` rounding; measured with the `v0.7.0` bundle). Bundles of earlier versions can be loaded too ([CHANGELOG.en.md](CHANGELOG.en.md#using-earlier-bundles)).
- Checked with Python 3.11, torch 2.9 (CPU), numpy 2.4, tokenizers 0.22.

### Hugging Face

The `v0.11.0` core, the US and EU packs, the photo pack, the tokenizer definitions, and `zeiban.py` are also hosted in one folder at <https://huggingface.co/ikeno-ada/zeiban>. With two packs in the folder, pick one with `tariff` in the request (without it, the request is refused):

```python
import sys
from huggingface_hub import snapshot_download

d = snapshot_download('ikeno-ada/zeiban')
sys.path.insert(0, d)
from zeiban import Zeiban

z = Zeiban(d)
r = z.classify({'name': 'Womens tote bag', 'material': 'cotton canvas', 'tariff': 'us'})
print(r['hsCode']['code'], r['sixDigit'], r['dutyRate']['general'])   # 4202921500 420292 6.3%
```

The content is the same as GitHub release `v0.11.0` (same sha256 for the core and the packs). The native binary takes this folder as it is. Earlier versions are at revisions `v0.10.0`, `v0.9.0`, `v0.8.2`, `v0.8.0`, `v0.7.0`, `v0.6.2`, `v0.6.1`, `v0.6.0`, `v0.5.1`, `v0.5.0`, `v0.4.0`, and `v0.2.1` (one-file bundles up to `v0.7.0`; `v0.3.0` is on GitHub Releases only).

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
- **The English test items were not scored again for `v0.8.0`–`v0.11.0`.** First-turn English US responses (top-1, alternates, `sixDigit`, scores, confidence) are those of `v0.7.0` (`v0.9.0` Stage-2 `heading6` ordering `sum6` and multi-tariff top-level `questions` were evaluated on development sets only). None of them reaches the Japanese 6-digit switch (kana and kanji at least 20%): only the kana/kanji share of the English test items and of the reserved half of the post-training rulings was counted (at most `3.6%`; neither answers nor gold codes were looked at). The Japan Customs test items were scored once with `v0.8.0`, because the way the 6 digits are decided for Japanese input changed (the eighth time for that set).
- The sets are small, so differences of a few points are not meaningful. Intervals are 95% from item-level bootstrap resamples.

### Test results

| | Needed at run time | Ruling-like text, 10d / 6d | E-commerce titles, 10d / 6d | Everyday goods, 6d |
|---|---|---|---|---|
| Items | | 145 | 422 | 98 |
| **zeiban (no questions)** | CPU, 72.2 MB (core + US pack) | **0.497** / **0.614** | **0.320** / **0.483** | **0.929** |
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
| Bundle size / resident memory / latency (`80 MB` / `200 MB` / p95 `550 ms`) | core + US pack `72.2 MB` (`68.9 MiB`), `117.3 MB`, p95 `0.44 s` | ○ |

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

Japanese text is read by the same 24-layer reader as English. The 6 digits and their confidence are decided the same way in both languages ([Countries and packs](#countries-and-packs)). The one difference is the weight of word matches: Japanese input (kana and kanji at least 20% of the non-space characters) does not get the multiplier for long texts (`lamLong`). On the development rows, the kana/kanji share is at most `0.034` on English rows and at least `0.477` on Japanese rows. Other languages are out of scope: the same reader still answers, but it is right far less often (`0.30` at 6 digits with no questions on 3,288 EU rulings not written in English, against `0.74` on UK and EU rulings in English). Chinese text falls under the same switch as Japanese; its accuracy has not been measured.

Advance classification rulings published by Japan Customs (9,039 rows processed 2023-11-16 to 2026-11-13; gold labels are the first 6 digits of the Japanese code, which are shared internationally). Before looking at results, 20% of the registration numbers were set aside as test items and 10% as development items; the remaining 70% was added to training. The test set has `1,788` items (`1,787` with non-empty text for "facts only").

| Input | 6d top-1 (95% interval) | Change from `v0.7.0` (95% interval) | 4d / 2d | Gold 6d code in top 5 | Items with `sixDigitConfidence >= 0.9` (accuracy) |
|---|---|---|---|---|---|
| Product name only | **0.740** (0.720–0.761) | +0.045 (+0.032 to +0.058) | 0.833 / 0.918 | 0.891 | 727 (0.955) |
| Name + summary | **0.855** (0.838–0.870) | +0.013 (+0.002 to +0.024) | 0.911 / 0.949 | 0.935 | 666 (0.985) |
| Facts only (materials, process, use) | **0.691** (0.669–0.711) | +0.014 (+0.002 to +0.026) | 0.757 / 0.831 | 0.818 | 392 (0.921) |

- Scored once with `v0.8.0` (`v0.7.0`: 6 digits `0.695`, `0.842`, `0.677`; `610`, `457`, `213` items at a confidence of 0.9 or more; the same run reproduced the earlier `v0.7.0` numbers). For Japanese input, the 6 digits and their confidence are the same with every pack and without one (the core decides; checked on all development rows).

- **Many items resemble past rulings.** `39%` of the test items (`689`) have a near-duplicate (word overlap `0.8` or more) on the training side. Counted separately:

  | Input | With a near-duplicate (689) | Without (1,099) |
  |---|---|---|
  | Product name only | 0.797 | 0.705 |
  | Name + summary | 0.978 | 0.777 |
  | Facts only | 0.907 | 0.555 |

- Whether Japan and the US ever assign the same goods to different 6-digit codes was not examined. Where they do, what was learned from Japanese rulings is an error for the US.

Source: Japan Customs website, "Advance Classification Ruling Cases" (<https://www.customs.go.jp/searchsv/jitsv001.jsp>), listing retrieved 2026-11-16 and processed. The texts themselves are not in this repository.

### EU results

**UK advance tariff rulings (held out).** Rulings of HM Revenue & Customs (Advance Tariff Rulings, fetched 2026-11-18, all in force) that were kept out of training. The UK tariff has been revised separately from the EU's since 2021, so only rulings whose code has the same number and the same path wording in the current UK tariff and in the Northern Ireland tariff (the EU CN and TARIC) are used as gold (`283` at 8 digits, `278` at 10 digits; question test on `277` items with valid 8- and 10-digit gold). A UK ruling is the UK customs' decision; EU customs need not put the same goods under the same code.

| Digits | Top-1 without questions (top-5) | Top-1 among items with the right 6 digits | Baseline: always the last line (mostly "Other") |
|---|---|---|---|
| 6 | **`0.700`** (`0.678` the `v0.7.0` way) | — | — |
| 8 (CN) | **`0.488`** (`0.746`) | **`0.697`** (`v0.8.0`: `0.667`) | `0.697` |
| 10 (TARIC) | **`0.471`** (`0.723`) | **`0.665`** (`v0.8.0`: `0.584`) | `0.650` |

- **Within a 6-digit code**: vs `v0.8.0`, 8 digits rose `+0.030` (`0.667 → 0.697`, tying "always the last line" `0.697`) and 10 digits rose **`+0.081`** (`0.584 → 0.665`, exceeding "always the last line" `0.650` by `+0.015`). Top-5 also rose from `0.661 → 0.746` at 8 digits and `0.633 → 0.723` at 10 digits. Since the UK training side covers only `13.0%` of 8-digit nodes and `7.9%` of 10-digit lines, the 8 and 10 digits remain meant to be used with questions.
- **With questions answered correctly** (the 6 digits set to the gold, then on the 8- and 10-digit questions the gold option chosen if shown, otherwise "none of these"): `100%` reach the right 8 digits and `100%` the right 10 digits, with `1.2` questions on average and at most `7` (`8` in `v0.8.0`). EU questions offer "none of these", so every line under the fixed digits can be reached: answered correctly, they always get there (what matters is the number of questions).
- **Confidence**: `21.9%` of the rulings (`62`) get a 6-digit confidence of `0.9` or more, and `88.7%` of those are right (same as `v0.8.0`; short of `90%`; few items). A 10-digit confidence of `0.9` or more: `7.9%` (`22`), `86.4%` right (`19/22`).
- Node vectors, structure priors and the confidence coefficients for 8 and 10 digits were fitted only on UK rulings from the training side (outside the held-out set).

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

Measured with the current binary, core and packs (2026-12-17) on an AMD EPYC VM (2 threads; the machine is shared, so runs vary by 20–30%). Input: 128 public texts (64 post-training rulings + 64 e-commerce texts; median `62.0` / p95 `199.6` tokens). `v0.7.0` was measured alternately on the same machine and inputs.

| Bundle (AVX2 kernels) | Load | Median | Mean | **p95** | Max | Peak resident memory (`VmHWM`) |
|---|---|---|---|---|---|---|
| Core + US pack | `15.7–16.3 ms` | `112.6–125.8 ms` | `141.4–153.2 ms` | **`422.1–440.7 ms`** | `595.7–633.5 ms` | **`117.2–117.3 MB`** |
| Core + EU pack | `15.8–20.9 ms` | `118.6–122.8 ms` | `145.6–152.7 ms` | **`445.2–447.9 ms`** | `616.7–620.1 ms` | **`118.4 MB`** |
| `v0.7.0` (one-file bundle) | `19.3–24.2 ms` | `111.3–118.3 ms` | `136.9–148.2 ms` | `411.0–438.5 ms` | `568.2–612.6 ms` | `118.7 MB` |
| Core + US pack (plain Rust, `ZEIBAN_PORTABLE=1`, 64 items) | `19.1 ms` | `913.4 ms` | `1,061.6 ms` | `3,045.5 ms` | `3,913.1 ms` | `116.7 MB` |

- Ranges are the two alternating runs. These time the reader and scoring only, and fall in the same range as `v0.7.0` (the reader is the same).
- **Ordinary calls with questions, descriptions and duty rates** (total for the 128 items, peak resident memory): core + US `18.4–19.1 s`, `117.3 MB`; core + EU `19.2–19.7 s`, `116.9 MB`; a request for both US and EU (`"tariff": ["us", "eu"]`) `18.6–19.4 s`, `120.8 MB`; core only `18.6–19.2 s`, `108.0 MB`; `v0.7.0` `18.8–19.2 s`, `114.6 MB`.

### By machine and runtime (same inputs)

Measured on GitHub-hosted runners with the same 64 public inputs for every runtime (with the `v0.7.0` bundle, 2026-12-06). The inputs are built from official HTS descriptions and are longer than those of the table above (median `78` tokens, p95 `240`). The scripts are in [`bench/`](bench/); [`.github/workflows/arm64.yml`](.github/workflows/arm64.yml) runs them.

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

| In the core (`zeiban.bin`) | MB |
|---|---|
| 24 layers of the reader (`L0,1,2,23` 4-bit + `L3..L22` 2-bit) | 39.12 |
| Token embeddings (49,106 tokens, 4-bit; compressed token by token, 12.77 before) | 10.49 |
| Lexical index (BMX, 19,926 documents; compressed, 12.27 before) | 6.75 |
| Per-layer embeddings (`PLE`, 12,288 entries) | 3.20 |
| Lexical tokenizer tables & NFKC tables | 2.44 |
| Reader BPE tokenizer tables | 1.89 |
| Japanese names (`label_ja`, 2, 4 and 6 digits; compressed, 0.93 before) | 0.13 |
| 2-, 4- and 6-digit node vectors (6,936, 4-bit) | 0.92 |
| 2-, 4- and 6-digit English names (compressed, 0.60 before) | 0.11 |
| 2-, 4- and 6-digit path and 6-digit code per document | 0.15 |
| Projections, norms, and other | 0.70 |
| **Total** | **65.90** (`65,895,496` bytes; `74,985,864` before compression) |

| In a pack (`tariff-<country>.bin`) | US MB | EU MB |
|---|---|---|
| 8- and 10-digit node vectors (4-bit; US 31,340, EU 26,500) | 4.14 | 3.50 |
| 8- and 10-digit English names | 1.37 | 1.72 |
| 10-digit lines and the 5-level path of each | 0.40 | 0.33 |
| Duty rates, units of quantity (empty for the EU) | 0.35 | 0.07 |
| Leaf attribute table (`leaf_attr`) | 0.08 | 0.07 |
| Trained biases (`node.bias`), disabled `doc_leaf` | — | 0.15 |
| **Total** | **6.34** (`6,344,856` bytes) | **5.84** (`5,836,496` bytes) |

(Optional reference companion `zeiban-ref.sqlite`: `22.25 MB`, `RssAnon +0 KB`.)

- The core and packs are memory-mapped, so most of the resident footprint is the files themselves. A pack is read when its country first appears in a request.
- The latency covers tokenizing, index lookup, the 24-layer reader, scoring and taking the top 5 (not JSON reading and writing).

## How it works

How the files are split (a core up to 6 digits and one pack per tariff for the 8 and 10 digits), how the 6 digits are decided, the runtimes and packages, and how revisions are rebuilt are described in [docs/architecture.en.md](docs/architecture.en.md). This section covers the reader and the scoring.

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
(3) level score   s_t = scale_t × cos(q_t, e_t) + λ_t × BMX_t + w × word-table score (from the words in the text)
(4) 6-digit score = sum of log softmax(s_t) over the 2-, 4- and 6-digit levels along the path (same for every country)
(5) leaf score    = 6-digit score + the 8- and 10-digit scores normalised among the leaves of that 6-digit code
   ▼
top 5 codes → calibrated confidence, question, duty rates
```

- **Reader**: all 24 text layers of [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) (Apache-2.0, width 512, 4 heads, full attention at layers `5, 11, 17, 23`, local attention elsewhere, per-layer embeddings `PLE`), distilled from an unquantized 24-layer teacher (`12,000` steps) using 21,000 total steps of QAT: pure 2-bit across all 24 layers stalled on e-commerce/title-only inputs, so layers `0, 1, 2, 23` (where perturbation sensitivity concentrates) are kept at 4-bit and layers `3–22` at 2-bit (`k128_v1` layout).
- **Dynamic `int8` (`K=64`) kernels**: on x86-64 AVX2, weights and activations are multiplied in `int8` blocks (`vpmaddubsw`), matching `ZEIBAN_FP32=1` / Python within `~0.2–0.3` log-score units (`15/16` top-1 agreement; `ZEIBAN_FP32=1` matches Python on all 200 comparison requests within `8.2e-5`).
- **Reduced vocabulary & node vectors**: 49,106 of 262,144 tokens (no unknowns; unused tokens split shorter), 38,276 pre-computed 4-bit node vectors, BMX lexical index (arXiv:2408.06643), and `bundle + ec10` training rows. See the [Japanese README](README.md#モデルの作り) for complete training details.

## Data

| Data | Source | License | Use | Size |
|---|---|---|---|---|
| Tariff schedule (HTS) | US International Trade Commission (trained on `2026HTSRev22`; current pack `2026HTSRev24`) | Work of the US Government | Tree, row texts, duty rates, units of quantity | 19,926 leaves, 38,276 nodes |
| EU tariff (CN, TARIC) | Northern Ireland edition of the HMRC Trade Tariff API (the EU CN and TARIC as applied in Northern Ireland), fetched 2026-12-21 | Open Government Licence v3.0 | Tree and row texts of the EU pack (also used as row inputs for training EU 8/10d nodes; not used for core training) | 16,709 10-digit lines, 9,791 8-digit nodes |
| Ruling Q&A (`ATLAS`) | `Dayanand314Krishna/cross_rulings_hts_dataset_for_tariffs` | Apache-2.0 | Training + dev/test eval | 18,233 train rows |
| US CBP ruling rewrites | `orlandowhite/hts-cross-rulings` (LLM product rewrites only) | US Govt rulings | Training and index | 40,007 rewrites |
| CBP extracted product rows | `fklc/cbp-rulings-past-2012` | MIT | Pre-2025-09 train; later eval | 38,815 train, 2,997 eval |
| Synthetic product names | LLM (Claude Haiku 5.5), checked by 2nd LLM call | Own work | Training and index | 350,251 kept |
| E-commerce product texts | Amazon ESCI & `Shopify/product-catalogue` (Gemini-labelled) | Apache-2.0 | Training (`bundle + ec10`) | 23,588 products |
| E-commerce gold benchmark | `ATH-MaaS/HSCodeComp` | Apache-2.0 | Evaluation only | 632 (210 dev / 422 test) |
| Japan Customs rulings | Japan Customs website | Website terms | 70% train / 10% dev / 20% test | 9,039 rows |
| EU binding tariff information (EBTI) | Decisions of the EU member states' customs authorities; open data of the European Commission (<https://data.europa.eu/data/datasets/european-binding-tariff-information>), export of 2026-12-22, taken from a public mirror (<https://github.com/rousseauxy/taric-opendata>) | Commission Decision 2011/833/EU (reuse with acknowledgement). © European Union, 1995–2026 | Training of the [word tables](docs/architecture.en.md#word-tables) only (since the release after `v0.11.0`). Decisions from March 2026 on were kept out for development and final scoring | the decisions written in English, out of 1,061,779 in 23 languages; 194,027 training rows |
| US CBP rulings, full collection | AMCROSS (<https://amcross.us/>), which distributes the CROSS collection as one file; 222,691 rulings | the rulings are US government works | Training of the [word tables](docs/architecture.en.md#word-tables) only (since the release after `v0.11.0`). Rulings from October 2025 on are not used | 202,611 training rows |
| UK Advance Tariff Rulings | HM Revenue & Customs | Open Government Licence v3.0 | Training (6-digit labels); the held-out part evaluates the EU pack, and the training side trains EU 8/10-digit node vectors, biases, and confidence | 6,172 rulings (5,874 for training) |
| Japanese tariff names | Annex of Japan's Customs Tariff Act (Act No. 54 of 1910), from the e-Gov Law Search API (v2); version in force from 2026-06-01 | Laws are not subject to copyright in Japan (Copyright Act, Art. 13) | Japanese names in responses (up to 6 digits); not used for training | 96 chapters, 1,227 headings, 5,611 subheadings |

Training data, raw rulings, and training scripts are not in this repository; leak guards drop near-duplicate ATLAS/calibration rulings and keep post-2025-10 rulings strictly separated.

## Following tariff revisions

The watcher (`.github/workflows/watch.yml`: the US releases daily; the EU tariff from the Northern Ireland edition of the Trade Tariff API every Monday and on January 2, since the yearly CN revision takes effect on January 1, saved under `releases/eu/` by `hts/eu_tree.py`) and the weekly Customs Bulletin watcher (`.github/workflows/bulletin.yml`) track HTS updates under `releases/` (through `2026HTSRev24`), `diffs/`, and `bulletins/`. `hts/rev_update.py` rebuilds tree, labels, duties, units of quantity, BMX, and `leaf_attr` from any new USITC release without retraining, initializing newly born leaves via zero-shot **`blend` (parent + reader text mean)**: in simulated 80-leaf birth tests, `blend` recovers **`92.7%` Top-5 / `69.8%` Top-1 / `81.5%` 6d** with zero regression on surviving leaves (`Rev22 -> Rev23` type A: `0.00e+00` diff in `16.4 s`; `Rev22 -> Rev10` type C: `15/15` Native+WASM pass in `62.7 s`). On a type B/C revision, the `rebuild` job in `watch.yml` rebuilds the bundle, runs the checks in `hts/rev_verify.py`, and stages the result as a draft release; publishing stays a manual step, and type A revisions are not rebuilt unless the job is started by hand. The job has passed dry runs against past releases but has not yet run on a real type B/C revision. When the draft release (`<base version>-hts-<HTS release>`) is published, the jobs `rev`, `rev-pypi` and `rev-npm` in `.github/workflows/wheels.yml` publish the same bundle to PyPI (`zeiban-bundle`, `<base version>.post<n>`, for example `0.6.2.post2026024`) and npm (`zeiban`, `<base version>-hts.<n>`) directly via Trusted Publishing. Before that they check the sha256 and the HTS release of the bundle and run it through both packages. `pip install -U zeiban` picks the new bundle up as is; on npm use `npm install zeiban@latest` (a range such as `^0.6.2` in `package.json` does not move to a `-hts.` version by npm's rules). These jobs ran for real on the bundle for `2026HTSRev24` (a type A revision) on 2026-12-08. When a confirmed classification notice in the Customs Bulletin revokes or modifies a ruling that is in the reference database `zeiban-ref.sqlite`, the `triage` job in `bulletin.yml` (`hts/ref_revoke.py`) builds a copy without that ruling's rows and stages it as a draft release (`<base version>-ref-<bulletin issue>`); when the owner publishes it, the download lines in the README (URL, sha256, counts, size) are updated to that release on main and the notice's issue is closed. Issues for notices that change nothing in the release are closed right away. The model bundle and the training rows are corrected at the next retraining. A weekly job (`.github/workflows/ja-labels.yml`, `hts/ja_labels.py`) refetches Japan's tariff schedule from e-Gov and commits `hts/ja/hs6_ja.json` to main only when it changed and passes its checks (counts of chapters, headings and subheadings; the metadata fields; no fewer 6-digit codes of the latest US release with a Japanese name); otherwise it opens an issue and the table stays as it was. Every bundle build recreates the `label_ja` section from that table; a code missing from it gets an empty line, and the US build is never stopped for it.

**Packs are rebuilt without retraining** (`hts/split.py rebuild`, `hts/rev_verify.py pack`): on a revision only that country's pack is rebuilt, and the core stays as it is. The US uses `blend` from `rev_update.py` (carried over by code; new lines from the parent and the official text); for a trained EU pack (`q146`), surviving and renamed nodes keep their trained vectors (with `alpha8`/`alpha10` scaling), `node.bias`, disabled `doc_leaf`, and `calib2`, while added nodes are initialized with `blend` (parent + official text) and learned structure-prior biases (untrained `v0.8.0` packs fall back to the mean of US nodes under the same 6-digit code). The checks require the core to be the release's, the 6-digit answers and confidence to be identical to the previous pack's (with cores up to `v0.11.0`, for the EU only), and the native binary and WebAssembly to agree. Trials with old releases (US `2026HTSRev24 → 2026HTSRev5`, 86 leaves added and 179 removed), a rebuild from the same EU table (`tariff-eu.bin` identical byte for byte), and a simulated EU revision passed. A published draft release of a pack is published automatically to PyPI and npm as `zeiban-tariff-<country>` (`<base version>.post<n>` and `<base version>-hts.<n>` via Trusted Publishing); `pip install -U "zeiban[us]"` picks it up, and on npm use `npm install zeiban-tariff-us@latest`. Revisions of the `v0.7.x` one-file bundle still go to `zeiban-bundle` and the npm `zeiban`.

The 8- and 10-digit tree, row texts, duty rates and attributes are data in the packs, not weights; the nodes and names up to 6 digits are in the core (an HS revision that changes 6-digit codes needs the core and every pack rebuilt).

The packs of release `v0.11.0` were built from `2026HTSRev24` (US) and the table fetched on 2026-12-21 (EU); responses carry `htsRelease` `2026HTSRev24` and `XI-20261221`. The EU accuracy in this file was measured with the pack of the 2026-12-16 table (the new table only adds seven 10-digit lines, so it was not measured again). When a release changes product lines (US type B or C, or any change of the EU table), the `rebuild` job in `watch.yml` rebuilds that country's pack and stages it as a draft release once it passes the checks (publishing stays a manual step). The first real revision to go through this was the EU table of 2026-12-21 (`v0.10.0-hts-XI-20261221`); the current EU pack is that same file. The EU CN changes to its 2027 edition on 2027-01-01 (6 digits unchanged; 17 8-digit codes removed, 35 added); the January 2 watch is expected to stage a rebuilt EU pack.

## Strengths and limits

- **Strengths**: CPU-only offline execution (core `65.9 MB` plus a pack of about `6 MB`, about `118 MB` RAM, `0.12 s` median per item with AVX2), a core shared by all countries with a small pack per country, deterministic outputs, calibrated 6d/10d confidences, bilingual clarifying questions (at most 5 options, `diffLabel`, duty rate per option), a WebAssembly build, an optional SQLite FTS5 reference companion (`22.25 MB`), an HTS updater that needs no retraining, and full reporting of negative results.
- **Limits**: the EU 8 and 10 digits are trained only on the training side of UK rulings (top-1 `48.8%` at 8 digits and `47.1%` at 10 digits on held-out UK rulings; within a 6-digit code, 8 digits tie "always the last line" at `69.7%` and 10 digits reach `66.5%` vs `65.0%`; they remain meant to be settled by questions, the EU evaluation uses UK rulings rather than EU rulings such as EBTI, and the EU pack has no duty rates or units); for the US, top-1 10-digit is not filing-ready (`32.0%` on short e-commerce titles, `49.7%` on ruling-like text); `confidenceScore >= 0.9` at 10 digits is right `80.0%` of the time (`16/20`, short of `90%`); even at `sixDigitConfidence >= 0.9`, plastics/rubber, base metals and machinery/electrical goods are right only `0.41–0.78` of the time on post-training rulings (dev), and title-only ruling text reaches `81.4%`; packs exist for the US HTS and the EU CN/TARIC only (the core's 6 digits serve any country); the model does not read legal notes (use the `zeiban-ref.sqlite` companion to inspect them); basic duty columns only; about 1 s or more per item on CPUs without AVX2 and in single-threaded WebAssembly; the dynamic `int8` path can swap the top answer on about 1 item in 16 against FP32; ARM64 (Linux, macOS) takes about 3 times as long as AVX2 on x86-64 (about `0.3 s` median per item with the NEON kernels), and accuracy on the evaluation sets has not been measured there.

## Version history and what did not help

[CHANGELOG.en.md](CHANGELOG.en.md) lists what changed in each version, the comparisons with earlier versions measured at the time, how to use the bundles of earlier versions, and the experiments that did not meet the line set before measuring. The Japanese [CHANGELOG.md](CHANGELOG.md) is the complete record.

## License and attribution

- Code and the bundle (which contains weights) are under the Apache License 2.0 (`LICENSE`, `NOTICE`).
- The EU pack (`tariff-eu.json`, `tariff-eu.bin`) and the tables in `releases/eu/`: HM Revenue & Customs Trade Tariff (Northern Ireland edition, <https://www.trade-tariff.service.gov.uk/>). Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
- Optional reference companion `zeiban-ref.sqlite` (`NOTICE.ref-pack.txt`) bundles USITC `2026HTSRev22` legal notes (Public Domain) and non-reserved training rulings (`< 2025-10-01`) from `fklc/cbp-rulings-past-2012` under the MIT License (Copyright (c) 2026 Fatih Kilic).
- Training data of the word tables (since the release after `v0.11.0`): the European Commission's open data [European Binding Tariff Information (EBTI)](https://data.europa.eu/data/datasets/european-binding-tariff-information) (© European Union, 1995–2026; reuse is authorised provided the source is acknowledged; only decisions written in English were used, without tariff numbers and classification reasons), and the US customs rulings (CROSS) as distributed in one file by [AMCROSS](https://amcross.us/).
- The tariff schedule, the Customs Bulletin and the rulings are works of the US Government.
- The Japanese names are the text of the annex of Japan's Customs Tariff Act (Act No. 54 of 1910), obtained from e-Gov Law Search. Laws are not subject to copyright in Japan (Copyright Act, Article 13).
- Base model of the reader: [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) (Apache-2.0). All 24 text layers are used at mixed 2/4-bit (`L0, 1, 2, 23` 4-bit, `L3–22` 2-bit), fine-tuned, with the vocabulary reduced to 49,106 tokens (the `v0.3.0` bundle uses the first 6 layers at 4 bits). Upstream model card: "Deployments must adhere to the [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy)".
- Lexical index vocabulary/tokenizer and node-vector starting values (and the base of the reader in bundles up to `v0.2.x`): [`cl-nagoya/ruri-v3-30m`](https://huggingface.co/cl-nagoya/ruri-v3-30m) (Apache-2.0), built on [`sbintuitions/modernbert-ja-30m`](https://huggingface.co/sbintuitions/modernbert-ja-30m) (MIT).
- Data attributions: "CROSS Rulings HTS Dataset for Tariff Classification by Flexify.AI Inc. (https://www.flexify.ai)" (Apache-2.0, modified), Amazon ESCI (Apache-2.0), Shopify `product-catalogue` (Apache-2.0), [`fklc/cbp-rulings-past-2012`](https://huggingface.co/datasets/fklc/cbp-rulings-past-2012) (MIT), Japan Customs Advance Classification Ruling Cases (<https://www.customs.go.jp/>), HM Revenue & Customs Advance Tariff Rulings ([OGL v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/)), Budget-Lab-Yale/tariff-rate-tracker (`releases/LICENSE.Budget-Lab-Yale`, MIT). Part of training data was produced with Anthropic Claude Haiku 5.5 and Google Gemini Decision 1.

The answers of this model are a reference for classification. They are not legal advice and not a decision of a customs authority.

References: ATLAS (arXiv:2509.18400), HSCodeComp (arXiv:2510.19631), BMX (arXiv:2408.06643). The full list is in the [Japanese README](README.md#参考にした研究).
