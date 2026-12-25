---
license: apache-2.0
language:
- en
- ja
base_model: google/embeddinggemma-2
pipeline_tag: text-classification
tags:
- hts
- hs-code
- cn
- taric
- tariff-classification
- customs
---

# zeiban (税番)

A small model that predicts tariff codes from a product text (name, material, categories, description). One core gives the code up to 6 digits (the HS subheading, shared internationally); 8 and 10 digits come from a tariff pack per country. There are two packs: the US Harmonized Tariff Schedule (HTS, 10 digits) and the EU tariff (CN 8 digits, TARIC 10 digits). It runs on CPU only, with no LLM and no network access at inference time.

- **24-layer mixed 2/4-bit reader (`g24m`)**: all 24 text layers of `google/embeddinggemma-2` (hidden 512, 4 heads; layers `0, 1, 2, 23` at 4-bit, remaining 20 layers at 2-bit in `k128_v1` layout).
- **Compact & local**: a `63.2 MB` core (`zeiban.bin`, `63,233,845` bytes) plus the packs you need (US `4.2 MB`, EU `3.1 MB`); about `140 MB` peak resident memory (`VmHWM`), median `0.13 s` / p95 `0.44 s` per item on x86-64 CPUs with AVX2 and about `0.3 s` on ARM64 with NEON (Rust `int8` runtime).
- **Word tables (new in `v0.12.0`)**: small tables that score codes directly from the words in the text, added to the reader's scores. The reader itself is unchanged.
- **Choose the country**: `"tariff"` in the request picks `"us"` or `"eu"`; a list (`["us", "eu"]`) returns both in one call. Without a pack, it answers up to 6 digits.
- **Packages**: `pip install zeiban` (the native binary and the core; no PyTorch) answers up to 6 digits; add `zeiban[us]`, `zeiban[eu]` for the packs. `npm install zeiban` (native binary or WebAssembly) with `zeiban-tariff-us`, `zeiban-tariff-eu`.
- **Product photos (optional)**: with the photo pack (`vision.json`, `vision.bin`, `36.2 MB`; `zeiban[vision]` in pip, `zeiban-vision` in npm), the native binary uses a photo together with the text. It helps when the text is only a short product name (6 digits on 650 held-out e-commerce products: `0.406` → `0.483`; with a description `0.505` → `0.546`). The Python runtime `zeiban.py` does not read photos. [Details](https://github.com/ikenokazuki/zeiban/blob/main/README.en.md#adding-a-photo).
- **Guided bilingual questions (default `"questionMode": "guided"`)**: attribute → 6-digit heading → 10-digit leaf (for the EU, 8 digits → 10 digits after the 6), <=5 options per question, EN/JA prompts & labels. When no option fits, **"none of these"** (`noneOfThese`) moves on to the next candidates. A tree-split mode is available via `"questionMode": "prefix"`.
- **Optional SQLite FTS5 reference companion (`zeiban-ref.sqlite`, about `22 MB`)**: offline BM25 search over MIT-licensed CBP rulings (`< 2025-10-01`) and `117` USITC legal notes via stdlib-only `zeiban_ref.py`.
- **English and Japanese input**, read by one multilingual reader. The core decides the 6 digits, so they are the same for every country.
- **Japanese names up to 6 digits**: `descriptionJa` on `hsCode` and `alternates`, and `labelJa` / `diffLabelJa` on the 6-digit options, in the official wording of the annex of Japan's Customs Tariff Act (e-Gov Law Search; no machine translation). The 8- and 10-digit lines stay English.
- **Tariff releases pinned**: US `2026HTSRev24`, EU `XI-20261221` (the Northern Ireland edition of the HMRC Trade Tariff, fetched 2026-12-21). On a revision only that country's pack is rebuilt, without retraining. Every response carries `htsRelease`.

Code, the Rust runtime (`zeiban-linux-x86_64`), the SIMD128 WebAssembly build (`zeiban.wasm`), and the full write-up (data, training, evaluation, negative results) are on GitHub: <https://github.com/ikenokazuki/zeiban> ([README in English](https://github.com/ikenokazuki/zeiban/blob/main/README.en.md); the complete write-up is the [Japanese README](https://github.com/ikenokazuki/zeiban/blob/main/README.md); what changed in each version is in the [changelog](https://github.com/ikenokazuki/zeiban/blob/main/CHANGELOG.en.md); how the core and the packs work is in [docs/architecture.en.md](https://github.com/ikenokazuki/zeiban/blob/main/docs/architecture.en.md)).

> **Read this first.**
>
> - **EU 8 and 10 digits are still meant to be settled by questions.** On held-out UK rulings, top-1 without questions is `67.5%` at 8 digits (`82.0%` in top 5) and `66.2%` at 10 digits (`81.7%` in top 5; `76.7%` at 6 digits), but some of those items closely resemble a ruling used in training. On 68 EU rulings issued after the training data it is `50.0%` at 8 digits, `51.1%` at 10 digits and `66.2%` at 6 digits. After the 6 digits, answering the 8- and 10-digit questions correctly always reaches the 10 digits (`1.1` questions on average, at most `4`). The EU pack has no duty rates or units.
> - Even for the US, the top-1 10-digit code is not accurate enough to file a customs entry as is. Use the 6-digit code, calibrated confidence, alternates, and the guided questions (answering them correctly raises main English 10-digit accuracy from `39.2%` to `76.8%` in <=3 turns with ~`4.4` options/turn).
> - Read the confidence mainly at 6 digits: `sixDigitConfidence >= 0.9` is given to `149` of `720` test items and is right `95.3%` of the time. At 10 digits, `confidenceScore >= 0.9` is given to `12` of `622` items and is right `83.3%` of the time.
> - This is not legal advice or a customs ruling. Duty rates are the basic columns of the US tariff schedule and do not include additional duties.
> - The current version is `v0.12.0`. Earlier versions are at revisions `v0.11.0`, `v0.10.0`, `v0.9.0`, `v0.8.2`, `v0.8.0`, `v0.7.0`, `v0.6.2`, `v0.6.1`, `v0.6.0`, `v0.5.1`, `v0.5.0`, `v0.4.0`, and `v0.2.1` (one-file US bundles; `v0.2.1`: `61.0 MB`, `6–36 ms`); `v0.3.0` is on GitHub Releases only.

## Use with Python

The simplest way is the pip package, which ships the native binary and the core and needs no PyTorch:

```sh
pip install "zeiban[us,eu]"
```

```python
from zeiban import Zeiban

with Zeiban() as z:
    r = z.classify({"name": "Womens tote bag", "material": "cotton canvas", "tariff": "us"})
    print(r["hsCode"]["code"], r["sixDigit"], r["dutyRate"]["general"])
```

The files in this repository also include a reference implementation in PyTorch and NumPy (`zeiban.py`), used below. It reads the core and the packs in its folder (and in the folders of `ZEIBAN_TARIFFS`). This folder holds two packs, so pick one with `tariff` in the request (without it, the request is refused):

```sh
pip install numpy torch tokenizers huggingface_hub
```

```python
import sys
from huggingface_hub import snapshot_download

d = snapshot_download("ikeno-ada/zeiban")
sys.path.insert(0, d)
from zeiban import Zeiban
from zeiban_ref import ZeibanRef  # optional stdlib-only reference helper

z = Zeiban(d)
item = {"name": "Womens tote bag", "material": "cotton canvas"}
r = z.classify({**item, "tariff": "us"})
print(r["hsCode"]["code"], r["sixDigit"], r["dutyRate"]["general"])   # 4202921500 420292 6.3%

r_both = z.classify({**item, "tariff": ["us", "eu"]})
print(r_both["sixDigit"], {k: v["hsCode"]["code"] for k, v in r_both["tariffs"].items()})

# Optional: enrich with USITC legal notes & MIT CBP precedent rulings
with ZeibanRef(f"{d}/zeiban-ref.sqlite") as ref:
    enriched = ref.enrich(item, r)
    print(len(enriched["reference"]["legalNotes"]), len(enriched["reference"]["precedents"]))

r_ja = z.classify({"name": "メンズ 半袖 Tシャツ", "material": "綿100% ニット", "tariff": "us"})
print(r_ja["hsCode"]["code"], r_ja["sixDigit"])
```

Input fields: `name` (required), `material`, `categories` (string or list), `description`, `tariff` (`"us"`, `"eu"`, or a list), `prefix` (2/4/6/8/10 digits), `attrs` (`{"material": "textile_cotton"}`, etc.), `skip` (the `noneOfThese.skip` of a question, to get the next options), `questionMode` (`"guided"` default or `"prefix"`), `attrMode` (`"wsoft"` default / `"soft"` / `"hard"`), and `confirm` (`true` in `"prefix"` mode).

Response fields: `hsCode`, `sixDigit`, `confidenceScore`, `sixDigitConfidence`, `dutyRate`, `units` (units of quantity, in the official wording; US only), `alternates`, `questions`, `htsRelease`, `tariff`, `codes`, `scores`. A list in `tariff` gives `{"sixDigit", "sixDigitConfidence", "questions": [...], "tariffs": {"us": {…}, "eu": {…}}}`, where top-level `questions` is a unified 6-digit question before `prefix` reaches 6 digits (for `noneOfThese` flows; `[]` once settled, after which follow `tariffs.<name>.questions`).

The Python runtime executes the 24-layer reader in PyTorch (FP32) and the tree/BMX/calibration/guided questions in NumPy. Against the Rust binary with `ZEIBAN_FP32=1`, every field, text and question matched on `198` requests built from 15 development rows (US, EU, both, core only, and the `v0.7.0` bundle; max score difference `8.2e-05`). The default `AVX2 int8` path has up to `~0.2–0.3` score difference from 24-layer dynamic `int8` rounding boundaries. For lower memory and faster inference, use the pip or npm package, or the Rust binary or `zeiban.wasm` (with SIMD128) from the GitHub release with the files of this repository.

## Files (`v0.12.0`)

| File | Bytes | SHA-256 | Content |
|---|---:|---|---|
| `zeiban.bin` | 63,233,845 | `23fe7968bf5cdd1610fefe6e4070e72d760e27b3e8f8b79d1cefe62bc87504db` | Core: 24-layer mixed 2/4-bit reader (`k128_v1`), tree and node vectors up to 6 digits, BMX index, word tables, Japanese names for 2, 4 and 6 digits (`label_ja`); losslessly compressed except for the layers |
| `zeiban.json` | 84,342 | `b551d089549ec6336bf2e4116d0b2194a5902aac73e53eb4d6b64ed0bbcb8a8b` | Core manifest: confidence coefficients, the `treeId` the packs must match, and the packs' sha256 and release |
| `tariff-us.bin` | 4,196,960 | `0a47d362f2a34f291a69272b3a50bad807e313788f90fd7deb622f6038af47e6` | US pack (`2026HTSRev24`): 8- and 10-digit nodes, row texts, duty rates, units of quantity, 18-bit `leaf_attr`; losslessly compressed |
| `tariff-us.json` | 10,273 | `f991196b0f4e10e10f9d52d07bead35536e478f3d95a09ca4e70c6753f710587` | US pack manifest: `calib`/`calib2`, `attrSchema` (EN/JA prompts & options), the core weights it belongs to (`coreSha256`) |
| `tariff-eu.bin` | 3,133,202 | `965f050ab4aa56f6650777170e0e4e8cd113196865623b00475896dc37fd11f6` | EU pack (`XI-20261221`): CN 8-digit and TARIC 10-digit trained nodes and row texts (no duty rates or units); losslessly compressed |
| `tariff-eu.json` | 10,543 | `b7b0931330bfcef877f9aefb41f46a21931f0ddd3fdf68512ee3a5d276e4d7f3` | EU pack manifest: 8/10d confidence coefficients, structure priors, `coreSha256` |
| `vision.bin` | 36,143,808 | `248d6699f0f4efe45419e3f9ad5cdd30b6498c584b23e7f56022f1c53e0bc0e3` | Photo pack (optional): 4-bit SigLIP-2 Base vision tower and a head for the five tariff levels, losslessly compressed |
| `vision.json` | 34,524 | `332436cbac59476249150ebbfcfde47f6420e1ec9168685e676906f9582f26ca` | Photo pack manifest: fusion coefficients, the core it belongs to, a CRC-32 per section |
| `tokenizer.json` | 2,408,485 | `ff97e8fa28339d8c7c464f1d7acc39ff6ffb3b7899bdba24ed2f23dfb9545fc5` | Reader BPE tokenizer |
| `bmx-tokenizer.json` | 6,724,873 | `0a94ac9a0a02c067bdef25b72ae9f4ee33f48f552e55988d444f6d25eeb1d062` | Lexical BMX tokenizer |
| `zeiban.py` | — | — | Python reference runtime (torch FP32 reader + numpy scoring & guided questions) |
| `zeiban_ref.py` | — | — | Optional stdlib-only SQLite FTS5 client/CLI for `zeiban-ref.sqlite` |
| `zeiban-ref.sqlite` | — | — | Optional companion DB: `117` USITC legal notes (PD) + MIT CBP rulings (`< 2025-10-01`), without the rulings revoked or modified in the Customs Bulletin. The same file as the latest `-ref-` release on GitHub (replaced here when a new one is published; its release lists the size and SHA-256) |
| `NOTICE.ref-pack.txt` | 1,567 | `b65971d8da1973f80a7adedc11943916b84ea608c03bf3ff23304866219f5c5a` | Attribution & MIT license text for `zeiban-ref.sqlite` |

The core, packs and tokenizers are the same as the GitHub release `v0.12.0`. The native binary takes this folder as it is.

## Held-out accuracy

Test items are scored once after a version is frozen; the numbers below are those of `v0.12.0`. First answers on ruling-like text and e-commerce titles have not improved over `v0.11.0` (together `0.393` → `0.377` at 10 digits; 95% interval of the difference `−4.4` to `+1.1` points, which missed the line of `−1` point set before scoring). Post-training rulings (6 digits `0.636` → `0.673`), Japanese customs answers, official descriptions and EU rulings did improve ([changelog](https://github.com/ikenokazuki/zeiban/blob/main/CHANGELOG.en.md#v0120)).

| Benchmark | 0-turn 10d | 0-turn 6d | Top-5 (10d / 6d) | Follow `ask`, 3q (avg q) | Always ask, 3q (avg q) |
|---|---:|---:|---|---:|---:|
| ATLAS ruling-like (`145` no-near-dups) | `0.476` | `0.600` | `0.676` / `0.814` | `0.731` (`1.33` q) | **`0.745`** (`1.92` q) |
| HSCodeComp e-commerce (`422`) | `0.308` | `0.474` | `0.602` / `0.716` | `0.699` (`1.49` q) | **`0.791`** (`2.13` q) |
| Everyday goods (`Sora`, `98`) | — | `0.949` | — / `1.000` | `1.000` (`0.60` q) | **`1.000`** (`1.13` q) |
| Main English measure (mean 10d) | `0.392` | — | — | `0.715` | **`0.768`** `[0.726, 0.808]` |
| Post-training rulings (name + description, `1,291`) | `0.520` | `0.673` | `0.767` / `0.842` | `0.782` (`1.20` q) | **`0.851`** (`1.95` q) |

A question has about **`4.4`** options on average. The flows above do not use "none of these".

**Japanese**: Japan Customs rulings (`1,788` held-out test items, 6-digit labels):
Product name only **`0.761`** (`v0.11.0`: `0.740`), Name + summary **`0.864`** (`0.855`), Facts only **`0.708`** (`0.691`, `1,787` items).

**EU**: UK advance tariff rulings kept out of training, whose code has the same number and path wording in the UK and Northern Ireland tariffs (`283` at 8 digits, `278` at 10 digits). Top-1 without questions: 6 digits **`0.767`**, 8 digits (CN) **`0.675`** (top-5 `0.820`), 10 digits (TARIC) **`0.662`** (top-5 `0.817`). Some of these rulings closely resemble a training ruling; the 257 items without one (here and in the development EU rulings) reach `0.654` / `0.541` / `0.538`. EU rulings (EBTI, in English) issued after the training data, `68` items: 6 digits **`0.662`**, 8 digits **`0.500`**, 10 digits **`0.511`** (`47` items). With the questions answered correctly, `100%` reach the right 8 and 10 digits (`1.1` questions on average, at most `4`). A UK ruling is the UK customs' decision; EU customs need not put the same goods under the same code.

### Confidence

| Held-out set | Items with `sixDigitConfidence >= 0.9` (accuracy) |
|---|---|
| Test sets (`ATLAS` + `HSCodeComp` + `Sora`, `720`) | **`149`** (`95.3%`) |
| Post-training rulings (name + description, `1,291` rows) | **`289`** (`92.4%`) |
| Japan Customs (name + summary, `1,788`) | **`889`** (`98.4%`) |
| UK rulings, EU pack (`283`) | **`94`** (`91.5%`) |

At 10 digits, `confidenceScore >= 0.9` is given to `12` of `622` US test items (`83.3%`) and `80` post-training ruling rows (`97.5%`).

## Limits

- Top-1 10-digit predictions are not filing-ready; inspect `sixDigit`, calibrated confidence, alternates, and the guided questions.
- The EU 8 and 10 digits are still meant to be settled by questions. They are trained on UK and EU rulings in English, and first answers are right about half the time on EU rulings issued after the training data.
- At 10 digits, `confidenceScore >= 0.9` reached `83.3%` (`10/12`) on US test items (`< 90%`) and the `0.7–0.9` band on e-commerce titles is `66.7%`.
- A high 6-digit confidence is uneven across kinds of goods: at `sixDigitConfidence >= 0.9`, plastics and rubber, leather, wood and paper, and base metals are right only `0.79–0.85` of the time (`95.0%` over all `8,742` items scored), and title-only ruling text reaches `82.6%`. Check such goods with the alternates and the guided questions.
- About 1 s or more per item without AVX2 (`portable` / single-thread WASM).
- Packs exist for the US HTS and the EU CN/TARIC only (the core's 6 digits serve any country); basic US duty columns only; the model does not read tariff notes as text (use the optional `zeiban-ref.sqlite` companion to browse legal notes and precedents).

## Data and attribution

- US tariff schedule: US International Trade Commission (`2026HTSRev24`, work of the US Government).
- EU tariff (the EU pack `tariff-eu.json`, `tariff-eu.bin`): HM Revenue & Customs Trade Tariff, Northern Ireland edition (<https://www.trade-tariff.service.gov.uk/>). Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
- Japanese tariff names: the annex of Japan's Customs Tariff Act (Act No. 54 of 1910), from e-Gov Law Search (the version in force from 2026-06-01). Laws are not subject to copyright in Japan (Copyright Act, Article 13).
- Base model of the reader: [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) (Apache-2.0). Fine-tuned 24 text layers, mixed 2/4-bit quantized (`L0,1,2,23` 4-bit; `L3–22` 2-bit), vocabulary reduced to 49,106 tokens; deployments must adhere to the [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy).
- Base model of the photo pack: the vision tower of [`google/siglip2-base-patch16-224`](https://huggingface.co/google/siglip2-base-patch16-224) (Apache-2.0), fine-tuned on `Shopify/product-catalogue` photos and texts and quantized to 4 bits.
- Lexical index vocabulary/tokenizer and node-vector starting values: [`cl-nagoya/ruri-v3-30m`](https://huggingface.co/cl-nagoya/ruri-v3-30m) (Apache-2.0), built on `sbintuitions/modernbert-ja-30m` (MIT).
- "CROSS Rulings HTS Dataset for Tariff Classification by Flexify.AI Inc. (https://www.flexify.ai)" (Apache-2.0, with changes).
- [`fklc/cbp-rulings-past-2012`](https://huggingface.co/datasets/fklc/cbp-rulings-past-2012) (MIT): training split (`< 2025-10-01`) used for training and redistributed in optional `zeiban-ref.sqlite` (`NOTICE.ref-pack.txt`).
- Product texts from Amazon ESCI and `Shopify/product-catalogue` (Apache-2.0), labelled with an LLM. US CBP rulings rewritten into product texts with an LLM.
- Word tables (since `v0.12.0`), trained on the data above and on: the European Commission's open data [European Binding Tariff Information (EBTI)](https://data.europa.eu/data/datasets/european-binding-tariff-information) (© European Union, 1995–2026; reuse authorised provided the source is acknowledged; decisions written in English only, without tariff numbers and classification reasons); US customs rulings (CROSS) from [AMCROSS](https://amcross.us/); Tariff Concession Orders of Australia (Australian Government Department of Home Affairs, [CC BY 3.0 AU](https://creativecommons.org/licenses/by/3.0/au/)); New Zealand's Consolidated List of Approvals (this work is based on/includes New Zealand Customs data which is licensed by New Zealand Customs Service for re-use under the [Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/)); Regulation (EU) 2021/2278 and the European Commission's 2026 list of classification regulations (© European Union, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)); chapter 99 and the 2014 alphabetical index of the HTS (works of the US Government); search terms of the UK Trade Tariff (Open Government Licence v3.0); and Tokuhn — <https://tokuhn.com> — Dataset: TSMPD-US-Public v1.0 ([ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/)).
- Japan Customs Advance Classification Ruling Cases (<https://www.customs.go.jp/>); UK HMRC Advance Tariff Rulings ([Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/)).
- See `NOTICE`, `NOTICE.ref-pack.txt`, and `LICENSE`.

## 日本語の説明

商品の文（品名・素材・分類・説明）から、関税の番号を出す小さなモデル。1 つのコアが 6 桁（国際共通の HS）までを出し、8・10 桁は国ごとの小包が出す。小包は、米国の関税率表（HTS、10 桁）と EU の関税表（CN 8 桁・TARIC 10 桁）の 2 つ。要求の `tariff` で国を選ぶ（`["us", "eu"]` で両方。6 桁確定前はトップレベルの `questions` に複数国統合の 6 桁質問を返す）。CPU だけで動き、実行時に LLM もネットワークも使わない。コード・校正済み確度・代わりの候補・基本の税率（米国だけ）に、日英の文つきの確認の質問（属性 → 6 桁 → 10 桁。EU は 6 桁のあと 8 桁 → 10 桁。各問 5 択まで。合わないときは「どれでもない」で次の候補へ）を付けて返す。EU の 8・10 桁は、英国と EU の税関の裁定で学習している（質問なしの 1 位は、英国の裁定の取り分けで 8 桁 `67.5%`・10 桁 `66.2%`、学習よりあとに出た EU の裁定 68 件で `50.0%`・`51.1%`。質問に正しく答えると必ず 10 桁に届く。平均 1.1 問）。6 桁はコアが決めるので、どの国を選んでも同じ（日本の税関の事前教示のテスト用では、品名だけの 6 桁が `0.761`）。応答には、数量の単位（`units`。米国だけ）と、6 桁までの日本語の品名（関税定率法の別表の文のまま。`descriptionJa`・`labelJa`）も付く。いまの版は `v0.12.0`（`v0.11.0`・`v0.10.0`・`v0.9.0`・`v0.8.2`・`v0.8.0` や `v0.7.0` までの 1 つの一式は、同じ名前のリビジョンにある）。くわしくは <https://github.com/ikenokazuki/zeiban>（版ごとの変更は `CHANGELOG.md`）。
