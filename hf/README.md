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
- **Compact & local**: a `65.9 MB` core (`zeiban.bin`, `65,895,496` bytes) plus the packs you need (US `6.3 MB`, EU `5.8 MB`); about `118 MB` peak resident memory (`VmHWM`), median `0.12 s` / p95 `0.45 s` per item on x86-64 CPUs with AVX2 and about `0.3 s` on ARM64 with NEON (Rust `int8` runtime).
- **Choose the country**: `"tariff"` in the request picks `"us"` or `"eu"`; a list (`["us", "eu"]`) returns both in one call. Without a pack, it answers up to 6 digits.
- **Packages**: `pip install zeiban` (the native binary and the core; no PyTorch) answers up to 6 digits; add `zeiban[us]`, `zeiban[eu]` for the packs. `npm install zeiban` (native binary or WebAssembly) with `zeiban-tariff-us`, `zeiban-tariff-eu`.
- **Product photos (optional)**: with the photo pack (`vision.json`, `vision.bin`, `36.2 MB`; `zeiban[vision]` in pip, `zeiban-vision` in npm), the native binary uses a photo together with the text. It helps when the text is only a short product name (6 digits on 650 held-out e-commerce products: `0.386` → `0.480`; with a description `0.511` → `0.526`, within the noise). The Python runtime `zeiban.py` does not read photos. [Details](https://github.com/ikenokazuki/zeiban/blob/main/README.en.md#adding-a-photo).
- **Guided bilingual questions (default `"questionMode": "guided"`)**: attribute → 6-digit heading → 10-digit leaf (for the EU, 8 digits → 10 digits after the 6), <=5 options per question, EN/JA prompts & labels. When no option fits, **"none of these"** (`noneOfThese`) moves on to the next candidates. A tree-split mode is available via `"questionMode": "prefix"`.
- **Optional SQLite FTS5 reference companion (`zeiban-ref.sqlite`, about `22 MB`)**: offline BM25 search over MIT-licensed CBP rulings (`< 2025-10-01`) and `117` USITC legal notes via stdlib-only `zeiban_ref.py`.
- **English and Japanese input**, read by one multilingual reader. The core decides the 6 digits, so they are the same for every country.
- **Japanese names up to 6 digits**: `descriptionJa` on `hsCode` and `alternates`, and `labelJa` / `diffLabelJa` on the 6-digit options, in the official wording of the annex of Japan's Customs Tariff Act (e-Gov Law Search; no machine translation). The 8- and 10-digit lines stay English.
- **Tariff releases pinned**: US `2026HTSRev24`, EU `XI-20261221` (the Northern Ireland edition of the HMRC Trade Tariff, fetched 2026-12-21). On a revision only that country's pack is rebuilt, without retraining. Every response carries `htsRelease`.

Code, the Rust runtime (`zeiban-linux-x86_64`), the SIMD128 WebAssembly build (`zeiban.wasm`), and the full write-up (data, training, evaluation, negative results) are on GitHub: <https://github.com/ikenokazuki/zeiban> ([README in English](https://github.com/ikenokazuki/zeiban/blob/main/README.en.md); the complete write-up is the [Japanese README](https://github.com/ikenokazuki/zeiban/blob/main/README.md); what changed in each version is in the [changelog](https://github.com/ikenokazuki/zeiban/blob/main/CHANGELOG.en.md); how the core and the packs work is in [docs/architecture.en.md](https://github.com/ikenokazuki/zeiban/blob/main/docs/architecture.en.md)).

> **Read this first.**
>
> - **EU 8 and 10 digits are still meant to be settled by questions.** The EU pack's 8- and 10-digit nodes and structure priors (`Other` and last-branch) are trained on the training side of UK rulings (with the core frozen and the cross-country 8/10-digit `doc_leaf` BMX disabled). On held-out UK rulings, top-1 without questions is `48.8%` at 8 digits (`74.6%` in top 5) and `47.1%` at 10 digits (`72.3%` in top 5; `70.0%` at 6 digits; `v0.8.0`: `46.6%` / `41.4%`). After the 6 digits, answering the 8- and 10-digit questions correctly always reaches the 10 digits (`1.2` questions on average, at most `7`). The EU pack has no duty rates or units.
> - Even for the US, the top-1 10-digit code is not accurate enough to file a customs entry as is. Use the 6-digit code, calibrated confidence, alternates, and the guided questions (answering them correctly raises main English 10-digit accuracy from `40.8%` to `76.0%` in <=3 turns with ~`4.3` options/turn).
> - Read the confidence mainly at 6 digits: `sixDigitConfidence >= 0.9` is given to `146` of `720` test items and is right `95.2%` of the time. At 10 digits, `confidenceScore >= 0.9` is given to `20` of `622` items and is right `80.0%` of the time.
> - This is not legal advice or a customs ruling. Duty rates are the basic columns of the US tariff schedule and do not include additional duties.
> - The current version is `v0.11.0`. Earlier versions are at revisions `v0.10.0`, `v0.9.0`, `v0.8.2`, `v0.8.0`, `v0.7.0`, `v0.6.2`, `v0.6.1`, `v0.6.0`, `v0.5.1`, `v0.5.0`, `v0.4.0`, and `v0.2.1` (one-file US bundles; `v0.2.1`: `61.0 MB`, `6–36 ms`); `v0.3.0` is on GitHub Releases only.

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

The Python runtime executes the 24-layer reader in PyTorch (FP32) and the tree/BMX/calibration/guided questions in NumPy. Against the Rust binary with `ZEIBAN_FP32=1`, every field, text and question matched on 200 requests built from 15 development rows (US, EU, both, core only, and the `v0.7.0` bundle; max score difference `8.2e-05`). The default `AVX2 int8` path has up to `~0.2–0.3` score difference from 24-layer dynamic `int8` rounding boundaries. For lower memory and faster inference, use the pip or npm package, or the Rust binary or `zeiban.wasm` (with SIMD128) from the GitHub release with the files of this repository.

## Files (`v0.11.0`)

| File | Bytes | SHA-256 | Content |
|---|---:|---|---|
| `zeiban.bin` | 65,895,496 | `8d116e78cf698f422413acaf9dbe06df6e3f9563d5ebf1e66b0221ca3e0631fc` | Core: 24-layer mixed 2/4-bit reader (`k128_v1`), tree and node vectors up to 6 digits, BMX index, Japanese names for 2, 4 and 6 digits (`label_ja`); index, token embeddings and names losslessly compressed |
| `zeiban.json` | 81,874 | `88c3ef1dc0ed012816c713d2330ebe3071110427fba5435531cdc3f773476b28` | Core manifest: confidence coefficients, the `treeId` the packs must match, and the packs' sha256 and release |
| `tariff-us.bin` | 6,344,856 | `a2283380470beada63974b06710f8a488c165cd73ab9c5fa8d9275348868e77f` | US pack (`2026HTSRev24`): 8- and 10-digit nodes, row texts, duty rates, units of quantity, 18-bit `leaf_attr` |
| `tariff-us.json` | 11,756 | `f42fc44f600afc942dd370475957f091533cfb5583f3c50fb03bff22d0f851c5` | US pack manifest: `calib`/`calib2`, `attrSchema` (EN/JA prompts & options) |
| `tariff-eu.bin` | 5,836,496 | `599fc9cb3d0ab67087d6f70f2a7c4f8964defcd4728cfa4ada2a8a1e8686e196` | EU pack (`XI-20261221`): CN 8-digit and TARIC 10-digit trained nodes and row texts (no duty rates or units) |
| `tariff-eu.json` | 12,120 | `cd4dce52a4d101b3b6b1cf2b75d0a007d66ab076a07eb68233b7f7a68d03a642` | EU pack manifest: refitted 8/10d confidence coefficients, structure priors |
| `vision.bin` | 36,143,808 | `248d6699f0f4efe45419e3f9ad5cdd30b6498c584b23e7f56022f1c53e0bc0e3` | Photo pack (optional): 4-bit SigLIP-2 Base vision tower and a head for the five tariff levels, losslessly compressed |
| `vision.json` | 30,836 | `d9930a85b1d623b40a0708ff5112650b6c92115c2bacd5ead91affcb7f09931f` | Photo pack manifest: fusion coefficients, the core it belongs to, a CRC-32 per section |
| `tokenizer.json` | 2,408,485 | `ff97e8fa28339d8c7c464f1d7acc39ff6ffb3b7899bdba24ed2f23dfb9545fc5` | Reader BPE tokenizer |
| `bmx-tokenizer.json` | 6,724,873 | `0a94ac9a0a02c067bdef25b72ae9f4ee33f48f552e55988d444f6d25eeb1d062` | Lexical BMX tokenizer |
| `zeiban.py` | — | — | Python reference runtime (torch FP32 reader + numpy scoring & guided questions) |
| `zeiban_ref.py` | — | — | Optional stdlib-only SQLite FTS5 client/CLI for `zeiban-ref.sqlite` |
| `zeiban-ref.sqlite` | — | — | Optional companion DB: `117` USITC legal notes (PD) + MIT CBP rulings (`< 2025-10-01`), without the rulings revoked or modified in the Customs Bulletin. The same file as the latest `-ref-` release on GitHub (replaced here when a new one is published; its release lists the size and SHA-256) |
| `NOTICE.ref-pack.txt` | 1,567 | `b65971d8da1973f80a7adedc11943916b84ea608c03bf3ff23304866219f5c5a` | Attribution & MIT license text for `zeiban-ref.sqlite` |

The core, packs and tokenizers are the same as the GitHub release `v0.11.0`. The native binary takes this folder as it is.

## Held-out accuracy

Test items are scored once after a version is frozen. Turn-0 English US answers and confidence of `v0.8.0`–`v0.11.0` are identical to `v0.7.0` (`v0.9.0` updated Stage-2 `heading6` ordering to `sum6` and added multi-tariff top-level `questions`, evaluated on development sets only), so the English test items were not scored again; the numbers below are those of `v0.7.0`.

| Benchmark | 0-turn 10d | 0-turn 6d | Top-5 (10d / 6d) | Follow `ask`, 3q (avg q) | Always ask, 3q (avg q) |
|---|---:|---:|---|---:|---:|
| ATLAS ruling-like (`145` no-near-dups) | `0.497` | `0.614` | `0.676` / `0.800` | `0.724` (`1.48` q) | **`0.752`** (`1.96` q) |
| HSCodeComp e-commerce (`422`) | `0.320` | `0.483` | `0.583` / `0.652` | `0.668` (`1.49` q) | **`0.768`** (`2.02` q) |
| Everyday goods (`Sora`, `98`) | — | `0.929` | — / `0.959` | `0.980` (`0.69` q) | **`0.990`** (`1.12` q) |
| Main English measure (mean 10d) | `0.408` | — | — | `0.696` | **`0.760`** `[0.719, 0.797]` |
| Post-training rulings (name + description, `1,403` / `1,291` 10d) | `0.490` | `0.623` | `0.722` (10d) | — | **`0.830`** (`1.92` q) |

A question has **`4.3–4.4`** options on average. The flows above do not use "none of these".

**Japanese**: Japan Customs rulings (`1,788` held-out test items, 6-digit labels; scored once with `v0.8.0`, because the core now decides the 6 digits for Japanese input):
Product name only **`0.740`** (`v0.7.0`: `0.695`), Name + summary **`0.855`** (`0.842`), Facts only **`0.691`** (`0.677`, `1,787` items).

**EU**: UK advance tariff rulings kept out of training, whose code has the same number and path wording in the UK and Northern Ireland tariffs (`283` at 8 digits, `278` at 10 digits). Top-1 without questions: 6 digits **`0.700`**, 8 digits (CN) **`0.488`** (top-5 `0.746`), 10 digits (TARIC) **`0.471`** (top-5 `0.723`; `v0.8.0`: `0.466` / `0.414`). With the questions answered correctly, `100%` reach the right 8 and 10 digits (`1.2` questions on average, at most `7`). A UK ruling is the UK customs' decision; EU customs need not put the same goods under the same code.

### Confidence

| Held-out set | Items with `sixDigitConfidence >= 0.9` (accuracy) |
|---|---|
| Test sets (`ATLAS` + `HSCodeComp` + `Sora`, `720`) | **`146`** (`95.2%`) |
| Post-training rulings (name + description, `1,403` rows) | **`329`** (`90.9%`) |
| Japan Customs (name + summary, `1,788`) | **`666`** (`98.5%`) |
| UK rulings, EU pack (`283`) | **`62`** (`88.7%`) |

At 10 digits, `confidenceScore >= 0.9` is given to `20` of `622` US test items (`80.0%`) and `94` post-training ruling rows (`92.6%`).

## Limits

- Top-1 10-digit predictions are not filing-ready; inspect `sixDigit`, calibrated confidence, alternates, and the guided questions.
- The EU 8 and 10 digits are trained only on the training side of UK rulings (within a 6-digit code, 8 digits match "always the last line" and 10 digits exceed it by `+1.5` points; they are still meant to be settled by questions); the EU evaluation uses UK rulings rather than EU rulings.
- At 10 digits, `confidenceScore >= 0.9` reached `80.0%` (`16/20`) on US test items (`< 90%`) and the `0.7–0.9` band on e-commerce titles is `54.2%`.
- A high 6-digit confidence is uneven across kinds of goods: at `sixDigitConfidence >= 0.9`, plastics/rubber, base metals and machinery/electrical goods are right only `0.41–0.78` of the time on post-training rulings (dev, out-of-fold), and title-only ruling text reaches `81.4%`. Check such goods with the alternates and the guided questions.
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
- Word tables (since the release after `v0.11.0`): the European Commission's open data [European Binding Tariff Information (EBTI)](https://data.europa.eu/data/datasets/european-binding-tariff-information) (© European Union, 1995–2026; reuse authorised provided the source is acknowledged; decisions written in English only, without tariff numbers and classification reasons), and US customs rulings (CROSS) from [AMCROSS](https://amcross.us/).
- Japan Customs Advance Classification Ruling Cases (<https://www.customs.go.jp/>); UK HMRC Advance Tariff Rulings ([Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/)).
- See `NOTICE`, `NOTICE.ref-pack.txt`, and `LICENSE`.

## 日本語の説明

商品の文（品名・素材・分類・説明）から、関税の番号を出す小さなモデル。1 つのコアが 6 桁（国際共通の HS）までを出し、8・10 桁は国ごとの小包が出す。小包は、米国の関税率表（HTS、10 桁）と EU の関税表（CN 8 桁・TARIC 10 桁）の 2 つ。要求の `tariff` で国を選ぶ（`["us", "eu"]` で両方。6 桁確定前はトップレベルの `questions` に複数国統合の 6 桁質問を返す）。CPU だけで動き、実行時に LLM もネットワークも使わない。コード・校正済み確度・代わりの候補・基本の税率（米国だけ）に、日英の文つきの確認の質問（属性 → 6 桁 → 10 桁。EU は 6 桁のあと 8 桁 → 10 桁。各問 5 択まで。合わないときは「どれでもない」で次の候補へ）を付けて返す。EU の 8・10 桁は、学習側の英国裁定で節ベクトルと重みを学習している（質問なしの 1 位は 8 桁 `48.8%`・10 桁 `47.1%`、上位 5 件 `74.6%` / `72.3%`。質問に正しく答えると必ず 10 桁に届く。平均 1.2 問）。6 桁はコアが決めるので、どの国を選んでも同じ（日本の税関の事前教示のテスト用では、品名だけの 6 桁が `0.740`）。応答には、数量の単位（`units`。米国だけ）と、6 桁までの日本語の品名（関税定率法の別表の文のまま。`descriptionJa`・`labelJa`）も付く。いまの版は `v0.10.0`（`v0.9.0`・`v0.8.2`・`v0.8.0` や `v0.7.0` までの 1 つの一式は、同じ名前のリビジョンにある）。くわしくは <https://github.com/ikenokazuki/zeiban>（版ごとの変更は `CHANGELOG.md`）。
