# How zeiban is put together

[日本語](architecture.md)

This document describes the "core plus tariff packs" layout used from v0.8.0. There are two tariffs: the US (HTS) and the EU (CN and TARIC). The [last section](#differences-from-v07x) lists what changed from the single-bundle layout of v0.7.x. The reader model itself (the 24-layer encoder), its training and the data sources are covered in the README under [How it works](../README.en.md#how-it-works) and [Data](../README.en.md#data).

## Overview

```
product text
   │
   ▼
core (zeiban.bin, zeiban.json; 72.5 MB) ── shared by every tariff
   reader (24 layers), tokenizers, lexical index (BMX), word tables,
   vectors and names (English, Japanese) of the 2-, 4- and 6-digit nodes,
   6-digit calibration (calib6)
   │
   ├─ no pack ─────────────→ answer up to 6 digits (HS subheading)
   ├─ tariff-us (2.8 MB) ──→ 10-digit US HTS code
   └─ tariff-eu (2.1 MB) ──→ 8-digit EU CN and 10-digit TARIC code
```

- The first 6 digits of a tariff schedule are the international HS, so the core holds them once. The 8- and 10-digit levels differ by country and live in one pack per tariff.
- All of the computation is in Rust (`rs/src/`, starting from `main.rs`). The same source is built as a native executable and as WebAssembly. The pip and npm packages wrap these.
- The input is text only. The base model, `google/embeddinggemma-2`, also reads images and audio (a 16-layer vision encoder and a 12-layer audio encoder), but zeiban retrains and uses only its 24 text layers; the vision and audio parts are not in the bundle.
- A request picks the tariff with `"tariff"`. **The core decides the 6 digits, so they are the same whichever tariff you pick, and also with no pack** (see [How the 6 digits are decided](#how-the-6-digits-are-decided)).

## Files

### Core (`zeiban.bin`, `zeiban.json`)

| Content | Sections | Approx. size (compressed) |
|---|---|---|
| Reader (24 layers; token embeddings; query projections) | `g.*` | 64 MB |
| Tokenizers (the reader's BPE, the lexical pieces, NFKC tables) | `g.tok.*`, `tok.*`, `nfkc.*` | 1.1 MB |
| Vectors of the 2-, 4- and 6-digit nodes (one byte per number; 96, 1,228 and 5,612 nodes) | `node`, `node.s` | 0.7 MB |
| [Word tables](#word-tables) (score the 2-, 4- and 6-digit nodes from the words in the text) | `w.*` | 3.5 MB |
| Names of the 2-, 4- and 6-digit nodes (English, Japanese) | `label`, `label_ja` | 0.2 MB |
| Lexical index (BMX; its documents are the 19,926 leaves of the US tree the model was trained on) | `bmx.*` | 3.4 MB |
| 2/4/6-digit path of each document; 6-digit codes | `doc_path`, `code6` | 0.02 MB |

Besides the section table, the manifest (`zeiban.json`) has:

- `treeId`: a fingerprint of the core's tree (sha256 of the 6-digit node codes and each document's path). A pack is loaded only when its `coreTreeId` equals this.
- Weights: a pack's `coreSha256` is the sha256 of the `zeiban.bin` it was built for (for a packed core, of the file before packing, `rawSha256`). A core with the same tree but other weights is refused. Packs up to `v0.11.0` do not have this field and are refused by a core that carries the `decode` mark.
- A request that needs a pack that does not match gets an error.
- `decode` (`"hs6"`): the mark that the core decides the 6 digits. With it, every tariff's 6 digits come from the 2-, 4- and 6-digit levels alone (see [How the 6 digits are decided](#how-the-6-digits-are-decided)).
- `calib6`: the 6-digit calibration (see [Confidence](#confidence)).
- `lamLong` (`{"terms": 20, "mul": 1.5}`): the multiplier on the lexical-match weight for longer texts (step 4 of "From text to answer" below).
- `words`: the settings of the [word tables](#word-tables). A bundle without this field has no word tables.
- `tariffs`: for each pack, the release and the sha256 of its manifest, checked when a pack is downloaded. Written at release time by `hts/split.py pin`.

### Compression (`format: 5` in the manifest, since `v0.14.0`)

The released files are compressed without changing any answer (core `107.9` → `72.5 MB`, US pack `8.6` → `2.8 MB`, EU pack `7.7` → `2.1 MB`). Every form is lossless. The original values are restored at load, except for the token embeddings, which are unpacked when a token is used.

| Content (core and both packs) | Before → after | Form and use |
|---|---|---|
| Weights of the reader's layers and the per-layer input matrix (`g.l<layer>.*`, `g.ple`) | 68.16 → 52.90 MB | the 4-bit codes one by one with a table-based ANS coder (`ans4`; the same idea as FSE in zstd). Frequent codes take fewer bits. One stream per 16,384 codes, unpacked in parallel |
| Token embeddings (`g.emb`) | 12.53 → 9.72 MB | one Huffman stream per token with one shared code table (`g.emb.len`, `g.emb.ptr`). Only the tokens in use are unpacked |
| Document numbers and counts of the index (`bmx.doc`, `bmx.tf`, `bmx.big` → `bmx.post`) | 11.44 → 3.13 MB | per term, the gaps between document numbers and the counts, with an ANS coder that switches its code by the values just before (`post4`). Scoring reads only the terms of the query, front to back |
| Node vectors (`node`, `node4`, `w.node4`) | 13.41 → 5.02 MB | each row is coded against the most similar earlier row (`near8`, `near4`). Rows of similar goods share most of their values |
| Merge rules of the tokenizer (`g.tok.merge`) | 1.69 → 0.15 MB | for each token, only the split with the longest left part (`splits`). The rest is rebuilt from the token list |
| Every other section (per-row scales, normalization, tokenizer tables, names, word tables, leaf tables, …) | 17.06 → 6.54 MB | zlib where it helps. The section table carries `codec: "zlib"` and the original size `raw`. Sections with `shuffle` (bytes per number) store the bytes of equal significance together |

- Loading takes about 0.35 s. Up to `v0.13.0` the reader's layers were stored as is and memory-mapped. In this form they are unpacked at load and kept in memory as 4-bit codes. Peak resident memory, long descriptions included, is about 151 MB with one pack and 155 MB with both (141 and 148 MB in `v0.13.0`).
- `hts/pack_core.py` builds this form and checks after writing that it unpacks to the original `.bin` files byte for byte. `unpack` restores the original form.
- `sha256` and `bytes` in a manifest describe the released file; `rawSha256` and `rawBytes` the file before compression.
- The native binary, WebAssembly, `py/zeiban.py` and the tools in `hts/` also read the original form and the earlier ones (`format: 2` and `3`). Earlier binaries cannot read this form: they stop at load and give no answer.

### Word tables

Since `v0.12.0`. Small tables that score the nodes directly from the words in the text (the `w.*` sections and `words` in the manifest). Their scores are added to the reader's.

- **Terms**: the text is normalized (NFKC, lower case, accented letters to base letters: `é` → `e`, `ß` → `ss`). The terms are single words, pairs of adjacent words, the first five and last five letters of words with seven or more letters, and the two- and three-character pieces of Japanese runs. A term is looked up by the top 24 bits of its CRC-32; the terms themselves are not in the bundle.
- **Text vector**: `h = 8 Σ w v ÷ √(Σ w²)`, where `v` is the term's 128-dimensional vector and `w` its rarity (idf, doubled for terms in the title). Terms missing from the tables count only in the denominator, so a text with many unknown words gets smaller scores.
- **Node scores**: node vector · `h` + a constant. The 2-, 4- and 6-digit nodes are in the core, the 8- and 10-digit nodes in each tariff pack. `h` does not depend on the tariff, so adding a country only adds nodes to its pack.
- **Weight**: `words.w` in the manifest, one for the core and one for each pack.
- **Storage**: the 40,000 terms that matter most have a 2-bit vector of 128 dimensions (about 35 bytes each after compression). Each of the other 498,000 terms points to one node or prototype vector with a strength (about 3 bytes each).
- **Training** runs on a CPU, separately from the reader, whose weights stay as they are. The data is listed in the [README](../README.en.md#data).
- `hts/words.py` writes the tables. A schedule revision carries the 8- and 10-digit nodes over by code; a new code gets the mean of its siblings under the same 8 digits, or else the same 6 digits (`carry_words` in `hts/split.py`).

### Tariff packs (`tariff-<name>.json`, `tariff-<name>.bin`)

| Content | Section or manifest field |
|---|---|
| Vectors of the 8- and 10-digit nodes (4-bit) | `node4`, `node4.n` |
| Names of the 8- and 10-digit nodes | `label` |
| The 8- and 10-digit nodes of the [word tables](#word-tables) | `w.node4`, `w.node.s`, `w.node.b`, manifest `words` |
| Leaves (10-digit codes) and each leaf's 5-level path (the 2/4/6-digit entries are core node numbers) | `leaves`, `leaf_path` |
| Duty rates and units of quantity (where the schedule has them) | `duty`, `leaf_duty`, `units`, `leaf_units` |
| Attribute table (for attribute questions) | `leaf_attr`, manifest `attrSchema` |
| Calibration (the 8- and 10-digit levels, and every level of a call with `prefix`) | manifest `calib`, `calib2`, `calibPrefix` |
| Question form (EU only) | manifest `decode`: `"hs6"` (asks the 8 digits first once the 6 digits are settled; in a bundle whose core has no mark, it also means that the core decides the 6 digits) |
| Trained biases and metadata for 8 and 10 digits (EU only) | section `node.bias`, manifest `q146` (`nodeBias` on earlier untrained packs) |
| Mapping from index documents to this tariff's leaves (EU only) | `doc_leaf` (all `0xFFFF` from `v0.8.2` to disable 8/10-digit BMX) |
| Schedule version | manifest `htsRelease` (returned as `htsRelease`) |

| | US `tariff-us` | EU `tariff-eu` |
|---|---|---|
| Source | USITC Harmonized Tariff Schedule | HMRC Trade Tariff API, Northern Ireland edition (the EU CN and TARIC as applied in Northern Ireland; Open Government Licence v3.0) |
| Version (current bundle) | `2027HTSBasic` | `XI-20270101` (date fetched) |
| 8-digit nodes, 10-digit leaves | 11,414; 19,984 | 9,809; 16,672 |
| Size | 2.8 MB | 2.1 MB |
| Questions once the 6 digits are settled | the 10 digits directly | the 8 digits first (`decode: hs6`) |
| 8- and 10-digit node vectors | trained | trained on training split of UK rulings (see [The EU 8- and 10-digit levels](#the-eu-8--and-10-digit-levels)) |
| Duty rates, units | yes | no (`dutyRate` fields are empty strings, `units` is an empty list) |

A single bundle from v0.7.x (a `zeiban.bin` whose manifest has no `treeId`) still loads as before; no packs are looked for then.

### Photo pack (`vision.json`, `vision.bin`)

Needed only for photos. It holds the image side of `google/siglip2-base-patch16-224` (12 layers, width 768) and a head that gives one 256-dimensional vector for each of the 2-, 4-, 6-, 8- and 10-digit levels. The matrices are 4-bit and each one is further compressed with a Huffman code (`huff8`: `46.8 MB` to `34.0 MB`, without changing a single value). The other 2.1 MB are per-row scales, biases and normalization.

- Unlike the core it is not memory-mapped. Matrices are read from the file one at a time and unpacked into the same buffer. Unpacking takes about 0.05 s per photo, and resident memory barely grows.
- The manifest has a CRC-32 for every section, checked on every read. A damaged pack gives an error instead of an answer.
- It is read only when `coreSha256` in its manifest equals `rawSha256` in the core's manifest (`sha256` for an uncompressed core) (the photo vectors are aligned with that core's vectors).
- The reader changed in `v0.13.0` and in `v0.14.0`, and the photo vectors were aligned each time. Nothing was retrained: for each level, a 256 × 256 matrix that maps the node vectors of `v0.12.0` to the current ones was fitted on the pairs of nodes and multiplied into the last matrix of the photo head (always from the pack of `v0.12.0`, so that rounding errors do not add up). The 12 image layers are those of `v0.12.0`.
- `hts/vision_pack.py` builds it from the training output and checks after writing that every value is the same.

## From text to answer

1. **Build the text.** The input fields become `title: name | material: material | category: categories | description: description`.
2. **Lexical match (core).** After NFKC and lower-casing, the text is split into terms and the BMX index returns the top 64 documents with scores. The documents are US leaves, so for the US they score leaves directly; for the EU, `doc_leaf` is designed to map them onto EU leaves, and from `v0.8.2` every entry is set to `0xFFFF` to disable 8/10-digit BMX while leaving the core's 2/4/6-digit BMX intact.
3. **Semantic path (core).** For the reader only, all-caps text is lower-cased and half-width katakana is widened (both are common in invoices and declarations, and the reader handles them poorly as they are; the text counts as all caps when it has at least 4 cased letters, at least 80% of them upper case, and no caseless letters such as Japanese). The text is split into at most 256 BPE tokens, read by the 24-layer reader and turned into five query vectors, one per level (2, 4, 6, 8 and 10 digits).
4. **Level scores.** `s_t = scale_t × cos(q_t, e_t) + λ_t × BMX_t`. The 2/4/6-digit nodes `e_t` come from the core, the 8/10-digit nodes from the pack (in the trained EU pack, `node4.n` carries the learned `alpha8`/`alpha10` multipliers). When a text has 20 or more distinct terms that are in the lexical index, `λ_t` is multiplied by 1.5 at all 5 levels (the manifest's `lamLong`; never for Japanese input): in long descriptions the lexical match is the more reliable part. Then the scores of the [word tables](#word-tables) are added with the weight in the manifest (`words.w`; the 2/4/6-digit nodes are in the core, the 8/10-digit nodes in the pack). For the EU, `node.bias` (learned structure priors for "Other" and last branches plus node residuals) is added to the 8- and 10-digit nodes.
5. **Pick the answer.** Each level's scores go through a log softmax and are summed along the path in the tree.
   - **The core decides the 6 digits for every tariff**: the code whose 2-, 4- and 6-digit sum is highest. With no pack, this is the answer.
   - **The 8 and 10 digits are picked inside those 6 digits**: the 8/10-digit sums are normalized among the leaves of the same 6-digit code, and the best leaf within the chosen 6 digits is first. The US and the EU work the same way.
   - The candidates from second place down follow the leaf scores (the 2/4/6-digit sum plus the log probability among the leaves of the same 6 digits), so leaves under other 6-digit codes appear too.
6. **Add confidence, questions and duty rates**, and respond.

### With a photo

1. The photo is scaled to 224 × 224 the way the training did it (long side to 256, then both sides to 224; bicubic). It is turned according to its EXIF orientation, and transparent parts become white.
2. The image reader gives one vector per level (2, 4, 6, 8 and 10 digits).
3. The text alone is scored once, and that decides the weight of the photo at each level (0 to 2.5): the more the text hesitates, the larger. The weights at the 2-, 4- and 6-digit levels come from one formula for every tariff, so a photo does not make the 6 digits differ between tariffs either. The US 8- and 10-digit levels have a formula of their own, which ignores the photo where the text alone is already confident.
4. The weighted photo vector is added to the text vector, the length is set back to 1, and scoring runs again. Questions and confidence then work as they do for text.

The weights come from the scores before `prefix`, `skip` and `attrs` are applied, so answering a question does not change them. The 8- and 10-digit levels of tariffs other than the US are scored with the vector without the photo.

### Confidence

- **6 digits (first response)**: the core calibration (`calib6`) gives the same value for every tariff. From the top 6-digit candidates, a logistic regression per level (2, 4, 6 digits) gives the probability that the first answer is right up to that level. Its features are the share of probability held by candidates in the same node as the first answer, among the top 5 and the top 50, plus the first answer's score.
- **8 and 10 digits (first response)**: the pack's calibration (`calib2`), capped at the 6-digit confidence.
- **Calls that answer an attribute (`attrs`), or `skip` codes of 8 or more digits**: the same calibration as the first response, applied to the candidates that remain.
- **Calls that settle digits (`prefix`)**: the pack's calibration (`calibPrefix`). The levels already answered have confidence 1.

### Questions

With `"questionMode": "guided"` (the default), up to three steps ask about the level in doubt: an attribute (such as material), then the 6 digits (up to 5 options, with `diffLabel` and `noneOfThese`), then the 8 and 10 digits once the 6 digits are settled.

- Single-tariff 6-digit questions (`kind: "heading6"`) rank options by summed 6-digit probability mass descending (ties broken by 6-digit code ascending), and the current answer is always one of the options, though not always the first (`sum6`).
- When several tariffs are named (`"tariff": ["us", "eu"]`, `"questionMode": "guided"`, `prefix` shorter than 6 digits), the top-level `questions` list skips country-specific attribute questions and returns one unified 6-digit question merged by `max_p` across each country's 6-digit probability sums (ties by sum descending, then 6-digit code ascending). Every requested country's top-1 6-digit code is kept inside the 5 options; `probabilityMass` is `max_p / sum(max_p)`, `ask` is the logical OR across countries, `confidence` is the minimum across countries, and labels come from the core (`label6`, `labelJa`, `diffLabelJa`) with no single-country `code` or `dutyRate`. It expects the caller to use `noneOfThese` (without it, US 10-digit accuracy drops). When `prefix` has 6 or more digits, `tariff` has only one entry (e.g. `["us"]`), or `"questionMode": "prefix"`, top-level `questions` is `[]`, and after the 6 digits are settled follow `tariffs.<name>.questions`.
- The US pack (and earlier one-file bundles) asks the 10 digits directly once the 6 digits are settled, as in v0.7.0.
- The EU pack (a tree whose manifest has `decode: hs6`) asks **the 8 digits first** when the subheading has more than 5 leaves and at least two 8-digit nodes, then the 10 digits. The candidates are all leaves under the settled leading digits, with "none of these" when they do not fit. This form was tried for the US too, but within 3 questions it lowered 10-digit accuracy (0.720 → 0.681 on development items).
- To answer, call again with the chosen option's `prefix` (or the `skip` of `noneOfThese`). Answers do not depend on earlier calls (the results of reading the last text and the last photo are kept, but only to avoid reading the same one twice).
- `"questionMode": "prefix"` (questions by digit level) still works.

### Response shape

- One tariff named (or only one pack installed): the v0.7.0 fields plus `tariff`, the tariff's name.
- Several tariffs named (`"tariff": ["us", "eu"]`): `tariffs` holds one answer per tariff, the top-level `sixDigit` and `sixDigitConfidence` are the core's answer, and the top-level `questions` holds the unified 6-digit question before `prefix` reaches 6 digits (`[]` once settled). `tariffs.<name>.questions` stays unchanged. In the first response, the `sixDigit` and `sixDigitConfidence` inside each tariff's answer are the same as these.
- No `tariff` in the request: the one installed pack if there is exactly one, 6 digits if there is none, and an error asking to pick one if there are several.

## How the 6 digits are decided

**The first response gives the same item the same 6 digits and the same confidence for every tariff, and also with no pack.** The first 6 digits are the internationally shared part of the code, so there is no reason to answer differently per country. Adding a country only means adding nodes below the 6 digits.

- **Rule**: only the 2-, 4- and 6-digit levels decide; the 8- and 10-digit levels are not used. Those nodes differ per country, and so does the number of items available to train them, so mixing them in would make the 6 digits depend on the country.
- **Two exceptions**:
  - A tariff does not have the core's 6 digits. Then the answer is the highest-scoring 6-digit code that the tariff does have, and the confidence comes from the candidates that the tariff holds. (The current US and EU schedules both hold every 6-digit code of the core, so this does not happen today.)
  - A call that answers an attribute question (`attrs`). The attribute tables belong to each country's 10-digit lines, so the same answer can lower different 6-digit codes per country.
- On a call that settles digits (`prefix`), the 6 digits are the same but the confidence comes from each pack's calibration, so it differs per country.
- **Up to `v0.11.0`**, English input to the US pack was the one case that used the sum over 10-digit leaves for the 6 digits too, because deciding with the core alone gave fewer items a confidence of 0.9 or more (as measured for `v0.8.0`). As a result, the US and EU 6 digits differed on `13.3%` of the English development rows. With a core that has no `decode` mark (earlier versions), today's executable still answers the earlier way.

## The EU 8- and 10-digit levels

The core (the 24-layer reader and the 2-, 4- and 6-digit nodes) stays frozen; from `v0.8.2`, only the EU pack's 8- and 10-digit levels are trained on the training split of UK rulings (`v0.8.0` used untrained means of US nodes under the same 6 digits, remapped `doc_leaf` BMX, and fixed `6.0`/`3.5` `nodeBias` weights).

1. **Fetch the schedule** (`hts/eu_tree.py`): chapter by chapter from the Northern Ireland edition of the Trade Tariff API (chapters 1 to 97; there is no chapter 77). Only rows with product-line suffix 80 carry a code; declarable rows become 10-digit leaves, the others become 8-, 6- or 4-digit nodes with the trailing zeros dropped. The first 8 digits of the leaves can be checked against the EU Publications Office's CN list (`check-cn`). The EU TARIC website is not used: its robots.txt disallows automated access. EU rulings (EBTI) come from a mirror of the European Commission's open data; those written in English are used to train the [word tables](#word-tables).
2. **The 2/4/6-digit levels are the core's.** If an EU leaf's first 6 digits are not in the core, the pack cannot be built (a stop for a different HS edition).
3. **8- and 10-digit node vectors, biases, and disabled `doc_leaf` BMX**:
   - Node vectors (`node4`, `node4.n`): a shared linear projection over the core reader's embeddings of official EU row texts plus L2-regularized node residuals (`M2`), trained solely on the training split of UK rulings (`5,683` items), with per-level multipliers `alpha8` and `alpha10` baked into `node4.n` (recorded in manifest `q146`).
   - Lexical match (`doc_leaf`): cross-country remapping of US leaves onto EU leaves acted as noise at 8 and 10 digits, so `doc_leaf` is filled with `0xFFFF` to disable 8/10-digit BMX while leaving the core's 2/4/6-digit BMX untouched.
   - Learned biases (`node.bias`): trained structure priors ("Other" and last-branch indicators) combined with per-node residuals.
   - Questions about the 8 and 10 digits: **the first EU 8- and 10-digit answer remains meant to be confirmed with the questions.**
4. **8- and 10-digit nodes of the word tables** (`w.*`, since `v0.12.0`): with the text vector frozen, only the 8- and 10-digit nodes are trained, on UK rulings and on the EU rulings (EBTI) written in English (softmax over the leaves of the correct 6 digits). Given the correct 6 digits, the first answer is right for 0.88 (8 digits) and 0.84 (10 digits) of the held-out UK rulings. The weight was chosen on the training split of UK rulings.
5. **Calibration** (`calib2`) of the 8- and 10-digit levels was refitted on the training split of UK rulings. With the word tables, a fifth of that split (1,136 rulings) was left out of training their nodes, and the coefficients were fitted on that fifth. The nodes that ship were then retrained on the whole split.

## Runtimes and packages

| Runtime | What it is | Where packs come from |
|---|---|---|
| Executable (`zeiban <folder>`) | built from `rs/`; AVX2 on x86-64, NEON on ARM64, plain Rust elsewhere | `tariff-<name>.json` in the core folder and in the folders of `ZEIBAN_TARIFFS` (a path list) |
| WebAssembly (`zeiban.wasm`) | the same source, one thread | the caller passes packs with `zb_load_tariff`; `zb_classify` returns 2 when the requested pack is not loaded yet |
| Python reference (`py/zeiban.py`) | torch and numpy, for cross-checking | as the executable (the core folder and `ZEIBAN_TARIFFS`; earlier one-file bundles too) |

| Package | Contents |
|---|---|
| pip `zeiban` | the executable and a thin wrapper; `zeiban-bundle` (the core) comes with it. **A plain `pip install zeiban` answers up to 6 digits** |
| pip `zeiban[us]`, `zeiban[eu]`, `zeiban[us,eu]` | the extras add `zeiban-tariff-us` and `zeiban-tariff-eu`; their files go into the `zeiban_tariffs` folder, where the wrapper looks |
| npm `zeiban` | the wrapper, the core and `zeiban.wasm`; uses the native executable for the OS and CPU (`zeiban-bin-<os>-<cpu>`, an optional dependency) when present, WebAssembly otherwise |
| npm `zeiban-tariff-us`, `zeiban-tariff-eu` | the tariff packs; install next to `zeiban` (`npm install zeiban zeiban-tariff-eu`) |

- **Packs are downloaded only when asked.** Python: `Zeiban(download=True)` (or `ZEIBAN_DOWNLOAD=1`) or `download_tariff()`; npm: `open(dir, wasm, { download: true })`. Only then is a missing pack fetched from the GitHub release, checked against the sha256 in the core's `tariffs`, and kept in `ZEIBAN_CACHE` (default `~/.cache/zeiban`).
- **Answering with the newest tables without upgrading (`update`) also happens only when asked.** Python: `Zeiban(update=True)` (or `ZEIBAN_UPDATE=1`; see `python/zeiban/_update.py`); npm: `open(dir, wasm, { update: true })` (`js/zeiban-update.mjs`). Both follow the same rules and keep the same files.
  1. They look at the start (waiting 15 seconds at most) and once a day after that (each process up to an hour later than the last time), or an hour after a failure, in a thread of their own, so that no request waits. A list that another process with the same cache fetched within the day is used again. For about an hour after a failure a restart does not use the network; pip, Node.js, Bun and Deno each keep their own note of a failure, because their proxy settings differ. On a connection too slow to finish within 15 seconds, only programs that run longer than the download get the newer table.
  2. The list is `tariffs.json` on the latest core release (`https://github.com/ikenokazuki/zeiban/releases/latest/download/tariffs.json`): for each core release and country, the published releases that have a pack and the sha256 of its `tariff-<name>.json`, oldest first (`hts/pack_index.py`). `.github/workflows/tariffs.yml` makes it again when a pack has gone out to PyPI and npm and when a release is withdrawn.
  3. If the sha256 of the installed pack is in the row of its own core release and is not the last one, the last one is downloaded from its release. Its sha256, country and core (`coreSha256`) are checked and it has to answer one request before it goes to `update` in `ZEIBAN_CACHE`. A pack that is not in the list (made by hand, for example) is used as it is. A withdrawn revision moves to the oldest end of the list, so at the next look whoever uses it moves to another pack (a later one, or else the one before it).
  4. A second executable is started with the folder in the environment variable `ZEIBAN_TARIFFS_FIRST`, which comes before the core folder and `ZEIBAN_TARIFFS`, and the old one is stopped once the new one answers (that one request takes about a second longer). WebAssembly loads the new pack in the background and then changes over. While a new pack is tried or taken into use, memory use is about twice as high. If the change fails, the old one goes on and the next look tries again. Packs that no process has used for a month are deleted.

## Following revisions

| | US | EU |
|---|---|---|
| Watch (`.github/workflows/watch.yml`) | job `watch`, daily: saves new USITC versions to `releases/` and `diffs/` | job `eu-watch`, every Monday and on 2 January (yearly CN changes take effect on 1 January): saves `releases/eu/XI-<date>.json.gz` and `diffs/eu/` only when product lines changed |
| Rebuild (job `rebuild`) | `hts/split.py rebuild`: turns the pack back into a single bundle (`join`), moves it to the new tree with `rev_update.py update --strategy blend`, and splits it again; nodes and leaves with the same code keep their vectors. When a line splits, one line (same wording, else "Other", else the first) inherits what the old line learned, and the others are the old line plus the difference in wording | `hts/split.py rebuild`: for a trained EU pack (`q146`), keeps surviving and renamed nodes' trained vectors (with `alpha8`/`alpha10` scaling), `node.bias`, disabled `doc_leaf`, and `calib2`; added nodes start from the old line as in the US (when an 8-digit code splits, the 10-digit lines under it inherit from the matching lines under the old code; with no "Other" among the new lines, all are treated alike), and only nodes with no old line are initialized with `blend` (parent + official text) and learned structure-prior biases (untrained `v0.8.0` packs fall back to `--strategy parent --fresh-levels 8,10 --bmx-hs6 b2`) |
| Checks (`hts/rev_verify.py pack`) | the core is unchanged, the leaves equal the new tree, the executable and WebAssembly agree, the 6-digit answers and confidence match the previous pack exactly (the core decides them), the official wording of a removed line returns the line that inherited from it (at least 90% of the time), and more; it also reports how many 10-digit first answers are kept | the same |

- **The core does not change.** A revision rebuilds only that tariff's pack (`tariff-<name>.json`, `.bin`). If every check passes and the change is not too large (at most 5% of the leaves changed, and no chapter lost more than 25% of its leaves), the release (`<base version>-hts-<schedule version>`) is published right away; a larger change stays a draft, and a person decides. On publishing, `.github/workflows/wheels.yml` puts `zeiban-tariff-<name>` `<base version>.post<n>` on PyPI and publishes `<major>.<minor>.<n>` to npm directly via Trusted Publishing.
- **Earlier versions keep getting new packs too.** The base versions are the newest core release and every core release from `v0.14.0` on, which can use `update` (above; `hts/rev_pkg.py bases`). Each is checked with the executable and WebAssembly of its own release and with the pip and npm packages of that version. Packs for earlier versions go only to GitHub releases and `tariffs.json`, not to PyPI or npm.

## Differences from v0.7.x

| | v0.7.x | from v0.8.0 |
|---|---|---|
| Files | one `zeiban.bin` (81.2 MB, US only) | core 72.5 MB + tariff packs (US 2.8 MB, EU 2.1 MB) |
| Tariffs | US | US and EU (chosen per request with `tariff`; a list gives both) |
| US answers | — | up to `v0.11.0`, English first-turn answers (top-1, alternates, scores, confidence) are identical to v0.7.0 (`v0.9.0` updated Stage-2 `heading6` ordering to `sum6`); in later versions the core decides the 6 digits for every tariff |
| Plain `pip install zeiban` | US 10 digits | 6 digits (`zeiban[us]` for US 10 digits) |
| Questions after the 6 digits are settled | 10 digits | Same for the US; for the EU, 8 digits first when there are at least two 8-digit nodes |
| Rebuild on a revision | the whole bundle | that tariff's pack only |

## Where things are

| Path | Role |
|---|---|
| `rs/src/main.rs` | loading (core and packs, `treeId` check), scoring, 6-digit decoding, confidence, questions, responses, the WebAssembly interface |
| `rs/src/words.rs` | scores of the word tables |
| `hts/split.py` | splits a single bundle into a core and a pack (`split`), joins them back (`join`), builds another tariff's pack (`pack`), rebuilds a pack for a revision (`rebuild`), writes the download sha256 (`pin`) |
| `hts/words.py` | puts trained word tables into the core and the packs |
| `hts/pack_core.py` | compresses the core and the packs for release, and restores them (`unpack`) |
| `hts/eu_tree.py` | fetches the EU schedule and builds its tree, the CN cross-check, the EU watch |
| `hts/rev_update.py` | moves a bundle to a new tree without retraining (node vectors, index, names, duty rates) |
| `hts/rev_verify.py` | checks rebuilt bundles and packs |
| `python/`, `python-bundle/`, `python-tariff/` | pip `zeiban`, `zeiban-bundle`, `zeiban-tariff-<name>` |
| `js/`, `js-bin/`, `js-tariff/` | npm `zeiban`, `zeiban-bin-<os>-<cpu>`, `zeiban-tariff-<name>` |
| `.github/workflows/watch.yml`, `wheels.yml` | watching and rebuilding; building and publishing the packages |
