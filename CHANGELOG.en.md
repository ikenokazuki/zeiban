# Version history

[日本語](CHANGELOG.md) | English

What changed in each version of zeiban, the comparisons with earlier versions measured at the time, and the experiments that were not adopted. How to use the current version, and its numbers, are in [README.en.md](README.en.md). The numbers here are the ones measured when each version was released.

This file is a shorter English version of the Japanese [CHANGELOG.md](CHANGELOG.md), which is the complete record.

## Versions

| Version | Date | Main change | Bundle (`zeiban.bin`) |
|---|---|---|---|
| [v0.14.0](#v0140) | 2027-01-02 | The reader was compressed anew, which improves answers without questions (+1.2 points at 6 digits over the development items; 10 digits after answered questions with the US pack −1.2). All-caps names are now read properly; tables `2027HTSBasic`, `XI-20270101` | core `72.5 MB` + US `2.8 MB`, EU `2.1 MB` + photo pack `36.2 MB` (optional) |
| [v0.13.0](#v0130) | 2026-12-27 | The reader was trained further on many more real customs rulings; answers without questions improve (6 digits: US rulings never used before `0.638` → `0.677`, Japanese customs answers `0.778` → `0.790`, official descriptions `0.556` → `0.624`). Passing the same text again no longer reads it again (about `0.2–0.45 s` → `0.02–0.03 s`) | core `71.1 MB` + US `4.2 MB`, EU `3.4 MB` + photo pack `36.2 MB` (optional) |
| [v0.12.0](#v0120) | 2026-12-26 | Word tables score codes from the words in the text and improve answers without questions (post-training US rulings at 6 digits `0.636` → `0.673`, EU 8 digits `0.324` → `0.500`). The same 6 digits for every tariff. Smaller files | core `63.2 MB` + US `4.2 MB`, EU `3.1 MB` + photo pack `36.1 MB` (optional) |
| [v0.11.0](#v0110) | 2026-12-23 | The core went from `75.0 MB` to `65.9 MB` with the same answers. EU pack on the 2026-12-21 table | core `65.9 MB` + US `6.3 MB`, EU `5.8 MB` + photo pack `36.1 MB` (optional) |
| [v0.10.0](#v0100) | 2026-12-23 | Product photos can be used together with the text (optional photo pack `zeiban-vision`). Answers without a photo are the same as v0.9.0 | Core and packs: same files as v0.9.0, plus the photo pack `36.1 MB` (optional) |
| [v0.9.0](#v090) | 2026-12-19 | Single-tariff 6-digit question ranked by summed probability mass (`sum6`); multi-tariff top-level unified 6-digit question (`questions`). Core, packs, and Turn-0 predictions unchanged from v0.8.2 | Same core and packs as v0.8.2 (only `zeiban.json` release pin updated) |
| [v0.8.2](#v082) | 2026-12-18 | Trained the EU pack's 8- and 10-digit nodes (disabled noisy `doc_leaf` BMX + structure priors + linear projection & node residuals + refitted `calib2`). Core, US pack, and 6 digits unchanged | core `75.0 MB` + US `6.3 MB`, EU `5.8 MB` |
| [npm 0.8.1](#npm-081) | 2026-12-18 | npm only: the Windows executable package is now `zeiban-bin-windows-x64` | Same as v0.8.0 |
| [v0.8.0](#v080) | 2026-12-17 | Split into a core (up to 6 digits) and tariff packs (8 and 10 digits); EU CN/TARIC pack; 8-digit question; for Japanese input the core decides the 6 digits. English US answers unchanged | core `75.0 MB` + US `6.3 MB`, EU `5.8 MB` |
| [v0.7.0](#v070) | 2026-12-15 | Japanese names up to 6 digits (as in Japan's Customs Tariff Act) in the response; weekly refetch of Japan's table. Answers and confidence unchanged | `81.2 MB` (section `label_ja` added; `2026HTSRev24`) |
| [v0.6.2](#v062) | 2026-12-08 | The pip package, the npm package with the bundle inside, dedicated ARM64 kernels (NEON, about 3 times as fast). Answers and confidence unchanged | `80.2 MB` (same file as v0.6.1) |
| [v0.6.1](#v061) | 2026-12-05 | An invalid line no longer stops the process; units of quantity (`units`) in the response; answers and confidence unchanged | `80.2 MB` (two sections added) |
| [v0.6.0](#v060) | 2026-12-04 | "None of these" (the next five options) on the 6-digit question; bundle and answers without questions unchanged | `80.2 MB` (same file as v0.5.1) |
| [v0.5.1](#v051) | 2026-12-04 | Revised first-response confidence formula (answers unchanged) | `80.2 MB` (same file as v0.5.0) |
| [v0.5.0](#v050) | 2026-12-03 | Guided questions (up to 3, at most 5 options each), WebAssembly SIMD128, optional reference companion, bundle update without retraining | `80.2 MB` |
| [v0.4.0](#v040) | 2026-12-03 | 24-layer reader (mixed 2/4-bit), refitted confidence coefficients | `80.1 MB` |
| [v0.3.0](#v030-and-earlier) | 2026-11-18 | One multilingual 6-layer reader; public rulings and UK rulings added to training | `55.1 MB` |
| v0.2.x | 2026-11-17 | Japanese layers and Japan Customs rulings (v0.2.0), WebAssembly (v0.2.1) | `61.0 MB` |
| v0.1.0 | 2026-11-16 | First release (3-layer reader) | `57.5 MB` |

## Using earlier bundles

Earlier bundles (`v0.1.0`–`v0.13.0`) remain in the releases. The `v0.14.0` binary also reads the cores and packs of `v0.8.0`–`v0.13.0` (core and packs of the same version), `v0.7.0` (`81.2 MB`, sha256 `d117e9fdf841a69a3303675e3afcf10a898bd80bf135e5a9e162f062501ee6bb`; just `zeiban.bin` and `zeiban.json`, no packs needed), `v0.6.2` and `v0.6.1` (these two share the same bundle files, `80.2 MB`, sha256 `4998c1c7408b69c29f33c69f8d8eeb106fa2fc915703cb2064dd9e6778d51841`, without the Japanese section, so no Japanese fields are returned), `v0.6.0` and `v0.5.1` (these two share the same bundle files, without the units sections, so `units` is not returned), `v0.5.0` (`80.2 MB`; same `zeiban.bin` as `v0.5.1`, manifest without `calib2`), `v0.4.0` (`80.1 MB`, sha256 `0f9f87623057465ff58b2eea96b1e84efbdbd8b87b2c397eaaa6e8ab12b55fc4`), `v0.3.0` (`55.1 MB`, sha256 `5413a838519cb1cf2d27ea4c9043e37d84aef5dcb85735da28628db9dbd919f1`), and `v0.2.1` (`61.0 MB`, `6–36 ms`, sha256 `ba2f7883e9d37315c2c64137bd3fbe8d420eb0d552aa9e808b6e43b78a9653e0`) bundles (automatically falling back to legacy `"prefix"` questions when `leaf_attr` is absent; `v0.9.0` orders Stage-2 `heading6` options by summed probability mass `sum6`). To use one, replace `v0.14.0` in the download URLs of the README with that version (up to `v0.7.0`, fetch only `zeiban.bin` and `zeiban.json`). A `v0.5.0` binary given a bundle from `v0.5.1` on ignores `calib2` and answers exactly as `v0.5.0` did. Binaries up to `v0.5.1` ignore the input `skip`. Binaries up to `v0.6.0` exit on an invalid line.

- The response field `reader` is present (`"ja"`) only when a `v0.2.x` bundle answers with its Japanese second reader. Bundles from `v0.3.0` on never emit it.
- The Python implementation (`py/zeiban.py`) also loads `v0.3.0` bundles (`8/8` agreement with the native binary) and `v0.2.x` bundles (`Zeiban('bundle', 'zeiban-encoder')`).
- On Hugging Face, earlier versions are at revisions `v0.13.0`, `v0.12.0`, `v0.11.0`, `v0.10.0`, `v0.9.0`, `v0.8.2`, `v0.8.0`, `v0.7.0`, `v0.6.2`, `v0.6.1`, `v0.6.0`, `v0.5.1`, `v0.5.0`, `v0.4.0`, and `v0.2.1` (`v0.3.0` is on GitHub Releases only).

## v0.14.0

2027-01-02. **The reader was compressed anew, and answers without questions are better. The files are about the same size.** The teacher (the model before compression) was trained further with more e-commerce products. The shipped reader was then made from that teacher from scratch, with a new way of storing the weights. The word tables, the lexical index and the names are those of `v0.13.0`. What changed is the reader, the node vectors, the confidence coefficients, the last matrix of the photo pack, the form of the files (`format: 5` in the manifest) and the binary, and the US and EU tariff tables (`2027HTSBasic`, `XI-20270101`).

**Compared with the previous version** (top-1 without questions; both versions with the packs for the tables before the 2027 revision. With the revised packs the 6 digits are the same, and the number of right answers at 8 and 10 digits is almost the same):

| Text | Items | Digits | `v0.13.0` | `v0.14.0` | Difference (95% interval) |
|---|---|---|---|---|---|
| **All together** (the sets below without everyday goods) | 4,557 | 6 | 0.643 | 0.652 | +0.009 (0.000 to +0.018) |
| US rulings issued from October 2025 on (title + description) | 1,178 | 6 | 0.677 | 0.684 | +0.007 (−0.009 to +0.023) |
| | 997 | 10 | 0.476 | 0.492 | +0.016 (−0.002 to +0.035) |
| Post-training US rulings (name + description) | 1,291 | 6 | 0.677 | **0.703** | +0.026 (+0.006 to +0.045) |
| | 1,291 | 10 | 0.520 | 0.539 | +0.019 (−0.002 to +0.040) |
| Ruling-like text (ATLAS, all) | 200 | 6 | 0.660 | 0.655 | −0.005 (−0.040 to +0.030) |
| | 199 | 10 | 0.518 | 0.523 | +0.005 (−0.030 to +0.040) |
| E-commerce titles (HSCodeComp) | 422 | 6 | 0.495 | 0.500 | +0.005 (−0.021 to +0.031) |
| | 422 | 10 | 0.329 | **0.355** | +0.026 (+0.002 to +0.052) |
| Official descriptions (Australia, New Zealand, US, EU) | 1,398 | 6 | 0.624 | 0.619 | −0.005 (−0.021 to +0.011) |
| EU rulings (in English, issued after the training data) | 68 | 6 | 0.632 | **0.721** | +0.088 (+0.029 to +0.162) |
| | 68 | 8 | 0.515 | 0.574 | +0.059 (−0.015 to +0.147) |
| | 47 | 10 | 0.511 | 0.574 | +0.064 (−0.021 to +0.170) |
| Everyday goods (read separately) | 98 | 6 | 0.949 | 0.949 | 0.000 (0.000 to 0.000) |

- **All six lines set before scoring were met.** The main line: on all items together, the 6 digits improve over `v0.13.0` and do not fall by more than 1.5 points even at the lower end of the 95% interval. The others: US rulings from October 2025 on (6 and 10 digits), post-training rulings (6 and 10 digits), official descriptions, and e-commerce titles with ruling-like text do not fall by more than 3.5 to 4 points at the lower end, and 6-digit answers at a confidence of 0.9 or more are right at least 90% of the time.
- **Confidence**: `760` of the 4,557 items got a 6-digit confidence of 0.9 or more (`702` before), and `0.925` of those are right (`0.922`).
- **Leaving out items whose text also occurs in the training rows gives the same picture**: on the remaining 4,530 items, `0.643` → `0.652` at 6 digits (+0.9 points).
- All of these items had been used to score versions up to `v0.13.0`. They were used neither to train `v0.14.0` nor to choose its design or coefficients, but they are not new. The Japan Customs test items were added to the training data and are no longer scored. EU rulings not written in English are out of scope and were not scored.

**On the development items used while making it** (they were used to choose this version, so these numbers may be slightly high; compared once, against lines set beforehand):

| Text | Rows | `v0.13.0` | `v0.14.0` | Difference (95% interval) |
|---|---|---|---|---|
| **All together** | 11,255 | 0.669 | **0.681** | +0.012 (+0.006 to +0.018) |
| Recent US rulings | 1,447 | 0.704 | 0.717 | +0.014 (−0.003 to +0.032) |
| Japanese customs answers (development; three forms of text) | 2,574 | 0.811 | 0.810 | 0.000 (−0.010 to +0.009) |
| Recent Japanese customs answers | 819 | 0.702 | 0.716 | +0.013 (−0.005 to +0.033) |
| E-commerce products (items on which two LLMs agreed) | 1,952 | 0.740 | 0.758 | +0.017 (+0.004 to +0.031) |
| of these, codes rare in training | 1,428 | 0.645 | 0.672 | +0.027 (+0.010 to +0.044) |
| Official descriptions (Australia, New Zealand, US, EU) | 1,378 | 0.623 | 0.635 | +0.012 (−0.006 to +0.030) |
| Short product names | 1,500 | 0.333 | 0.357 | +0.025 (+0.007 to +0.043) |
| UK rulings | 296 | 0.760 | 0.767 | +0.007 (−0.024 to +0.037) |
| EU rulings in English | 138 | 0.717 | 0.717 | 0.000 (−0.051 to +0.051) |
| E-commerce products (HSCodeComp) | 210 | 0.576 | 0.567 | −0.010 (−0.038 to +0.019) |
| Product names from US rulings (ATLAS) | 134 | 0.657 | 0.664 | +0.007 (−0.037 to +0.052) |

- Measured with the shipped files themselves. **Of the sets above, only the 210 HSCodeComp products point downwards** (4 became right, 6 became wrong; too few to call it a loss). The Japanese customs answers (development) and the EU rulings in English are unchanged overall.
- **Japanese input with the name only points slightly downwards**: on the Japanese customs answers (858 development items), the name alone goes from `0.821` to `0.803` (−0.017 [−0.034 to −0.001]), name and summary from `0.883` to `0.894`, and the facts alone from `0.728` to `0.734`. The loss is larger on the 325 items with a similar text in training (`0.880` → `0.849`) than on the other 533 (`0.784` → `0.775`). On 273 newer answers, the name alone is about the same (`0.751` → `0.747`) and the facts alone improve (`0.582` → `0.626`).
- **With the US pack, 10 digits after up to three answered questions went down slightly**: `0.801` → `0.788` on 1,791 development items (−0.012 [−0.024, −0.002], assuming someone who can pick the right option). The average number of questions went from `1.38` to `1.37`. This misses the bar we set beforehand (lower bound above −0.03 on the usual 827 items): the lower bound was −0.034. The gap remains when both versions ask the same number of questions. What improved in this version is the first answer; how often the right code is among the top five, which is what the options are drawn from, is the same as in `v0.13.0`. Without questions, 10 digits went from `0.540` to `0.552` (+0.012 [−0.004, +0.029]).

### Answering with the newest tariff tables without upgrading (`update`)

- `Zeiban(update=True)` in pip (or `ZEIBAN_UPDATE=1`) and `open(undefined, undefined, { update: true })` in npm. At the start (it waits 15 seconds at most), and then once a day in the background, zeiban looks at the list of published tables. One that is newer than the installed pack is downloaded from the GitHub release, checked and used. When that fails, zeiban says so, keeps using the table it has and tries again in an hour ([Usage](README.en.md#usage)).
- Unless asked, nothing is fetched, as before.
- Only the country packs (8- and 10-digit codes, duty rates, units) become newer. Improvements to the 6-digit reading still need a package upgrade. New tables keep being made for this version and every later one, also after the next version is out.

### Compressing the reader anew

- **Weights are integers from −7 to 7, and frequent integers are written shorter (ANS coding).** Up to `v0.13.0` each layer had either 2 or 4 bits. In the new form a weight takes 3.1 bits on average, and the step can differ by the role of the weight. The distance from the teacher's answers (KL divergence of the probabilities of the five levels, on texts not used in training) fell from `0.77` to `0.32`.
- **The node vectors up to 6 digits went from 4 bits to one byte per number** (+0.4 MB). About `0.2` of the distance from the teacher came from this rounding, not from the reader. Replacing the node vectors alone did not improve the answers (+0.0 points on the development items); it helped only after the query projections were fitted again.
- Compressing the reader costs about 0.8 points on the development items together (teacher `0.692`, this version `0.685`; both with the word tables in their uncompressed form, so slightly above the `0.681` in the table).

### The teacher

- **17,161 e-commerce products were added.** They were chosen from public product texts for codes that are rare in the training rows, and an LLM (Claude Sonnet 5.6) gave the 6 digits (only answers with a confidence of 0.7 or more were kept; see [data](README.en.md#data)). These are answers of an LLM, so some are wrong.
- **The 1,788 Japanese customs answers no longer used for evaluation were added too.** The evaluation on 5,363 rows of Japanese customs answers reported up to `v0.13.0` therefore cannot be used for this version.
- After 4,200 more steps, the weights were averaged half and half with those of the teacher before that. The average was better than the earlier teacher (+0.45 points on the development items together, +0.18 to +0.73).

### Size of the files

- Core, US and EU together: `78.8` → `77.5 MB` (the core grows from `71.1` to `72.5 MB`, the packs shrink). **The pip and npm download of the core grows from about `62` to `73 MB`**: the earlier weights still shrank in the zip of the packages, the new form does not. The reader's layers take more (`45.9` → `50.3 MB`), but the index, the node vectors and the merge rules of the tokenizer are written shorter without changing any answer ([compression](docs/architecture.en.md#compression-format-5-in-the-manifest-since-v0140)).
- **Binaries up to `v0.13.0` cannot read these files** (they stop while loading and never give a different answer). The binary of this version also reads the files of earlier versions.
- The layers are now unpacked at load: loading takes `about 0.06 s` → `about 0.35 s`, peak resident memory goes about `148 MB` → about `155 MB` (both packs), and the time per item is unchanged (p95 `0.41 s`). With WebAssembly (Node 22), loading takes `0.3` → `1.1` s and peak memory goes from about `230` to `300` MB.

### Photo pack

Aligned with the new reader in the same way as before, without retraining. In the photo trial (650 Shopify product images), name plus photo went from `0.495` to `0.488` at 6 digits and name, description and photo from `0.560` to `0.563`; on the 218 items with a reliable code, `0.771` → `0.771` and `0.835` → `0.853`. None of these is a clear change. **Photo packs up to `v0.13.0` do not work with this core.**

### Other fixes

- **All-caps names and half-width katakana are read as normal letters.** Names such as "COTTON T-SHIRT", common in shops and declarations, were read differently from the same name in normal case.
- Superscripts, subscripts, multiplication signs and degree signs were missing from EU names.
- The tariff watcher retries when the source times out.
- **`close()` in the packages.** With pip it could hang while a process forked in the meantime was alive. With npm on Node.js and Bun, every close left one finished child process behind.
- **When a revision splits one tariff line into several, the new lines now carry over what the old line had learned** ([following revisions](docs/architecture.en.md#following-revisions)). They used to be made from the official text alone, so products that belonged to "Other" drifted to a narrow line, or the confidence at 10 digits dropped sharply. The watcher also checks that asking with the official text of a removed line returns the line that carried it over. Six digits and the answers for lines that did not change stay the same. Even so, lines that have just been split are weaker than the others ([limits](README.en.md#strengths-and-limits)).
- **Packs for a revised tariff are now published automatically** when every check passes and the change is not too large (until now a person looked at each draft first). Larger changes still wait for a person ([following revisions](docs/architecture.en.md#following-revisions)).

### Tried and not adopted

| What was tried | Result |
|---|---|
| Copying the teacher's answers again on texts without codes, keeping the weight form of `v0.13.0` | +0.1 points on the development items together. With 2-bit layers the reader came no closer to the teacher |
| Reading 65,490 tokens instead of 48,957 | The distance from the teacher falls by 9%, short of the line set beforehand (10%), and the files grow |
| Training layer by layer with more weight on the directions and tokens that matter for the final answer | 0.94 to 1.20 times the distance: no gain |
| Training the last 6 layers directly on the final answer | 1.02 to 1.94 times: no gain |
| Training the teacher with a loss that includes the word tables, or reading each text twice with 10% of the tokens dropped | −0.35 and +0.01 points on the development items together |
| Finer node vectors at 8 and 10 digits too | US 10 digits, given the right 6 digits: +0.1 points (−0.6 to +0.8) |
| Teaching the 8- and 10-digit EU node vectors with about 35,000 EU rulings in English as well | On 874 UK rulings held back from training, given the right 6 digits: 8 digits +1.3 points (−0.3 to +2.9), 10 digits +1.3 (−0.2 to +3.0). Short of the line (lower bound above 0) |
| Choosing again how strongly to add word matches for longer English texts | First answer +0.1 points (−0.1 to +0.4), top five 0.0 (−0.2 to +0.1) |

## v0.13.0

2026-12-27. **The reader (the 24-layer model) was trained further on many more real customs rulings, and answers without questions are better. Passing the same text again no longer reads it again.** The word tables, the lexical index, the tariff tables and the names are those of `v0.12.0`. What changed is the reader, the node vectors, the weight of the lexical match, the confidence coefficients, the last matrix of the photo pack, and the binary.

**Compared with the previous version** (top-1 without questions; the same items scored once with both versions, after this one was frozen):

| Text | Items | Digits | `v0.12.0` | `v0.13.0` | Difference (95% interval) |
|---|---|---|---|---|---|
| **US rulings never used before** (title + description) | 1,178 | 6 | 0.638 | **0.677** | +0.040 (+0.019 to +0.061) |
| | 997 | US 10 | 0.457 | 0.476 | +0.019 (−0.005 to +0.043) |
| Post-training US rulings (name + description) | 1,291 | 6 | 0.673 | 0.677 | +0.004 (−0.019 to +0.026) |
| | | US 10 | 0.520 | 0.520 | 0.000 (−0.023 to +0.022) |
| Ruling-like text (ATLAS, all) | 200 | 6 | 0.650 | 0.660 | +0.010 (−0.020 to +0.040) |
| | | US 10 | 0.520 | 0.515 | −0.005 (−0.035 to +0.030) |
| E-commerce titles (HSCodeComp) | 422 | 6 | 0.474 | 0.495 | +0.021 (−0.005 to +0.047) |
| | | US 10 | 0.308 | 0.329 | +0.021 (−0.002 to +0.045) |
| Everyday goods | 98 | 6 | 0.949 | 0.949 | 0.000 (−0.031 to +0.031) |
| Japanese customs answers (in Japanese) | 5,363 | 6 | 0.778 | **0.790** | +0.012 (+0.006 to +0.018) |
| Official descriptions (Australia, New Zealand, US, EU) | 1,398 | 6 | 0.556 | **0.624** | +0.069 (+0.047 to +0.090) |
| EU rulings (in English, issued after the training data) | 68 | 6 | 0.662 | 0.632 | −0.029 (−0.103 to +0.044) |
| | | EU 8 | 0.500 | 0.515 | +0.015 (−0.044 to +0.088) |
| | 47 | EU 10 | 0.511 | 0.511 | 0.000 (−0.085 to +0.085) |
| **EU rulings never used before** (not in English; out of scope) | 2,767 | 6 | 0.315 | **0.482** | +0.168 (+0.149 to +0.186) |
| | | EU 8 | 0.229 | **0.366** | +0.137 (+0.120 to +0.154) |
| | 1,641 | EU 10 | 0.228 | **0.357** | +0.129 (+0.107 to +0.150) |

- **One of the ten lines set before scoring was missed.** It said that the post-training rulings (1,291 items) must not fall by more than 2 points at 6 or at 10 digits, even at the lower end of the 95% interval. At 10 digits the number of right answers stayed at 671 (`0.520` → `0.520`), but the 95% interval of the difference is −2.3 to +2.2 points, so its lower end falls short of the line (6 digits: `0.673` → `0.677`, −1.9 to +2.6 points, within the line). **On these rulings the 10 digits show no gain, and a loss of slightly more than 2 points cannot be ruled out.**
- **The other nine lines were met**: US rulings never used before (6 digits up; 10 digits down by no more than 2 points) and EU rulings never used before (6 and 8 digits up); all 8,742 items used in earlier versions together (6 digits up: `0.708` → `0.728`, +2.0 points, +1.4 to +2.6), and among them the Japanese customs answers and official descriptions; ruling-like text with e-commerce titles; and the 6-digit confidence. All but the confidence line were read at the lower end of the 95% interval.
- **First answers on short e-commerce titles and ruling-like text have not measurably changed.** On the 622 items together, 6 digits went from `0.531` to `0.548` (−0.2 to +3.7 points) and 10 digits from `0.377` to `0.390` (−0.6 to +3.2).
- **First answers on UK and EU rulings written in English did not improve.** On the held-out UK rulings (283), top-1 went `0.767` → `0.763` at 6 digits, `0.675` → `0.671` at 8 digits and `0.662` → `0.655` at 10 digits (a difference of 1 to 2 rulings each); the gold code is in the top five for `0.862` → `0.883`, `0.820` → `0.845` and `0.817` → `0.838`.
- **Confidence**: `2,823` of the 8,742 items got a 6-digit confidence of 0.9 or more (`2,715` before), and `0.951` of those are right (`0.950`). On the US rulings never used before: `182` of 1,178 (`186` before), `0.962` right (`0.941`). By the section of the correct code (sections with 30 or more such items), the ones that moved by 2 points or more: up: plastics and rubber (`0.787` → `0.822`, 101 items), leather, wood and paper (`0.841` → `0.864`, 44 items); down: vehicles and instruments (`0.977` → `0.909`, 44 items). Plastics and rubber, leather, wood and paper, base metals, and stone, glass and precious metals remain below `0.90`.
- **Leaving out items whose text also occurs in the training rows gives the same picture**: on the remaining 7,112 of the items used in earlier versions, `0.674` → `0.697` (+2.3 points).
- **Two of the lines set for the development items were narrowly missed.** They were: the share of items with a 6-digit confidence of 0.9 or more does not fall (`1,507` → `1,502` of 4,365 items; they are right `0.962` → `0.968` of the time), and the EU 10 digits on UK and EU rulings do not fall more than 3 points even at the lower end of the 95% interval (`0.637` → `0.629` on 364 items; −0.8 points, −3.9 to +2.2). Both are within the error: they show neither a loss nor a gain.

### Training the reader further

- **More real rulings.** The full collection of US rulings (202,606 rows), the EU rulings (EBTI, 170,428 rows) and the other sources that only the word tables used in `v0.12.0` now train the reader too ([data and licences](README.en.md#data)).
- **Training longer was not enough; adding rulings helped.** Training 12,000 steps further on the earlier material gave +0.4 points over `v0.12.0` at 6 digits on the 4,365 development items (−0.4 to +1.1) and was not adopted. This version, trained from there for another 11,018 steps with the rulings added, gave +1.1 (+0.3 to +2.0).
- **Ten layers are now at 4 bits instead of four** (the other 14 at 2 bits). The core went from `63.2` to `71.1 MB` and the EU pack from `3.1` to `3.4 MB`. The time per item is the same, and peak resident memory grows by about 8 MB (about `141 MB` with one pack, `148 MB` with both). The pip and npm download of the core goes from about `59` to `62 MB`.
- **The languages served are still English and Japanese.** A few EU descriptions in 21 other languages are in the training data, so other languages are read better than before, but far less accurately than English (3,288 development EU rulings not written in English: 6 digits `0.30` → `0.47`).
- After answering up to three questions (US, 827 development items), the 6 digits are +2.2 points (+0.5 to +4.0) and the 10 digits +2.1 points (+0.4 to +3.9). The number of questions went from 1.42 to 1.41.

### Passing the same text again

As with photos, the result of reading the last text is kept, so a follow-up answer, another tariff, or the real call after a text was read ahead of time is fast. The answers do not change. Time per call for a product text of about 280 characters with one photo, called in the order a screen would (medians, alternating with `v0.12.0` on the same machine; AVX2, two threads):

| Call | English text | Japanese text |
|---|---|---|
| Same text and photo again | `176 → 18 ms` | `429 → 18 ms` |
| Follow-up answers (three calls) | `173 → 16–18 ms` | `428–441 → 15–18 ms` |
| Final result (same tariff, US) | `175 → 16 ms` | `433 → 15 ms` |
| Final result (switched to the EU) | `186 → 30 ms` | `443 → 29 ms` |

- In sequences that mix tariffs, two tariffs at once, follow-up answers, attributes, adding and removing a photo, other texts in between and invalid requests, the answers are the same, character for character, as those of a binary that keeps nothing (same bundle; 392 responses of the binary and 152 of WebAssembly).
- Only the last text is kept, and only while the same instance keeps running. After a different text, the next call reads the text again (with the same answer).

### Photo pack

Photo vectors are added to the reader's vectors, so the pack was aligned with the new reader. Nothing was retrained: a matrix fitted on the pairs of old and new code vectors was multiplied into the last matrix ([how](docs/architecture.en.md#photo-pack-visionjson-visionbin)). On photos of e-commerce products not used in training, a photo takes the 6 digits from the name alone from `0.651` to `0.771` (218 items with a reliable label; `0.651` → `0.748` in `v0.12.0`). With a name and a description there is no clear gain. **Photo packs up to `v0.12.0` do not work with this core** (the fingerprint does not match, and the request gets an error).

### Tried and not adopted

| What was tried | Result |
|---|---|
| Product texts written by an LLM for 900 pairs of easily confused codes, differing only in the deciding fact, used to train the reader further | On such written texts, even those left out of training improved by 7 to 17 points, but real items (6 digits, 4,365 items) fell from `0.750` to `0.741` (−0.9 points, −1.6 to −0.3) |
| EU rulings in other languages translated into English and added to the training of the word tables (about 100,000 rows) | 6 digits −0.2 points (−0.8 to +0.3) |
| Similar rulings looked up by the reader's vectors and voting on the code (48,000 rows) | 6 digits −0.3 points (−0.5 to −0.1) |
| The photo pack used as it was, or aligned on pairs of product texts | With a photo and the name only, the former took the US 10 digits from `0.610` to `0.560`, the latter the 6 digits from `0.748` to `0.711` |

## v0.12.0

2026-12-26. **Better answers without questions, and the same 6 digits for every tariff.** New word tables score codes from the words in the text, the core alone decides the 6 digits, and the files are smaller. The weights of the 24-layer reader and of the photo pack are those of `v0.11.0`.

**Compared with the previous version** (share of correct first answers with no questions asked; the same items scored once with both versions, after this version was frozen):

| Text | Items | Digits | `v0.11.0` | `v0.12.0` | Difference (95% interval) |
|---|---|---|---|---|---|
| Post-training US rulings (name + description) | 1,291 | 6 | 0.636 | **0.673** | +0.037 (+0.018 to +0.055) |
| | | US 10 | 0.490 | **0.520** | +0.030 (+0.009 to +0.052) |
| Ruling-like text (ATLAS, all) | 200 | 6 | 0.660 | 0.650 | −0.010 (−0.060 to +0.035) |
| | | US 10 | 0.545 | 0.520 | −0.025 (−0.080 to +0.025) |
| E-commerce titles (HSCodeComp) | 422 | 6 | 0.483 | 0.474 | −0.009 (−0.045 to +0.024) |
| | | US 10 | 0.320 | 0.308 | −0.012 (−0.045 to +0.019) |
| Everyday goods | 98 | 6 | 0.929 | 0.949 | +0.020 (0.000 to +0.051) |
| Japanese customs answers (in Japanese) | 5,363 | 6 | 0.762 | **0.778** | +0.016 (+0.009 to +0.024) |
| Official descriptions (Australia, New Zealand, US, EU) | 1,398 | 6 | 0.466 | **0.556** | +0.089 (+0.069 to +0.109) |
| EU rulings (in English, issued after the training data) | 68 | 6 | 0.588 | 0.662 | +0.074 (−0.015 to +0.176) |
| | | EU 8 | 0.324 | **0.500** | +0.176 (+0.044 to +0.309) |
| | 47 | EU 10 | 0.277 | **0.511** | +0.234 (+0.106 to +0.383) |

- **One of the seven lines set before scoring was missed.** It said that ruling-like text and e-commerce titles together (622 items) must not fall by more than 1 point at 6 or at 10 digits. They went from `0.540` to `0.531` at 6 digits (−1.0 point, within the line) and from `0.393` to `0.377` at 10 digits (−1.6 points; 95% interval −4.4 to +1.1). The drop is within the noise, but **short e-commerce titles and ruling-like text did not improve**. The other six lines were met (post-training rulings at 6 and at 10 digits, Japanese customs answers, official descriptions, EU rulings, 6-digit confidence).
- **Confidence**: `2,715` of the 8,742 items got a 6-digit confidence of 0.9 or more (`2,282` before), and `0.950` of those are right (`0.945`). By the section of the correct code, machinery and electrical goods (`0.867` → `0.922`) and base metals (`0.786` → `0.852`) went up; leather, wood and paper (`0.919` → `0.841`, 44 items) and stone, glass and precious metals (`0.929` → `0.889`, 36 items) went down. Plastics and rubber remain low (`0.773` → `0.787`).

### The same 6 digits for every tariff

Up to `v0.11.0`, English input to the US pack was the one case that decided the 6 digits from the sum of the 10-digit scores, so the same item could get different 6 digits for the US and for the EU (or with no pack): `13.3%` of the English development rows.

- **The core alone decides the 6 digits and their confidence in the first response.** They are the same for the US, for the EU and with no pack; the 8 and 10 digits are picked inside those 6 digits. The core's manifest (`zeiban.json`) carries the mark `"decode": "hs6"`. A bundle from an earlier version has no mark, and today's executable still answers it the earlier way (conversely, executables up to `v0.11.0` do not read the mark and answer a new core the earlier way).
- **The lexical match weighs 1.5 times as much in longer texts** (English texts with 20 or more terms that the lexical index knows; `lamLong` in the manifest). In long descriptions the lexical match is the more reliable part.
- **A photo does not make the 6 digits differ between tariffs either.** The photo weights at the 2-, 4- and 6-digit levels come from one formula for every tariff.
- **A pack no longer works with the core of another release.** A pack's manifest now records the fingerprint of the core weights it was built for (`coreSha256`), and a mismatch is an error (before, only the shape of the tree was checked, so a pack for other weights was read as well). Packs kept by the pip and npm download option are used only when they match the sha256 pinned in the bundle; packs fetched by an earlier version are left alone and fetched again when needed.
- **After an attribute answer, the 6-digit confidence is computed again.** With the EU pack it used to stay at the value from before the answer, even when the 6 digits changed.
- **The check on revised packs** (`hts/rev_verify.py pack`) now requires, for the US as well, that the 6-digit answers and confidence match the previous pack exactly.
- **A damaged bundle or pack gives an error instead of a crash.** The executable keeps running when a pack lacks a section, has one of the wrong type or holds values that are not numbers. Repeated requests for a pack that does not open no longer use more memory each time.
- The questions keep their form (the 10 digits directly for the US, the 8 digits first for the EU).

### Word tables

Small tables that score codes directly from the words in the text. Separate from the 24-layer reader, they hold single words, word pairs, the first and last letters of longer words, and two- and three-character pieces of Japanese; their scores are added to the reader's ([how it works](docs/architecture.en.md#word-tables)). They train on a CPU, and adding a country only adds 8- and 10-digit nodes to its pack.

- Besides the reader's training data, they are trained on the US rulings up to September 2025 (without those used for evaluation and those revoked), the EU rulings (EBTI) written in English, and official descriptions of Australia, New Zealand, the EU, the US and the UK, among others ([sources and licenses](README.en.md#data)).
- **The 8 and 10 digits improved as well, through nodes in the tariff packs.** Given the correct 6 digits (`prefix`), the first EU 8-digit answer is right for 0.880 of the 283 held-out UK rulings (`v0.11.0`: 0.735).
- **The gain is larger for goods that resemble a training ruling.** Some of the 421 UK and EU rulings used for comparisons during development do (the same company's product in another color or model). On all of them the 6 digits went from 0.660 to 0.736, the EU 8 digits from 0.475 to 0.634 and the 10 digits from 0.473 to 0.637 (364 items at 10 digits); on the 257 without a similar ruling, from 0.588 to 0.654, from 0.444 to 0.541 and from 0.448 to 0.538 (210 items).
- **Languages other than English and Japanese remain out of scope.** On EU rulings in other languages (German, French and others; 3,288 items), the 6 digits went from 0.283 to 0.298.

### Smaller files

The answers do not change. The core and the packs share one lossless form (`format: 3` in the manifest). Even with the word tables, the core went from `65.9` to `63.2 MB`, the US pack from `6.3` to `4.2 MB` and the EU pack from `5.8` to `3.1 MB`. The pip and npm downloads grow by the word tables (core from about `56` to `59 MB`, US pack from `2.6` to `4.1 MB`, EU pack from `2.6` to `3.1 MB`). The first answer comes about 0.06 s later and peak resident memory grows by about 22 MB (0.04 s and 13 MB with the core alone). Executables up to `v0.11.0` cannot read this form: they stop at load and give no answer. Today's executable still reads the earlier forms ([how it works](https://github.com/ikenokazuki/zeiban/blob/v0.13.0/docs/architecture.en.md#compression-format-3-in-the-manifest-since-v0120)).

## v0.11.0

2026-12-23. **A smaller core with the same answers.** The index, the token embeddings and the names are compressed without loss: `zeiban.bin` went from `74,985,864` to `65,895,496` bytes (the pip and npm download from about `59` to `56 MB`). Only the terms in use are unpacked, during the computation. Weights and confidence coefficients are unchanged ([how it works](https://github.com/ikenokazuki/zeiban/blob/v0.13.0/docs/architecture.en.md#compression-format-3-in-the-manifest-since-v0120)).

- **Answers**: with the same packs, 4,847 text-only requests (US, EU, 6 digits only, Japanese, and follow-up calls) and 650 requests with a photo gave the same answers as `v0.10.0`, character for character.
- **Speed and memory** (same machine, three alternating rounds against `v0.10.0`; 64 items, AVX2, two threads): median per item `135.4 → 137.0 ms` (median per-item ratio `+1.5%`), loading `14.1 → 20.3 ms`, peak resident memory `108.2 → 104.5 MB` (40 items).
- **Earlier binaries cannot read this core.** The binary, WebAssembly and `py/zeiban.py` up to `v0.10.0` stop while loading it (they never return a different answer). pip and npm install matching versions. If you place the files yourself, replace the binary and the core together, or restore the original form with `hts/pack_core.py unpack`.
- This version's binary still reads the cores of earlier versions as they are.
- **The EU pack** now uses the table of 2026-12-21 (`XI-20261221`; 10-digit lines `16,702 → 16,709`, none removed), without retraining. The US pack and the photo pack are the same files as `v0.10.0`.
- The binary is about `2.2 MB` (`2.1 MB` in `v0.10.0`); WebAssembly went from `673,231` to `697,954` bytes.

## v0.10.0

2026-12-23. **Product photos can be used together with the text (optional).** Needs the photo pack (`vision.json` and `vision.bin`, `36.1 MB`; `zeiban[vision]` in pip, `zeiban-vision` in npm). The core and the tariff packs are the same files as `v0.9.0`. Answers without a photo are the same as `v0.9.0`, character for character (checked on 4,721 requests: US, EU, 6 digits only, Japanese, and follow-up calls).

- **Use**: add `imageBase64` to the request, `classify(req, image=…)` in Python, or `classify(req, k, { image })` in JavaScript. Native binary only, not WebAssembly ([README](README.en.md#adding-a-photo)).
- **Effect** (original photos of 650 e-commerce products not used in training; top-1 at 6 digits; labels given by a large language model that read the text only): name only `0.386 → 0.480` (`+9.4` points, 95% interval `+6.5` to `+12.5`). Name and description `0.511 → 0.526` (`+1.5`, `−1.9` to `+4.8`), so it is not clear that it helps. On the 218 items with a reliable label: `0.601 → 0.752` and `0.771 → 0.835`. Some answers become wrong with a photo.
- **Confidence**: coefficients unchanged. With a photo, accuracy at a 6-digit confidence of 0.9 or more did not drop (reliable labels: US pack `0.92 → 0.95`, no pack `0.89 → 0.93`; the share of such answers went from `17%` to `30%` and from `12%` to `20%`).
- **Speed and memory**: one photo adds `0.43 s` (median, AVX2, two threads). Peak resident memory is `115 MB` with 1000 × 1000 photos (`108 MB` with text only). The weights of the photo pack are read and unpacked one matrix at a time.
- **How it was made**: the image side of `google/siglip2-base-patch16-224`, trained on the photos and texts of 12,036 e-commerce products, with every matrix at 4 bits, then compressed losslessly with a Huffman code (`46.8 MB → 34.0 MB`).
- The binary is now about `2.1 MB` (`1.1 MB` in `v0.9.0`; the rest reads image files and runs the image reader). WebAssembly is `673,231` bytes.
- **Fixed the Linux binary on the release page.** `zeiban-linux-x86_64` of `v0.8.2` and `v0.9.0` pointed at a path of the machine it was built on and did not start on other Linux systems (the binaries in pip and npm were not affected). From this version it is the same file as in the pip wheel (manylinux).

### Tried and not adopted

- **A 2-bit photo pack** (`30.4 MB`): close to 4 bits for name plus photo (`−2.3` points at 6 digits, interval `−5.5` to `+0.5`), but much weaker at reading the photo itself (`−13.8` points at 6 digits from the photo alone).
- **Training the 4-bit pack for 20 epochs instead of 8**: no better, and `−5.1` points from the photo alone.
- **The image part of the existing reader (`embeddinggemma-2`)** instead of `SigLIP-2`: 6 to 13 points lower and about 8 times slower.

## v0.9.0

2026-12-19. **Question improvements: summed 6-digit probability mass ordering (`sum6`) for single-tariff `heading6`, and a unified top-level 6-digit question (`questions`) for multi-tariff requests.** The core (`zeiban.bin`), US pack (`tariff-us.*`), and EU pack (`tariff-eu.*`) are unchanged from `v0.8.2` (only `zeiban.json`'s pack release pin is updated to `v0.9.0`). Turn-0 predictions (top-1 code, alternates, `sixDigit`, scores, and calibrated confidences) are identical to `v0.8.2`.

- **Single-tariff Stage-2 `heading6` summed 6-digit probability mass ordering (`sum6`)**: ranks 6-digit options by the sum of their 10-digit probability masses descending (ties by 6-digit code ascending, keeping the top-1 6-digit code first) instead of first-seen leaf order. Zero regressions across all 3 development sets and all 11 modes:
  - US dev (`462` items): `always_3_nonone` 10d `0.7385 → 0.7446` (`+0.61%`, `atlas10 +0.75%`, `hcc10 +0.48%`), `always_3_none` 10d `0.7688 → 0.7735` (`+0.48%`, `hcc10 +0.95%`), `ask_3_none` 10d `0.7256 → 0.7303` (`+0.48%`, `hcc10 +0.95%`).
  - EU held-out UK rulings (`296` items): `always_3` 6d/8d/10d `0.9324→0.9392` / `0.8975→0.9046` / `0.8741→0.8777` (`+0.68% / +0.71% / +0.36%`), `always_4` 10d `0.9281 → 0.9388` (`+1.08%`), `reach_8` `given6` 8d/10d `0.9964/0.9963 → 1.0000/1.0000`.
  - Japanese dev `J_300` (`300` items): `±0.00%`.
- **Multi-tariff top-level unified 6-digit question (`questions`)**: backward-compatible addition alongside existing `tariffs.<name>.questions` when two or more tariffs are requested (`"tariff": ["us", "eu"]`). Under `"questionMode": "guided"` and `prefix` shorter than 6 digits, skips country-specific attribute questions and merges each country's 6-digit probability sums via `max_p` (ties by sum descending, then 6-digit code ascending), protecting every requested country's top-1 6-digit code in the 5 options (`probabilityMass = max_p / sum(max_p)`, `ask` = OR across countries, `confidence` = min across countries, core `label6`/`labelJa`/`diffLabelJa`, no single-country `code`/`dutyRate`, `noneOfThese` when more candidates remain). Returns `[]` once `prefix` has 6+ digits, for single-element lists, or with `"questionMode": "prefix"`.
  - Development evaluation (vs `v0.8.2`, with `noneOfThese`):
    - Total pre-6-digit US+EU questions: **cut `57%–63%`** (US `3.457→1.271` / `2.729→1.091`, EU `3.206→1.203` / `2.524→1.081`, JP `3.127→1.197` / `2.740→1.177`).
    - EU held-out UK rulings: `always_3` 8d `0.8975→0.9399` (`+4.24%`), 10d `0.8741→0.9317` (`+5.76%`, avg questions `2.493→2.209`); `ask_3` 10d `0.8094→0.8921` (`+8.27%`, OR trigger raises avg questions `1.747→1.966` and `t0_ask 0.706→0.905`); `reach_8` `given6 1.0000/1.0000` (avg questions `3.014→2.514`).
    - US dev: `always_3_none` 10d `0.7688→0.7711` (`+0.24%`, `hcc10 +0.48%`, avg questions `2.255→1.933`); `ask_3_none` 10d `0.7256→0.7327` (`+0.71%`, `hcc10 +1.43%`, avg questions `1.714→1.483`).
    - Japanese dev `J_300`: US `0.9333` (`±0.00%`), EU `always_3` `0.9200→0.9333` (`+1.33%`), `ask_3` `0.9000→0.9333` (`+3.33%`).
  - **Caveats**: top-level `questions` expects the caller to implement `noneOfThese` (without it, US `always_3_nonone` 10d drops `-3.71%`, `hcc10 -6.67%`). Even with `noneOfThese`, US **6-digit** accuracy alone has a non-significant dip (`-0.85%–-1.09%`, 95% CI spans 0), while final 10-digit accuracy improves.
- **Reference implementation & tests**: mirrored in `py/zeiban.py` with unit and integration tests across Rust (`rs/src/main.rs`), WASM, and Python (`python/tests/tariff_test.py`, `js/tests/tariff_test.mjs`, `js/tests/npm_check.mjs`).
- The binary is `1,098,704` bytes stripped; WebAssembly is `673,247` bytes.

### Tried and not adopted

- **Keeping country-specific attribute questions in the multi-tariff flow (`U_min_merge50`, `U_min_maxp`, `U_avg_maxp`)**: scored lower on US `always_3_none` / `ask_3_none` 10d (`0.7616–0.7640` vs `0.7711` for `U_noattr_maxp`) while adding attribute turns.
- **Averaged 6-digit probability (`merge_p6`)**: trailed `max_p6` on JP `J_300` (`0.9300` vs `0.9333`), EU `always_3` 8d (`0.9364` vs `0.9399`), and US `always_3_none` / `ask_3_none` 10d (`0.7674/0.7290` vs `0.7711/0.7327`).
- **`min_merge50` per-country cap**: offered no accuracy or simplicity advantage over `no_attr` + `max_p6`.

## v0.8.2

2026-12-18. **Trained only the EU pack's 8- and 10-digit levels.** The core (`zeiban.bin`), the US pack (`tariff-us`), and how the 6 digits and 6-digit confidence are decided are unchanged from `v0.8.0` (verified on 4,365 development rows for US responses and on 4,365 development rows + 296 held-out UK rulings for EU 6-digit answers and confidence). Because npm already has `0.8.1`, this release is `v0.8.2` and includes the Windows npm package rename from `0.8.1`.

- **EU pack training and disabling cross-country `doc_leaf` BMX.** In `v0.8.0`, `node4` vectors under the same 6-digit code were identical in `tariff-eu.bin`, and the remapped US-to-EU `doc_leaf` BMX acted as noise at 8 and 10 digits. `doc_leaf` is now set to `0xFFFF` (disabling 8- and 10-digit BMX while keeping the core's 2-, 4- and 6-digit BMX untouched), and the 8- and 10-digit node vectors (`M2`: linear projection + L2-regularized node residuals) and structure priors (`Other` and last-branch) are trained on the training split of UK rulings (5,683 items). No int4 quantization drop was observed.
- **Held-out UK rulings (`296` items: `283` at 8 digits, `278` at 10 digits) vs `v0.8.0`**:
  - 8 digits (CN): top-1 `0.466 → 0.488`, top-5 `0.661 → 0.746` (`+0.085`), `given6` `0.667 → 0.697` (ties "always the last line" `0.697`).
  - 10 digits (TARIC): top-1 `0.414 → 0.471`, top-5 `0.633 → 0.723` (`+0.090`), `given6` `0.584 → 0.665` (beats "always the last line" `0.650` by `+0.015`, `+0.081` over `v0.8.0`).
  - Guided questions after fixing the 6 digits: `100%` reach the right 8 and 10 digits (`1.20` questions on average, at most `7`, vs `8` in `v0.8.0`).
- **Refitted EU 8- and 10-digit `calib2`** on the training split of UK rulings only: on held-out UK rulings, `confidenceScore >= 0.9` covers `22` items (`7.9%`) at `86.4%` accuracy (`19/22`), with `ask: true` on `209/296` items.
- **Revision-follow and CI updates**: switched npm publishing in `.github/workflows/wheels.yml` from staged approval to direct `npm publish` via Trusted Publishing, and updated `hts/split.py rebuild` so future EU revisions (such as CN 2027) preserve `v0.8.2`'s trained node vectors (`alpha8`/`alpha10`), `node.bias`, disabled `doc_leaf`, and `calib2`, initializing only new nodes with `blend` and structure priors.
- The binary is `1,074,128` bytes stripped; WebAssembly is `646,604` bytes.

## npm 0.8.1

2026-12-18. A version of the npm `zeiban` only (PyPI, the GitHub release and the bundle stay at v0.8.0).

- **The Windows executable package is now `zeiban-bin-windows-x64`.** npm refused to publish `zeiban-bin-win32-x64` ("Package name triggered spam detection"), so the npm `zeiban` 0.8.0 runs WebAssembly on Windows. From 0.8.1, Windows uses the native executable too (the OS given to npm is still `win32`).
- The executable, WebAssembly and core are the same as v0.8.0. The executable packages (5) are 0.8.1 as well, to match `zeiban`. The packs (`zeiban-tariff-us`, `zeiban-tariff-eu`) 0.8.0 still work.

## v0.8.0

2026-12-17. The bundle was split into a core up to 6 digits and a tariff pack per country for 8 and 10 digits, and a pack for the EU tariff (CN 8 digits, TARIC 10 digits) was added. **English US answers (top-1, alternates, confidence) are those of v0.7.0.** For Japanese input the core decides the 6 digits (the US 6-digit answers change).

- **Core and tariff packs.** `zeiban.bin` (`75.0 MB`) holds only the reader, tokenizers, lexical index, and the 2-, 4- and 6-digit node vectors and names (English and Japanese). The 8- and 10-digit nodes, row texts, duty rates, units and attributes moved to the packs (`tariff-us` `6.3 MB`, `tariff-eu` `5.8 MB`). `"tariff"` in the request picks the country; a list (`["us", "eu"]`) returns both in one call (`tariffs` in the response). Without a pack it answers up to 6 digits. A pack whose manifest `coreTreeId` differs from the core's `treeId` is refused. Responses gained a `tariff` field.
- **EU pack.** Built from the Northern Ireland edition of the HMRC Trade Tariff API (the EU CN and TARIC; fetched 2026-12-16; Open Government Licence v3.0). The 8- and 10-digit nodes are not trained (the mean of the US nodes under the same 6-digit code). Within a 6-digit code, the order comes from word overlap (each index document is remapped to the EU line whose official text shares the most words) and a prior weight on "Other" lines (`6.0` at 8 digits, `3.5` at 10 digits). The 6 digits come from the core's 2-, 4- and 6-digit levels alone. No duty rates or units. On held-out UK rulings, top-1 without questions is `0.700` at 6 digits, `0.466` at 8 and `0.415` at 10. Answering the 8- and 10-digit questions correctly after the 6 digits always reaches the 10 digits (“none of these” lets every line below be reached; `1.2` questions on average, at most `8`).
- **6-digit confidence coefficients in the core.** Without a pack and for the EU, the 6-digit confidence uses `calib6` in the core's manifest.
- **The US pack decides as v0.7.0 did.** Deciding the 6 digits with the core alone reduced the English development items (462) with a confidence of 0.9 or more from `87` to `54` (their accuracy `+0.025`). So the US pack alone keeps deciding the 6 digits from the 10-digit scores. On the development rows (1,791 English, 2,574 Japanese) and 13 sets of follow-up calls after answers, the US responses were identical to the `v0.7.0` release, questions included (English rows).
- **For Japanese input the core decides, for the US too.** Input in which kana and kanji make up at least 20% of the non-space characters. On Japan Customs development items (858 items × 3 forms): 6-digit top-1 `0.756 → 0.796`, items with a 6-digit confidence of 0.9 or more `26.7% → 35.5%` (their accuracy `0.962 → 0.969`). English rows are unchanged character for character (2,087 rows). Japan Customs test items (1,788; scored once): 6-digit top-1 `0.695 → 0.740` for product name only (95% interval of the change `+0.032` to `+0.058`), `0.842 → 0.855` for name + summary (`+0.002` to `+0.024`), `0.677 → 0.691` for facts only (`+0.002` to `+0.026`). Items with a confidence of 0.9 or more: `610 → 727`, `457 → 666`, `213 → 392` (right `0.955`, `0.985`, `0.921` of the time).
- **8-digit question (EU).** With the EU pack, once the 6 digits are settled, if more than 5 10-digit lines lie under them and they split into at least 2 8-digit codes, the 8 digits are asked first (`kind: "heading8"`). The candidates of 8- and 10-digit questions are all lines under the settled leading digits, with "none of these" when they do not fit. Its `ask` is `true` when the 8-digit or the 10-digit confidence is low. The US and earlier bundles keep the `v0.7.0` questions.
- **Packages.** Plain `pip install zeiban` is the core only (up to 6 digits); the US and the EU come as extras (`zeiban[us]`, `zeiban[eu]`; packages `zeiban-tariff-us`, `zeiban-tariff-eu`). The npm `zeiban` uses a native binary for the OS and CPU when installed (`zeiban-bin-<os>-<cpu>`, optional dependencies) and WebAssembly otherwise; the packs are `zeiban-tariff-us` and `zeiban-tariff-eu`. A missing pack is downloaded from the release only on opt-in and checked against the sha256 in the core's manifest.
- **Revisions rebuild only the pack.** `hts/split.py rebuild` (US `blend`; EU `parent`, nothing carried over by code) and `hts/rev_verify.py pack` (same core; for the EU, 6-digit answers and confidence identical to the previous pack; native binary and WebAssembly agree). The EU tariff is watched weekly (and on January 2). Rebuilt packs also go to PyPI and npm as `zeiban-tariff-<country>`.
- **Earlier one-file bundles still load.** A bundle whose manifest has no `treeId` (up to `v0.7.0`) looks for no packs. With the `v0.7.0` bundle, the responses match the `v0.7.0` binary character for character, questions included (4,365 development rows).
- **Speed and memory** (the README's 128 public texts, same machine): reader and scoring time in the same range as `v0.7.0` (AVX2 median: core + US `112.6–125.8 ms`, `v0.7.0` `111.3–118.3 ms`; p95 `422.1–440.7 ms` and `411.0–438.5 ms`). Peak resident memory `117.2–118.4 MB` (`v0.7.0`: `118.7 MB`); about `121 MB` for a request for both US and EU.
- **The Python reference implementation (`py/zeiban.py`) reads the core and packs too.** It finds packs and handles the request's `tariff` as the native binary does, and still reads earlier one-file bundles. Against Rust with `ZEIBAN_FP32=1`, on 200 requests built from 15 development rows (US, EU, both, core only, the `v0.7.0` bundle), every field, text and question of the responses is the same (max score difference `8.2e-05`). Hugging Face now holds the `v0.8.0` core and the US and EU packs (the `v0.7.0` bundle is at revision `v0.7.0`).
- The binary is `1,074,128` bytes stripped; WebAssembly is `646,605` bytes.
- Added `docs/architecture.en.md` (Japanese: `docs/architecture.md`) on how it works.

### Tried and not adopted

- **Deciding the 6 digits the v0.7.0 way for every country** (moving the US 8- and 10-digit nodes into the core, about 4.5 MB larger): slightly better on English US items (development 6-digit top-1 just under `+0.01`), but lower for Japanese (`0.796 → 0.756`), UK rulings at 6 digits (`0.700 → 0.678`), and EU 8/10 digits (`0.466 / 0.415 → 0.452 / 0.394`).
- **Carrying the EU 8- and 10-digit nodes over by code, or building them by reading the official text with the reader** (`blend`, `encoder`): both lowered the EU 6 digits (development top-1 `0.629` and `0.539`; v0.7.0 `0.695`) and were worse than "always the last line" within a 6-digit code. For untrained nodes, closeness to the official text gives nothing beyond "Other".
- **Asking 8 digits first for the US too**: 10-digit accuracy on development items (mean of ruling-like text and e-commerce titles) went `0.720 → 0.681` within 3 questions in the always-ask flow (`0.738` with a fourth question), and `0.679 → 0.625` when following `ask`. Up to 6 digits the flows are identical. The US keeps the `v0.7.0` questions.
- **The "Other" weight that maximizes top-1** (`11.5` at 8 digits, `10.0` at 10): top-1 `+0.003–0.004`, but the share of gold codes in the top 5 fell by `0.04–0.05` (non-"Other" lines of the right 6-digit code dropped and other 6-digit codes filled in). The smallest values within one standard error (`6.0`, `3.5`) were taken.

## v0.7.0

2026-12-15. Japanese names (up to 6 digits) in the response. **Answers, confidence and English wording are the same as `v0.6.2`.** The bundle is built from the current `2026HTSRev24` and gains the section `label_ja` (`81.2 MB`).

- **Japanese names up to 6 digits.** Responses now carry `descriptionJa` on `hsCode` and `alternates` (the Japanese names of the chapter, heading and subheading joined with ` > `), `labelJa` and `diffLabelJa` on the options of the 6-digit question, and `labelJa` on the 2-, 4- and 6-digit options of `"questionMode": "prefix"` questions. The wording is that of the annex of Japan's Customs Tariff Act (e-Gov Law Search; version in force from 2026-06-01), as published. 8 and 10 digits (US-specific lines) and the options of the 10-digit question stay English only. For a number with no heading or subheading line in Japan's schedule (27.16), `descriptionJa` is the chapter title only.
- **New bundle section `label_ja`** (one Japanese line per 2-, 4- and 6-digit node; about 0.9 MB). It is recreated from `hts/ja/hs6_ja.json` on every bundle build. The `v0.6.2` binary ignores it (same responses); the new binary gives no Japanese fields on earlier bundles (other fields unchanged).
- **Answers, confidence and English wording are unchanged** (same weights). On the `2026HTSRev24` bundle, the responses to 68 inputs minus the Japanese fields are identical, character for character, to those of the `v0.6.2` binary and WebAssembly (`hts/ja_verify.py`).
- **Weekly refetch of Japan's tariff schedule** (`.github/workflows/ja-labels.yml`). The table is committed to main only when it changed and passes its checks; otherwise an issue is opened. A missing Japanese line never stops the build of a US revision bundle.
- **Speed and memory** (the same 128 public texts and machine as in the README): peak resident memory `117.85 → 118.81 MB` (the mapped Japanese section), median per item `114.03 → 114.74 ms`, p95 `404.31 → 424.98 ms` (within run-to-run variation).
- **The pip package `zeiban` `0.7.0` uses `zeiban-bundle` `0.7.0`** (the bundle with the Japanese section); the npm package `zeiban` `0.7.0` ships the same bundle.
- The release binary is built without the build machine's folder paths (`--remap-path-prefix`).
- The README no longer says that every question comes in English and Japanese (the options of the 10-digit question have always been English only).

## v0.6.2

2026-12-08. Easier to install, and faster on ARM64. **Answers and confidence on x86-64 are the same as v0.6.1** (identical responses on 1,200 development requests). The bundle (`zeiban.bin`, `zeiban.json`) is the same file as in v0.6.1.

- **The pip package `zeiban` (`0.6.2`).** Wheels with the native Rust binary (Linux x86-64 and ARM64 for glibc and musl, macOS Intel and Apple silicon, Windows x64) and a thin Python wrapper that keeps the binary running and sends it one request per call (`from zeiban import Zeiban`). Its only Python dependency is `zeiban-bundle` (`0.6.1`: the bundle of the v0.6.1 release); no PyTorch, no NumPy. `Zeiban()` and `python -m zeiban` work without arguments.
- **The bundle ships in the npm package (`0.6.2`).** `0.6.1` needed a separate download; now `npm install zeiban` is enough for `open()` and `npx zeiban` (about 62 MB to download). Passing a bundle folder still works.
- **Dedicated ARM64 kernels (NEON).** On ARM64 the 24-layer reader (dynamic `int8` linear layers, fp32 linear layers, RMS norm, GELU, attention, node dot products) now uses NEON instructions. Against the plain Rust path, the median per item went from `894` to `283 ms` on Linux ARM64 and from `784` to `260 ms` on macOS ARM64 (the same 64 inputs, GitHub-hosted runners). Against AVX2 on x86-64, the top 10-digit answer and the 6-digit answer match on `63–64/64`. The binary attached to the release is still the Linux x86-64 one; ARM64 binaries are inside the pip wheels (or build from source). `ZEIBAN_PORTABLE=1` switches back to plain Rust. The kernel tests now run on ARM64 too and compare the fp32 linear layers, RMS norm, GELU, attention and node dot products with the plain Rust path.

### Added after the release (2026-12-08; the release files are unchanged)

- **Revision bundles now reach PyPI and npm.** A bundle rebuilt for a new HTS release used to be available only as a GitHub release (`<base version>-hts-<HTS release>`, created as a draft and published by hand). When it is published, the jobs `rev`, `rev-pypi` and `rev-npm` in `.github/workflows/wheels.yml` put the same bundle into `zeiban-bundle` on PyPI (version `<base version>.post<n>`) and stage `zeiban` on npm (version `<base version>-hts.<n>`), where `n` joins the year and the number of the HTS release (`2026024` for `2026HTSRev24`; the rule is in `hts/rev_pkg.py`). They first check the sha256 and the HTS release of the bundle and run it through both packages. A `dry_run` input builds and checks without publishing.
- The `-hts.` versions on npm get the `latest` tag: `npm install zeiban` and `npm install zeiban@latest` install them, but a range such as `^0.6.2` in `package.json` does not move to them by npm's rules.

### What did not help

- **A pip package that runs the WebAssembly build through wasmtime**: one wheel for every OS, but about 6 times the time of the native binary (AVX2) on the same inputs, and slower than the native binary on ARM64 as well (1.4–1.6 s against 0.9 s). The package ships the native binary instead.
- **The ARM dot-product instruction (SDOT)**: its intrinsic is not available on stable Rust (1.91). The kernels use baseline NEON only, without inline assembly.

## v0.6.1

2026-12-05. A usability update; answers and confidence unchanged.

- **An invalid line no longer stops the process.** A line with broken JSON or with a `prefix` or `skip` of the wrong number of digits used to make the command-line entry points (the native binary, `node js/zeiban.mjs`, `python3 py/zeiban.py`) exit, leaving the following lines unanswered. They now print `{"error": "reason"}` in place of that line and go on (one output line per input line). Library calls (`classify` in JS and Python) still throw.
- **Units of quantity (`units`) in the response.** The "Unit of Quantity" column of the tariff schedule is returned for the top answer and for each alternate, in the official wording (e.g. `["doz.", "kg"]`). The bundle gains two sections (`units`, `leaf_units`; `zeiban.bin` grows from `80,206,488` to `80,247,212` bytes). The existing sections are untouched, so answers, scores and confidence are the same (checked on development items: responses equal the previous version once `units` is removed). `hts/rev_update.py` rebuilds the units on a tariff revision and `hts/rev_verify.py` checks them against the JSON.
- **A non-string `prefix` (a number, for example) is now an error.** The native binary and WebAssembly used to ignore it silently, so a caller who meant to narrow the answer did not. The Python implementation already rejected it.
- A binary of an earlier version given the new bundle skips the new sections and answers as before (no `units`). The new binary given an earlier bundle omits `units`.

### Added after the release (2026-12-05; the release files are unchanged)

- **The npm package `zeiban` (`0.6.1`).** It holds the same `zeiban.wasm` as the release (sha256 `7a56eb55…`) and the wrapper `js/zeiban.mjs`. New in the wrapper: `open(dir)`, which reads a bundle folder, and `npx zeiban <bundle folder>` (without a `zeiban.wasm` argument it uses the one next to the wrapper). The earlier calls (`node js/zeiban.mjs zeiban.wasm bundle`, `load(wasm, manifest, bundle)`) work as before. The bundle (80 MB) is not in the package.
- **Checked on ARM64.** On Linux ARM64 and macOS ARM64 (GitHub-hosted runners) the native binary builds, passes its tests and runs, and `zeiban.wasm` runs. It is slow there because no dedicated kernels exist yet (about `0.9 s` median per item for the native binary; AVX2 on x86-64 takes `0.10 s` on the same inputs). Numbers are in [README.en.md](README.en.md#by-machine-and-runtime-same-inputs); the scripts are `bench/` and `.github/workflows/arm64.yml`.
- **Corrected how the README states WebAssembly speed.** The "5 items, `256.9 ms/item` on average" figure came from five short texts. Measured again on the same inputs as the native binary (64 items, median 78 tokens), the median is `0.60 s` per item on x86-64, about 6 times the AVX2 time.

### What did not help

- **A linear term on the reader's query vectors in the first-response confidence** (an attempt to give more items a confidence high enough to accept as is): either the 256-dim vector of the same level or the five levels concatenated (1,280 dims), six settings in all (two forms × three ridge strengths), measured out-of-fold on development items. Accuracy among high-confidence items rises (`0.911 → 0.926` on post-training rulings), but the share of post-training rulings at `>= 0.9` does not (`0.218 → 0.214`), and every setting that does raise the share lowers the accuracy of some section by 0.05 or more. No setting met all the lines set before measuring, so it was not adopted.

## v0.6.0

2026-12-04. A question-flow-only update.

- **"None of these" on the 6-digit question.** When more candidates remain beyond the options shown (at most 5), the question carries `noneOfThese` (`label`, `labelJa`, `skip`). Calling again with its `skip` as the input `skip` excludes the 6-digit codes already shown and returns the next options (at most 5), without an attribute question in between. The input `skip` accepts strings of 2, 4, 6, 8 or 10 digits.
- The bundle (`zeiban.bin`, `zeiban.json`) is the same as `v0.5.1`; only the runtimes (Rust, WebAssembly, Python) change. Responses to calls without `skip` are identical to `v0.5.1` except for the added `noneOfThese` field (checked on `1,020` development and synthetic items).
- Effect on development post-training rulings (questions answered correctly, always-ask flow, up to 3 questions; not measured on the test items):

  | True section | Items | 6 digits | 10 digits | Questions on average |
  |---|---|---|---|---|
  | Plastics/rubber (Ch. 39–40) | 71 | 0.634 → 0.690 | 0.620 → 0.662 | 1.51 → 1.90 |
  | Base metals (Ch. 72–83) | 161 | 0.776 → 0.851 | 0.758 → 0.826 | 1.74 → 2.15 |
  | Machinery/electrical (Ch. 84–85) | 311 | 0.871 → 0.945 | 0.859 → 0.907 | 2.08 → 2.34 |
  | Other sections (random 400) | 400 | 0.870 → 0.923 | 0.825 → 0.858 | 1.89 → 2.17 |

  The line set before measuring (6 digits on plastics + base metals up by `+0.05` or more, lower end of the 95% interval above 0) was met: `+0.069 [+0.039, +0.103]`.
- Right after "none of these", the new top answer is rarely right (`9.9%` at 6 digits over `111` such responses). Its 6-digit confidence is below `0.5` every time, so the confidence does not overclaim there.

### What did not help

Attempts to improve the three sections that are wrong more often even at a high confidence (plastics/rubber, base metals, machinery/electrical), neither of which met the pre-set line on development post-training rulings:

- **Adding post-training rulings to the lexical index** (first half by ruling number added, second half scored): 6-digit top-1 on the three sections stays at `0.474 → 0.470`; other sections rise slightly (`0.639 → 0.657`). The misses do not come from a lack of similar goods in the index.
- **Adding one residual ("other") heading as an extra option on the 6-digit question**: `+0.013` at 6 digits on plastics + base metals after the questions (the line was `+0.05`). Offering the next five options through "none of these" worked better.

## v0.5.1

2026-12-04. A confidence-only update.

**v0.5.1** changes no answer (top-5 codes and scores are identical to `v0.5.0` on every held-out item) and only revises the first-response confidence formula (`calib2` in the manifest; `zeiban.bin` is unchanged). Items with `sixDigitConfidence >= 0.9` grow from `112/720` to **`146/720`** on the test sets (accuracy `95.5% → 95.2%`), from `241` to `329` rows on post-training rulings (name + description, `92.9% → 90.9%`), and from `152` to `457` items on Japan Customs (name + summary, `98.0% → 98.9%`). The 10-digit high-confidence band is unchanged ([below](#confidence-compared-with-v050)).

### Confidence (compared with v0.5.0)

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

With the revised first-response confidence, the flow that follows `ask` moves slightly: on the main English measure it reaches `0.408 → 0.513 → 0.637 → 0.696` (`v0.5.0`: `0.699` after 3 questions). The always-ask flow is unchanged (`0.760`).

### What did not help

Attempts to give a high 6-digit confidence evenly across kinds of goods, none of which met the pre-set line on dev: per-section offsets in the confidence formula (accuracy at `>= 0.9` fell to `0.89` on post-training rulings); 13 features built from the model's own scores for the 10-digit confidence (log loss `0.577 → 0.591` with all of them); agreement with a second, separately trained model (still `0.65` 6-digit accuracy on plastics, base metals and machinery when both agree); and agreement with lexically retrieved rulings (`0.62 → 0.80` on those sections, short of `0.85`; the right 6-digit code is among the top-5 retrieved rulings for only `15%` of the confident misses).

## v0.5.0

2026-12-03.

**v0.5.0** keeps 0-turn predictions **bit-identical (`1e-9`) to `v0.4.0`** while lifting held-out guided 10-digit accuracy (`Flow B2`, max 3 turns / <=5 choices) from `40.8%` to **`76.0%`** on the main English measure (`HSCodeComp` `32.0% -> 76.8%`). Earlier `v0.4.0` (`80.1 MB`), `v0.3.0` (`55.1 MB`), and `v0.2.1` (`61.0 MB`) bundles still work with the `v0.5.0` binary.

### Answering questions (`Flow B2` against the `prefix` questions of v0.4.0)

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

On post-training rulings:

- **`v0.5.0` (`1e-9` exact 0-turn match with `v0.4.0`) with `Flow B2` guided questions** (avg `4.38–4.46` choices): 10-digit (`1,291` rows) reaches `b2_ask` **`0.490 → 0.603 → 0.743 → 0.787`** (`1.32` avg q) and `b2_always` **`0.490 → 0.607 → 0.773 → 0.830`** (`[0.809, 0.849]`, `1.92` avg q); 6-digit (`1,403` rows) reaches **`0.850`**.

### WebAssembly

- **v0.5.0 enables WASM SIMD128 (`core::arch::wasm32::i32x4_dot_i16x8` / `f32x4_*`)**, speeding up Node V8 execution by **`5.55x`** (`8,303 ms -> 1,496 ms` on 5 items; frozen release binary runs 5 items in `1,284.5 ms`, **`256.9 ms/item`** avg, `250.8 ms` load) with `4.77e-6` max score difference (`5/5` Top-5 exact match) vs `v0.4.0` scalar WASM, and `10/10` multi-turn agreement across Native Rust, WASM, and Python (`~0.2` max log-score variance from 24-layer dynamic `int8` rounding boundaries).

## v0.4.0

2026-12-03.

- **v0.4.0 clearly improved on every held-out test set compared to v0.3.0 and v0.2.1.** The main English measure (mean 10-digit accuracy across ATLAS no-near-dups and HSCodeComp) rose from `0.365` (`v0.3.0`) to **`0.408`** (`+4.3 pts`, `95% CI [+1.0, +7.4]`; `+5.3 pts` vs `v0.2.1`). Post-training rulings (10 digits, name + description) rose from `0.387` to **`0.490`** (`+10.3 pts`), and Japan Customs 6-digit accuracy (name + description) rose from `0.739` to **`0.842`** (`+10.3 pts`).
- Targets set before development: e-commerce 10-digit accuracy met the `30%` target (`32.0%`), everyday goods 6-digit met `65%` (`92.9%`), ATLAS all-200 met `> 40%` (`54.5%`), and **6-digit accuracy at confidence ≥ 0.9 met `≥ 90%` (`95.5%` on 112 items)**. However, **10-digit accuracy at confidence ≥ 0.9 was `81.8%` (`22` of `622` items), missing the `90%` target**.
- Because 24 layers run on CPU, v0.4.0 is slower than v0.3.0 and v0.2.1 (`0.17 s` median / `p95 0.52 s` with AVX2, `0.98 s` median without AVX2). If maximum speed (`6–36 ms`) or a smaller `55.1 MB` bundle is needed, load the `v0.2.1` or `v0.3.0` bundle with the `v0.4.0` binary.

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

- **Note on dev EC `holdout` (568 rows)**: where cited (`0.4137 → 0.5070` 10-digit), reference labels are LLM teacher labels (Gemini Decision 1 teacher agreement, **not** human gold).

### Japanese

Advance classification rulings published by Japan Customs (`1,788` held-out test items, 6-digit labels; `1,787` for facts-only):

| Input | v0.1.0 | v0.2.1 | v0.3.0 | **v0.4.0** (95% CI) | `v0.4.0 − v0.3.0` | `v0.4.0 − v0.2.1` | Non-near-dup (1,099) |
|---|---|---|---|---|---|---|---|
| Product name only | 0.345 | 0.633 | 0.584 | **0.695** (0.673–0.715) | **+0.111 [+0.093, +0.130]** | +0.063 | 0.575 → **0.668** |
| Name + description | 0.333 | 0.769 | 0.739 | **0.842** (0.825–0.858) | **+0.103 [+0.085, +0.120]** | +0.073 | 0.652 → **0.769** |
| Facts only (materials, process, use) | 0.148 | 0.538 | 0.559 | **0.677** (0.655–0.697) | **+0.118 [+0.096, +0.138]** | +0.138 | 0.423 → **0.544** |

- **v0.4.0 surpasses both v0.3.0 and v0.2.1 (which had a dedicated Japanese reader) across all three input forms**, including `+9–14 pts` on items with no near-duplicate (`Jaccard >= 0.8`) in training.
- On `sixDigitConfidence >= 0.9`, accuracy is `0.954` (390 items) for name-only, `0.980` (152) for name + description, and `0.962` (78) for facts-only.

### Calibration

- In `v0.3.0`, `confidenceScore` and `sixDigitConfidence` were fitted on non-training tuning rows (ruling-like text and rewrites). **For `v0.4.0`, they use equal-weight calibration coefficients fitted across the 4 dev sets (`HSCodeComp`, `ATLAS`, new rulings dev half, and Japan Customs 6d)**, eliminating severe overconfidence on short e-commerce titles (below).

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

### 3-state confidence routing

With the standard `v0.4.0` API (`tau=0.70`, `confirm=false`, zero runtime code changes), callers can route items into **auto-decide / ask 1–2 questions / human review**:

1. After the initial call, accept immediately (`auto`) if `sixDigitConfidence >= 0.70` (6-digit mode) or `confidenceScore >= 0.65` (10-digit mode).
2. Otherwise, prompt `questions[0]` up to `max_q = 2` turns (passing `prefix` back) while `questions[0].digits` is at or above the target level and the user matches an option; decide (`resolved`) if the target confidence reaches the threshold, otherwise route to `review`.
3. For items routed to `review`, display the standard score-ordered top-5 `alternates` (`L5`); alternative 6-digit diversification (`G(λ=1)`) lowered or tied Top-5 recall across all sets.

| Mode (`max_q=2`, `confirm=false`) | Dev 5-fold OOF Macro decided / **acc** (avg q) | Held-out test (`ATLAS` dedup / `HSCodeComp` / `Sora` / `JPC td`) |
|---|---|---|
| **6-digit** (`sixDigitConfidence >= 0.70`) | `89.7%` / **`87.6%`** (`0.45` q) | decided **`91.0% / 82.0% / 95.9% / 97.0%`**, acc **`84.1% / 79.2% / 97.9% / 95.6%`** |
| **10-digit** (`confidenceScore >= 0.65`) | `74.5%` / **`87.7%`** (`0.86` q) | decided **`74.3% / 64.9%`**, acc **`82.2% / 79.9%`** |

### Speed

Measured on an AMD EPYC VM (default 3 threads, 128 items `new_td[:64] + holdout2[:64]`, median `62.0` / p95 `199.6` tokens):

| | AVX2 kernels (`avx2`) | Plain Rust (`ZEIBAN_PORTABLE=1`, 64 items) |
|---|---|---|
| Load | `23.02 ms` | `17.40 ms` |
| Latency: median / mean | `165.66 ms` / `197.28 ms` | `982.22 ms` / `1208.62 ms` |
| Latency: **p95** / max | **`519.47 ms`** / `726.91 ms` | `3362.19 ms` / `4741.03 ms` |
| Peak resident memory (`VmHWM`) | **`115.54 MB`** | `114.82 MB` |

### What did not help

- **Uniform 2-bit QAT across all 24 layers** (`b30`/`b31`): matched 24L FP32 on new rulings (`0.473` vs `0.472`) but stalled on e-commerce/title-only inputs (`-0.0269`, missing the `-0.025` gate; resolved by protecting 4 sensitive layers at 4-bit).
- **Shared-weight Stage-2 Top-3 reranker (`rr12` / `rr24`)**: standalone reranker accuracy trailed Stage-1 on every dataset (e.g. new rulings `0.487 → 0.431`, JPC `0.755 → 0.727`), adding `+250–370 ms` p95 latency for only `+0.018` on new rulings and zero significant gain elsewhere.
- **Extra collected data + 2-teacher sparse Top-K distillation (`ec12`, `b43` / `b44`)**: `b43` hurt Japan Customs (`-0.0159 [-0.0287, -0.0031]`), and `b44` trailed `b32` on the 4-set dev mean `G` (`-0.0040`, or `-0.0066` in Rust).
- **Chile customs declaration English translations (`DIN` Ch. 84–85, `9,724` rows, `b45`)**: target `HAR_S16` 6d gained `+0.0053 [-0.0264, +0.0369]` (`p=0.8714`, missing `+0.030`), with `J` `-0.0054`.
- **Marginalization/hierarchical post-processing (`M1`/`M3`) and 6-digit diversification (`G(λ=1)`) on `review` items**: no gain over `b32` (`G -0.004` to `-0.008`), and `G(λ=1)` lowered Top-5 recall on review-routed items across all sets (e.g. `R` 10d `27.0% → 15.4%`).

## v0.3.0 and earlier

### What did not help

- **v0.3.0 (6-layer reader)**: longer training (`0.414 → 0.419`), example memory (`−0.005` / `−0.020`), chapter/heading margin loss (`±0.000`), and embedding-mean distillation (`0.116`).

Experiments of `v0.1.0`–`v0.2.x` are listed in the Japanese [CHANGELOG.md](CHANGELOG.md#v02x-まで).
