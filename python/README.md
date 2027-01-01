# zeiban

Predicts HS codes for a product text: the 6-digit HS code, and with a tariff pack the 8- and 10-digit codes of that tariff (the US HTS, or the EU CN and TARIC). It runs on the CPU on your own machine: no GPU, no API calls, and the product text is not sent anywhere.

This package installs the native [zeiban](https://github.com/ikenokazuki/zeiban) binary and a small Python wrapper around it. The model data (71 MB) comes with it as the `zeiban-bundle` package. Nothing else is needed: no PyTorch, no NumPy.

## Install

```sh
pip install zeiban
```

This gives the 6-digit code. For the 8- and 10-digit codes, add the tariff packs you need through the extras (each a few MB):

```sh
pip install "zeiban[us]"       # US HTS
pip install "zeiban[eu]"       # EU CN (8 digits) and TARIC (10 digits)
pip install "zeiban[us,eu]"    # both
pip install "zeiban[us,vision]" # US HTS, with product photos (the photo pack, 36 MB)
```

## Use

```python
from zeiban import Zeiban

with Zeiban() as z:
    r = z.classify({'name': 'Mens crew neck t-shirt', 'material': '100% cotton, knitted', 'tariff': 'us'})
    print(r['hsCode']['code'], r['sixDigitConfidence'], r['units'])   # 6109100012 ... ['doz.', 'kg']
```

- `tariff` picks the tariff: `'us'` or `'eu'`. A list (`['us', 'eu']`) answers for several at once: the response then has `tariffs: {'us': {...}, 'eu': {...}}` with the shared `sixDigit` (the core's answer; the first response has the same 6 digits inside every country). It also includes a top-level `questions` list with a unified 6-digit question before `prefix` reaches 6 digits (intended to be used with `noneOfThese`; it becomes `[]` once 6 digits are chosen, after which follow `tariffs[country]['questions']`). Without `tariff`, the one installed pack is used; with no pack the answer stops at 6 digits; with two or more packs, `tariff` is required.
- A request for a tariff whose pack is not installed raises `MissingTariff` (a `ValueError`; `.tariff` is its name). Packs are looked up in the installed `zeiban-tariff-*` packages, next to the model data, in the folders listed in `ZEIBAN_TARIFFS`, and in the cache below.
- Nothing is downloaded unless you ask for it: with `Zeiban(download=True)` (or `ZEIBAN_DOWNLOAD=1`) a missing pack is fetched from the GitHub release the first time a request names it, and `zeiban.download_tariff('eu')` fetches one up front. The download is checked against the SHA-256 recorded in the model data and kept in `ZEIBAN_CACHE` (default: the user cache folder).
- **Newest tariff tables without upgrading**: with `Zeiban(update=True)` (or `ZEIBAN_UPDATE=1`), zeiban looks for tables newer than the installed pack at the start (it waits 15 seconds at most) and then once a day in the background. A newer table is downloaded from the GitHub release, checked, tried, and used from the next request on. When that fails, zeiban says so through the `zeiban` logger, goes on with the table it has, and tries again in an hour. `htsRelease` in the response names the table used. Product texts are never sent. Make the `Zeiban` object in the process that uses it: a copy made by a fork (`gunicorn --preload`, for example) does not look for new tables and shares one executable with its parent. Only the 8- and 10-digit codes, duty rates and units become newer: improvements to the 6-digit reading need `pip install -U`. Add `download=True` to do without the tariff packages altogether. It does not apply to the `zeiban` command.
- To use another bundle (for example one built for a newer HTS revision), pass its folder: `Zeiban('my-bundle')`.
- How the core and the packs fit together: [docs/architecture.en.md](https://github.com/ikenokazuki/zeiban/blob/main/docs/architecture.en.md).

With the photo pack installed, pass a photo of the product next to the request, as a path or as the bytes of a JPEG, PNG or WebP file:

```python
r = z.classify({'name': 'Tote bag', 'tariff': 'us'}, image='photo.jpg')
```

The photo helps when all you have is a short product name (top-1 at 6 digits on 650 held-out e-commerce products: `0.402` → `0.495`). With a good description there is no clear gain (`0.540` → `0.560`), and a photo also breaks some answers that were right. [Details and limits](https://github.com/ikenokazuki/zeiban/blob/main/README.en.md#adding-a-photo). Without the pack this raises `MissingVision` (a `ValueError`).

`Zeiban` starts the binary once (about 0.1 s) and keeps it running; each `classify` call sends one request. It remembers the result of reading the last text (and photo), so a follow-up answer or another tariff for the same item takes about 0.02–0.03 s. A request the model rejects (no `name`, a `prefix` of the wrong length) raises `ValueError`, and the next call still works.

From the command line, one JSON object per line in, one per line out:

```sh
echo '{"name": "Womens tote bag", "tariff": "eu"}' | python -m zeiban
```

The `zeiban` executable itself is installed too; it takes the bundle folder as its argument (`zeiban <bundle folder>`).

## What to expect

- **Input, response and questions**: see the [README](https://github.com/ikenokazuki/zeiban/blob/main/README.en.md), which also covers measured accuracy and the limits. The model proposes a code and, when it is unsure, a question with up to five options. The answers are a reference for classification: they are not legal advice and not a decision of a customs authority, and the duty rates are the basic columns of the tariff schedule (additional duties are not included).
- **Speed**: on x86-64 with AVX2 the median was about 0.10 s per item (64 inputs with a median of 78 tokens, on a 4-CPU GitHub-hosted runner). On ARM64 (Linux, macOS) it uses NEON kernels at about 0.3 s per item. On x86-64 without AVX2 it runs a plain Rust path at about 0.9 s per item.
- **Memory**: about 141 MB resident with one pack; the reader's weights are memory-mapped. A photo adds about 0.4 s and 6 MB (1000 × 1000 pixels).

## License

The code is Apache-2.0. The bundle and the tariff packs contain data from the tariff schedules (the EU pack: data from the UK Trade Tariff for Northern Ireland, under the Open Government Licence v3.0) and third-party model weights that carry their own terms; see [NOTICE](https://github.com/ikenokazuki/zeiban/blob/main/NOTICE).
