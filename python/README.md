# zeiban

Predicts the 10-digit US HTS code for a product text. It runs on the CPU on your own machine: no GPU, no API calls, and the product text is not sent anywhere.

This package installs the native [zeiban](https://github.com/ikenokazuki/zeiban) binary and a small Python wrapper around it. It has no Python dependencies.

## Install

```sh
pip install zeiban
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

```python
from zeiban import Zeiban

with Zeiban('bundle') as z:   # the folder with zeiban.bin and zeiban.json
    r = z.classify({'name': 'Mens crew neck t-shirt', 'material': '100% cotton, knitted'})
    print(r['hsCode']['code'], r['sixDigitConfidence'], r['units'])   # 6109100012 ... ['doz.', 'kg']
```

`Zeiban` starts the binary once (about 20 ms) and keeps it running; each `classify` call sends one request. A request the model rejects (no `name`, a `prefix` of the wrong length) raises `ValueError`, and the next call still works.

The command is installed too. It reads one JSON object per line and writes one per line:

```sh
echo '{"name": "Womens tote bag"}' | zeiban bundle
```

## What to expect

- **Input, response and questions**: see the [README](https://github.com/ikenokazuki/zeiban/blob/main/README.en.md), which also covers measured accuracy and the limits. The model proposes a code and, when it is unsure, a question with up to five options. The answers are a reference for classification: they are not legal advice and not a decision of a customs authority, and the duty rates are the basic columns of the tariff schedule (additional duties are not included).
- **Speed**: on x86-64 with AVX2 the median was about 0.10 s per item (64 inputs with a median of 78 tokens, on a 4-CPU GitHub-hosted runner). On ARM64 (Linux, macOS) and on x86-64 without AVX2 it runs a plain Rust path at about 0.9 s per item.
- **Memory**: about 110 MB resident; the bundle is memory-mapped.

## License

The code is Apache-2.0. The bundle contains data from the US tariff schedule and third-party model weights that carry their own terms; see [NOTICE](https://github.com/ikenokazuki/zeiban/blob/main/NOTICE).
