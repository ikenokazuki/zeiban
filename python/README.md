# zeiban

Predicts the 10-digit US HTS code for a product text. It runs on the CPU on your own machine: no GPU, no API calls, and the product text is not sent anywhere.

This package installs the native [zeiban](https://github.com/ikenokazuki/zeiban) binary and a small Python wrapper around it. The model data (80 MB) comes with it as the `zeiban-bundle` package. Nothing else is needed: no PyTorch, no NumPy.

## Install

```sh
pip install zeiban
```

## Use

```python
from zeiban import Zeiban

with Zeiban() as z:
    r = z.classify({'name': 'Mens crew neck t-shirt', 'material': '100% cotton, knitted'})
    print(r['hsCode']['code'], r['sixDigitConfidence'], r['units'])   # 6109100012 ... ['doz.', 'kg']
```

To use another bundle (for example one built for a newer HTS revision), pass its folder: `Zeiban('my-bundle')`.

`Zeiban` starts the binary once (about 20 ms) and keeps it running; each `classify` call sends one request. A request the model rejects (no `name`, a `prefix` of the wrong length) raises `ValueError`, and the next call still works.

From the command line, one JSON object per line in, one per line out:

```sh
echo '{"name": "Womens tote bag"}' | python -m zeiban
```

The `zeiban` executable itself is installed too; it takes the bundle folder as its argument (`zeiban <bundle folder>`).

## What to expect

- **Input, response and questions**: see the [README](https://github.com/ikenokazuki/zeiban/blob/main/README.en.md), which also covers measured accuracy and the limits. The model proposes a code and, when it is unsure, a question with up to five options. The answers are a reference for classification: they are not legal advice and not a decision of a customs authority, and the duty rates are the basic columns of the tariff schedule (additional duties are not included).
- **Speed**: on x86-64 with AVX2 the median was about 0.10 s per item (64 inputs with a median of 78 tokens, on a 4-CPU GitHub-hosted runner). On ARM64 (Linux, macOS) it uses NEON kernels at about 0.3 s per item. On x86-64 without AVX2 it runs a plain Rust path at about 0.9 s per item.
- **Memory**: about 110 MB resident; the bundle is memory-mapped.

## License

The code is Apache-2.0. The bundle contains data from the US tariff schedule and third-party model weights that carry their own terms; see [NOTICE](https://github.com/ikenokazuki/zeiban/blob/main/NOTICE).
