# zeiban-bundle

The model data for [zeiban](https://pypi.org/project/zeiban/), a small CPU-only model that predicts the 10-digit US HTS code for a product text. This package holds two files, `zeiban.bin` (80 MB) and `zeiban.json`, and nothing else.

You normally do not install it yourself: `pip install zeiban` pulls it in, and `zeiban.Zeiban()` finds it.

```python
import zeiban_bundle

print(zeiban_bundle.path())   # the folder with zeiban.bin and zeiban.json
```

The files are release assets of <https://github.com/ikenokazuki/zeiban>:

- a version such as `0.6.1` holds the bundle of the release `v0.6.1`;
- a version such as `0.6.2.post2026024` holds the bundle of `v0.6.2` rebuilt, without retraining, for a newer tariff schedule (here `2026HTSRev24`; the release `v0.6.2-hts-2026HTSRev24`). `pip install -U zeiban-bundle` moves to it.

Every response of zeiban carries the tariff schedule it was built for (`htsRelease`).

## License

Apache-2.0. The bundle contains data from the US tariff schedule and third-party model weights that carry their own terms; see the `NOTICE` file in the package, or [NOTICE](https://github.com/ikenokazuki/zeiban/blob/main/NOTICE).
