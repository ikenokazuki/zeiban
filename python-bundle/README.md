# zeiban-bundle

The model data for [zeiban](https://pypi.org/project/zeiban/), a small CPU-only model that predicts HS codes for a product text. This package holds the core, two files, `zeiban.bin` (66 MB) and `zeiban.json`, and nothing else: on its own it answers up to 6 digits. The 8- and 10-digit codes of a tariff come from the tariff packs (`pip install "zeiban[us]"`, `"zeiban[eu]"`).

You normally do not install it yourself: `pip install zeiban` pulls it in, and `zeiban.Zeiban()` finds it.

```python
import zeiban_bundle

print(zeiban_bundle.path())   # the folder with zeiban.bin and zeiban.json
```

The files are release assets of <https://github.com/ikenokazuki/zeiban>:

- a version such as `0.6.1` holds the bundle of the release `v0.6.1`;
- a version such as `0.6.2.post2026024` holds the bundle of `v0.6.2` rebuilt, without retraining, for a newer tariff schedule (here `2026HTSRev24`; the release `v0.6.2-hts-2026HTSRev24`). `pip install -U zeiban-bundle` moves to it.
- from `0.8.0`, a revision of a tariff schedule rebuilds only that tariff's pack (`zeiban-tariff-<name>`, a version such as `0.8.0.post<n>`); this package, the core, stays the same.

Every response of zeiban carries the tariff schedule it was built for (`htsRelease`).

## License

Apache-2.0. The bundle contains data from the US tariff schedule and third-party model weights that carry their own terms; see the `NOTICE` file in the package, or [NOTICE](https://github.com/ikenokazuki/zeiban/blob/main/NOTICE).
