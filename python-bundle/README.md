# zeiban-bundle

The model data for [zeiban](https://pypi.org/project/zeiban/), a small CPU-only model that predicts the 10-digit US HTS code for a product text. This package holds two files, `zeiban.bin` (80 MB) and `zeiban.json`, and nothing else.

You normally do not install it yourself: `pip install zeiban` pulls it in, and `zeiban.Zeiban()` finds it.

```python
import zeiban_bundle

print(zeiban_bundle.path())   # the folder with zeiban.bin and zeiban.json
```

The files are the same as the release assets of <https://github.com/ikenokazuki/zeiban> with the same version.

## License

Apache-2.0. The bundle contains data from the US tariff schedule and third-party model weights that carry their own terms; see the `NOTICE` file in the package, or [NOTICE](https://github.com/ikenokazuki/zeiban/blob/main/NOTICE).
