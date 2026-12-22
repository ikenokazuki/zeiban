# zeiban-vision

The photo pack for [zeiban](https://github.com/ikenokazuki/zeiban) (36 MB). With it, zeiban uses a photo of the product together with the text. It runs on the CPU inside the zeiban executable; nothing is sent anywhere.

```sh
pip install "zeiban[us,vision]"
```

```python
from zeiban import Zeiban

with Zeiban() as z:
    r = z.classify({'name': 'Tote bag', 'tariff': 'us'}, image='photo.jpg')   # or the bytes of a JPEG, PNG or WebP file
```

The photo helps when the text is only a short product name. When the text already describes the product well, the gain is small, and a photo sometimes turns a right answer into a wrong one. The numbers and the limits are in the [zeiban README](https://github.com/ikenokazuki/zeiban/blob/main/README.en.md).

- Use the same version of zeiban and zeiban-vision. A pack made for another core is refused.
- With the US pack the photo is used for all ten digits. For other tariffs it is used for the first six digits only.
- The model is derived from [google/siglip2-base-patch16-224](https://huggingface.co/google/siglip2-base-patch16-224) (Apache-2.0); see NOTICE.
