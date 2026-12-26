# 写真つきの要求の確かめ（リポジトリの python/zeiban を使う）: python python/tests/vision_test.py <zeiban の実行ファイル> <コア・tariff-us・tariff-eu・vision のフォルダ>
# 写真は、ここで作る合成の画像だけを使う。
import base64
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import zeiban  # noqa: E402
from zeiban import MissingVision, Zeiban  # noqa: E402

BIN, SRC = sys.argv[1], Path(sys.argv[2])
zeiban.find_bin = lambda: BIN
zeiban.tariff_dirs = lambda: []


def png(w, h, f):
    """f(x, y) -> (r, g, b) の画像の PNG。"""
    raw = b''.join(b'\0' + bytes(c for x in range(w) for c in f(x, y)) for y in range(h))
    part = lambda t, d: struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d))
    return b'\x89PNG\r\n\x1a\n' + part(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) + part(b'IDAT', zlib.compress(raw)) + part(b'IEND', b'')


def fails(kind, f):
    try:
        f()
    except kind as e:
        return str(e)
    raise SystemExit(f'{kind.__name__} が出ない')


# 白地に、取っ手のある茶色の四角（かばんの形）
bag = png(300, 300, lambda x, y: (120, 72, 30) if 60 < x < 240 and 120 < y < 270 or 100 < x < 200 and 60 < y <= 120 and not (115 < x < 185 and y > 75) else (255, 255, 255))
ITEM = {'name': 'Tote', 'tariff': 'us'}
# この絵の、段ごとの写真のベクトル（PyTorch の計算を、段ごとに最大が 127 になる整数に丸めたもの。5 x 256 個）。どの OS・CPU でも、これとほぼ同じ向きになること
WANT = base64.b64decode(
    'ABUQ+wf0AQv9CwTa6u/4+gUSAOQTFS/p+QoaBPT1Gg3f+wP+BvsZCAAK8wARAgH2+Qjj9NX6KfrfFgre7fPu7vzZ+AMRDerp9/zk8vcT8vnj7O4oBQkB9PcI9fgSDfse+ST6Ewv5DBzv'
    '6yb29AEC4N4IDOcI/jMHCPv4/PkC7fPX/xQf3f8J8fTh5PkTGAf36AMUCBIHJvwGOAj68gH5C9EV3vcFBSIe8v4BCwP68/IPDJgA/AgKERIGC/4EAOcIC/7wEQHPzwXl+RYEGNcC/Ch/'
    'Ef38CyXyCgboBBHz7v8l6uoDBAUTDwrm5vn6JvXw/yfoOQ4R+yjxA+rnORXz+QAJ9f4WAAb1/BD5/gX4EQf9Ag0ED/368/gFH/sACAvzG/4PBwkG/fLtCQD/+fcD7AX+9PXtBAT/AfoI'
    '+/oQ+/0D+wfw9Pr3BgkADQT69vYKCAgC8Qf/+g7oAgUHDP/4+Av59+vy9gwW/AX+BQIACgYE+Ab7+//wCxUA+vvuA+kF9Qf4+w0S7wEMARXy6gHy+xD99/X/+e/7/AYFCwD5/Ab7+/L2'
    '/fQRDvT9C/P98hf8/vQIBQL88e8B/vwE8vEKDfb9CR0AEPzrBwLxBhX7FvsF9fkB8w708BT+CvsH+/IK9v7h7wD+AAIE/wkGDAL7DwuBBQEBI+oM6AkIAPcKAPcoFIEnCAUZ5vPu6yjm'
    '5Pr5GAH69i/u9ezvJOIR3Bj87PEK/f8OFwwQCvIwNP4PGvgcFAcw4hDo+AUH9hAE7NXq2g8fCu0EBiri5hAR5uoXDesQAQD1+Qn77+IC7goI6OT/+v4KLCUM4g0oHx/+GwHw/eUI/hbT'
    '4/zo2ywV7QkRCvgK/P0U6Pbz2goL1QYAJgkOGfUg9/bz8+oW6Cvq+OgBAfAQ3fch/xUx3QvZ6xHrEfX55TUJ+woYCQYK5zz4+OMKHPnpBP4EM/QHIPUqPBEr6BcG6wkkHQzQ9gn16ScB'
    '/QE4AfToAfn84xMPDNQP8SjzGv8EB/oe0A328url7DQeA/cMC+oL8+0FDwwPB/398Q3qCxkHEhPwAQX0CBkE/iHpAwLu6fkBFPkNGf8IAfUJ9CPp3xgB5Qn85wj49BbxCxcG++0K7fsP'
    'CukBBxEL6Pj17gz/9RHzDQ8B7vbmEgcJBfju/QMY//Tu6fIJDAz7F+kECvj+CRrwEPvo8vP1AfPz7Q769xEE7Q/2+wz9Av4ABQUNAAX/8/b7DA0A7/b0+Av1Eg/79woLCuIU+fwX5fMT'
    'EgD2BwQOAekL/AkACPnxCiMA9/PzDgYkGAcO/fX2BhAP/P1/AfgI5QUB0uz79RYRDAwU/A3zEfn+8QsC+xcMCw/89AwG8v4L/A0VAfz1BMLd/vEf+QcKDBkI2wA35wz1GwogDN/b0+zs'
    'Ee4BDwT9C///HRPh7P7w7gv1EQT6+/Tv2gsT88oO5gcH3QslCvMBBAL/4QXy/hn3FxLf/gsD+iAe5xsY6Q79GAIwDfbr/vf3C+/iCC4WFwUy8vMP6eMB7PH83/rd3Poe+yAfCQIE/vD9'
    'EecIEfcB/Ano9f3xFRD7HRgKEfLsFP5/+fAE9RwEFQr4Bwf92wrSAxob8Of4ygsd6d8KCOwH8AMC8Q3rFPoCB9z/4w/l9iDi+tHN9Qz1CCH86gXwAhglDPYULQEU1fYO7+H41wUUJQIC'
    '6A346P766+jwHOgGEvkUAgAkBfs='
)
debug = subprocess.run([BIN, str(SRC), 'debug'], input=json.dumps({**ITEM, 'imageBase64': base64.b64encode(bag).decode()}).encode(), stdout=subprocess.PIPE, check=True)
got = json.loads(debug.stdout)['photoVector']
for t in range(5):
    a, b = got[t * 256:(t + 1) * 256], [x - 256 if x > 127 else x for x in WANT[t * 256:(t + 1) * 256]]
    cos = sum(x * y for x, y in zip(a, b)) / (sum(x * x for x in a) * sum(y * y for y in b)) ** 0.5
    assert cos > 0.998, f'段 {t} の写真のベクトルが、基準と違う: cos = {cos}'
with tempfile.TemporaryDirectory() as tmp, Zeiban(SRC) as z:
    tmp = Path(tmp)
    (tmp / 'a.png').write_bytes(bag)
    plain = z.classify(ITEM)
    r = z.classify(ITEM, image=bag)
    assert len(r['codes']) == 5 and len(r['hsCode']['code']) == 10 and r['scores'] != plain['scores'], r['scores']
    assert r == z.classify(ITEM, image=tmp / 'a.png') == z.classify(ITEM, image=str(tmp / 'a.png')) == z.classify({**ITEM, 'imageBase64': base64.b64encode(bag).decode()})
    assert z.classify(ITEM) == plain, '写真の無い要求に、前の写真が残っている'
    assert z.classify({**ITEM, 'image': 'https://example.com/a.jpg'}) == plain, '要求の中の image は、前の版と同じく見ない'
    p = z.classify({**ITEM, 'prefix': r['codes'][0][:4]}, image=bag)
    assert p['codes'][0][:4] == r['codes'][0][:4]
    m = z.classify({'name': 'Tote', 'tariff': ['us', 'eu']}, image=bag)
    assert m['tariffs']['us']['codes'] == r['codes'] and len(m['tariffs']['eu']['hsCode']['code']) == 10
    fails(ValueError, lambda: z.classify({**ITEM, 'imageBase64': 'AAAA'}, image=bag))
    fails(FileNotFoundError, lambda: z.classify(ITEM, image=tmp / 'none.png'))
    for bad in (b'', b'not an image', bag[:200], bag[:-30]):
        fails(ValueError, lambda: z.classify(ITEM, image=bad))
    fails(ValueError, lambda: z.classify({**ITEM, 'imageBase64': 'https://example.com/a.jpg'}))
    assert z.classify(ITEM, image=bag) == r, '壊れた画像のあとも、同じ答え'

    # 画像パックの無いフォルダ・別の本体の画像パック・壊れた画像パック
    core = tmp / 'core'
    core.mkdir()
    for f in ('zeiban.json', 'zeiban.bin'):
        shutil.copy(SRC / f, core)
    with Zeiban(core) as c:
        assert 'zeiban-vision' in fails(MissingVision, lambda: c.classify({'name': 'Tote'}, image=bag))
        six = c.classify({'name': 'Tote'})
    man = json.loads((SRC / 'vision.json').read_text(encoding='utf-8'))
    shutil.copy(SRC / 'vision.bin', core)
    (core / 'vision.json').write_text(json.dumps({**man, 'coreSha256': '0' * 64}), encoding='utf-8')
    with Zeiban(core) as c:
        fails(ValueError, lambda: c.classify({'name': 'Tote'}, image=bag))
    (core / 'vision.json').write_text(json.dumps(man), encoding='utf-8')
    with Zeiban(core) as c:
        o = c.classify({'name': 'Tote'}, image=bag)
        assert len(o['hsCode']['code']) == 6 and o['scores'] != six['scores']
    data = bytearray((core / 'vision.bin').read_bytes())
    at = man['sections']['v.l5.fc1']['offset']
    data[at + 300:at + 20000] = bytes(19700)
    (core / 'vision.bin').write_bytes(data)
    with Zeiban(core) as c:
        fails(ValueError, lambda: c.classify({'name': 'Tote'}, image=bag))
        assert c.classify({'name': 'Tote'}) == six, '壊れた画像パックのあとも、文字だけの要求に答える'

# 同じ文を続けて渡したとき（直前の文と写真を覚えている）と、1 件ずつ新しく起こしたときとで、答えが同じ
TEXT = {'name': 'Tote', 'material': 'cotton canvas'}
SEQ = [
    ({**TEXT, 'tariff': 'us'}, None), ({**TEXT, 'tariff': 'eu'}, None), ({**TEXT, 'tariff': 'us'}, bag), ({**TEXT, 'tariff': 'us'}, None),
    ({**TEXT, 'tariff': 'us', 'prefix': '4202'}, bag), ({**TEXT, 'tariff': 'us', 'skip': ['420292']}, None), ({**TEXT, 'tariff': 'us', 'attrs': {'material': 'textile_cotton'}}, None),
    ({**TEXT, 'material': 'leather', 'tariff': 'us'}, None), ({**TEXT, 'tariff': ['us', 'eu']}, None),
    ({'text': 'Tote', 'lex': 'a', 'tariff': 'us'}, None), ({'text': 'Tote', 'lex': 'leather bag', 'tariff': 'us'}, None),
]
with Zeiban(SRC) as z:
    kept = [z.classify(q, image=i) for q, i in SEQ]
for (q, i), a in zip(SEQ, kept):
    with Zeiban(SRC) as z:
        assert z.classify(q, image=i) == a, f'続けて渡すと答えが変わる: {q}'
print('vision test ok')
