# 写真つきの要求の確かめ（リポジトリの python/zeiban を使う）: python python/tests/vision_test.py <zeiban の実行ファイル> <コア・tariff-us・tariff-eu・vision のフォルダ>
# 写真は、ここで作る合成の画像だけを使う。
import base64
import json
import shutil
import struct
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
print('vision test ok')
