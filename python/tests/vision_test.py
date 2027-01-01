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
# （画像パックの重みを替えたら、作り直す。いまの値は v0.14.0 の vision.bin のもの）
WANT = base64.b64decode(
    '/iUL+P36EQ/7Ef7a4PP79foQ8+ITOzjr8/4hBfXpKwvVBwkC/f0dAAEO7wIZCQLu9wnm674AHe/dFwju5fLo8QPR6foSDt7q/e/m7/Md5P3m6/EoBBEA9QMX8uwVFvkb+yoBGAD3Fir4'
    '8xn7/QMA4N8NA/QFB0UJAfTvBgT96uTdChEX0vAA7Pzo5/0WM/v/8wIQBgoGIvsPSQUB+AD8HcAa0e0Q+hYs7PcDFg4EA+0P+4n//ggEFw8bDu/4AN8MEA/1BQXKxgjh+iD1Hdfv/jx/'
    'KP/9CSvlEgjmBwrT8vos6dUHBv8RCBPm0gD+IuP6BivuRB0F+y/zFPHkVBL4/vYO9QQWAhXn+w/2/gf2FQcB/Qz7Gfj78/4FCvb1CgbsHfsSBgwMBfnwDv349fsH8QsE+fP3AAb8A/cI'
    'B/sMCQEK8gTn8vTz/gsAEP39+esFCAn68QcKAhDjAxIHFfjw/hvz+fb28w0v+Ar3A/oDAAjx/QX7+Pv3HA8C/AHv++cB5wIA/AIM7ggN+xjv7Ovx+hL8/vj++fr/BgcKCPv4AAX7APvw'
    '9fIHB/4DEPr7/RH2AewFDAr69u4J+PIK9PUUDvL4CRf/Ef7sDg36/xn4COwE8/QG8hP/9A4CB/kB+u4E/gbi8vv4APz9CAcGEQH3GQaBCPoFLOIO6PQLCukN+v49AoEhBR4a9d8G8Bba'
    '5fkGGwT/7Sj84dn4DtP/zhgV9voeBRH9G/3/B/c1OvsaGwINIPgZ6v7V+hn0/wcc5b7k5hUZ+Pz38zrt2BgW8PcKAukv+A766RsA4vEF/Aj08dsF7QsFJi7s6P8TCQ7yGuzvCekG+B/T'
    '8f0C8jIHBBH4HAUW+QMa/wD+7/cRzxLuFhD7NwwgBQf+7u8U7DDm+d0JAPAw4e0c7g872QDbDAfoB/cA6hMK8BgdAgca0DP8GPgKFRgBEwILJuEQEQYsHAwx9BkE3Q0CHv3qCPH/5iP+'
    'CP03CP328+nzBQkYCOIAARnwIPX2BeoKvQwIA+vUBRAKDOkRGOsF/9gJEi0XGAr86wnd9x39DhHoDCH4Axj09zPTBwbT3wL1JAATMw8I/PUMCSmz5RsP9wL+2wrnACP6FST+ENQG4Psh'
    'GO76Gh4I7P3g8QXs+SrxGiPx1/bwHg3e+ejd5woMD/jv9+cVHiUJDt4G+ejwDRkCIPfb8+jiBdb94RH9xPoM8gT+/wwN7uoC+AMKAQz67QgL+Bn89fvs6vTqFPwF7AEVFc8Z7+USy9gI'
    'HvfsHhQa+/4SBhYAFu7WCi4Y7vXyFhY3Dwb59gXt8BoKAwF/7gP54wYAy9MQ9BcgJA8J+hvmLPv08gUR/RcGBQIC5CEW/AMb/gwO+fMD+sbWArd/EjH9DCUv3xVT1QD+FRcOB7+xvPzm'
    'F9T+GAb7+OMgLAe95Nj33f/WM/ThzRzP9jNL/Mci2+n4vj5AHMsU7PsB6Bv73A7p/ji7BQ0LFCA9wgXzziIJOQ9WE/PnA+3x5uvi3kIbGvZVBOoP7+or0RDlugrfzSJEBy4qthXdIO4O'
    'LtDhQuICFfvewPjhGv/bIAIEIgHSRwpmIu4S1BYNKC/9PPUX3/i0Fxo9y+n/vwU2uOPsGcsTCtMw1ivt+wnh/bceCBzx4iLm7Zmz+uL7+kvk+f7q1/ojHfENHN0jyhwZ8r3hrBcPLCb8'
    'zCzn1Nne7ci/JukXOPb3+Qgv4+g='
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
