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
# （画像パックの重みを替えたら、作り直す。いまの値は v0.13.0 の vision.bin のもの）
WANT = base64.b64decode(
    'AxwQ+gbxAwz9CwTZ5e/5+gMV/+UVJDfp9QkbA/T0JA3b/QP+CPoZBf8K8/8TBQH1+Ajg687+JvbdFgri7vPt7fzW+AIPCuTp9/zi8fUV7/nj7O8vBg4B9PcT9fUVDvsa/yb7Ggv5DCDv'
    '6yT29AMC3t0IDOgI/zYHCPr3/fkA7OzYBBYZ1PoI8ffj4vgSIgb36QIUCBMIJvwLQQn68wH5FcgW1/cGBRwi7f0BCQz68/EPCpcB+wkJEhEOEPv8/+IICwLyEQTNxwXh+Bj9HdoC/DF/'
    'Hf38CyfrCgbnBRHp7f8r6uEDBQQSDw3m3vn6JunwACntPRUQ+y7xCengRxX09wAI/P8V/wTq+hMB/g30Bw0FAQL7FP4A6vAAEvf4AQL1GwEODBAL//D3D/r5+fIC7BADBvT4/QQK/wAH'
    'CP8ECf8G9gfc/vf5/BP2EAT39e0JDgb/+g4I/wzj/wwBEvv1Ahz7//b5+wYy/gzzAwP/AwT5AA8E+//zFxAC+f/3APAG5QUF/BMK6QsO/BX17/Xo9gnyCP7++gD/BAkGAf73/Af5/e74'
    '+/AJBQUNEQQC/BT4AugM/gf19fADBPEM8/gSFu/xAw8LC/7rCAnzAhb9APkG/fkF7QT+7AUBDP0B9fEE/wHf6f3vAAD+BAAPBgr6CguBC/gFM+wL7PgJC/MK/PlcG6EkExMT1Mf57zLv'
    '9Pb3IA397ksD0Ln8HMAEuQIQ1QkoEQL3NxMWJdpiRgMqPPINNQQo1ffJ+xr4CxgU6K7g2wYw6uH5/yDryhkr5e8T3+lQ8A380yH7y+z2/gza1OL12xgGSiL70AJEHgrkG9j5BfoKHje8'
    '5Afp3kAfBwEKNfkW/AMe6gf8zOQGwjQP9icKTAAl7QAK5vAnAyjr99wAFeIiy9wjEDZs1f7jDQfB+sUE0TgT9xsnCRMmqDwRIfcaLPwBFQcURu4ZBAI2L/cx/j70yiUlKhi9Cf/1zjLt'
    '5hpB+Pbo9dvX/A80Hc0ODUvdHOfmBuIigf/tBevI8RwUDvcYG/EI9dgTEyYOEfv45Qre9x4BEwHrFBf4/Rfs+TPMBwnf4e32HfUWLRQK8vAPDirD4xwL8P785QXo8B76Fx/0D+gF5foi'
    'EuQFFxsB5/vh8BD2+yP9FyPt6f/tEgrp/Ovo3v8OCPXs9uYOFCwLD+sC8/32Ag36Gf7Z9ufkCOUD4g392PsF8xHz+Qb6//Xz/xAPAAn/+QEU+xr96wD47vvqFAMB5wUVE+Ub4+0NxtgJ'
    'GvPvGQ8U//sPBQv+DfLYAS8Q8/fwGw8vDwcA9QDv9RUCDvd/9P//3wAI0dQF/BYSGQMK/hDmLwD29w0Q/RQGAAUF6BwQ/BEUBg4MBvX++MXfBtdbCin2/Sw05RtG1vEBIgkP/sm4uurs'
    'DM4IHQoM9+wdHRjC590C4wPaIvvl1RLa6jFB+cwj1ff6wD49ItIG5fgE6hQF5B7/EDLKAQoSGCYnthT95BMEPglQBf/t9+b68+nb7DohH/9I/90M5egb3/7jrgzfziA4Cyg90wXjE9kI'
    'LtjiPesNDBjky/foDgPpJwkOI/bbOAZ/FuQL5A4SIBvxKAsa6vjGAQ8v29MGtgo0tNr6JMwJ/tAg2CrlAwvtGrYiBQ733BHi6LLG+fTu/jnp8gXt4PsbHukVHOYszBcT9c7xoxsZMCwI'
    'ySrpz9Po8dPgLO4VIOwMAAcr+Oo='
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
