# 入れた wheel の確かめ（wheels.yml から呼ぶ）: python python/tests/smoke_test.py [別に取った一式のフォルダ]
# 一式は、一緒に入った zeiban-bundle のものを使う。フォルダを渡すと、そのフォルダの一式でも同じ答えになるかを見る。
# この台本は python/ の直下に置かない（Python は台本のあるフォルダを先に探すので、入れた wheel ではなく python/zeiban を読んでしまう）。
import json
import os
import subprocess
import sys
import time

import zeiban
from zeiban import Zeiban, bundle_dir, find_bin

print('module', zeiban.__file__, '| binary', find_bin(), '| bundle', bundle_dir())
assert os.path.dirname(os.path.dirname(os.path.abspath(zeiban.__file__))) != os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '入れた wheel ではなく、リポジトリの python/zeiban を読んでいる'
with Zeiban() as z:
    r = z.classify({'name': 'Mens crew neck t-shirt', 'material': '100% cotton, knitted'})
    first = r
    assert r['sixDigit'] == '610910' and r['units'] == ['doz.', 'kg'] and len(r['codes']) == 5, r
    for bad in ({'name': 'x', 'prefix': '12345'}, {}):
        try:
            z.classify(bad)
            raise SystemExit('an invalid request did not raise')
        except ValueError:
            pass
    r = z.classify({'name': 'メンズ 半袖 Tシャツ', 'material': '綿100%'})      # UTF-8 が、どの OS でもそのまま通るか
    assert r['hsCode']['code'][:4] == '6109', r['hsCode']
    bag = {'name': 'Insulated lunch bag', 'description': 'woven polyester outer shell, PEVA film lining, polyethylene foam insulation, zipper closure, front pocket, adjustable shoulder strap'}
    got, ms = [], []
    for _ in range(4):                                       # 直前と同じ文は読み直さない（同じ答えで、速い）
        t = time.perf_counter()
        got.append(z.classify(bag))
        ms.append(time.perf_counter() - t)
    assert got == [got[0]] * 4 and min(ms[1:]) < ms[0] / 2, ms
    assert z.classify({'name': 'Mens crew neck t-shirt', 'material': '100% cotton, knitted'}) == first and z.classify(bag) == got[0]
with Zeiban(k=2) as z:
    assert len(z.classify({'name': 'Womens tote bag'})['codes']) == 2
if len(sys.argv) > 1:                                        # 別に取った一式のフォルダでも、同じ答え
    with Zeiban(sys.argv[1]) as z:
        assert z.classify({'name': 'Mens crew neck t-shirt', 'material': '100% cotton, knitted'}) == first
out = subprocess.run([sys.executable, '-m', 'zeiban'], input=b'{"name": "Womens tote bag"}\n{bad\n', stdout=subprocess.PIPE, check=True).stdout.decode('utf-8').splitlines()
assert len(out) == 2 and json.loads(out[0])['sixDigit'] == '420292' and 'error' in json.loads(out[1]), out
try:
    Zeiban('no-such-folder').classify({'name': 'x'})
    raise SystemExit('a missing bundle did not raise')
except RuntimeError:
    pass
print('smoke test ok')
