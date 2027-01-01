# 更新しなくても最新の関税表で答える（update）の確かめ（リポジトリの python/zeiban を使う）: python python/tests/update_test.py <zeiban の実行ファイル> <コアと小包 tariff-*.json・.bin のフォルダ>
# 手元の HTTP で一覧と新しい改訂を配る。改訂は、中身が同じで目録の版の名前（htsRelease）だけが違うもの。
import gc
import hashlib
import http.server
import json
import logging
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import zeiban  # noqa: E402
from zeiban import MissingTariff, Zeiban, _update as U  # noqa: E402

BIN, SRC = os.path.abspath(sys.argv[1]), Path(sys.argv[2]).resolve()
ITEM = {'name': 'Mens crew neck t-shirt', 'material': '100% cotton, knitted', 'tariff': 'us'}
LIST = '/latest/download/tariffs.json'
NEW1, NEW2 = 'v0-test-hts-NEW1', 'v0-test-hts-NEW2'
zeiban.find_bin = lambda: BIN
hits, served, hang = [], {}, threading.Event()             # hang: 立てているあいだは答えない


class Serve(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        hits.append(self.path)
        while hang.is_set():
            time.sleep(0.02)
        b = served.get(self.path)
        self.send_response(404 if b is None else 200)
        self.end_headers()
        self.wfile.write(b or b'')


class Keep(logging.Handler):
    def emit(self, record):
        logs.append(record.getMessage())


logs = []
logging.getLogger('zeiban').addHandler(Keep())
srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Serve)
srv.daemon_threads = True
threading.Thread(target=srv.serve_forever, daemon=True).start()
GITHUB, HERE = 'https://github.com/ikenokazuki/zeiban/releases', f'http://127.0.0.1:{srv.server_address[1]}'
assert zeiban.PACK_URL.startswith(GITHUB) and U.LIST_URL == GITHUB + LIST
zeiban.PACK_URL, U.LIST_URL = zeiban.PACK_URL.replace(GITHUB, HERE), HERE + LIST
sha = lambda b: hashlib.sha256(b).hexdigest()
BASE, DATA = (SRC / 'tariff-us.json').read_bytes(), (SRC / 'tariff-us.bin').read_bytes()
OLD = json.loads(BASE)['htsRelease']


def revision(tag, **kv):
    """版の名前だけが違う改訂を、リリース tag として配る → 一覧の 1 行"""
    j = json.dumps({**json.loads(BASE), 'htsRelease': tag, **kv}).encode()
    served[f'/download/{tag}/tariff-us.json'], served[f'/download/{tag}/tariff-us.bin'] = j, DATA
    return {'release': tag, 'sha256': sha(j)}


def listed(*rows):
    served[LIST] = json.dumps({'v0-other': {'us': [{'release': 'v0-other', 'sha256': '1' * 64}]}, 'v0-test': {'us': list(rows)}}).encode()


def until(f):
    for _ in range(600):
        if f():
            return
        time.sleep(0.05)
    raise SystemExit(f'終わらない: {logs}')


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    core, packs, cache = tmp / 'core', tmp / 'packs', tmp / 'cache'
    home, note = cache / 'update', cache / 'update' / 'failed-pip'
    core.mkdir()
    packs.mkdir()
    shutil.copy(SRC / 'zeiban.bin', core)
    pin = {'release': 'v0-test', 'sha256': sha(BASE)}
    (core / 'zeiban.json').write_text(json.dumps({**json.loads((SRC / 'zeiban.json').read_text(encoding='utf-8')), 'tariffs': {'us': pin}}), encoding='utf-8')
    for ext in ('json', 'bin'):
        shutil.copy(SRC / f'tariff-us.{ext}', packs)
    zeiban.tariff_dirs = lambda: [str(packs)]                  # pip で入れた小包の形
    os.environ.update({'ZEIBAN_CACHE': str(cache), 'NO_PROXY': '127.0.0.1', 'no_proxy': '127.0.0.1', 'ZEIBAN_TARIFFS': '', 'ZEIBAN_DOWNLOAD': '', 'ZEIBAN_UPDATE': ''})
    folder = lambda r: home / r['sha256'][:16]
    names = lambda d=home: sorted(p.name for p in d.iterdir())
    version = lambda z: z.classify(ITEM)['htsRelease']
    empty = lambda: shutil.rmtree(cache, ignore_errors=os.name == 'nt')
    threads = lambda: sum(t.name == 'zeiban-update' for t in threading.enumerate())

    def ask(said=0, got=None, **kv):
        """開いて 1 件聞く → (答えた版の名前, 応答)。said は出るはずの知らせの数、got は外への要求の並び"""
        logs.clear()
        hits.clear()
        with Zeiban(core, **kv) as z:
            r = z.classify(ITEM)
        assert len(logs) == said, logs
        assert got is None or hits == got, hits
        return r['htsRelease'], r

    def aged(path, hours):
        t = os.stat(path).st_mtime - hours * 3600
        os.utime(path, (t, t))

    r1 = revision(NEW1)
    listed(pin, r1)
    both = [LIST, f'/download/{NEW1}/tariff-us.json', f'/download/{NEW1}/tariff-us.bin']

    # 既定では外に出ない。頼んだら、新しい改訂で答える（中身は同じなので、版の名前のほかは同じ答え）
    old, r0 = ask(got=[])
    assert old == OLD and not cache.exists() and threads() == 0
    new, r = ask(got=both, update=True)
    assert new == NEW1 and {**r, 'htsRelease': OLD} == r0, new
    assert (packs / 'tariff-us.json').read_bytes() == BASE, '入れた小包を書き換えた'
    assert names() == sorted([folder(r1).name, 'tariffs.json']) and names(folder(r1)) == ['tariff-us.bin', 'tariff-us.json']
    # 1 日のあいだは見直さない。環境変数でも同じ。頼まなければ、取ってあっても入れた小包のまま
    os.environ['ZEIBAN_UPDATE'] = '1'
    assert ask(got=[])[0] == NEW1 and ask(got=[], update=False)[0] == OLD
    os.environ['ZEIBAN_UPDATE'] = ''
    aged(home / 'tariffs.json', 22.5)
    assert ask(got=[], update=True)[0] == NEW1
    aged(home / 'tariffs.json', 1)                             # 1 日後の見直しは、一覧を取った時刻から見ると 1 日に少し足りない
    assert ask(got=[LIST], update=True)[0] == NEW1

    # 一覧が取れなくても、前に取った新しい小包で続ける。失敗したあと 1 時間ほどは、起こし直しても通信しない
    aged(home / 'tariffs.json', 48)
    ok, served[LIST] = served[LIST], None
    assert ask(1, got=[LIST], update=True)[0] == NEW1 and '404' in logs[0]
    served[LIST] = ok
    assert ask(1, got=[], update=True)[0] == NEW1 and '404' in logs[0]
    note.write_bytes(b'')                                      # ディスクがいっぱいで、わけを書けなかった
    assert ask(1, got=[], update=True)[0] == NEW1 and 'the last look failed' in logs[0]
    aged(note, 2)
    (home / 'failed-node').write_text('x')                     # npm の側の失敗（通信の設定が違うので、こちらは失敗するとは限らない）
    assert ask(got=[LIST], update=True)[0] == NEW1 and not note.exists()
    (home / 'failed-node').unlink()
    # 一覧を 1 度も取れていなければ、入れた小包で続ける
    served[LIST] = None
    os.environ['ZEIBAN_CACHE'] = str(tmp / 'never')
    assert ask(1, got=[LIST], update=True)[0] == OLD
    shutil.rmtree(tmp / 'never')
    served[LIST] = ok
    # 置き場に書けないなら、取りに行かずに知らせる
    os.environ['ZEIBAN_CACHE'] = str(core / 'zeiban.bin' / 'x')
    assert ask(1, got=[], update=True)[0] == OLD and 'ZEIBAN_CACHE' in logs[0]
    os.environ['ZEIBAN_CACHE'] = str(cache)

    # 置き場のファイルが壊れていたら、取り直す。取り直せなければ、入れた小包で続ける
    for net in (ok, None):
        (folder(r1) / 'tariff-us.bin').write_bytes(b'\0' * 64)
        (home / 'tariffs.json').write_text('{"v0-te')
        served[LIST] = net
        assert ask(0 if net else 1, got=both if net else [LIST], update=True)[0] == (NEW1 if net else OLD)
    served[LIST] = ok
    empty()

    # いくつものプロセスが同時に始めても、どれも新しい小包で答える
    with ThreadPoolExecutor(4) as pool:
        def one(_):
            with Zeiban(core, update=True) as z:
                return version(z)
        logs.clear()
        assert set(pool.map(one, range(4))) == {NEW1} and not logs, logs
    assert names() == sorted([folder(r1).name, 'tariffs.json']) and names(folder(r1)) == ['tariff-us.bin', 'tariff-us.json']

    # 新しい改訂に替えても、前のものは、すぐには消さない（ほかのプロセスがまだ使っているかもしれない）。
    # 1 か月使っていなければ消す。使っているもの・zeiban のものでないフォルダは、時刻が古くても消さない
    r2 = revision(NEW2)
    listed(pin, r1, r2)
    aged(home / 'tariffs.json', 24)
    assert ask(update=True)[0] == NEW2 and folder(r1).exists()
    (home / 'mine').mkdir()
    for d in (folder(r1), folder(r2), home / 'mine'):
        aged(d, 31 * 24)
    assert ask(update=True)[0] == NEW2 and names() == sorted([folder(r2).name, 'mine', 'tariffs.json']), names()
    listed(pin, r1)

    # 答えの来ない通信では、決めた長さしか待たず、手元のもので始める。次に起こすときは待たない。あとで答えが来たら、そのあとの要求から使う
    empty()
    hang.set()
    U.START_WAIT = 1
    logs.clear()
    t = time.time()
    with Zeiban(core, update=True) as z:
        assert version(z) == OLD and time.time() - t < 10 and len(logs) == 1, (time.time() - t, logs)
        t = time.time()
        assert ask(1, got=[], update=True)[0] == OLD
        hang.clear()
        until(lambda: version(z) == NEW1)
    U.START_WAIT = 60
    assert not note.exists()

    # 一覧の時刻を見て読むあいだに、ほかのプロセスが一覧を置き換えても、古い中身を新しいと取り違えない
    aged(home / 'tariffs.json', 48)
    listed(pin)
    real = U._recent

    def recent(path, seconds):
        if path.endswith('tariffs.json'):
            (home / 'tariffs.json').write_bytes(served[LIST])
        return real(path, seconds)
    U._recent = recent
    assert ask(got=[], update=True)[0] == OLD
    U._recent = real
    listed(pin, r1)
    aged(home / 'tariffs.json', 48)

    # 同じ置き場を使うほかのプログラムが失敗し続けていても、動き続けているほうの見直しは見に行く
    hour, day = U.HOUR, U.DAY
    U.HOUR, U.DAY = 3, 6
    note.write_text('down')
    hits.clear()
    with Zeiban(core, update=True) as z:
        assert not hits
        until(lambda: note.write_text('down') and LIST in hits)
    note.unlink(missing_ok=True)

    # 動き続けているあいだに出た改訂も、見直しのあとの要求から使う。要求は待たせない
    U.HOUR, U.DAY = 0.1, 0.4
    os.chdir(tmp)
    with Zeiban('core', update=True) as z:                     # 道は、開いたときのフォルダから見たもの
        os.chdir(SRC)
        assert version(z) == NEW1
        child = os.fork() if hasattr(os, 'fork') else None     # アプリが別の用で分けた子は、いまの実行ファイルの標準入力を開いたまま持つ
        if child == 0:
            time.sleep(60)
            os._exit(0)
        t = time.time()
        listed(pin, r1, r2)
        until(lambda: version(z) == NEW2)
        assert time.time() - t < 30, '分けた子が終わるまで、答えが止まった'
        if child:
            os.kill(child, signal.SIGKILL)
            os.waitpid(child, 0)
        # 替えるときに起こせなくても・起こしたものがすぐ終わっても、いまのまま続ける。要求のたびにではなく、次の見直しのあとに、また試す
        listed(pin)                                            # 公開が取り消されたら、その前へ戻る
        for exe in (str(tmp / 'no-such-zeiban'), sys.executable):
            zeiban.find_bin = lambda: exe
            logs.clear()
            until(lambda: version(z) == NEW2 and any('change over' in x for x in logs))
            logs.clear()
            t = time.time()
            n = sum(version(z) == NEW2 for _ in range(50))
            assert n == 50 and len(logs) <= (time.time() - t) / U.DAY + 1, (n, len(logs), time.time() - t)
        zeiban.find_bin = lambda: BIN
        until(lambda: version(z) == OLD)
        # 取れない改訂・動いているあいだに消えた目録でも、答えは止めない
        shutil.rmtree(folder(r1))
        gone = served.pop(f'/download/{NEW1}/tariff-us.bin')
        listed(pin, r1)
        (core / 'zeiban.json').rename(core / 'moved')
        logs.clear()
        until(lambda: logs and version(z) == OLD)
        (core / 'moved').rename(core / 'zeiban.json')
        logs.clear()
        until(lambda: any('404' in x for x in logs) and version(z) == OLD)
        served[f'/download/{NEW1}/tariff-us.bin'] = gone
        until(lambda: version(z) == NEW1)
        seen = threads()
    until(lambda: threads() == seen - 1)                       # close で、見直しも止まる
    z = Zeiban(core, update=True)
    z._p.stdin.close()
    del z
    gc.collect()
    until(lambda: threads() == seen - 1)                       # close を呼ばずに捨てても止まる
    U.HOUR, U.DAY = hour, day

    # 新しい小包が確かめに落ちたら、知らせて、入れた小包で続ける:
    # 中身が違う・ほかの重みのコアの小包・国が違う・この版では読めない・一覧の行がおかしい（置き場の外を指す）
    bad = {'bytes': {}, 'core': {'coreSha256': '0' * 64}, 'country': {'tariff': 'eu'}, 'sections': {'sections': {}}, 'sha256': {}, 'release': {}}
    for why, kv in bad.items():
        empty()
        x = revision('v0-test-hts-BAD', **kv)
        if why == 'bytes':
            served['/download/v0-test-hts-BAD/tariff-us.bin'] = b'\0' * 64
        listed(pin, {**x, **{'sha256': {'sha256': '../../../outside'}, 'release': {'release': '../../other/releases/download/x'}}.get(why, {})})
        assert ask(1, update=True)[0] == OLD, why
        assert names() == ([note.name] if why in ('sha256', 'release') else [note.name, 'tariffs.json']) and names(tmp) == ['cache', 'core', 'packs'], (why, names())
        assert ask(1, got=[], update=True)[0] == OLD, why      # 1 時間ほどは、取り直さない

    # 一覧に無い小包（自分で作った）・この版の無い一覧: 知らせて、そのまま使う（失敗ではない）
    for rows in ((r1, r2), ()):
        empty()
        listed(*rows)
        assert ask(1, got=[LIST], update=True)[0] == OLD and 'not in the list' in logs[0]
        assert ask(got=[], update=True)[0] == OLD and not note.exists()

    # 小包がコアと同じフォルダにある形でも、新しいほうを使う
    empty()
    listed(pin, r1)
    zeiban.tariff_dirs = lambda: []
    for ext in ('json', 'bin'):
        shutil.move(packs / f'tariff-us.{ext}', core)
    assert ask()[0] == OLD and ask(update=True)[0] == NEW1

    # 入っていない国: update だけでは取らない（一覧も見ない）。download もあれば、いちばん新しいもので答える
    empty()
    for ext in ('json', 'bin'):
        (core / f'tariff-us.{ext}').unlink()
    served.update({'/download/v0-test/tariff-us.json': BASE, '/download/v0-test/tariff-us.bin': DATA})
    try:
        ask(update=True)
        raise SystemExit('update が、入っていない国の小包を取った')
    except MissingTariff:
        assert not hits and not cache.exists()
    assert ask(update=True, download=True)[0] == NEW1
    assert ask(got=[], update=True, download=True)[0] == NEW1
srv.shutdown()
srv.server_close()
print('update test ok')
