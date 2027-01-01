"""`Zeiban(update=True)`: finds tariff packs newer than the installed ones, and downloads them.

A thread of its own looks at the start, once a day after that, and an hour after a failure, so that no request waits for the network.
The list of published packs is an asset of the newest release: {core release: {pack name: [{'release', 'sha256'}, ... oldest first]}}
(made by hts/pack_index.py of the repository). What was fetched is kept in the `update` folder of the cache, in the same form as npm's zeiban-update.mjs:
the list, a folder for each pack named after its sha256, and `failed-pip`, which says why the last look failed (npm has its own, as the network
settings are not the same: a proxy that only one of the two uses must not keep the other from looking).
"""
import contextlib
import hashlib
import json
import logging
import os
import random
import re
import shutil
import subprocess
import tempfile
import threading
import time
from http.client import HTTPException
from urllib.request import urlopen

import zeiban

LIST_URL = 'https://github.com/ikenokazuki/zeiban/releases/latest/download/tariffs.json'
HOUR, DAY = 3600, 86400
START_WAIT = 15                                     # the longest a start waits for the look, in seconds
log = logging.getLogger('zeiban')


def _home():
    return os.path.join(os.path.abspath(zeiban.cache_dir()), 'update')


def _note():
    return os.path.join(_home(), 'failed-pip')


def _read(path):
    with open(path, 'rb') as f:
        return f.read()


def _write(path, data):
    with open(path, 'wb') as f:
        f.write(data)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _recent(path, seconds):
    """Whether the file was written within the last `seconds`. A time in the future (the clock was set back) does not count."""
    try:
        return 0 <= time.time() - os.path.getmtime(path) < seconds
    except OSError:
        return False


def _failed(why):
    """Leave a note for the next starts: for about an hour, none of them waits for the network."""
    with contextlib.suppress(OSError):
        os.makedirs(_home(), exist_ok=True)
        _write(_note(), why.encode())


def _get(url, sha=None):
    try:
        with urlopen(url, timeout=60) as r:
            data = r.read()
    except (OSError, HTTPException) as e:
        raise OSError(f'{url}: {e}') from None
    if sha and _sha(data) != sha:
        raise ValueError(f'{url}: the sha256 is not the listed one')
    return data


@contextlib.contextmanager
def _part():
    """A new folder in the cache to download into. It comes before the download, which would be for nothing if it could not be kept."""
    try:
        os.makedirs(_home(), exist_ok=True)
        tmp = tempfile.mkdtemp(prefix='part-', dir=_home())
    except OSError as e:
        raise OSError(f'{e} (set ZEIBAN_CACHE to a folder that can be written)') from None
    try:
        yield tmp
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _parse(data):
    """The list of published packs. Its values become parts of URLs and paths, so they are checked here."""
    index = json.loads(data)
    for packs in index.values():
        for r in (r for rows in packs.values() for r in rows):
            if not (re.fullmatch('v[0-9A-Za-z._-]+', r['release']) and re.fullmatch('[0-9a-f]{64}', r['sha256'])):
                raise ValueError(f'a bad line in the list of published packs: {r}')
    return index


def _fetch_list():
    with _part() as tmp:
        data = _get(LIST_URL)
        index = _parse(data)
        _write(os.path.join(tmp, 'tariffs.json'), data)
        with contextlib.suppress(OSError):          # Windows refuses while another process is reading it; then that one keeps the list fresh
            os.replace(os.path.join(tmp, 'tariffs.json'), os.path.join(_home(), 'tariffs.json'))
    return index


def _whole(folder, name, row):
    """Whether the pack is in the folder, undamaged."""
    try:
        pack = _read(os.path.join(folder, f'tariff-{name}.json'))
        return _sha(pack) == row['sha256'] and _sha(_read(os.path.join(folder, f'tariff-{name}.bin'))) == json.loads(pack)['sha256']
    except OSError:
        return False


def _fetch_pack(bundle, core, name, row, folder):
    url = zeiban.PACK_URL.format(release=row['release'], name=name, ext='{ext}')
    with _part() as tmp:
        data = _get(url.format(ext='json'), row['sha256'])
        pack = json.loads(data)
        if (pack['tariff'], pack['coreSha256']) != (name, core):
            raise ValueError(f'the {name!r} pack of {row["release"]} was made for another version of zeiban')
        _write(os.path.join(tmp, f'tariff-{name}.json'), data)
        _write(os.path.join(tmp, f'tariff-{name}.bin'), _get(url.format(ext='bin'), pack['sha256']))
        # one answer with it before it is used: changing over to a pack that cannot be read would stop every answer
        r = subprocess.run([zeiban.find_bin(), bundle, '1'], input=json.dumps({'name': 'shirt', 'tariff': name}).encode() + b'\n', capture_output=True, env=zeiban._env(bundle, [tmp]), timeout=120)
        answer = json.loads(r.stdout or '{"error": "no answer"}')
        if answer.get('htsRelease') != pack['htsRelease']:
            raise ValueError(f'the {name!r} pack of {row["release"]} does not work with this version of zeiban: {answer.get("error")}')
        os.makedirs(folder, exist_ok=True)
        try:
            for ext in ('bin', 'json'):             # the data first: the manifest says that the pack is there
                os.replace(os.path.join(tmp, f'tariff-{name}.{ext}'), os.path.join(folder, f'tariff-{name}.{ext}'))
        except OSError:                             # Windows refuses when another process has just put the same pack there and uses it
            if not _whole(folder, name, row):
                raise


def _installed(bundle, man):
    """{pack name: the manifest of the installed pack}, for the packs that the bundle's manifest lists."""
    found = {}
    for name in man.get('tariffs') or {}:
        for d in [bundle, *zeiban._search_path(bundle).split(os.pathsep)]:
            path = os.path.join(d, f'tariff-{name}.json')
            if d and os.path.isfile(path):
                found[name] = path
                break
    return found


def _look(bundle, asked):
    """Look once. asked: a caller waits for it. Returns ({pack name: the folder of a pack newer than the installed one}, the seconds until the next look)."""
    man = zeiban._manifest(bundle)
    installed = _installed(bundle, man)
    if not installed:
        return {}, DAY
    kept = os.path.join(_home(), 'tariffs.json')
    newer, wrong, index, fetched = {}, [], None, False
    with contextlib.suppress(OSError):
        if asked and _recent(_note(), HOUR * 0.9):  # do not keep the caller waiting again for what has just failed
            wrong.append(_read(_note()).decode('utf-8', 'replace') or 'the last look failed')
    skip = bool(wrong)
    fresh = _recent(kept, DAY - HOUR)               # before it is read: another process may replace it in between
    with contextlib.suppress(Exception):            # not fetched yet, or damaged
        index = _parse(_read(kept))
    online = not skip
    if online and not (index and fresh):
        try:
            index, fetched = _fetch_list(), True
        except Exception as e:
            online = False
            wrong.append(str(e))
    for name, path in installed.items():
        rows = (index or {}).get(man['tariffs'][name]['release'], {}).get(name, [])
        sha = _sha(_read(path))
        at = next((i for i, r in enumerate(rows) if r['sha256'] == sha), None)
        if at is None:
            if fetched:
                log.warning('zeiban: the installed %r pack is not in the list of published packs, so it is used as it is', name)
            continue
        for row in reversed(rows[at + 1:]):         # the newest, or else the newest of those fetched before
            folder = os.path.join(_home(), row['sha256'][:16])
            if online and row is rows[-1] and not _whole(folder, name, row):
                try:
                    _fetch_pack(bundle, man.get('rawSha256') or man['sha256'], name, row, folder)
                except Exception as e:
                    wrong.append(str(e))
            if _whole(folder, name, row):
                newer[name] = folder
                with contextlib.suppress(OSError):
                    os.utime(folder)                # still in use (see below)
                break
    with contextlib.suppress(OSError):
        for d in os.scandir(_home()):               # remove what no process has used for a month
            if re.fullmatch('[0-9a-f]{16}|part-.*', d.name) and time.time() - d.stat().st_mtime > 30 * DAY:
                shutil.rmtree(d.path, ignore_errors=True)
    if not wrong:
        with contextlib.suppress(OSError):
            os.remove(_note())
        return newer, DAY + random.random() * HOUR  # the processes of a server were started together: do not look, and try what is new, all at once
    log.warning('zeiban could not get the newest tariff tables and goes on with the ones it has: %s', '; '.join(wrong))
    if not skip:
        _failed('; '.join(wrong))
    return newer, HOUR


class Updates:
    """Looks for newer packs when told to, and by itself after that. `packs` is what it found last: {pack name: folder}."""

    def __init__(self, bundle):
        self.packs, self._bundle, self._next, self._closed = {}, bundle, None, False
        self._wake, self._done = threading.Event(), threading.Event()
        threading.Thread(target=self._run, name='zeiban-update', daemon=True).start()

    def _run(self):
        while True:
            asked = self._wake.wait(self._next)
            if self._closed:
                return
            self._wake.clear()
            try:
                self.packs, self._next = _look(self._bundle, asked)
            except Exception as e:                  # whatever goes wrong here must not stop the answers
                log.warning('zeiban could not look for newer tariff tables and goes on with the ones it has: %s', e)
                self._next = HOUR
            self._done.set()

    def look(self):
        """Look now. Waits for START_WAIT seconds at most; what is found later is used from then on."""
        self._done.clear()
        self._wake.set()
        if not self._done.wait(START_WAIT):
            why = f'no answer within {START_WAIT} seconds'
            _failed(why)
            log.warning('zeiban goes on with the tariff tables it has and will change over when the newest ones have arrived: %s', why)

    def close(self):
        self._closed = True
        self._wake.set()
