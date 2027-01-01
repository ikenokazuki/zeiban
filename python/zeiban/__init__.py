"""zeiban: predicts the tariff code for a product text. The native binary ships inside the wheel.

    from zeiban import Zeiban

    with Zeiban() as z:
        r = z.classify({'name': 'Mens crew neck t-shirt', 'material': '100% cotton, knitted', 'tariff': 'us'})
        print(r['hsCode']['code'], r['sixDigitConfidence'], r['units'])

The model data comes from the zeiban-bundle package, which is installed with this one: on its own it answers
up to 6 digits (the HS subheading). The 8- and 10-digit codes of a country's tariff come from its pack, a package
you choose when installing (`pip install "zeiban[us]"`, `"zeiban[us,eu]"`). Without a pack the answer stops at
6 digits. With the US pack the 6 digits of English input are decided as in zeiban 0.7 and can differ from the core's
(docs/architecture.en.md in the repository). Packs are never downloaded unless you ask for it: `Zeiban(download=True)` (or ZEIBAN_DOWNLOAD=1)
fetches a missing pack the first time a request names it, and `download_tariff()` fetches one up front.
`Zeiban(update=True)` (or ZEIBAN_UPDATE=1) answers with the newest published tariff tables without upgrading the packages.
Pass a folder (`Zeiban('my-bundle')`) to use another bundle.

A photo of the product can go with the text once the photo pack is installed (`pip install "zeiban[vision]"`):

        r = z.classify({'name': 'Tote bag', 'tariff': 'us'}, image='photo.jpg')     # or the bytes of a JPEG, PNG or WebP file

The request and response fields are the same as the command's (README of https://github.com/ikenokazuki/zeiban).
"""
import base64
import contextlib
import hashlib
import json
import os
import subprocess
import sys
import sysconfig
import weakref

__all__ = ['Zeiban', 'MissingTariff', 'MissingVision', 'find_bin', 'bundle_dir', 'tariff_dirs', 'cache_dir', 'download_tariff']

PACK_URL = 'https://github.com/ikenokazuki/zeiban/releases/download/{release}/tariff-{name}.{ext}'


class MissingTariff(ValueError):
    """The request named a tariff whose pack is not installed (and downloading is off). `.tariff` is its name."""

    def __init__(self, message, tariff):
        super().__init__(message)
        self.tariff = tariff


class MissingVision(ValueError):
    """A photo was passed but the photo pack is not installed (`pip install "zeiban[vision]"`)."""


def find_bin():
    """The path of the zeiban executable installed with this package."""
    exe = 'zeiban' + ('.exe' if os.name == 'nt' else '')
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dirs = [sysconfig.get_path('scripts'), os.path.join(here, 'bin')]            # the second one is `pip install --target`
    try:
        dirs.insert(1, sysconfig.get_path('scripts', sysconfig.get_preferred_scheme('user')))   # `pip install --user`
    except (AttributeError, KeyError):
        pass
    for d in dirs:
        p = os.path.join(d, exe)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f'{exe} was not found in {dirs}')


def bundle_dir():
    """The folder of the model data installed with this package (the zeiban-bundle package)."""
    try:
        import zeiban_bundle
    except ImportError:
        raise FileNotFoundError('the model data is not installed: run `pip install zeiban-bundle`, or pass a bundle folder') from None
    return zeiban_bundle.path()


def tariff_dirs():
    """The folders of the installed packs (the zeiban-tariff-<name> packages and zeiban-vision all put their files in the zeiban_tariffs folder)."""
    try:
        import zeiban_tariffs
    except ImportError:
        return []
    return [os.fspath(p) for p in zeiban_tariffs.__path__]


def cache_dir():
    """Where downloaded packs are kept: ZEIBAN_CACHE if set, else the user cache folder."""
    if os.environ.get('ZEIBAN_CACHE'):
        return os.environ['ZEIBAN_CACHE']
    if os.name == 'nt':
        base = os.environ.get('LOCALAPPDATA') or os.path.expanduser('~')
    elif sys.platform == 'darwin':
        base = os.path.expanduser('~/Library/Caches')
    else:
        base = os.environ.get('XDG_CACHE_HOME') or os.path.expanduser('~/.cache')
    return os.path.join(base, 'zeiban')


def _manifest(bundle):
    with open(os.path.join(bundle, 'zeiban.json'), encoding='utf-8') as f:
        return json.load(f)


def _pack_caches(man):
    """{pack name: its cache folder}. Each folder is named after the sha256 pinned in the bundle's manifest, so a pack downloaded for another release is never picked up."""
    return {n: os.path.join(cache_dir(), p['sha256'][:16]) for n, p in (man.get('tariffs') or {}).items()}


def _search_path(bundle):
    """ZEIBAN_TARIFFS for the binary: the installed packs, the downloaded ones, then the folders the caller set."""
    try:
        cached = _pack_caches(_manifest(bundle)).values()
    except (OSError, ValueError, KeyError):
        cached = ()                                         # the binary reports a bad folder itself
    return os.pathsep.join(d for d in [*tariff_dirs(), *cached, os.environ.get('ZEIBAN_TARIFFS', '')] if d)


def _env(bundle, newer=()):
    """The environment of the binary. newer: the folders of the packs found by `update`, which come before every other pack."""
    return {**os.environ, 'ZEIBAN_TARIFFS': _search_path(bundle), 'ZEIBAN_TARIFFS_FIRST': os.pathsep.join(newer)}


def download_tariff(name, bundle=None):
    """Download the pack of tariff `name` listed in the bundle's manifest into the cache, checking its sha256. Returns the folder.

    The manifest pins the release and the sha256 of the pack's manifest, and that manifest pins the sha256 of the pack's data."""
    from urllib.request import urlopen
    man = _manifest(os.fspath(bundle) if bundle is not None else bundle_dir())
    pin = (man.get('tariffs') or {}).get(name)
    if not pin:
        raise MissingTariff(f'no downloadable pack named {name!r} for this bundle (listed: {sorted(man.get("tariffs") or {})})', name)

    def get(ext, sha):
        url = PACK_URL.format(release=pin['release'], name=name, ext=ext)
        with urlopen(url, timeout=120) as r:
            b = r.read()
        if hashlib.sha256(b).hexdigest() != sha:
            raise RuntimeError(f'{url}: the sha256 does not match the bundle')
        return b

    dest = _pack_caches(man)[name]
    pj = get('json', pin['sha256'])
    pb = get('bin', json.loads(pj)['sha256'])
    os.makedirs(dest, exist_ok=True)
    for ext, b in (('bin', pb), ('json', pj)):         # the data first: the binary looks for the manifest
        tmp = os.path.join(dest, f'.tariff-{name}.{ext}.part')
        with open(tmp, 'wb') as f:
            f.write(b)
        os.replace(tmp, os.path.join(dest, f'tariff-{name}.{ext}'))
    return dest


def _stop(p):
    if p.poll() is None:
        p.kill()                                         # closing its input is not enough: a process forked from this one may hold it open too
        p.wait()
    for f in (p.stdin, p.stdout):
        with contextlib.suppress(OSError):               # what it did not read is lost with it
            f.close()


class Zeiban:
    """Keeps one zeiban process running and sends it one request per call (not safe to share between threads)."""

    def __init__(self, bundle=None, k=5, download=None, update=None):
        """bundle: a folder with zeiban.bin and zeiban.json (default: the installed zeiban-bundle). k: how many codes to return.
        download: fetch a missing tariff pack when a request names it (default: off, or the ZEIBAN_DOWNLOAD environment variable).
        update: answer with the newest published tariff tables without upgrading the packages (default: off, or the ZEIBAN_UPDATE environment variable).
        It looks for tables newer than the installed ones at the start (for 15 seconds at most) and then once a day in the background, and goes on with
        the ones it has when that fails (the `zeiban` logger says why). `htsRelease` in the response names the table used."""
        on = lambda v, name: v if v is not None else os.environ.get(name, '').lower() in ('1', 'true', 'yes')
        self._bundle, self._k = os.path.abspath(bundle if bundle is not None else bundle_dir()), str(int(k))
        self._download, self._updates = on(download, 'ZEIBAN_DOWNLOAD'), None
        if on(update, 'ZEIBAN_UPDATE'):
            from ._update import Updates
            self._updates = Updates(self._bundle)
            weakref.finalize(self, self._updates.close)
            self._updates.look()
        self._newer = self._seen = self._updates.packs if self._updates else {}
        self._p = self._start(self._newer)

    def _start(self, newer):
        return subprocess.Popen([find_bin(), self._bundle, self._k], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=_env(self._bundle, newer.values()))

    def _change_over(self):
        """If the last look found other packs than the ones in use, start a process with them and stop the old one once the new one answers.
        If that fails, the old one goes on, and the next look tries again."""
        found, old = self._updates.packs, self._p
        if found is self._seen:
            return
        self._seen = found
        if found != self._newer:
            try:
                self._p = self._start(found)
                self._send({})
            except (OSError, RuntimeError) as e:
                from ._update import log
                log.warning('zeiban could not change over to the newest tariff tables: %s', e)
                old, self._p = self._p, old
            else:
                self._newer = found
            if old is not self._p:
                _stop(old)

    def _send(self, req):
        self._p.stdin.write(json.dumps(req, ensure_ascii=False).encode('utf-8') + b'\n')
        self._p.stdin.flush()
        line = self._p.stdout.readline()
        if not line:
            raise RuntimeError(f'zeiban exited with code {self._p.wait()} (is the bundle folder right?)')
        return json.loads(line)

    def classify(self, req, image=None):
        """req: a dict such as {'name': ..., 'material': ..., 'tariff': 'us'}. Returns the response dict.
        image: a photo of the product, as a path or as the bytes of a JPEG, PNG or WebP file. It is an argument and not a key of `req`,
        so a request that came from somewhere else cannot name a file to read. Pass the same photo again when answering a question.
        Raises ValueError for a request the model rejects, MissingTariff (a ValueError) for a tariff whose pack is not installed,
        and MissingVision (a ValueError) for a photo without the photo pack."""
        if image is not None:
            if req.get('imageBase64') is not None:
                raise ValueError('pass image or imageBase64, not both')
            if isinstance(image, (str, os.PathLike)):
                with open(image, 'rb') as f:
                    image = f.read()
            req = {**req, 'imageBase64': base64.b64encode(image).decode('ascii')}
        if self._updates:
            self._change_over()
        out = self._send(req)
        if 'missingTariff' in out and self._download:
            download_tariff(out['missingTariff'], self._bundle)
            if self._updates:                              # the pack just fetched is the one of this version: see if there is a newer one
                self._updates.look()
                self._change_over()
            out = self._send(req)
        if 'error' in out and set(out) <= {'error', 'missingTariff', 'missingVision'}:
            if 'missingTariff' in out:
                raise MissingTariff(out['error'], out['missingTariff'])
            if 'missingVision' in out:
                raise MissingVision(out['error'])
            raise ValueError(out['error'])
        return out

    def close(self):
        if self._updates:
            self._updates.close()
        _stop(self._p)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _main():
    """`python -m zeiban [bundle folder] [k]`: the zeiban command, with the installed model data when no folder is given."""
    exe, args = find_bin(), sys.argv[1:]
    if not args or args[0].isdigit():
        args = [bundle_dir(), *args]
    os.environ['ZEIBAN_TARIFFS'] = _search_path(args[0])
    if os.name == 'nt':
        sys.exit(subprocess.call([exe, *args]))
    os.execv(exe, [exe, *args])
