"""zeiban: predicts the 10-digit US HTS code for a product text. The native binary ships inside the wheel.

    from zeiban import Zeiban

    with Zeiban('bundle') as z:              # the folder with zeiban.bin and zeiban.json
        r = z.classify({'name': 'Mens crew neck t-shirt', 'material': '100% cotton, knitted'})
        print(r['hsCode']['code'], r['sixDigitConfidence'], r['units'])

The request and response fields are the same as the command's (README of https://github.com/ikenokazuki/zeiban).
"""
import json
import os
import subprocess
import sys
import sysconfig

__all__ = ['Zeiban', 'find_bin']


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


class Zeiban:
    """Keeps one zeiban process running and sends it one request per call (not safe to share between threads)."""

    def __init__(self, bundle_dir, k=5):
        """bundle_dir: the folder with zeiban.bin and zeiban.json. k: how many codes to return."""
        self._p = subprocess.Popen([find_bin(), os.fspath(bundle_dir), str(int(k))], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def classify(self, req):
        """req: a dict such as {'name': ..., 'material': ...}. Returns the response dict; raises ValueError for a request the model rejects."""
        self._p.stdin.write(json.dumps(req, ensure_ascii=False).encode('utf-8') + b'\n')
        self._p.stdin.flush()
        line = self._p.stdout.readline()
        if not line:
            raise RuntimeError(f'zeiban exited with code {self._p.wait()} (is the bundle folder right?)')
        out = json.loads(line)
        if list(out) == ['error']:
            raise ValueError(out['error'])
        return out

    def close(self):
        if self._p.poll() is None:
            self._p.stdin.close()
            self._p.wait()
        self._p.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _main():
    exe = find_bin()
    if os.name == 'nt':
        sys.exit(subprocess.call([exe, *sys.argv[1:]]))
    os.execv(exe, [exe, *sys.argv[1:]])
