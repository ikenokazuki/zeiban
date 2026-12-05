# 試し: zeiban.wasm を、Python から wasmtime で動かす薄い包み（js/zeiban.mjs と同じ 6 つの口を呼ぶ）。torch も numpy も要らない。
#   z = Zeiban('zeiban.wasm', '<一式のフォルダ>'); z.classify({'name': 'Mens crew neck t-shirt', 'material': '100% cotton'})
# cache=True: 機械語に直した結果を wasmtime の置き場（~/.cache/wasmtime）に残し、2 回目からの読み込みを速くする。
import ctypes
import json
import os
from wasmtime import Config, Engine, Instance, Module, Store

_EXPORTS = ('zb_alloc', 'zb_free', 'zb_load', 'zb_classify', 'zb_out_ptr', 'zb_out_len')


class Zeiban:
    def __init__(self, wasm_path, bundle_dir, cache=False):
        cfg = Config()
        if cache:
            cfg.cache = True
        self.store = Store(Engine(cfg))
        ex = Instance(self.store, Module.from_file(self.store.engine, str(wasm_path)), []).exports(self.store)
        self.mem, self.f = ex['memory'], {k: ex[k] for k in _EXPORTS}
        (pm, nm), (pb, nb) = self._put_file(os.path.join(bundle_dir, 'zeiban.json')), self._put_file(os.path.join(bundle_dir, 'zeiban.bin'))
        if self.f['zb_load'](self.store, pm, nm, pb, nb):      # 一式の場所は、wasm の側が持ち続ける（解放しない）
            raise RuntimeError(self._out())
        self.f['zb_free'](self.store, pm, nm)

    def _view(self, p, n):
        # wasm のメモリは伸びると付け替わるので、使うたびに場所を取り直す
        return (ctypes.c_ubyte * n).from_address(ctypes.addressof(self.mem.data_ptr(self.store).contents) + p)

    def _put_file(self, path):
        """ファイルを、Python の側に写しを作らずに、wasm のメモリへじかに読む。"""
        n = os.path.getsize(path)
        p = self.f['zb_alloc'](self.store, n)
        view, got = memoryview(self._view(p, n)).cast('B'), 0
        with open(path, 'rb', buffering=0) as f:
            while got < n:
                r = f.readinto(view[got:])
                if not r:
                    raise OSError(f'読み切れない: {path}')
                got += r
        return p, n

    def _out(self):
        return bytes(self._view(self.f['zb_out_ptr'](self.store), self.f['zb_out_len'](self.store))).decode('utf-8')

    def classify(self, req, k=5):
        b = json.dumps(req, ensure_ascii=False).encode('utf-8')
        p = self.f['zb_alloc'](self.store, len(b))
        ctypes.memmove(self._view(p, len(b)), b, len(b))
        rc = self.f['zb_classify'](self.store, p, len(b), k)
        self.f['zb_free'](self.store, p, len(b))
        s = self._out()
        if rc:
            raise ValueError(s)
        return json.loads(s)
