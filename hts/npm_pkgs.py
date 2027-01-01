# npm のパッケージを組む（wheels.yml のジョブ npm から呼ぶ。手元でも動く）:
#   python hts/npm_pkgs.py <wheel のフォルダ> <リリースのファイルのフォルダ> <出す先>
# 版は js/package.json の version（optionalDependencies の版も同じでないと止まる）。組むものは 4 種類で、npm pack で .tgz にする:
#   zeiban:                  包み（js/）・コア（zeiban.json・zeiban.bin）・zeiban.wasm
#   zeiban-bin-<os>-<cpu>:   wheel から取り出した実行ファイル（wheel のフォルダにある OS・CPU の分だけ）。Windows は zeiban-bin-windows-x64
#                            （npm の os は win32 のまま。名前の win32 は npm のスパム検知に断られた）
#   zeiban-tariff-<国>:      国の小包（リリースのファイルのフォルダにある tariff-<国>.json・.bin の分だけ）
#   zeiban-vision:           画像パック（リリースのファイルのフォルダにある vision.json・vision.bin）
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

R = Path(__file__).resolve().parent.parent
WHEELS = {  # npm の OS-CPU → wheel の名前の終わり（musllinux は入れない: npm は libc で分けられない。musl の機械では WebAssembly に落ちる）
    'linux-x64': 'manylinux*_x86_64.whl',
    'linux-arm64': 'manylinux*_aarch64.whl',
    'darwin-x64': 'macosx*_x86_64.whl',
    'darwin-arm64': 'macosx*_arm64.whl',
    'win32-x64': 'win_amd64.whl',
}


def bin_name(t):
    """npm の OS-CPU（WHEELS の鍵）→ 実行ファイルのパッケージの名前。"""
    return 'zeiban-bin-' + t.replace('win32-', 'windows-')


def main(wheels, rel, out):
    pkg = json.loads((R / 'js/package.json').read_text(encoding='utf-8'))
    v = pkg['version']
    if set(pkg['optionalDependencies']) != {bin_name(t) for t in WHEELS} or set(pkg['optionalDependencies'].values()) != {v}:
        raise SystemExit(f'js/package.json の optionalDependencies が、{sorted(bin_name(t) for t in WHEELS)} の {v} になっていない')
    out.mkdir(parents=True, exist_ok=True)
    src = out / 'src'
    shutil.rmtree(src, ignore_errors=True)

    def pack(d):
        subprocess.run(['npm', 'pack', '--loglevel=warn', '--pack-destination', str(out.resolve())], cwd=d, check=True, stdout=subprocess.DEVNULL)

    # 実行ファイル
    tpl = (R / 'js-bin/package.json').read_text(encoding='utf-8')
    readme = (R / 'js-bin/README.md').read_text(encoding='utf-8')
    for t, pat in WHEELS.items():
        whl = sorted(wheels.glob(f'*{pat}'))
        if not whl:
            continue
        if len(whl) > 1:
            raise SystemExit(f'{t} の wheel が 2 つ以上: {[w.name for w in whl]}')
        os_, cpu = t.split('-')
        exe = 'zeiban.exe' if os_ == 'win32' else 'zeiban'
        d = src / bin_name(t)
        d.mkdir(parents=True)
        with zipfile.ZipFile(whl[0]) as z:
            (name,) = [n for n in z.namelist() if n.endswith(f'.data/scripts/{exe}')]
            (d / exe).write_bytes(z.read(name))
        (d / exe).chmod(0o755)
        p = json.loads(tpl.replace('NAME', bin_name(t)).replace('PLATFORM', os_).replace('ARCH', cpu))
        p['version'] = v
        (d / 'package.json').write_text(json.dumps(p, indent=2) + '\n', encoding='utf-8')
        (d / 'README.md').write_text(readme.replace('NAME', bin_name(t)).replace('PLATFORM', os_).replace('ARCH', cpu), encoding='utf-8')
        shutil.copy(R / 'LICENSE', d)
        pack(d)
    # 国の小包
    tpl = (R / 'js-tariff/package.json').read_text(encoding='utf-8')
    for pj in sorted(rel.glob('tariff-*.json')):
        n = pj.stem[len('tariff-'):]
        d = src / f'zeiban-tariff-{n}'
        d.mkdir(parents=True)
        for ext in ('json', 'bin'):
            shutil.copy(rel / f'tariff-{n}.{ext}', d)
        p = json.loads(tpl.replace('NAME', n))
        p['version'] = v
        (d / 'package.json').write_text(json.dumps(p, indent=2) + '\n', encoding='utf-8')
        shutil.copy(R / 'js-tariff/README.md', d)
        shutil.copy(R / 'LICENSE', d)
        pack(d)
    # 画像パック
    d = src / 'zeiban-vision'
    d.mkdir(parents=True)
    p = json.loads((R / 'js-vision/package.json').read_text(encoding='utf-8'))
    p['version'] = v
    (d / 'package.json').write_text(json.dumps(p, indent=2) + '\n', encoding='utf-8')
    for f in (R / 'js-vision/README.md', R / 'LICENSE', R / 'NOTICE', rel / 'vision.json', rel / 'vision.bin'):
        shutil.copy(f, d)
    pack(d)
    # 本体
    d = src / 'zeiban'
    d.mkdir(parents=True)
    for f in ('zeiban.mjs', 'zeiban-native.mjs', 'zeiban-update.mjs', 'package.json', 'README.md'):
        shutil.copy(R / 'js' / f, d)
    for f in ('zeiban.json', 'zeiban.bin', 'zeiban.wasm'):
        shutil.copy(rel / f, d)
    shutil.copy(R / 'LICENSE', d)
    pack(d)
    shutil.rmtree(src)
    for f in sorted(out.glob('*.tgz')):
        print(f'{f.stat().st_size:>12,}  {f.name}')


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:4]))
