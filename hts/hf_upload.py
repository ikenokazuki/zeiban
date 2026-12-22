"""Hugging Face（ikeno-ada/zeiban）に上げる。wheels.yml（本体のリリース）と ref-published.yml（参照データベースのリリース）から呼ぶ。

  python hts/hf_upload.py release <タグ> <置き場> [--dry-run]
      置き場のコア・目録・国の小包（目録の tariffs）・画像パック・語の区切りの定義と、リポジトリの hf/README.md（カード）・py/zeiban.py・
      py/zeiban_ref.py・NOTICE・LICENSE を上げ、同じ名前のタグを付ける。そのタグが Hugging Face にもう在れば何もしない。
      カードに「The current version is `<タグ>`」が無ければ止まる（前の版のカードを上げないため）。
  python hts/hf_upload.py ref <タグ> <置き場> [--dry-run]
      参照データベース（zeiban-ref.sqlite・NOTICE.ref-pack.txt）を差し替える。タグは付けない。

置き場のファイルの sha256 は、呼ぶ側が確かめておく（hts/release_files.sh・リリースの SHA256SUMS.txt）。
トークンは環境変数 HF_TOKEN（huggingface_hub が読む。書き込みはこのリポジトリだけのもの）。--dry-run では Hugging Face に繋がない。
"""
import argparse
import json
import sys
from pathlib import Path

REPO = 'ikeno-ada/zeiban'
ROOT = Path(__file__).resolve().parent.parent


def files(kind, tag, d):
    """上げるファイルの並び [(Hugging Face での名前, 手元のパス)]。"""
    if kind == 'ref':
        out = [(n, d / n) for n in ['zeiban-ref.sqlite', 'NOTICE.ref-pack.txt']]
    else:
        man = json.loads((d / 'zeiban.json').read_text())
        out = [(n, d / n) for n in ['zeiban.bin', 'zeiban.json', 'tokenizer.json', 'bmx-tokenizer.json']]
        for t in sorted(man.get('tariffs', {})):
            out += [(f'tariff-{t}.{x}', d / f'tariff-{t}.{x}') for x in ('json', 'bin')]
        out += [(n, d / n) for n in ('vision.json', 'vision.bin')]
        out += [('README.md', ROOT / 'hf/README.md'), ('zeiban.py', ROOT / 'py/zeiban.py'), ('zeiban_ref.py', ROOT / 'py/zeiban_ref.py'),
                ('NOTICE', ROOT / 'NOTICE'), ('LICENSE', ROOT / 'LICENSE')]
        if f'The current version is `{tag}`' not in (ROOT / 'hf/README.md').read_text():
            sys.exit(f'hf/README.md が {tag} のカードになっていない（「The current version is `{tag}`」が無い）')
    missing = [str(p) for _, p in out if not p.is_file()]
    if missing:
        sys.exit('無いファイル: ' + ', '.join(missing))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('kind', choices=['release', 'ref'])
    ap.add_argument('tag')
    ap.add_argument('dir', type=Path)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    fs = files(a.kind, a.tag, a.dir)
    for n, p in fs:
        print(f'{n}\t{p.stat().st_size}')
    if a.dry_run:
        return
    from huggingface_hub import CommitOperationAdd, HfApi
    api = HfApi()
    if a.kind == 'release' and a.tag in {t.name for t in api.list_repo_refs(REPO).tags}:
        print(f'{a.tag} のタグは Hugging Face にもう在る。何もしない')
        return
    msg = f'{a.tag}' if a.kind == 'release' else f'zeiban-ref.sqlite: {a.tag}'
    c = api.create_commit(repo_id=REPO, operations=[CommitOperationAdd(path_in_repo=n, path_or_fileobj=str(p)) for n, p in fs],
                          commit_message=msg)
    print('commit', c.oid)
    if a.kind == 'release':
        api.create_tag(REPO, tag=a.tag, revision=c.oid)
        print('tag', a.tag)


if __name__ == '__main__':
    main()
