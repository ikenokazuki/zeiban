"""画像パック（vision.json・vision.bin）を、学習の出力から作る。

    python hts/vision_pack.py <学習の出力 .pt> <融合の係数 .json> <本体の zeiban.json> <出力のフォルダ>

学習の出力: {'quant': {名前: {bits, shape, packed, scale}}, 'fp16': {名前: 値}}（google/siglip2-base-patch16-224 の画像側と、5 段の頭）。
融合の係数: {'us': {'theta': [[5 個] が 5 段], 'tau': [5 個]}, 'core': {'theta': [[4 個] が 3 段]}}。
行列は 4 ビット。64 個ごとに、1 バイトの下 4 ビットが w[j]、上 4 ビットが w[j + 32]（どれも値 + 8）の並び（本体の k128_v1 と同じ）にしてから、huff8 で縮める。
書いたあとに読み直して、学習の出力と全部の値が同じことを確かめる。
"""
import hashlib
import json
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import huff8  # noqa: E402

LAYERS = 12
MODEL = 'google/siglip2-base-patch16-224'


def names():
    """区画の名前 → (行列の名前, 偏りの名前) と、fp16 のまま置く区画 → 名前の並び（続けて置く）。"""
    mats, vecs = {}, {'v.patch': ['vit.embeddings.patch_embedding.weight'], 'v.patch.b': ['vit.embeddings.patch_embedding.bias'],
                      'v.pos': ['vit.embeddings.position_embedding.weight'], 'v.probe': ['vit.head.probe']}
    pair = lambda k: [f'{k}.weight', f'{k}.bias']
    for i in range(LAYERS):
        e = f'vit.encoder.layers.{i}'
        for k, n in (('q', 'q_proj'), ('k', 'k_proj'), ('v', 'v_proj'), ('o', 'out_proj')):
            mats[f'v.l{i}.{k}'] = (f'layer.{i}.self_attn.{n}.weight', f'{e}.self_attn.{n}.bias')
        for k in ('fc1', 'fc2'):
            mats[f'v.l{i}.{k}'] = (f'layer.{i}.mlp.{k}.weight', f'{e}.mlp.{k}.bias')
        vecs[f'v.l{i}.n1'], vecs[f'v.l{i}.n2'] = pair(f'{e}.layer_norm1'), pair(f'{e}.layer_norm2')
    vecs['v.post'], vecs['v.pool.n'], vecs['v.head.n'] = pair('vit.post_layernorm'), pair('vit.head.layernorm'), pair('head.norm')
    mats['v.pool.qkv'] = ('map_head.attn.in_proj_weight', 'vit.head.attention.in_proj_bias')
    mats['v.pool.o'] = ('map_head.attn.out_proj.weight', 'vit.head.attention.out_proj.bias')
    for k in ('fc1', 'fc2'):
        mats[f'v.pool.{k}'] = (f'map_head.mlp.{k}.weight', f'vit.head.mlp.{k}.bias')
    mats['v.head.mlp'] = ('five_level_head.mlp.0.weight', 'head.mlp.0.bias')
    for t in range(5):
        mats[f'v.head.h{t}'] = (f'five_level_head.heads.{t}.weight', f'head.heads.{t}.bias')
    return mats, vecs


def nibbles(packed) -> np.ndarray:
    """学習の出力の並び（下 4 ビットが先）→ 1 個ずつの値 + 8。"""
    b = np.asarray(packed, np.uint8).reshape(-1)
    return np.stack([b & 15, b >> 4], 1).reshape(-1)


def to_k128(u: np.ndarray, out: int, inp: int) -> np.ndarray:
    assert inp % 64 == 0 and out % 4 == 0
    g = u.reshape(out, inp // 64, 2, 32)
    return (g[:, :, 0] | g[:, :, 1] << 4).reshape(-1)


def from_k128(b: np.ndarray, out: int, inp: int) -> np.ndarray:
    b = b.reshape(out, inp // 64, 32)
    return np.stack([b & 15, b >> 4], 2).reshape(-1)


def build(src: dict, fusion: dict, core: dict, out: Path):
    mats, vecs = names()
    used = {n for m in mats.values() for n in m} | {n for v in vecs.values() for n in v}
    assert used == set(src['quant']) | set(src['fp16']), sorted(used ^ (set(src['quant']) | set(src['fp16'])))[:5]
    half = lambda n: src['fp16'][n].numpy().astype('<f2').reshape(-1)
    blob, sec = bytearray(), {}

    def put(name, data: bytes, dtype, shape, **more):
        blob.extend(b'\0' * (-len(blob) % 64))
        sec[name] = {'offset': len(blob), 'size': len(data), 'crc32': zlib.crc32(data), 'dtype': dtype, 'shape': list(map(int, shape)), **more}
        blob.extend(data)

    for name, (w, b) in mats.items():
        q = src['quant'][w]
        assert q['bits'] == 4
        rows, cols = q['shape']
        raw = to_k128(nibbles(q['packed']), rows, cols).tobytes()
        put(name, huff8.encode(raw), 'uint8', (rows, cols), layout='k128', codec='huff8', raw=len(raw))
        put(f'{name}.s', q['scale'].numpy().astype('<f4').tobytes(), 'float32', (rows,))
        put(f'{name}.b', half(b).tobytes(), 'float16', (rows,))
    for name, parts in vecs.items():
        v = np.concatenate([half(p) for p in parts])
        put(name, v.tobytes(), 'float16', (v.size,))
    us, base = fusion['us'], fusion['core']
    assert [len(x) for x in us['theta']] == [5] * 5 and len(us['tau']) == 5 and [len(x) for x in base['theta']] == [4] * 3
    man = {'file': 'vision.bin', 'model': MODEL, 'image': 224, 'patch': 16, 'dim': 768, 'heads': 12, 'layers': LAYERS, 'coreSha256': core.get('rawSha256', core['sha256']),
           'fusion': fusion, 'bytes': len(blob), 'sha256': hashlib.sha256(blob).hexdigest(), 'sections': sec}
    out.mkdir(parents=True, exist_ok=True)
    (out / 'vision.bin').write_bytes(blob)
    (out / 'vision.json').write_text(json.dumps(man, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf-8')


def verify(src: dict, d: Path):
    man, raw = json.loads((d / 'vision.json').read_text(encoding='utf-8')), (d / 'vision.bin').read_bytes()
    assert man['bytes'] == len(raw) and hashlib.sha256(raw).hexdigest() == man['sha256']
    mats, vecs = names()
    get = lambda n: raw[man['sections'][n]['offset']:][:man['sections'][n]['size']]
    back = dict(zip(mats, huff8.decode_many([(get(n), man['sections'][n]['raw']) for n in mats])))
    for n, (w, b) in mats.items():
        q = src['quant'][w]
        assert np.array_equal(from_k128(np.frombuffer(back[n], np.uint8), *q['shape']), nibbles(q['packed'])), n
        assert np.array_equal(np.frombuffer(get(f'{n}.s'), '<f4'), q['scale'].numpy()) and get(f'{n}.b') == src['fp16'][b].numpy().astype('<f2').tobytes(), n
    for n, parts in vecs.items():
        assert get(n) == b''.join(src['fp16'][p].numpy().astype('<f2').tobytes() for p in parts), n
    print(f"vision.bin {len(raw):,} B・区画 {len(man['sections'])}・行列 {len(mats)}（{sum(man['sections'][n]['raw'] for n in mats):,} → {sum(man['sections'][n]['size'] for n in mats):,} B）・全部の値が一致")


def main():
    import torch
    pt, fusion, core, out = map(Path, sys.argv[1:5])
    src = torch.load(pt, map_location='cpu', weights_only=True)
    build(src, json.loads(fusion.read_text(encoding='utf-8')), json.loads(core.read_text(encoding='utf-8')), out)
    verify(src, out)


if __name__ == '__main__':
    main()
