"""CelebA 64x64 preprocessing: official split, 8 pre-specified binary attributes.

Center crop 140x140 (standard for 64x64 CelebA generative models), resize with
Lanczos to 64x64, store uint8 images, the 8 attributes in {0,1}, and split ids.
"""
import io
import json
import zipfile
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from layout import ROOT as WORKSPACE
from PIL import Image

SRC = (WORKSPACE / 'data/celeba_dl/celeba')
DST = (WORKSPACE / 'data/celeba64')
ATTRS = ['Blond_Hair', 'Male', 'Young', 'Smiling', 'Eyeglasses',
         'Heavy_Makeup', 'Wearing_Lipstick', 'No_Beard']


def load(names):
    out = np.empty((len(names), 64, 64, 3), dtype=np.uint8)
    with zipfile.ZipFile(SRC/'img_align_celeba.zip') as z:
        for i, name in enumerate(names):
            img = Image.open(io.BytesIO(z.read('img_align_celeba/'+name))).convert('RGB')
            w, h = img.size
            left, top = (w-140)//2, (h-140)//2
            img = img.crop((left, top, left+140, top+140)).resize((64, 64), Image.LANCZOS)
            out[i] = np.asarray(img)
    return out


def main():
    DST.mkdir(parents=True, exist_ok=True)
    lines = (SRC/'list_attr_celeba.txt').read_text().splitlines()
    header = lines[1].split()
    rows = [l.split() for l in lines[2:] if l.strip()]
    names = [r[0] for r in rows]
    values = np.array([[int(v) for v in r[1:]] for r in rows])
    attrs = (values[:, [header.index(a) for a in ATTRS]] > 0).astype(np.int64)
    part = dict(l.split() for l in (SRC/'list_eval_partition.txt').read_text().splitlines())
    split = np.array([int(part[n]) for n in names])
    chunks = [names[i:i+2000] for i in range(0, len(names), 2000)]
    with Pool(4) as pool:
        images = np.concatenate(pool.map(load, chunks))
    np.save(DST/'images.npy', images)
    np.save(DST/'attrs.npy', attrs)
    np.savez(DST/'splits.npz', train=np.flatnonzero(split == 0),
             validation=np.flatnonzero(split == 1), test=np.flatnonzero(split == 2))
    (DST/'manifest.json').write_text(json.dumps({
        'attributes': ATTRS, 'n': len(names), 'split_sizes': np.bincount(split).tolist(),
        'preprocess': 'center crop 140x140, Lanczos resize 64x64',
        'train_attribute_means': attrs[split == 0].mean(0).round(4).tolist(),
        'train_unique_states': int(len(np.unique(attrs[split == 0], axis=0)))}, indent=2))
    print((DST/'manifest.json').read_text())


if __name__ == '__main__':
    main()
