"""Prepare the AwA2 domain: class-level binary attributes (predicate-matrix-binary) assigned to every image of a class,
a seeded 80/20 split by image (all 50 classes are in the population), 224x224 centre crops, probe candidates
(train prevalence between 4% and 96%). Images are read from raw/awa2 (extracted archive).
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from layout import ROOT as WORKSPACE
from PIL import Image

SRC = (WORKSPACE / 'raw/awa2'); OUT = (WORKSPACE / 'data/awa2')
ROOT = next(SRC.rglob('predicate-matrix-binary.txt')).parent
classes = [l.split()[1] for l in open(ROOT/'classes.txt') if l.strip()]
preds = [l.split()[1] for l in open(ROOT/'predicates.txt') if l.strip()]
M = np.loadtxt(ROOT/'predicate-matrix-binary.txt', dtype=np.int8)
files = [(c, p) for i, c in enumerate(classes) for p in sorted((ROOT/'JPEGImages'/c).glob('*.jpg'))]


def load(i):
    im = Image.open(files[i][1]).convert('RGB'); w, h = im.size; s = min(w, h)
    return np.asarray(im.crop(((w-s)//2, (h-s)//2, (w-s)//2+s, (h-s)//2+s)).resize((224, 224), Image.BICUBIC))


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(16) as ex:
        imgs = np.stack(list(ex.map(load, range(len(files)), chunksize=64)))
    cls = np.array([classes.index(c) for c, _ in files])
    lab = M[cls]
    split = (np.random.default_rng(0).random(len(files)) < .8).astype(np.int8)
    np.save(OUT/'images224.npy', imgs); np.save(OUT/'labels.npy', lab); np.save(OUT/'split.npy', split)
    np.save(OUT/'category.npy', cls)
    (OUT/'label_names.json').write_text(json.dumps(preds)); (OUT/'classes.json').write_text(json.dumps(classes))
    prev = lab[split == 1].mean(0)
    cand = [int(i) for i in np.flatnonzero((prev >= .04) & (prev <= .96))]
    (OUT/'candidates.json').write_text(json.dumps(cand))
    print(imgs.shape, 'train', int(split.sum()), 'candidates', len(cand))
    for i in cand:
        print(f'{preds[i]:16s} {prev[i]:.3f}')
