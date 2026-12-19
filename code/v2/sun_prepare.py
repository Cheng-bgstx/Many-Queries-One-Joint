"""Prepare the SUN Attribute domain: category labels aggregated from individual image labels, a seeded 80/20
split by image (SUN Attribute has no official split), 224x224 centre crops, and probe candidates (train prevalence >= 4%).
Images are read from raw/sun (extracted archive) and packed into data/sun/images224.npy.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from layout import ROOT as WORKSPACE
import scipy.io as sio
from PIL import Image

SRC = (WORKSPACE / 'raw/sun'); OUT = (WORKSPACE / 'data/sun')
names = [x[0][0] for x in sio.loadmat(SRC/'SUNAttributeDB/attributes.mat')['attributes']]
paths = [x[0][0] for x in sio.loadmat(SRC/'SUNAttributeDB/images.mat')['images']]
lab = (sio.loadmat(SRC/'SUNAttributeDB/attributeLabels_continuous.mat')['labels_cv'] >= .66).astype(np.int8)


def find_root():
    for p in SRC.rglob(Path(paths[0]).name):
        return Path(str(p)[:-len(paths[0])])


ROOT = find_root()


def load(i):
    im = Image.open(ROOT/paths[i]).convert('RGB'); w, h = im.size; s = min(w, h)
    return np.asarray(im.crop(((w-s)//2, (h-s)//2, (w-s)//2+s, (h-s)//2+s)).resize((224, 224), Image.BICUBIC))


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True, parents=True)
    print('root', ROOT, flush=True)
    with ProcessPoolExecutor(4) as ex:
        imgs = np.stack(list(ex.map(load, range(len(paths)), chunksize=64)))
    split = (np.random.default_rng(0).random(len(paths)) < .8).astype(np.int8)
    # The final protocol uses one attribute vector per scene category. Compute
    # this shared metadata before splitting, over all 20 images of the category.
    _, categories = np.unique([str(Path(p).parent) for p in paths], return_inverse=True)
    lab = (np.stack([lab[categories == c].mean(0) for c in np.unique(categories)])[categories] >= .5).astype(np.int8)
    np.save(OUT/'images224.npy', imgs); np.save(OUT/'labels.npy', lab); np.save(OUT/'split.npy', split)
    (OUT/'label_names.json').write_text(json.dumps(names))
    prev = lab[split == 1].mean(0)
    cand = [int(i) for i in np.flatnonzero((prev >= .04) & (prev <= .96))]
    (OUT/'candidates.json').write_text(json.dumps(cand))
    print(imgs.shape, 'train', int(split.sum()), 'candidates', len(cand))
    for i in cand:
        print(f'{names[i]:32s} {prev[i]:.3f}')
