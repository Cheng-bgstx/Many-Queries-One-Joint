"""All 40 CelebA attributes in the row order of data/celeba64 (checked against its 8 stored columns).
-> data/celeba64/attrs40.npy (int64 0/1, [202599,40]), data/celeba64/attrs40_names.json"""
import json
from pathlib import Path
import numpy as np
from layout import ROOT as WORKSPACE

D = (WORKSPACE / 'data')
lines = (D/'celeba_dl/celeba/list_attr_celeba.txt').read_text().split('\n')
names = lines[1].split()
rows = [l.split() for l in lines[2:] if l.strip()]
a = (np.array([[int(v) for v in r[1:]] for r in rows]) > 0).astype(np.int64)
old, man = np.load(D/'celeba64/attrs.npy'), json.load(open(D/'celeba64/manifest.json'))
assert (a[:, [names.index(n) for n in man['attributes']]] == old).all()
np.save(D/'celeba64/attrs40.npy', a); (D/'celeba64/attrs40_names.json').write_text(json.dumps(names))
print(a.shape, a.mean(0).round(3).tolist())
