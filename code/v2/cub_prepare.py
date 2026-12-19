"""Reconstruct the CUB species labels and produce a documented square crop.

The original image conversion script is unavailable. Verify the preparation with
check_labels.py and expect small differences in probe features from cropping.
"""
from pathlib import Path
import numpy as np
from PIL import Image
from layout import ROOT

SRC = ROOT / 'raw' / 'cub'
OUT = ROOT / 'data' / 'cub'


def main():
    raw = next(SRC.rglob('image_class_labels.txt')).parent
    ids, species = np.loadtxt(raw / 'image_class_labels.txt', dtype=int).T
    if not np.array_equal(ids, np.arange(1, len(ids) + 1)):
        raise ValueError('Unordered image IDs')
    cls = np.loadtxt(raw / 'attributes' / 'class_attribute_labels_continuous.txt')
    species -= 1
    labels = (cls[species] >= 50).astype(np.int8)
    split = np.loadtxt(raw / 'train_test_split.txt', dtype=int)[:, 1].astype(np.int8)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT/'labels.npy', labels)
    np.save(OUT/'split.npy', split)
    (OUT/'attributes.txt').write_bytes(next(SRC.rglob('attributes.txt')).read_bytes())
    names = {int(i): p for i, p in (line.split() for line in (raw / 'images.txt').read_text().splitlines())}
    boxes = np.loadtxt(raw / 'bounding_boxes.txt')
    with_images = np.lib.format.open_memmap(OUT / 'images224.npy', mode='w+', dtype='uint8',
                                            shape=(len(ids), 224, 224, 3))
    for i, (idx, x, y, w, h) in enumerate(boxes):
        if int(idx) != ids[i]:
            raise ValueError('Unordered bounding boxes')
        with Image.open(raw / 'images' / names[int(idx)]) as src:
            side = int(round(max(w, h)))
            left, top = int(round(x + w/2 - side/2)), int(round(y + h/2 - side/2))
            crop = src.convert('RGB').crop((left, top, left+side, top+side))
            with_images[i] = np.asarray(crop.resize((224, 224), Image.BICUBIC))
    with_images.flush()


if __name__ == '__main__':
    main()
