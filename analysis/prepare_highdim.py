"""Rebuild image-level annotations for highdim.py without reading any images.

From the code/ directory, pass local paths to the original annotations.
    python ../analysis/prepare_highdim.py --celeba CELEBA --sun SUNAttributeDB \
        --cub CUB_200_2011 --output NEW_ROOT
Use --check-only instead of --output to compare all source-derived matrices
with the experiment without writing. No downloads or model fitting occur.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile

import numpy as np
from scipy.io import loadmat

from channel import save


# Compare values in a canonical byte order, independent of NPZ metadata,
# native integer width and formatting of source text or MATLAB containers.
# Matrices are binary uint8, vectors are zero-based little-endian int64.
REFERENCE = {
    "celeba64/attrs40": ((202599, 40), "46550438933158b83de8d5de798219d0defea9f4da0257c261278117e7e77d15"),
    "celeba64/train": ((162770,), "cef6e5ee3217a79a8a8a0a9cf092efa68297d940fb688a1db79ed814a97f8163"),
    "celeba64/validation": ((19867,), "429d54a4e07d22a4958f823e99bedf12e924ea87a0ec556e666a3e08954c3fbc"),
    "celeba64/test": ((19962,), "7f053fa73de2c1b6538bf2958ed7544133c993914cbd22dbf664309e27f32cee"),
    "sun/labels_image": ((14340, 102), "b1bc77e077a1aae456ee2116162f009d9ca8ba795e6dfff480d1d1c2968ee6e6"),
    "sun/category": ((14340,), "d338c1da84d0e5baf67a9bb4176e7cc2b46d7b3d7c329b269272438bd0ab3a92"),
    "cub/attrs312": ((11788, 312), "8b58fbeeb82e718df48c596ff71530a050c5ffe5eae0d17b4a7c8355328c8697"),
    "cub/species": ((11788,), "a00282236f477fccbdc5feaf05bf8cab8cb95b435f5ead65d1b8860b02ea79c7"),
}
SPLITS = ("train", "validation", "test")


def check(key, x):
    shape, expected = REFERENCE[key]
    if x.shape != shape or x.dtype.kind not in "biu":
        raise ValueError(f"{key} expected integer array of shape {shape}, got {x.shape} {x.dtype}")
    if x.ndim == 2 and not np.isin(x, (0, 1)).all():
        raise ValueError(f"{key} expected binary annotations")
    digest = sha256(x.astype("u1" if x.ndim == 2 else "<i8", copy=False).tobytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"{key} differs from reported study. SHA-256 {digest}, expected {expected}")
    print(f"{key} {shape} matches")


def celeba(folder, names):
    """Align both text files by the original six-digit image identifier."""
    n = 202599
    attrs = folder / "list_attr_celeba.txt"
    with attrs.open() as f:
        if int(f.readline()) != n or f.readline().split() != names:
            raise ValueError("Unexpected CelebA count or attribute order")
    partition = folder / "list_eval_partition.txt"
    ids = np.array([f"{i:06d}.jpg" for i in range(1, n+1)])
    for file, skip in ((attrs, 2), (partition, 0)):
        actual = np.loadtxt(file, dtype=str, usecols=0, skiprows=skip)
        if not np.array_equal(actual, ids):
            raise ValueError(f"{file} must contain 000001.jpg through 202599.jpg in order")
    x = np.loadtxt(attrs, dtype=np.int32, skiprows=2, usecols=range(1, 41))
    split = np.loadtxt(partition, dtype=np.int32, usecols=1)
    if not np.isin(x, (-1, 1)).all() or not np.isin(split, (0, 1, 2)).all():
        raise ValueError("Unexpected CelebA attribute or partition values")
    arrays = {"celeba64/attrs40": (x == 1).astype(np.int64)}
    arrays.update({f"celeba64/{k}": np.flatnonzero(split == i) for i, k in enumerate(SPLITS)})
    return arrays


def sun(source):
    """Read only the two specified MATLAB members, preserving images.mat order."""
    def read(file, key):
        if source.is_dir():
            return loadmat(source / file, squeeze_me=True)[key]
        with tarfile.open(source, "r:gz") as archive:
            member = archive.getmember("SUNAttributeDB/" + file)
            if not member.isfile():
                raise ValueError(f"Expected a regular file for {file}")
            return loadmat(BytesIO(archive.extractfile(member).read()), squeeze_me=True)[key]

    images = read("images.mat", "images")
    scores = read("attributeLabels_continuous.mat", "labels_cv")
    if images.shape != (14340,) or len(set(images)) != len(images):
        raise ValueError("Unexpected or duplicate SUN image identifiers")
    if not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1:
        raise ValueError("Invalid SUN score")
    paths = [path.rsplit("/", 1)[0] for path in images]
    category = np.unique(paths, return_inverse=True)[1]
    return {"sun/labels_image": (scores >= .66).astype(np.int8), "sun/category": category}


def cub(folder):
    """Use explicit image and attribute IDs and check coverage of every cell."""
    n, k = REFERENCE["cub/attrs312"][0]
    image, species = np.loadtxt(folder / "image_class_labels.txt", dtype=np.int64).T
    if not np.array_equal(np.sort(image), np.arange(1, n+1)):
        raise ValueError("Missing or duplicate CUB species labels")
    species = species[np.argsort(image)] - 1
    # Use only the first three fields. The trailing certainty and response
    # time fields play no role, even if their whitespace varies.
    src = folder / "attributes/image_attribute_labels.txt"
    i, j, value = np.loadtxt(src, usecols=(0, 1, 2), dtype=np.int32).T
    if (len(i) != n*k or i.min() != 1 or i.max() != n or j.min() != 1
            or j.max() != k or not np.isin(value, (0, 1)).all()):
        raise ValueError("Unexpected CUB image or attribute IDs, row count or is_present bit")
    x = np.full((n, k), -1, dtype=np.int8)
    x[i-1, j-1] = value
    if (x < 0).any():
        raise ValueError("Missing or duplicate CUB image and attribute pairs")
    return {"cub/attrs312": x, "cub/species": species}


def write(root, names, arrays):
    # Only create a fresh benchmark root. Each individual file is fsynced
    # and read back before replacement, as in the analysis scripts.
    root.mkdir(parents=True, exist_ok=False)
    data = root / "data"
    for domain in ("celeba64", "cub", "sun"):
        (data / domain).mkdir(parents=True)
    save(data / "celeba64/attrs40_names.json", json.dumps(names).encode())
    splits = {key: arrays[f"celeba64/{key}"] for key in SPLITS}
    buf = BytesIO()
    np.savez(buf, **splits)
    save(data / "celeba64/splits.npz", buf.getvalue())
    for key, x in arrays.items():
        if key.split("/")[1] in SPLITS:
            continue
        buf = BytesIO()
        np.save(buf, x, allow_pickle=False)
        save(data / (key + ".npy"), buf.getvalue())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=Path(__file__).resolve().parents[1] / "code/protocol")
    parser.add_argument("--celeba", type=Path, required=True, help="Folder with the two CelebA text files")
    parser.add_argument("--sun", type=Path, required=True, help="SUNAttributeDB directory or SUNAttributeDB.tar.gz")
    parser.add_argument("--cub", type=Path, required=True, help="CUB_200_2011 directory")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path, help="Fresh input root for highdim.py --extract")
    action.add_argument("--check-only", action="store_true", help="Verify source-derived arrays without writing")
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("--output must name a new directory")
    names = json.loads((args.protocol / "celeba/attrs40_names.json").read_text())
    arrays = celeba(args.celeba, names) | sun(args.sun) | cub(args.cub)
    for key in REFERENCE:
        check(key, arrays[key])
    if args.output:
        write(args.output, names, arrays)
        print(f"Prepared {args.output / 'data'}")


if __name__ == "__main__":
    main()
