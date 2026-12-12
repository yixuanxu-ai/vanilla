"""Datasets: a folder of images and a folder of annotations, or a built-in `vn:` set."""

import os
import random

from .. import images
from ..errors import ConfigError, DataError, suggest
from . import annotations, builtin

__all__ = ["load", "datasets", "fetch", "Dataset", "Split"]


class Split:
    """Part of a dataset. `split[i]` reads one sample; `len(split)` counts them."""

    def __init__(self, owner, name):
        self._owner, self.name = owner, name

    @property
    def classes(self):
        return self._owner.classes

    @property
    def _items(self):
        """[(image path, [(class index, x1, y1, x2, y2) in pixels])]"""
        return self._owner._part(self.name)

    def __len__(self):
        return self._owner._count(self.name)

    def __getitem__(self, i):
        path, boxes = self._items[i]
        im = images.read(path)
        w, h = im.width, im.height
        return {"image": im, "boxes": [(c, x1 / w, y1 / h, x2 / w, y2 / h) for c, x1, y1, x2, y2 in boxes], "source": path,
                "labels": [self.classes[b[0]] for b in boxes]}

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def __repr__(self):
        return f"<vanilla.data {self._owner.name} {self.name}: {len(self)} images>"


class Dataset:
    """`.train`, `.val`, `.test`, `.all` and `.classes`. Built-in sets are fetched on first use."""

    def __init__(self, name, path, split=None, seed=0, info=None):
        self.name, self._path, self._info, self._seed = name, path, info, seed
        self._ratio, self._parts, self._classes = split, None, None
        for n in ("train", "val", "test", "all"):
            setattr(self, n, Split(self, n))
        if info is None:
            self._scan()

    @property
    def classes(self):
        if self._classes is None and self._info["classes"]:
            return list(self._info["classes"])
        self._scan()
        return list(self._classes)

    def __len__(self):
        return len(self.all)

    def _part(self, name):
        self._scan()
        return self._parts[name]

    def _count(self, name):
        if self._parts is None and self._info:
            n = self._info["images"]
            return n if name == "all" else len(self._cut(range(n))[name])
        return len(self._part(name))

    def _cut(self, items):
        items = list(items)
        random.Random(f"split/{self._seed}").shuffle(items)
        a, b, c = self._ratio or (0.7, 0.2, 0.1)
        n, total = len(items), a + b + c
        i, j = int(n * a / total + 1e-9), int(n * (a + b) / total + 1e-9)
        return {"train": items[:i], "val": items[i:j], "test": items[j:]}

    def _scan(self):
        if self._parts is not None:
            return
        root = self._path if self._info is None else builtin.fetch(self._info["name"])
        folder = {k: os.path.join(root, k) for k in ("images", "annotations")}
        for k, p in folder.items():
            if not os.path.isdir(p):
                raise DataError(f"{root!r} has no {k}/ folder.", "a dataset is images/ and annotations/ with the same file names.", f"create {p}")
        ims, anns = {}, {}
        for f in sorted(os.listdir(folder["images"])):
            stem, ext = os.path.splitext(f)
            if ext.lower() in images.SUFFIXES:
                if stem in ims:
                    raise DataError(f"{ims[stem]} and {f} have the same name.", "one annotation cannot belong to two images.", "rename one of them.")
                ims[stem] = f
        for f in sorted(os.listdir(folder["annotations"])):
            stem, ext = os.path.splitext(f)
            if ext.lower() in (".yml", ".yaml"):
                anns[stem] = f
        if not ims:
            raise DataError(f"{folder['images']!r} has no images.", "it must hold .png, .jpg or .jpeg files.")
        lone = sorted(set(ims) - set(anns))
        if lone:
            raise DataError(f"{ims[lone[0]]} has no annotation" + (f" (and {len(lone) - 1} more)." if len(lone) > 1 else "."),
                            "every image needs annotations/<name>.yml.", f"create {os.path.join(folder['annotations'], lone[0] + '.yml')}; with nothing in the picture: objects: []")
        lone = sorted(set(anns) - set(ims))
        if lone:
            raise DataError(f"{anns[lone[0]]} has no image" + (f" (and {len(lone) - 1} more)." if len(lone) > 1 else "."), None,
                            f"add the image to {folder['images']} or delete the annotation.")
        raw = {s: annotations.read(os.path.join(folder["annotations"], anns[s])) for s in ims}
        found = sorted({o[0] for v in raw.values() for o in v})
        classes = self._info["classes"] if self._info and self._info["classes"] else found
        if not classes:
            raise DataError(f"{root!r} has no objects at all.", "classes are discovered from the annotations.", "annotate at least one object.")
        index = {c: i for i, c in enumerate(classes)}
        item = {s: (os.path.join(folder["images"], f), [(index[o[0]], *o[1:]) for o in raw[s]]) for s, f in ims.items()}
        parts = self._cut([item[s] for s in sorted(item)])
        parts["all"] = [item[s] for s in sorted(item)]
        self._classes, self._parts = list(classes), parts

    def __repr__(self):
        n = {k: self._count(k) for k in ("all", "train", "val", "test")}
        return (f"<vanilla.data {self.name} task=detect samples={n['all']} (train {n['train']}, val {n['val']}, test {n['test']})"
                f" classes={len(self.classes)}>")


def load(path, split=None, seed=0):
    """A dataset from a folder, or a built-in one by name ("vn:pennfudan").

    split: shares of train, val and test, default (0.7, 0.2, 0.1); seed: which shuffle.
    """
    path = os.fspath(path)
    if split is not None:
        if not isinstance(split, (tuple, list)) or len(split) != 3 or any(not isinstance(v, (int, float)) or v < 0 for v in split) or not sum(split) > 0:
            raise ConfigError(f"split is {split!r}.", "it is three shares: train, val, test.", "split=(0.8, 0.1, 0.1)")
    if path.startswith("vn:"):
        return Dataset(path, None, split, seed, builtin.info(path[3:]))
    if not os.path.isdir(path):
        near = suggest(path, builtin.SETS)
        raise DataError(f"there is no dataset folder {path!r}.", f"looked in {os.getcwd()}.", f"did you mean 'vn:{near}'?" if near else "check the path.")
    return Dataset(path, path, split, seed)


def datasets():
    """Print the built-in datasets; returns them as a list of dicts."""
    rows = [dict(name=f"vn:{n}", images=s["images"], classes=len(s["classes"]), download=s["download"], licence=s["licence"], here=builtin.here(n))
            for n, s in builtin.SETS.items()]
    print(f"{'name':<14}{'images':>7}{'classes':>9}  {'download':<10}{'here':<6}licence")
    for r in rows:
        print(f"{r['name']:<14}{r['images']:>7}{r['classes']:>9}  {r['download']:<10}{'yes' if r['here'] else '-':<6}{r['licence']}")
    return rows


def fetch(name):
    """Download a built-in dataset now; returns its folder."""
    return builtin.fetch(builtin.info(name[3:] if name.startswith("vn:") else name)["name"])
