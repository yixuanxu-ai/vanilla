"""Finding objects in pictures: model.infer()."""

import json
import os
import random
import time

from . import _draw, device as devices, images, metrics
from .data import Dataset, Split
from .errors import ConfigError, DataError

VIDEO = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".gif")


class Result:
    """The objects in one picture. Boxes are (x1, y1, x2, y2) in pixels of the original."""

    def __init__(self, source, width, height, rows, classes):
        self.source, self.width, self.height = source, width, height
        self.boxes = [r[:4] for r in rows]
        self.scores = [r[4] for r in rows]
        self.classes = [int(r[5]) for r in rows]
        self.labels = [classes[c] for c in self.classes]

    def __len__(self):
        return len(self.boxes)

    def __repr__(self):
        found = {}
        for l in self.labels:
            found[l] = found.get(l, 0) + 1
        return f"<{self.source}: {', '.join(f'{n} {l}' for l, n in found.items()) or 'nothing'}>"

    def to_dict(self):
        return {"source": self.source, "width": self.width, "height": self.height,
                "objects": [{"class": l, "score": round(s, 4), "box": [round(v, 2) for v in b]} for l, s, b in zip(self.labels, self.scores, self.boxes)]}


class Run(list):
    """One Result per picture, in order. `.speed` is in milliseconds per picture."""

    speed, output = None, None

    def __repr__(self):
        s = self.speed
        return f"<{len(self)} picture{'s' * (len(self) != 1)}, {sum(map(len, self))} objects, {s['preprocess']:.1f} / {s['inference']:.1f} / {s['postprocess']:.1f} ms (pre / model / post)>"


def _sources(source, limit):
    """[(name, loader)]"""
    if isinstance(source, Dataset):
        source = source.test if len(source.test) else source.all
    if isinstance(source, Split):
        paths = [p for p, _ in source._items]
        if limit is not None and limit < len(paths):
            paths = random.Random(0).sample(paths, limit)
        return [(p, p) for p in paths]
    if isinstance(source, (str, os.PathLike)):
        p = os.fspath(source)
        if p.lower().split(":")[0] in ("webcam", "camera") and not os.path.exists(p):
            raise ConfigError("the webcam is not in this release.", "vanilla has no camera capture yet.", "save frames as pictures and pass their folder: model.infer('frames/')")
        if p.lower().endswith(VIDEO):
            raise ConfigError(f"{p!r} is a video, and this release reads pictures only.", "vanilla has no video decoder yet.",
                              f"extract the frames first (ffmpeg -i {os.path.basename(p)} frames/%05d.jpg), then model.infer('frames/')")
        if os.path.isdir(p):
            names = sorted(f for f in os.listdir(p) if f.lower().endswith(images.SUFFIXES))
            if not names and os.path.isdir(os.path.join(p, "images")):
                p = os.path.join(p, "images")
                names = sorted(f for f in os.listdir(p) if f.lower().endswith(images.SUFFIXES))
            if not names:
                raise DataError(f"{p!r} has no pictures.", "it must hold .png, .jpg or .jpeg files.")
            return [(os.path.join(p, f), os.path.join(p, f)) for f in names]
        if not os.path.exists(p):
            raise DataError(f"there is no picture {p!r}.", f"looked in {os.getcwd()}.", "check the path.")
        return [(p, p)]
    if isinstance(source, (list, tuple)) and source and not isinstance(source[0], (int, float)):
        return [x for s in source for x in _sources(s, None)]
    return [("array", images.from_array(source))]


def run(model, source, output, conf, iou, max_det, limit, batch_size, device):
    devices.resolve(device)
    head = model._need_head("detect")
    if model.class_names is None:
        raise ConfigError(f"{model.name} has no classes yet.", "they are counted from the data when it is trained.", "train it, or give nn.DetectionHead classes=")
    for n, v in (("conf", conf), ("iou", iou)):
        if not isinstance(v, (int, float)) or not 0 <= v <= 1:
            raise ConfigError(f"{n} is {v!r}.", "it must be a number from 0 to 1.")
    for n, v in (("maxDet", max_det), ("batchSize", batch_size), ("limit", limit)):
        if (v is not None or n != "limit") and (not isinstance(v, int) or isinstance(v, bool) or v < 1):
            raise ConfigError(f"{n} is {v!r}.", "it must be a positive whole number.")
    todo = _sources(source, limit)[:limit]
    h, w = model.input[1:]
    result, t = Run(), [0.0, 0.0, 0.0]
    used = set()
    if output is not None:
        output = os.fspath(output)
        for d in ("original", "annotated"):
            os.makedirs(os.path.join(output, d), exist_ok=True)
    model._outputs(images.batch([images.Image(bytes(w * h * 3), w, h).letterbox(w, h)[0]], w, h))      # build the plan outside the timing
    for at in range(0, len(todo), batch_size):
        names, ims, boxed, t0 = [], [], [], time.perf_counter()
        for name, what in todo[at:at + batch_size]:
            im = images.read(what) if isinstance(what, str) else what
            names.append(name)
            ims.append(im)
            boxed.append(im.letterbox(w, h))
        x = images.batch([b[0] for b in boxed], w, h)
        t1 = time.perf_counter()
        outs = model._outputs(x)
        t2 = time.perf_counter()
        for name, im, (_, s, left, top), rows in zip(names, ims, boxed, metrics.decode(outs, head.strides, conf, iou, max_det)):
            fit = lambda v, o, m: min(max((v - o) / s, 0.0), float(m))
            rows = [(fit(a, left, im.width), fit(b, top, im.height), fit(c, left, im.width), fit(d, top, im.height), sc, k) for a, b, c, d, sc, k in rows]
            result.append(Result(name, im.width, im.height, [r for r in rows if r[2] > r[0] and r[3] > r[1]], model.class_names))
        t3 = time.perf_counter()
        for i, d in enumerate((t1 - t0, t2 - t1, t3 - t2)):
            t[i] += d
        if output is not None:
            for im, r in zip(ims, result[at:]):
                f = os.path.basename(r.source) if r.source != "array" else "array.png"
                stem, ext = os.path.splitext(f)
                k = 1
                while f in used:
                    k += 1
                    f = f"{stem}-{k}{ext}"
                used.add(f)
                if os.path.isfile(r.source):
                    with open(r.source, "rb") as a, open(os.path.join(output, "original", f), "wb") as b:
                        b.write(a.read())
                else:
                    im.save(os.path.join(output, "original", f))
                _draw.annotate(im, r).save(os.path.join(output, "annotated", f))
    n = len(todo)
    result.speed = {k: 1000 * v / n for k, v in zip(("preprocess", "inference", "postprocess"), t)}
    if output is not None:
        result.output = output
        with open(os.path.join(output, "predictions.json"), "w", encoding="utf-8") as f:
            json.dump({"model": model.name, "version": model.version, "conf": conf, "iou": iou, "pictures": [r.to_dict() for r in result]}, f, indent=1)
    return result
