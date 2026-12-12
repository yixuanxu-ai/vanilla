"""The built-in datasets: fetched from their official source, checked, laid out once."""

import hashlib
import json
import os
import random
import re
import shutil
import time
import urllib.error
import urllib.request
import zipfile

from .. import _ui
from ..errors import ConfigError, DataError, suggest
from . import annotations

COCO = """person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,
elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,
surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,
potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,
teddy bear,hair drier,toothbrush""".replace("\n", "").split(",")

SETS = {
    "shapes": dict(images=300, classes=["circle", "square", "triangle"], download="generated", licence="none needed", files=[]),
    "pennfudan": dict(images=170, classes=["person"], download="51 MB", licence="research; cite Penn-Fudan", files=[
        ("https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip", "9095a9613c95586f1c7f2a327d454833d16e0f5e17e5f83d35027ffd315b48e2")]),
    "coco128": dict(images=128, classes=sorted(COCO), download="7 MB", licence="CC BY 4.0 annotations; Flickr photos", files=[
        ("https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip", "61e5e3028863d8ffc3b81d6a514603954889f0edd5e4b44c4ce60b2da99aeb8e")]),
}


def info(name):
    if name not in SETS:
        s = suggest(name, SETS)
        raise ConfigError(f"there is no built-in dataset 'vn:{name}'.", f"there are {', '.join('vn:' + n for n in SETS)}.",
                          f"did you mean 'vn:{s}'?" if s else "or load your own folder: vanilla.data.load('path/')")
    return {"name": name, **SETS[name]}


def home():
    cache = os.environ.get("VANILLA_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "vanilla")
    return os.environ.get("VANILLA_DATASETS") or os.path.join(cache, "datasets")


def here(name):
    return os.path.exists(os.path.join(home(), name, "dataset.json"))


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _download(url, want, folder):
    """Download with resuming; the file only counts once its SHA-256 matches."""
    name = url.rsplit("/", 1)[1]
    path = os.path.join(folder, name)
    if os.path.exists(path) and _sha(path) == want:
        return path
    part = path + ".part"
    bar, last = None, None
    for attempt in range(5):
        at = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(url, headers={"User-Agent": "pyvanilla", **({"Range": f"bytes={at}-"} if at else {})})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if at and r.status != 206:
                    at = 0
                total = at + int(r.headers.get("Content-Length") or 0)
                bar = bar or _ui.Bar(f"fetching {name}", max(total >> 20, 1), at >> 20)
                with open(part, "ab" if at else "wb") as f:
                    for b in iter(lambda: r.read(1 << 18), b""):
                        f.write(b)
                        at += len(b)
                        bar.n = at >> 20
                        bar.update("MB", 0)
            if total and at < total:
                raise OSError("the connection closed early")
            break
        except urllib.error.HTTPError as e:
            if e.code == 416:            # everything was already there
                break
            last = e
        except OSError as e:
            last = e
        time.sleep(2 ** attempt)
    else:
        raise DataError(f"{url} could not be downloaded.", str(last), "check the connection and run again: it continues where it stopped.")
    if bar:
        bar.close("MB")
    got = _sha(part)
    if got != want:
        os.unlink(part)
        raise DataError(f"{name} is not the expected file.", f"its SHA-256 is {got}, not {want}.", "run again; if it keeps happening, the source has changed: please report it.")
    os.replace(part, path)
    return path


class _Out:
    """The folder being built: images/ and annotations/."""

    def __init__(self, root):
        self.root, self.n = root, 0
        for k in ("images", "annotations"):
            os.makedirs(os.path.join(root, k))

    def add(self, stem, suffix, raw, objects):
        with open(os.path.join(self.root, "images", stem + suffix), "wb") as f:
            f.write(raw)
        with open(os.path.join(self.root, "annotations", stem + ".yml"), "w", encoding="utf-8") as f:
            f.write(annotations.dump(objects))
        self.n += 1


def _pennfudan(files, out):
    with zipfile.ZipFile(files[0]) as z:
        for n in sorted(z.namelist()):
            if "/Annotation/" in n and n.endswith(".txt"):
                stem = os.path.basename(n)[:-4]
                text = z.read(n).decode("latin-1")
                boxes = re.findall(r"\(Xmin, Ymin\) - \(Xmax, Ymax\) : \((\d+), (\d+)\) - \((\d+), (\d+)\)", text)
                out.add(stem, ".png", z.read(f"PennFudanPed/PNGImages/{stem}.png"), [("person", *map(int, b)) for b in boxes])


def _coco128(files, out):
    from ..images import decode
    with zipfile.ZipFile(files[0]) as z:
        names = set(z.namelist())
        for n in sorted(names):
            if "/images/" in n and n.endswith(".jpg"):
                stem, raw = os.path.basename(n)[:-4], z.read(n)
                im, objects = decode(raw, n), []
                label = n.replace("/images/", "/labels/")[:-4] + ".txt"
                for line in z.read(label).decode().splitlines() if label in names else ():
                    c, x, y, w, h = line.split()
                    x, y, w, h = float(x) * im.width, float(y) * im.height, float(w) * im.width, float(h) * im.height
                    objects.append((COCO[int(c)], max(x - w / 2, 0), max(y - h / 2, 0), min(x + w / 2, im.width), min(y + h / 2, im.height)))
                out.add(stem, ".jpg", raw, [o for o in objects if o[3] - o[1] > 0.02 and o[4] - o[2] > 0.02])


def _shapes(files, out):
    """Circles, squares and triangles on a noisy gradient, 128x128."""
    from ..images import Image
    import tempfile
    n = 128
    for k in range(SETS["shapes"]["images"]):
        r = random.Random(f"shapes/{k}")
        a, b = ([r.randrange(40, 216) for _ in range(3)] for _ in range(2))
        noise = r.randbytes(n * n) if hasattr(r, "randbytes") else bytes(r.getrandbits(8) for _ in range(n * n))
        px = bytearray(n * n * 3)
        for y in range(n):
            for x in range(n):
                t, j = (x + y) / (2 * n), noise[y * n + x] // 12 - 10
                i = (y * n + x) * 3
                for c in range(3):
                    px[i + c] = min(max(int(a[c] + (b[c] - a[c]) * t) + j, 0), 255)
        objects = []
        for _ in range(r.randrange(1, 5)):
            s = r.randrange(16, 49)
            x0, y0 = r.randrange(0, n - s), r.randrange(0, n - s)
            if any(x0 < o[3] and o[1] < x0 + s and y0 < o[4] and o[2] < y0 + s for o in objects):
                continue
            kind = r.choice(SETS["shapes"]["classes"])
            while True:
                col = [r.randrange(256) for _ in range(3)]
                if sum(abs(c - (p + q) / 2) for c, p, q in zip(col, a, b)) > 150:
                    break
            for y in range(s):
                if kind == "square":
                    p, q = 0, s
                elif kind == "circle":
                    half = ((s / 2) ** 2 - (y + 0.5 - s / 2) ** 2) ** 0.5
                    p, q = round(s / 2 - half), round(s / 2 + half)
                else:
                    half = (y + 1) / 2
                    p, q = round(s / 2 - half), round(s / 2 + half)
                i = ((y0 + y) * n + x0 + p) * 3
                px[i:i + (q - p) * 3] = bytes(col) * (q - p)
            objects.append((kind, x0, y0, x0 + s, y0 + s))
        stem = f"{k:04d}"
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "i.png")
            Image(px, n, n).save(f)
            with open(f, "rb") as g:
                out.add(stem, ".png", g.read(), objects)


def fetch(name):
    """The dataset's folder, downloading and converting it the first time."""
    s, root = info(name), os.path.join(home(), name)
    if here(name):
        return root
    os.makedirs(home(), exist_ok=True)
    downloads, tmp = os.path.join(home(), ".downloads"), f"{root}.{os.getpid()}.part"
    os.makedirs(downloads, exist_ok=True)
    files = [_download(u, h, downloads) for u, h in s["files"]]
    print(f"{'data':<8}preparing vn:{name} in {root}", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        out = _Out(tmp)
        {"shapes": _shapes, "pennfudan": _pennfudan, "coco128": _coco128}[name](files, out)
        if out.n != s["images"]:
            raise DataError(f"vn:{name} gave {out.n} images instead of {s['images']}.", None, "please report this.")
        with open(os.path.join(tmp, "dataset.json"), "w") as f:
            json.dump({"name": name, "images": out.n}, f)
        if os.path.isdir(root):              # a folder without its marker is an unfinished one of ours
            shutil.rmtree(root)
        os.replace(tmp, root)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    for f in files:
        os.unlink(f)
    return root
