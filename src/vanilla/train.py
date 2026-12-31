"""Training: the loop, the recipe around it, checkpoints and exact resuming."""

import concurrent.futures as futures
import contextlib
import ctypes as C
import hashlib
import json
import math
import os
import random
import re
import signal
import threading
import time

from . import _native as N
from . import _ui, device as devices, images, metrics, vnfile as vnl
from .data import Dataset, Split
from .errors import ConfigError, DataError, EngineError, VanillaError, options, suggest
from .tensor import Tensor, full, grad_mode

AUGMENT = {"flip": 0.5, "scale": 0.25, "translate": 0.1, "brightness": 0.2, "contrast": 0.2, "saturation": 0.3}
GB = 1 << 30


# ---------------------------------------------------------------------------
# pictures
# ---------------------------------------------------------------------------

def _prepare(item, w, h):
    """(letterboxed RGB, [(class, x1, y1, x2, y2) in input pixels])"""
    path, boxes = item
    im = images.read(path)
    buf, s, left, top = im.letterbox(w, h)
    out = []
    for c, x1, y1, x2, y2 in boxes:
        b = [min(max(v, 0.0), m) for v, m in ((x1, im.width), (y1, im.height), (x2, im.width), (y2, im.height))]
        if b[2] <= b[0] or b[3] <= b[1]:
            raise DataError(f"{path}: the box {[x1, y1, x2, y2]} is outside the {im.width}x{im.height} picture.", "boxes are x1, y1, x2, y2 in pixels of the original picture.",
                            "correct its annotation.")
        out.append((c, b[0] * s + left, b[1] * s + top, b[2] * s + left, b[3] * s + top))
    return buf, out


class Pictures:
    """Letterboxed pictures of a split, by index: all in memory, or a chunk at a time."""

    def __init__(self, split, size, mode, chunk):
        self.items, (self.h, self.w) = split._items, size
        if not self.items:
            raise DataError(f"{split!r} is empty.", None, "use a bigger dataset or a different split=.")
        self.pool = futures.ThreadPoolExecutor(min(8, os.cpu_count() or 1))
        self.mode, self.chunk, self.all, self.parts = mode, chunk, None, {}

    def _load(self, idx):
        return dict(zip(idx, self.pool.map(lambda i: _prepare(self.items[i], self.w, self.h), idx)))

    def batches(self, order, size, start=0):
        """The order cut into batches, from batch `start` on. Same batches in every mode."""
        groups = [order[i:i + size] for i in range(0, len(order), size)]
        if self.mode == "fast":
            if self.all is None:
                self.all = self._load(range(len(self.items)))
            for g in groups[start:]:
                yield g, [self.all[i] for i in g]
            return
        per = max(1, self.chunk // size)
        chunks = [groups[i:i + per] for i in range(start, len(groups), per)]
        with futures.ThreadPoolExecutor(1) as ahead:            # the next chunk loads while this one trains
            job = lambda c: self._load(sorted({i for g in c for i in g}))
            coming = ahead.submit(job, chunks[0]) if chunks else None
            for k, c in enumerate(chunks):
                have = coming.result()
                coming = ahead.submit(job, chunks[k + 1]) if k + 1 < len(chunks) else None
                for g in c:
                    yield g, [have[i] for i in g]

    def close(self):
        self.pool.shutdown(wait=False)


def _targets(samples, w, h, params=None):
    """Flat rows (image, class, cx, cy, width, height), moved along with the augmentation."""
    t = []
    for i, (_, boxes) in enumerate(samples):
        p = params[i * 7:i * 7 + 7] if params else None
        for c, x1, y1, x2, y2 in boxes:
            if p:
                if p[3]:
                    x1, x2 = w - x2, w - x1
                x1, x2 = ((v - w / 2) * p[0] + w / 2 + p[1] for v in (x1, x2))
                y1, y2 = ((v - h / 2) * p[0] + h / 2 + p[2] for v in (y1, y2))
                area = (x2 - x1) * (y2 - y1)
                x1, x2, y1, y2 = max(x1, 0.0), min(x2, w), max(y1, 0.0), min(y2, h)
                # an object mostly pushed out of the picture is no longer one to find
                if x2 - x1 < 2 or y2 - y1 < 2 or (x2 - x1) * (y2 - y1) < 0.25 * area:
                    continue
            t += (i, c, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
    return t


def _augmentation(aug, rnd, w, h):
    """scale, dx, dy, flip, brightness, contrast, saturation"""
    u = lambda k: rnd.uniform(-aug[k], aug[k])
    flip = rnd.random() < aug["flip"]
    return (1 + u("scale"), u("translate") * w, u("translate") * h, float(flip), u("brightness"), 1 + u("contrast"), 1 + u("saturation"))


def detection_loss(outputs, strides, targets):
    """(loss tensor, [box, objectness, class])"""
    parts = (C.c_double * 3)()
    h = N.lib.vn_detect_loss(N.handles([o._h for o in outputs]), N.floats(strides), len(outputs), N.floats(targets), len(targets) // 6, parts)
    return Tensor._wrap(h), list(parts)


# ---------------------------------------------------------------------------
# weights: optimizer state, averaging, swapping
# ---------------------------------------------------------------------------

def _clone(t):
    """Same values, its own storage once written to."""
    return t.detach()


class Weights:
    """The live weights, their running average and the optimizer's state."""

    def __init__(self, model, optimizer, decay, momentum, qat, frozen_params):
        self.model, self.optimizer, self.momentum, self.qat = model, optimizer, momentum, qat
        self.state = dict(model._state())
        self.names = [n for n, p in model.named_parameters() if n not in frozen_params]
        self.params = [self.state[n] for n in self.names]
        self.decay = [decay if p.decay else 0.0 for p in self.params]
        zero = lambda: [full(p.shape, 0.0) for p in self.params]
        self.m, self.v = zero(), zero() if optimizer == "adamw" else []
        self.avg = {n: _clone(t) for n, t in self.state.items()}
        self.t = 0
        self._ph, self._dh = N.handles([p._h for p in self.params]), N.floats(self.decay)

    def step(self, lr, clip=10.0):
        """One update; False (and nothing changed) when a gradient is not finite."""
        n = len(self.params)
        norm = N.lib.vn_grad_norm(self._ph, n)
        if not math.isfinite(norm):
            return False
        scale = min(1.0, clip / (norm + 1e-6))
        self.t += 1
        m = N.handles([t._h for t in self.m])
        if self.optimizer == "adamw":
            N.check(N.lib.vn_adamw(self._ph, m, N.handles([t._h for t in self.v]), self._dh, n, lr, self.momentum, 0.999, 1e-8, self.t, scale))
        else:
            N.check(N.lib.vn_sgd(self._ph, m, self._dh, n, lr, self.momentum, 1, scale))
        return True

    def average(self, decay):
        a = [(self.avg[n], t) for n, t in self.state.items()]
        N.check(N.lib.vn_ema(N.handles([x._h for x, _ in a]), N.handles([y._h for _, y in a]), len(a), decay))

    def zero_grad(self):
        for p in self.params:
            p.zero_grad()

    @contextlib.contextmanager
    def quantized(self):
        """Forward and backward see rounded weights; updates go to the full-precision ones."""
        if not self.qat:
            yield
            return
        kept = [(p, _clone(p)) for p in self.model.parameters() if p.round_axis is not None]
        for p, _ in kept:
            vnl.round_(p, p.round_axis, self.qat)
        try:
            yield
        finally:
            for p, k in kept:
                p._assign(k)

    @contextlib.contextmanager
    def averaged(self):
        """The model as it is validated and saved: averaged (and rounded) weights."""
        kept = {n: _clone(t) for n, t in self.state.items()}
        self.install(self.avg)
        try:
            yield
        finally:
            for n, t in self.state.items():
                t._assign(kept[n])
            self.model._touched()

    def install(self, values):
        for n, t in self.state.items():
            t._assign(values[n])
            if self.qat and getattr(t, "round_axis", None) is not None:
                vnl.round_(t, t.round_axis, self.qat)
        self.model._touched()

    def tensors(self):
        """Everything needed to continue, beyond the averaged weights in the file itself."""
        # copies: saving swaps the averaged weights into the model while this is still needed
        out = {f"raw/{n}": _clone(t) for n, t in self.state.items()}
        out.update({f"ema/{n}": t for n, t in self.avg.items()})
        out.update({f"m/{n}": t for n, t in zip(self.names, self.m)})
        out.update({f"v/{n}": t for n, t in zip(self.names, self.v)})
        return out

    def restore(self, saved, optimizer_too):
        # the file's tensors are taken over (no copy until one is written)
        for n, t in self.state.items():
            t._take(saved[f"raw/{n}"])
            self.avg[n]._take(saved[f"ema/{n}"])
        if optimizer_too:
            for n, m in zip(self.names, self.m):
                if f"m/{n}" in saved:
                    m._take(saved[f"m/{n}"])
            for n, v in zip(self.names, self.v):
                if f"v/{n}" in saved:
                    v._take(saved[f"v/{n}"])


# ---------------------------------------------------------------------------
# measuring a split
# ---------------------------------------------------------------------------

def measure(model, pictures, batch, loss=True, progress=None):
    """{"loss", "map50", ...} of the model on every picture, unaugmented."""
    strides, w, h = model._head.strides, pictures.w, pictures.h
    ev, total = metrics.Evaluator(len(model.class_names)), 0.0
    for _, samples in pictures.batches(list(range(len(pictures.items))), batch):
        outs = model._outputs(images.batch([s[0] for s in samples], w, h))
        if loss:
            l, _ = detection_loss(outs, strides, _targets(samples, w, h))
            total += l.item() * len(samples)
        for dets, (_, boxes) in zip(metrics.decode(outs, strides, 0.001, 0.6, 300), samples):
            ev.add(dets, boxes)
        if progress:
            progress(len(samples))
    r = ev.result()
    if loss:
        r["loss"] = total / len(pictures.items)
    return r


# ---------------------------------------------------------------------------
# options
# ---------------------------------------------------------------------------

def _choice(name, value, allowed):
    if value not in allowed:
        s = suggest(str(value), [a for a in allowed if isinstance(a, str)])
        raise ConfigError(f"{name} is {value!r}.", f"it is one of {', '.join(map(repr, allowed))}.", f"did you mean {s!r}?" if s else None)


def _number(name, v, low=None, high=None, whole=False):
    ok = isinstance(v, int if whole else (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    if not ok or (low is not None and v < low) or (high is not None and v > high):
        span = f" from {low}" + (f" to {high}" if high is not None else " up") if low is not None else ""
        raise ConfigError(f"{name} is {v!r}.", f"it must be a {'whole ' * whole}number{span}.")
    return v


def _bytes(v):
    m = re.fullmatch(r"\s*([\d.]+)\s*([KMGT]?)B\s*", str(v).upper())
    if not m:
        raise ConfigError(f"chunkSize is {v!r}.", 'it is a number of pictures (2000) or a size ("2GB").')
    return float(m.group(1)) * 1024 ** " KMGT".index(m.group(2) or " ")


def _split(data, what):
    if isinstance(data, Split):
        return data
    raise ConfigError(f"{what} is {type(data).__name__}, not data.", None, f"pass a split: data.{'val' if what == 'validation' else 'train'}, from vanilla.data.load(...)")


def _frozen(model, paths):
    paths = [paths] if isinstance(paths, str) else list(paths or ())
    layers = dict(model.named_layers())
    for p in paths:
        if p not in layers:
            s = suggest(str(p), layers)
            raise ConfigError(f"there is no layer {p!r} to freeze.", "paths are the ones model.summary() prints.", f"did you mean {s!r}?" if s else None)
    return {layers[p] for p in paths}, paths


def _fingerprint(split, batch, seed):
    """Two runs with the same one see the same batches."""
    h = hashlib.sha256(json.dumps([batch, seed, split.classes]).encode())
    for path, boxes in split._items:
        h.update(json.dumps([os.path.basename(path), boxes]).encode())
    return h.hexdigest()[:16]


class _Stop:
    """Ctrl+C or kill: finish the step, save, return. A second Ctrl+C stops at once."""

    def __enter__(self):
        self.asked, self.old = False, {}
        if threading.current_thread() is threading.main_thread():
            for s in (signal.SIGINT, signal.SIGTERM):
                self.old[s] = signal.signal(s, self._ask)
        return self

    def _ask(self, sig, frame):
        if self.asked:
            raise KeyboardInterrupt
        self.asked = True

    def __exit__(self, *_):
        for s, h in self.old.items():
            signal.signal(s, h)


# ---------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------

def _range_test(run, steps):
    """Raise the rate from 1e-5 to 1 over `steps` batches and see where learning starts."""
    w = run.weights
    kept = {n: _clone(t) for n, t in w.state.items()}
    lrs, losses, avg, best = [], [], 0.0, math.inf
    it = run.forever("range")
    bar = _ui.Bar("range test", steps)
    for i in range(steps):
        lr = 1e-5 * (1e5 ** (i / max(steps - 1, 1)))
        loss, _ = run.step(*next(it), lr, seed=("range", i))
        avg = 0.9 * avg + 0.1 * loss if loss is not None else math.inf
        smooth = avg / (1 - 0.9 ** (i + 1))
        if not math.isfinite(smooth) or (i > 10 and smooth > 3 * best):
            break
        lrs.append(lr)
        losses.append(smooth)
        best = min(best, smooth)
        bar.update(f"lr={lr:.1e}, loss={smooth:.3f}")
    it.close()
    if bar.live:
        bar.close()
    for n, t in w.state.items():
        t._assign(kept[n])
    for t in w.m + w.v:
        t._load(bytes(4 * t.size))
    w.t = 0
    if len(losses) < 5:
        return 1e-3, "the range test diverged at once"
    return _pick_rate(lrs, losses, 1e-2 if run.o["optimizer"] == "adamw" else 0.1, steps)


def _pick_rate(lrs, losses, most, steps):
    """(learning rate, how it was found) from the smoothed losses of a range test."""
    test = f"range test 1e-05 -> 1 over {steps} steps"
    few = max(3, len(losses) // 10)
    start, least = sum(losses[:few]) / few, min(losses)          # one batch alone is noise
    low = max(i for i, v in enumerate(losses) if v <= least + 0.02 * max(start - least, 0))
    if least > 0.9 * start:
        # Already trained (or a very short test): nothing drops clearly, so the lowest loss is
        # noise. Take a tenth of the rate at which the loss starts to climb for good.
        climbs = len(lrs) - 1
        while climbs > 0 and losses[climbs - 1] > 1.05 * start:
            climbs -= 1
        return min(max(lrs[climbs] / 10, 1e-4), most), f"{test}: no clear drop, the loss climbs from {lrs[climbs]:.2g}"
    begins = low
    while begins > 0 and losses[begins - 1] < start - 0.1 * (start - least):
        begins -= 1                                              # below the start, and staying there
    lr = min(3 * lrs[begins], lrs[low] / 10, most)
    return max(lr, 1e-5), f"{test}: learning starts at {lrs[begins]:.2g}, lowest loss at {lrs[low]:.2g}"


class Run:
    def __init__(self, model, data, opts):
        self.model, self.o = model, opts
        self.h, self.w = model.input[1:]
        self.strides = model._head.strides
        self.pictures = data
        self.n = len(data.items)
        self.per_epoch = -(-self.n // opts["batch_size"])
        self.aug, self.weights, self.frozen = opts["augment"], None, set()

    def order(self, epoch):
        idx = list(range(self.n))
        random.Random(f"order/{self.o['seed']}/{epoch}").shuffle(idx)
        return idx

    def batches(self, epoch, start=0):
        for idx, samples in self.pictures.batches(self.order(epoch), self.o["batch_size"], start):
            yield epoch, idx, samples

    def forever(self, tag):
        k = 0
        while True:
            yield from self.batches(f"{tag}{k}")
            k += 1

    def step(self, epoch, idx, samples, lr, seed):
        """(loss or None if not finite, parts)"""
        p = None
        if self.aug:
            p = [v for i in idx for v in _augmentation(self.aug, random.Random(f"aug/{self.o['seed']}/{epoch}/{i}"), self.w, self.h)]
        # dropout draws from the engine's generator: tie it to the step, so resuming is exact
        N.lib.vn_seed(int.from_bytes(hashlib.sha256(repr((self.o["seed"], seed)).encode()).digest()[:8], "little"))
        x = images.batch([s[0] for s in samples], self.w, self.h, p)
        t = _targets(samples, self.w, self.h, p)
        w = self.weights
        w.zero_grad()
        self.model._set_training(True, self.frozen)
        try:
            with grad_mode(True), w.quantized():
                y = self.model(x)
                loss, parts = detection_loss(list(y) if isinstance(y, (list, tuple)) else [y], self.strides, t)
                value = loss.item()
                if math.isfinite(value):
                    loss.backward()
            ok = math.isfinite(value) and w.step(lr)
        finally:
            self.model._set_training(False)
            w.zero_grad()
        return (value if ok else None), parts


def _modes(o, train, val, size):
    """(mode, pictures per chunk)"""
    per = size[0] * size[1] * 3
    need = (len(train) + (len(val) if val else 0)) * per
    ram = devices.ram()
    mode = o["mode"]
    _choice("mode", mode, ("auto", "fast", "chunk"))
    c = o["chunk_size"]
    if mode == "auto":
        mode = "chunk" if c != "auto" or (ram and need > ram / 2) else "fast"
    elif mode == "fast" and ram and need > 0.8 * ram:
        raise ConfigError(f'mode="fast" needs {need / GB:.1f} GB for the decoded pictures, this machine has {ram / GB:.1f} GB.', None, 'use mode="chunk".')
    if c == "auto":
        c = max(1, int(min(GB, ram / 8 if ram else GB) // per))
    elif isinstance(c, str):
        c = max(1, int(_bytes(c) // per))
    else:
        _number("chunkSize", c, 1, whole=True)
    return mode, c


def run(model, train, validation, epochs, device, checkpoints, batch_size, learning_rate, optimizer, weight_decay, momentum, warmup, schedule, augment, ema,
        patience, save_every, autosave, on_epoch_end, graph, qat, mode, chunk_size, seed, resume, freeze=(), fine_tuning=False):
    if isinstance(train, Dataset):
        train, validation = train.train, train.val if validation is None else validation
    train = _split(train, "train")
    if isinstance(validation, Dataset):
        validation = validation.val
    validation = _split(validation, "validation") if validation is not None else None
    devices.resolve(device)
    head = model._need_head("train")
    epochs = epochs if epochs is not None else model.epochs
    if epochs is None:
        raise ConfigError("train needs a number of epochs.", None, "model.train(..., epochs=100)")
    _number("epochs", epochs, 1, whole=True)
    _number("batchSize", batch_size, 1, whole=True)
    _choice("optimizer", optimizer, ("adamw", "sgd"))
    _choice("schedule", schedule, ("cosine", "linear", "constant"))
    _number("weightDecay", weight_decay, 0)
    _number("momentum", momentum, 0, 0.9999)
    _number("warmup", warmup, 0)
    if learning_rate != "auto":
        _number("learningRate", learning_rate, 1e-9, 10)
    if patience is not None:
        _number("patience", patience, 1, whole=True)
    qat = vnl.quant_name(qat)
    if augment is True:
        augment = dict(AUGMENT)
    elif isinstance(augment, dict):
        for k, v in augment.items():
            _choice("an augmentation", k, tuple(AUGMENT))
            _number(f"augment[{k!r}]", v, 0, 1 if k == "flip" else 0.9)
        augment = {**AUGMENT, **augment}
    elif augment not in (False, None):
        raise ConfigError(f"augment is {augment!r}.", "it is True, False or a dict.", 'augment={"flip": 0}')
    save_every = max(1, round(epochs / 10)) if save_every == "auto" else save_every
    if save_every is not None:
        _number("saveEvery", save_every, 1, whole=True)
    opts = dict(batch_size=batch_size, learning_rate=learning_rate, optimizer=optimizer, weight_decay=weight_decay, momentum=momentum, warmup=warmup,
                schedule=schedule, augment=augment or None, ema=bool(ema), patience=patience, save_every=save_every, autosave=autosave, qat=qat,
                mode=mode, chunk_size=chunk_size, seed=seed)

    # classes, and what to continue from
    print_ = lambda a, b: print(f"{a:<8}{b}", flush=True)
    train._items                                              # fetches a built-in dataset now
    saved = None if fine_tuning or not resume else model._resume
    changed = model.class_names != train.classes
    last = _last(checkpoints)
    if changed:
        saved = None
    model._see_classes(train.classes)
    if validation is not None and validation.classes != train.classes:
        raise DataError("train and validation have different classes.", f"{train.classes} and {validation.classes}", "use splits of one dataset.")
    if saved is None and not model.history and resume and not fine_tuning and last and os.path.exists(last):
        saved = _unfinished(model, last, epochs)
        if saved:
            print_("resume", f"{last} was interrupted: continuing (resume=False starts over)")
    if fine_tuning or (saved is None and model.history):
        model.history = []
    model._resume = None
    if saved and saved["state"]["finished"] and len(saved["state"]["history"]) >= epochs:
        print_("train", f"already trained for {len(saved['state']['history'])} epochs: pass a larger epochs= to continue")
        model._resume = saved
        return model.history
    if validation is not None and not len(validation):
        validation = None

    frozen, freeze = _frozen(model, freeze)
    frozen_params = {f"{p}.{n}" for p in freeze for n, _ in dict(model.named_layers())[p].named_parameters()}
    for n, p in model.named_parameters():
        p._trainable(n not in frozen_params)
    if all(n in frozen_params for n, _ in model.named_parameters()):
        raise ConfigError("every layer is frozen.", "nothing would be trained.", "freeze fewer layers.")
    mode, chunk = _modes(opts, train, validation, model.input[1:])
    tr = Pictures(train, model.input[1:], mode, chunk)
    va = Pictures(validation, model.input[1:], mode, chunk) if validation is not None else None
    r = Run(model, tr, opts)
    r.frozen = frozen
    w = r.weights = Weights(model, optimizer, weight_decay, momentum, qat, frozen_params)
    graph = _ui.Graph() if graph else None

    st = {"epoch": 0, "batch": 0, "step": 0, "epochs": epochs, "finished": False, "lr": None, "factor": 1.0, "stale": 0, "plateau": 0,
          "best": None, "best_loss": None, "sums": [0.0] * 5, "seconds": 0.0, "bad": 0, "history": []}
    if saved:
        old = saved["state"]
        st.update({k: old[k] for k in st if k in old}, epochs=epochs, finished=False)
        same_opt = old["settings"]["optimizer"] == optimizer and old["settings"]["freeze"] == freeze
        w.restore(saved["tensors"], same_opt)
        w.t = old["updates"] if same_opt else 0
        if old["finished"]:
            st.update(stale=0, plateau=0)
        if old["data"] != _fingerprint(train, batch_size, seed) and st["batch"]:
            st.update(batch=0, sums=[0.0] * 5, seconds=0.0)
            print_("resume", "the data or batch size changed: starting epoch %d again" % (st["epoch"] + 1))
        if learning_rate != "auto":
            st["lr"] = learning_rate
        model.history = st["history"] = [dict(x) for x in old["history"]]
    total = epochs * r.per_epoch
    model.quantization = qat
    best_weights = _best_of(saved, checkpoints, model) if saved and st["best"] else None
    if best_weights is None:
        st["best"] = None

    def snapshot(finished=False, best=False):
        """The training state as a checkpoint holds it."""
        state = {k: v for k, v in st.items() if k != "history"}
        state.update(finished=finished, history=list(st["history"]), updates=w.t, data=_fingerprint(train, batch_size, seed), settings={**opts, "freeze": freeze})
        return {"state": state, "tensors": w.tensors()}

    def save(name, finished=False):
        if checkpoints:
            snap = snapshot(finished)
            if not qat:
                snap["tensors"] = {k: t for k, t in snap["tensors"].items() if not k.startswith("ema/")}
            with w.averaged():
                # encoded and checksummed once, written atomically to each name, from the tensors' own memory
                vnl.save_many(model, [os.path.join(checkpoints, n + ".vn") for n in (name if isinstance(name, list) else [name])], snap, engine=False)

    interrupted = False
    try:
        with _Stop() as stop:
            if st["lr"] is None:
                if learning_rate == "auto":
                    steps = 100 if total >= 400 else max(25, total // 4)
                    lr, why = _range_test(r, steps)
                    if fine_tuning and lr > 1e-3:
                        lr, why = 1e-3, why + "; capped at 0.001 for fine-tuning"
                    st["lr"] = lr
                    print_("lr", f"auto {lr:.2g} ({why})")
                else:
                    st["lr"] = learning_rate
            n = sum(p.size for p in w.params)
            print_("train", f"{len(train)} images" + (f", val {len(validation)}" if va else "") + f" | {devices.describe()} | batch {batch_size} | {optimizer} lr {st['lr']:.2g}"
                   f" | {n:,} trainable params" + (f" | {qat} QAT" if qat else "") + (f" | chunks of {chunk}" if mode == "chunk" else ""))
            warm = warmup * r.per_epoch
            avg_max = min(max(1 - 1 / (2 * r.per_epoch), 0.95), 0.9998)
            last_save = time.monotonic()
            for epoch in range(st["epoch"], epochs):
                st["epoch"] = epoch
                bar = _ui.Bar(f"Epoch {epoch + 1}/{epochs}", r.per_epoch, st["batch"])
                t0, before = time.perf_counter(), st["seconds"]
                sums = st["sums"]
                for e, idx, samples in r.batches(epoch, st["batch"]):
                    k = st["step"]
                    lr = st["lr"] * st["factor"]
                    if k < warm:
                        lr *= (k + 1) / warm
                    elif schedule != "constant":
                        f = min((k - warm) / max(total - warm, 1), 1.0)
                        lr *= 0.02 + 0.98 * (0.5 * (1 + math.cos(math.pi * f)) if schedule == "cosine" else 1 - f)
                    loss, parts = r.step(e, idx, samples, lr, seed=k)
                    if loss is None:
                        st["bad"] += 1
                        if st["bad"] >= 10:
                            raise EngineError("training diverged: the loss is no longer a number.", f"10 steps in a row failed at learning rate {lr:.2g}.",
                                              f"use a lower learningRate, e.g. {lr / 10:.1g}, or load the last checkpoint.")
                    else:
                        st["bad"] = 0
                        for j, v in enumerate([loss, *parts]):
                            sums[j] += v * len(idx)
                        sums[4] += len(idx)
                        st_avg = min(avg_max, (1 + w.t) / (10 + w.t)) if ema else 0.0
                        w.average(st_avg)
                    st["step"] += 1
                    st["batch"] += 1
                    st["seconds"] = before + time.perf_counter() - t0
                    bar.update(f"train_loss={sums[0] / max(sums[4], 1):.3f}, lr={lr:.2g}")
                    if stop.asked:
                        break
                    if autosave and time.monotonic() - last_save > autosave * 60 and st["batch"] < r.per_epoch:
                        save("last")
                        last_save = time.monotonic()
                if stop.asked and st["batch"] < r.per_epoch:
                    interrupted = True
                    bar.close()
                    break

                seen = max(sums[4], 1)
                rec = {"epoch": epoch + 1, "loss": sums[0] / seen, "box_loss": sums[1] / seen, "object_loss": sums[2] / seen, "class_loss": sums[3] / seen,
                       "lr": lr, "seconds": st["seconds"], "imagesPerSecond": sums[4] / max(st["seconds"], 1e-9)}
                better = False
                if va:
                    with w.averaged():
                        m = measure(model, va, batch_size)
                    rec.update(val_loss=m["loss"], val_mAP50=m["map50"], val_mAP50_95=m["map50_95"], val_precision=m["precision"], val_recall=m["recall"])
                    score = [m["map50_95"], -m["loss"]]
                    better = st["best"] is None or score > st["best"]
                    lower = st["best_loss"] is None or m["loss"] < st["best_loss"] * 0.999
                    if lower:
                        st["best_loss"], st["plateau"] = m["loss"], 0
                    else:
                        st["plateau"] += 1
                    st["stale"] = 0 if better or lower else st["stale"] + 1
                    if better:
                        st["best"], best_weights = score, {n: _clone(t) for n, t in w.avg.items()}
                    # halve the rate when the validation loss has stopped falling
                    if learning_rate == "auto" and st["plateau"] >= max(5, (patience or 30) // 3):
                        st["factor"], st["plateau"] = st["factor"] / 2, 0
                        rec["lr_halved"] = True
                st["history"].append(rec)
                model.history = st["history"]
                st.update(epoch=epoch + 1, batch=0, sums=[0.0] * 5, seconds=0.0)
                note = f"train_loss={rec['loss']:.3f}"
                if va:
                    note += f", val_loss={rec['val_loss']:.3f}, mAP50={rec['val_mAP50']:.4g}, mAP50-95={rec['val_mAP50_95']:.4g}"
                if graph and bar.live:
                    graph.clear()
                bar.close(note)
                if graph and bar.live:
                    graph.draw(st["history"])
                done = epoch + 1 == epochs
                early = bool(va and patience and st["stale"] >= patience)
                if on_epoch_end and on_epoch_end(dict(rec)) is False:
                    early = True
                names = ["last"] + ["best"] * better + [f"epoch_{epoch + 1}"] * bool(save_every and (epoch + 1) % save_every == 0)
                save(names, finished=done or early)
                last_save = time.monotonic()
                if early and not done:
                    print_("stop", f"no improvement for {st['stale']} epochs" if patience and st["stale"] >= patience else "onEpochEnd returned False")
                if early or done:
                    break
                if stop.asked:
                    interrupted = True
                    break
            if interrupted:
                save("last")
                at = f"epoch {st['epoch'] + 1}, batch {st['batch']}" if st["batch"] else f"epoch {st['epoch']}"
                print_("stopped", f"at {at}." + (f" Saved {last}: run again to continue." if checkpoints else " Call train again on this model to continue."))
            if graph and not _ui.tty() and st["history"]:
                print(graph.text(st["history"]))
        snap = snapshot(finished=not interrupted)
        # the model keeps training state of its own, so training it further does not disturb this
        model._resume = {"state": snap["state"], "tensors": {k: _clone(t) for k, t in snap["tensors"].items()}, "best": best_weights}
        w.install(w.avg if interrupted or not best_weights else best_weights)
        if best_weights and not interrupted:
            i = max(range(len(st["history"])), key=lambda i: (st["history"][i].get("val_mAP50_95", 0), -st["history"][i].get("val_loss", math.inf)))
            b = st["history"][i]
            print_("best", f"epoch {b['epoch']}: val_loss={b['val_loss']:.3f}, mAP50={b['val_mAP50']:.4g}, mAP50-95={b['val_mAP50_95']:.4g} (the model has these weights)")
    finally:
        tr.close()
        if va:
            va.close()
        for p in model.parameters():
            p.zero_grad()
        model._touched()
    return model.history


def _last(checkpoints):
    """The checkpoint a run continues from: last.vn, or last.vnl of a run started by vanilla 0.1."""
    if not checkpoints:
        return None
    p = os.path.join(os.fspath(checkpoints), "last.vn")
    return p + "l" if not os.path.exists(p) and os.path.exists(p + "l") else p


def _unfinished(model, path, epochs):
    """The training state in `path` if it is an interrupted run of this very model."""
    try:
        old = vnl.load(path)
    except VanillaError:
        return None
    if not old._resume or old._resume["state"]["finished"] or old.class_names != model.class_names or old._resume["state"]["epochs"] != epochs:
        return None
    a, b = ([(n, t.shape) for n, t in m._state()] for m in (old, model))
    if a != b or old.input != model.input or json.dumps(old._graph["nodes"]) != json.dumps(model._graph["nodes"]):
        return None
    return old._resume


def _best_of(saved, checkpoints, model):
    """The best weights so far of a run that is being continued."""
    if saved.get("best"):
        return saved["best"]
    try:
        best = os.path.join(os.fspath(checkpoints), "best.vn") if checkpoints else None
        if best and not os.path.exists(best) and os.path.exists(best + "l"):
            best += "l"                                       # a run started by vanilla 0.1
        old = vnl.load(best) if best else None
    except VanillaError:
        return None
    if old is None or old.class_names != model.class_names or len(old.history) > len(saved["state"]["history"]):
        return None
    values = dict(old._state())
    return values if all(n in values and values[n].shape == t.shape for n, t in model._state()) else None


@options("vanilla.train")
def resume_training(checkpoint, data, device="auto", epochs=None, checkpoints=None):
    """Continue a checkpoint with the settings it was trained with."""
    model = vnl.load(checkpoint)
    if not model._resume:
        raise ConfigError(f"{checkpoint} has no training state.", "it was saved with training=False.", "use model.fineTune(...) to train it further.")
    s = model._resume["state"]
    o = dict(s["settings"])
    freeze = o.pop("freeze")
    o["augment"] = o["augment"] or False
    train, val = (data.train, data.val) if isinstance(data, Dataset) else (data, None)
    run(model, train, val, epochs or s["epochs"], device, checkpoints or os.path.dirname(os.path.abspath(checkpoint)), on_epoch_end=None, graph=False, resume=True, freeze=freeze, **o)
    return model
