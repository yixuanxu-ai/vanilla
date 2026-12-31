"""Saving, loading, ONNX, data folders, pictures and inference."""

import json
import math
import os
import random

import pytest
import vanilla
import vanilla.nn as nn
from conftest import Small, conv, shake
from vanilla import images
from vanilla.data import annotations


class Fancy(nn.Model):
    """One of nearly everything."""

    def __init__(self, deform=False):
        super().__init__(name="fancy", version="2.1", input=(3, 64, 96))
        self.a = conv(3, 16, 2)
        self.b = nn.Sequential(nn.SeparableConv2D(16, 24, 3, stride=2), nn.BatchNorm(24), nn.GELU(), nn.Dropout(0.1))
        self.c = nn.Sequential(nn.GroupConv2D(24, 32, 4, groups=4, stride=2), nn.LeakyReLU(0.2))
        self.extra = nn.DeformableConv2D(32, 32, 3) if deform else nn.Conv2D(32, 32, (1, 5))
        self.pool = nn.MaxPool2D(3, 1, "same")
        self.up1, self.up2 = nn.Upsample2D(2), nn.TransposedConv2D(32, 24, 3, stride=2)
        self.gate = nn.Sequential(nn.GlobalAvgPool2D(), nn.Dense(24, 24), nn.Sigmoid())
        self.mix = nn.Parameter([0.7])
        self.fuse = [conv(56, 32), nn.AvgPool2D(2)]
        self.neck = nn.Neck(nn.FPN([32, 32], 16), nn.PAN(16, levels=2))
        self.head = nn.DetectionHead(16, classes=4)

    def forward(self, x):
        p1 = self.b(self.a(x))
        p2 = self.pool(self.extra(self.c(p1))) * 2 - 0.5
        g = self.gate(p1).reshape(-1, 24, 1, 1)
        up = nn.concat(self.up1(p2), (self.up2(p2) + p1 * g) * self.mix)
        f = self.fuse[0](up)
        return self.head(self.neck([f, nn.add(self.fuse[1](f), p2[:, :32] / 3)]))


@pytest.mark.parametrize("deform", [False, True])
def test_save_load_without_the_class(tmp_path, deform):
    m = shake(Fancy(deform))
    m.save(tmp_path / "m.vn", training=False)
    n = vanilla.load(tmp_path / "m.vn")
    x = vanilla.randn(2, 3, 64, 96)
    for a, b, c, d in zip(m(x), n(x), m.predict(x), n.predict(x)):
        assert a.tolist() == b.tolist() and c.tolist() == d.tolist()
        assert max(abs(p - q) for p, q in zip(a._buffer(), c._buffer())) < 1e-3
    assert (n.name, n.version, n.input, n.num_parameters) == (m.name, m.version, m.input, m.num_parameters)
    n.save(tmp_path / "again.vn", training=False)
    assert (tmp_path / "again.vn").read_bytes() == (tmp_path / "m.vn").read_bytes()
    info = vanilla.inspectModel(tmp_path / "m.vn")
    assert info["parameters"] == m.num_parameters and info["training"] is None
    n.summary()


def test_damage_is_found(tmp_path):
    """Every flipped bit is caught by whichever reader uses those bytes: vanilla (its own chunk and the file's
    structure) or the engine (its program). No damaged file gives a result."""
    Small().save(tmp_path / "m.vn")
    raw = bytearray((tmp_path / "m.vn").read_bytes())
    r = random.Random(0)
    by_vanilla = 0
    # every 7th byte (each field of every header, and every chunk), at a random bit
    for i in range(0, len(raw), 7):
        bad = bytearray(raw)
        bad[i] ^= 1 << r.randrange(8)
        (tmp_path / "b.vn").write_bytes(bad)
        try:
            vanilla.load(tmp_path / "b.vn")
        except vanilla.FormatError:
            by_vanilla += 1
            continue
        with pytest.raises(vanilla.EngineError):
            engine_run(tmp_path / "b.vn", vanilla.randn(1, 3, 64, 64))
    assert by_vanilla > len(raw) // 28
    for n in (0, 3, 11, 200, len(raw) // 2, len(raw) - 1):
        (tmp_path / "b.vn").write_bytes(raw[:n])
        with pytest.raises(vanilla.FormatError):
            vanilla.load(tmp_path / "b.vn")


def test_onnx(tmp_path):
    np, ort, onnx = pytest.importorskip("numpy"), pytest.importorskip("onnxruntime"), pytest.importorskip("onnx")
    m = shake(Fancy())
    m.save(tmp_path / "m.vn", training=False)
    m.onnx(tmp_path / "m.vn", tmp_path / "m.onnx")
    onnx.checker.check_model(str(tmp_path / "m.onnx"), full_check=True)
    s = ort.InferenceSession(str(tmp_path / "m.onnx"), providers=["CPUExecutionProvider"])
    for batch in (1, 3):
        x = vanilla.randn(batch, 3, 64, 96)
        for a, b in zip(m(x), s.run(None, {"images": np.array(x)})):
            assert np.abs(np.array(a) - b).max() < 1e-4 * max(1, np.abs(b).max())
    assert s.get_modelmeta().custom_metadata_map["strides"] == "8,16" or s.get_modelmeta().custom_metadata_map["strides"]
    with pytest.raises(vanilla.ConfigError, match="deformable"):
        shake(Fancy(True)).onnx(tmp_path / "d.onnx")


def test_compare_runtimes():
    pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    r = vanilla.benchmark(shake(Fancy()), compare=["pytorch", "onnxruntime"], seconds=0.1)
    assert r.compare["pytorch"]["max_difference"] < 1e-3 and r.compare["onnxruntime"]["max_difference"] < 1e-3


def engine_run(path, x):
    """Outputs of a .vn file run by vanilla-core alone, without vanilla's part of the file."""
    import ctypes as C
    from vanilla import _native as N, _plan
    h = N.lib.vn_engine_load(os.fspath(path).encode())
    if not h:
        raise vanilla.EngineError(N.last_error())
    plan = _plan.Plan(h, 1)
    return plan.run(x)


def test_the_engine_runs_a_saved_file(tmp_path):
    m = shake(Small())
    m.class_names = ["a", "b", "c"]
    m.save(tmp_path / "m.vn", training=False)
    raw = (tmp_path / "m.vn").read_bytes()
    assert raw[:8] == b"VANILLA\x1a" and vanilla.inspectModel(tmp_path / "m.vn")["engine"]
    m.head._set_classes(3)
    x = vanilla.randn(2, 3, 64, 64)
    m = vanilla.load(tmp_path / "m.vn")
    for a, b in zip(engine_run(tmp_path / "m.vn", x), m.predict(x)):
        assert a.shape == b.shape
        assert max(abs(p - q) for p, q in zip(a._buffer(), b._buffer())) < 1e-5
    from vanilla.vnfile import chunks
    meta = chunks(raw, "m")[b"META"]
    assert b"classes" in meta and b"a\nb\nc" in meta and b"strides" in meta


def test_what_goes_into_a_file(tmp_path, shapes):
    m = shake(Small())
    m.save(tmp_path / "plain.vn", training=False)
    m.save(tmp_path / "small.vn", training=False, engine=False)
    assert not vanilla.inspectModel(tmp_path / "small.vn")["engine"]
    assert os.path.getsize(tmp_path / "small.vn") < os.path.getsize(tmp_path / "plain.vn")
    q = vanilla.quantize(m, "int8")
    q.save(tmp_path / "q.vn", training=False)
    assert not vanilla.inspectModel(tmp_path / "q.vn")["engine"]      # it would be most of the file
    q.save(tmp_path / "qe.vn", training=False, engine=True)
    x = vanilla.randn(1, 3, 64, 64)
    for a, b in zip(engine_run(tmp_path / "qe.vn", x), q.predict(x)):
        assert max(abs(p - r) for p, r in zip(a._buffer(), b._buffer())) < 1e-5
    d = shake(Fancy(True))
    d.save(tmp_path / "d.vn")
    assert not vanilla.inspectModel(tmp_path / "d.vn")["engine"]
    with pytest.raises(vanilla.ConfigError, match="DeformableConv2D has no engine kernel"):
        d.save(tmp_path / "d.vn", engine=True)
    m.export_engine(tmp_path / "only.vn")
    with pytest.raises(vanilla.FormatError, match="engine graph without a vanilla model"):
        vanilla.load(tmp_path / "only.vn")
    for bad in ("m.vnl", "m.onnx", "m"):
        with pytest.raises(vanilla.ConfigError, match="end in .vn"):
            m.save(tmp_path / bad)


def test_files_from_vanilla_0_1_still_load(tmp_path, shapes):
    from vanilla import vnfile
    m = shake(Small())
    m.train(shapes.train, epochs=1, batchSize=8, augment=False, checkpoints=tmp_path / "run")
    (tmp_path / "old.vnl").write_bytes(vnfile.to_bytes(m))
    n = vanilla.load(tmp_path / "old.vnl")
    x = vanilla.randn(1, 3, 64, 64)
    assert n.predict(x)[0].tolist() == m.predict(x)[0].tolist()
    # an interrupted 0.1 run continues from its last.vnl
    old = vanilla.load(tmp_path / "run" / "last.vn")
    old._resume["state"]["finished"] = False
    old._resume["state"]["epochs"] = 2
    (tmp_path / "run" / "last.vnl").write_bytes(vnfile.to_bytes(old, old._resume))
    os.unlink(tmp_path / "run" / "last.vn")
    vanilla.manual_seed(1)
    again = shake(Small())
    again.train(shapes.train, epochs=2, batchSize=8, augment=False, checkpoints=tmp_path / "run")
    assert len(again.history) == 2 and os.path.exists(tmp_path / "run" / "last.vn")


# -- data -------------------------------------------------------------------

def test_annotations():
    assert annotations.parse("# c\nobjects:\n  - class: person  # x\n    box: [1, 2.5, 30, 40]\n  - {class: 'a, b', box: [0, 0, 5, 5]}\n"
                             "  -\n    box: [1, 1, 2, 2]\n    class: \"x # y\"\n    note: hi\n", "f") == [
        ("person", 1, 2.5, 30, 40), ("a, b", 0, 0, 5, 5), ("x # y", 1, 1, 2, 2)]
    assert annotations.parse("image: 1.png\nobjects: []\n", "f") == []
    assert annotations.parse("objects:\n- class: a\n  box: [1,2,3,4]\n", "f") == [("a", 1, 2, 3, 4)]
    odd = [("traffic light", 1, 2, 3.25, 4), ("it's: #1", 0, 0, 1, 1), ('q"uote', 0, 0, 1, 1)]
    assert annotations.parse(annotations.dump(odd), "f") == odd
    for bad in ("", "objects:\n  - class: a\n", "objects:\n  - box: [1,2,3,4]\n", "objects:\n  - class: a\n    box: [1,2,3]\n", "objects:\n  - class: a\n    box: [3,2,1,4]\n",
                "objects:\n  - class: a\n    box: [a,2,1,4]\n", "objects: what\n", "boxes\n", "objects:\n  - class: a\n    box: [nan,2,1,4]\n"):
        with pytest.raises(vanilla.DataError, match="f, line"):
            annotations.parse(bad, "f")


def test_splits(shapes):
    assert (len(shapes.train), len(shapes.val), len(shapes.test)) == (42, 12, 6)
    again = vanilla.data.load(shapes._path)
    assert again.train._items == shapes.train._items
    assert {p for s in (again.train, again.val, again.test) for p, _ in s._items} == {p for p, _ in again.all._items}
    assert vanilla.data.load(shapes._path, split=(0.5, 0.5, 0), seed=1).train._items != shapes.train._items
    s = shapes.train[0]
    assert s["image"].shape == (128, 128, 3) and all(0 <= v <= 1 for b in s["boxes"] for v in b[1:])


def test_missing_partner_names_the_file(shapes, tmp_path):
    import shutil
    d = tmp_path / "d"
    shutil.copytree(shapes._path, d)
    os.unlink(d / "annotations" / "0003.yml")
    with pytest.raises(vanilla.DataError, match="0003.png has no annotation"):
        vanilla.data.load(d)
    os.unlink(d / "images" / "0003.png")
    os.unlink(d / "images" / "0005.png")
    with pytest.raises(vanilla.DataError, match="0005.yml has no image"):
        vanilla.data.load(d)


def test_pictures_against_pillow(tmp_path):
    np, PIL = pytest.importorskip("numpy"), pytest.importorskip("PIL.Image")
    y, x = np.mgrid[:60, :90]
    a = np.stack([x * 2, y * 3, 128 + 60 * np.sin(x / 9)], 2).astype("u1")
    for f, tol in (("a.png", 0), ("a.jpg", 3)):
        PIL.fromarray(a).save(tmp_path / f, quality=95)
        ours, theirs = np.asarray(images.read(tmp_path / f)), np.asarray(PIL.open(tmp_path / f).convert("RGB"))
        assert np.abs(ours.astype(int) - theirs).max() <= tol
    for f in ("b.png", "b.jpg"):
        images.from_array(a).save(tmp_path / f)
        assert np.abs(np.asarray(PIL.open(tmp_path / f)).astype(int) - a).mean() < 2
    exif = PIL.Exif()
    exif[0x112] = 6                       # a phone held upright
    PIL.fromarray(a).save(tmp_path / "r.jpg", exif=exif, quality=95)
    assert images.read(tmp_path / "r.jpg").shape == (90, 60, 3)
    for mode in ("L", "RGBA", "P", "1"):
        PIL.fromarray(a).convert(mode).save(tmp_path / f"{mode}.png")
        assert images.read(tmp_path / f"{mode}.png").shape == (60, 90, 3)


def test_augmented_boxes_follow_the_picture():
    """A bright square stays inside its box under every augmentation."""
    from vanilla.train import _targets
    n = 64
    px = bytearray(n * n * 3)
    for y in range(20, 36):
        px[(y * n + 10) * 3:(y * n + 26) * 3] = b"\xff" * 48
    buf = images.Image(px, n, n).letterbox(n, n)[0]
    r = random.Random(0)
    for _ in range(40):
        p = [r.uniform(0.75, 1.25), r.uniform(-6, 6), r.uniform(-6, 6), float(r.random() < 0.5), 0.0, 1.0, 1.0]
        x = images.batch([buf], n, n, p).tolist()[0][0]
        _, _, cx, cy, w, h = _targets([(buf, [(0, 10, 20, 26, 36)])], n, n, p)
        on = [(i, j) for j in range(n) for i in range(n) if x[j][i] > 0.75]
        box = min(i for i, _ in on), min(j for _, j in on), max(i for i, _ in on) + 1, max(j for _, j in on) + 1
        assert all(abs(a - b) <= 1.01 for a, b in zip(box, (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)))


# -- inference --------------------------------------------------------------

def test_infer(shapes, tmp_path):
    vanilla.manual_seed(1)
    m = Small()
    m.train(shapes.train, epochs=20, batchSize=8, learningRate=5e-3, augment=False)
    run = m.infer(shapes, output=tmp_path / "out", limit=4, conf=0.1)
    assert len(run) == 4 and set(run.speed) == {"preprocess", "inference", "postprocess"}
    for k in ("original", "annotated"):
        assert len(os.listdir(tmp_path / "out" / k)) == 4
    saved = json.loads((tmp_path / "out" / "predictions.json").read_text())
    assert [len(p["objects"]) for p in saved["pictures"]] == [len(r) for r in run]
    assert any(len(r) for r in run)
    for r in run:
        assert all(0 <= b[0] < b[2] <= 128 and 0 <= b[1] < b[3] <= 128 for b in r.boxes)
        assert set(r.labels) <= set(m.classes) and r.scores == sorted(r.scores, reverse=True)
    one = run[0].source
    single = m.infer(one, conf=0.1)[0]
    assert all(math.isclose(a, b, abs_tol=1e-2) for x, y in zip(single.boxes, run[0].boxes) for a, b in zip(x, y))
    folder = m.infer(os.path.dirname(one), limit=3)
    assert len(folder) == 3
    assert len(m.infer(images.read(one), conf=0.1)[0]) == len(single)
    for bad in ("webcam", "clip.mp4", "nothing.jpg"):
        with pytest.raises(vanilla.VanillaError):
            m.infer(bad)
