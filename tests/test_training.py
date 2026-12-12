"""Training: it learns, resumes exactly, and every mode sees the same batches."""

import importlib
import os
import signal
import subprocess
import sys
import textwrap

import pytest
import vanilla
from conftest import Small


def weights(m):
    return {n: t.tobytes() for n, t in m._state()}


def fresh(seed=1):
    vanilla.manual_seed(seed)
    return Small()


KW = dict(batch_size=8, learning_rate=3e-3, augment=False, patience=None)


def test_it_learns(shapes):
    m = fresh()
    h = m.train(shapes.train, validation=shapes.train, epochs=60, batchSize=8, augment=False)
    assert h[-1]["loss"] < 0.5 * h[0]["loss"]
    assert max(r["val_mAP50"] for r in h) > 0.3
    assert vanilla.evaluate(m, shapes.train).map50 == pytest.approx(max(h, key=lambda r: r["val_mAP50_95"])["val_mAP50"], abs=1e-6)


@pytest.mark.parametrize("opt", ["adamw", "sgd"])
@pytest.mark.parametrize("augment", [False, True])
def test_resume_is_identical(shapes, tmp_path, opt, augment):
    kw = {**KW, "optimizer": opt, "augment": augment}
    whole = fresh()
    whole.train(shapes.train, shapes.val, 4, checkpoints=tmp_path / "a", **kw)

    part = fresh()
    seen = []

    def stop(record):
        seen.append(record["epoch"])
        if record["epoch"] == 2:
            signal.raise_signal(signal.SIGINT)
    part.train(shapes.train, shapes.val, 4, checkpoints=tmp_path / "b", on_epoch_end=stop, **kw)
    assert len(part.history) == 2 and seen == [1, 2]
    rest = vanilla.load(tmp_path / "b" / "last.vnl")
    rest.train(shapes.train, shapes.val, 4, checkpoints=tmp_path / "b", **kw)
    assert len(rest.history) == 4
    assert weights(whole) == weights(rest)
    a, b = (vanilla.load(tmp_path / d / "last.vnl") for d in "ab")
    assert weights(a) == weights(b)
    assert [r["loss"] for r in whole.history] == [r["loss"] for r in rest.history]


def test_resume_in_the_middle_of_an_epoch(shapes, tmp_path, monkeypatch):
    whole = fresh()
    whole.train(shapes.train, shapes.val, 3, **KW)
    train = importlib.import_module("vanilla.train")
    real, count = train.Run.step, [0]

    def step(self, *a, **k):
        count[0] += 1
        if count[0] == 8:                 # the second epoch's second batch
            signal.raise_signal(signal.SIGTERM)
        return real(self, *a, **k)
    monkeypatch.setattr(train.Run, "step", step)
    fresh().train(shapes.train, shapes.val, 3, checkpoints=tmp_path, **KW)
    monkeypatch.undo()
    assert vanilla.inspectModel(tmp_path / "last.vnl")["training"]["batch"] == 2
    again = fresh(99)                     # what running the script again does
    again.train(shapes.train, shapes.val, 3, checkpoints=tmp_path, **KW)
    assert weights(whole) == weights(again)


def test_modes_give_identical_runs(shapes):
    out = []
    for k in ({"mode": "fast"}, {"mode": "chunk", "chunkSize": 16}, {"chunkSize": "1MB"}):
        m = fresh()
        m.train(shapes.train, shapes.val, epochs=2, **{**KW, "augment": True}, **k)
        out.append(weights(m))
    assert out[0] == out[1] == out[2]


def test_vanilla_train_continues_with_saved_settings(shapes, tmp_path):
    m = fresh()
    m.train(shapes.train, shapes.val, 2, checkpoints=tmp_path, **KW)
    n = vanilla.train(tmp_path / "last.vnl", shapes, "cpu", epochs=3)
    assert len(n.history) == 3 and n._resume["state"]["settings"]["batch_size"] == 8


def test_fine_tune_frozen_layers_do_not_change(shapes):
    m = fresh()
    m.train(shapes.train, epochs=1, **KW)
    before = weights(m)
    m.fineTune(shapes.train, epochs=1, freeze=["stage1", "stage2.0"], batchSize=8, learningRate=1e-3)
    after = weights(m)
    for n in before:
        frozen = n.startswith(("stage1", "stage2.0"))
        assert (before[n] == after[n]) == frozen, n


def test_fine_tune_with_other_classes_keeps_shared_ones(shapes, tmp_path):
    m = fresh()
    m.train(shapes.train, epochs=1, **KW)
    import shutil
    d = tmp_path / "d"
    shutil.copytree(shapes._path, d)
    for f in (d / "annotations").iterdir():
        f.write_text(f.read_text().replace("circle", "zebra"))
    other = vanilla.data.load(d)
    assert other.classes == ["square", "triangle", "zebra"]
    old = m.head.levels[0][3].bias.tolist()
    m._see_classes(other.classes)
    new = m.head.levels[0][3].bias.tolist()
    assert new[:5] == old[:5] and new[5] == old[6] and new[6] == old[7] and new[7] == 0
    m.fineTune(other.train, other.val, epochs=1, batchSize=8)
    assert m.classes == other.classes


@pytest.mark.parametrize("fmt,bits", [("int8", 8), ("q4", 4), ("fp16", 16), ("bf16", 16)])
def test_quantization(shapes, tmp_path, fmt, bits):
    m = fresh()
    m.train(shapes.train, shapes.val, epochs=2, checkpoints=tmp_path, qat=fmt, **KW)
    w = m.stage2[0].weight
    if bits < 16:
        for row in w.tolist():
            flat = [abs(v) for a in row for b in a for v in b]
            assert len({round(v / max(flat), 5) for v in flat}) <= 2 ** (bits - 1)
    m.save(tmp_path / "q.vnl", training=False)
    again = vanilla.load(tmp_path / "q.vnl")
    assert again.quantization == m.quantization
    x = vanilla.randn(1, 3, 64, 64)
    assert again.predict(x)[0].tolist() == m.predict(x)[0].tolist()
    assert vanilla.evaluate(again, shapes.val).map50 == pytest.approx(vanilla.evaluate(m, shapes.val).map50, abs=1e-9)
    # resuming continues in the format, from the full-precision weights
    r = vanilla.train(tmp_path / "last.vnl", shapes, epochs=3)
    assert r.quantization == m.quantization and len(r.history) == 3
    # rounding after training gives the same file size
    raw = vanilla.quantize(fresh(), fmt)
    assert raw.quantization == m.quantization


def test_early_stopping_and_callback(shapes):
    m = fresh()
    assert len(m.train(shapes.train, shapes.val, 50, onEpochEnd=lambda r: r["epoch"] < 2, **KW)) == 2


def test_kill_then_run_again(shapes, tmp_path):
    """A real process, really killed (SIGKILL), continues from its last checkpoint."""
    script = tmp_path / "main.py"
    script.write_text(textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {os.path.dirname(__file__)!r})
        import vanilla, os, signal
        from conftest import Small
        data = vanilla.data.load({str(shapes._path)!r})
        vanilla.manual_seed(1)
        m = Small()
        def hit(r):
            if r["epoch"] == 3 and len(sys.argv) > 1:
                os.kill(os.getpid(), getattr(signal, "SIGKILL", signal.SIGTERM))
        m.train(data.train, data.val, 4, batchSize=8, learningRate=3e-3, augment=False, checkpoints={str(tmp_path / 'out')!r}, onEpochEnd=hit)
        print("epochs", len(m.history))
    """))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    if sys.platform == "win32":
        pytest.skip("no SIGKILL")
    assert subprocess.run([sys.executable, script, "die"], env=env).returncode == -9
    p = subprocess.run([sys.executable, script], env=env, capture_output=True, text=True, encoding="utf-8")
    assert "was interrupted: continuing" in p.stdout and "Epoch 3/4" in p.stdout and "Epoch 1/4" not in p.stdout and "epochs 4" in p.stdout, p.stdout + p.stderr


def test_rate_of_a_trained_model_is_not_noise():
    from vanilla.train import _pick_rate
    lrs = [1e-5 * 1e5 ** (i / 99) for i in range(100)]
    wiggle = [1 + 0.02 * ((i * 37) % 11 - 5) / 5 for i in range(100)]
    trained = [w * (1 if r < 0.03 else 1 + 20 * (r - 0.03)) for w, r in zip(wiggle, lrs)]
    lr, why = _pick_rate(lrs, trained, 1e-2, 100)
    assert 2e-3 < lr < 5e-3 and "no clear drop" in why
    fresh = [5 * w if r < 1e-3 else 2 * w if r < 0.2 else 9 for w, r in zip(wiggle, lrs)]
    lr, why = _pick_rate(lrs, fresh, 1e-2, 100)
    assert 2e-3 < lr <= 1e-2 and "learning starts" in why


def test_fine_tuning_improves_a_trained_model(shapes):
    m = fresh()
    m.train(shapes.train, shapes.train, epochs=30, batchSize=8)
    before = m.history[-1]["val_loss"]
    h = m.fineTune(shapes.train, shapes.train, epochs=15, batchSize=8)
    assert min(r["val_loss"] for r in h) < before - 0.05
