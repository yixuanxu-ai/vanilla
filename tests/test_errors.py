"""Mistakes fail at once, say why, and name the line."""

import os
import subprocess
import sys

import pytest
import vanilla
import vanilla.nn as nn
from conftest import Small


def script(tmp_path, text, **env):
    f = tmp_path / "model.py"
    f.write_text("import vanilla\nimport vanilla.nn as nn\n" + text)
    p = subprocess.run([sys.executable, str(f)], capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "VANILLA_NO_NOTICE": "1", **env})
    assert p.returncode != 0
    return p.stderr.strip()


def test_typo(tmp_path):
    assert script(tmp_path, "nn.Conv2D(3, 32, kernel_szie=3)") == (
        "error   Conv2D has no option 'kernel_szie'.\nwhy     its options are in_ch, out_ch, kernel_size, stride, dilation, padding, bias.\n"
        "fix     did you mean 'kernel_size'?\nat      model.py:3")


def test_shape_inside_a_model(tmp_path):
    text = """class Bad(nn.Model):
    def __init__(self):
        super().__init__(input=[3, 64, 64])
        self.conv = nn.Conv2D(3, 32, kernel_size=3)
        self.fc = nn.Dense(32, 10)

    def forward(self, x):
        x = self.conv(x)
        return self.fc(x)
Bad()
"""
    err = script(tmp_path, text)
    assert err.startswith("error   Dense(32, 10) (fc): Dense needs a flat input, got (1, 32, 64, 64).\nwhy     Dense multiplies a vector by a matrix.\n"
                          "fix     put nn.Flatten() or nn.GlobalAvgPool2D() before it.\nat      model.py:11   (")
    assert "forward)" in err
    assert "Traceback" in script(tmp_path, text, VANILLA_TRACEBACK="1")


def test_wrong_channels(tmp_path):
    err = script(tmp_path, "x = nn.Conv2D(16, 32, kernel_size=3)(vanilla.zeros(1, 3, 64, 64))")
    assert "in_ch is 16, but the input has 3 channels." in err and "use nn.Conv2D(3, 32, ...)" in err and err.endswith("at      model.py:3")


def test_names():
    with pytest.raises(AttributeError, match="did you mean nn.Conv2D"):
        nn.Conv2d
    assert nn.Conv2D(3, 4, kernelSize=3).kernel_size == (3, 3)
    assert nn.MaxPooling2D is nn.MaxPool2D
    with pytest.raises(vanilla.ConfigError, match="did you mean 'silu'"):
        nn.Activation("sillu")
    with pytest.raises(vanilla.ConfigError, match="did you mean 'vn:pennfudan'"):
        vanilla.data.load("vn:penfudan")


def test_model_mistakes():
    class NoSuper(nn.Block):
        def __init__(self):
            self.a = nn.ReLU()

    class NoInput(nn.Model):
        def __init__(self):
            super().__init__(name="x")

    class NoReturn(nn.Model):
        def __init__(self):
            super().__init__(input=[3, 8, 8])
            self.a = nn.ReLU()

        def forward(self, x):
            self.a(x)

    class Inline(NoReturn):
        def forward(self, x):
            return nn.Conv2D(3, 3, 1)(x)
    for c, text in ((NoSuper, "super"), (NoInput, "no input shape"), (NoReturn, "did not return"), (Inline, "created inside forward")):
        with pytest.raises(vanilla.ConfigError, match=text):
            c()
    with pytest.raises(vanilla.ConfigError, match="missing a required argument"):
        nn.Conv2D(3, 4)
    with pytest.raises(vanilla.ConfigError, match="cannot be split into 3 groups"):
        nn.GroupConv2D(8, 6, 3, groups=3)
    with pytest.raises(vanilla.ShapeError, match="cannot be joined"):
        nn.concat(vanilla.zeros(1, 2, 4, 4), vanilla.zeros(1, 2, 5, 4))
    with pytest.raises(vanilla.ShapeError, match="different shapes"):
        nn.add(vanilla.zeros(1, 2, 4, 4), vanilla.zeros(1, 2, 5, 4))


def test_training_mistakes(shapes):
    m = Small()
    for k, text in (({"device": "cuda"}, "not in this release"), ({"device": "modal:A10"}, "not in this release"), ({"batchSize": 0}, "batchSize"), ({"optimizer": "adam"}, "did you mean 'adamw'"),
                    ({"augment": {"flop": 1}}, "did you mean 'flip'"), ({"qat": "int3"}, "no weight format"), ({"epohcs": 3}, "did you mean 'epochs'"),
                    ({"mode": "slow"}, "mode is 'slow'")):
        with pytest.raises(vanilla.ConfigError, match=text):
            m.train(shapes.train, shapes.val, **{**({} if "epohcs" in k else {"epochs": 1}), **k})
    with pytest.raises(vanilla.ConfigError, match="did you mean 'stage1'"):
        m.fineTune(shapes.train, epochs=1, freeze=["stage_1"])
    with pytest.raises(vanilla.ConfigError, match="pass a split"):
        m.train("data/", epochs=1)
    with pytest.raises(vanilla.EngineError, match="diverged"):
        w = m.stage1[0].weight
        w._assign(w * float("nan"))
        m.train(shapes.train, epochs=40, learningRate=0.1, batchSize=2)


def test_divergence_leaves_no_broken_state():
    with pytest.raises(vanilla.ShapeError):
        vanilla.zeros(0, 3)
    with pytest.raises(vanilla.ConfigError, match="without a graph"):
        (vanilla.ones(1) * 2).backward()


def test_without_numpy(tmp_path):
    text = """import sys
sys.modules["numpy"] = None
"""
    for line, what in (("vanilla.zeros(2).numpy()", "x.numpy()"), ("from conftest import Small; vanilla.benchmark(Small(), compare='pytorch')", "compare=")):
        assert script(tmp_path, text + line).startswith(f"error   {what} needs NumPy.")
