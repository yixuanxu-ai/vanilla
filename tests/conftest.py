import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
import vanilla  # noqa: E402
import vanilla.nn as nn  # noqa: E402


def conv(i, o, stride=1):
    return nn.Sequential(nn.Conv2D(i, o, kernel_size=3, stride=stride), nn.BatchNorm(o), nn.SiLU())


class Small(nn.Model):
    def __init__(self, size=64, name="small"):
        super().__init__(name=name, input=[3, size, size])
        self.stage1 = conv(3, 8, 2)
        self.stage2 = conv(8, 16, 2)
        self.stage3 = conv(16, 32, 2)
        self.head = nn.DetectionHead(in_ch=32)

    def forward(self, x):
        return self.head(self.stage3(self.stage2(self.stage1(x))))


def shake(model, std=0.05):
    """Random values everywhere, so an output comparison means something."""
    vanilla.manual_seed(5)
    for n, t in model._state():
        noise = vanilla.randn(*t.shape) * std
        t._load((t + noise).tobytes() if "running_var" not in n else (t + noise * noise).tobytes())
    model._touched()
    return model


@pytest.fixture(scope="session")
def shapes(tmp_path_factory):
    """60 of the generated pictures, as a user's own folder."""
    root = tmp_path_factory.mktemp("sets")
    os.environ["VANILLA_DATASETS"] = str(root)
    full = vanilla.data.fetch("vn:shapes")
    mine = root / "mine"
    for k in ("images", "annotations"):
        (mine / k).mkdir(parents=True)
        for f in sorted(os.listdir(os.path.join(full, k)))[:60]:
            (mine / k / f).write_bytes(open(os.path.join(full, k, f), "rb").read())
    return vanilla.data.load(mine)
