"""Quickstart: a whole detector in 25 lines. Runs in about a minute on a laptop CPU.

python quickstart.py
"""
import vanilla
import vanilla.nn as nn

# 1. Data: 300 generated pictures of circles, squares and triangles, split 70 / 20 / 10.
data = vanilla.data.load("vn:shapes")


# 2. A model: layers in __init__, the flow in forward().
def conv(in_ch, out_ch, stride=1):
    return nn.Sequential(nn.Conv2D(in_ch, out_ch, kernel_size=3, stride=stride), nn.BatchNorm(out_ch), nn.SiLU())


class Detector(nn.Model):
    def __init__(self):
        super().__init__(name="shapes", input=[3, 128, 128])
        self.backbone = nn.Sequential(conv(3, 16, stride=2), conv(16, 32, stride=2), conv(32, 64, stride=2), conv(64, 64))
        self.head = nn.DetectionHead(in_ch=64)      # 3 classes, counted from the data

    def forward(self, x):
        return self.head(self.backbone(x))


model = Detector()

# 3. Train: the learning rate, augmentation and early stopping are chosen for you.
model.train(data.train, validation=data.val, epochs=30)

# 4. Measure on pictures it never saw.
print("test mAP50:", round(vanilla.evaluate(model, data.test).map50, 3))

# 5. Save, load and use.
model.save("shapes.vn", training=False)
run = vanilla.load("shapes.vn").infer(data, output="results", limit=4)
print(run[0].labels, run[0].scores)
