"""Pedestrian detector: a complete vanilla project in one file.

python pedestrians.py      (Penn-Fudan, 170 street photos, 51 MB, fetched the first time)
"""
import vanilla
import vanilla.nn as nn

EPOCHS = 120
DEVICE = "auto"                     # the CPU, the only device in this release
OUT = "runs/pedestrians"

# 1. Data: a built-in dataset. Nothing is downloaded until the model needs the images.
data = vanilla.data.load("vn:pennfudan")
print(data)

# 2. Model: a class, like PyTorch.
def conv(in_ch, out_ch, stride=1):
    return nn.Sequential(
        nn.Conv2D(in_ch, out_ch, kernel_size=3, stride=stride),
        nn.BatchNorm(out_ch),
        nn.SiLU(),
    )


class PedestrianDetector(nn.Model):
    def __init__(self):
        super().__init__(name="pedestrian-detector", version="1.0.0", task="detect",
                         input=(3, 320, 320), epochs=EPOCHS)

        self.backbone = nn.Backbone(
            conv(3, 16, stride=2),                         # 0: 160
            conv(16, 32, stride=2),                        # 1: 80
            conv(32, 64, stride=2), conv(64, 64),          # 2, 3: 40, small people
            conv(64, 128, stride=2), conv(128, 128),       # 4, 5: 20, medium
            conv(128, 192, stride=2), conv(192, 192),      # 6, 7: 10, people close to the camera
            outputs=[3, 5, 7],
        )
        self.neck = nn.Neck(nn.FPN(in_ch=[64, 128, 192], out_ch=64), nn.PAN(ch=64))
        self.head = nn.DetectionHead(in_ch=64)             # counts the classes from the data (1: person)

    def forward(self, x):
        x = self.backbone(x)
        x = self.neck(x)
        return self.head(x)


model = PedestrianDetector()
model.summary()

# 3. Baseline: an untrained model scores ~0 mAP. Speed and size are already real.
before = vanilla.benchmark(model, dataset=data, device=DEVICE)     # a whole dataset: its val split is scored

# 4. Train. Learning rate, augmentation, EMA, early stopping and checkpoints are predefined.
history = model.train(data.train, validation=data.val, epochs=EPOCHS, device=DEVICE, checkpoints=OUT)

# 5. Measure again, on pictures it never trained on.
after = vanilla.benchmark(model, dataset=data.test, device=DEVICE)
print(f"mAP50  {before.map50:.3f} -> {after.map50:.3f}")

# 6. Ship it: one .vn for vanilla and vanilla-core, one .onnx for everything else.
model.save(f"{OUT}/model.vn", training=False)
model.onnx(f"{OUT}/model.vn", f"{OUT}/model.onnx")

# 7. Use it.
detector = vanilla.load(f"{OUT}/model.vn")
run = detector.infer(data, output=f"{OUT}/results", limit=4)  # 4 random test photos, annotated
for r in run:
    print(r.source, len(r.boxes), "people", [round(float(s), 2) for s in r.scores])
