"""Boxes and labels on a picture, with a built-in 5x7 font."""

from .images import Image

# Columns, least significant bit on top, for the characters from space to ~.
FONT = bytes.fromhex(
    "0000000000" "00005f0000" "0007000700" "147f147f14" "242a7f2a12" "2313086462" "3649562050" "0008070300" "001c224100" "0041221c00"
    "2a1c7f1c2a" "08083e0808" "0080703000" "0808080808" "0000606000" "2010080402" "3e5149453e" "00427f4000" "7249494946" "2141494d33"
    "1814127f10" "2745454539" "3c4a494931" "4121110907" "3649494936" "464949291e" "0000140000" "0040340000" "0008142241" "1414141414"
    "0041221408" "0201590906" "3e415d594e" "7c1211127c" "7f49494936" "3e41414122" "7f4141413e" "7f49494941" "7f09090901" "3e41415173"
    "7f0808087f" "00417f4100" "2040413f01" "7f08142241" "7f40404040" "7f021c027f" "7f0408107f" "3e4141413e" "7f09090906" "3e4151215e"
    "7f09192946" "2649494932" "03017f0103" "3f4040403f" "1f2040201f" "3f4038403f" "6314081463" "0304780403" "6159494d43" "007f414141"
    "0204081020" "004141417f" "0402010204" "4040404040" "0003070800" "2054547840" "7f28444438" "3844444428" "384444287f" "3854545418"
    "00087e0902" "18a4a49c78" "7f08040478" "00447d4000" "2040403d00" "7f10284400" "00417f4000" "7c04780478" "7c08040478" "3844444438"
    "fc18242418" "18242418fc" "7c08040408" "4854545424" "04043f4424" "3c4040207c" "1c2040201c" "3c4030403c" "4428102844" "4c9090907c"
    "4464544c44" "0008364100" "0000770000" "0041360800" "0201020402")
COLOURS = [(255, 112, 31), (36, 133, 255), (46, 204, 113), (235, 64, 110), (155, 89, 222), (0, 184, 190), (240, 190, 20), (130, 90, 60), (90, 200, 250), (200, 60, 200)]


def annotate(im, result):
    """A copy of the picture with every box drawn and labelled."""
    W, H, px = im.width, im.height, bytearray(im.data)

    def fill(x1, y1, x2, y2, col):
        x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
        if x2 > x1:
            row = bytes(col) * (x2 - x1)
            for y in range(y1, y2):
                px[(y * W + x1) * 3:(y * W + x2) * 3] = row

    t = max(1, round(min(W, H) / 250))
    z = max(1, round(min(W, H) / 320))
    for (x1, y1, x2, y2), score, c, label in sorted(zip(result.boxes, result.scores, result.classes, result.labels), key=lambda r: r[1]):
        col = COLOURS[c % len(COLOURS)]
        x1, y1, x2, y2 = (int(round(v)) for v in (x1, y1, x2, y2))
        for b in ((x1, y1, x2, y1 + t), (x1, y2 - t, x2, y2), (x1, y1, x1 + t, y2), (x2 - t, y1, x2, y2)):
            fill(*b, col)
        text = f"{label} {score:.2f}"
        w, h = (6 * len(text) + 3) * z, 11 * z
        left, top = max(min(x1, W - w), 0), y1 - h if y1 >= h else y1
        fill(left, top, left + w, top + h, col)
        ink = (0, 0, 0) if sum(col) > 400 else (255, 255, 255)
        for i, ch in enumerate(text):
            g = (ord(ch) if 32 <= ord(ch) < 127 else 63) - 32
            for cx in range(5):
                for cy in range(8):
                    if FONT[g * 5 + cx] >> cy & 1:
                        a, b = left + (2 + 6 * i + cx) * z, top + (2 + cy) * z
                        fill(a, b, a + z, b + z, ink)
    return Image(px, W, H)
