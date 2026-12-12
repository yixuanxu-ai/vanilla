"""Detection quality: mAP the COCO way (greedy matching, 101-point interpolation)."""

from . import _native as N

THRESHOLDS = [0.5 + 0.05 * i for i in range(10)]


class Evaluator:
    """Feed it every picture's detections and true boxes, then ask for the result.

    Boxes are (x1, y1, x2, y2) in any one coordinate system per picture.
    """

    def __init__(self, classes):
        self.classes = classes
        self.found = [[] for _ in range(classes)]      # (score, matched at each threshold)
        self.truth = [0] * classes
        self.images = 0

    def add(self, detections, truth):
        """detections: rows (x1, y1, x2, y2, score, class), truth: rows (class, x1, y1, x2, y2)."""
        self.images += 1
        det, gt = {}, {}
        for d in detections:
            det.setdefault(int(d[5]), []).append(d)
        for c, *b in truth:
            gt.setdefault(c, []).append(b)
            self.truth[c] += 1
        for c, ds in det.items():
            ds.sort(key=lambda d: -d[4])
            gs, nt = gt.get(c, []), len(THRESHOLDS)
            tp = (N.U8 * (len(ds) * nt))()
            if gs:
                N.lib.vn_match(N.floats([v for d in ds for v in d[:4]]), len(ds), N.floats([v for g in gs for v in g]), len(gs),
                               N.floats([t - 1e-6 for t in THRESHOLDS]), nt, tp)
            self.found[c] += [(d[4], bytes(tp[i * nt:(i + 1) * nt])) for i, d in enumerate(ds)]

    def _ap(self, rows, truth, t):
        """Average precision of one class at one threshold."""
        hit, prec, rec = 0, [], []
        for i, (_, m) in enumerate(rows, 1):
            hit += m[t]
            prec.append(hit / i)
            rec.append(hit / truth)
        for i in range(len(prec) - 2, -1, -1):
            prec[i] = max(prec[i], prec[i + 1])
        total, j = 0.0, 0
        for k in range(101):
            while j < len(rec) and rec[j] < k / 100:
                j += 1
            total += prec[j] if j < len(rec) else 0.0
        return total / 101

    def result(self):
        """mAP over the classes that occur; precision, recall and F1 at the score where F1 (IoU 0.5) is best."""
        per, pool = {}, []
        for c in range(self.classes):
            rows = sorted(self.found[c], key=lambda r: -r[0])
            pool += rows
            if self.truth[c]:
                aps = [self._ap(rows, self.truth[c], t) for t in range(len(THRESHOLDS))]
                per[c] = {"map50": aps[0], "map50_95": sum(aps) / len(aps), "objects": self.truth[c]}
        pool.sort(key=lambda r: -r[0])
        n, hit, best = sum(self.truth), 0, (0.0, 0.0, 0.0, 0.0)
        for i, (score, m) in enumerate(pool, 1):
            hit += m[0]
            if i < len(pool) and pool[i][0] == score:
                continue
            f1 = 2 * hit / (i + n)
            if f1 > best[0]:
                best = (f1, hit / i, hit / n if n else 0.0, score)
        k = len(per) or 1
        return {"map50": sum(p["map50"] for p in per.values()) / k, "map50_95": sum(p["map50_95"] for p in per.values()) / k,
                "precision": best[1], "recall": best[2], "f1": best[0], "confidence": best[3], "images": self.images, "per_class": per}


def decode(outputs, strides, conf, iou, max_det):
    """Per picture: rows (x1, y1, x2, y2, score, class) in input pixels, best first."""
    n = outputs[0].shape[0]
    out, counts = (N.F * (n * max_det * 6))(), (N.C.c_int64 * n)()
    N.check(N.lib.vn_detect_decode(N.handles([o._h for o in outputs]), N.floats(strides), len(outputs), conf, iou, max_det, out, counts))
    return [[tuple(out[(i * max_det + j) * 6:(i * max_det + j + 1) * 6]) for j in range(counts[i])] for i in range(n)]
