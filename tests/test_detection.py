"""The detection loss, box decoding and mAP."""

import pytest
import vanilla
from vanilla import metrics
from vanilla.train import detection_loss

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
STRIDES = [8.0, 16.0]


def reference(outs, targets, positives):
    """The documented loss written out in float64 PyTorch, given which cells own which object."""
    total, n = 0, len(positives)
    for l, (o, s) in enumerate(zip(outs, STRIDES)):
        want = torch.zeros_like(o[:, 4])
        for (lv, i, y, x), t in positives.items():
            if lv != l:
                continue
            _, c, cx, cy, w, h = targets[t]
            v = o[i, :, y, x]
            px, py = (x + 0.5 + v[0]) * s, (y + 0.5 + v[1]) * s
            pw, ph = 4 * s * v[2].exp(), 4 * s * v[3].exp()
            iw = (torch.minimum(px + pw / 2, torch.tensor(cx + w / 2)) - torch.maximum(px - pw / 2, torch.tensor(cx - w / 2))).clamp(min=0)
            ih = (torch.minimum(py + ph / 2, torch.tensor(cy + h / 2)) - torch.maximum(py - ph / 2, torch.tensor(cy - h / 2))).clamp(min=0)
            iou = iw * ih / (pw * ph + w * h - iw * ih + 1e-9)
            cw = torch.maximum(px + pw / 2, torch.tensor(cx + w / 2)) - torch.minimum(px - pw / 2, torch.tensor(cx - w / 2))
            ch = torch.maximum(py + ph / 2, torch.tensor(cy + h / 2)) - torch.minimum(py - ph / 2, torch.tensor(cy - h / 2))
            a = 4 / np.pi ** 2 * (np.arctan(w / h) - torch.atan(pw / ph)) ** 2
            alpha = (a / (1 - iou + a + 1e-9)).detach()
            ciou = iou - ((px - cx) ** 2 + (py - cy) ** 2) / (cw ** 2 + ch ** 2 + 1e-9) - alpha * a
            total = total + 5 * (1 - ciou)
            want[i, y, x] = iou.detach()
            cls = torch.zeros_like(v[5:])
            cls[int(c)] = 1
            total = total + torch.nn.functional.binary_cross_entropy_with_logits(v[5:], cls, reduction="sum")
        total = total + torch.nn.functional.binary_cross_entropy_with_logits(o[:, 4], want, reduction="sum")
    return total / n


def test_loss_and_gradient():
    r = np.random.default_rng(0)
    a = [r.normal(0, 0.4, size=(2, 8, n, n)).astype("f4") for n in (8, 4)]
    # 14 px: level 0 only. 90 px: level 1 only.
    targets = [(0, 2, 21.0, 30.0, 14.0, 14.0), (1, 0, 33.0, 30.0, 90.0, 90.0)]
    pos = {}
    for t, (im, _, cx, cy, w, h) in enumerate(targets):
        l = t
        s = STRIDES[l]
        for y in range(a[l].shape[2]):
            for x in range(a[l].shape[3]):
                dx, dy = abs(x + 0.5 - cx / s), abs(y + 0.5 - cy / s)
                if (dx < 1.5 and dy < 1.5 and dx * s < w / 2 and dy * s < h / 2) or (x, y) == (int(cx / s), int(cy / s)):
                    pos[(l, im, y, x)] = t
    assert len(pos) > 4
    ours = [vanilla.tensor(v, True) for v in a]
    ref = [torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in a]
    with vanilla.enable_grad():
        loss, parts = detection_loss(ours, STRIDES, [v for t in targets for v in t])
        loss.backward()
    want = reference(ref, targets, pos)
    want.backward()
    assert loss.item() == pytest.approx(want.item(), rel=1e-5)
    assert sum(parts) == pytest.approx(loss.item(), rel=1e-5)
    for o, t in zip(ours, ref):
        assert np.abs(np.array(o.grad) - t.grad.numpy()).max() < 1e-5


def test_no_objects_is_fine():
    o = [vanilla.zeros(1, 6, 4, 4)]
    loss, parts = detection_loss(o, [8.0], [])
    assert loss.item() > 0 and parts[0] == parts[2] == 0


def test_decode_and_suppress():
    a = np.full((1, 7, 8, 8), -9.0, "f4")
    a[0, :4] = 0
    for (y, x), obj, cls in [((4, 4), 5, 0), ((4, 5), 4, 0), ((4, 5), 4, 0), ((1, 1), 3, 1)]:
        a[0, 4, y, x], a[0, 5 + cls, y, x] = obj, 6
    rows = metrics.decode([vanilla.tensor(a)], [8.0], 0.25, 0.45, 10)[0]
    assert [int(r[5]) for r in rows] == [0, 1]              # the neighbour was suppressed
    assert np.allclose(rows[0][:4], [36 - 16, 36 - 16, 36 + 16, 36 + 16])


def test_map_against_pycocotools():
    pytest.importorskip("pycocotools")
    import contextlib
    import io
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    r = np.random.default_rng(7)
    ev, gts, dts = metrics.Evaluator(3), [], []
    for im in range(40):
        truth, det = [], []
        for _ in range(r.integers(0, 7)):
            x, y, w, h = *r.uniform(0, 200, 2), *r.uniform(10, 90, 2)
            c = int(r.integers(3))
            truth.append((c, x, y, x + w, y + h))
            gts.append(dict(id=len(gts) + 1, image_id=im, category_id=c, bbox=[x, y, w, h], area=w * h, iscrowd=0))
            if r.random() < 0.8:
                dx, dy, dw, dh = r.normal(0, 5, 4)
                det.append((x + dx, y + dy, x + w + dx + dw, y + h + dy + dh, float(r.random()), c if r.random() < 0.9 else int(r.integers(3))))
        for _ in range(r.integers(0, 4)):
            x, y, w, h = *r.uniform(0, 200, 2), *r.uniform(10, 90, 2)
            det.append((x, y, x + w, y + h, float(r.random()) * 0.7, int(r.integers(3))))
        ev.add(det, truth)
        dts += [dict(image_id=im, category_id=d[5], bbox=[d[0], d[1], d[2] - d[0], d[3] - d[1]], score=d[4]) for d in det]
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = dict(images=[dict(id=i) for i in range(40)], annotations=gts, categories=[dict(id=c) for c in range(3)])
        coco.createIndex()
        e = COCOeval(coco, coco.loadRes(dts), "bbox")
        e.evaluate()
        e.accumulate()
        e.summarize()
    ours = ev.result()
    assert 0.2 < ours["map50"] < 0.95
    assert ours["map50_95"] == pytest.approx(e.stats[0], abs=2e-3)
    assert ours["map50"] == pytest.approx(e.stats[1], abs=2e-3)
