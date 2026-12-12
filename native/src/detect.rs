//! The detection head's maths: box decoding, the training loss with its exact gradient,
//! non-maximum suppression, and matching detections to ground truth for mAP.
//!
//! A level with stride `s` predicts `5 + classes` values per cell: tx, ty, tw, th, objectness,
//! classes. Cell (gx, gy) decodes to
//!   centre = (g + 0.5 + t) * s,   size = exp(t) * BASE * s.

use crate::{guard, handle, slice, slice_mut, Back, H};
use vanilla_core::{Tensor, Var};

const BASE: f32 = 4.0;
/// Size (in strides) a level is best at; a level also takes objects up to 2x away from it.
const IDEAL: f32 = 5.0;
/// Cells within this many strides of the object's centre (and inside its box) are positive.
const RADIUS: f32 = 1.5;
const MAX_T: f32 = 6.0;

fn sigmoid(x: f32) -> f32 {
    vanilla_core::kernels::activation::sigmoid_f32(x)
}

/// A value with its gradient with respect to the four box outputs.
#[derive(Clone, Copy)]
struct D(f64, [f64; 4]);

impl D {
    fn c(v: f64) -> D {
        D(v, [0.0; 4])
    }
    fn map2(self, o: D, v: f64, a: f64, b: f64) -> D {
        D(v, std::array::from_fn(|i| a * self.1[i] + b * o.1[i]))
    }
    fn max(self, o: D) -> D {
        if self.0 >= o.0 { self } else { o }
    }
    fn min(self, o: D) -> D {
        if self.0 <= o.0 { self } else { o }
    }
    fn atan(self) -> D {
        let k = 1.0 / (1.0 + self.0 * self.0);
        D(self.0.atan(), self.1.map(|g| g * k))
    }
}
impl std::ops::Add for D {
    type Output = D;
    fn add(self, o: D) -> D {
        self.map2(o, self.0 + o.0, 1.0, 1.0)
    }
}
impl std::ops::Sub for D {
    type Output = D;
    fn sub(self, o: D) -> D {
        self.map2(o, self.0 - o.0, 1.0, -1.0)
    }
}
impl std::ops::Mul for D {
    type Output = D;
    fn mul(self, o: D) -> D {
        self.map2(o, self.0 * o.0, o.0, self.0)
    }
}
impl std::ops::Div for D {
    type Output = D;
    fn div(self, o: D) -> D {
        self.map2(o, self.0 / o.0, 1.0 / o.0, -self.0 / (o.0 * o.0))
    }
}

/// Complete IoU between a decoded cell and a target box (cx, cy, w, h); returns (iou, ciou).
fn ciou(t: [f32; 4], gx: f32, gy: f32, s: f32, b: [f32; 4]) -> (f64, D) {
    let var = |i: usize, v: f64, g: f64| {
        let mut d = [0.0; 4];
        d[i] = g;
        D(v, d)
    };
    let s = s as f64;
    let size = |i: usize| {
        let c = t[i].clamp(-MAX_T, MAX_T);
        let v = (c as f64).exp() * BASE as f64 * s;
        var(i, v, if c == t[i] { v } else { 0.0 })
    };
    let (cx, cy) = (var(0, (gx as f64 + 0.5 + t[0] as f64) * s, s), var(1, (gy as f64 + 0.5 + t[1] as f64) * s, s));
    let (w, h) = (size(2), size(3));
    let [bx, by, bw, bh] = b.map(|v| D::c(v as f64));
    let half = D::c(0.5);
    let (x1, x2, y1, y2) = (cx - w * half, cx + w * half, cy - h * half, cy + h * half);
    let (gx1, gx2, gy1, gy2) = (bx - bw * half, bx + bw * half, by - bh * half, by + bh * half);
    let zero = D::c(0.0);
    let iw = (x2.min(gx2) - x1.max(gx1)).max(zero);
    let ih = (y2.min(gy2) - y1.max(gy1)).max(zero);
    let inter = iw * ih;
    let iou = inter / (w * h + bw * bh - inter + D::c(1e-9));
    let (cw, ch) = (x2.max(gx2) - x1.min(gx1), y2.max(gy2) - y1.min(gy1));
    let diag = cw * cw + ch * ch + D::c(1e-9);
    let (dx, dy) = (cx - bx, cy - by);
    let da = (bw / bh).atan() - (w / h).atan();
    let v = D::c(4.0 / (std::f64::consts::PI * std::f64::consts::PI)) * da * da;
    // alpha is treated as a constant, as in the CIoU paper
    let alpha = D::c(v.0 / (1.0 - iou.0 + v.0 + 1e-9));
    (iou.0, iou - (dx * dx + dy * dy) / diag - alpha * v)
}

/// Binary cross-entropy on a logit and its derivative.
fn bce(x: f32, y: f32) -> (f64, f32) {
    let x64 = x as f64;
    (x64.max(0.0) - x64 * y as f64 + (-x64.abs()).exp().ln_1p(), sigmoid(x) - y)
}

/// The loss over every level. `targets`: n x 6 (image, class, cx, cy, w, h) in input pixels.
/// Writes box, objectness and class parts to `parts` and returns their weighted sum.
#[no_mangle]
pub unsafe extern "C" fn vn_detect_loss(outs: *const H, strides: *const f32, levels: usize, targets: *const f32, nt: usize, parts: *mut f64) -> H {
    handle(|| {
        let outs: Vec<Var> = slice(outs, levels).iter().map(|h| (**h).clone()).collect();
        let vals: Vec<Tensor> = outs.iter().map(|o| o.value()).collect();
        let strides = slice(strides, levels);
        let targets = slice(targets, nt * 6);
        let (n, ch) = (vals[0].dim(0), vals[0].dim(1));
        let nc = ch - 5;

        // Assign cells to objects; a contested cell goes to the smaller object.
        let mut owner: Vec<Vec<u32>> = vals.iter().map(|v| vec![u32::MAX; n * v.dim(2) * v.dim(3)]).collect();
        let area = |t: usize| targets[t * 6 + 4] * targets[t * 6 + 5];
        for t in 0..nt {
            let [im, c, cx, cy, w, h]: [f32; 6] = targets[t * 6..t * 6 + 6].try_into().unwrap();
            if im < 0.0 || im as usize >= n || c < 0.0 || c as usize >= nc || !(w > 0.0 && h > 0.0) {
                return Err(format!("bad target: image {im}, class {c}, size {w}x{h} (batch {n}, {nc} classes)"));
            }
            let fit = |l: usize| ((w * h).sqrt() / (IDEAL * strides[l])).log2().abs();
            let best = (0..levels).min_by(|&a, &b| fit(a).total_cmp(&fit(b))).unwrap();
            for l in (0..levels).filter(|&l| l == best || fit(l) <= 1.0) {
                let (s, fh, fw) = (strides[l], vals[l].dim(2), vals[l].dim(3));
                let (gx, gy) = (cx / s, cy / s);
                let (ix, iy) = ((gx as usize).min(fw - 1), (gy as usize).min(fh - 1));
                for y in iy.saturating_sub(2)..(iy + 3).min(fh) {
                    for x in ix.saturating_sub(2)..(ix + 3).min(fw) {
                        let (dx, dy) = ((x as f32 + 0.5 - gx).abs(), (y as f32 + 0.5 - gy).abs());
                        let inside = dx < RADIUS && dy < RADIUS && dx * s < w / 2.0 && dy * s < h / 2.0;
                        if inside || (x, y) == (ix, iy) {
                            let o = &mut owner[l][(im as usize * fh + y) * fw + x];
                            if *o == u32::MAX || area(t) < area(*o as usize) {
                                *o = t as u32;
                            }
                        }
                    }
                }
            }
        }
        let npos = owner.iter().flatten().filter(|&&o| o != u32::MAX).count().max(1) as f64;
        let (mut lb, mut lo, mut lc) = (0.0f64, 0.0f64, 0.0f64);
        const BOX: f64 = 5.0;
        let mut grads = Vec::new();
        for l in 0..levels {
            let v = &vals[l];
            let (fh, fw) = (v.dim(2), v.dim(3));
            let plane = fh * fw;
            let mut g = Tensor::zeros(v.dims());
            let (d, gd) = (v.data(), g.data_mut());
            for i in 0..n {
                let at = |c: usize, p: usize| (i * ch + c) * plane + p;
                for p in 0..plane {
                    let o = owner[l][i * plane + p];
                    let mut want = 0.0f32;
                    if o != u32::MAX {
                        let t = &targets[o as usize * 6..o as usize * 6 + 6];
                        let (iou, c) = ciou([d[at(0, p)], d[at(1, p)], d[at(2, p)], d[at(3, p)]], (p % fw) as f32, (p / fw) as f32, strides[l], [t[2], t[3], t[4], t[5]]);
                        lb += BOX * (1.0 - c.0);
                        for k in 0..4 {
                            gd[at(k, p)] = (-BOX * c.1[k] / npos) as f32;
                        }
                        want = iou.clamp(0.0, 1.0) as f32;
                        for k in 0..nc {
                            let (e, de) = bce(d[at(5 + k, p)], (k == t[1] as usize) as u8 as f32);
                            lc += e;
                            gd[at(5 + k, p)] = (de as f64 / npos) as f32;
                        }
                    }
                    let (e, de) = bce(d[at(4, p)], want);
                    lo += e;
                    gd[at(4, p)] = (de as f64 / npos) as f32;
                }
            }
            grads.push(g);
        }
        let total = (lb + lo + lc) / npos;
        if !parts.is_null() {
            slice_mut(parts, 3).copy_from_slice(&[lb / npos, lo / npos, lc / npos]);
        }
        Ok(Var::from_op(Tensor::scalar(total as f32), outs, Back(move |g: &Tensor, need: &[bool]| {
            let k = g.item();
            grads.iter().zip(need).map(|(g, &n)| n.then(|| if k == 1.0 { g.clone() } else { vanilla_core::kernels::elementwise::scale(g, k) })).collect()
        })))
    })
}

fn iou(a: &[f32], b: &[f32]) -> f32 {
    let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let i = iw * ih;
    let u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i;
    if u > 0.0 { i / u } else { 0.0 }
}

/// Decode, threshold and suppress. Per image at most `max_det` rows of
/// (x1, y1, x2, y2, score, class) go to `out` (`[n, max_det, 6]`), their number to `counts`.
#[no_mangle]
pub unsafe extern "C" fn vn_detect_decode(outs: *const H, strides: *const f32, levels: usize, conf: f32, iou_thr: f32, max_det: usize, out: *mut f32, counts: *mut i64) -> i32 {
    guard(|| {
        let vals: Vec<Tensor> = slice(outs, levels).iter().map(|h| (**h).value()).collect();
        let strides = slice(strides, levels);
        let (n, ch) = (vals[0].dim(0), vals[0].dim(1));
        let out = slice_mut(out, n * max_det * 6);
        let counts = slice_mut(counts, n);
        for i in 0..n {
            let mut cand: Vec<[f32; 6]> = Vec::new();
            for (v, &s) in vals.iter().zip(strides) {
                let (fh, fw, d) = (v.dim(2), v.dim(3), v.data());
                let plane = fh * fw;
                for p in 0..plane {
                    let at = |c: usize| d[(i * ch + c) * plane + p];
                    let obj = sigmoid(at(4));
                    if obj < conf {
                        continue;
                    }
                    let (cx, cy) = (((p % fw) as f32 + 0.5 + at(0)) * s, ((p / fw) as f32 + 0.5 + at(1)) * s);
                    let (w, h) = (at(2).clamp(-MAX_T, MAX_T).exp() * BASE * s, at(3).clamp(-MAX_T, MAX_T).exp() * BASE * s);
                    for c in 5..ch {
                        let score = obj * sigmoid(at(c));
                        if score >= conf {
                            cand.push([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0, score, (c - 5) as f32]);
                        }
                    }
                }
            }
            cand.sort_by(|a, b| b[4].total_cmp(&a[4]));
            cand.truncate(10_000);
            let mut keep: Vec<[f32; 6]> = Vec::new();
            for c in cand {
                if keep.len() == max_det {
                    break;
                }
                if c.iter().all(|v| v.is_finite()) && keep.iter().all(|k| k[5] != c[5] || iou(k, &c) <= iou_thr) {
                    keep.push(c);
                }
            }
            counts[i] = keep.len() as i64;
            for (j, k) in keep.iter().enumerate() {
                out[(i * max_det + j) * 6..][..6].copy_from_slice(k);
            }
        }
        Ok(())
    })
    .map_or(-1, |_| 0)
}

/// COCO-style greedy matching of one image's detections of one class (sorted by score) to its
/// ground truth, at each IoU threshold. `tp[d * nthr + t]` becomes 1 for a match.
#[no_mangle]
pub unsafe extern "C" fn vn_match(det: *const f32, nd: usize, gt: *const f32, ng: usize, thr: *const f32, nthr: usize, tp: *mut u8) {
    let (det, gt, thr, tp) = (slice(det, nd * 4), slice(gt, ng * 4), slice(thr, nthr), slice_mut(tp, nd * nthr));
    let ious: Vec<f32> = det.chunks_exact(4).flat_map(|d| gt.chunks_exact(4).map(move |g| iou(d, g))).collect();
    for (t, &th) in thr.iter().enumerate() {
        let mut used = vec![false; ng];
        for d in 0..nd {
            let best = (0..ng).filter(|&g| !used[g] && ious[d * ng + g] >= th).max_by(|&a, &b| ious[d * ng + a].total_cmp(&ious[d * ng + b]));
            tp[d * nthr + t] = best.is_some() as u8;
            if let Some(g) = best {
                used[g] = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ciou_gradient_matches_finite_differences() {
        for (t, b) in [([0.1f32, -0.2, 0.3, -0.1], [50.0f32, 44.0, 40.0, 28.0]), ([0.4, 0.3, -0.5, 0.2], [60.0, 70.0, 12.0, 60.0])] {
            let f = |t: [f32; 4]| ciou(t, 5.0, 5.0, 8.0, b);
            // numeric gradient of iou - rho - alpha0 * v, with alpha held at its value here
            let (_, c) = f(t);
            for i in 0..4 {
                let h = 1e-2f32;
                let (mut a, mut z) = (t, t);
                a[i] += h;
                z[i] -= h;
                let num = (f(a).1 .0 - f(z).1 .0) / (2.0 * h as f64);
                assert!((num - c.1[i]).abs() < 0.03 + 0.05 * num.abs(), "{i}: {num} vs {}", c.1[i]);
            }
        }
    }

    #[test]
    fn a_perfect_box_has_no_box_loss() {
        // cell (5,5), stride 8: centre 44, size 32
        let (iou, c) = ciou([0.0; 4], 5.0, 5.0, 8.0, [44.0, 44.0, 32.0, 32.0]);
        assert!((iou - 1.0).abs() < 1e-6 && (c.0 - 1.0).abs() < 1e-6);
    }
}
