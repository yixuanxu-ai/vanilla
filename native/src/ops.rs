//! Differentiable ops: the engine's own, plus the ones detectors need that it lacks
//! (padding, slicing, concat, broadcasting arithmetic, upsampling, transposed and
//! deformable convolution).

use crate::{handle, opt, slice, Back, H};
use vanilla_core::autograd::functions as f;
use vanilla_core::kernels::{self, conv::ConvParams, elementwise as ew, pool::PoolParams, Activation};
use vanilla_core::runtime::parallel::{parallel_for, SyncPtr};
use vanilla_core::{Shape, Tensor, Var};

/// Split a tensor around `axis`: (outer, axis length, inner).
fn around(d: &[usize], axis: usize) -> (usize, usize, usize) {
    (d[..axis].iter().product(), d[axis], d[axis + 1..].iter().product())
}

/// Copy a window of a `[n, c, h, w]` map: output pixel (y, x) is input (y + top, x + left),
/// zero where that is outside.
fn window(x: &Tensor, top: isize, left: isize, oh: usize, ow: usize) -> Tensor {
    let d = x.dims();
    let (planes, h, w) = (d[0] * d[1], d[2], d[3]);
    let mut out = Tensor::zeros([d[0], d[1], oh, ow]);
    let (x0, x1) = ((-left).max(0) as usize, (w as isize - left).clamp(0, ow as isize) as usize);
    let src = x.data();
    let op = SyncPtr(out.data_mut().as_mut_ptr());
    parallel_for(planes, |p| {
        for y in 0..oh {
            let sy = y as isize + top;
            if sy < 0 || sy >= h as isize || x1 <= x0 {
                continue;
            }
            let s = (p * h + sy as usize) * w + (x0 as isize + left) as usize;
            // SAFETY: each task writes its own plane.
            let dst = unsafe { std::slice::from_raw_parts_mut(op.get().add((p * oh + y) * ow + x0), x1 - x0) };
            dst.copy_from_slice(&src[s..s + (x1 - x0)]);
        }
    });
    out
}

/// Zero-pad (or crop, for negative values) the two spatial axes.
pub fn pad2d(x: &Var, [t, l, b, r]: [isize; 4]) -> Var {
    if [t, l, b, r] == [0; 4] {
        return x.clone();
    }
    let v = x.value();
    let (h, w) = (v.dim(2), v.dim(3));
    let y = window(&v, -t, -l, (h as isize + t + b) as usize, (w as isize + l + r) as usize);
    Var::from_op(y, vec![x.clone()], Back(move |g: &Tensor, _: &[bool]| vec![Some(window(g, t, l, h, w))]))
}

unsafe fn ipads(p: *const i64) -> [isize; 4] {
    let p = slice(p, 4);
    [p[0] as isize, p[1] as isize, p[2] as isize, p[3] as isize]
}

/// 2-d convolution; `pads` = top, left, bottom, right.
#[no_mangle]
pub unsafe extern "C" fn vn_conv(x: H, w: H, b: H, sh: usize, sw: usize, dh: usize, dw: usize, groups: usize, pads: *const i64) -> H {
    handle(|| {
        let [t, l, bo, r] = ipads(pads);
        let mut p = ConvParams { stride: [1, sh, sw], padding: [0; 3], dilation: [1, dh, dw], groups };
        if t == bo && l == r {
            p.padding = [0, t as usize, l as usize];
            return Ok(f::conv(&*x, &*w, opt(b), p));
        }
        Ok(f::conv(&pad2d(&*x, [t, l, bo, r]), &*w, opt(b), p))
    })
}

/// Transposed convolution, `w: [cin, cout, kh, kw]`: the adjoint of a conv with that weight.
/// The full output is then cropped by `pads`.
#[no_mangle]
pub unsafe extern "C" fn vn_conv_transpose(x: H, w: H, b: H, sh: usize, sw: usize, dh: usize, dw: usize, pads: *const i64) -> H {
    handle(|| {
        let (x, w) = (&*x, &*w);
        let (xv, wv) = (x.value(), w.value());
        let p = ConvParams { stride: [1, sh, sw], padding: [0; 3], dilation: [1, dh, dw], groups: 1 };
        let (d, k) = (xv.dims().to_vec(), wv.dims().to_vec());
        let full = [d[0], k[1], (d[2] - 1) * sh + dh * (k[2] - 1) + 1, (d[3] - 1) * sw + dw * (k[3] - 1) + 1];
        let y = kernels::conv_backward(&Tensor::zeros(full), &wv, &xv, &p, true, false, false).dx.unwrap();
        let mut y = Var::from_op(y, vec![x.clone(), w.clone()], Back(move |g: &Tensor, n: &[bool]| {
            let dx = n[0].then(|| kernels::conv_forward(g, &wv, None, &p));
            // L = <y, g> = <x, conv(g, w)>, so dL/dw is the weight gradient of conv(g, w) at x
            let dw = if n[1] { kernels::conv_backward(g, &wv, &xv, &p, false, true, false).dw } else { None };
            vec![dx, dw]
        }));
        let [t, l, bo, r] = ipads(pads);
        y = pad2d(&y, [-t, -l, -bo, -r]);
        if let Some(b) = opt(b) {
            y = binary(0, &y, &f::reshape(b, &[1, k[1], 1, 1]))?;
        }
        Ok(y)
    })
}

/// Bilinear samples at the taps of a kernel displaced by learned offsets: `[n, c, oh*kh, ow*kw]`.
/// `off: [n, 2*kh*kw, oh, ow]` holds (dy, dx) per tap; samples outside the map read zero.
#[derive(Clone, Copy)]
struct Deform {
    k: [usize; 2],
    s: [usize; 2],
    d: [usize; 2],
    p: [isize; 2],
    o: [usize; 2],
}

impl Deform {
    /// Visit every tap of image `i`: (output y, x in the expanded map, sample y, x, offset index).
    #[inline(always)]
    fn taps(&self, off: &[f32], i: usize, mut f: impl FnMut(usize, usize, f32, f32, usize, usize)) {
        let nk = self.k[0] * self.k[1];
        let plane = self.o[0] * self.o[1];
        for oy in 0..self.o[0] {
            for ox in 0..self.o[1] {
                for t in 0..nk {
                    let (ky, kx) = (t / self.k[1], t % self.k[1]);
                    let iy = (i * 2 * nk + 2 * t) * plane + oy * self.o[1] + ox;
                    let ix = iy + plane;
                    let y = (oy * self.s[0] + ky * self.d[0]) as f32 - self.p[0] as f32 + off[iy];
                    let x = (ox * self.s[1] + kx * self.d[1]) as f32 - self.p[1] as f32 + off[ix];
                    f(oy * self.k[0] + ky, ox * self.k[1] + kx, y, x, iy, ix);
                }
            }
        }
    }
}

/// The four neighbours of (y, x): (index or none, weight, d weight/dy, d weight/dx).
#[inline(always)]
fn corners(y: f32, x: f32, h: usize, w: usize) -> [(usize, f32, f32, f32); 4] {
    let (y0, x0) = (y.floor(), x.floor());
    let (fy, fx) = (y - y0, x - x0);
    let (y0, x0) = (y0 as i64, x0 as i64);
    let at = |yy: i64, xx: i64| if yy >= 0 && xx >= 0 && (yy as usize) < h && (xx as usize) < w { yy as usize * w + xx as usize } else { usize::MAX };
    [
        (at(y0, x0), (1.0 - fy) * (1.0 - fx), -(1.0 - fx), -(1.0 - fy)),
        (at(y0, x0 + 1), (1.0 - fy) * fx, -fx, 1.0 - fy),
        (at(y0 + 1, x0), fy * (1.0 - fx), 1.0 - fx, -fy),
        (at(y0 + 1, x0 + 1), fy * fx, fx, fy),
    ]
}

fn deform_sample(x: &Var, off: &Var, g: Deform) -> Var {
    let (xv, ov) = (x.value(), off.value());
    let (n, c, h, w) = (xv.dim(0), xv.dim(1), xv.dim(2), xv.dim(3));
    let (eh, ew) = (g.o[0] * g.k[0], g.o[1] * g.k[1]);
    let mut out = Tensor::zeros([n, c, eh, ew]);
    let op = SyncPtr(out.data_mut().as_mut_ptr());
    let (xd, od) = (xv.data(), ov.data());
    parallel_for(n, |i| {
        g.taps(od, i, |ey, ex, y, x, _, _| {
            for (idx, wt, _, _) in corners(y, x, h, w) {
                if idx != usize::MAX {
                    for ch in 0..c {
                        // SAFETY: each task writes its own image.
                        unsafe { *op.get().add(((i * c + ch) * eh + ey) * ew + ex) += wt * xd[(i * c + ch) * h * w + idx] };
                    }
                }
            }
        });
    });
    Var::from_op(out, vec![x.clone(), off.clone()], Back(move |dy: &Tensor, need: &[bool]| {
        let mut dx = Tensor::zeros(xv.dims());
        let mut doff = Tensor::zeros(ov.dims());
        let (xp, op) = (SyncPtr(dx.data_mut().as_mut_ptr()), SyncPtr(doff.data_mut().as_mut_ptr()));
        let (xd, od, gd) = (xv.data(), ov.data(), dy.data());
        parallel_for(n, |i| {
            g.taps(od, i, |ey, ex, y, x, iy, ix| {
                let (mut gy, mut gx) = (0.0f32, 0.0f32);
                for (idx, wt, wy, wx) in corners(y, x, h, w) {
                    if idx != usize::MAX {
                        for ch in 0..c {
                            let g = gd[((i * c + ch) * eh + ey) * ew + ex];
                            let at = (i * c + ch) * h * w + idx;
                            gy += g * wy * xd[at];
                            gx += g * wx * xd[at];
                            // SAFETY: each task writes its own image.
                            unsafe { *xp.get().add(at) += g * wt };
                        }
                    }
                }
                // SAFETY: as above.
                unsafe {
                    *op.get().add(iy) += gy;
                    *op.get().add(ix) += gx;
                }
            });
        });
        vec![need[0].then_some(dx), need[1].then_some(doff)]
    }))
}

#[no_mangle]
pub unsafe extern "C" fn vn_deform_conv(x: H, off: H, w: H, b: H, sh: usize, sw: usize, dh: usize, dw: usize, pads: *const i64) -> H {
    handle(|| {
        let (k, o) = ((*w).dims(), (*off).dims());
        let p = ipads(pads);
        if o[1] != 2 * k[2] * k[3] {
            return Err(format!("offsets have {} channels, a {}x{} kernel needs {}", o[1], k[2], k[3], 2 * k[2] * k[3]));
        }
        let g = Deform { k: [k[2], k[3]], s: [sh, sw], d: [dh, dw], p: [p[0], p[1]], o: [o[2], o[3]] };
        let s = deform_sample(&*x, &*off, g);
        Ok(f::conv(&s, &*w, opt(b), ConvParams { stride: [1, k[2], k[3]], padding: [0; 3], dilation: [1; 3], groups: 1 }))
    })
}

#[no_mangle]
pub unsafe extern "C" fn vn_batch_norm(x: H, g: H, b: H, rm: H, rv: H, training: i32, momentum: f32, eps: f32) -> H {
    handle(|| {
        let (mut m, mut v) = ((*rm).value(), (*rv).value());
        let y = f::batch_norm(&*x, opt(g), opt(b), &mut m, &mut v, training != 0, momentum, eps, false);
        if training != 0 {
            (*rm).set_value(m);
            (*rv).set_value(v);
        }
        Ok(y)
    })
}

#[no_mangle]
pub unsafe extern "C" fn vn_act(x: H, kind: i32, alpha: f32) -> H {
    handle(|| {
        let a = match kind {
            0 => Activation::Relu,
            1 => Activation::Relu6,
            2 => Activation::LeakyRelu(alpha),
            3 => Activation::Sigmoid,
            4 => Activation::Tanh,
            5 => Activation::Gelu,
            6 => Activation::Silu,
            _ => return Err(format!("unknown activation {kind}")),
        };
        Ok(f::activation(&*x, a))
    })
}

#[no_mangle]
pub unsafe extern "C" fn vn_pool(x: H, max: i32, kh: usize, kw: usize, sh: usize, sw: usize, ph: usize, pw: usize, ceil: i32) -> H {
    handle(|| {
        let p = PoolParams { kernel: [1, kh, kw], stride: [1, sh, sw], padding: [0, ph, pw], ceil_mode: ceil != 0, count_include_pad: false };
        Ok(if max != 0 { f::max_pool(&*x, p) } else { f::avg_pool(&*x, p) })
    })
}

#[no_mangle]
pub unsafe extern "C" fn vn_global_avg_pool(x: H) -> H {
    handle(|| Ok(f::global_avg_pool(&*x)))
}

/// Nearest-neighbour upsampling by whole factors.
#[no_mangle]
pub unsafe extern "C" fn vn_upsample(x: H, fh: usize, fw: usize) -> H {
    handle(|| {
        let v = (*x).value();
        let (n, c, h, w) = (v.dim(0), v.dim(1), v.dim(2), v.dim(3));
        let (oh, ow) = (h * fh, w * fw);
        let mut out = Tensor::empty([n, c, oh, ow]);
        let op = SyncPtr(out.data_mut().as_mut_ptr());
        let src = v.data();
        parallel_for(n * c, |p| {
            // SAFETY: each task writes its own plane.
            let o = unsafe { std::slice::from_raw_parts_mut(op.get().add(p * oh * ow), oh * ow) };
            for y in 0..h {
                let row = &src[(p * h + y) * w..(p * h + y + 1) * w];
                let first = y * fh * ow;
                for (x, v) in row.iter().enumerate() {
                    o[first + x * fw..first + (x + 1) * fw].fill(*v);
                }
                for r in 1..fh {
                    o.copy_within(first..first + ow, first + r * ow);
                }
            }
        });
        Ok(Var::from_op(out, vec![(*x).clone()], Back(move |g: &Tensor, _: &[bool]| {
            let mut dx = Tensor::empty([n, c, h, w]);
            let dp = SyncPtr(dx.data_mut().as_mut_ptr());
            let gd = g.data();
            parallel_for(n * c, |p| {
                for y in 0..h {
                    for x in 0..w {
                        let mut s = 0.0;
                        for a in 0..fh {
                            let r = p * oh * ow + (y * fh + a) * ow + x * fw;
                            s += gd[r..r + fw].iter().sum::<f32>();
                        }
                        // SAFETY: each task writes its own plane.
                        unsafe { *dp.get().add((p * h + y) * w + x) = s };
                    }
                }
            });
            vec![Some(dx)]
        })))
    })
}

#[no_mangle]
pub unsafe extern "C" fn vn_concat(xs: *const H, n: usize, axis: usize) -> H {
    handle(|| {
        let xs: Vec<Var> = slice(xs, n).iter().map(|h| (**h).clone()).collect();
        let vs: Vec<Tensor> = xs.iter().map(|x| x.value()).collect();
        let mut d = vs[0].dims().to_vec();
        for v in &vs[1..] {
            if v.ndim() != d.len() || (0..d.len()).any(|i| i != axis && v.dims()[i] != d[i]) {
                return Err(format!("cannot concatenate {:?} and {:?} on axis {axis}", vs[0].dims(), v.dims()));
            }
        }
        let lens: Vec<usize> = vs.iter().map(|v| v.dims()[axis]).collect();
        d[axis] = lens.iter().sum();
        let (outer, total, inner) = around(&d, axis);
        let mut out = Tensor::empty(&d[..]);
        let o = out.data_mut();
        let mut at = 0;
        for (v, &l) in vs.iter().zip(&lens) {
            for i in 0..outer {
                let dst = (i * total + at) * inner;
                o[dst..dst + l * inner].copy_from_slice(&v.data()[i * l * inner..(i + 1) * l * inner]);
            }
            at += l;
        }
        Ok(Var::from_op(out, xs, Back(move |g: &Tensor, need: &[bool]| {
            let mut at = 0;
            lens.iter().zip(need).map(|(&l, &n)| {
                let start = at;
                at += l;
                n.then(|| take(g, axis, start, start + l))
            }).collect()
        })))
    })
}

fn take(x: &Tensor, axis: usize, a: usize, b: usize) -> Tensor {
    let mut d = x.dims().to_vec();
    let (outer, total, inner) = around(&d, axis);
    d[axis] = b - a;
    let mut out = Tensor::empty(&d[..]);
    let w = (b - a) * inner;
    for (i, o) in out.data_mut().chunks_exact_mut(w).enumerate().take(outer) {
        let s = (i * total + a) * inner;
        o.copy_from_slice(&x.data()[s..s + w]);
    }
    out
}

/// `x[.., a..b, ..]` on `axis`.
#[no_mangle]
pub unsafe extern "C" fn vn_slice(x: H, axis: usize, a: usize, b: usize) -> H {
    handle(|| {
        let v = (*x).value();
        let d = v.dims().to_vec();
        if axis >= d.len() || a >= b || b > d[axis] {
            return Err(format!("slice {a}..{b} on axis {axis} of {d:?}"));
        }
        Ok(Var::from_op(take(&v, axis, a, b), vec![(*x).clone()], Back(move |g: &Tensor, _: &[bool]| {
            let (outer, total, inner) = around(&d, axis);
            let mut dx = Tensor::zeros(&d[..]);
            let w = (b - a) * inner;
            for i in 0..outer {
                let s = (i * total + a) * inner;
                dx.data_mut()[s..s + w].copy_from_slice(&g.data()[i * w..(i + 1) * w]);
            }
            vec![Some(dx)]
        })))
    })
}

/// Sum `g` down to `d` (undoes broadcasting).
fn unbroadcast(g: Tensor, d: &[usize]) -> Tensor {
    if g.dims() == d {
        return g;
    }
    let gd = g.dims().to_vec();
    let off = gd.len() - d.len();
    let mut strides = vec![0usize; gd.len()];
    let mut s = 1;
    for i in (0..d.len()).rev() {
        strides[off + i] = if d[i] == 1 { 0 } else { s };
        s *= d[i];
    }
    let mut sums = vec![0.0f64; d.iter().product()];
    let inner = *gd.last().unwrap();
    let last = *strides.last().unwrap();
    let mut idx = vec![0usize; gd.len()];
    for row in g.data().chunks_exact(inner) {
        let base: usize = idx.iter().zip(&strides).map(|(i, s)| i * s).sum();
        for (j, v) in row.iter().enumerate() {
            sums[base + j * last] += *v as f64;
        }
        for ax in (0..gd.len() - 1).rev() {
            idx[ax] += 1;
            if idx[ax] < gd[ax] {
                break;
            }
            idx[ax] = 0;
        }
    }
    Tensor::from_vec(sums.into_iter().map(|v| v as f32).collect(), d)
}

/// 0 add, 1 sub, 2 mul, 3 div, with broadcasting.
pub fn binary(op: i32, a: &Var, b: &Var) -> Result<Var, String> {
    let (av, bv) = (a.value(), b.value());
    if Shape::broadcast(&av.shape(), &bv.shape()).is_none() {
        return Err(format!("shapes {:?} and {:?} do not match", av.dims(), bv.dims()));
    }
    let y = match op {
        0 => ew::add(&av, &bv),
        1 => ew::sub(&av, &bv),
        2 => ew::mul(&av, &bv),
        3 => ew::div(&av, &bv),
        _ => return Err("unknown op".into()),
    };
    Ok(Var::from_op(y, vec![a.clone(), b.clone()], Back(move |g: &Tensor, n: &[bool]| {
        let da = n[0].then(|| unbroadcast(match op {
            0 | 1 => g.clone(),
            2 => ew::mul(g, &bv),
            _ => ew::div(g, &bv),
        }, av.dims()));
        let db = n[1].then(|| unbroadcast(match op {
            0 => g.clone(),
            1 => ew::scale(g, -1.0),
            2 => ew::mul(g, &av),
            _ => ew::scale(&ew::div(&ew::mul(g, &av), &ew::mul(&bv, &bv)), -1.0),
        }, bv.dims()));
        vec![da, db]
    })))
}

#[no_mangle]
pub unsafe extern "C" fn vn_binary(op: i32, a: H, b: H) -> H {
    handle(|| binary(op, &*a, &*b))
}

#[no_mangle]
pub unsafe extern "C" fn vn_linear(x: H, w: H, b: H) -> H {
    handle(|| Ok(f::linear(&*x, &*w, opt(b))))
}

#[no_mangle]
pub unsafe extern "C" fn vn_reshape(x: H, dims: *const usize, nd: usize) -> H {
    handle(|| Ok(f::reshape(&*x, slice(dims, nd))))
}

#[no_mangle]
pub unsafe extern "C" fn vn_dropout(x: H, p: f32, training: i32) -> H {
    handle(|| Ok(f::dropout(&*x, p, training != 0)))
}

#[no_mangle]
pub unsafe extern "C" fn vn_sum(x: H) -> H {
    handle(|| Ok(f::sum(&*x)))
}

#[no_mangle]
pub unsafe extern "C" fn vn_mean(x: H) -> H {
    handle(|| Ok(f::mean(&*x)))
}
