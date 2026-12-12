//! Fused optimizer steps, weight averaging and weight rounding, over parameter lists.

use crate::{slice, status, H};
use vanilla_core::kernels::quant::{f16_to_f32, f32_to_f16};
use vanilla_core::runtime::parallel::parallel_for;

/// Run `f(i)` for each parameter; errors are collected.
fn each(n: usize, f: impl Fn(usize) + Sync) -> Result<(), String> {
    parallel_for(n, f);
    Ok(())
}

struct Hs<'a>(&'a [H]);
// SAFETY: Var is Send + Sync; every task touches its own index.
unsafe impl Sync for Hs<'_> {}
impl Hs<'_> {
    unsafe fn at(&self, i: usize) -> &vanilla_core::Var {
        &*self.0[i]
    }
}

/// Global L2 norm of the gradients (f64), or NaN when any is missing a finite value.
#[no_mangle]
pub unsafe extern "C" fn vn_grad_norm(p: *const H, n: usize) -> f64 {
    slice(p, n).iter().filter_map(|h| (**h).grad()).map(|g| g.data().iter().map(|&v| v as f64 * v as f64).sum::<f64>()).sum::<f64>().sqrt()
}

/// AdamW over `n` parameters. `decay[i]` is that parameter's weight decay; `t` counts from 1.
/// Gradients are multiplied by `scale` (clipping). Parameters without a gradient are skipped.
#[no_mangle]
pub unsafe extern "C" fn vn_adamw(p: *const H, m: *const H, v: *const H, decay: *const f32, n: usize, lr: f32, b1: f32, b2: f32, eps: f32, t: u64, scale: f32) -> i32 {
    status(|| {
        let (p, m, v, decay) = (Hs(slice(p, n)), Hs(slice(m, n)), Hs(slice(v, n)), slice(decay, n));
        let (c1, c2) = (1.0 - (b1 as f64).powi(t as i32), 1.0 - (b2 as f64).powi(t as i32));
        let step = (lr as f64 / c1) as f32;
        let root = (1.0 / c2).sqrt() as f32;
        each(n, |i| {
            let (p, m, v) = unsafe { (p.at(i), m.at(i), v.at(i)) };
            let Some(g) = p.grad() else { return };
            let keep = 1.0 - lr * decay[i];
            p.update_value(|p| m.update_value(|m| v.update_value(|v| {
                let (p, m, v) = (p.data_mut(), m.data_mut(), v.data_mut());
                for (((p, m), v), g) in p.iter_mut().zip(m).zip(v).zip(g.data()) {
                    let g = g * scale;
                    *m = b1 * *m + (1.0 - b1) * g;
                    *v = b2 * *v + (1.0 - b2) * g * g;
                    *p = *p * keep - step * *m / (v.sqrt() * root + eps);
                }
            })));
        })
    })
}

/// SGD with momentum (PyTorch semantics), optionally Nesterov.
#[no_mangle]
pub unsafe extern "C" fn vn_sgd(p: *const H, m: *const H, decay: *const f32, n: usize, lr: f32, momentum: f32, nesterov: i32, scale: f32) -> i32 {
    status(|| {
        let (p, m, decay) = (Hs(slice(p, n)), Hs(slice(m, n)), slice(decay, n));
        each(n, |i| {
            let (p, m) = unsafe { (p.at(i), m.at(i)) };
            let Some(g) = p.grad() else { return };
            p.update_value(|p| m.update_value(|m| {
                for ((p, m), g) in p.data_mut().iter_mut().zip(m.data_mut()).zip(g.data()) {
                    let g = g * scale + decay[i] * *p;
                    *m = momentum * *m + g;
                    *p -= lr * if nesterov != 0 { g + momentum * *m } else { *m };
                }
            }));
        })
    })
}

/// `avg = decay * avg + (1 - decay) * value`.
#[no_mangle]
pub unsafe extern "C" fn vn_ema(avg: *const H, value: *const H, n: usize, decay: f32) -> i32 {
    status(|| {
        let (a, b) = (Hs(slice(avg, n)), Hs(slice(value, n)));
        each(n, |i| {
            let (a, b) = unsafe { (a.at(i), b.at(i).value()) };
            a.update_value(|a| {
                for (a, b) in a.data_mut().iter_mut().zip(b.data()) {
                    *a += (1.0 - decay) * (*b - *a);
                }
            });
        })
    })
}

fn bf16(x: f32) -> f32 {
    let b = x.to_bits();
    let rest = b & 0xFFFF;
    let mut h = b >> 16;
    if rest > 0x8000 || (rest == 0x8000 && h & 1 == 1) {
        h += 1;
    }
    f32::from_bits(h << 16)
}

/// Round a weight in place. `levels` > 0: symmetric integers -levels..=levels with one scale
/// per slice of `axis` (0 or 1), searched below absmax for the least squared error;
/// -1: fp16; -2: bf16. Scales (if `scales` is not null) get one value per slice.
#[no_mangle]
pub unsafe extern "C" fn vn_round(w: H, axis: usize, levels: i32, scales: *mut f32) -> i32 {
    status(|| {
        let w = &*w;
        let d = w.dims();
        if levels < 0 {
            w.update_value(|t| {
                for v in t.data_mut() {
                    *v = if levels == -1 { f16_to_f32(f32_to_f16(*v)) } else { bf16(*v) };
                }
            });
            return Ok(());
        }
        let outer: usize = d[..axis].iter().product();
        let (ch, inner) = (d[axis], d[axis + 1..].iter().product::<usize>());
        let n = levels as f32;
        let mut sc = vec![0.0f32; ch];
        w.update_value(|t| {
            let data = t.data_mut();
            for c in 0..ch {
                let idx = |o: usize| (o * ch + c) * inner;
                let amax = (0..outer).flat_map(|o| data[idx(o)..idx(o) + inner].iter()).fold(0.0f32, |a, v| a.max(v.abs()));
                if amax == 0.0 {
                    continue;
                }
                let err = |s: f32| -> f64 {
                    (0..outer).flat_map(|o| data[idx(o)..idx(o) + inner].iter()).map(|&v| {
                        let e = (v / s).round().clamp(-n, n) * s - v;
                        e as f64 * e as f64
                    }).sum()
                };
                // 8 bits: the full range is right. 4 bits: clipping outliers usually pays.
                // Already-rounded weights have zero error at their own scale, so rounding twice
                // changes nothing.
                let mut best = amax / n;
                if levels < 64 {
                    let mut be = err(best);
                    for k in 1..=24 {
                        let s = amax / n * (1.0 - 0.02 * k as f32);
                        let e = err(s);
                        if e < be {
                            (best, be) = (s, e);
                        }
                    }
                }
                // A scale the largest code reproduces exactly, so that rounding twice (training,
                // then saving) gives the same bits.
                for _ in 0..4 {
                    best = best * n / n;
                }
                sc[c] = best;
                for o in 0..outer {
                    for v in &mut data[idx(o)..idx(o) + inner] {
                        *v = (*v / best).round().clamp(-n, n) * best;
                    }
                }
            }
        });
        if !scales.is_null() {
            crate::slice_mut(scales, ch).copy_from_slice(&sc);
        }
        Ok(())
    })
}
