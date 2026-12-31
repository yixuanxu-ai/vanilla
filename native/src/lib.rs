//! C ABI over vanilla-core for the `vanilla` Python package (loaded with ctypes).
//!
//! Conventions: tensors are opaque `*mut Var` handles owned by the caller and released with
//! `vn_free`. Functions returning a handle return null on error, functions returning `i32`
//! return -1; the message is then in `vn_last_error`. No panic ever crosses the boundary.
#![allow(clippy::missing_safety_doc, clippy::too_many_arguments, clippy::needless_range_loop)]

mod detect;
mod images;
mod model;
mod ops;
mod optim;
mod plan;

use std::cell::{Cell, RefCell};
use std::ffi::{c_char, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use vanilla_core::autograd::{self, Backward};
use vanilla_core::tensor::rng;
use vanilla_core::{Tensor, Var};

pub type H = *mut Var;

thread_local! {
    static ERR: RefCell<CString> = RefCell::new(CString::default());
    static GRAD: Cell<bool> = const { Cell::new(false) };
}

pub fn set_err(m: &str) {
    ERR.with(|e| *e.borrow_mut() = CString::new(m.replace('\0', " ")).unwrap());
}

/// Run `f`, turning errors and panics into `None` plus a message.
pub fn guard<T>(f: impl FnOnce() -> Result<T, String>) -> Option<T> {
    let run = || if GRAD.with(|g| g.get()) { f() } else { autograd::no_grad(f) };
    match catch_unwind(AssertUnwindSafe(run)) {
        Ok(Ok(v)) => Some(v),
        Ok(Err(e)) => {
            set_err(&e);
            None
        }
        Err(p) => {
            let m = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
            set_err(&m.unwrap_or_else(|| "internal engine error".into()));
            None
        }
    }
}

pub fn handle(f: impl FnOnce() -> Result<Var, String>) -> H {
    guard(f).map_or(std::ptr::null_mut(), |v| Box::into_raw(Box::new(v)))
}

pub fn status(f: impl FnOnce() -> Result<(), String>) -> i32 {
    guard(f).map_or(-1, |_| 0)
}

pub unsafe fn slice<'a, T>(p: *const T, n: usize) -> &'a [T] {
    if n == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(p, n)
    }
}

pub unsafe fn slice_mut<'a, T>(p: *mut T, n: usize) -> &'a mut [T] {
    if n == 0 {
        &mut []
    } else {
        std::slice::from_raw_parts_mut(p, n)
    }
}

pub unsafe fn opt<'a>(h: H) -> Option<&'a Var> {
    h.as_ref()
}

/// A backward function from a closure.
pub struct Back<F>(pub F);
impl<F: Fn(&Tensor, &[bool]) -> Vec<Option<Tensor>> + Send + Sync> Backward for Back<F> {
    fn backward(&self, g: &Tensor, needs: &[bool]) -> Vec<Option<Tensor>> {
        (self.0)(g, needs)
    }
}

#[no_mangle]
pub extern "C" fn vn_abi() -> i32 {
    3
}

/// Silence Rust's panic printer: errors are reported through `vn_last_error`.
#[no_mangle]
pub extern "C" fn vn_init(threads: i64) {
    std::panic::set_hook(Box::new(|_| {}));
    if threads > 0 {
        vanilla_core::runtime::parallel::set_num_threads(threads as usize);
    }
}

#[no_mangle]
pub extern "C" fn vn_last_error() -> *const c_char {
    ERR.with(|e| e.borrow().as_ptr())
}

#[no_mangle]
pub extern "C" fn vn_num_threads() -> i64 {
    vanilla_core::runtime::parallel::num_threads() as i64
}

#[no_mangle]
pub extern "C" fn vn_isa() -> *const c_char {
    thread_local!(static S: CString = CString::new(format!("{:?}", vanilla_core::runtime::simd::isa())).unwrap());
    S.with(|s| s.as_ptr())
}

/// Record (1) or don't record (0) a graph on this thread; returns the previous setting.
#[no_mangle]
pub extern "C" fn vn_set_grad(on: i32) -> i32 {
    GRAD.with(|g| g.replace(on != 0)) as i32
}

#[no_mangle]
pub extern "C" fn vn_seed(seed: u64) {
    rng::manual_seed(seed);
}

#[no_mangle]
pub unsafe extern "C" fn vn_from(data: *const f32, dims: *const usize, nd: usize, grad: i32) -> H {
    handle(|| {
        let d = slice(dims, nd);
        let n: usize = d.iter().product();
        Ok(Var::new(Tensor::from_vec(slice(data, n).to_vec(), d), grad != 0))
    })
}

#[no_mangle]
pub unsafe extern "C" fn vn_full(v: f32, dims: *const usize, nd: usize, grad: i32) -> H {
    handle(|| Ok(Var::new(Tensor::full(slice(dims, nd), v), grad != 0)))
}

#[no_mangle]
pub unsafe extern "C" fn vn_randn(std: f32, dims: *const usize, nd: usize, grad: i32) -> H {
    handle(|| {
        let mut t = rng::with_rng(|r| Tensor::randn(slice(dims, nd), r));
        if std != 1.0 {
            for v in t.data_mut() {
                *v *= std;
            }
        }
        Ok(Var::new(t, grad != 0))
    })
}

#[no_mangle]
pub unsafe extern "C" fn vn_free(h: H) {
    if !h.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(Box::from_raw(h))));
    }
}

/// Writes up to 6 dims, returns the rank.
#[no_mangle]
pub unsafe extern "C" fn vn_dims(h: H, out: *mut usize) -> i32 {
    let d = (*h).dims();
    slice_mut(out, d.len()).copy_from_slice(&d);
    d.len() as i32
}

#[no_mangle]
pub unsafe extern "C" fn vn_read(h: H, out: *mut f32, n: usize) -> i32 {
    status(|| {
        let v = (*h).value();
        if v.numel() != n {
            return Err(format!("buffer holds {n} values, tensor has {}", v.numel()));
        }
        slice_mut(out, n).copy_from_slice(v.data());
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn vn_write(h: H, data: *const f32, n: usize) -> i32 {
    status(|| {
        let d = (*h).dims();
        if d.iter().product::<usize>() != n {
            return Err(format!("{n} values for a tensor of shape {d:?}"));
        }
        (*h).set_value(Tensor::from_vec(slice(data, n).to_vec(), &d[..]));
        Ok(())
    })
}

/// `dst` takes `src`'s value (storage is shared until one of them is written).
#[no_mangle]
pub unsafe extern "C" fn vn_assign(dst: H, src: H) -> i32 {
    status(|| {
        if (*dst).dims() != (*src).dims() {
            return Err(format!("cannot assign {:?} to {:?}", (*src).dims(), (*dst).dims()));
        }
        (*dst).set_value((*src).value());
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn vn_detach(h: H) -> H {
    handle(|| Ok((*h).detach()))
}

#[no_mangle]
pub unsafe extern "C" fn vn_requires_grad(h: H) -> i32 {
    (*h).requires_grad() as i32
}

#[no_mangle]
pub unsafe extern "C" fn vn_grad(h: H) -> H {
    set_err("");
    (*h).grad().map_or(std::ptr::null_mut(), |g| Box::into_raw(Box::new(Var::constant(g))))
}

#[no_mangle]
pub unsafe extern "C" fn vn_zero_grad(h: H) {
    (*h).zero_grad();
}

#[no_mangle]
pub unsafe extern "C" fn vn_backward(h: H) -> i32 {
    status(|| {
        (*h).backward();
        Ok(())
    })
}

/// 1 if every value is finite.
#[no_mangle]
pub unsafe extern "C" fn vn_finite(h: H) -> i32 {
    (*h).value().data().iter().all(|v| v.is_finite()) as i32
}
