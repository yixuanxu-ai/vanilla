//! vanilla's model files, read and written by the engine (vanilla_core::graph::vmdl): checksums, parallel decoding
//! and encoding, atomic writes. Python keeps the meaning of the header (layers, flow, training state).

use crate::{guard, slice, status, H};
use std::ffi::{c_char, CStr};
use vanilla_core::graph::vmdl::{self, ModelFile, Store};
use vanilla_core::{Tensor, Var};

fn path_of<'a>(p: *const c_char) -> Result<&'a str, String> {
    // SAFETY: callers pass a NUL-terminated string
    unsafe { CStr::from_ptr(p) }.to_str().map_err(|e| e.to_string())
}

/// Read a model file: from `path`, or from `len` bytes at `data` when `path` is null. Free with `vn_model_free`.
#[no_mangle]
pub unsafe extern "C" fn vn_model_read(path: *const c_char, data: *const u8, len: usize) -> *mut ModelFile {
    guard(|| if path.is_null() { vmdl::from_bytes(slice(data, len)) } else { vmdl::read(path_of(path)?) }.map_err(|e| e.to_string())).map_or(std::ptr::null_mut(), |m| Box::into_raw(Box::new(m)))
}

#[no_mangle]
pub unsafe extern "C" fn vn_model_free(m: *mut ModelFile) {
    if !m.is_null() {
        drop(Box::from_raw(m));
    }
}

/// The header (JSON, UTF-8), borrowed until `vn_model_free`.
#[no_mangle]
pub unsafe extern "C" fn vn_model_header(m: *const ModelFile, len: *mut usize) -> *const u8 {
    let m = &*m;
    *len = m.header.len();
    m.header.as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn vn_model_count(m: *const ModelFile) -> usize {
    (&*m).tensors.len()
}

/// Tensor `i`'s name (UTF-8, borrowed until `vn_model_free`).
#[no_mangle]
pub unsafe extern "C" fn vn_model_name(m: *const ModelFile, i: usize, len: *mut usize) -> *const u8 {
    match (&*m).tensors.get(i) {
        Some((n, _)) => {
            *len = n.len();
            n.as_ptr()
        }
        None => {
            *len = 0;
            std::ptr::null()
        }
    }
}

/// Tensor `i` as a new handle (its storage moves out of the file; a second call gives an empty tensor).
#[no_mangle]
pub unsafe extern "C" fn vn_model_take(m: *mut ModelFile, i: usize) -> H {
    match (&mut *m).tensors.get_mut(i) {
        Some((_, t)) => Box::into_raw(Box::new(Var::constant(std::mem::replace(t, Tensor::empty([0]))))),
        None => std::ptr::null_mut(),
    }
}

/// A file being put together: chunks before the model, then tensors with how each is stored.
#[derive(Default)]
pub struct Writer {
    before: Vec<([u8; 4], Vec<u8>)>,
    tensors: Vec<(String, Tensor, Store)>,
}

#[no_mangle]
pub extern "C" fn vn_writer_new() -> *mut Writer {
    Box::into_raw(Box::default())
}

#[no_mangle]
pub unsafe extern "C" fn vn_writer_free(w: *mut Writer) {
    if !w.is_null() {
        drop(Box::from_raw(w));
    }
}

/// A chunk (4-byte tag) that goes before the model, in call order.
#[no_mangle]
pub unsafe extern "C" fn vn_writer_chunk(w: *mut Writer, tag: *const u8, data: *const u8, len: usize) -> i32 {
    status(|| {
        let t: [u8; 4] = slice(tag, 4).try_into().map_err(|_| "tag".to_string())?;
        (&mut *w).before.push((t, slice(data, len).to_vec()));
        Ok(())
    })
}

/// A tensor (its value now; shares storage). `dtype`: 0 f32, 1 fp16, 2 bf16, 3 int8, 4 int4; for int8/int4,
/// `nscales` scales along `axis` (the value is already on that grid).
#[no_mangle]
pub unsafe extern "C" fn vn_writer_tensor(w: *mut Writer, name: *const u8, nlen: usize, t: H, dtype: i32, axis: usize, scales: *const f32, nscales: usize) -> i32 {
    status(|| {
        let name = std::str::from_utf8(slice(name, nlen)).map_err(|e| e.to_string())?.to_string();
        let sc = || slice(scales, nscales).to_vec();
        let st = match dtype {
            0 => Store::F32,
            1 => Store::Fp16,
            2 => Store::Bf16,
            3 => Store::Int8 { axis, scales: sc() },
            4 => Store::Int4 { axis, scales: sc() },
            d => return Err(format!("unknown storage {d}")),
        };
        (&mut *w).tensors.push((name, (&*t).value(), st));
        Ok(())
    })
}

/// Write the file to `path` atomically, with `header` (a JSON object, without the tensor table).
#[no_mangle]
pub unsafe extern "C" fn vn_writer_save(w: *const Writer, header: *const c_char, path: *const c_char) -> i32 {
    let w = &*w;
    status(|| vmdl::write(path_of(path)?, &w.before, path_of(header)?, &w.tensors).map_err(|e| e.to_string()))
}

/// The file's bytes. Free them with `vn_image_free(p, len)`.
#[no_mangle]
pub unsafe extern "C" fn vn_writer_bytes(w: *const Writer, header: *const c_char, len: *mut usize) -> *mut u8 {
    let w = &*w;
    match guard(|| vmdl::to_bytes(&w.before, path_of(header)?, &w.tensors).map_err(|e| e.to_string())) {
        None => std::ptr::null_mut(),
        Some(b) => {
            *len = b.len();
            Box::into_raw(b.into_boxed_slice()) as *mut u8
        }
    }
}
