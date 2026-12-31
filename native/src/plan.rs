//! Inference plans: a traced model as an engine graph, which the engine then optimizes
//! (BatchNorm folding, conv + residual + activation fusion) and runs on its fused kernels.
//!
//! The spec is one node per line, tab-separated: `op  name  inputs(,)  output  attrs(;)`.

use crate::{guard, slice, H};
use std::ffi::{c_char, CStr};
use vanilla_core::graph::{exec::Model, vn, Act, Graph, Node, Op};
use vanilla_core::Var;

fn graph(spec: &str, weights: Vec<(String, vanilla_core::Tensor)>) -> Result<Graph, String> {
    let mut g = Graph { weights, ..Default::default() };
    for line in spec.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let names = |s: &str| s.split(',').filter(|s| !s.is_empty()).map(str::to_string).collect::<Vec<_>>();
        if f.len() != 5 {
            return Err(format!("bad plan line {line:?}"));
        }
        let ints = || -> Result<Vec<i64>, String> { f[4].split(';').filter(|s| !s.is_empty()).map(|s| s.parse().map_err(|_| format!("bad attribute in {line:?}"))).collect() };
        let us = |v: &[i64]| v.iter().map(|&x| x as usize).collect::<Vec<_>>();
        let op = match f[0] {
            "input" => {
                g.inputs.push((f[3].to_string(), ints()?));
                continue;
            }
            "output" => {
                g.outputs = names(f[2]);
                continue;
            }
            "conv" => {
                let a = ints()?;
                Op::Conv { strides: us(&a[0..2]), dilations: us(&a[2..4]), groups: a[4] as usize, pads: us(&a[5..9]), act: Act::None }
            }
            "convt" => {
                // strides, dilations, crop top/left/bottom/right (negative: bias-only rows/columns added)
                let a = ints()?;
                if a.len() != 8 {
                    return Err(format!("bad convt attributes in {line:?}"));
                }
                Op::ConvTranspose { strides: us(&a[0..2]), dilations: us(&a[2..4]), crop: a[4..8].to_vec(), act: Act::None }
            }
            "bn" => Op::BatchNorm { eps: f[4].parse().map_err(|_| "bad eps")? },
            "relu" => Op::Relu,
            "relu6" => Op::Clip { min: 0.0, max: 6.0 },
            "leaky" => Op::LeakyRelu { alpha: f[4].parse().map_err(|_| "bad slope")? },
            "sigmoid" => Op::Sigmoid,
            "tanh" => Op::Tanh,
            "gelu" => Op::Gelu,
            "silu" => Op::Silu,
            "maxpool" | "avgpool" => {
                let a = ints()?;
                let (kernel, strides, pads, ceil) = (us(&a[0..2]), us(&a[2..4]), vec![a[4] as usize, a[5] as usize, a[4] as usize, a[5] as usize], a[6] != 0);
                if f[0] == "maxpool" { Op::MaxPool { kernel, strides, pads, ceil } } else { Op::AvgPool { kernel, strides, pads, ceil, count_include_pad: false } }
            }
            "gap" => Op::GlobalAvgPool,
            "gemm" => Op::Gemm { alpha: 1.0, beta: 1.0, trans_a: false, trans_b: true },
            "add" => Op::Add,
            "sub" => Op::Sub,
            "mul" => Op::Mul,
            "div" => Op::Div,
            "concat" => Op::Concat { axis: ints()?[0] },
            "reshape" => Op::Reshape { shape: ints()? },
            "identity" => Op::Identity,
            o => return Err(format!("no plan for {o}")),
        };
        g.nodes.push(Node { name: f[1].to_string(), op, inputs: names(f[2]), outputs: vec![f[3].to_string()] });
    }
    Ok(g)
}

unsafe fn build(spec: *const c_char, names: *const c_char, ws: *const H, n: usize) -> Result<Graph, String> {
    let s = |p| CStr::from_ptr(p).to_str().map_err(|e| e.to_string());
    let names: Vec<&str> = s(names)?.lines().collect();
    if names.len() != n {
        return Err("weight names and tensors differ in number".into());
    }
    graph(s(spec)?, names.iter().zip(slice(ws, n)).map(|(k, h)| (k.to_string(), (**h).value())).collect())
}

#[no_mangle]
pub unsafe extern "C" fn vn_plan_new(spec: *const c_char, names: *const c_char, ws: *const H, n: usize) -> *mut Model {
    guard(|| Model::new(&build(spec, names, ws, n)?)).map_or(std::ptr::null_mut(), |m| Box::into_raw(Box::new(m)))
}

#[no_mangle]
pub unsafe extern "C" fn vn_plan_free(p: *mut Model) {
    if !p.is_null() {
        drop(Box::from_raw(p));
    }
}

#[no_mangle]
pub unsafe extern "C" fn vn_plan_run(p: *mut Model, x: H, outs: *mut H, n: usize) -> i32 {
    guard(|| {
        let ys = (*p).run(&[(*x).value()])?;
        if ys.len() != n {
            return Err(format!("plan has {} outputs, expected {n}", ys.len()));
        }
        for (i, y) in ys.into_iter().enumerate() {
            *outs.add(i) = Box::into_raw(Box::new(Var::constant(y)));
        }
        Ok(())
    })
    .map_or(-1, |_| 0)
}

/// The optimized graph as engine `.vn` bytes; free them with `vn_image_free`.
#[no_mangle]
pub unsafe extern "C" fn vn_plan_bytes(spec: *const c_char, names: *const c_char, ws: *const H, n: usize, len: *mut usize) -> *mut u8 {
    match guard(|| vn::to_bytes(&build(spec, names, ws, n)?).map_err(|e| e.to_string())) {
        None => std::ptr::null_mut(),
        Some(b) => {
            *len = b.len();
            Box::into_raw(b.into_boxed_slice()) as *mut u8
        }
    }
}

/// A `.vn` file read and compiled by the engine alone, as a C program using it would.
#[no_mangle]
pub unsafe extern "C" fn vn_engine_load(path: *const c_char) -> *mut Model {
    guard(|| {
        let g = vn::load(CStr::from_ptr(path).to_str().map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        Model::new(&g)
    })
    .map_or(std::ptr::null_mut(), |m| Box::into_raw(Box::new(m)))
}

/// Write the optimized graph as an engine `.vn` file.
#[no_mangle]
pub unsafe extern "C" fn vn_plan_save(spec: *const c_char, names: *const c_char, ws: *const H, n: usize, path: *const c_char) -> i32 {
    guard(|| {
        let g = build(spec, names, ws, n)?;
        vn::save(CStr::from_ptr(path).to_str().map_err(|e| e.to_string())?, &g).map_err(|e| e.to_string())
    })
    .map_or(-1, |_| 0)
}
