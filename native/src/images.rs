//! Image decoding, encoding, resizing and training batches. Pixels are interleaved RGB u8.

use crate::{guard, slice, slice_mut};
use image::{ImageDecoder, ImageReader};
use std::io::Cursor;
use vanilla_core::runtime::parallel::{parallel_for, SyncPtr};

/// Decode a JPEG or PNG (EXIF orientation applied). Returns a buffer of `w * h * 3` bytes to
/// release with `vn_image_free`.
#[no_mangle]
pub unsafe extern "C" fn vn_image_decode(data: *const u8, len: usize, w: *mut usize, h: *mut usize) -> *mut u8 {
    let r = guard(|| {
        let mut dec = ImageReader::new(Cursor::new(slice(data, len))).with_guessed_format().map_err(|e| e.to_string())?.into_decoder().map_err(|e| e.to_string())?;
        let o = dec.orientation().unwrap_or(image::metadata::Orientation::NoTransforms);
        let mut im = image::DynamicImage::from_decoder(dec).map_err(|e| e.to_string())?;
        im.apply_orientation(o);
        Ok(im.to_rgb8())
    });
    match r {
        None => std::ptr::null_mut(),
        Some(im) => {
            (*w, *h) = (im.width() as usize, im.height() as usize);
            Box::into_raw(im.into_raw().into_boxed_slice()) as *mut u8
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn vn_image_free(p: *mut u8, len: usize) {
    if !p.is_null() {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, len)));
    }
}

/// Encode to JPEG (`quality` 1-100) or PNG (`quality` 0). Free the result with `vn_image_free`.
#[no_mangle]
pub unsafe extern "C" fn vn_image_encode(data: *const u8, w: usize, h: usize, quality: i32, len: *mut usize) -> *mut u8 {
    let r = guard(|| {
        let px = slice(data, w * h * 3);
        let mut out = Cursor::new(Vec::new());
        let (w, h, c) = (w as u32, h as u32, image::ExtendedColorType::Rgb8);
        use image::ImageEncoder;
        if quality > 0 {
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality.min(100) as u8).write_image(px, w, h, c)
        } else {
            image::codecs::png::PngEncoder::new(&mut out).write_image(px, w, h, c)
        }
        .map_err(|e| e.to_string())?;
        Ok(out.into_inner().into_boxed_slice())
    });
    match r {
        None => std::ptr::null_mut(),
        Some(b) => {
            *len = b.len();
            Box::into_raw(b) as *mut u8
        }
    }
}

/// Separable triangle-filter resize (antialiased when shrinking, bilinear when growing).
fn resize(src: &[u8], w: usize, h: usize, ow: usize, oh: usize) -> Vec<u8> {
    let table = |i: usize, o: usize| -> Vec<(usize, Vec<f32>)> {
        let sc = i as f32 / o as f32;
        let r = sc.max(1.0);
        (0..o).map(|x| {
            let c = (x as f32 + 0.5) * sc - 0.5;
            let a = (c - r).ceil().max(0.0) as usize;
            let b = ((c + r).floor() as usize).min(i - 1);
            let mut k: Vec<f32> = (a..=b).map(|j| (1.0 - (j as f32 - c).abs() / r).max(0.0)).collect();
            let s: f32 = k.iter().sum();
            k.iter_mut().for_each(|v| *v /= s);
            (a, k)
        }).collect()
    };
    if (w, h) == (ow, oh) {
        return src.to_vec();
    }
    let (tx, ty) = (table(w, ow), table(h, oh));
    let mut mid = vec![0.0f32; h * ow * 3];
    for y in 0..h {
        for (x, (a, k)) in tx.iter().enumerate() {
            let o = &mut mid[(y * ow + x) * 3..][..3];
            for (j, v) in k.iter().enumerate() {
                let p = &src[(y * w + a + j) * 3..][..3];
                for c in 0..3 {
                    o[c] += v * p[c] as f32;
                }
            }
        }
    }
    let mut out = vec![0u8; oh * ow * 3];
    let mut row = vec![0.0f32; ow * 3];
    for (y, (a, k)) in ty.iter().enumerate() {
        row.fill(0.0);
        for (j, v) in k.iter().enumerate() {
            for (r, m) in row.iter_mut().zip(&mid[(a + j) * ow * 3..(a + j + 1) * ow * 3]) {
                *r += v * m;
            }
        }
        for (o, r) in out[y * ow * 3..(y + 1) * ow * 3].iter_mut().zip(&row) {
            *o = (r + 0.5).clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// Resize to fit `ow x oh` keeping the aspect ratio, centred on grey. Writes the scale and the
/// left/top offsets (`x' = x * scale + left`).
#[no_mangle]
pub unsafe extern "C" fn vn_letterbox(data: *const u8, w: usize, h: usize, out: *mut u8, ow: usize, oh: usize, map: *mut f32) -> i32 {
    guard(|| {
        let s = (ow as f32 / w as f32).min(oh as f32 / h as f32);
        let (nw, nh) = (((w as f32 * s).round() as usize).clamp(1, ow), ((h as f32 * s).round() as usize).clamp(1, oh));
        let r = resize(slice(data, w * h * 3), w, h, nw, nh);
        let (l, t) = ((ow - nw) / 2, (oh - nh) / 2);
        let out = slice_mut(out, ow * oh * 3);
        out.fill(114);
        for y in 0..nh {
            out[((y + t) * ow + l) * 3..][..nw * 3].copy_from_slice(&r[y * nw * 3..(y + 1) * nw * 3]);
        }
        slice_mut(map, 3).copy_from_slice(&[s, l as f32, t as f32]);
        Ok(())
    })
    .map_or(-1, |_| 0)
}

/// Build a batch: `n` images of `w x h` RGB u8 to `[n, 3, h, w]` floats in 0..1. `aug` (null for
/// none) holds 7 values per image: scale, dx, dy (pixels), flip, brightness, contrast, saturation.
#[no_mangle]
pub unsafe extern "C" fn vn_batch(imgs: *const *const u8, n: usize, w: usize, h: usize, aug: *const f32, out: *mut f32) -> i32 {
    guard(|| {
        let srcs: Vec<&[u8]> = slice(imgs, n).iter().map(|&p| slice(p, w * h * 3)).collect();
        let aug = if aug.is_null() { None } else { Some(slice(aug, n * 7)) };
        let op = SyncPtr(out);
        let plane = w * h;
        parallel_for(n, |i| {
            let s = srcs[i];
            // SAFETY: each task writes its own image.
            let o = unsafe { std::slice::from_raw_parts_mut(op.get().add(i * 3 * plane), 3 * plane) };
            let Some(a) = aug.map(|a| &a[i * 7..i * 7 + 7]) else {
                for p in 0..plane {
                    for c in 0..3 {
                        o[c * plane + p] = s[p * 3 + c] as f32 / 255.0;
                    }
                }
                return;
            };
            let (cx, cy) = (w as f32 / 2.0, h as f32 / 2.0);
            let px = |x: i64, y: i64, c: usize| if x >= 0 && y >= 0 && x < w as i64 && y < h as i64 { s[(y as usize * w + x as usize) * 3 + c] as f32 } else { 114.0 };
            for y in 0..h {
                let sy = (y as f32 + 0.5 - cy - a[2]) / a[0] + cy - 0.5;
                let (y0, fy) = (sy.floor(), sy - sy.floor());
                for x in 0..w {
                    let sx = (x as f32 + 0.5 - cx - a[1]) / a[0] + cx - 0.5;
                    let sx = if a[3] != 0.0 { w as f32 - 1.0 - sx } else { sx };
                    let (x0, fx) = (sx.floor(), sx - sx.floor());
                    let (xi, yi) = (x0 as i64, y0 as i64);
                    let mut v = [0.0f32; 3];
                    for (c, v) in v.iter_mut().enumerate() {
                        let top = px(xi, yi, c) * (1.0 - fx) + px(xi + 1, yi, c) * fx;
                        let bot = px(xi, yi + 1, c) * (1.0 - fx) + px(xi + 1, yi + 1, c) * fx;
                        *v = ((top * (1.0 - fy) + bot * fy) / 255.0 - 0.5) * a[5] + 0.5 + a[4];
                    }
                    let grey = 0.299 * v[0] + 0.587 * v[1] + 0.114 * v[2];
                    for c in 0..3 {
                        o[c * plane + y * w + x] = (grey + (v[c] - grey) * a[6]).clamp(0.0, 1.0);
                    }
                }
            }
        });
        Ok(())
    })
    .map_or(-1, |_| 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resizing_keeps_flat_colour_and_brightness() {
        let flat = vec![77u8; 10 * 6 * 3];
        assert!(resize(&flat, 10, 6, 23, 4).iter().all(|&v| v == 77));
        let grad: Vec<u8> = (0..16 * 16 * 3).map(|i| (i / 3 % 16 * 16) as u8).collect();
        let mean = |v: &[u8]| v.iter().map(|&x| x as f32).sum::<f32>() / v.len() as f32;
        assert!((mean(&grad) - mean(&resize(&grad, 16, 16, 4, 4))).abs() < 1.0);
    }
}
