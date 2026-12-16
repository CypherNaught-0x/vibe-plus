//! The word timestamp heads, built into the encoder graph (CONTRACT.md, "Alignment seam (final)").
//!
//! - CTC head: a linear layer over the residual stream after encoder block `ctc_layer`, giving
//!   logits over the alignment vocabulary + blank per encoder frame (80 ms).
//! - Word boundary head: the states after block `wb_layer`, projected and spread over the 8
//!   spectrogram frames of each encoder frame (plus a learned sub-frame embedding), plus a conv
//!   projection of the log-mel input, then dilated residual conv blocks (GroupNorm(1) -> conv ->
//!   GELU -> pointwise) and a 2-way classifier: word start / word end logits per 10 ms frame.
//!
//! Port of CrispASR `cohere_v2.cpp` (`build_boundary`) and HF `CohereAsrV2AlignmentHead`. The
//! convolutions run as im2col + matmul in F32 (ggml_conv_1d would round its im2col to F16).

use std::ffi::{CStr, CString};

use crate::sys;
use crate::{Error, Result};

const KEY_PREFIX: &str = "cohere_transcribe_v2.";
const GROUP_NORM_EPS: f32 = 1e-5;

/// Hyperparameters of the heads and of the alignment, from the GGUF metadata.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct HeadParams {
    /// 0-based encoder block whose output the CTC head reads.
    pub ctc_layer: usize,
    /// CTC classes including the blank, which is the last one.
    pub ctc_vocab: usize,
    /// 0-based encoder block whose output the word boundary head reads.
    pub wb_layer: usize,
    pub wb_hidden: usize,
    pub wb_kernel: usize,
    pub wb_dilations: Vec<usize>,
    /// How far (spectrogram frames) a boundary may move from its CTC anchor.
    pub wb_window: f64,
    /// Score per frame moved away from the anchor.
    pub wb_penalty: f64,
    /// Shortest word, in spectrogram frames.
    pub wb_min_duration: usize,
    /// Spectrogram frames per encoder frame.
    pub subsampling: usize,
    pub hop_length: usize,
    pub sample_rate: usize,
}

impl HeadParams {
    /// # Safety
    /// `gguf` must be a valid GGUF context.
    pub(crate) unsafe fn read(gguf: *const sys::gguf_context) -> Result<Self> {
        let u = |name: &str| gguf_u32(gguf, &format!("{KEY_PREFIX}{name}")).map(|v| v as usize);
        let float = |name: &str| gguf_f32(gguf, &format!("{KEY_PREFIX}{name}"));
        let dilations = gguf_ints(gguf, &format!("{KEY_PREFIX}wb.dilations"))?
            .into_iter()
            .map(|d| usize::try_from(d).ok().filter(|d| *d > 0))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| invalid("wb.dilations", "not positive"))?;
        let params = Self {
            ctc_layer: u("ctc.layer")?,
            ctc_vocab: u("ctc.vocab_size")?,
            wb_layer: u("wb.layer")?,
            wb_hidden: u("wb.hidden")?,
            wb_kernel: u("wb.kernel")?,
            wb_dilations: dilations,
            wb_window: u("wb.window_frames")? as f64,
            wb_penalty: python_float(float("wb.penalty")?),
            wb_min_duration: u("wb.min_duration_frames")?,
            subsampling: u("encoder.subsampling_factor")?,
            hop_length: u("audio.hop_length")?,
            sample_rate: u("audio.sample_rate")?,
        };
        if params.subsampling == 0 || params.hop_length == 0 || params.sample_rate == 0 || params.ctc_vocab < 2 {
            return Err(invalid("audio/ctc", "zero subsampling, hop, sample rate or CTC vocabulary"));
        }
        Ok(params)
    }

    /// Centiseconds at the start of spectrogram frame `frame`.
    pub(crate) fn frame_cs(&self, frame: usize) -> i64 {
        let num = frame as u128 * self.hop_length as u128 * 100;
        let den = self.sample_rate as u128;
        ((num + den / 2) / den) as i64
    }
}

/// The f32 the GGUF stores, as the f64 its shortest decimal reads as: the reference processor
/// gets the penalty (0.05) as a Python float, not as 0.05000000074505806.
fn python_float(value: f32) -> f64 {
    value.to_string().parse().unwrap_or(value as f64)
}

/// Head outputs, in the encoder graph.
pub(crate) struct HeadOutputs {
    /// F32, ne `[ctc_vocab, T_enc]` (host: `[T_enc][ctc_vocab]`), named "ctc_logits".
    pub ctc: *mut sys::ggml_tensor,
    /// F32, ne `[T_mel, 2]` (host: the start row, then the end row), named "wb_logits".
    /// `None` when the GGUF has no word boundary head.
    pub boundary: Option<*mut sys::ggml_tensor>,
}

/// Builds both heads into `ctx`. `ctc_hidden` / `boundary_hidden` are the residual streams
/// (ne `[d_enc, T_enc]`) right after blocks `hp.ctc_layer` / `hp.wb_layer`; `mel` is the encoder
/// input (ne `[n_mels, T_mel]`). The outputs are marked as outputs; the caller expands them into
/// its graph.
///
/// # Safety
/// `ctx` must be a live (no_alloc) graph context and every tensor pointer valid in it.
pub(crate) unsafe fn build_heads(
    ctx: *mut sys::ggml_context,
    weight: &dyn Fn(&str) -> Option<*mut sys::ggml_tensor>,
    ctc_hidden: *mut sys::ggml_tensor,
    boundary_hidden: *mut sys::ggml_tensor,
    mel: *mut sys::ggml_tensor,
    hp: &HeadParams,
) -> Result<HeadOutputs> {
    let req = |name: &str| weight(name).ok_or_else(|| Error::MissingTensor(name.to_owned()));
    let ctc = linear(ctx, ctc_hidden, req("ctc.weight")?, weight("ctc.bias"));
    if (*ctc).ne[0] as usize != hp.ctc_vocab {
        return Err(invalid("ctc.vocab_size", "does not match ctc.weight"));
    }
    output(ctc, "ctc_logits");
    let boundary = if weight("wb.enc_proj.weight").is_some() {
        let b = build_boundary(ctx, &req, boundary_hidden, mel, hp)?;
        output(b, "wb_logits");
        Some(b)
    } else {
        None
    };
    Ok(HeadOutputs { ctc, boundary })
}

unsafe fn build_boundary(
    ctx: *mut sys::ggml_context,
    req: &dyn Fn(&str) -> Result<*mut sys::ggml_tensor>,
    hidden: *mut sys::ggml_tensor,
    mel: *mut sys::ggml_tensor,
    hp: &HeadParams,
) -> Result<*mut sys::ggml_tensor> {
    let t_enc = (*hidden).ne[1];
    let t_mel = (*mel).ne[1];
    let sub = req("wb.sub")?; // ne [H, S]
    let (h, s) = ((*sub).ne[0], (*sub).ne[1]);
    if h as usize != hp.wb_hidden {
        return Err(invalid("wb.hidden", "does not match wb.sub"));
    }

    // encoder states spread over the sub-frames: (H, T_enc) -> (H, S, T_enc) + sub -> (H, S * T_enc)
    let x = linear(ctx, hidden, req("wb.enc_proj.weight")?, Some(req("wb.enc_proj.bias")?));
    let x = sys::ggml_reshape_3d(ctx, x, h, 1, t_enc);
    let x = sys::ggml_repeat_4d(ctx, x, h, s, t_enc, 1);
    let x = sys::ggml_add(ctx, x, sub);
    let mut x = sys::ggml_reshape_2d(ctx, x, h, s * t_enc);
    if s * t_enc >= t_mel {
        x = sys::ggml_view_2d(ctx, x, h, t_mel, (*x).nb[1], 0);
    } else {
        x = sys::ggml_pad(ctx, x, 0, (t_mel - s * t_enc) as i32, 0, 0);
    }
    // time is the fast axis from here on: (T_mel, H)
    let mut x = sys::ggml_cont(ctx, sys::ggml_transpose(ctx, x));

    let mel_t = sys::ggml_cont(ctx, sys::ggml_transpose(ctx, mel)); // (T_mel, n_mels)
    set_name(mel_t, "mel_t");
    let mel_w = req("wb.mel_proj.weight")?; // ne [K, n_mels, H]
    let pad = ((*mel_w).ne[0] / 2) as i32;
    let m = add_channel_bias(ctx, conv1d(ctx, mel_w, mel_t, pad, 1), req("wb.mel_proj.bias")?);
    x = sys::ggml_add(ctx, x, m);

    for (j, &dilation) in hp.wb_dilations.iter().enumerate() {
        let p = |name: &str| req(&format!("wb.blk.{j}.{name}"));
        // GroupNorm(1 group): over every channel and frame
        let flat = sys::ggml_reshape_1d(ctx, sys::ggml_cont(ctx, x), t_mel * h);
        let n = sys::ggml_reshape_2d(ctx, sys::ggml_norm(ctx, flat, GROUP_NORM_EPS), t_mel, h);
        let n = add_channel_bias(ctx, mul_channel(ctx, n, p("norm.weight")?), p("norm.bias")?);
        let conv_w = p("conv.weight")?;
        let k = (*conv_w).ne[0];
        let pad = (dilation as i64 * (k / 2)) as i32;
        let y = add_channel_bias(ctx, conv1d(ctx, conv_w, n, pad, dilation as i32), p("conv.bias")?);
        let y = sys::ggml_gelu_erf(ctx, y);
        let y = add_channel_bias(ctx, pointwise(ctx, p("pw.weight")?, y), p("pw.bias")?);
        x = sys::ggml_add(ctx, x, y);
    }
    let y = add_channel_bias(ctx, pointwise(ctx, req("wb.out.weight")?, x), req("wb.out.bias")?);
    Ok(sys::ggml_cont(ctx, y)) // (T_mel, 2)
}

/// `w` ne `[d_in, d_out]`, `x` ne `[d_in, T]` -> ne `[d_out, T]`.
unsafe fn linear(
    ctx: *mut sys::ggml_context,
    x: *mut sys::ggml_tensor,
    w: *mut sys::ggml_tensor,
    b: Option<*mut sys::ggml_tensor>,
) -> *mut sys::ggml_tensor {
    let y = sys::ggml_mul_mat(ctx, w, x);
    match b {
        Some(b) => sys::ggml_add(ctx, y, b),
        None => y,
    }
}

/// Stride-1 conv over time in F32. `w` ne `[K, C_in, C_out]`, `x` ne `[T, C_in]` -> ne `[T', C_out]`.
unsafe fn conv1d(
    ctx: *mut sys::ggml_context,
    w: *mut sys::ggml_tensor,
    x: *mut sys::ggml_tensor,
    pad: i32,
    dilation: i32,
) -> *mut sys::ggml_tensor {
    let cols = sys::ggml_im2col(ctx, w, x, 1, 0, pad, 0, dilation, 0, false, sys::ggml_type_GGML_TYPE_F32);
    let cols = sys::ggml_reshape_2d(ctx, cols, (*cols).ne[0], (*cols).ne[1] * (*cols).ne[2]);
    let kernel = sys::ggml_reshape_2d(ctx, w, (*w).ne[0] * (*w).ne[1], (*w).ne[2]);
    sys::ggml_mul_mat(ctx, cols, kernel)
}

/// Kernel-1 conv: `w` ne `[C_in, C_out]` as a `[1, C_in, C_out]` kernel.
unsafe fn pointwise(ctx: *mut sys::ggml_context, w: *mut sys::ggml_tensor, x: *mut sys::ggml_tensor) -> *mut sys::ggml_tensor {
    conv1d(ctx, sys::ggml_reshape_3d(ctx, w, 1, (*w).ne[0], (*w).ne[1]), x, 0, 1)
}

/// Per-channel vector `b` (ne `[C]`) broadcast over time on `x` (ne `[T, C]`).
unsafe fn add_channel_bias(
    ctx: *mut sys::ggml_context,
    x: *mut sys::ggml_tensor,
    b: *mut sys::ggml_tensor,
) -> *mut sys::ggml_tensor {
    sys::ggml_add(ctx, x, sys::ggml_reshape_2d(ctx, b, 1, (*b).ne[0]))
}

unsafe fn mul_channel(ctx: *mut sys::ggml_context, x: *mut sys::ggml_tensor, w: *mut sys::ggml_tensor) -> *mut sys::ggml_tensor {
    sys::ggml_mul(ctx, x, sys::ggml_reshape_2d(ctx, w, 1, (*w).ne[0]))
}

unsafe fn set_name(t: *mut sys::ggml_tensor, name: &str) {
    let name = CString::new(name).expect("tensor name");
    sys::ggml_set_name(t, name.as_ptr());
}

unsafe fn output(t: *mut sys::ggml_tensor, name: &str) {
    set_name(t, name);
    sys::ggml_set_output(t);
}

fn invalid(key: &str, message: &str) -> Error {
    Error::InvalidMetadata {
        key: key.to_owned(),
        message: message.to_owned(),
    }
}

// ---- GGUF metadata (shared with align.rs) ---------------------------------------------------

unsafe fn gguf_key(gguf: *const sys::gguf_context, name: &str) -> Result<i64> {
    let c_name = CString::new(name).map_err(|_| invalid(name, "interior NUL"))?;
    let id = sys::gguf_find_key(gguf, c_name.as_ptr());
    if id < 0 {
        return Err(Error::MissingMetadata(name.to_owned()));
    }
    Ok(id)
}

unsafe fn gguf_u32(gguf: *const sys::gguf_context, name: &str) -> Result<u32> {
    let id = gguf_key(gguf, name)?;
    match sys::gguf_get_kv_type(gguf, id) {
        sys::gguf_type_GGUF_TYPE_UINT32 => Ok(sys::gguf_get_val_u32(gguf, id)),
        sys::gguf_type_GGUF_TYPE_INT32 => u32::try_from(sys::gguf_get_val_i32(gguf, id)).map_err(|_| invalid(name, "negative")),
        _ => Err(invalid(name, "not a 32-bit integer")),
    }
}

unsafe fn gguf_f32(gguf: *const sys::gguf_context, name: &str) -> Result<f32> {
    let id = gguf_key(gguf, name)?;
    if sys::gguf_get_kv_type(gguf, id) != sys::gguf_type_GGUF_TYPE_FLOAT32 {
        return Err(invalid(name, "not a float32"));
    }
    Ok(sys::gguf_get_val_f32(gguf, id))
}

/// An integer array (any 32/64-bit integer element type) as i64.
pub(crate) unsafe fn gguf_ints(gguf: *const sys::gguf_context, name: &str) -> Result<Vec<i64>> {
    let id = gguf_key(gguf, name)?;
    if sys::gguf_get_kv_type(gguf, id) != sys::gguf_type_GGUF_TYPE_ARRAY {
        return Err(invalid(name, "not an array"));
    }
    let n = sys::gguf_get_arr_n(gguf, id);
    let data = sys::gguf_get_arr_data(gguf, id);
    if n == 0 {
        return Ok(Vec::new());
    }
    if data.is_null() {
        return Err(invalid(name, "null array"));
    }
    Ok(match sys::gguf_get_arr_type(gguf, id) {
        sys::gguf_type_GGUF_TYPE_INT32 => slice::<i32>(data, n).iter().map(|&v| v as i64).collect(),
        sys::gguf_type_GGUF_TYPE_UINT32 => slice::<u32>(data, n).iter().map(|&v| v as i64).collect(),
        sys::gguf_type_GGUF_TYPE_INT64 => slice::<i64>(data, n).to_vec(),
        sys::gguf_type_GGUF_TYPE_UINT64 => slice::<u64>(data, n).iter().map(|&v| v as i64).collect(),
        _ => return Err(invalid(name, "not an integer array")),
    })
}

unsafe fn slice<'a, T>(data: *const std::ffi::c_void, n: usize) -> &'a [T] {
    std::slice::from_raw_parts(data.cast::<T>(), n)
}

pub(crate) unsafe fn gguf_strings(gguf: *const sys::gguf_context, name: &str) -> Result<Vec<String>> {
    let id = gguf_key(gguf, name)?;
    if sys::gguf_get_kv_type(gguf, id) != sys::gguf_type_GGUF_TYPE_ARRAY
        || sys::gguf_get_arr_type(gguf, id) != sys::gguf_type_GGUF_TYPE_STRING
    {
        return Err(invalid(name, "not a string array"));
    }
    (0..sys::gguf_get_arr_n(gguf, id))
        .map(|i| {
            let s = sys::gguf_get_arr_str(gguf, id, i);
            if s.is_null() {
                Err(invalid(name, "null string"))
            } else {
                Ok(CStr::from_ptr(s).to_string_lossy().into_owned())
            }
        })
        .collect()
}
