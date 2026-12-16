//! Getting a Cohere Transcribe 2 GGUF off disk and into a [`Model`]: the metadata keys, the
//! tensor catalog, the weight upload to the chosen backend (Metal / CUDA / Vulkan or CPU) and
//! the BatchNorm fold into the conv module's depthwise convolution.
//!
//! Inference lives in [`crate::model`]; nothing here runs a graph.

use std::ffi::{CStr, CString};
use std::io::{Read, Seek, SeekFrom};
use std::ptr;
use std::time::Instant;

use crate::model::{Model, ModelInfo};
use crate::{align, heads, sys, Error, Result, Tokenizer};

pub(crate) const ARCH: &str = "cohere-transcribe-v2";
const KP: &str = "cohere_transcribe_v2.";

/// A GGUF opened for metadata only (no tensor data). Frees itself.
pub(crate) struct GgufMeta {
    pub gguf: *mut sys::gguf_context,
    pub ctx: *mut sys::ggml_context,
}

impl GgufMeta {
    pub fn open(path: &str) -> Result<Self> {
        let c_path = CString::new(path).map_err(|_| Error::InvalidPath)?;
        let mut ctx = ptr::null_mut();
        let gguf = unsafe {
            sys::gguf_init_from_file(
                c_path.as_ptr(),
                sys::gguf_init_params {
                    no_alloc: true,
                    ctx: &mut ctx,
                },
            )
        };
        if gguf.is_null() {
            return Err(Error::Load(path.to_owned()));
        }
        Ok(Self { gguf, ctx })
    }

    /// Hands both contexts to the caller, who must free them.
    fn into_raw(self) -> (*mut sys::gguf_context, *mut sys::ggml_context) {
        let raw = (self.gguf, self.ctx);
        std::mem::forget(self);
        raw
    }
}

impl Drop for GgufMeta {
    fn drop(&mut self) {
        unsafe {
            if !self.ctx.is_null() {
                sys::ggml_free(self.ctx);
            }
            sys::gguf_free(self.gguf);
        }
    }
}

impl Model {
    /// Reads GGUF metadata only (no tensor data).
    pub fn metadata(path: &str) -> Result<ModelInfo> {
        let meta = GgufMeta::open(path)?;
        unsafe { read_info(meta.gguf) }
    }

    /// Loads the model. With `use_gpu`, weights go to the first GPU backend (Metal on macOS)
    /// and fall back to the CPU when there is none. `COHERE_CPU=1` forces the CPU.
    pub fn load(path: &str, use_gpu: bool) -> Result<Self> {
        let started = Instant::now();
        eprintln!("[cohere][load] begin path={path} use_gpu={use_gpu}");
        let meta = GgufMeta::open(path)?;
        let info = unsafe { read_info(meta.gguf)? };
        let tokenizer = unsafe { Tokenizer::load(meta.gguf)? };
        let head_params = unsafe { heads::HeadParams::read(meta.gguf)? };
        let aligner = unsafe { align::AlignTokenizer::read(meta.gguf)? };
        let (gguf, weights) = meta.into_raw();
        let cpu = unsafe { crate::runtime::init_cpu_backend(crate::runtime::cpu_threads()) };
        if cpu.is_null() {
            unsafe {
                sys::ggml_free(weights);
                sys::gguf_free(gguf);
            }
            return Err(Error::Ggml("cpu backend init"));
        }
        let gpu = if use_gpu && std::env::var_os("COHERE_CPU").is_none() {
            unsafe { crate::runtime::init_gpu_backend() }
        } else {
            ptr::null_mut()
        };
        // From here on Drop frees whatever is set.
        let mut model = Model {
            gguf,
            weights,
            buffer: ptr::null_mut(),
            backend: if gpu.is_null() { cpu } else { gpu },
            cpu: if gpu.is_null() { None } else { Some(cpu) },
            info,
            tokenizer,
            head_params,
            aligner,
        };
        unsafe {
            model.buffer = sys::ggml_backend_alloc_ctx_tensors(model.weights, model.backend);
            if model.buffer.is_null() {
                return Err(Error::Ggml("weight buffer allocation"));
            }
            sys::ggml_backend_buffer_set_usage(model.buffer, sys::ggml_backend_buffer_usage_GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            upload_tensors(path, model.gguf, model.weights)?;
        }
        model.validate_tensor_catalog()?;
        unsafe { model.fold_batchnorm()? };
        eprintln!(
            "[cohere][load] done elapsed_ms={} variant={} enc_layers={} dec_layers={} backend={}",
            started.elapsed().as_millis(),
            model.info.variant,
            model.info.encoder_layers,
            model.info.decoder_layers,
            if model.cpu.is_some() { "gpu" } else { "cpu" }
        );
        Ok(model)
    }

    pub(crate) fn tensor(&self, name: &str) -> Option<*mut sys::ggml_tensor> {
        let name = CString::new(name).ok()?;
        let tensor = unsafe { sys::ggml_get_tensor(self.weights, name.as_ptr()) };
        (!tensor.is_null()).then_some(tensor)
    }

    pub(crate) fn req(&self, name: &str) -> Result<*mut sys::ggml_tensor> {
        self.tensor(name).ok_or_else(|| Error::MissingTensor(name.to_owned()))
    }

    fn validate_tensor_catalog(&self) -> Result<()> {
        for name in [
            "enc.pre.out.weight",
            "enc.pre.out.bias",
            "enc.out_norm.weight",
            "enc.bridge.weight",
            "dec.emb.weight",
            "dec.out_norm.weight",
        ] {
            self.req(name)?;
        }
        for i in [0, 2, 3, 5, 6] {
            self.req(&format!("enc.pre.conv.{i}.weight"))?;
            self.req(&format!("enc.pre.conv.{i}.bias"))?;
        }
        for layer in 0..self.info.encoder_layers {
            for suffix in ENCODER_TENSORS {
                self.req(&format!("enc.blk.{layer}.{suffix}"))?;
            }
        }
        for layer in 0..self.info.decoder_layers {
            for suffix in DECODER_TENSORS {
                self.req(&format!("dec.blk.{layer}.{suffix}"))?;
            }
        }
        Ok(())
    }

    /// Inference-mode BatchNorm folded into the depthwise conv: w *= s, b = (b - mean) * s + beta,
    /// s = gamma / sqrt(var + 1e-5) (PyTorch's BatchNorm1d eps; the GGUF keeps the raw statistics).
    unsafe fn fold_batchnorm(&self) -> Result<()> {
        let d = self.info.encoder_dim;
        let k = self.info.conv_kernel;
        for layer in 0..self.info.encoder_layers {
            let p = format!("enc.blk.{layer}.conv.");
            let get = |name: &str| -> Result<(*mut sys::ggml_tensor, Vec<f32>)> {
                let t = self.req(&format!("{p}{name}"))?;
                if (*t).type_ != sys::ggml_type_GGML_TYPE_F32 {
                    return Err(Error::InvalidMetadata {
                        key: format!("{p}{name}"),
                        message: "expected F32".into(),
                    });
                }
                let mut v = vec![0f32; sys::ggml_nelements(t) as usize];
                sys::ggml_backend_tensor_get(t, v.as_mut_ptr().cast(), 0, v.len() * 4);
                Ok((t, v))
            };
            let (_, mean) = get("bn.mean")?;
            let (_, var) = get("bn.var")?;
            let (_, gamma) = get("bn.weight")?;
            let (_, beta) = get("bn.bias")?;
            let (w_t, mut w) = get("dw.weight")?;
            let (b_t, mut b) = get("dw.bias")?;
            if w.len() != d * k || b.len() != d {
                return Err(Error::InvalidMetadata {
                    key: format!("{p}dw.weight"),
                    message: format!("shape {} / {} for d={d} k={k}", w.len(), b.len()),
                });
            }
            for c in 0..d {
                let s = gamma[c] / (var[c] + 1e-5).sqrt();
                for i in 0..k {
                    w[c * k + i] *= s;
                }
                b[c] = (b[c] - mean[c]) * s + beta[c];
            }
            sys::ggml_backend_tensor_set(w_t, w.as_ptr().cast(), 0, w.len() * 4);
            sys::ggml_backend_tensor_set(b_t, b.as_ptr().cast(), 0, b.len() * 4);
        }
        Ok(())
    }
}

const ENCODER_TENSORS: &[&str] = &[
    "ff1.norm.weight",
    "ff1.gate.weight",
    "ff1.gate.bias",
    "ff1.up.weight",
    "ff1.up.bias",
    "ff1.down.weight",
    "ff1.down.bias",
    "attn.norm.weight",
    "attn.q.weight",
    "attn.k.weight",
    "attn.v.weight",
    "attn.q_norm.weight",
    "attn.k_norm.weight",
    "attn.out.weight",
    "attn.out.bias",
    "conv.norm.weight",
    "conv.pw1.weight",
    "conv.pw1.bias",
    "conv.dw.weight",
    "conv.dw.bias",
    "conv.bn.weight",
    "conv.bn.bias",
    "conv.bn.mean",
    "conv.bn.var",
    "conv.pw2.weight",
    "conv.pw2.bias",
    "ff2.norm.weight",
    "ff2.gate.weight",
    "ff2.gate.bias",
    "ff2.up.weight",
    "ff2.up.bias",
    "ff2.down.weight",
    "ff2.down.bias",
];

const DECODER_TENSORS: &[&str] = &[
    "attn_norm.weight",
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_o.weight",
    "attn_q_norm.weight",
    "attn_k_norm.weight",
    "cross_norm.weight",
    "cross_q.weight",
    "cross_k.weight",
    "cross_v.weight",
    "cross_o.weight",
    "cross_q_norm.weight",
    "cross_k_norm.weight",
    "ffn_norm.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
];

/// Streams every tensor's bytes from the file into its (already allocated) backend storage.
unsafe fn upload_tensors(path: &str, gguf: *mut sys::gguf_context, ctx: *mut sys::ggml_context) -> Result<()> {
    let load_err = |what: &str| Error::Load(format!("{path}: {what}"));
    let mut file = std::fs::File::open(path).map_err(|e| load_err(&e.to_string()))?;
    let data_offset = sys::gguf_get_data_offset(gguf) as u64;
    let count = sys::gguf_get_n_tensors(gguf);
    let mut scratch = Vec::new();
    for i in 0..count {
        let name = sys::gguf_get_tensor_name(gguf, i);
        let tensor = sys::ggml_get_tensor(ctx, name);
        if tensor.is_null() {
            return Err(load_err("tensor missing from context"));
        }
        let size = sys::ggml_nbytes(tensor);
        file.seek(SeekFrom::Start(data_offset + sys::gguf_get_tensor_offset(gguf, i) as u64))
            .map_err(|e| load_err(&e.to_string()))?;
        if sys::ggml_backend_buffer_is_host((*tensor).buffer) {
            let dst = std::slice::from_raw_parts_mut((*tensor).data.cast::<u8>(), size);
            file.read_exact(dst).map_err(|e| load_err(&e.to_string()))?;
        } else {
            scratch.resize(size, 0u8);
            file.read_exact(&mut scratch).map_err(|e| load_err(&e.to_string()))?;
            sys::ggml_backend_tensor_set(tensor, scratch.as_ptr().cast(), 0, size);
        }
    }
    Ok(())
}

unsafe fn read_info(g: *const sys::gguf_context) -> Result<ModelInfo> {
    let architecture = string(g, "general.architecture")?;
    if architecture != ARCH {
        return Err(Error::UnsupportedArchitecture(architecture));
    }
    let u = |k: &str| u32_value(g, &format!("{KP}{k}")).map(|v| v as usize);
    let f = |k: &str| f32_value(g, &format!("{KP}{k}"));
    let encoder_layers = u("encoder.n_layers")?;
    let name = optional_string(g, "general.name").unwrap_or_default();
    let variant = if name.to_lowercase().contains("nano") {
        "nano".to_owned()
    } else if encoder_layers >= 48 {
        "2b".to_owned()
    } else {
        "nano".to_owned()
    };
    let languages = strings(g, &format!("{KP}supported_languages"))?;
    let auto_language_token = optional_string(g, &format!("{KP}auto_language_token")).unwrap_or_else(|| "<|unklang|>".into());
    Ok(ModelInfo {
        architecture,
        variant,
        language_detection: !auto_language_token.is_empty(),
        languages,
        auto_language_token,
        prompt_template: strings(g, &format!("{KP}prompt_template"))?,
        transcript_modes: strings(g, &format!("{KP}transcript_modes")).unwrap_or_default(),
        vocab_size: u("vocab_size")?,
        encoder_layers,
        encoder_dim: u("encoder.d_model")?,
        encoder_heads: u("encoder.n_heads")?,
        encoder_ffn: u("encoder.ffn_dim")?,
        conv_kernel: u("encoder.conv_kernel")?,
        encoder_eps: f("encoder.rms_norm_eps")?,
        encoder_rope_theta: f("encoder.rope_theta")?,
        ff_residual_scale: f("encoder.ff_residual_scale")?,
        decoder_layers: u("decoder.n_layers")?,
        decoder_dim: u("decoder.d_model")?,
        decoder_heads: u("decoder.n_heads")?,
        decoder_kv_heads: u("decoder.n_kv_heads")?,
        decoder_head_dim: u("decoder.head_dim")?,
        decoder_eps: f("decoder.rms_norm_eps")?,
        decoder_rope_theta: f("decoder.rope_theta")?,
        max_ctx: u("decoder.max_ctx")?,
        max_length: u("decoder.max_length")?,
        eos_token: u32_value(g, "tokenizer.ggml.eos_token_id").unwrap_or(3) as i32,
        ctc_layer: u("ctc.layer")?,
        boundary_layer: u("wb.layer")?,
        sample_rate: u("audio.sample_rate")?,
        n_mels: u("audio.n_mels")?,
        n_fft: u("audio.n_fft")?,
        hop_length: u("audio.hop_length")?,
        win_length: u("audio.win_length")?,
        preemphasis: f("audio.preemphasis")?,
        dither: f("audio.dither").unwrap_or(1e-5),
        max_clip_s: u("audio.max_clip_s")?,
        split_search_s: u("audio.overlap_chunk_s")?,
        tensor_count: sys::gguf_get_n_tensors(g) as usize,
    })
}

pub(crate) unsafe fn find_key(g: *const sys::gguf_context, name: &str) -> Option<i64> {
    let c_name = CString::new(name).ok()?;
    let id = sys::gguf_find_key(g, c_name.as_ptr());
    (id >= 0).then_some(id)
}

unsafe fn key(g: *const sys::gguf_context, name: &str) -> Result<i64> {
    find_key(g, name).ok_or_else(|| Error::MissingMetadata(name.to_owned()))
}

fn invalid(key: &str, message: impl Into<String>) -> Error {
    Error::InvalidMetadata {
        key: key.to_owned(),
        message: message.into(),
    }
}

pub(crate) unsafe fn string(g: *const sys::gguf_context, name: &str) -> Result<String> {
    let id = key(g, name)?;
    if sys::gguf_get_kv_type(g, id) != sys::gguf_type_GGUF_TYPE_STRING {
        return Err(invalid(name, "not a string"));
    }
    let value = sys::gguf_get_val_str(g, id);
    if value.is_null() {
        return Err(invalid(name, "null string"));
    }
    Ok(CStr::from_ptr(value).to_string_lossy().into_owned())
}

pub(crate) unsafe fn optional_string(g: *const sys::gguf_context, name: &str) -> Option<String> {
    string(g, name).ok()
}

/// A string array (raw bytes, as tokens may hold invalid UTF-8 fragments).
pub(crate) unsafe fn byte_strings(g: *const sys::gguf_context, name: &str) -> Result<Vec<Vec<u8>>> {
    let id = key(g, name)?;
    if sys::gguf_get_kv_type(g, id) != sys::gguf_type_GGUF_TYPE_ARRAY
        || sys::gguf_get_arr_type(g, id) != sys::gguf_type_GGUF_TYPE_STRING
    {
        return Err(invalid(name, "not a string array"));
    }
    (0..sys::gguf_get_arr_n(g, id))
        .map(|i| {
            let value = sys::gguf_get_arr_str(g, id, i);
            if value.is_null() {
                Err(invalid(name, format!("null string at {i}")))
            } else {
                Ok(CStr::from_ptr(value).to_bytes().to_vec())
            }
        })
        .collect()
}

pub(crate) unsafe fn strings(g: *const sys::gguf_context, name: &str) -> Result<Vec<String>> {
    Ok(byte_strings(g, name)?
        .into_iter()
        .map(|s| String::from_utf8_lossy(&s).into_owned())
        .collect())
}

/// An integer array of any width, widened to i64.
pub(crate) unsafe fn int_array(g: *const sys::gguf_context, name: &str) -> Result<Vec<i64>> {
    let id = key(g, name)?;
    if sys::gguf_get_kv_type(g, id) != sys::gguf_type_GGUF_TYPE_ARRAY {
        return Err(invalid(name, "not an array"));
    }
    let n = sys::gguf_get_arr_n(g, id);
    let data = sys::gguf_get_arr_data(g, id);
    if data.is_null() && n > 0 {
        return Err(invalid(name, "null array"));
    }
    let t = sys::gguf_get_arr_type(g, id);
    let out = match t {
        x if x == sys::gguf_type_GGUF_TYPE_INT32 => std::slice::from_raw_parts(data.cast::<i32>(), n)
            .iter()
            .map(|&v| v as i64)
            .collect(),
        x if x == sys::gguf_type_GGUF_TYPE_UINT32 => std::slice::from_raw_parts(data.cast::<u32>(), n)
            .iter()
            .map(|&v| v as i64)
            .collect(),
        x if x == sys::gguf_type_GGUF_TYPE_INT64 => std::slice::from_raw_parts(data.cast::<i64>(), n).to_vec(),
        x if x == sys::gguf_type_GGUF_TYPE_UINT64 => std::slice::from_raw_parts(data.cast::<u64>(), n)
            .iter()
            .map(|&v| v as i64)
            .collect(),
        _ => return Err(invalid(name, "not an integer array")),
    };
    Ok(out)
}

pub(crate) unsafe fn u32_value(g: *const sys::gguf_context, name: &str) -> Result<u32> {
    let id = key(g, name)?;
    let t = sys::gguf_get_kv_type(g, id);
    match t {
        x if x == sys::gguf_type_GGUF_TYPE_UINT32 => Ok(sys::gguf_get_val_u32(g, id)),
        x if x == sys::gguf_type_GGUF_TYPE_INT32 => Ok(sys::gguf_get_val_i32(g, id) as u32),
        _ => Err(invalid(name, "not a 32-bit integer")),
    }
}

pub(crate) unsafe fn f32_value(g: *const sys::gguf_context, name: &str) -> Result<f32> {
    let id = key(g, name)?;
    if sys::gguf_get_kv_type(g, id) != sys::gguf_type_GGUF_TYPE_FLOAT32 {
        return Err(invalid(name, "not a float"));
    }
    Ok(sys::gguf_get_val_f32(g, id))
}
