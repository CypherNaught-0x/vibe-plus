//! Unsafe graph-building primitives shared by the encoder and decoder.
//!
//! Layout convention: activations are (d, T) with d the fast axis (ggml ne[0]).

use crate::sys;

pub(crate) type Tensor = *mut sys::ggml_tensor;
pub(crate) type Context = *mut sys::ggml_context;

/// RMSNorm over ne[0], scaled by `w`.
pub(crate) unsafe fn rms(ctx: Context, x: Tensor, w: Tensor, eps: f32) -> Tensor {
    sys::ggml_mul(ctx, sys::ggml_rms_norm(ctx, x, eps), w)
}

/// `w x + b` (b optional).
pub(crate) unsafe fn lin(ctx: Context, x: Tensor, w: Tensor, b: Option<Tensor>) -> Tensor {
    let y = sys::ggml_mul_mat(ctx, w, x);
    match b {
        Some(b) => sys::ggml_add(ctx, y, b),
        None => y,
    }
}

/// down(silu(gate x + gb) * (up x + ub)) + db.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn swiglu(
    ctx: Context,
    x: Tensor,
    gate: (Tensor, Option<Tensor>),
    up: (Tensor, Option<Tensor>),
    down: (Tensor, Option<Tensor>),
) -> Tensor {
    let g = sys::ggml_silu(ctx, lin(ctx, x, gate.0, gate.1));
    let h = sys::ggml_mul(ctx, g, lin(ctx, x, up.0, up.1));
    lin(ctx, h, down.0, down.1)
}

/// sigmoid(x) = 1 / (1 + exp(-x)) from primitives every GPU backend has (some reject SIGMOID).
pub(crate) unsafe fn sigmoid(ctx: Context, x: Tensor) -> Tensor {
    let x = sys::ggml_cont(ctx, x);
    let e = sys::ggml_exp(ctx, sys::ggml_scale(ctx, x, -1.0));
    let one_plus = sys::ggml_scale_bias(ctx, e, 1.0, 1.0);
    let ones = sys::ggml_fill(ctx, sys::ggml_dup_tensor(ctx, e), 1.0);
    sys::ggml_div(ctx, ones, one_plus)
}

/// NEOX rotary embedding over the first ne[0] dims; x is (hd, H, T), pos is I32 (T).
pub(crate) unsafe fn rope(ctx: Context, x: Tensor, pos: Tensor, theta: f32) -> Tensor {
    let hd = (*x).ne[0] as i32;
    sys::ggml_rope_ext(
        ctx,
        x,
        pos,
        std::ptr::null_mut(),
        hd,
        sys::GGML_ROPE_TYPE_NEOX as i32,
        0,
        theta,
        1.0,
        0.0,
        1.0,
        0.0,
        0.0,
    )
}

/// Eager attention, F32 scores. q: (hd, Tq, H), k: (hd, Tk, Hkv), vt: (Tk, hd, Hkv); H is a
/// multiple of Hkv (GQA by mul_mat broadcast: query head h reads KV head h / (H / Hkv)).
/// Returns (hd * H, Tq).
pub(crate) unsafe fn attend(ctx: Context, q: Tensor, k: Tensor, vt: Tensor, mask: Option<Tensor>, scale: f32) -> Tensor {
    let hd = (*q).ne[0];
    let tq = (*q).ne[1];
    let heads = (*q).ne[2];
    let mut s = sys::ggml_mul_mat(ctx, k, q); // (Tk, Tq, H)
    sys::ggml_mul_mat_set_prec(s, sys::ggml_prec_GGML_PREC_F32);
    s = sys::ggml_soft_max_ext(ctx, s, mask.unwrap_or(std::ptr::null_mut()), scale, 0.0);
    let o = sys::ggml_mul_mat(ctx, vt, s); // (hd, Tq, H)
    let o = sys::ggml_cont(ctx, sys::ggml_permute(ctx, o, 0, 2, 1, 3)); // (hd, H, Tq)
    sys::ggml_reshape_2d(ctx, o, hd * heads, tq)
}

/// A 1-D bias reshaped to broadcast over (W, H, C) conv output channels.
pub(crate) unsafe fn bias4(ctx: Context, b: Tensor) -> Tensor {
    sys::ggml_reshape_4d(ctx, b, 1, 1, (*b).ne[0], 1)
}
