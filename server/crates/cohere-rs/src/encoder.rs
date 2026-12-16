//! The encoder graph: 8x conv subsampling, then FastConformer blocks with RMSNorm, SwiGLU
//! macaron FFNs, QK-norm + RoPE bidirectional self-attention and a GLU depthwise conv module
//! (BatchNorm folded at load), closed by a final RMSNorm. The timestamp heads are built on the
//! states of blocks `ctc_layer` / `boundary_layer` in the same graph.

use crate::heads::{self, HeadOutputs};
use crate::model::Model;
use crate::ops::{attend, bias4, lin, rms, rope, sigmoid, swiglu, Context, Tensor};
use crate::{sys, Error, Result};

pub(crate) struct EncoderGraph {
    /// Input: log-mel (n_mels, T_mel), F32.
    pub mel: Tensor,
    /// Input: positions 0..T_enc, I32.
    pub pos: Tensor,
    /// Final encoder states (d_enc, T_enc).
    pub output: Tensor,
    pub heads: Option<HeadOutputs>,
    pub frames: usize,
}

pub(crate) unsafe fn build_encoder(ctx: Context, m: &Model, t_mel: usize, with_heads: bool) -> Result<EncoderGraph> {
    let info = &m.info;
    let d = info.encoder_dim as i64;
    let heads_n = info.encoder_heads as i64;
    let hd = d / heads_n;
    let eps = info.encoder_eps;
    let w = |name: &str| m.req(name);
    let b = |name: &str| m.req(name).map(Some);

    let mel = sys::ggml_new_tensor_2d(ctx, sys::ggml_type_GGML_TYPE_F32, info.n_mels as i64, t_mel as i64);
    sys::ggml_set_input(mel);

    // Subsampling: conv3x3 s2 -> SiLU -> dw3x3 s2 -> pw -> SiLU -> dw3x3 s2 -> pw -> SiLU.
    let pre = |i: usize| -> Result<(Tensor, Tensor)> {
        Ok((w(&format!("enc.pre.conv.{i}.weight"))?, w(&format!("enc.pre.conv.{i}.bias"))?))
    };
    let (w0, b0) = pre(0)?;
    let (w2, b2) = pre(2)?;
    let (w3, b3) = pre(3)?;
    let (w5, b5) = pre(5)?;
    let (w6, b6) = pre(6)?;
    let mut x = sys::ggml_conv_2d(ctx, w0, mel, 2, 2, 1, 1, 1, 1);
    x = sys::ggml_silu(ctx, sys::ggml_add(ctx, x, bias4(ctx, b0)));
    x = sys::ggml_add(ctx, sys::ggml_conv_2d_dw_direct(ctx, w2, x, 2, 2, 1, 1, 1, 1), bias4(ctx, b2));
    x = sys::ggml_silu(
        ctx,
        sys::ggml_add(ctx, sys::ggml_conv_2d(ctx, w3, x, 1, 1, 0, 0, 1, 1), bias4(ctx, b3)),
    );
    x = sys::ggml_add(ctx, sys::ggml_conv_2d_dw_direct(ctx, w5, x, 2, 2, 1, 1, 1, 1), bias4(ctx, b5));
    x = sys::ggml_silu(
        ctx,
        sys::ggml_add(ctx, sys::ggml_conv_2d(ctx, w6, x, 1, 1, 0, 0, 1, 1), bias4(ctx, b6)),
    );
    // (F', T', C) -> torch's (T', C, F') flatten: feature index c * F' + f.
    let fp = (*x).ne[0];
    let t = (*x).ne[1];
    let channels = (*x).ne[2];
    x = sys::ggml_cont(ctx, sys::ggml_permute(ctx, x, 0, 2, 1, 3));
    x = sys::ggml_reshape_2d(ctx, x, fp * channels, t);
    x = lin(ctx, x, w("enc.pre.out.weight")?, b("enc.pre.out.bias")?); // (d, T)

    let pos = sys::ggml_new_tensor_1d(ctx, sys::ggml_type_GGML_TYPE_I32, t);
    sys::ggml_set_input(pos);

    let scale = 1.0 / (hd as f32).sqrt();
    let k = info.conv_kernel as i64;
    let mut ctc_hidden = None;
    let mut boundary_hidden = None;
    for il in 0..info.encoder_layers {
        let p = format!("enc.blk.{il}.");
        let lw = |n: &str| w(&format!("{p}{n}"));
        let lb = |n: &str| b(&format!("{p}{n}"));
        let ff = |ctx: Context, x: Tensor, which: &str| -> Result<Tensor> {
            let h = rms(ctx, x, lw(&format!("{which}.norm.weight"))?, eps);
            let h = swiglu(
                ctx,
                h,
                (lw(&format!("{which}.gate.weight"))?, lb(&format!("{which}.gate.bias"))?),
                (lw(&format!("{which}.up.weight"))?, lb(&format!("{which}.up.bias"))?),
                (lw(&format!("{which}.down.weight"))?, lb(&format!("{which}.down.bias"))?),
            );
            Ok(sys::ggml_add(ctx, x, sys::ggml_scale(ctx, h, info.ff_residual_scale)))
        };
        x = ff(ctx, x, "ff1")?;

        // Bidirectional self-attention with per-head RMS QK-norm and NEOX RoPE.
        let h = rms(ctx, x, lw("attn.norm.weight")?, eps);
        let proj =
            |wn: &str| -> Result<Tensor> { Ok(sys::ggml_reshape_3d(ctx, sys::ggml_mul_mat(ctx, lw(wn)?, h), hd, heads_n, t)) };
        let q = rope(
            ctx,
            rms(ctx, proj("attn.q.weight")?, lw("attn.q_norm.weight")?, eps),
            pos,
            info.encoder_rope_theta,
        );
        let kk = rope(
            ctx,
            rms(ctx, proj("attn.k.weight")?, lw("attn.k_norm.weight")?, eps),
            pos,
            info.encoder_rope_theta,
        );
        let v = proj("attn.v.weight")?;
        let q = sys::ggml_cont(ctx, sys::ggml_permute(ctx, q, 0, 2, 1, 3)); // (hd, T, H)
        let kk = sys::ggml_cont(ctx, sys::ggml_permute(ctx, kk, 0, 2, 1, 3)); // (hd, T, H)
        let vt = sys::ggml_cont(ctx, sys::ggml_permute(ctx, v, 1, 2, 0, 3)); // (T, hd, H)
        let att = attend(ctx, q, kk, vt, None, scale);
        x = sys::ggml_add(ctx, x, lin(ctx, att, lw("attn.out.weight")?, lb("attn.out.bias")?));

        // Conv module: pw1 -> GLU -> depthwise (BN folded) -> SiLU -> pw2.
        let mut h = rms(ctx, x, lw("conv.norm.weight")?, eps);
        h = lin(ctx, h, lw("conv.pw1.weight")?, lb("conv.pw1.bias")?); // (2d, T)
        let es = sys::ggml_element_size(h);
        let value = sys::ggml_view_2d(ctx, h, d, t, (*h).nb[1], 0);
        let gate = sys::ggml_view_2d(ctx, h, d, t, (*h).nb[1], d as usize * es);
        h = sys::ggml_mul(ctx, value, sigmoid(ctx, gate));
        h = sys::ggml_cont(ctx, sys::ggml_transpose(ctx, h)); // (T, d)
        h = sys::ggml_reshape_4d(ctx, h, t, 1, d, 1);
        let dw = sys::ggml_reshape_4d(ctx, lw("conv.dw.weight")?, k, 1, 1, d);
        h = sys::ggml_conv_2d_dw_direct(ctx, dw, h, 1, 1, ((k - 1) / 2) as i32, 0, 1, 1);
        h = sys::ggml_cont(ctx, sys::ggml_permute(ctx, h, 1, 2, 0, 3)); // (d, T)
        h = sys::ggml_reshape_2d(ctx, h, d, t);
        h = sys::ggml_silu(ctx, sys::ggml_add(ctx, h, lw("conv.dw.bias")?));
        x = sys::ggml_add(ctx, x, lin(ctx, h, lw("conv.pw2.weight")?, lb("conv.pw2.bias")?));

        x = ff(ctx, x, "ff2")?;
        if il == info.ctc_layer {
            ctc_hidden = Some(x);
        }
        if il == info.boundary_layer {
            boundary_hidden = Some(x);
        }
    }
    let output = rms(ctx, x, w("enc.out_norm.weight")?, eps);

    let heads = if with_heads {
        let (Some(ctc), Some(boundary)) = (ctc_hidden, boundary_hidden) else {
            return Err(Error::InvalidMetadata {
                key: "cohere_transcribe_v2.ctc.layer / wb.layer".into(),
                message: format!("beyond the {} encoder layers", info.encoder_layers),
            });
        };
        let weight = |name: &str| m.tensor(name);
        Some(heads::build_heads(ctx, &weight, ctc, boundary, mel, &m.head_params)?)
    } else {
        None
    };
    Ok(EncoderGraph {
        mel,
        pos,
        output,
        heads,
        frames: t as usize,
    })
}
