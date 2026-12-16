//! The transformer decoder: token embedding (tied with the output head), then per layer causal
//! GQA self-attention (QK-norm + NEOX RoPE, F32 KV cache), cross-attention over the bridged
//! encoder states (K/V computed once per chunk) and a SwiGLU FFN; greedy decoding to EOS.

use crate::model::Model;
use crate::ops::{attend, rms, rope, Tensor};
use crate::runtime::{read_f32, Graph, Input, Persistent, Runtime};
use crate::{sys, Result};

/// Per-layer cross-attention keys (hd, T_enc, H) and transposed values (T_enc, hd, H).
pub(crate) struct CrossKv {
    _storage: Persistent,
    k: Vec<Tensor>,
    vt: Vec<Tensor>,
}

/// Self-attention cache, (hd, ctx_len, n_kv_heads, layers) each for K and V.
pub(crate) struct KvCache {
    _storage: Persistent,
    k: Tensor,
    v: Tensor,
    pub len: usize,
}

impl Model {
    fn decoder_context(&self) -> usize {
        self.info.max_length.min(self.info.max_ctx)
    }

    /// Bridges the encoder states to the decoder width and projects every layer's cross K/V.
    pub(crate) fn prepare_cross(&self, rt: &Runtime, enc: &[f32], t_enc: usize) -> Result<CrossKv> {
        let info = &self.info;
        let (layers, heads, hd) = (info.decoder_layers, info.decoder_heads as i64, info.decoder_head_dim as i64);
        let t = t_enc as i64;
        unsafe {
            let mut k = Vec::with_capacity(layers);
            let mut vt = Vec::with_capacity(layers);
            let storage = Persistent::new(self.backend, 2 * layers, |ctx| {
                for _ in 0..layers {
                    k.push(sys::ggml_new_tensor_3d(ctx, sys::ggml_type_GGML_TYPE_F32, hd, t, heads));
                    vt.push(sys::ggml_new_tensor_3d(ctx, sys::ggml_type_GGML_TYPE_F32, t, hd, heads));
                }
            })?;
            let mut graph = Graph::new()?;
            let ctx = graph.ctx;
            let input = graph.input(sys::ggml_new_tensor_2d(
                ctx,
                sys::ggml_type_GGML_TYPE_F32,
                info.encoder_dim as i64,
                t,
            ));
            let mem = sys::ggml_mul_mat(ctx, self.req("enc.bridge.weight")?, input); // (d_dec, T)
            for il in 0..layers {
                let p = format!("dec.blk.{il}.");
                let key = sys::ggml_reshape_3d(
                    ctx,
                    sys::ggml_mul_mat(ctx, self.req(&format!("{p}cross_k.weight"))?, mem),
                    hd,
                    heads,
                    t,
                );
                let key = rms(ctx, key, self.req(&format!("{p}cross_k_norm.weight"))?, info.decoder_eps);
                let value = sys::ggml_reshape_3d(
                    ctx,
                    sys::ggml_mul_mat(ctx, self.req(&format!("{p}cross_v.weight"))?, mem),
                    hd,
                    heads,
                    t,
                );
                graph.expand(sys::ggml_cpy(ctx, sys::ggml_permute(ctx, key, 0, 2, 1, 3), k[il]));
                graph.expand(sys::ggml_cpy(ctx, sys::ggml_permute(ctx, value, 1, 2, 0, 3), vt[il]));
            }
            rt.compute(&graph, &[(input, Input::F32(enc))])?;
            Ok(CrossKv {
                _storage: storage,
                k,
                vt,
            })
        }
    }

    pub(crate) fn new_kv_cache(&self) -> Result<KvCache> {
        let info = &self.info;
        let dims = [
            info.decoder_head_dim as i64,
            self.decoder_context() as i64,
            info.decoder_kv_heads as i64,
            info.decoder_layers as i64,
        ];
        let (mut k, mut v) = (std::ptr::null_mut(), std::ptr::null_mut());
        let storage = unsafe {
            Persistent::new(self.backend, 2, |ctx| {
                k = sys::ggml_new_tensor_4d(ctx, sys::ggml_type_GGML_TYPE_F32, dims[0], dims[1], dims[2], dims[3]);
                v = sys::ggml_new_tensor_4d(ctx, sys::ggml_type_GGML_TYPE_F32, dims[0], dims[1], dims[2], dims[3]);
            })?
        };
        Ok(KvCache {
            _storage: storage,
            k,
            v,
            len: 0,
        })
    }

    /// Feeds `ids` at positions [cache.len, cache.len + ids.len()) and returns the last position's logits.
    pub(crate) fn decoder_step(&self, rt: &Runtime, cross: &CrossKv, cache: &mut KvCache, ids: &[i32]) -> Result<Vec<f32>> {
        let info = &self.info;
        let (heads, kv_heads, hd) = (
            info.decoder_heads as i64,
            info.decoder_kv_heads as i64,
            info.decoder_head_dim as i64,
        );
        let eps = info.decoder_eps;
        let t = ids.len() as i64;
        let n_past = cache.len as i64;
        let lk = n_past + t;
        let scale = 1.0 / (hd as f32).sqrt();
        unsafe {
            let mut graph = Graph::new()?;
            let ctx = graph.ctx;
            let tid = graph.input(sys::ggml_new_tensor_1d(ctx, sys::ggml_type_GGML_TYPE_I32, t));
            let pos = graph.input(sys::ggml_new_tensor_1d(ctx, sys::ggml_type_GGML_TYPE_I32, t));
            let mask = (t > 1).then(|| graph.input(sys::ggml_new_tensor_2d(ctx, sys::ggml_type_GGML_TYPE_F32, lk, t)));
            let emb = self.req("dec.emb.weight")?;
            let mut x = sys::ggml_get_rows(ctx, emb, tid); // (d, T)
            for il in 0..info.decoder_layers {
                let p = format!("dec.blk.{il}.");
                let w = |n: &str| self.req(&format!("{p}{n}"));
                // Causal self-attention over the cache plus this step's tokens.
                let h = rms(ctx, x, w("attn_norm.weight")?, eps);
                let q = sys::ggml_reshape_3d(ctx, sys::ggml_mul_mat(ctx, w("attn_q.weight")?, h), hd, heads, t);
                let q = rope(ctx, rms(ctx, q, w("attn_q_norm.weight")?, eps), pos, info.decoder_rope_theta);
                let k = sys::ggml_reshape_3d(ctx, sys::ggml_mul_mat(ctx, w("attn_k.weight")?, h), hd, kv_heads, t);
                let k = rope(ctx, rms(ctx, k, w("attn_k_norm.weight")?, eps), pos, info.decoder_rope_theta);
                let v = sys::ggml_reshape_3d(ctx, sys::ggml_mul_mat(ctx, w("attn_v.weight")?, h), hd, kv_heads, t);
                let k_new = sys::ggml_cont(ctx, sys::ggml_permute(ctx, k, 0, 2, 1, 3)); // (hd, T, KV)
                let v_new = sys::ggml_cont(ctx, sys::ggml_permute(ctx, v, 0, 2, 1, 3));
                let k_all = self.cache_append(&mut graph, cache.k, k_new, il, n_past);
                let v_all = self.cache_append(&mut graph, cache.v, v_new, il, n_past);
                let vt = sys::ggml_cont(ctx, sys::ggml_permute(ctx, v_all, 1, 0, 2, 3)); // (Lk, hd, KV)
                let qp = sys::ggml_cont(ctx, sys::ggml_permute(ctx, q, 0, 2, 1, 3)); // (hd, T, H)
                let att = attend(ctx, qp, k_all, vt, mask, scale);
                x = sys::ggml_add(ctx, x, sys::ggml_mul_mat(ctx, w("attn_o.weight")?, att));

                // Cross-attention over the encoder.
                let h = rms(ctx, x, w("cross_norm.weight")?, eps);
                let q = sys::ggml_reshape_3d(ctx, sys::ggml_mul_mat(ctx, w("cross_q.weight")?, h), hd, heads, t);
                let q = rms(ctx, q, w("cross_q_norm.weight")?, eps);
                let qp = sys::ggml_cont(ctx, sys::ggml_permute(ctx, q, 0, 2, 1, 3));
                let att = attend(ctx, qp, cross.k[il], cross.vt[il], None, scale);
                x = sys::ggml_add(ctx, x, sys::ggml_mul_mat(ctx, w("cross_o.weight")?, att));

                // SwiGLU FFN, no biases.
                let h = rms(ctx, x, w("ffn_norm.weight")?, eps);
                let g = sys::ggml_silu(ctx, sys::ggml_mul_mat(ctx, w("ffn_gate.weight")?, h));
                let u = sys::ggml_mul_mat(ctx, w("ffn_up.weight")?, h);
                x = sys::ggml_add(
                    ctx,
                    x,
                    sys::ggml_mul_mat(ctx, w("ffn_down.weight")?, sys::ggml_mul(ctx, g, u)),
                );
            }
            let last = sys::ggml_view_2d(ctx, x, (*x).ne[0], 1, (*x).nb[1], (t as usize - 1) * (*x).nb[1]);
            let last = rms(ctx, last, self.req("dec.out_norm.weight")?, eps);
            let logits = sys::ggml_mul_mat(ctx, emb, last); // tied head, (V, 1)
            graph.output(logits);

            let ids_in: Vec<i32> = ids.to_vec();
            let positions: Vec<i32> = (n_past as i32..lk as i32).collect();
            let mask_values: Vec<f32> = if t > 1 {
                (0..t)
                    .flat_map(|i| (0..lk).map(move |j| if j <= n_past + i { 0.0 } else { f32::NEG_INFINITY }))
                    .collect()
            } else {
                Vec::new()
            };
            let mut inputs = vec![(tid, Input::I32(&ids_in)), (pos, Input::I32(&positions))];
            if let Some(mask) = mask {
                inputs.push((mask, Input::F32(&mask_values)));
            }
            rt.compute(&graph, &inputs)?;
            cache.len += ids.len();
            Ok(read_f32(logits))
        }
    }

    /// Writes `new` (hd, T, KV) into layer `il`'s cache slots at `n_past` and returns the layer's
    /// keys/values for positions [0, n_past + T) (the past read from the cache, disjoint from
    /// the write, so node order does not matter).
    unsafe fn cache_append(&self, graph: &mut Graph, cache: Tensor, new: Tensor, il: usize, n_past: i64) -> Tensor {
        let ctx = graph.ctx;
        let (hd, t, kv) = ((*new).ne[0], (*new).ne[1], (*new).ne[2]);
        let nb = (*cache).nb;
        let slot = sys::ggml_view_3d(ctx, cache, hd, t, kv, nb[1], nb[2], il * nb[3] + n_past as usize * nb[1]);
        graph.expand(sys::ggml_cpy(ctx, new, slot));
        if n_past == 0 {
            return new;
        }
        let past = sys::ggml_view_3d(ctx, cache, hd, n_past, kv, nb[1], nb[2], il * nb[3]);
        sys::ggml_concat(ctx, sys::ggml_cont(ctx, past), new, 1)
    }

    /// Greedy decoding after `prompt` until EOS or `max_length` tokens in total. Returns the new ids.
    pub(crate) fn greedy(&self, rt: &Runtime, cross: &CrossKv, prompt: &[i32]) -> Result<Vec<i32>> {
        let limit = self.decoder_context();
        let mut cache = self.new_kv_cache()?;
        let mut logits = self.decoder_step(rt, cross, &mut cache, prompt)?;
        let mut out = Vec::new();
        while prompt.len() + out.len() < limit {
            let token = argmax(&logits);
            if token == self.info.eos_token {
                break;
            }
            out.push(token);
            if prompt.len() + out.len() >= limit {
                break;
            }
            logits = self.decoder_step(rt, cross, &mut cache, &[token])?;
        }
        Ok(out)
    }
}

fn argmax(values: &[f32]) -> i32 {
    let mut best = 0;
    for (i, v) in values.iter().enumerate() {
        if *v > values[best] {
            best = i;
        }
    }
    best as i32
}
