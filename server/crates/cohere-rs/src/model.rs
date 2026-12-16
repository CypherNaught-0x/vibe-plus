//! The loaded model and what it does: run the encoder (with the timestamp heads), decode a
//! chunk, and walk a recording VAD region by region in chunks of at most 35 s.
//!
//! Loading a GGUF into one of these lives in [`crate::load`].

use std::time::Instant;

use crate::align::{self, AlignTokenizer};
use crate::chunk;
use crate::encoder::build_encoder;
use crate::heads::HeadParams;
use crate::mel::{MelConfig, MelFeatures, MelFrontend};
use crate::runtime::{read_f32, Graph, Input, Runtime};
use crate::{sys, Error, Result, Tokenizer};

#[derive(Debug, Clone, PartialEq)]
pub struct ModelInfo {
    pub architecture: String,
    /// "2b" or "nano".
    pub variant: String,
    pub languages: Vec<String>,
    pub language_detection: bool,
    pub auto_language_token: String,
    pub prompt_template: Vec<String>,
    pub transcript_modes: Vec<String>,
    pub vocab_size: usize,
    pub encoder_layers: usize,
    pub encoder_dim: usize,
    pub encoder_heads: usize,
    pub encoder_ffn: usize,
    pub conv_kernel: usize,
    pub encoder_eps: f32,
    pub encoder_rope_theta: f32,
    pub ff_residual_scale: f32,
    pub decoder_layers: usize,
    pub decoder_dim: usize,
    pub decoder_heads: usize,
    pub decoder_kv_heads: usize,
    pub decoder_head_dim: usize,
    pub decoder_eps: f32,
    pub decoder_rope_theta: f32,
    pub max_ctx: usize,
    /// Prompt + generated tokens.
    pub max_length: usize,
    pub eos_token: i32,
    /// Encoder block (0-based) whose output feeds the CTC head.
    pub ctc_layer: usize,
    /// Encoder block (0-based) whose output feeds the word-boundary head.
    pub boundary_layer: usize,
    pub sample_rate: usize,
    pub n_mels: usize,
    pub n_fft: usize,
    pub hop_length: usize,
    pub win_length: usize,
    pub preemphasis: f32,
    pub dither: f32,
    /// Longest chunk the model takes, in seconds.
    pub max_clip_s: usize,
    /// Where a long chunk's split point is searched (its last N seconds).
    pub split_search_s: usize,
    pub tensor_count: usize,
}

/// One timed word. Times are absolute in the input audio, in centiseconds.
#[derive(Debug, Clone, PartialEq)]
pub struct Word {
    pub text: String,
    pub start_cs: i64,
    pub end_cs: i64,
}

/// One VAD region's (or 35 s sub-chunk's) result. Times absolute, centiseconds.
#[derive(Debug, Clone, PartialEq)]
pub struct Transcription {
    pub text: String,
    pub start_cs: i64,
    pub end_cs: i64,
    pub words: Vec<Word>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct LongFormTranscription {
    pub segments: Vec<Transcription>,
}

impl LongFormTranscription {
    pub fn text(&self) -> String {
        self.segments
            .iter()
            .map(|segment| segment.text.trim())
            .filter(|text| !text.is_empty())
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// GGUF metadata, weights on the chosen backend, and the backends themselves.
pub struct Model {
    pub(crate) gguf: *mut sys::gguf_context,
    pub(crate) weights: *mut sys::ggml_context,
    pub(crate) buffer: sys::ggml_backend_buffer_t,
    /// Where the weights live and graphs run (GPU, or the CPU).
    pub(crate) backend: sys::ggml_backend_t,
    /// The CPU fallback for ops the GPU lacks; None when `backend` is the CPU.
    pub(crate) cpu: Option<sys::ggml_backend_t>,
    pub(crate) info: ModelInfo,
    pub(crate) tokenizer: Tokenizer,
    pub(crate) head_params: HeadParams,
    pub(crate) aligner: AlignTokenizer,
}

// The raw GGML handles are owned exclusively by the model and only used through &self / &mut self.
unsafe impl Send for Model {}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe {
            if !self.buffer.is_null() {
                sys::ggml_backend_buffer_free(self.buffer);
            }
            sys::ggml_free(self.weights);
            sys::gguf_free(self.gguf);
            sys::ggml_backend_free(self.backend);
            if let Some(cpu) = self.cpu {
                sys::ggml_backend_free(cpu);
            }
        }
    }
}

/// Encoder output for one chunk, all row-major [frames][dim].
pub struct Encoded {
    pub states: Vec<f32>,
    pub frames: usize,
    pub ctc: Option<(Vec<f32>, usize, usize)>,
    pub boundary: Option<(Vec<f32>, usize, usize)>,
}

/// A decoded span [a, b) of the input.
struct Decoded {
    a: usize,
    b: usize,
    mel_frames: usize,
    ids: Vec<i32>,
    encoded: Encoded,
}

impl Model {
    pub fn info(&self) -> &ModelInfo {
        &self.info
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// True when the weights run on a GPU backend.
    pub fn uses_gpu(&self) -> bool {
        self.cpu.is_some()
    }

    pub(crate) fn runtime(&self) -> Result<Runtime> {
        Runtime::new(self.backend, self.cpu)
    }

    /// The model's log-mel features for one chunk.
    pub fn mel(&self, samples: &[f32]) -> Result<MelFeatures> {
        MelFrontend::new(MelConfig::from_info(&self.info)).compute(samples)
    }

    /// Runs the encoder (and, with `heads`, the timestamp heads) on one chunk's features.
    pub fn encode(&self, features: &MelFeatures, heads: bool) -> Result<Encoded> {
        self.encode_with(&self.runtime()?, features, heads)
    }

    fn encode_with(&self, rt: &Runtime, features: &MelFeatures, heads: bool) -> Result<Encoded> {
        unsafe {
            let mut graph = Graph::new()?;
            let built = build_encoder(graph.ctx, self, features.num_frames, heads)?;
            graph.output(built.output);
            if let Some(h) = &built.heads {
                graph.output(h.ctc);
                if let Some(b) = h.boundary {
                    graph.output(b);
                }
            }
            let positions: Vec<i32> = (0..built.frames as i32).collect();
            rt.compute(
                &graph,
                &[(built.mel, Input::F32(&features.data)), (built.pos, Input::I32(&positions))],
            )?;
            let host = |t: *mut sys::ggml_tensor| (read_f32(t), (*t).ne[1] as usize, (*t).ne[0] as usize);
            Ok(Encoded {
                states: read_f32(built.output),
                frames: built.frames,
                ctc: built.heads.as_ref().map(|h| host(h.ctc)),
                boundary: built.heads.as_ref().and_then(|h| h.boundary).map(host),
            })
        }
    }

    /// Mel -> encoder -> greedy decode of samples [a, b). A chunk whose decode loops is cut at
    /// its quietest point and both halves decoded on their own, while a looping part is >= 2 s.
    fn decode_span(
        &self,
        rt: &Runtime,
        samples: &[f32],
        a: usize,
        b: usize,
        prompt: &[i32],
        out: &mut Vec<Decoded>,
    ) -> Result<()> {
        let started = Instant::now();
        let features = self.mel(&samples[a..b])?;
        if features.num_frames < 8 {
            return Ok(());
        }
        let mel_ms = started.elapsed().as_millis();
        let encoded = self.encode_with(rt, &features, true)?;
        let encoder_ms = started.elapsed().as_millis();
        let cross = self.prepare_cross(rt, &encoded.states, encoded.frames)?;
        let ids = self.greedy(rt, &cross, prompt)?;
        eprintln!(
            "[cohere][chunk] start={a} end={b} frames={} mel_ms={mel_ms} encoder_ms={} decoder_ms={} tokens={}",
            encoded.frames,
            encoder_ms - mel_ms,
            started.elapsed().as_millis() - encoder_ms,
            ids.len()
        );
        let sr = self.info.sample_rate;
        if chunk::excessive_repetition(&ids) && b - a >= 2 * sr {
            eprintln!("[cohere][chunk] decoder loop in {a}..{b}; decoding in two parts");
            let cut = chunk::quiet_cut(samples, a, b, sr, self.info.hop_length);
            if cut > a && cut < b {
                self.decode_span(rt, samples, a, cut, prompt, out)?;
                return self.decode_span(rt, samples, cut, b, prompt, out);
            }
        }
        out.push(Decoded {
            a,
            b,
            mel_frames: features.num_frames,
            ids,
            encoded,
        });
        Ok(())
    }

    fn to_cs(&self, sample: usize) -> i64 {
        (sample as i64 * 100) / self.info.sample_rate as i64
    }

    fn finish(&self, decoded: Decoded, language: &str) -> Transcription {
        let text = self.tokenizer.decode(&decoded.ids);
        let offset = self.to_cs(decoded.a);
        let words = match &decoded.encoded.ctc {
            Some((ctc, frames, dim)) if !text.is_empty() => {
                let boundary = decoded.encoded.boundary.as_ref().map(|(data, _, _)| data.as_slice());
                align::align_words(
                    &text,
                    language,
                    ctc,
                    *frames,
                    *dim,
                    decoded.mel_frames,
                    boundary,
                    &self.aligner,
                    &self.head_params,
                )
            }
            _ => Vec::new(),
        };
        Transcription {
            text,
            start_cs: offset,
            end_cs: self.to_cs(decoded.b),
            words: words
                .into_iter()
                .map(|w| crate::Word {
                    text: w.text,
                    start_cs: w.start_cs + offset,
                    end_cs: w.end_cs + offset,
                })
                .collect(),
        }
    }

    /// Transcribes `samples` without VAD: split into <= 35 s chunks only. Returns one
    /// transcription per chunk (empty ones dropped).
    pub fn transcribe_samples(&self, samples: &[f32], language: &str) -> Result<Vec<Transcription>> {
        let prompt = self.tokenizer.prompt(&self.info, language)?;
        let rt = self.runtime()?;
        let mut out = Vec::new();
        for (a, b) in chunk::split(samples, self.info.sample_rate, self.info.max_clip_s, self.info.split_search_s) {
            let mut decoded = Vec::new();
            self.decode_span(&rt, samples, a, b, &prompt, &mut decoded)?;
            out.extend(
                decoded
                    .into_iter()
                    .map(|d| self.finish(d, language))
                    .filter(|t| !t.text.is_empty()),
            );
        }
        Ok(out)
    }

    pub fn transcribe(&self, vad: &mut vad_rs::Vad, samples: &[f32], language: &str) -> Result<LongFormTranscription> {
        self.transcribe_with(vad, samples, language, || false, |_| {}, |_| {})
    }

    /// language: "auto" or one of info.languages. Splits by VAD regions, further splits regions
    /// over 35 s at their quietest point (5 s search), transcribes each, calls `on_segment` per
    /// finished segment and `on_progress` with 0..=100.
    pub fn transcribe_with(
        &self,
        vad: &mut vad_rs::Vad,
        samples: &[f32],
        language: &str,
        mut should_abort: impl FnMut() -> bool,
        mut on_segment: impl FnMut(&Transcription),
        mut on_progress: impl FnMut(i32),
    ) -> Result<LongFormTranscription> {
        let started = Instant::now();
        let prompt = self.tokenizer.prompt(&self.info, language)?;
        let regions = vad.segments(samples).map_err(|error| Error::Vad(error.to_string()))?;
        let sr = self.info.sample_rate;
        let spans: Vec<(usize, usize)> = regions
            .iter()
            .flat_map(|r| {
                let region = &samples[r.start_sample..r.end_sample];
                chunk::split(region, sr, self.info.max_clip_s, self.info.split_search_s)
                    .into_iter()
                    .map(move |(a, b)| (r.start_sample + a, r.start_sample + b))
            })
            .collect();
        eprintln!(
            "[cohere][vad] audio_s={:.3} regions={} chunks={}",
            samples.len() as f64 / sr as f64,
            regions.len(),
            spans.len()
        );
        let total = spans.iter().map(|(a, b)| b - a).sum::<usize>().max(1);
        let rt = self.runtime()?;
        let mut done = 0;
        let mut result = LongFormTranscription::default();
        on_progress(0);
        for (a, b) in spans {
            if should_abort() {
                return Err(Error::Aborted);
            }
            let mut decoded = Vec::new();
            self.decode_span(&rt, samples, a, b, &prompt, &mut decoded)?;
            for part in decoded {
                let segment = self.finish(part, language);
                if !segment.text.is_empty() {
                    on_segment(&segment);
                    result.segments.push(segment);
                }
            }
            done += b - a;
            on_progress(((done * 100) / total).min(100) as i32);
        }
        eprintln!(
            "[cohere][long-form] total_ms={} segments={} rtf={:.4}",
            started.elapsed().as_millis(),
            result.segments.len(),
            started.elapsed().as_secs_f64() / (samples.len() as f64 / sr as f64).max(0.001)
        );
        Ok(result)
    }
}
