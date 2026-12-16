//! Native Cohere Transcribe 2 (and Nano) inference on vibe-server's shared GGML runtime.
//!
//! Loads CrispASR's `cohere-transcribe-v2` GGUF files: a FastConformer encoder (RMSNorm,
//! QK-norm + RoPE self-attention, SwiGLU macaron FFNs) and a GQA SwiGLU decoder with a tied
//! output embedding, decoded greedily from the `▁ <|startofcontext|> <|startoftranscript|>
//! <|pnc|> <|verbatim|> <|lang|>` prompt. Word times come from the CTC and word-boundary heads
//! (`heads`, `align`), built into the encoder graph.

mod chunk;
mod decoder;
mod encoder;
mod load;
mod mel;
mod model;
mod ops;
mod runtime;
mod tokenizer;

// Alignment seam (CONTRACT.md): timestamp heads in the encoder graph, word timing on the host.
mod align;
mod heads;

pub use ggml_rs_sys as sys;
pub use mel::{MelConfig, MelFeatures};
pub use model::{Encoded, LongFormTranscription, Model, ModelInfo, Transcription, Word};
pub use tokenizer::Tokenizer;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("model path contains an interior NUL")]
    InvalidPath,
    #[error("failed to load GGUF model: {0}")]
    Load(String),
    #[error("missing GGUF metadata key: {0}")]
    MissingMetadata(String),
    #[error("invalid GGUF metadata {key}: {message}")]
    InvalidMetadata { key: String, message: String },
    #[error("unsupported model architecture {0:?}; expected cohere-transcribe-v2")]
    UnsupportedArchitecture(String),
    #[error("model is missing required tensor {0}")]
    MissingTensor(String),
    #[error("unsupported transcription language {0:?}")]
    UnsupportedLanguage(String),
    #[error("GGML operation failed: {0}")]
    Ggml(&'static str),
    #[error("VAD failed: {0}")]
    Vad(String),
    #[error("transcription aborted")]
    Aborted,
}

pub type Result<T> = std::result::Result<T, Error>;

/// Confirms that the shared GGML backend registry is available.
pub fn backend_device_count() -> usize {
    unsafe { sys::ggml_backend_dev_count() }
}
