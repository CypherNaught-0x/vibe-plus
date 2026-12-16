//! Cohere Transcribe 2 (`cohere-transcribe-v2` GGUF) behind the shared [`Engine`] surface.
//!
//! [`Engine`]: crate::engine::Engine

use anyhow::{bail, Context as _};
use whisper_rs::{Segment, StreamCallbacks, TranscribeOptions, TranscribeResult, Word};

use crate::engine::region_vad;

pub fn transcribe(
    model: &cohere_rs::Model,
    vad: &mut Option<(String, vad_rs::Vad)>,
    samples: &[f32],
    options: TranscribeOptions,
    callbacks: StreamCallbacks<'_>,
) -> anyhow::Result<TranscribeResult> {
    if options.translate {
        bail!("Cohere Transcribe does not support translation");
    }
    if options.prompt.is_some() {
        bail!("Cohere Transcribe does not support text prompts");
    }
    let language = if options.detect_language {
        "auto"
    } else {
        options.language.as_deref().unwrap_or("en")
    };
    let vad = region_vad(vad, options.vad_model_path.as_deref(), "Cohere Transcribe")?;
    let StreamCallbacks {
        mut on_progress,
        mut on_segment,
        mut should_abort,
    } = callbacks;
    let result = model
        .transcribe_with(
            vad,
            samples,
            language,
            || should_abort.as_mut().is_some_and(|callback| callback()),
            |transcription| {
                if let (Some(callback), Some(segment)) = (on_segment.as_mut(), segment(transcription)) {
                    callback(segment);
                }
            },
            |progress| {
                if let Some(callback) = on_progress.as_mut() {
                    callback(progress);
                }
            },
        )
        .context("Cohere Transcribe inference failed")?;
    Ok(TranscribeResult {
        segments: result.segments.iter().filter_map(segment).collect(),
    })
}

/// A timed Cohere sentence as a whisper segment; times are already absolute centiseconds.
fn segment(transcription: &cohere_rs::Transcription) -> Option<Segment> {
    let text = transcription.text.trim();
    (!text.is_empty()).then(|| Segment {
        start: transcription.start_cs,
        end: transcription.end_cs,
        text: text.to_owned(),
        no_speech_prob: 0.0,
        words: spaced_words(text, &transcription.words),
        speaker: None,
    })
}

/// Whisper-style words: each carries the whitespace that precedes it in the segment
/// text, so the words concatenate back into that text (speaker attribution relies on
/// it). Scripts written without spaces (ja, zh) keep their words bare. A word the text
/// does not contain where expected gets a single leading space.
fn spaced_words(text: &str, words: &[cohere_rs::Word]) -> Vec<Word> {
    let mut rest = text;
    words
        .iter()
        .filter_map(|word| {
            let bare = word.text.trim();
            if bare.is_empty() {
                return None;
            }
            let spaced = match rest.find(bare) {
                Some(at) => {
                    let gap = &rest[..at];
                    let prefix = if gap.trim().is_empty() { gap } else { " " };
                    rest = &rest[at + bare.len()..];
                    format!("{prefix}{bare}")
                }
                None => format!(" {bare}"),
            };
            Some(Word {
                start: word.start_cs,
                end: word.end_cs,
                text: spaced,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::tests::{gguf, Value};
    use crate::engine::{probe_gguf, GgufModel};

    const LANGUAGES: [&str; 14] = [
        "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
    ];

    /// The metadata of `cohere-transcribe-2-nano`, as CrispASR's converter writes it, minus
    /// the tokenizer tables and the tensors.
    fn cohere_gguf() -> tempfile::NamedTempFile {
        let counts = [
            ("vocab_size", 16384),
            ("encoder.n_layers", 24),
            ("encoder.d_model", 768),
            ("encoder.n_heads", 8),
            ("encoder.head_dim", 96),
            ("encoder.ffn_dim", 2304),
            ("encoder.conv_kernel", 9),
            ("encoder.subsampling_factor", 8),
            ("encoder.subsampling_channels", 256),
            ("decoder.n_layers", 4),
            ("decoder.d_model", 1024),
            ("decoder.n_heads", 8),
            ("decoder.n_kv_heads", 4),
            ("decoder.head_dim", 128),
            ("decoder.ffn_dim", 3072),
            ("decoder.max_ctx", 4096),
            ("decoder.start_token_id", 13764),
            ("decoder.max_length", 512),
            ("ctc.layer", 8),
            ("ctc.vocab_size", 14965),
            ("wb.layer", 18),
            ("wb.hidden", 256),
            ("wb.kernel", 5),
            ("wb.window_frames", 48),
            ("wb.min_duration_frames", 6),
            ("audio.sample_rate", 16000),
            ("audio.n_mels", 128),
            ("audio.n_fft", 512),
            ("audio.hop_length", 160),
            ("audio.win_length", 400),
            ("audio.max_clip_s", 35),
            ("audio.overlap_chunk_s", 5),
        ]
        .map(|(key, value)| (key, Value::Count(value)));
        let seconds = [
            ("encoder.rms_norm_eps", 2.441_406_2e-10),
            ("encoder.rope_theta", 10000.0),
            ("encoder.ff_residual_scale", 0.5),
            ("decoder.rms_norm_eps", 2.441_406_2e-10),
            ("decoder.rope_theta", 10000.0),
            ("residual_stream_scale", 64.0),
            ("wb.penalty", 0.05),
            ("audio.preemphasis", 0.97),
            ("audio.dither", 1e-5),
        ]
        .map(|(key, value)| (key, Value::Seconds(value)));
        let others = [
            ("encoder.qk_norm", Value::Flag(true)),
            ("wb.dilations", Value::Ints(&[1, 2, 4, 8])),
            ("supported_languages", Value::Texts(&LANGUAGES)),
            ("auto_language_token", Value::Text("<|unklang|>")),
            ("transcript_modes", Value::Texts(&["verbatim", "clean"])),
            (
                "prompt_template",
                Value::Texts(&[
                    "▁",
                    "<|startofcontext|>",
                    "<|startoftranscript|>",
                    "<|pnc|>",
                    "<|{transcript_mode}|>",
                    "<|{language}|>",
                ]),
            ),
        ];
        let mut pairs = vec![
            ("general.architecture".to_owned(), Value::Text("cohere-transcribe-v2")),
            ("general.name".to_owned(), Value::Text("Cohere Transcribe 2 Nano")),
        ];
        pairs.extend(
            counts
                .into_iter()
                .chain(seconds)
                .chain(others)
                .map(|(key, value)| (format!("cohere_transcribe_v2.{key}"), value)),
        );
        gguf(&pairs)
    }

    #[test]
    fn a_cohere_gguf_is_detected_by_its_architecture() {
        let file = cohere_gguf();
        let (model, capabilities) = probe_gguf(file.path().to_str().unwrap()).unwrap();
        assert_eq!(model, GgufModel::Cohere);
        assert_eq!(capabilities.engine, "cohere");
        assert_eq!(capabilities.languages, LANGUAGES);
        assert!(capabilities.requires_vad && capabilities.timestamps && capabilities.language_detection);
        assert!(!capabilities.translation && !capabilities.text_prompts);
    }

    fn word(text: &str, start_cs: i64, end_cs: i64) -> cohere_rs::Word {
        cohere_rs::Word {
            text: text.to_owned(),
            start_cs,
            end_cs,
        }
    }

    fn texts(words: &[Word]) -> Vec<&str> {
        words.iter().map(|word| word.text.as_str()).collect()
    }

    #[test]
    fn words_carry_the_spaces_of_their_segment() {
        let words = spaced_words("Hello, world.", &[word("Hello,", 100, 150), word("world.", 160, 220)]);
        assert_eq!(texts(&words), ["Hello,", " world."]);
        assert_eq!((words[1].start, words[1].end), (160, 220));
        assert_eq!(words.iter().map(|w| w.text.as_str()).collect::<String>(), "Hello, world.");
    }

    #[test]
    fn unspaced_scripts_keep_bare_words() {
        let words = spaced_words("今日は晴れ", &[word("今日", 0, 40), word("は", 40, 50), word("晴れ", 50, 90)]);
        assert_eq!(texts(&words), ["今日", "は", "晴れ"]);
    }

    #[test]
    fn a_segment_maps_to_whisper_times() {
        let transcription = cohere_rs::Transcription {
            text: " Hi there ".to_owned(),
            start_cs: 250,
            end_cs: 400,
            words: vec![word("Hi", 250, 300), word("there", 310, 400), word("?", 400, 400)],
        };
        let segment = segment(&transcription).unwrap();
        assert_eq!((segment.start, segment.end, segment.text.as_str()), (250, 400, "Hi there"));
        assert_eq!(texts(&segment.words), ["Hi", " there", " ?"]);
        assert!(super::segment(&cohere_rs::Transcription {
            text: "  ".to_owned(),
            ..transcription
        })
        .is_none());
    }
}
