//! The checkpoint's feature extractor (`CohereAsrFeatureExtractor`, NeMo FilterbankFeatures):
//! dither, pre-emphasis, zero center-padded STFT with a symmetric 400-sample Hann window in a
//! 512 FFT, Slaney mel filterbank, ln(x + 2^-24), and per-feature z-normalisation with Bessel's
//! std + 1e-5. Of the n / hop + 1 STFT frames only n / hop are valid (the feature extractor masks
//! the last one), so it is dropped.
//!
//! The GGUF ships the window and filterbank rounded to bf16 (`fe.window`, `fe.mel_fb`);
//! transformers computes them, so they are computed here too.

use std::sync::Arc;

use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};

use crate::model::ModelInfo;
use crate::Result;

#[derive(Debug, Clone, PartialEq)]
pub struct MelConfig {
    pub sample_rate: usize,
    pub n_fft: usize,
    pub hop_length: usize,
    pub win_length: usize,
    pub n_mels: usize,
    pub preemphasis: f32,
    /// Standard deviation of the Gaussian noise added before pre-emphasis (0 = off). The noise is
    /// seeded by the sample count, so a chunk always gets the same features.
    pub dither: f32,
}

impl Default for MelConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            n_fft: 512,
            hop_length: 160,
            win_length: 400,
            n_mels: 128,
            preemphasis: 0.97,
            dither: 1e-5,
        }
    }
}

impl MelConfig {
    /// The model's front end. `COHERE_DITHER` overrides the dither (0 turns it off, e.g. to
    /// compare against a reference without dither).
    pub fn from_info(info: &ModelInfo) -> Self {
        let dither = std::env::var("COHERE_DITHER")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(info.dither);
        Self {
            sample_rate: info.sample_rate,
            n_fft: info.n_fft,
            hop_length: info.hop_length,
            win_length: info.win_length,
            n_mels: info.n_mels,
            preemphasis: info.preemphasis,
            dither,
        }
    }
}

/// Normalised log-mel features, row-major [frames][mels] (ggml (n_mels, T)).
#[derive(Debug, Clone, PartialEq)]
pub struct MelFeatures {
    pub data: Vec<f32>,
    pub num_frames: usize,
    pub num_mels: usize,
}

pub(crate) struct MelFrontend {
    config: MelConfig,
    window: Vec<f32>,
    /// [n_mels][n_freqs]
    filterbank: Vec<f32>,
    fft: Arc<dyn Fft<f32>>,
}

impl MelFrontend {
    pub fn new(config: MelConfig) -> Self {
        let window = padded_hann(config.win_length, config.n_fft);
        let filterbank = slaney_filterbank(config.sample_rate, config.n_fft, config.n_mels);
        let fft = FftPlanner::new().plan_fft_forward(config.n_fft);
        Self {
            config,
            window,
            filterbank,
            fft,
        }
    }

    pub fn compute(&self, samples: &[f32]) -> Result<MelFeatures> {
        let c = &self.config;
        let n = samples.len();
        let n_freqs = c.n_fft / 2 + 1;
        let frames = n / c.hop_length;
        if frames == 0 {
            return Ok(MelFeatures {
                data: Vec::new(),
                num_frames: 0,
                num_mels: c.n_mels,
            });
        }
        let mut input = samples.to_vec();
        if c.dither > 0.0 {
            let mut noise = Gaussian::new(n as u64);
            for x in &mut input {
                *x += c.dither * noise.next();
            }
        }
        // Pre-emphasis (first sample unchanged) into a zero center-padded buffer.
        let pad = c.n_fft / 2;
        let mut padded = vec![0f32; n + 2 * pad];
        padded[pad] = input[0];
        for i in 1..n {
            padded[pad + i] = input[i] - c.preemphasis * input[i - 1];
        }

        let mut mel = vec![0f32; frames * c.n_mels];
        let mut buffer = vec![Complex32::new(0.0, 0.0); c.n_fft];
        let mut scratch = vec![Complex32::new(0.0, 0.0); self.fft.get_inplace_scratch_len()];
        let mut power = vec![0f32; n_freqs];
        for t in 0..frames {
            let start = t * c.hop_length;
            for (k, slot) in buffer.iter_mut().enumerate() {
                *slot = Complex32::new(padded[start + k] * self.window[k], 0.0);
            }
            self.fft.process_with_scratch(&mut buffer, &mut scratch);
            for (k, p) in power.iter_mut().enumerate() {
                *p = buffer[k].norm_sqr();
            }
            for m in 0..c.n_mels {
                let row = &self.filterbank[m * n_freqs..(m + 1) * n_freqs];
                let energy: f64 = row.iter().zip(&power).map(|(&w, &p)| w as f64 * p as f64).sum();
                mel[t * c.n_mels + m] = (energy + LOG_GUARD).ln() as f32;
            }
        }
        normalize_per_feature(&mut mel, frames, c.n_mels);
        Ok(MelFeatures {
            data: mel,
            num_frames: frames,
            num_mels: c.n_mels,
        })
    }
}

const LOG_GUARD: f64 = 1.0 / (1u64 << 24) as f64;

/// Per mel band over time: (x - mean) / (std + 1e-5), std with Bessel's correction.
fn normalize_per_feature(mel: &mut [f32], frames: usize, n_mels: usize) {
    let denom = if frames > 1 { (frames - 1) as f64 } else { 1.0 };
    for m in 0..n_mels {
        let mean = (0..frames).map(|t| mel[t * n_mels + m] as f64).sum::<f64>() / frames as f64;
        let var = (0..frames)
            .map(|t| {
                let d = mel[t * n_mels + m] as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / denom;
        let std = var.sqrt() as f32;
        let std = if std.is_nan() { 0.0 } else { std } + 1e-5;
        for t in 0..frames {
            let v = &mut mel[t * n_mels + m];
            *v = ((*v as f64 - mean) / std as f64) as f32;
        }
    }
}

/// Symmetric (periodic=False) Hann window of `win` samples, centered in `n_fft` zeros.
fn padded_hann(win: usize, n_fft: usize) -> Vec<f32> {
    let mut window = vec![0f32; n_fft];
    let left = (n_fft - win.min(n_fft)) / 2;
    for i in 0..win.min(n_fft) {
        let v = if win > 1 {
            0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (win - 1) as f64).cos()
        } else {
            1.0
        };
        window[left + i] = v as f32;
    }
    window
}

/// Slaney-scale, Slaney-normalised mel filterbank [n_mels][n_fft/2 + 1] over 0..sr/2
/// (transformers.audio_utils.mel_filter_bank / librosa defaults).
fn slaney_filterbank(sr: usize, n_fft: usize, n_mels: usize) -> Vec<f32> {
    let step = 6.4f64.ln() / 27.0;
    let hz_to_mel = |hz: f64| {
        if hz >= 1000.0 {
            15.0 + (hz / 1000.0).ln() / step
        } else {
            hz * 3.0 / 200.0
        }
    };
    let mel_to_hz = |m: f64| {
        if m >= 15.0 {
            1000.0 * (step * (m - 15.0)).exp()
        } else {
            m * 200.0 / 3.0
        }
    };
    let top = hz_to_mel(sr as f64 / 2.0);
    let hz: Vec<f64> = (0..n_mels + 2)
        .map(|i| mel_to_hz(top * i as f64 / (n_mels + 1) as f64))
        .collect();
    let n_freqs = n_fft / 2 + 1;
    let mut fb = vec![0f32; n_mels * n_freqs];
    for m in 0..n_mels {
        let (lo, mid, hi) = (hz[m], hz[m + 1], hz[m + 2]);
        let enorm = 2.0 / (hi - lo);
        for k in 0..n_freqs {
            let f = k as f64 * (sr as f64 / 2.0) / (n_freqs - 1) as f64;
            let up = (f - lo) / (mid - lo);
            let down = (hi - f) / (hi - mid);
            fb[m * n_freqs + k] = (up.min(down).max(0.0) * enorm) as f32;
        }
    }
    fb
}

/// Deterministic N(0, 1) noise (splitmix64 + Box-Muller).
struct Gaussian {
    state: u64,
    spare: Option<f32>,
}

impl Gaussian {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
            spare: None,
        }
    }

    fn uniform(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn next(&mut self) -> f32 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let r = (-2.0 * self.uniform().ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * self.uniform();
        self.spare = Some((r * theta.sin()) as f32);
        (r * theta.cos()) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frontend(dither: f32) -> MelFrontend {
        MelFrontend::new(MelConfig {
            dither,
            ..MelConfig::default()
        })
    }

    #[test]
    fn frame_count_is_samples_over_hop() {
        let f = frontend(0.0);
        let tone: Vec<f32> = (0..16_000).map(|i| (i as f32 * 0.05).sin() * 0.1).collect();
        let mel = f.compute(&tone).unwrap();
        assert_eq!((mel.num_frames, mel.num_mels), (100, 128));
        assert_eq!(mel.data.len(), 100 * 128);
        assert_eq!(f.compute(&tone[..159]).unwrap().num_frames, 0);
    }

    #[test]
    fn features_are_normalised_per_band() {
        let f = frontend(0.0);
        let tone: Vec<f32> = (0..32_000)
            .map(|i| (i as f32 * 0.07).sin() * 0.2 + (i as f32 * 0.31).cos() * 0.05)
            .collect();
        let mel = f.compute(&tone).unwrap();
        let (t, m) = (mel.num_frames, mel.num_mels);
        for band in [0, 40, 127] {
            let v: Vec<f64> = (0..t).map(|i| mel.data[i * m + band] as f64).collect();
            let mean = v.iter().sum::<f64>() / t as f64;
            let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (t - 1) as f64;
            assert!(mean.abs() < 1e-4, "band {band} mean {mean}");
            assert!(var < 1.0 + 1e-3, "band {band} var {var}");
        }
    }

    #[test]
    fn dither_is_deterministic_and_keeps_silence_finite() {
        let f = frontend(1e-5);
        let silence = vec![0f32; 8000];
        let a = f.compute(&silence).unwrap();
        assert_eq!(a, f.compute(&silence).unwrap());
        assert!(a.data.iter().all(|v| v.is_finite()));
        assert!(a.data.iter().any(|v| *v != 0.0));
    }

    #[test]
    fn filterbank_matches_slaney_shape() {
        let fb = slaney_filterbank(16_000, 512, 128);
        let n_freqs = 257;
        // DC and Nyquist carry no weight; every band has some.
        assert!((0..128).all(|m| fb[m * n_freqs] == 0.0));
        assert!((0..128).all(|m| fb[m * n_freqs..(m + 1) * n_freqs].iter().any(|w| *w > 0.0)));
        // Slaney normalisation: the first (linear-region) band peaks at 1 / (66.67 Hz-wide half).
        let peak = fb[..n_freqs].iter().cloned().fold(0f32, f32::max);
        assert!(peak > 0.0 && peak < 0.05, "peak {peak}");
        let w = padded_hann(400, 512);
        assert_eq!((w[0], w[56], w[455], w[511]), (0.0, 0.0, 0.0, 0.0));
        assert!((w[56 + 199] - w[56 + 200]).abs() < 1e-6);
    }
}
