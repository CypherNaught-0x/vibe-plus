//! Long-audio splitting as `CohereAsrFeatureExtractor._split_audio_chunks_energy` (CrispASR's
//! `chunks`), plus the decoder-loop detector and the quiet-point cut used to recover from it.

use std::collections::HashMap;

/// Splits `samples` into consecutive spans of at most `max_clip_s` seconds, no overlap. Each
/// span but the last ends at the start of the quietest (lowest RMS) 1600-sample window within
/// its last `search_s` seconds. Returns [start, end) sample ranges.
pub(crate) fn split(samples: &[f32], sample_rate: usize, max_clip_s: usize, search_s: usize) -> Vec<(usize, usize)> {
    let n = samples.len();
    let chunk = (max_clip_s * sample_rate).max(1);
    let win = 1600;
    // Searching a whole short window would pick its first sample on silence and advance one
    // sample per chunk: keep at least half the window.
    let context = (chunk / 2).min((search_s * sample_rate).max(1));
    if n <= chunk {
        return vec![(0, n)];
    }
    let mut out = Vec::new();
    let mut idx = 0;
    while idx < n {
        if chunk >= n - idx {
            out.push((idx, n));
            break;
        }
        let lo = idx.max(idx + chunk - context);
        let hi = (idx + chunk).min(n);
        let mut split = idx + chunk;
        if hi > lo {
            if hi - lo <= win {
                split = lo + (hi - lo) / 2;
            } else {
                let mut best = f64::INFINITY;
                split = lo;
                let mut i = 0;
                while i < hi - lo - win {
                    let energy: f64 = samples[lo + i..lo + i + win].iter().map(|&s| s as f64 * s as f64).sum();
                    let rms = (energy / win as f64).sqrt();
                    if rms < best {
                        best = rms;
                        split = lo + i;
                    }
                    i += win;
                }
            }
        }
        let split = split.min(n).max(idx + 1);
        out.push((idx, split));
        idx = split;
    }
    out
}

/// True when the decoder looped: a period-1..4 pattern repeated 32 times, or a 128-token window
/// with at most 40 distinct ids.
pub(crate) fn excessive_repetition(ids: &[i32]) -> bool {
    const MIN_REPEATS: usize = 32;
    for period in 1..=4 {
        let mut matching = 0;
        for i in period..ids.len() {
            matching = if ids[i] == ids[i - period] { matching + 1 } else { 0 };
            if matching >= period * (MIN_REPEATS - 1) {
                return true;
            }
        }
    }
    const WINDOW: usize = 128;
    const MAX_DISTINCT: usize = 40;
    let mut in_window: HashMap<i32, usize> = HashMap::new();
    for i in 0..ids.len() {
        *in_window.entry(ids[i]).or_default() += 1;
        if i >= WINDOW {
            let old = ids[i - WINDOW];
            if let Some(count) = in_window.get_mut(&old) {
                *count -= 1;
                if *count == 0 {
                    in_window.remove(&old);
                }
            }
        }
        if i + 1 >= WINDOW && in_window.len() <= MAX_DISTINCT {
            return true;
        }
    }
    false
}

/// The middle of the quietest 100 ms window in the middle half of [a, b), on a hop boundary.
pub(crate) fn quiet_cut(samples: &[f32], a: usize, b: usize, sample_rate: usize, hop: usize) -> usize {
    let n = b - a;
    let win = sample_rate / 10;
    let step = (win / 4).max(1);
    let mut cut = a + n / 2;
    let mut best = f64::INFINITY;
    let mut i = a + n / 4;
    while i + win <= a + n - n / 4 {
        let energy: f64 = samples[i..i + win].iter().map(|&s| s as f64 * s as f64).sum();
        if energy < best {
            best = energy;
            cut = i + win / 2;
        }
        i += step;
    }
    a + (cut - a) / hop * hop
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_audio_is_one_span() {
        assert_eq!(split(&vec![0.1; 16_000 * 35], 16_000, 35, 5), vec![(0, 16_000 * 35)]);
    }

    #[test]
    fn long_audio_splits_at_the_quietest_window_of_the_search_region() {
        let sr = 16_000;
        let mut samples = vec![0.5f32; sr * 80];
        // A quiet window 33 s in: inside the last 5 s of the first 35 s span, on the 1600 grid.
        let quiet = 30 * sr + 1600 * 20;
        samples[quiet..quiet + 1600].fill(0.0);
        let spans = split(&samples, sr, 35, 5);
        assert_eq!(spans[0], (0, quiet));
        assert!(spans.windows(2).all(|w| w[0].1 == w[1].0));
        assert_eq!(spans.last().unwrap().1, samples.len());
        assert!(spans.iter().all(|(a, b)| b - a <= 35 * sr));
    }

    #[test]
    fn detects_decoder_loops() {
        let normal: Vec<i32> = (0..200).collect();
        assert!(!excessive_repetition(&normal));
        let looped: Vec<i32> = (0..200).map(|i| 7 + i % 3).collect();
        assert!(excessive_repetition(&looped));
        let few_distinct: Vec<i32> = (0..130).map(|i| (i * 7) % 30).collect();
        assert!(excessive_repetition(&few_distinct));
    }

    #[test]
    fn quiet_cut_lands_on_the_silence() {
        let mut samples = vec![0.5f32; 16_000 * 4];
        samples[30_000..32_000].fill(0.0);
        let cut = quiet_cut(&samples, 0, samples.len(), 16_000, 160);
        assert!((30_000..32_000).contains(&cut), "cut {cut}");
        assert_eq!(cut % 160, 0);
    }
}
