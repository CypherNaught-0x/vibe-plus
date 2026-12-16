//! Word timestamps from the head outputs (CONTRACT.md, "Alignment seam (final)").
//!
//! Port of HF `CohereAsrV2Processor.align_word_timestamps` (as CrispASR's default "boundary"
//! mode): the transcript is split into words (at spaces; token by token for Chinese and
//! Japanese), each word normalized (NFKC, case folding, no punctuation or symbols) and encoded
//! with the alignment tokenizer into CTC labels, which are force-aligned (torchaudio's Viterbi)
//! on the CTC head's 80 ms frames. The word boundary head then places each word's start and end
//! on the 10 ms spectrogram frames, within a window around those anchors.
//!
//! The alignment tokenizer is not stored as such in the GGUF; it is rebuilt exactly from what is:
//! its vocabulary is `ctc.vocab` (label = index) restricted to the main tokenizer's pieces, plus
//! the word-start marker `▁` as the blank (the last class); its merges are the main tokenizer's
//! merges whose pieces it has, in the same order.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::OnceLock;

use regex::Regex;
use unicode_normalization::UnicodeNormalization;

use crate::heads::{gguf_ints, gguf_strings, HeadParams};
use crate::{sys, Result, Word};

const WORD_START: char = '▁';
const UNREACHABLE: f64 = -1e18;

// ---- tokenizers -------------------------------------------------------------------------------

/// SentencePiece-style BPE (HF `tokenizers` BPE with byte fallback), on ids.
struct Bpe {
    vocab: HashMap<String, u32>,
    /// (left, right) -> (rank, merged)
    merges: HashMap<(u32, u32), (u32, u32)>,
    bytes: [Option<u32>; 256],
    unk: Option<u32>,
}

impl Bpe {
    /// Keeps the merges whose pieces and result are all in `vocab`; ranks keep their order.
    fn new(vocab: HashMap<String, u32>, merges: &[String]) -> Self {
        let mut table = HashMap::new();
        for (rank, merge) in merges.iter().enumerate() {
            let Some((left, right)) = merge.split_once(' ') else {
                continue;
            };
            let (Some(&l), Some(&r), Some(&m)) = (vocab.get(left), vocab.get(right), vocab.get(&format!("{left}{right}"))) else {
                continue;
            };
            table.entry((l, r)).or_insert((rank as u32, m));
        }
        let mut bytes = [None; 256];
        for (b, slot) in bytes.iter_mut().enumerate() {
            *slot = vocab.get(&format!("<0x{b:02X}>")).copied();
        }
        let unk = vocab.get("<unk>").copied();
        Self {
            vocab,
            merges: table,
            bytes,
            unk,
        }
    }

    /// Pieces of `chars` as `(id, char range)`; byte fallback pieces share their character's range.
    fn encode(&self, chars: &[char]) -> Vec<(u32, Range<usize>)> {
        let mut symbols: Vec<(u32, Range<usize>)> = Vec::with_capacity(chars.len());
        let mut buf = [0u8; 4];
        for (i, c) in chars.iter().enumerate() {
            let s = c.encode_utf8(&mut buf);
            if let Some(&id) = self.vocab.get(&*s) {
                symbols.push((id, i..i + 1));
            } else if let Some(ids) = s.bytes().map(|b| self.bytes[b as usize]).collect::<Option<Vec<_>>>() {
                symbols.extend(ids.into_iter().map(|id| (id, i..i + 1)));
            } else if let Some(unk) = self.unk {
                // fuse_unk: a run of unknown characters is one <unk>
                match symbols.last_mut() {
                    Some((id, range)) if *id == unk && range.end == i => range.end = i + 1,
                    _ => symbols.push((unk, i..i + 1)),
                }
            }
        }
        // lowest rank first, leftmost among equals
        loop {
            let best = symbols
                .windows(2)
                .enumerate()
                .filter_map(|(i, w)| self.merges.get(&(w[0].0, w[1].0)).map(|&(rank, id)| (rank, i, id)))
                .min_by_key(|&(rank, i, _)| (rank, i));
            let Some((_, i, id)) = best else { break };
            let right = symbols.remove(i + 1);
            symbols[i] = (id, symbols[i].1.start..right.1.end);
        }
        symbols
    }
}

/// The CTC head's tokenizer plus the main tokenizer (which splits Chinese / Japanese into units).
pub(crate) struct AlignTokenizer {
    main: Bpe,
    align: Bpe,
    blank: u32,
    casefold: HashMap<char, String>,
}

impl AlignTokenizer {
    /// # Safety
    /// `gguf` must be a valid GGUF context.
    pub(crate) unsafe fn read(gguf: *const sys::gguf_context) -> Result<Self> {
        let tokens = gguf_strings(gguf, "tokenizer.ggml.tokens")?;
        let merges = gguf_strings(gguf, "tokenizer.ggml.merges")?;
        let ctc = gguf_strings(gguf, "cohere_transcribe_v2.ctc.vocab")?;
        // optional: Unicode case folding covers what the table doesn't
        let cps = gguf_ints(gguf, "cohere_transcribe_v2.text.casefold_cp").unwrap_or_default();
        let tos = gguf_strings(gguf, "cohere_transcribe_v2.text.casefold_to").unwrap_or_default();
        let casefold = cps
            .iter()
            .zip(tos)
            .filter_map(|(&cp, to)| char::from_u32(u32::try_from(cp).ok()?).map(|c| (c, to)))
            .collect();
        Ok(Self::new(&tokens, &merges, &ctc, casefold))
    }

    fn new(tokens: &[String], merges: &[String], ctc_vocab: &[String], casefold: HashMap<char, String>) -> Self {
        let mut main = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            main.entry(t.clone()).or_insert(i as u32);
        }
        let blank = ctc_vocab.len() as u32;
        let mut align = HashMap::with_capacity(ctc_vocab.len() + 1);
        for (i, t) in ctc_vocab.iter().enumerate() {
            if main.contains_key(t) {
                align.entry(t.clone()).or_insert(i as u32);
            }
        }
        align.entry(WORD_START.to_string()).or_insert(blank);
        Self {
            align: Bpe::new(align, merges),
            main: Bpe::new(main, merges),
            blank,
            casefold,
        }
    }

    /// CTC labels of one word (none for punctuation only).
    pub(crate) fn labels(&self, word: &str) -> Vec<u32> {
        let text = self.normalize(word);
        if text.is_empty() {
            return Vec::new();
        }
        let chars: Vec<char> = std::iter::once(WORD_START)
            .chain(text.chars().map(|c| if c == ' ' { WORD_START } else { c }))
            .collect();
        self.align
            .encode(&chars)
            .into_iter()
            .map(|(id, _)| id)
            .filter(|&id| id != self.blank)
            .collect()
    }

    /// NFKC, case folding, then the alignment tokenizer's normalizer: whitespace runs -> ' ',
    /// Arabic decimal separator between digits -> '.', drop controls / punctuation / symbols
    /// except a '.' between digits, strip.
    fn normalize(&self, word: &str) -> String {
        let mut s: Vec<char> = Vec::with_capacity(word.len());
        let mut push = |c: char| match c.is_whitespace() || ('\u{1C}'..='\u{1F}').contains(&c) {
            true if s.last() == Some(&' ') => {}
            true => s.push(' '),
            false => s.push(c),
        };
        for c in word.nfkc() {
            match self.casefold.get(&c) {
                Some(to) => to.chars().for_each(&mut push),
                None => c.to_lowercase().for_each(|l| match l {
                    'ß' => "ss".chars().for_each(&mut push),
                    'ς' => push('σ'),
                    l => push(l),
                }),
            }
        }
        let digit = |i: Option<usize>| i.and_then(|i| s.get(i)).is_some_and(|&c| is_digit(c));
        let between = |i: usize| digit(i.checked_sub(1)) && digit(Some(i + 1));
        let kept: String = (0..s.len())
            .filter_map(|i| match s[i] {
                '.' | '\u{066B}' => between(i).then_some('.'),
                c => (!in_class(0, c)).then_some(c),
            })
            .collect();
        kept.trim().to_owned()
    }

    /// The words to time: byte ranges of `text` that tile it, each with its CTC labels. A word
    /// keeps its leading whitespace; pieces without labels (punctuation) join the previous word,
    /// or the first one.
    fn words(&self, text: &str, no_space: bool) -> Vec<(Range<usize>, Vec<u32>)> {
        let units = if no_space { self.token_units(text) } else { space_units(text) };
        let mut words: Vec<(Range<usize>, Vec<u32>)> = Vec::new();
        for unit in units {
            let labels = self.labels(&text[unit.clone()]);
            if labels.is_empty() {
                continue;
            }
            let start = if words.is_empty() { 0 } else { unit.start };
            if let Some(last) = words.last_mut() {
                last.0.end = start;
            }
            words.push((start..text.len(), labels));
        }
        words
    }

    /// Chinese / Japanese: the main tokenizer's pieces, a character spelled by byte fallback
    /// pieces being one unit.
    fn token_units(&self, text: &str) -> Vec<Range<usize>> {
        // the main normalizer: prepend "▁", spaces -> "▁"; char i + 1 is text's char i
        let mut chars = vec![WORD_START];
        let mut offsets = Vec::with_capacity(text.len() + 1);
        offsets.push(0..0);
        for (at, c) in text.char_indices() {
            chars.push(if c == ' ' { WORD_START } else { c });
            offsets.push(at..at + c.len_utf8());
        }
        let mut units: Vec<Range<usize>> = Vec::new();
        let mut last: Option<Range<usize>> = None;
        for (_, range) in self.main.encode(&chars) {
            if last.as_ref() == Some(&range) {
                continue; // another byte of the same character
            }
            units.push(offsets[range.start].start..offsets[range.end - 1].end);
            last = Some(range);
        }
        units
    }
}

/// Spaced languages: whitespace run + word, tiling the text.
fn space_units(text: &str) -> Vec<Range<usize>> {
    let mut units = Vec::new();
    let mut start = 0;
    let mut prev_space = true;
    for (at, c) in text.char_indices() {
        let space = c.is_whitespace();
        if space && !prev_space {
            units.push(start..at);
            start = at;
        }
        prev_space = space;
    }
    if start < text.len() {
        units.push(start..text.len());
    }
    units
}

/// Unicode general categories: 0 = control / punctuation / symbol, 1 = Nd / No digit, 2 = letter.
fn class_regexes() -> &'static [Regex; 3] {
    static RE: OnceLock<[Regex; 3]> = OnceLock::new();
    RE.get_or_init(|| [r"^[\p{C}\p{P}\p{S}]$", r"^[\p{Nd}\p{No}]$", r"^\p{L}$"].map(|p| Regex::new(p).expect("class regex")))
}

fn in_class(class: usize, c: char) -> bool {
    let mut buf = [0u8; 4];
    class_regexes()[class].is_match(c.encode_utf8(&mut buf))
}

fn is_digit(c: char) -> bool {
    c.is_ascii_digit() || (!c.is_ascii() && in_class(1, c))
}

fn is_letter(c: char) -> bool {
    c.is_ascii_alphabetic() || (!c.is_ascii() && in_class(2, c))
}

fn is_chinese_or_japanese(c: char) -> bool {
    matches!(c as u32,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF | 0x2A700..=0x2CEAF | 0xF900..=0xFAFF
        | 0x2F800..=0x2FA1F | 0x3040..=0x30FF | 0x31F0..=0x31FF | 0xFF66..=0xFF9F)
}

/// Chinese and Japanese are timed token by token; with no language ("auto"), a text mostly in
/// Chinese characters or kana is.
fn no_space(language: &str, text: &str) -> bool {
    match language.to_ascii_lowercase().as_str() {
        "ja" | "zh" => true,
        "" | "auto" => {
            let (mut letters, mut cj) = (0usize, 0usize);
            for c in text.chars().filter(|&c| is_letter(c)) {
                letters += 1;
                cj += is_chinese_or_japanese(c) as usize;
            }
            2 * cj > letters
        }
        _ => false,
    }
}

// ---- alignment ----------------------------------------------------------------------------------

/// Timed words of one chunk, relative to its start, in centiseconds (see CONTRACT.md).
#[allow(clippy::too_many_arguments)]
pub(crate) fn align_words(
    text: &str,
    language: &str,
    ctc: &[f32],
    ctc_frames: usize,
    ctc_dim: usize,
    mel_frames: usize,
    boundary: Option<&[f32]>,
    aligner: &AlignTokenizer,
    hp: &HeadParams,
) -> Vec<Word> {
    let words = aligner.words(text, no_space(language, text));
    let labels: Vec<u32> = words.iter().flat_map(|(_, l)| l.iter().copied()).collect();
    let frames = mel_frames.div_ceil(hp.subsampling).min(ctc_frames);
    let blank = aligner.blank as usize;
    if labels.is_empty() || frames == 0 || blank >= ctc_dim || ctc.len() < frames * ctc_dim {
        return Vec::new();
    }
    let Some(spans) = ctc_label_spans(&ctc[..frames * ctc_dim], frames, ctc_dim, &labels, blank, hp.subsampling) else {
        return Vec::new();
    };
    let mut anchors = Vec::with_capacity(words.len());
    let mut next = 0;
    for (_, word_labels) in &words {
        anchors.push((spans[next].0, spans[next + word_labels.len() - 1].1));
        next += word_labels.len();
    }
    let placed = boundary
        .filter(|b| b.len() >= 2 * mel_frames)
        .and_then(|b| {
            let anchors: Vec<(f64, f64)> = anchors.iter().map(|&(s, e)| (s as f64, e as f64)).collect();
            let (start, end) = boundary_scores(b, mel_frames);
            place_boundaries(&start, &end, &anchors, hp.wb_window, hp.wb_penalty, hp.wb_min_duration)
        })
        // CTC times, the last frame capped at the end of the audio
        .unwrap_or_else(|| anchors.iter().map(|&(s, e)| (s, e.min(mel_frames))).collect());
    words
        .iter()
        .zip(placed)
        .map(|((range, _), (s, e))| Word {
            text: text[range.clone()].to_owned(),
            start_cs: hp.frame_cs(s),
            end_cs: hp.frame_cs(e),
        })
        .collect()
}

/// Each label's `(start, end)` spectrogram frames (end exclusive), by forced alignment on the
/// log-softmax of `logits` ([frames][dim]). When there are too few frames for the labels (one
/// each, one more between repeats), every frame is split in two; `None` if even that is too few.
fn ctc_label_spans(
    logits: &[f32],
    frames: usize,
    dim: usize,
    labels: &[u32],
    blank: usize,
    subsampling: usize,
) -> Option<Vec<(usize, usize)>> {
    let repeats = labels.windows(2).filter(|w| w[0] == w[1]).count();
    let split = [1, 2].into_iter().find(|&p| frames * p >= labels.len() + repeats)?;
    // log-probabilities of just the classes in play: the labels, then the blank
    let mut classes: Vec<usize> = labels.iter().map(|&l| l as usize).filter(|&l| l < dim).collect();
    if classes.len() != labels.len() {
        return None;
    }
    classes.sort_unstable();
    classes.dedup();
    let blank_class = classes.len();
    classes.push(blank);
    let targets: Vec<usize> = labels
        .iter()
        .map(|&l| classes.binary_search(&(l as usize)).unwrap())
        .collect();
    let k = classes.len();
    let mut lp = Vec::with_capacity(frames * split * k);
    for row in logits.chunks_exact(dim).take(frames) {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let log_sum = row.iter().map(|&x| ((x - max) as f64).exp()).sum::<f64>().ln() as f32;
        let row_lp: Vec<f32> = classes.iter().map(|&c| (row[c] - max) - log_sum).collect();
        for _ in 0..split {
            lp.extend_from_slice(&row_lp);
        }
    }
    let path = forced_align(&lp, frames * split, k, &targets, blank_class)?;
    let step = subsampling / split;
    let (mut spans, mut t) = (Vec::with_capacity(labels.len()), 0);
    for run in path.chunk_by(|a, b| a == b) {
        if run[0] != blank_class {
            spans.push((t * step, (t + run.len()) * step));
        }
        t += run.len();
    }
    (spans.len() == labels.len()).then_some(spans)
}

/// torchaudio's `forced_align` (CPU, f32): the most likely CTC path of `targets` over `lp`
/// ([t_len][k] log-probabilities), as the class of each frame. Ties go as torchaudio's.
fn forced_align(lp: &[f32], t_len: usize, k: usize, targets: &[usize], blank: usize) -> Option<Vec<usize>> {
    let l = targets.len();
    let s = 2 * l + 1;
    let r = targets.windows(2).filter(|w| w[0] == w[1]).count();
    if l == 0 || t_len < l + r {
        return None;
    }
    let label = |i: usize| if i.is_multiple_of(2) { blank } else { targets[i / 2] };
    let neg = f32::NEG_INFINITY;
    let (mut prev_a, mut cur_a) = (vec![neg; s], vec![neg; s]);
    let mut back = vec![0u8; t_len * s];
    let mut start = if t_len > l + r { 0 } else { 1 };
    let mut end = 2;
    for i in start..end {
        prev_a[i] = lp[label(i)];
    }
    for t in 1..t_len {
        if t_len - t <= l + r {
            if start % 2 == 1 && start / 2 + 1 < l && targets[start / 2] != targets[start / 2 + 1] {
                start += 1;
            }
            start += 1;
        }
        if t <= l + r {
            if end % 2 == 0 && end < 2 * l && targets[end / 2 - 1] != targets[end / 2] {
                end += 1;
            }
            end += 1;
        }
        let end = end.min(s);
        cur_a.fill(neg);
        let row = &lp[t * k..(t + 1) * k];
        let mut first = start;
        if start == 0 {
            cur_a[0] = prev_a[0] + row[blank];
            back[t * s] = 0;
            first = 1;
        }
        for i in first..end {
            let x0 = prev_a[i];
            let x1 = prev_a[i - 1];
            let x2 = if i % 2 == 1 && i != 1 && targets[i / 2] != targets[i / 2 - 1] {
                prev_a[i - 2]
            } else {
                neg
            };
            let (best, step) = if x2 > x1 && x2 > x0 {
                (x2, 2)
            } else if x1 > x0 && x1 > x2 {
                (x1, 1)
            } else {
                (x0, 0)
            };
            cur_a[i] = best + row[label(i)];
            back[t * s + i] = step;
        }
        std::mem::swap(&mut prev_a, &mut cur_a);
    }
    let mut state = if prev_a[s - 1] > prev_a[s - 2] { s - 1 } else { s - 2 };
    if prev_a[state] == neg {
        return None;
    }
    let mut path = vec![0; t_len];
    for t in (0..t_len).rev() {
        path[t] = label(state);
        state = state.checked_sub(back[t * s + state] as usize)?;
    }
    Some(path)
}

/// Log-sigmoid word start / end scores per spectrogram frame (`b` = start row, then end row),
/// plus a repeated last position where the last word can end.
fn boundary_scores(b: &[f32], frames: usize) -> (Vec<f64>, Vec<f64>) {
    let log_sigmoid = |x: f32| (x.min(0.0) - (-x.abs()).exp().ln_1p()) as f64;
    let row = |r: &[f32]| {
        let mut v: Vec<f64> = r.iter().map(|&x| log_sigmoid(x)).collect();
        v.push(*v.last().unwrap());
        v
    };
    (row(&b[..frames]), row(&b[frames..2 * frames]))
}

/// HF `_place_word_boundaries`: starts and ends with `start_1 < end_1 <= start_2 < ...`, each
/// word at least `min_duration` frames, each boundary within `window` frames of its anchor,
/// maximizing the summed scores minus `penalty` per frame away from the anchors.
fn place_boundaries(
    start_scores: &[f64],
    end_scores: &[f64],
    anchors: &[(f64, f64)],
    window: f64,
    penalty: f64,
    min_duration: usize,
) -> Option<Vec<(usize, usize)>> {
    if anchors.is_empty() {
        return Some(Vec::new());
    }
    let positions = start_scores.len() as i64;
    let mut prev_start = 0i64;
    let mut prev_values: Vec<f64> = Vec::new();
    let mut prev_best: Vec<f64> = Vec::new();
    let mut prev_best_index: Vec<usize> = Vec::new();
    let mut backpointers: Vec<(i64, Vec<usize>)> = Vec::with_capacity(2 * anchors.len());
    for boundary in 0..2 * anchors.len() {
        let (a_start, a_end) = anchors[boundary / 2];
        let anchor = if boundary % 2 == 0 { a_start } else { a_end };
        let low = (anchor - window).floor().max(0.0) as i64;
        let high = ((anchor + window).ceil() as i64).min(positions - 1);
        if low > high {
            return None;
        }
        let scores = if boundary % 2 == 0 { start_scores } else { end_scores };
        let mut values = Vec::with_capacity((high - low + 1) as usize);
        let mut back = Vec::new();
        for pos in low..=high {
            let score = scores[pos as usize] - penalty * (pos as f64 - anchor).abs();
            if boundary == 0 {
                values.push(score);
                continue;
            }
            let gap = if boundary % 2 == 1 { min_duration as i64 } else { 0 };
            let latest = (pos - gap).min(prev_start + prev_values.len() as i64 - 1) - prev_start;
            let reachable = latest >= 0;
            let latest = latest.max(0) as usize;
            let best = if reachable { prev_best[latest] } else { UNREACHABLE };
            values.push(if best > UNREACHABLE / 2.0 { score + best } else { UNREACHABLE });
            back.push(if reachable { prev_best_index[latest] } else { 0 });
        }
        if values.iter().copied().fold(f64::NEG_INFINITY, f64::max) < UNREACHABLE / 2.0 {
            return None;
        }
        backpointers.push((prev_start, back));
        prev_best = Vec::with_capacity(values.len());
        prev_best_index = Vec::with_capacity(values.len());
        for (i, &v) in values.iter().enumerate() {
            let best = prev_best.last().map_or(v, |&b: &f64| b.max(v));
            let candidate = if v >= best { i } else { 0 };
            prev_best_index.push(prev_best_index.last().map_or(candidate, |&b: &usize| b.max(candidate)));
            prev_best.push(best);
        }
        prev_start = low;
        prev_values = values;
    }
    // numpy argmax: the first maximum
    let arg = (0..prev_values.len()).fold(0, |a, i| if prev_values[i] > prev_values[a] { i } else { a });
    let mut position = prev_start + arg as i64;
    let mut path = vec![position as usize];
    let mut window_start = prev_start;
    for boundary in (1..2 * anchors.len()).rev() {
        let (start, ref index) = backpointers[boundary];
        position = start + index[(position - window_start) as usize] as i64;
        window_start = start;
        path.push(position as usize);
    }
    path.reverse();
    Some(path.chunks(2).map(|p| (p[0], p[1])).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[rustfmt::skip]
    fn tokenizer() -> AlignTokenizer {
        let mut main: Vec<String> = vec!["<unk>".into()];
        main.extend((0..=255).map(|b| format!("<0x{b:02X}>")));
        main.extend(('a'..='z').map(String::from));
        main.extend(["▁", "▁h", "▁hi", "▁t", "▁th", "▁the", "re", "▁there", "3", "5", "0", ".", "3.", "今", "日", "▁今"].map(String::from));
        let merges: Vec<String> = ["▁ h", "▁h i", "▁ t", "▁t h", "▁th e", "r e", "▁the re", "3 .", "▁ 今"].map(String::from).into();
        // the CTC vocabulary: no "▁the" / "▁今" (its BPE stops short of them), a class the main vocabulary lacks
        let ctc: Vec<String> = main.iter().filter(|t| !matches!(t.as_str(), "▁" | "▁the" | "▁今")).cloned().chain(["▁zzz".into()]).collect();
        AlignTokenizer::new(&main, &merges, &ctc, HashMap::from([('A', "a".into())]))
    }

    fn pieces(t: &AlignTokenizer, word: &str) -> Vec<String> {
        let inv: HashMap<u32, &String> = t.align.vocab.iter().map(|(s, &i)| (i, s)).collect();
        t.labels(word).iter().map(|i| inv[i].clone()).collect()
    }

    #[rustfmt::skip]
    fn params(ctc_vocab: usize) -> HeadParams {
        HeadParams {
            ctc_layer: 8, ctc_vocab, wb_layer: 18, wb_hidden: 256, wb_kernel: 5, wb_dilations: vec![1, 2, 4, 8],
            wb_window: 48.0, wb_penalty: 0.05, wb_min_duration: 6, subsampling: 8, hop_length: 160, sample_rate: 16000,
        }
    }

    #[test]
    fn normalizes_like_the_alignment_tokenizer() {
        let t = tokenizer();
        assert_eq!(t.normalize("Hello,"), "hello");
        assert_eq!(t.normalize("$3.50."), "3.50");
        assert_eq!(t.normalize("U.S.A."), "usa");
        assert_eq!(t.normalize("Ｈｉ\u{200B}"), "hi"); // NFKC, format character dropped
        assert_eq!(t.normalize("STRAẞE ΟΔΟΣ"), "strasse οδοσ");
        assert_eq!(t.normalize("1\u{066B}5 \t x"), "1.5 x");
        assert_eq!(t.normalize("—…!"), "");
    }

    #[test]
    fn encodes_ctc_labels() {
        let t = tokenizer();
        assert_eq!(pieces(&t, "Hi!"), ["▁hi"]);
        // the alignment vocabulary lacks "▁the": no merge reaches "▁there" through it
        assert_eq!(pieces(&t, "there"), ["▁th", "e", "re"]);
        assert_eq!(pieces(&t, "3.50"), ["3.", "5", "0"]); // the lone "▁" (the blank) is dropped
        assert_eq!(pieces(&t, "é"), ["<0xC3>", "<0xA9>"]);
        assert!(pieces(&t, "?!").is_empty());
        assert_eq!(t.align.vocab["▁"], t.blank);
        assert!(!t.align.vocab.contains_key("▁zzz"));
    }

    #[test]
    fn words_tile_the_text() {
        let t = tokenizer();
        let text = "— Hi, there !  ";
        let words = t.words(text, false);
        let parts: Vec<&str> = words.iter().map(|(r, _)| &text[r.clone()]).collect();
        assert_eq!(parts, ["— Hi,", " there !  "]);
        assert!(t.words("?! …", false).is_empty());
    }

    #[test]
    fn splits_chinese_and_japanese_by_token() {
        let t = tokenizer();
        let text = "今日は。";
        let words = t.words(text, true);
        let parts: Vec<&str> = words.iter().map(|(r, _)| &text[r.clone()]).collect();
        assert_eq!(parts, ["今", "日", "は。"]); // "は" is three byte pieces, one unit
        assert_eq!(words[2].1.len(), 3);
        assert!(no_space("auto", "今日は良い天気"));
        assert!(!no_space("auto", "今日 hello world"));
        assert!(no_space("JA", "abc") && !no_space("en", "今日"));
    }

    /// Peaky logits over `dim` classes: frame t favours class `frames[t]`.
    fn one_hot(frames: &[usize], dim: usize) -> Vec<f32> {
        frames
            .iter()
            .flat_map(|&c| (0..dim).map(move |k| if k == c { 10.0 } else { 0.0 }))
            .collect()
    }

    fn logits(frames: &[usize]) -> Vec<f32> {
        one_hot(frames, 4) // blank = 3
    }

    #[test]
    fn forced_alignment_spans_labels() {
        let l = logits(&[1, 3, 2, 3, 2, 3]);
        let want = Some(vec![(0, 8), (16, 24), (32, 40)]);
        assert_eq!(ctc_label_spans(&l, 6, 4, &[1, 2, 2], 3, 8), want);
        // 4 labels on 3 frames: each frame split in two (4 spectrogram frames each)
        let spans = ctc_label_spans(&logits(&[1, 2, 1]), 3, 4, &[1, 2, 1, 2], 3, 8).unwrap();
        assert_eq!(spans.len(), 4);
        assert!(spans.windows(2).all(|w| w[0].1 <= w[1].0) && spans.iter().all(|s| s.1 - s.0 == 4 || s.1 - s.0 == 8));
        assert_eq!(ctc_label_spans(&logits(&[1, 2]), 2, 4, &[1, 2, 1, 2, 1], 3, 8), None);
    }

    #[test]
    fn places_word_boundaries() {
        let mut start = vec![-5.0; 61];
        let mut end = vec![-5.0; 61];
        start[12] = 0.0;
        end[40] = 0.0;
        let placed = place_boundaries(&start, &end, &[(8.0, 32.0)], 48.0, 0.05, 6);
        assert_eq!(placed, Some(vec![(12, 40)]));
        // two words whose best ends / starts cross: the order constraint keeps end_1 <= start_2
        end[50] = 0.0;
        start[45] = 0.0;
        let placed = place_boundaries(&start, &end, &[(8.0, 32.0), (36.0, 52.0)], 48.0, 0.05, 6).unwrap();
        assert!(placed[0].1 <= placed[1].0 && placed.iter().all(|&(s, e)| e >= s + 6));
        assert_eq!(place_boundaries(&start, &end, &[(10.0, 12.0)], 0.0, 0.05, 6), None);
    }

    #[test]
    fn aligns_words_end_to_end() {
        let t = tokenizer();
        let hi = t.align.vocab["▁hi"] as usize;
        let th = t.align.vocab["▁th"] as usize;
        let (e, re) = (t.align.vocab["e"] as usize, t.align.vocab["re"] as usize);
        let dim = t.blank as usize + 1;
        let path = [hi, t.blank as usize, th, e, re, t.blank as usize];
        let ctc = one_hot(&path, dim);
        let hp = params(dim);
        let words = align_words("Hi there.", "en", &ctc, 6, dim, 46, None, &t, &hp);
        let got: Vec<(&str, i64, i64)> = words.iter().map(|w| (w.text.as_str(), w.start_cs, w.end_cs)).collect();
        assert_eq!(got, [("Hi", 0, 8), (" there.", 16, 40)]);
        // the boundary head moves the end of "there." to its peak
        let mut boundary = vec![-8.0f32; 2 * 46];
        boundary[16] = 8.0;
        boundary[46 + 46 - 1] = 8.0;
        let words = align_words("Hi there.", "en", &ctc, 6, dim, 46, Some(&boundary), &t, &hp);
        assert_eq!((words[1].start_cs, words[1].end_cs), (16, 45));
        assert!(align_words("?!", "en", &ctc, 6, dim, 46, None, &t, &hp).is_empty());
    }
}
