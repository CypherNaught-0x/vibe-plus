//! usage: transcribe <model.gguf> <audio.wav> [--lang auto|en|...] [--vad ggml-silero.bin] [--cpu]
//!                   [--repeat N] [--dump DIR] [--words]
//!
//! Without --vad the audio is only split into <= 35 s chunks. --dump writes the first chunk's
//! log-mel ([T][n_mels]) and encoder output ([T_enc][d]) as raw little-endian f32 to DIR.

use cohere_rs::Model;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut positional = Vec::new();
    let (mut language, mut vad_path, mut dump, mut use_gpu, mut repeat) = ("auto".to_owned(), None, None, true, 1usize);
    let mut words = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--lang" => language = args.next().ok_or("--lang needs a value")?,
            "--vad" => vad_path = Some(args.next().ok_or("--vad needs a path")?),
            "--dump" => dump = Some(args.next().ok_or("--dump needs a directory")?),
            "--repeat" => repeat = args.next().ok_or("--repeat needs a count")?.parse()?,
            "--cpu" => use_gpu = false,
            "--words" => words = true,
            _ => positional.push(arg),
        }
    }
    let [model_path, audio_path] = positional.as_slice() else {
        return Err(
            "usage: transcribe <model.gguf> <audio.wav> [--lang L] [--vad PATH] [--cpu] [--repeat N] [--dump DIR]".into(),
        );
    };

    let load_started = std::time::Instant::now();
    let model = Model::load(model_path, use_gpu)?;
    let load_ms = load_started.elapsed().as_millis();
    let samples = read_wav(audio_path)?;
    let audio_s = samples.len() as f64 / 16_000.0;

    if let Some(dir) = dump {
        std::fs::create_dir_all(&dir)?;
        let end = samples.len().min(model.info().max_clip_s * 16_000);
        let mel = model.mel(&samples[..end])?;
        let encoded = model.encode(&mel, false)?;
        write_f32(&format!("{dir}/mel.f32"), &mel.data)?;
        write_f32(&format!("{dir}/enc.f32"), &encoded.states)?;
        eprintln!(
            "dumped mel {}x{} enc {}x{}",
            mel.num_frames,
            mel.num_mels,
            encoded.frames,
            model.info().encoder_dim
        );
    }

    let mut vad = match vad_path {
        Some(path) => Some(vad_rs::Vad::new(path, vad_rs::Options::regions())?),
        None => None,
    };
    let mut segments = Vec::new();
    let mut best = f64::INFINITY;
    for _ in 0..repeat {
        let started = std::time::Instant::now();
        segments = match vad.as_mut() {
            Some(vad) => model.transcribe(vad, &samples, &language)?.segments,
            None => model.transcribe_samples(&samples, &language)?,
        };
        best = best.min(started.elapsed().as_secs_f64());
    }
    let text = segments.iter().map(|t| t.text.as_str()).collect::<Vec<_>>().join(" ");
    if words {
        for segment in &segments {
            eprintln!("[{} - {}] {}", segment.start_cs, segment.end_cs, segment.text);
            for word in &segment.words {
                eprintln!("  {:>6} {:>6} {:?}", word.start_cs, word.end_cs, word.text);
            }
        }
    }
    eprintln!(
        "backend={} load_ms={load_ms} audio_s={audio_s:.2} best_s={best:.3} rtf={:.4}",
        if model.uses_gpu() { "gpu" } else { "cpu" },
        best / audio_s
    );
    println!("{text}");
    Ok(())
}

fn read_wav(path: &str) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    if spec.sample_rate != 16_000 || spec.channels != 1 {
        return Err("audio must be 16 kHz mono".into());
    }
    Ok(match spec.sample_format {
        hound::SampleFormat::Int => {
            let scale = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 / scale))
                .collect::<Result<_, _>>()?
        }
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
    })
}

fn write_f32(path: &str, data: &[f32]) -> std::io::Result<()> {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(path, bytes)
}
