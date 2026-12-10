//! Cohere Transcribe 2.0 (Nano and full) on ONNX Runtime (CPU).
//!
//! Nano uses the three-graph export at AugmentedHearing/cohere-transcribe-2.0-nano-onnx:
//! `preprocessor.onnx` turns 16 kHz audio into log-mel features,
//! `encoder.int8.onnx` computes the decoder's cross-attention keys and values
//! once, and `decoder.int8.onnx` emits one token per step over an explicit
//! self-attention cache.
//!
//! The full model uses onnx-community/cohere-transcribe-2.0-ONNX (q4): its
//! encoder returns hidden states, and its merged decoder takes and returns a
//! `past_key_values.*` tensor per layer. It shares Nano's preprocessor and
//! vocabulary, which compute the same features and token ids.
//! Decoding is greedy until `<|endoftext|>` for both.

use std::sync::atomic::{AtomicBool, Ordering};

use ferrous_opencc::config::BuiltinConfig;
use ferrous_opencc::OpenCC;
use ndarray::{Array2, Array5, ArrayD, Axis};
use ort::ep::CPU as CPUExecutionProvider;
use ort::inputs;
use ort::session::builder::{AutoDevicePolicy, GraphOptimizationLevel};
use ort::session::Session;
use ort::value::{DynValue, Tensor, TensorRef, ValueType};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

use super::model::ParakeetError;

const SAMPLE_RATE: usize = 16_000;
/// The model was trained on windows up to 35 s; split longer audio below that.
const MAX_CHUNK_SAMPLES: usize = 30 * SAMPLE_RATE;
/// Search the last 5 s of a long chunk for the quietest 100 ms to cut at.
const BOUNDARY_SEARCH_SAMPLES: usize = 5 * SAMPLE_RATE;
const ENERGY_WINDOW_SAMPLES: usize = SAMPLE_RATE / 10;
/// Shortest input the preprocessor accepts: two 10 ms feature frames.
const MIN_SAMPLES: usize = 2 * 160;
const MAX_NEW_TOKENS: usize = 512;
/// Self-attention cache layout: (layers, batch, heads, positions, head_dim).
const CACHE_LAYERS: usize = 4;
const CACHE_HEADS: usize = 4;
const CACHE_HEAD_DIM: usize = 128;

/// Languages with a `<|xx|>` token; anything else decodes with `<|unklang|>`.
const LANGUAGES: [&str; 14] = [
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
];

/// Files that mark the full model's layout; Nano's are `encoder.int8.onnx`
/// and `decoder.int8.onnx`.
const FULL_ENCODER: &str = "encoder_model_q4.onnx";
const FULL_DECODER: &str = "decoder_model_merged_q4.onnx";

enum Graphs {
    Nano {
        encoder: Session,
        decoder: Session,
    },
    Full {
        encoder: Session,
        decoder: Session,
        /// `past_key_values.*` inputs with their head count and head size.
        cache_inputs: Vec<(String, usize, usize)>,
    },
}

pub struct CohereModel {
    preprocessor: Session,
    graphs: Graphs,
    pieces: Vec<String>,
    /// `▁ <|startofcontext|> <|startoftranscript|> <|pnc|> <|verbatim|>`
    prompt_prefix: Vec<i64>,
    unknown_language: i64,
    language_ids: HashMap<&'static str, i64>,
    eos: i64,
    /// Cohere writes Chinese in Simplified characters; this converts it to
    /// Taiwan Traditional, with Taiwan vocabulary (OpenCC s2twp).
    to_zh_tw: OpenCC,
}

/// The Chinese script setting: Taiwan Traditional unless the user picks
/// Cohere's own Simplified output.
static TAIWAN_TRADITIONAL: AtomicBool = AtomicBool::new(true);

pub fn set_taiwan_traditional(enabled: bool) {
    TAIWAN_TRADITIONAL.store(enabled, Ordering::Relaxed);
}

fn session(model_dir: &Path, file: &str) -> Result<Session, ParakeetError> {
    let environment = crate::onnx_environment()
        .map_err(|error| ParakeetError::RuntimeUnavailable(error.to_string()))?;
    log::info!("Loading Cohere graph {}", file);
    let build = || -> ort::Result<Session> {
        Ok(Session::builder(environment)?
            // ort rc.15 defaults new sessions to a "max efficiency" device policy, which
            // picks CoreML on macOS; keep inference on CPU as before.
            .with_auto_device(AutoDevicePolicy::PreferCPU)?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_execution_providers(vec![CPUExecutionProvider::default().build()])?
            .commit_from_file(model_dir.join(file))?)
    };
    Ok(build()?)
}

fn output(
    outputs: &ort::session::SessionOutputs,
    name: &str,
) -> Result<ArrayD<f32>, ParakeetError> {
    Ok(outputs
        .get(name)
        .ok_or_else(|| ParakeetError::OutputNotFound(name.to_string()))?
        .try_extract_array::<f32>()?
        .to_owned())
}

impl CohereModel {
    pub fn new<P: AsRef<Path>>(model_dir: P) -> Result<Self, ParakeetError> {
        let dir = model_dir.as_ref();
        let pieces: Vec<String> = fs::read_to_string(dir.join("vocab.txt"))?
            .lines()
            .map(|line| line.rsplit_once(' ').map_or(line, |(piece, _)| piece).to_string())
            .collect();
        let index: HashMap<&str, i64> = pieces
            .iter()
            .enumerate()
            .map(|(id, piece)| (piece.as_str(), id as i64))
            .collect();
        let id = |piece: &str| {
            index
                .get(piece)
                .copied()
                .ok_or_else(|| ParakeetError::InputNotFound(format!("vocab piece {}", piece)))
        };
        let prompt_prefix = [
            "▁",
            "<|startofcontext|>",
            "<|startoftranscript|>",
            "<|pnc|>",
            "<|verbatim|>",
        ]
        .iter()
        .map(|piece| id(piece))
        .collect::<Result<Vec<_>, _>>()?;
        let mut language_ids = HashMap::new();
        for code in LANGUAGES {
            language_ids.insert(code, id(&format!("<|{}|>", code))?);
        }

        let graphs = if dir.join(FULL_ENCODER).exists() {
            let decoder = session(dir, FULL_DECODER)?;
            let cache_inputs = decoder
                .inputs()
                .iter()
                .filter(|input| input.name().starts_with("past_key_values."))
                .map(|input| match input.dtype() {
                    ValueType::Tensor { shape, .. } if shape.len() == 4 => Ok((
                        input.name().to_string(),
                        shape[1] as usize,
                        shape[3] as usize,
                    )),
                    _ => Err(ParakeetError::InputNotFound(format!(
                        "4-D cache input {}",
                        input.name()
                    ))),
                })
                .collect::<Result<Vec<_>, _>>()?;
            Graphs::Full {
                encoder: session(dir, FULL_ENCODER)?,
                decoder,
                cache_inputs,
            }
        } else {
            Graphs::Nano {
                encoder: session(dir, "encoder.int8.onnx")?,
                decoder: session(dir, "decoder.int8.onnx")?,
            }
        };

        Ok(Self {
            preprocessor: session(dir, "preprocessor.onnx")?,
            graphs,
            unknown_language: id("<|unklang|>")?,
            eos: id("<|endoftext|>")?,
            language_ids,
            prompt_prefix,
            pieces,
            to_zh_tw: OpenCC::from_config(BuiltinConfig::S2twp)
                .map_err(|e| ParakeetError::RuntimeUnavailable(format!("OpenCC s2twp: {e}")))?,
        })
    }

    /// Transcribe 16 kHz mono samples. `language` is meetily's preference:
    /// a code such as "ja", or "auto" / "auto-translate" / None for detection.
    /// Cohere cannot translate, so "auto-translate" transcribes as detected.
    pub fn transcribe_samples(
        &mut self,
        samples: Vec<f32>,
        language: Option<&str>,
    ) -> Result<String, ParakeetError> {
        let language_id = match language {
            None | Some("auto") | Some("auto-translate") => self.unknown_language,
            Some(code) => match self.language_ids.get(code) {
                Some(&id) => id,
                None => {
                    log::warn!(
                        "Cohere does not support language '{}', using auto-detection",
                        code
                    );
                    self.unknown_language
                }
            },
        };
        let mut texts = Vec::new();
        for chunk in split_chunks(&samples) {
            if chunk.len() < MIN_SAMPLES {
                continue;
            }
            let text = self.transcribe_chunk(chunk, language_id)?;
            if !text.is_empty() {
                texts.push(text);
            }
        }
        let text = texts.join(" ");
        let convert = TAIWAN_TRADITIONAL.load(Ordering::Relaxed) && is_chinese_output(language, &text);
        Ok(if convert { self.to_zh_tw.convert(&text) } else { text })
    }

    fn transcribe_chunk(&mut self, chunk: &[f32], language_id: i64) -> Result<String, ParakeetError> {
        let waveform = Array2::from_shape_vec((1, chunk.len()), chunk.to_vec())?;
        let features = {
            let outputs = self
                .preprocessor
                .run(inputs!["waveform" => TensorRef::from_array_view(waveform.view())?])?;
            output(&outputs, "features")?
        };
        let mut prompt = self.prompt_prefix.clone();
        prompt.push(language_id);
        let generated = match &mut self.graphs {
            Graphs::Nano { encoder, decoder } => decode_nano(encoder, decoder, &features, prompt, self.eos)?,
            Graphs::Full { encoder, decoder, cache_inputs } => {
                decode_full(encoder, decoder, cache_inputs, &features, prompt, self.eos)?
            }
        };
        Ok(self.detokenize(&generated))
    }

    /// SentencePiece decode: `▁` is a space, `<0xNN>` pieces are raw UTF-8
    /// bytes, and `<|...|>` control pieces are dropped.
    fn detokenize(&self, ids: &[i64]) -> String {
        let mut text = String::new();
        let mut bytes = Vec::new();
        for &id in ids {
            let piece = self.pieces.get(id as usize).map(String::as_str).unwrap_or("");
            if let Some(hex) = piece.strip_prefix("<0x").and_then(|p| p.strip_suffix('>')) {
                if let Ok(byte) = u8::from_str_radix(hex, 16) {
                    bytes.push(byte);
                    continue;
                }
            }
            if !bytes.is_empty() {
                text.push_str(&String::from_utf8_lossy(&bytes));
                bytes.clear();
            }
            if piece.starts_with("<|") && piece.ends_with("|>") {
                continue;
            }
            text.push_str(&piece.replace('▁', " "));
        }
        text.push_str(&String::from_utf8_lossy(&bytes));
        text.trim().to_string()
    }
}

/// Chinese when the language is zh, or when auto-detection returned text
/// that is Chinese by script.
fn is_chinese_output(language: Option<&str>, text: &str) -> bool {
    match language {
        Some("zh") => true,
        None | Some("auto") | Some("auto-translate") => is_chinese(text),
        Some(_) => false,
    }
}

/// Han characters with no kana or hangul: auto-detected Chinese, not
/// Japanese or Korean.
fn is_chinese(text: &str) -> bool {
    let mut han = false;
    for c in text.chars() {
        match c as u32 {
            0x3040..=0x30FF | 0x31F0..=0x31FF | 0xFF66..=0xFF9F => return false,
            0x1100..=0x11FF | 0x3130..=0x318F | 0xAC00..=0xD7AF => return false,
            0x3400..=0x4DBF | 0x4E00..=0x9FFF => han = true,
            _ => {}
        }
    }
    han
}

/// Index of the largest value: greedy decoding.
fn argmax<'a>(values: impl Iterator<Item = &'a f32>) -> i64 {
    values
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |best, (i, &v)| if v > best.1 { (i, v) } else { best })
        .0 as i64
}

fn warn_if_truncated(finished: bool) {
    if !finished {
        log::warn!("Cohere decoding hit the {} token limit", MAX_NEW_TOKENS);
    }
}

fn decode_nano(
    encoder: &mut Session,
    decoder: &mut Session,
    features: &ArrayD<f32>,
    prompt: Vec<i64>,
    eos: i64,
) -> Result<Vec<i64>, ParakeetError> {
    let (cross_k, cross_v) = {
        let outputs =
            encoder.run(inputs!["features" => TensorRef::from_array_view(features.view())?])?;
        (output(&outputs, "cross_k")?, output(&outputs, "cross_v")?)
    };

    let empty = Array5::<f32>::zeros((CACHE_LAYERS, 1, CACHE_HEADS, 0, CACHE_HEAD_DIM));
    let mut past_k = empty.clone().into_dyn();
    let mut past_v = empty.into_dyn();
    let mut step_ids = prompt;
    let mut generated = Vec::new();
    let mut finished = false;
    for _ in 0..MAX_NEW_TOKENS {
        let input_ids = Array2::from_shape_vec((1, step_ids.len()), step_ids.clone())?;
        let outputs = decoder.run(inputs![
            "input_ids" => TensorRef::from_array_view(input_ids.view())?,
            "past_k" => TensorRef::from_array_view(past_k.view())?,
            "past_v" => TensorRef::from_array_view(past_v.view())?,
            "cross_k" => TensorRef::from_array_view(cross_k.view())?,
            "cross_v" => TensorRef::from_array_view(cross_v.view())?,
        ])?;
        let logits = output(&outputs, "logits")?;
        let token = argmax(logits.index_axis(Axis(0), 0).iter());
        if token == eos {
            finished = true;
            break;
        }
        generated.push(token);
        past_k = output(&outputs, "present_k")?;
        past_v = output(&outputs, "present_v")?;
        step_ids = vec![token];
    }
    warn_if_truncated(finished);
    Ok(generated)
}

fn decode_full(
    encoder: &mut Session,
    decoder: &mut Session,
    cache_inputs: &[(String, usize, usize)],
    features: &ArrayD<f32>,
    prompt: Vec<i64>,
    eos: i64,
) -> Result<Vec<i64>, ParakeetError> {
    let hidden: DynValue = {
        let mut outputs = encoder
            .run(inputs!["input_features" => TensorRef::from_array_view(features.view())?])?;
        outputs
            .remove("last_hidden_state")
            .ok_or_else(|| ParakeetError::OutputNotFound("last_hidden_state".to_string()))?
    };

    // Every cache starts empty. The decoder's self-attention caches grow each
    // step; the cross-attention ("encoder") caches come from the first step
    // and stay fixed, as in the reference decoder.
    let mut cache: Vec<(String, DynValue)> = cache_inputs
        .iter()
        .map(|(name, heads, head_dim)| {
            let empty = ndarray::Array4::<f32>::zeros((1, *heads, 0, *head_dim));
            Ok((name.clone(), Tensor::from_array(empty)?.into_dyn()))
        })
        .collect::<Result<_, ParakeetError>>()?;

    let mut step_ids = prompt;
    let mut generated = Vec::new();
    let mut finished = false;
    for step in 0..MAX_NEW_TOKENS {
        let input_ids = Array2::from_shape_vec((1, step_ids.len()), step_ids.clone())?;
        let mut feed: Vec<(String, ort::session::SessionInputValue<'_>)> = Vec::with_capacity(cache.len() + 2);
        feed.push(("input_ids".to_string(), TensorRef::from_array_view(input_ids.view())?.into()));
        feed.push(("encoder_hidden_states".to_string(), (&hidden).into()));
        for (name, value) in &cache {
            feed.push((name.clone(), value.into()));
        }
        let mut outputs = decoder.run(feed)?;
        let logits = output(&outputs, "logits")?;
        let last = logits.shape()[1] - 1;
        let token = argmax(logits.index_axis(Axis(0), 0).index_axis(Axis(0), last).iter());
        if token == eos {
            finished = true;
            break;
        }
        generated.push(token);
        for (name, value) in cache.iter_mut() {
            if step > 0 && name.contains(".encoder.") {
                continue;
            }
            let present = name.replacen("past_key_values.", "present.", 1);
            *value = outputs
                .remove(&present)
                .ok_or_else(|| ParakeetError::OutputNotFound(present.clone()))?;
        }
        step_ids = vec![token];
    }
    warn_if_truncated(finished);
    Ok(generated)
}

/// Split audio longer than `MAX_CHUNK_SAMPLES` at the quietest 100 ms window
/// near each chunk's end, so cuts fall between words.
fn split_chunks(samples: &[f32]) -> Vec<&[f32]> {
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < samples.len() {
        let mut end = (start + MAX_CHUNK_SAMPLES).min(samples.len());
        if end < samples.len() {
            let search_start = start.max(end - BOUNDARY_SEARCH_SAMPLES);
            end = (search_start..end.saturating_sub(ENERGY_WINDOW_SAMPLES))
                .step_by(ENERGY_WINDOW_SAMPLES)
                .min_by(|&a, &b| {
                    let energy = |k: usize| -> f32 {
                        samples[k..k + ENERGY_WINDOW_SAMPLES].iter().map(|s| s * s).sum()
                    };
                    energy(a).total_cmp(&energy(b))
                })
                .filter(|&cut| cut > start)
                .unwrap_or(end);
        }
        chunks.push(&samples[start..end]);
        start = end;
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Parity with the Python reference decoder on real speech. Needs the
    /// downloaded model and fixtures, so it only runs on request:
    /// COHERE_TEST_MODEL_DIR=... COHERE_TEST_FIXTURES=... cargo test -- --ignored
    /// Each fixture is `<name>.f32` (16 kHz mono f32le), `<name>.lang` and
    /// `<name>.expected` (the reference transcript).
    #[test]
    #[ignore]
    fn matches_reference_transcripts() {
        let model_dir = std::env::var("COHERE_TEST_MODEL_DIR").expect("COHERE_TEST_MODEL_DIR");
        let fixtures = std::path::PathBuf::from(
            std::env::var("COHERE_TEST_FIXTURES").expect("COHERE_TEST_FIXTURES"),
        );
        let mut model = CohereModel::new(&model_dir).expect("load Cohere model");
        set_taiwan_traditional(true);
        let mut checked = 0;
        for entry in fs::read_dir(&fixtures).expect("read fixtures") {
            let path = entry.expect("fixture entry").path();
            if path.extension().and_then(|e| e.to_str()) != Some("f32") {
                continue;
            }
            let samples: Vec<f32> = fs::read(&path)
                .expect("read samples")
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            let language = fs::read_to_string(path.with_extension("lang")).expect("lang");
            let expected = fs::read_to_string(path.with_extension("expected")).expect("expected");
            let text = model
                .transcribe_samples(samples, Some(language.trim()))
                .expect("transcribe");
            // The Python reference writes Chinese in Simplified characters.
            let expected = match language.trim() {
                "zh" => model.to_zh_tw.convert(expected.trim()),
                _ => expected.trim().to_string(),
            };
            assert_eq!(text, expected, "{}", path.display());
            checked += 1;
        }
        assert!(checked > 0, "no fixtures in {}", fixtures.display());
    }

    #[test]
    fn detects_chinese_by_script() {
        assert!(is_chinese("它们的热行为不像地球上的大型洞穴那么稳定"));
        assert!(!is_chinese("東京は日本の首都です"));
        assert!(!is_chinese("서울은 한국의 수도입니다"));
        assert!(!is_chinese("Hello, world"));
        assert!(is_chinese_output(Some("zh"), "Hello"));
        assert!(!is_chinese_output(Some("ja"), "日本"));
        assert!(is_chinese_output(Some("auto"), "中文"));
    }

    #[test]
    fn converts_to_taiwan_traditional() {
        let opencc = OpenCC::from_config(BuiltinConfig::S2twp).expect("s2twp");
        assert_eq!(opencc.convert("这个软件的网络连接"), "這個軟體的網路連線");
    }

    #[test]
    fn short_audio_is_one_chunk() {
        let samples = vec![0.1f32; 10 * SAMPLE_RATE];
        let chunks = split_chunks(&samples);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].len(), samples.len());
    }

    #[test]
    fn long_audio_splits_at_the_quiet_window() {
        // 70 s of tone with silence at 28.0-28.1 s and 56.0-56.1 s.
        let mut samples = vec![0.5f32; 70 * SAMPLE_RATE];
        for quiet in [28 * SAMPLE_RATE, 56 * SAMPLE_RATE] {
            samples[quiet..quiet + ENERGY_WINDOW_SAMPLES].fill(0.0);
        }
        let chunks = split_chunks(&samples);
        let lengths: Vec<usize> = chunks.iter().map(|c| c.len()).collect();
        assert_eq!(lengths, vec![28 * SAMPLE_RATE, 28 * SAMPLE_RATE, 14 * SAMPLE_RATE]);
        assert!(chunks.iter().all(|c| c.len() <= MAX_CHUNK_SAMPLES));
    }
}
