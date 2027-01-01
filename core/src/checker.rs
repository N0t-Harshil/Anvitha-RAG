//! Decides whether the passages hold an answer, so no chat model is asked to write one when they do not.
//! A small extractive model (deepset/tinyroberta-squad2) runs on the CPU, whichever chat model is chosen.

use std::{fs, path::Path, sync::LazyLock};

use anyhow::{anyhow, bail, Context, Result};
use candle_core::{DType, Device, Tensor, D};
use candle_nn::{Linear, Module, VarBuilder};
use candle_transformers::models::xlm_roberta::{Config, XLMRobertaModel};
use regex::Regex;
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;

const BASE: &str = "https://huggingface.co/deepset/tinyroberta-squad2/resolve/12b287c9df677e28b07f0a023850dba68c997dbf/";
const FILES: [(&str, &str); 3] = [
    ("config.json", "7ce4cd7a367750fda5a31ac623632463a07f853fc65b1079c27ff4e8bb52ad67"),
    ("tokenizer.json", "33465117406b9007673e8ba283f7f1383d9b5094df947481af60eec94ed7d7bd"),
    ("model.safetensors", "39955cbf5f636762a2ef642b718c8c6e172d153c94a13de40b37efd00822cd80"),
];
/// Download size shown to the user.
pub const SIZE_MB: u64 = 312;

const WINDOW: usize = 384;
const STRIDE: usize = 128;
const LONGEST_ANSWER: usize = 30;
// RoBERTa's start and end markers.
const START: u32 = 0;
const END: u32 = 2;

pub trait Judge: Send + Sync {
    /// Whether `passage` holds an answer to `question`.
    fn holds(&self, question: &str, passage: &str) -> Result<bool>;
}

pub fn installed(dir: &Path) -> bool {
    FILES.iter().all(|(name, _)| dir.join(name).is_file())
}

/// Download the model into `dir`. A file is kept only if it matches its pinned hash.
pub async fn install(dir: &Path, progress: &(dyn Fn(u64) + Send + Sync)) -> Result<()> {
    fs::create_dir_all(dir)?;
    let client = reqwest::Client::new();
    let mut done = 0u64;
    for (name, want) in FILES {
        let path = dir.join(name);
        if path.is_file() {
            continue;
        }
        let part = dir.join(format!("{name}.part"));
        let mut response = client.get(format!("{BASE}{name}")).send().await?.error_for_status()?;
        let mut file = fs::File::create(&part)?;
        let mut hash = Sha256::new();
        while let Some(chunk) = response.chunk().await? {
            std::io::Write::write_all(&mut file, &chunk)?;
            hash.update(&chunk);
            done += chunk.len() as u64;
            progress(done / 1_048_576);
        }
        drop(file);
        let got: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
        if got != want {
            let _ = fs::remove_file(&part);
            bail!("The answer checker download was damaged ({name}). Try again.");
        }
        fs::rename(&part, &path)?;
    }
    Ok(())
}

pub struct Checker {
    tokenizer: Tokenizer,
    model: XLMRobertaModel,
    answer: Linear,
}

impl Checker {
    pub fn load(dir: &Path) -> Result<Checker> {
        let config: Config = serde_json::from_str(&fs::read_to_string(dir.join("config.json"))?)?;
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| anyhow!("{e}"))?;
        let bytes = fs::read(dir.join("model.safetensors"))?;
        let weights = VarBuilder::from_buffered_safetensors(bytes, DType::F32, &Device::Cpu)
            .context("The answer checker files could not be read")?;
        let model = XLMRobertaModel::new(&config, weights.pp("roberta"))?;
        let answer = candle_nn::linear(config.hidden_size, 2, weights.pp("qa_outputs"))?;
        Ok(Checker { tokenizer, model, answer })
    }

    /// How far the best answer span beats "no answer here". Above zero means the passage holds one.
    pub fn margin(&self, question: &str, passage: &str) -> Result<f32> {
        let encode = |t: &str| self.tokenizer.encode(t, false).map_err(|e| anyhow!("{e}"));
        let mut question = encode(question)?.get_ids().to_vec();
        question.truncate(WINDOW / 2);
        let passage = encode(passage)?;
        let words = passage.get_ids();
        let lead = question.len() + 3;
        let room = WINDOW - lead - 1;
        let mut best = f32::MIN;
        let mut from = 0;
        while from < words.len() {
            let to = (from + room).min(words.len());
            let mut ids = vec![START];
            ids.extend(&question);
            ids.extend([END, END]);
            ids.extend(&words[from..to]);
            ids.push(END);
            let len = ids.len();
            let input = Tensor::from_vec(ids, (1, len), &Device::Cpu)?;
            let mask = input.ones_like()?;
            let hidden = self.model.forward(&input, &mask, &input.zeros_like()?, None, None, None)?;
            let scores = self.answer.forward(&hidden)?;
            let scores = scores.squeeze(0)?.transpose(0, D::Minus1)?.to_vec2::<f32>()?;
            let (start, end) = (&scores[0], &scores[1]);
            let none = start[0] + end[0];
            for i in lead..len - 1 {
                for j in i..(i + LONGEST_ANSWER + 1).min(len - 1) {
                    best = best.max(start[i] + end[j] - none);
                }
            }
            if to == words.len() {
                break;
            }
            from += room - STRIDE;
        }
        Ok(best)
    }
}

impl Judge for Checker {
    fn holds(&self, question: &str, passage: &str) -> Result<bool> {
        Ok(self.margin(question, passage)? > 0.0)
    }
}

/// The question, plus each half of a two-part one: one passage rarely answers both halves at once.
pub fn parts(question: &str) -> Vec<String> {
    static JOIN: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i),? and |,? compared (?:with|to) |,? compare with |\bversus\b|; ").unwrap()
    });
    let mut out = vec![question.to_string()];
    let bits: Vec<&str> = JOIN.split(question).filter(|b| b.split_whitespace().count() >= 4).collect();
    if bits.len() > 1 {
        out.extend(bits.iter().map(|b| format!("{}?", b.trim_matches([' ', ',', '?']))));
    }
    out
}

/// Questions a find-the-sentence model cannot judge: overviews of the files, and follow-ups that
/// only make sense with the turn before them.
// shortcut: a word list; replace it if real use shows overviews being refused or traps slipping through.
pub fn cannot_judge(question: &str, follow_up: bool) -> bool {
    static OVERVIEW: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)\b(my (files|documents|notes)|summari[sz]e|summary|overview|compare|across|list (all|every))\b")
            .unwrap()
    });
    static LEANS: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?i)\b(it|its|they|them|their|that|those|these|he|she|his|her)\b").unwrap());
    OVERVIEW.is_match(question) || (follow_up && LEANS.is_match(question))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_part_questions_are_split_and_simple_ones_are_not() {
        let two = parts("What damages perovskite cells, and how much does heat cut panel output?");
        assert_eq!(two[1..], ["What damages perovskite cells?", "how much does heat cut panel output?"]);
        assert_eq!(parts("How long is the warranty?").len(), 1);
        assert_eq!(parts("What do salt and pepper cost?").len(), 1);
    }

    #[test]
    fn overviews_and_follow_ups_are_left_to_the_other_checks() {
        assert!(cannot_judge("What do my files say about inverters?", false));
        assert!(cannot_judge("How long does it last?", true));
        assert!(!cannot_judge("How long does it last?", false));
        assert!(!cannot_judge("What is the price of a battery?", true));
    }

    /// Needs the downloaded model: set ANVITHA_CHECKER to its folder.
    #[test]
    #[ignore]
    fn the_model_tells_a_passage_with_the_answer_from_one_without() {
        let checker = Checker::load(Path::new(&std::env::var("ANVITHA_CHECKER").unwrap())).unwrap();
        let text = "Most residential solar panels contain 60 or 72 cells. Inverters are replaced after 10 to 15 years.";
        for (q, want) in [
            ("How many cells do most residential solar panels contain?", true),
            ("Who invented the solar panel?", false),
        ] {
            let margin = checker.margin(q, text).unwrap();
            println!("{margin:.3} {q}");
            assert_eq!(margin > 0.0, want, "{q}");
        }
    }
}
