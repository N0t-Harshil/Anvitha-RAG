//! The brain world's two files. `backbone.md` maps every file and the links between them; `learn.md`
//! holds what the user has corrected. Both are built by code, so they do not depend on the chat model.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::text::{content_tokens, split_after, tokenize, Tokens};

pub const BACKBONE: &str = "backbone.md";
pub const LEARN: &str = "learn.md";

// shortcut: set without measuring real embedding models; tune it on a vault of 50 files or more.
const SIMILAR: f32 = 0.75;
// A file with no other link is joined to its closest file, if that is at least this close.
const NEAREST: f32 = 0.65;
// Left over from how files are read (sheet rows, LaTeX commands), not about their subject.
const NOISE: [&str; 6] = ["sheet", "sheets", "row", "rows", "frac", "rho"];
const LINKS_PER_FILE: usize = 3;

// ---------------------------------------------------------------------- lessons

#[derive(Debug, Clone, PartialEq)]
pub struct Lesson {
    pub question: String,
    pub answer: String,
    pub date: String,
}

const HEADER: &str = "# Lessons from you\n\nWritten only from your corrections. Edit or delete any of them.\n";

pub fn parse_lessons(text: &str) -> Vec<Lesson> {
    text.replace("\r\n", "\n")
        .split("\n## ")
        .skip(1)
        .filter_map(|block| {
            let (question, body) = block.split_once('\n')?;
            let (answer, date) = match body.rsplit_once("_(from you, ") {
                Some((answer, date)) => (answer, date.split(')').next().unwrap_or("")),
                None => (body, ""),
            };
            let (question, answer) = (question.trim(), answer.trim());
            (!question.is_empty() && !answer.is_empty()).then(|| Lesson {
                question: question.into(),
                answer: answer.into(),
                date: date.into(),
            })
        })
        .collect()
}

pub fn render_lessons(lessons: &[Lesson]) -> String {
    let mut out = HEADER.to_string();
    for l in lessons {
        out.push_str(&format!("\n## {}\n{}\n_(from you, {})_\n", l.question, l.answer, l.date));
    }
    out
}

/// A later correction of the same question replaces the earlier one.
pub fn add_lesson(lessons: &mut Vec<Lesson>, question: &str, answer: &str, date: &str) {
    let question = question.split_whitespace().collect::<Vec<_>>().join(" ");
    // A line starting with '#' would be read back as the next lesson.
    let answer = answer.lines().map(|l| l.trim_start().trim_start_matches('#').trim()).collect::<Vec<_>>();
    lessons.retain(|l| !same_question(&l.question, &question));
    lessons.push(Lesson { question, answer: answer.join("\n").trim().into(), date: date.into() });
}

/// Same words in any order. Question words count: "who" and "when" ask different things.
pub fn same_question(a: &str, b: &str) -> bool {
    let words = |t: &str| -> BTreeSet<String> {
        t.to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty() && !matches!(*w, "a" | "an" | "the"))
            .map(str::to_string)
            .collect()
    };
    !words(a).is_empty() && words(a) == words(b)
}

/// Lessons about much the same thing as `question`, closest first.
pub fn related<'a>(lessons: &'a [Lesson], question: &str) -> Vec<&'a Lesson> {
    let asked = content_tokens(question);
    let mut scored: Vec<(f64, &Lesson)> = lessons
        .iter()
        .filter_map(|l| {
            let taught = content_tokens(&l.question);
            let shared = asked.intersection(&taught).count();
            let score = shared as f64 / asked.union(&taught).count().max(1) as f64;
            (shared >= 2 && score >= 0.5).then_some((score, l))
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    scored.into_iter().map(|s| s.1).collect()
}

// ---------------------------------------------------------------------- map

/// The file-to-file links written in backbone.md, each pair once, so the graph shows what the map says.
pub fn links_in(map: &str) -> BTreeSet<(String, String)> {
    let mut file = "";
    let mut out = BTreeSet::new();
    for line in map.lines() {
        if let Some(name) = line.strip_prefix("## ") {
            file = name.trim();
        } else if let Some((other, _)) = line.strip_prefix("Linked to ").and_then(|l| l.rsplit_once(": ")) {
            let (a, b) = if file < other { (file, other) } else { (other, file) };
            out.insert((a.to_string(), b.to_string()));
        }
    }
    out
}

pub struct File {
    pub name: String,
    pub about: String,
    pub topics: Vec<String>,
    /// (other file, why it is linked)
    pub links: Vec<(String, String)>,
}

/// One entry per file, in the order given. `passages` are (file, text); `vectors` match them, or are empty.
/// `topics` are (title, files it was read from).
pub fn map(passages: &[(&str, &str)], vectors: &[Vec<f32>], topics: &[(String, Vec<String>)]) -> Vec<File> {
    let mut names: Vec<&str> = vec![];
    let mut texts: HashMap<&str, String> = HashMap::new();
    let mut centres: HashMap<&str, Vec<f32>> = HashMap::new();
    for (i, &(file, text)) in passages.iter().enumerate() {
        if !texts.contains_key(file) {
            names.push(file);
        }
        let all = texts.entry(file).or_default();
        all.push_str(text);
        all.push('\n');
        if let Some(v) = vectors.get(i) {
            let sum = centres.entry(file).or_insert_with(|| vec![0.0; v.len()]);
            sum.iter_mut().zip(v).for_each(|(s, x)| *s += x);
        }
    }
    let mut spread: HashMap<String, usize> = HashMap::new();
    for text in texts.values() {
        for word in content_tokens(text) {
            *spread.entry(word).or_default() += 1;
        }
    }

    let mut files: Vec<File> = names
        .iter()
        .map(|&name| {
            let mut links: Vec<(String, String)> = vec![];
            for (title, files) in topics.iter().filter(|(_, f)| f.iter().any(|f| f == name)) {
                for other in files.iter().filter(|o| *o != name && names.contains(&o.as_str())) {
                    if !links.iter().any(|(f, _)| f == other) {
                        links.push((other.clone(), format!("both cover {title}")));
                    }
                }
            }
            if let Some(mine) = centres.get(name) {
                let mut near: Vec<(f32, &str)> = names
                    .iter()
                    .filter(|&&o| o != name && !links.iter().any(|(f, _)| f == o))
                    .filter_map(|&o| Some((cosine(mine, centres.get(o)?), o)))
                    .filter(|&(score, _)| score >= SIMILAR)
                    .collect();
                near.sort_by(|a, b| b.0.total_cmp(&a.0));
                links.extend(near.iter().map(|&(_, o)| (o.to_string(), "similar content".to_string())));
            }
            links.truncate(LINKS_PER_FILE);
            File {
                name: name.to_string(),
                about: about(&texts[name], &spread, names.len()),
                topics: topics.iter().filter(|(_, f)| f.iter().any(|f| f == name)).map(|t| t.0.clone()).collect(),
                links,
            }
        })
        .collect();

    // Decided from the links above, so one orphan's new link does not hide that another is an orphan.
    let closest: Vec<(usize, usize)> = (0..files.len())
        .filter(|&i| files[i].links.is_empty())
        .filter_map(|i| {
            let mine = centres.get(names[i])?;
            (0..files.len())
                .filter(|&j| j != i)
                .filter_map(|j| Some((cosine(mine, centres.get(names[j])?), j)))
                .max_by(|a, b| a.0.total_cmp(&b.0))
                .filter(|best| best.0 >= NEAREST)
                .map(|best| (i, best.1))
        })
        .collect();
    for (i, j) in closest {
        for (from, to) in [(i, j), (j, i)] {
            let name = files[to].name.clone();
            if !files[from].links.iter().any(|l| l.0 == name) {
                files[from].links.push((name, "closest file".to_string()));
            }
        }
    }
    files
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let size = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (size(a) * size(b)).max(f32::EPSILON)
}

/// The opening sentence, then the words that set this file apart from the others.
fn about(text: &str, spread: &HashMap<String, usize>, files: usize) -> String {
    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let first = split_after(&flat, &['.', '!', '?'], "\"'([").first().copied().unwrap_or("").trim().to_string();
    let first = first.split(' ').take(40).collect::<Vec<_>>().join(" ");
    // Counted by stem, so "cell" and "cells" are one word, but shown as the file writes it.
    let mut seen: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    for word in text.to_lowercase().split(|c: char| !c.is_alphabetic() && c != '-') {
        let word = word.trim_matches('-');
        if word.chars().count() < 3 || NOISE.contains(&word) || word.split('-').any(|w| NOISE.contains(&w)) {
            continue;
        }
        if let Some(stem) = tokenize(word).into_iter().next() {
            *seen.entry(stem).or_default().entry(word.to_string()).or_default() += 1;
        }
    }
    let mut ranked: Vec<(f64, String)> = seen
        .into_iter()
        .map(|(stem, forms)| {
            let n: usize = forms.values().sum();
            let rarity = (1.0 + files as f64 / spread.get(&stem).copied().unwrap_or(1) as f64).ln();
            let shown = forms.into_iter().max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
            (n as f64 * rarity, shown.map(|f| f.0).unwrap_or(stem))
        })
        .collect();
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let words: Vec<String> = ranked.into_iter().take(12).map(|r| r.1).collect();
    format!("{first}\nKey words: {}", words.join(", "))
}

pub fn render_map(files: &[File], lessons: &[Lesson], date: &str) -> String {
    let mut out = format!(
        "# Backbone\n\n_{} files · updated {date}_\n\nThe map of your files. Search results follow these links.\n",
        files.len()
    );
    for f in files {
        out.push_str(&format!("\n## {}\n{}\n", f.name, f.about));
        if !f.topics.is_empty() {
            let topics: Vec<String> = f.topics.iter().map(|t| format!("[[{t}]]")).collect();
            out.push_str(&format!("Topics: {}\n", topics.join(", ")));
        }
        for (other, why) in &f.links {
            out.push_str(&format!("Linked to {other}: {why}\n"));
        }
    }
    if !lessons.is_empty() {
        out.push_str(&format!("\n## Lessons from you\nFull text in [[learn]].\n"));
        lessons.iter().for_each(|l| out.push_str(&format!("- {}\n", l.question)));
    }
    out
}

/// One link hop: the best-ranked passage from a file that a top result links to and that is not
/// among the top results yet. It has to share a word with the question.
pub fn follow(files: &[File], passages: &[(&str, &str)], order: &[usize], top: usize, query: &str) -> Option<usize> {
    let shown: HashSet<&str> = order.iter().take(top).map(|&i| passages[i].0).collect();
    let linked: HashSet<&str> = order
        .iter()
        .take(2)
        .filter_map(|&i| files.iter().find(|f| f.name == passages[i].0))
        .flat_map(|f| f.links.iter().map(|l| l.0.as_str()))
        .filter(|name| !shown.contains(name))
        .collect();
    let asked: Tokens = content_tokens(query);
    order
        .iter()
        .skip(top)
        .copied()
        .find(|&i| linked.contains(passages[i].0) && !content_tokens(passages[i].1).is_disjoint(&asked))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_correction_replaces_the_old_one_and_survives_a_round_trip() {
        let mut lessons = vec![];
        add_lesson(&mut lessons, "How long is the warranty?", "20 years.", "2027-01-01");
        add_lesson(&mut lessons, "how long is  warranty", "## 25 years.\nSee the guide.", "2027-01-02");
        let back = parse_lessons(&render_lessons(&lessons));
        assert_eq!(back, lessons);
        assert_eq!((back.len(), back[0].answer.as_str()), (1, "25 years.\nSee the guide."));
    }

    #[test]
    fn only_the_same_question_counts_as_already_taught() {
        assert!(same_question("Who invented the panel?", "who invented panel"));
        assert!(!same_question("Who invented the panel?", "When was the panel invented?"));
        let mut lessons = vec![];
        add_lesson(&mut lessons, "What is the battery warranty length?", "Ten years.", "");
        assert_eq!(related(&lessons, "What is the warranty length of a battery?").len(), 1);
        assert!(related(&lessons, "What do turbines cost?").is_empty());
    }

    #[test]
    fn key_words_are_real_words_and_a_lone_file_gets_its_closest_neighbour() {
        let passages = [
            ("cells.txt", "Sheet cells, rows 2-3: series 120 of perovskite cells measured in celsius."),
            ("guide.txt", "Solar panels on a roof."),
            ("bread.txt", "Bread needs flour."),
        ];
        // cells is 0.7 from guide: under the usual cut-off. bread is near nothing.
        let vectors = vec![vec![1.0, 0.0, 0.0], vec![0.7, 0.714, 0.0], vec![0.0, 0.0, 1.0]];
        let files = map(&passages, &vectors, &[]);
        assert_eq!(files[0].links, [("guide.txt".to_string(), "closest file".to_string())]);
        assert_eq!(files[1].links, [("cells.txt".to_string(), "closest file".to_string())]);
        assert!(files[2].links.is_empty());
        let words = files[0].about.split("Key words: ").nth(1).unwrap();
        assert!(words.contains("series") && words.contains("celsius") && words.contains("cells"), "{words}");
        assert!(!words.contains("120") && !words.contains("rows") && !words.contains("sheet"), "{words}");
    }

    #[test]
    fn a_link_brings_in_a_passage_the_ranking_left_out() {
        let passages = [
            ("roof.txt", "Panels on the school roof feed the inverter."),
            ("filler.txt", "Bread needs flour."),
            ("costs.txt", "Replacing an inverter costs 900 pounds."),
        ];
        let topics = [("Inverters".to_string(), vec!["roof.txt".to_string(), "costs.txt".to_string()])];
        let files = map(&passages, &[], &topics);
        assert_eq!(files[0].links, [("costs.txt".to_string(), "both cover Inverters".to_string())]);
        assert_eq!(follow(&files, &passages, &[0, 1, 2], 2, "what does the school inverter cost"), Some(2));
        assert_eq!(follow(&files, &passages, &[0, 2, 1], 2, "inverter"), None);
        let written = render_map(&files, &[], "today");
        assert!(written.contains("Linked to costs.txt: both cover Inverters"));
        assert_eq!(links_in(&written).into_iter().collect::<Vec<_>>(), [("costs.txt".into(), "roof.txt".into())]);
    }
}
