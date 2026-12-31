//! Cleaning, sectioning and fact-grounding helpers. Deterministic: no model calls.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::LazyLock;

use regex::Regex;

pub type Tokens = HashSet<String>;

const STOPWORDS: &str = "the a an and or but if then than to of in on for with by as is are was were be been being it its \
this that these those at from into over under about we you they he she i me my our your their them his her which who \
whom what when where why how can could should would will may might must do does did has have had not no so also such \
there here all any each more most other some very only own same both between through during before after above below \
up down out off again further once while because until against among per via within without s";

static STOP: LazyLock<HashSet<&'static str>> = LazyLock::new(|| STOPWORDS.split_whitespace().collect());

macro_rules! regex {
    ($name:ident, $pat:expr) => {
        static $name: LazyLock<Regex> = LazyLock::new(|| Regex::new($pat).unwrap());
    };
}

regex!(WORD, r"[A-Za-z0-9][A-Za-z0-9'\-]*");
regex!(NUMBER, r"\d+(?:[.,]\d+)*");
regex!(PAGE_NUMBER_LINE, r"(?i)^\s*(?:page\s*)?\d{1,4}(?:\s*(?:/|of)\s*\d{1,4})?\s*$");
regex!(NUMBERED_HEADING, r"(?i)^(?:\d+(?:\.\d+)*\.?|[IVXLC]+\.|chapter\s+\d+|section\s+\d+)\s+\S");
regex!(MD_HEADING, r"^#{1,6}\s+(.+)$");
regex!(LIST_NUMBER, r"^\(?\d+[.)]\s");
regex!(BLANK_LINES, r"\n\s*\n");
regex!(DIGITS, r"\d+");

#[derive(Clone, Debug, PartialEq)]
pub struct Page {
    pub num: i64,
    pub text: String,
}

impl Page {
    pub fn new(num: i64, text: impl Into<String>) -> Self {
        Page { num, text: text.into() }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Section {
    pub index: usize,
    pub heading: String,
    /// (page, paragraph)
    pub paragraphs: Vec<(i64, String)>,
}

impl Section {
    pub fn text(&self) -> String {
        self.paragraphs.iter().map(|p| p.1.as_str()).collect::<Vec<_>>().join("\n\n")
    }
    pub fn page_start(&self) -> i64 {
        self.paragraphs.iter().map(|p| p.0).min().unwrap_or(1)
    }
    pub fn page_end(&self) -> i64 {
        self.paragraphs.iter().map(|p| p.0).max().unwrap_or(1)
    }
    pub fn words(&self) -> usize {
        self.paragraphs.iter().map(|p| word_count(&p.1)).sum()
    }
}

pub fn word_count(text: &str) -> usize {
    text.split_whitespace().count()
}

// --- tokens and grounding ---------------------------------------------------

/// Tokens are ASCII (see WORD), so byte slicing below is safe.
fn stem(word: &str) -> String {
    let n = word.len();
    if n <= 4 || word.ends_with("ss") {
        word.to_string()
    } else if word.ends_with("ies") {
        format!("{}y", &word[..n - 3])
    } else if ["ses", "xes", "zes", "ches", "shes"].iter().any(|s| word.ends_with(s)) {
        word[..n - 2].to_string()
    } else if word.ends_with('s') {
        word[..n - 1].to_string()
    } else {
        word.to_string()
    }
}

pub fn tokenize(text: &str) -> Vec<String> {
    WORD.find_iter(text)
        .map(|m| m.as_str().to_ascii_lowercase())
        .filter(|w| w.len() > 1 && !STOP.contains(w.as_str()))
        .map(|w| stem(w.trim_matches(|c| c == '\'' || c == '-')))
        .collect()
}

pub fn content_tokens(text: &str) -> Tokens {
    tokenize(text).into_iter().collect()
}

fn head(token: &str) -> &str {
    &token[..token.len().min(5)]
}

/// Fraction of a claim's content words found in the source. Words of 5+ letters also match on
/// their first five letters, so "replacement" matches "replacing".
pub fn support_score(claim: &str, source: &Tokens) -> f64 {
    let tokens = content_tokens(claim);
    if tokens.is_empty() {
        return 0.0;
    }
    let prefixes: HashSet<&str> = source.iter().filter(|t| t.len() >= 5).map(|t| head(t)).collect();
    let hits = tokens.iter().filter(|t| source.contains(*t) || (t.len() >= 5 && prefixes.contains(head(t)))).count();
    hits as f64 / tokens.len() as f64
}

/// True when text mentions any content word of name (prefix-tolerant).
pub fn mentions(text: &str, name: &str) -> bool {
    let name_tokens: Vec<String> = content_tokens(name).into_iter().collect();
    !name_tokens.is_empty() && support_score(&name_tokens.join(" "), &content_tokens(text)) > 0.0
}

pub fn numbers(text: &str) -> HashSet<String> {
    NUMBER.find_iter(text).map(|m| m.as_str().to_string()).collect()
}

/// Every number in the claim must literally appear in the source (guards invented figures).
pub fn numbers_supported(claim: &str, source: &str) -> bool {
    let src: HashSet<String> = NUMBER.find_iter(source).map(|m| m.as_str().replace(',', "")).collect();
    NUMBER.find_iter(claim).all(|m| src.contains(&m.as_str().replace(',', "")))
}

/// Word-overlap similarity; words of 5+ letters compare on their first five letters.
pub fn jaccard(a: &str, b: &str) -> f64 {
    let cut = |t: &str| content_tokens(t).iter().map(|w| head(w).to_string()).collect::<Tokens>();
    let (ta, tb) = (cut(a), cut(b));
    if ta.is_empty() || tb.is_empty() {
        return 0.0;
    }
    ta.intersection(&tb).count() as f64 / ta.union(&tb).count() as f64
}

pub fn best_page(claim: &str, section: &Section) -> i64 {
    let tokens = content_tokens(claim);
    let mut by_page: BTreeMap<i64, Tokens> = BTreeMap::new();
    for (page, text) in &section.paragraphs {
        by_page.entry(*page).or_default().extend(content_tokens(text));
    }
    let (mut best, mut score) = (section.page_start(), -1i64);
    for (page, words) in by_page {
        let s = tokens.intersection(&words).count() as i64;
        if s > score {
            (best, score) = (page, s);
        }
    }
    best
}

/// Split after `ends` + whitespace when the next sentence starts like one.
/// (The `regex` crate has no lookaround.)
pub fn split_after<'a>(text: &'a str, ends: &[char], starts: &str) -> Vec<&'a str> {
    let mut out = Vec::new();
    let (mut start, mut prev) = (0, ' ');
    let mut chars = text.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        if c.is_whitespace() && ends.contains(&prev) {
            let mut next = i + c.len_utf8();
            while let Some(&(j, d)) = chars.peek() {
                if !d.is_whitespace() {
                    break;
                }
                next = j + d.len_utf8();
                chars.next();
            }
            if let Some(&(_, d)) = chars.peek() {
                if d.is_ascii_uppercase() || d.is_ascii_digit() || starts.contains(d) {
                    out.push(&text[start..i]);
                    start = next;
                }
            }
        }
        prev = c;
    }
    out.push(&text[start..]);
    out
}

pub fn split_sentences(text: &str) -> Vec<String> {
    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
    split_after(&flat, &['.', '!', '?'], "\"'([")
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

/// The 1-2 sentence window of a page that best supports the claim.
pub fn best_excerpt(claim: &str, page_text: &str) -> String {
    const MAX_WORDS: usize = 70;
    let sentences = split_sentences(page_text);
    if sentences.is_empty() {
        return String::new();
    }
    let claim = content_tokens(claim).into_iter().collect::<Vec<_>>().join(" ");
    let (mut best, mut score) = (0, -1.0);
    for (i, s) in sentences.iter().enumerate() {
        let v = support_score(&claim, &content_tokens(s));
        if v > score {
            (best, score) = (i, v);
        }
    }
    let mut window = sentences[best].clone();
    if best + 1 < sentences.len() && word_count(&window) < MAX_WORDS / 2 {
        window = format!("{window} {}", sentences[best + 1]);
    }
    let words: Vec<&str> = window.split_whitespace().collect();
    let cut = words.len().min(MAX_WORDS);
    format!("{}{}", words[..cut].join(" "), if words.len() > MAX_WORDS { "…" } else { "" })
}

// --- cleaning ----------------------------------------------------------------

fn normalize_newlines(text: &str) -> String {
    text.replace("\r\n", "\n").replace('\r', "\n")
}

/// Split plain text into numbered parts of about 3500 characters at blank lines.
pub fn split_into_parts(raw: &str) -> Vec<Page> {
    let raw = normalize_newlines(raw);
    let mut parts: Vec<Page> = Vec::new();
    let (mut buf, mut size): (Vec<&str>, usize) = (Vec::new(), 0);
    for block in BLANK_LINES.split(&raw).filter(|b| !b.trim().is_empty()) {
        let len = block.chars().count();
        if !buf.is_empty() && size + len > 3500 {
            parts.push(Page::new(parts.len() as i64 + 1, buf.join("\n\n")));
            buf.clear();
            size = 0;
        }
        buf.push(block);
        size += len;
    }
    if !buf.is_empty() {
        parts.push(Page::new(parts.len() as i64 + 1, buf.join("\n\n")));
    }
    if parts.is_empty() {
        parts.push(Page::new(1, ""));
    }
    parts
}

fn signature(line: &str) -> String {
    DIGITS.replace_all(&line.trim().to_lowercase(), "#").into_owned()
}

/// Remove repeated headers/footers and page numbers, fix hyphenation, re-flow lines into paragraphs.
pub fn clean_pages(pages: &[Page]) -> Vec<Page> {
    let split: Vec<Vec<String>> = pages
        .iter()
        .map(|p| normalize_newlines(&p.text).split('\n').map(|l| l.trim_end().to_string()).collect())
        .collect();

    let mut repeated: HashSet<String> = HashSet::new();
    if pages.len() >= 3 {
        let mut counts: HashMap<String, usize> = HashMap::new();
        for lines in &split {
            let full: Vec<&String> = lines.iter().filter(|l| !l.trim().is_empty()).collect();
            let depth = if full.len() >= 8 { 2 } else { 1 }.min(full.len());
            let edge: HashSet<String> = full[..depth]
                .iter()
                .chain(&full[full.len() - depth..])
                .filter(|l| l.trim().chars().count() < 90)
                .map(|l| signature(l))
                .collect();
            for s in edge {
                *counts.entry(s).or_default() += 1;
            }
        }
        let threshold = 2.max((pages.len() as f64 * 0.4) as usize);
        repeated = counts.into_iter().filter(|(_, c)| *c >= threshold).map(|(s, _)| s).collect();
    }

    pages
        .iter()
        .zip(split)
        .map(|(page, lines)| {
            let kept: Vec<String> = lines
                .into_iter()
                .filter(|l| !PAGE_NUMBER_LINE.is_match(l) && !repeated.contains(&signature(l)))
                .collect();
            Page::new(page.num, reflow(&kept))
        })
        .collect()
}

pub fn is_heading(line: &str) -> bool {
    let text = line.trim();
    let len = text.chars().count();
    if !(3..=90).contains(&len) {
        return false;
    }
    let words: Vec<&str> = text.split_whitespace().collect();
    let numbered = NUMBERED_HEADING.is_match(text);
    if words.len() > 12 || (text.ends_with(['.', ',', ';', ':', '!', '?']) && !numbered) {
        return false;
    }
    if text.ends_with(['.', ',', ';']) {
        return false;
    }
    if numbered {
        return true;
    }
    let letters = text.chars().filter(|c| c.is_alphabetic()).count();
    let upper = text.chars().filter(|c| c.is_uppercase()).count();
    if letters > 3 && upper as f64 / letters as f64 > 0.8 {
        return true;
    }
    let capitalised = words
        .iter()
        .filter(|w| w.chars().next().is_some_and(|c| c.is_uppercase() || !c.is_alphabetic()))
        .count();
    words.len() <= 8 && capitalised as f64 / words.len() as f64 >= 0.75 && !text.ends_with(':')
}

/// Join hard-wrapped lines into paragraphs; keep headings on their own line.
fn reflow(lines: &[String]) -> String {
    let mut lengths: Vec<usize> = lines.iter().map(|l| l.trim().chars().count()).filter(|n| *n > 0).collect();
    lengths.sort_unstable();
    let typical = lengths.get(lengths.len() / 2).copied().unwrap_or(80) as f64;

    let mut paragraphs: Vec<String> = Vec::new();
    let mut current: Vec<String> = Vec::new();
    fn flush(current: &mut Vec<String>, paragraphs: &mut Vec<String>) {
        if !current.is_empty() {
            paragraphs.push(current.join(" ").trim().to_string());
            current.clear();
        }
    }
    for raw in lines {
        let line = raw.trim();
        if line.is_empty() {
            flush(&mut current, &mut paragraphs);
            continue;
        }
        if let Some(c) = MD_HEADING.captures(line) {
            flush(&mut current, &mut paragraphs);
            paragraphs.push(c[1].trim().to_string());
            continue;
        }
        if is_heading(line) && current.last().is_none_or(|p| p.ends_with(['.', ':', '!', '?'])) {
            flush(&mut current, &mut paragraphs);
            paragraphs.push(line.to_string());
            continue;
        }
        let starts_lower = line.starts_with(|c: char| c.is_lowercase());
        let starts_upper = line.starts_with(|c: char| c.is_uppercase());
        if let Some(prev) = current.last_mut() {
            if prev.ends_with('-') && starts_lower {
                prev.pop();
                prev.push_str(line);
                continue;
            }
            let short = (prev.chars().count() as f64) < typical * 0.7;
            if prev.ends_with(['.', '!', '?', ':']) && short && starts_upper {
                flush(&mut current, &mut paragraphs);
            }
        }
        if ["•", "- ", "* ", "–"].iter().any(|p| line.starts_with(p)) || LIST_NUMBER.is_match(line) {
            flush(&mut current, &mut paragraphs);
        }
        current.push(line.to_string());
    }
    flush(&mut current, &mut paragraphs);
    paragraphs.retain(|p| !p.is_empty());
    paragraphs.join("\n\n")
}

// --- sections ----------------------------------------------------------------

fn close(sections: &mut Vec<Section>, current: &mut Section) {
    let mut done = std::mem::take(current);
    if !done.paragraphs.is_empty() {
        if done.heading.is_empty() {
            let words: Vec<&str> = done.paragraphs[0].1.split_whitespace().collect();
            done.heading = words[..words.len().min(8)].join(" ") + if words.len() > 8 { "…" } else { "" };
        }
        done.index = sections.len();
        sections.push(done);
    }
}

/// Group paragraphs into sections of roughly target_words, breaking at headings when possible.
pub fn build_sections(pages: &[Page], target_words: usize, max_words: usize) -> Vec<Section> {
    let mut sections = Vec::new();
    let mut current = Section::default();
    for page in pages {
        for para in page.text.split("\n\n").map(str::trim).filter(|p| !p.is_empty()) {
            let words = word_count(para);
            if is_heading(para) && words <= 12 {
                if current.words() as f64 >= target_words as f64 * 0.45 {
                    close(&mut sections, &mut current);
                }
                if current.paragraphs.is_empty() {
                    current.heading = para.to_string();
                    continue;
                }
            }
            if current.words() + words > max_words && !current.paragraphs.is_empty() {
                close(&mut sections, &mut current);
            }
            if words > max_words {
                for piece in split_long(para, target_words) {
                    if current.words() + word_count(&piece) > max_words && !current.paragraphs.is_empty() {
                        close(&mut sections, &mut current);
                    }
                    current.paragraphs.push((page.num, piece));
                }
                continue;
            }
            current.paragraphs.push((page.num, para.to_string()));
            if current.words() >= target_words {
                close(&mut sections, &mut current);
            }
        }
    }
    close(&mut sections, &mut current);
    sections
}

fn split_long(paragraph: &str, target_words: usize) -> Vec<String> {
    let mut out = Vec::new();
    let (mut buf, mut count): (Vec<String>, usize) = (Vec::new(), 0);
    for sentence in split_sentences(paragraph) {
        let n = word_count(&sentence);
        if !buf.is_empty() && count + n > target_words {
            out.push(buf.join(" "));
            buf.clear();
            count = 0;
        }
        buf.push(sentence);
        count += n;
    }
    if !buf.is_empty() {
        out.push(buf.join(" "));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn removes_repeated_headers_and_page_numbers() {
        let pages: Vec<Page> =
            (1..6).map(|i| Page::new(i, format!("ACME Report 2024\nBody text number {i} continues here.\n{i}"))).collect();
        for p in clean_pages(&pages) {
            assert!(!p.text.contains("ACME Report"));
            assert!(p.text.contains("Body text"));
            assert!(!p.text.lines().any(|l| l.parse::<u32>().is_ok()));
        }
    }

    #[test]
    fn joins_wrapped_lines_and_hyphenation() {
        let page = Page::new(1, "This sentence was wrapped across\nseveral lines by the PDF and has a hyph-\nenated word.");
        let text = &clean_pages(&[page])[0].text;
        assert!(text.contains("across several lines"));
        assert!(text.contains("hyphenated"));
    }

    #[test]
    fn sections_break_at_headings_and_track_pages() {
        let pages = [
            Page::new(1, format!("Intro Heading\n\n{}", "word ".repeat(300))),
            Page::new(2, format!("Second Heading\n\n{}", "other ".repeat(300))),
        ];
        let s = build_sections(&pages, 250, 400);
        assert!(s.len() >= 2);
        assert_eq!(s[0].page_start(), 1);
        assert_eq!(s.last().unwrap().page_end(), 2);
    }

    #[test]
    fn grounding_rejects_invented_facts_and_numbers() {
        let src = "Solar panels have an efficiency of about 20 percent.";
        let t = content_tokens(src);
        assert!(support_score("Solar panels have an efficiency of 20 percent.", &t) >= 0.6);
        assert!(support_score("Wind turbines spin in strong coastal storms.", &t) < 0.6);
        assert!(numbers_supported("efficiency of 20 percent", src));
        assert!(!numbers_supported("efficiency of 45 percent", src));
    }

    #[test]
    fn prefix_matching_tolerates_word_forms() {
        let t = content_tokens("inverters need replacing after 10 years");
        assert_eq!(support_score("Inverters need replacement after 10 years", &t), 1.0);
    }

    #[test]
    fn markdown_headings_become_section_headings() {
        let pages = clean_pages(&[Page::new(
            1,
            "# Heat pump notes\n\n## How heat pumps work\n\nA heat pump moves heat instead of burning fuel.",
        )]);
        assert!(!build_sections(&pages, 50, 100)[0].text().contains('#'));
    }

    #[test]
    fn splits_sentences_without_lookaround() {
        assert_eq!(split_sentences("One is here. Two? three.  4 more!"), vec!["One is here.", "Two? three.", "4 more!"]);
    }
}
