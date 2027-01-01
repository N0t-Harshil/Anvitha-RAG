//! Pure rules: title and fact clean-up, search scoring, and the checks run on every answer.

use std::collections::HashMap;
use std::sync::LazyLock;

use regex::{Captures, Regex};

use crate::text::{self, content_tokens, jaccard, mentions, support_score, Tokens};
use crate::vault::Fact;

pub const NOT_IN_VAULT: &str = "Your vault doesn't cover this yet.";

macro_rules! regex {
    ($name:ident, $pat:expr) => {
        static $name: LazyLock<Regex> = LazyLock::new(|| Regex::new($pat).unwrap());
    };
}
regex!(TITLE_JUNK, r#"[\[\]#*_`"|]"#);
regex!(CITE, r"\[(\d+)\]");
regex!(CITE_SPACED, r"\s*\[\d+\]");
regex!(CITE_AFTER_STOP, r"([.!?])[ \t]*((?:\[\d+(?:\s*,\s*\d+)*\])+)");
regex!(CITE_LIST, r"\[(\d+(?:\s*,\s*\d+)+)\]");
regex!(TRAILING_SPACE, r"[ \t]+\n");
regex!(BLANK_RUN, r"\n{3,}");
regex!(LIST_PREFIX, r"^(\s*(?:[-*•]|\d+[.)])\s+)?(.*)$");
regex!(FACT_LINE, r"^- (.*?)\s*((?:\[\d+\])+)\s*$");
regex!(FOLLOW_UP, r"(?i)\b(it|its|they|them|their|this|that|these|those|he|she|him|her|there|above|more|else|also|same|previous|earlier)\b");
regex!(CLAUSE_SPLIT, r"(?i)(,\s+|;\s+)|(\s+)(?:due to|because|which|while|so that|to ensure|meaning|thereby|as a result|in order to)\b");

const GENERIC_TITLES: [&str; 27] = [
    "introduction", "conclusion", "summary", "overview", "abstract", "references", "document", "section",
    "table of contents", "contents", "appendix", "background", "discussion", "result", "results", "method",
    "methods", "text", "chapter", "page", "the document", "this document", "acknowledgement", "acknowledgements",
    "bibliography", "authors", "keywords",
];

const DOC_WORDS: [&str; 15] = [
    "notes", "note", "guide", "brief", "report", "overview", "summary", "document", "handbook", "manual",
    "introduction", "basics", "primer", "paper", "draft",
];

pub fn is_generic_title(title: &str) -> bool {
    GENERIC_TITLES.contains(&title.to_lowercase().as_str())
}

/// Turn a document-style title into a topic title by dropping words like "notes" or "guide".
pub fn strip_doc_words(title: &str) -> String {
    title
        .split_whitespace()
        .filter(|w| {
            let w = w.to_lowercase();
            w != "final" && !DOC_WORDS.contains(&w.as_str())
        })
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn clean_title(raw: &str) -> String {
    let text = TITLE_JUNK.replace_all(raw, "");
    let text = text.trim_matches([' ', '.', ':', '-', '–']).split_whitespace().collect::<Vec<_>>().join(" ");
    let words: Vec<&str> = text.split(' ').collect();
    if text.is_empty() || text.chars().count() > 70 || words.len() > 8 {
        return String::new();
    }
    let all_lower = text.chars().any(char::is_alphabetic) && !text.chars().any(char::is_uppercase);
    if !all_lower {
        return text;
    }
    words
        .iter()
        .enumerate()
        .map(|(i, w)| if w.chars().count() > 3 || i == 0 { capitalise(w) } else { w.to_string() })
        .collect::<Vec<_>>()
        .join(" ")
}

fn capitalise(word: &str) -> String {
    let mut chars = word.chars();
    chars.next().map(|c| c.to_uppercase().chain(chars).collect()).unwrap_or_default()
}

pub fn clean_sentence(raw: &str) -> String {
    let text = raw.replace("[[", "").replace("]]", "");
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut text = text.trim_matches([' ', '-', '•', '*']).to_string();
    if text.is_empty() {
        return text;
    }
    if !text.ends_with(['.', '!', '?']) {
        text.push('.');
    }
    capitalise(&text)
}

/// Two facts say the same thing: high word overlap, or the same numbers with moderate overlap.
pub fn same_fact(a: &str, b: &str) -> bool {
    let j = jaccard(a, b);
    if j >= 0.7 {
        return true;
    }
    let na = text::numbers(a);
    !na.is_empty() && na == text::numbers(b) && j >= 0.3
}

pub struct Extracted {
    pub title: String,
    pub aliases: Vec<String>,
    pub summary: String,
    pub facts: Vec<Fact>,
    pub section: usize,
}

/// Small models often list a section's facts under the wrong topic. A fact that names none of its
/// topic's words, but does name another topic from the same section, is moved there.
pub fn reassign_facts(mut topics: Vec<Extracted>) -> Vec<Extracted> {
    if topics.len() < 2 {
        return topics;
    }
    let names: Vec<Vec<String>> =
        topics.iter().map(|t| std::iter::once(t.title.clone()).chain(t.aliases.clone()).collect()).collect();
    let names_it = |fact: &str, i: usize| names[i].iter().any(|n| mentions(fact, n));
    for i in 0..topics.len() {
        let mut keep = vec![];
        for fact in std::mem::take(&mut topics[i].facts) {
            if names_it(&fact.text, i) {
                keep.push(fact);
                continue;
            }
            match (0..topics.len()).find(|&j| j != i && names_it(&fact.text, j)) {
                Some(j) => {
                    if topics[j].facts.iter().all(|f| jaccard(&fact.text, &f.text) < 0.8) {
                        topics[j].facts.push(fact);
                    }
                }
                None => keep.push(fact),
            }
        }
        topics[i].facts = keep;
    }
    topics.retain(|t| !t.facts.is_empty());
    topics
}

/// A question that refers back to the previous turn ("how long do they last?").
pub fn is_follow_up(question: &str) -> bool {
    if !FOLLOW_UP.is_match(question) {
        return false;
    }
    let mut own = content_tokens(&FOLLOW_UP.replace_all(question, " "));
    for w in ["tell", "explain", "describe"] {
        own.remove(w);
    }
    own.len() <= 2
}

/// BM25 (Okapi) scores of each document for the query, matching the `rank_bm25` defaults.
pub fn bm25(corpus: &[Vec<String>], query: &[String]) -> Vec<f64> {
    const K1: f64 = 1.5;
    const B: f64 = 0.75;
    let n = corpus.len() as f64;
    let freqs: Vec<HashMap<&str, f64>> = corpus
        .iter()
        .map(|d| {
            let mut m = HashMap::new();
            d.iter().for_each(|w| *m.entry(w.as_str()).or_insert(0.0) += 1.0);
            m
        })
        .collect();
    let mut df: HashMap<&str, f64> = HashMap::new();
    freqs.iter().for_each(|m| m.keys().for_each(|w| *df.entry(w).or_insert(0.0) += 1.0));
    let mut idf: HashMap<&str, f64> = df.iter().map(|(w, c)| (*w, (n - c + 0.5).ln() - (c + 0.5).ln())).collect();
    let floor = 0.25 * idf.values().sum::<f64>() / idf.len().max(1) as f64;
    idf.values_mut().filter(|v| **v < 0.0).for_each(|v| *v = floor);
    let avg = corpus.iter().map(Vec::len).sum::<usize>() as f64 / n.max(1.0);
    corpus
        .iter()
        .zip(&freqs)
        .map(|(doc, f)| {
            query
                .iter()
                .map(|q| {
                    let tf = f.get(q.as_str()).copied().unwrap_or(0.0);
                    let norm = K1 * (1.0 - B + B * doc.len() as f64 / avg.max(1.0));
                    idf.get(q.as_str()).copied().unwrap_or(0.0) * tf * (K1 + 1.0) / (tf + norm)
                })
                .sum()
        })
        .collect()
}

pub fn strip_citations(text: &str) -> String {
    CITE_SPACED.replace_all(text, "").into_owned()
}

regex!(PREAMBLE, r"(?i)^(based on|according to) [^,\n]{0,90}\b(context|documents?|text|vault|sources?|excerpts?)\b[^,\n]{0,30}, *");
regex!(ASIDE, r"(?i)\((from|see|as (stated|shown|listed|noted)|according|source)\b[^)]*\)");
regex!(FILLER, r"(?i)\b(approximately|roughly|about|typically|usually|generally|requires?|section|context|according|based|source|file|provided|mentioned|stated|specifically|also)\b");
regex!(DEPENDENT, r"(?i)^[\s,;]*(due to|because|which|so that|to ensure|meaning|thereby|as a result|in order to)\b");
regex!(LEAD_JOIN, r"(?i)^(and|but|while|whereas|whilst|however,?|also,?)\s+");
regex!(
    REFUSAL,
    r"(?i)\bnot in (the |these |this |your )?(provided )?(documents?|context|text|vault|sources?)\b|\bnot (mentioned|provided|specified|stated|included|available|covered|found)\b|\b(context|documents?|text|vault)\b[^.]{0,60}\b(does not|doesn't|do not|don't)\b|\bno (information|mention|data)\b|\bcannot (be )?(answer|determin|find|tell)"
);

/// True when the model says the passages do not answer the question.
pub fn is_refusal(reply: &str) -> bool {
    REFUSAL.is_match(reply)
}

pub fn cited_numbers(answer: &str, sources: usize) -> Vec<usize> {
    let mut out: Vec<usize> =
        CITE.captures_iter(answer).filter_map(|c| c[1].parse().ok()).filter(|n| *n >= 1 && *n <= sources).collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// Remove citation numbers that point to no source, and keep each citation inside its sentence.
pub fn tidy_answer(text: &str, sources: usize) -> String {
    let valid = |n: &str| n.trim().parse::<usize>().is_ok_and(|n| n >= 1 && n <= sources);
    let text = CITE_AFTER_STOP.replace_all(text, " ${2}${1}");
    let text = CITE.replace_all(&text, |c: &Captures| if valid(&c[1]) { c[0].to_string() } else { String::new() });
    let text = CITE_LIST.replace_all(&text, |c: &Captures| {
        c[1].split(',').filter(|n| valid(n)).map(|n| format!("[{}]", n.trim())).collect::<String>()
    });
    TRAILING_SPACE.replace_all(&text, "\n").trim().to_string()
}

fn sentences(line: &str, ends: &[char]) -> Vec<String> {
    text::split_after(line, ends, "\"'(*").into_iter().map(str::to_string).collect()
}

struct Context<'a> {
    text: &'a str,
    tokens: Tokens,
    /// Token sets of each fact, summary and excerpt line.
    units: Vec<Tokens>,
}

impl Context<'_> {
    fn ok(&self, claim: &str) -> bool {
        // Naming the source, or hedging, adds no fact: such words must not count against a true claim.
        let claim = ASIDE.replace_all(claim, "");
        let claim = FILLER.replace_all(&claim, " ");
        let claim = claim.as_ref();
        if support_score(claim, &self.tokens) < 0.5 || !text::numbers_supported(claim, self.text) {
            return false;
        }
        // Much of the claim must come from one fact or excerpt, not from words scattered across notes.
        self.units.iter().map(|u| support_score(claim, u)).fold(0.0, f64::max) >= 0.4
    }

    /// Keep the supported clauses of a sentence. Returns (kept sentence, text cut).
    fn ground_sentence(&self, sentence: &str) -> (Option<String>, String) {
        let cites: String = CITE.find_iter(sentence).map(|m| m.as_str()).collect();
        let stripped = strip_citations(sentence);
        let plain = stripped.trim().trim_end_matches(['.', '!', '?']).trim();
        let end = sentence.trim_end().chars().last().filter(|c| ['.', '!', '?'].contains(c)).unwrap_or('.');

        // Alternating text and separators, like Python's capturing split.
        let mut pieces: Vec<(&str, bool)> = vec![];
        let mut last = 0;
        for c in CLAUSE_SPLIT.captures_iter(plain) {
            let sep = c.get(1).or_else(|| c.get(2)).unwrap();
            pieces.push((&plain[last..sep.start()], false));
            pieces.push((sep.as_str(), true));
            last = sep.end();
        }
        pieces.push((&plain[last..], false));

        let mut clauses: Vec<String> = vec![];
        let mut buf = String::new();
        for (piece, is_sep) in pieces {
            buf.push_str(piece);
            if !is_sep && content_tokens(&buf).len() >= 3 {
                clauses.push(std::mem::take(&mut buf));
            }
        }
        if !buf.is_empty() {
            match clauses.last_mut() {
                Some(c) => c.push_str(&buf),
                None => clauses.push(buf),
            }
        }

        // A supported sentence stays whole, unless it hangs an unsupported reason on the end.
        if self.ok(plain) && clauses.iter().all(|c| !DEPENDENT.is_match(c) || self.ok(c)) {
            return (Some(sentence.to_string()), String::new());
        }
        // Each clause stands on its own evidence, so one bad part does not take the others with it.
        // A "because ..." or "which ..." clause leans on the one before and goes when that one goes.
        let (mut kept, mut cut, mut previous) = (String::new(), vec![], false);
        for clause in clauses {
            previous = self.ok(&clause) && (previous || !DEPENDENT.is_match(&clause));
            if previous {
                kept.push_str(&clause);
            } else {
                cut.push(clause.trim_matches([' ', ',', ';']).to_string());
            }
        }
        let mut kept = LEAD_JOIN.replace(kept.trim_matches([' ', ',', ';']), "").into_owned();
        if content_tokens(&kept).len() < 3 {
            return (None, plain.to_string());
        }
        if let Some(first) = kept.chars().next().filter(|c| c.is_lowercase()) {
            kept.replace_range(..first.len_utf8(), &first.to_uppercase().to_string());
        }
        let cites = if cites.is_empty() { cites } else { format!(" {cites}") };
        (Some(format!("{kept}{cites}{end}")), cut.join("; "))
    }
}

/// What a claim may draw on: each line, and neighbouring lines of one source together, so that a heading and
/// its rows, or a sentence and the one it continues, count as one piece of evidence.
fn evidence(context: &str) -> Vec<Tokens> {
    let lines: Vec<(Option<&str>, Tokens)> = context
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| (CITE.find(l).map(|c| c.as_str()), content_tokens(&strip_citations(l))))
        .filter(|(_, tokens)| !tokens.is_empty())
        .collect();
    let mut units: Vec<Tokens> = lines.iter().map(|l| l.1.clone()).collect();
    for size in [2, 3] {
        for window in lines.windows(size) {
            if window[0].0.is_some() && window.iter().all(|l| l.0 == window[0].0) {
                units.push(window.iter().flat_map(|l| l.1.iter().cloned()).collect());
            }
        }
    }
    units
}

fn substantial(line: &str) -> bool {
    content_tokens(&strip_citations(line)).len() >= 3
}

/// Drop answer sentences whose content words or numbers are not in the vault context.
/// Small models add outside knowledge even when told not to; this runs in code.
pub fn ground_answer(answer: &str, context: &str) -> (String, Vec<String>) {
    if answer.trim().starts_with(NOT_IN_VAULT) {
        return (NOT_IN_VAULT.into(), vec![]);
    }
    // "Based on the context provided, ..." is not a claim, and its words would count against the sentence.
    let mut answer = PREAMBLE.replace(answer.trim(), "").into_owned();
    if let Some(first) = answer.chars().next().filter(|c| c.is_lowercase()) {
        answer.replace_range(..first.len_utf8(), &first.to_uppercase().to_string());
    }
    let answer = answer.as_str();
    let ctx = Context {
        text: context,
        tokens: content_tokens(context),
        units: evidence(context),
    };
    // A bare "Silicon." or "45600 kWh" has too few words to score: keep it only if one line of a passage has those words.
    let short = strip_citations(answer).trim().trim_end_matches('.').trim().to_string();
    if !short.is_empty() && !short.contains('\n') && content_tokens(&short).len() < 3 {
        return match quoted_in(&short, context) {
            Some(cite) => (format!("{short} {cite}."), vec![]),
            None => (NOT_IN_VAULT.into(), vec![short]),
        };
    }
    let mut removed: Vec<String> = vec![];
    let mut out: Vec<String> = vec![];
    for line in answer.lines() {
        if line.trim().is_empty() {
            out.push(String::new());
            continue;
        }
        let m = LIST_PREFIX.captures(line);
        let prefix = m.as_ref().and_then(|m| m.get(1)).map_or("", |p| p.as_str());
        let body = m.as_ref().and_then(|m| m.get(2)).map_or(line, |b| b.as_str());
        let mut kept: Vec<String> = vec![];
        for sentence in sentences(body, &['.', '!', '?', ']']) {
            let plain = strip_citations(&sentence).trim().to_string();
            let lead = plain.trim_end_matches(':');
            if content_tokens(&plain).len() < 3 || ["following", "include", "includes"].iter().any(|w| lead.ends_with(w)) {
                kept.push(sentence);
                continue;
            }
            match ctx.ground_sentence(&sentence) {
                (Some(grounded), cut) => {
                    kept.push(grounded);
                    if !cut.is_empty() {
                        removed.push(cut);
                    }
                }
                (None, _) => removed.push(plain),
            }
        }
        if !kept.is_empty() && (kept.iter().any(|s| substantial(s)) || removed.is_empty()) {
            out.push(format!("{prefix}{}", kept.join(" ")));
        }
    }
    let joined = out.join("\n");
    let text = BLANK_RUN.replace_all(&joined, "\n\n").trim().to_string();
    if !text.lines().any(substantial) {
        return (NOT_IN_VAULT.into(), removed);
    }
    (add_missing_citations(&text, context), removed)
}

/// The citation of the first line holding every one of these words ("16 kW" matches "Capacity kW: 16").
fn quoted_in(words: &str, context: &str) -> Option<String> {
    // Word by word, so that "3" finds "three".
    const NUMBERS: [&str; 10] = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];
    let norm = |t: &str| -> Vec<String> {
        t.replace(',', "")
            .to_lowercase()
            .split(|c: char| !c.is_alphanumeric() && c != '.')
            .map(|w| w.trim_matches('.'))
            .filter(|w| !w.is_empty())
            .map(|w| NUMBERS.iter().position(|n| *n == w).map_or_else(|| w.to_string(), |i| (i + 1).to_string()))
            .collect()
    };
    let wanted = norm(words);
    if wanted.is_empty() {
        return None;
    }
    let line = context.lines().find(|l| {
        let have = norm(&strip_citations(l));
        wanted.iter().all(|w| have.contains(w))
    })?;
    CITE.find(line).map(|c| c.as_str().to_string())
}

/// Attach [n] to factual sentences the model left uncited, from the vault fact they match best.
fn add_missing_citations(answer: &str, context: &str) -> String {
    let facts: Vec<(Tokens, String)> = context
        .lines()
        .filter_map(|l| FACT_LINE.captures(l))
        .filter_map(|m| Some((content_tokens(&m[1]), CITE.find(&m[2])?.as_str().to_string())))
        .collect();
    if facts.is_empty() {
        return answer.to_string();
    }
    let fix = |sentence: String| -> String {
        let tokens = content_tokens(&sentence);
        if CITE.is_match(&sentence) || tokens.len() < 3 {
            return sentence;
        }
        let (mut best, mut cite) = (0.0, "");
        for (words, c) in &facts {
            let score = tokens.intersection(words).count() as f64 / tokens.len() as f64;
            if score > best {
                (best, cite) = (score, c);
            }
        }
        if best < 0.5 {
            return sentence;
        }
        let s = sentence.trim_end();
        match s.chars().last().filter(|c| ['.', '!', '?'].contains(c)) {
            Some(end) => format!("{} {cite}{end}", &s[..s.len() - 1]),
            None => format!("{s} {cite}"),
        }
    };
    answer
        .lines()
        .map(|line| sentences(line, &['.', '!', '?']).into_iter().map(&fix).collect::<Vec<_>>().join(" "))
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grounding_removes_unsupported_sentences() {
        let ctx = "## Net Metering\n- Net metering lets households with solar panels send surplus electricity to the grid and receive a credit on their bill. [1]";
        let answer = "Net metering lets households send surplus solar electricity to the grid for a bill credit [1]. \
                      It was invented in Paris in 1979 by the national utility company.";
        let (text, removed) = ground_answer(answer, ctx);
        assert!(text.contains("surplus") && !text.contains("Paris"));
        assert!(removed[0].contains("Paris"));
        assert_eq!(ground_answer("Paris is the capital and largest city of France [1].", ctx).0, NOT_IN_VAULT);
    }

    #[test]
    fn grounding_trims_unsupported_clause_but_keeps_fact() {
        let ctx = "## Inverters\n- Inverters usually need replacing after 10 to 15 years. [1]";
        let (text, removed) = ground_answer(
            "Inverters typically require replacement after 10 to 15 years due to aging and degradation of internal components.",
            ctx,
        );
        assert!(text.starts_with("Inverters typically require replacement after 10 to 15 years"), "{text}");
        assert!(!text.contains("aging") && text.contains("[1]"));
        assert!(removed.iter().any(|r| r.contains("aging")));
    }

    #[test]
    fn same_fact_merges_paraphrases_with_same_numbers() {
        let unit = "A typical unit stores between 10 and 15 kilowatt-hours.";
        assert!(same_fact("A typical home battery stores between 10 and 15 kilowatt-hours of energy.", unit));
        assert!(same_fact("Home batteries typically store between 10 and 15 kilowatt-hours of energy.", unit));
        assert!(!same_fact("Panels last 25 years.", "Inverters last 10 to 15 years."));
    }

    #[test]
    fn citation_after_full_stop_stays_with_its_sentence() {
        assert_eq!(
            tidy_answer("Turbines stop at 25 m/s. [1] Modern ones start at 3 m/s. [2]", 2),
            "Turbines stop at 25 m/s [1]. Modern ones start at 3 m/s [2]."
        );
        assert_eq!(tidy_answer("A [1, 9] b [7].", 2), "A [1] b .");
    }

    #[test]
    fn follow_up_detection() {
        assert!(is_follow_up("How efficient are they?"));
        assert!(is_follow_up("How long do they last?"));
        assert!(!is_follow_up("What is net metering and why does it help?"));
        assert!(!is_follow_up("How much energy does a home battery store?"));
    }

    #[test]
    fn document_named_topic_is_renamed_not_dropped() {
        assert_eq!(strip_doc_words("Heat Pump Notes"), "Heat Pump");
        assert_eq!(strip_doc_words("Notes"), "");
        assert_eq!(clean_title("**net metering**"), "Net Metering");
    }

    #[test]
    fn misfiled_fact_moves_to_the_topic_it_names() {
        let topic = |title: &str, facts: &[&str]| Extracted {
            title: title.into(),
            aliases: vec![],
            summary: "s".into(),
            facts: facts.iter().map(|f| Fact::new(*f, vec![])).collect(),
            section: 0,
        };
        let out = reassign_facts(vec![
            topic("Net Metering", &["Net metering gives a bill credit.", "Subsidies cut solar costs by 80 percent."]),
            topic("Solar Subsidies", &["Subsidies lower upfront cost."]),
        ]);
        assert_eq!(out[0].facts.len(), 1);
        assert!(out[1].facts.iter().any(|f| f.text == "Subsidies cut solar costs by 80 percent."));
    }

    #[test]
    fn a_very_short_answer_is_kept_only_when_a_passage_says_it() {
        let ctx = "- Cells are built from silicon. [1]\n- Annual output kWh: 45,600. [2]";
        assert_eq!(ground_answer("Silicon.", ctx).0, "Silicon [1].");
        assert_eq!(ground_answer("45600 kWh", ctx).0, "45600 kWh [2].");
        assert_eq!(ground_answer("Copper.", ctx).0, NOT_IN_VAULT);
        assert_eq!(ground_answer("3", "- Turbines have three blades. [1]").0, "3 [1].");
        let said = ground_answer("Based on the context provided, cells are built from silicon [1].", ctx).0;
        assert_eq!(said, "Cells are built from silicon [1].");
    }

    #[test]
    fn one_unsupported_part_does_not_take_supported_parts_with_it() {
        let ctx = "- Running costs. [1]\n- Model; Annual electricity. [1]\n- Large home unit; 4800 kWh. [1]\n\
                   - Site: North school; Annual output kWh: 45600. [2]";
        // Two files in one sentence, a source aside, and a heading on a different line from its value.
        let said = "The North school has an annual output of 45,600 kWh, while the large home unit requires \
                    approximately 4,800 kWh of electricity (from the \"Running costs\" section).";
        let (kept, removed) = ground_answer(said, ctx);
        assert!(kept.contains("45,600") && kept.contains("4,800"), "{kept} | {removed:?}");
        // The invented part goes, the true part after it stays, and invented numbers never pass.
        let said = "Penguins paint the turbines every spring, while the large home unit uses 4800 kWh of \
                    electricity, and costs 900 dollars.";
        let (kept, removed) = ground_answer(said, ctx);
        assert!(kept.contains("4800") && !kept.contains("Penguins") && !kept.contains("900"), "{kept} | {removed:?}");
    }

    #[test]
    fn bm25_ranks_the_matching_document_first() {
        let doc = |s: &str| crate::text::tokenize(s);
        let corpus = [doc("solar panel roof"), doc("wind turbine blade"), doc("battery storage cell")];
        let scores = bm25(&corpus, &doc("wind turbines"));
        assert!(scores[1] > 0.0 && scores[0] == 0.0 && scores[2] == 0.0);
    }
}
