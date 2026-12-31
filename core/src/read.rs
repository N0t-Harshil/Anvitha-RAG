//! Turn a file into numbered pages (PDF pages, slides, or parts) of clean paragraphs.
//! Uploads are untrusted: sizes are capped, XML entities are not expanded, nothing is executed.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, OnceLock};

use anyhow::{anyhow, bail, Result};
use calamine::{open_workbook_auto, Data, Reader as _};
use pdfium_render::prelude::*;
use quick_xml::events::{BytesStart, Event};
use quick_xml::XmlVersion;
use regex::Regex;

use crate::text::{clean_pages, split_into_parts, Page};

pub const SUPPORTED: [&str; 11] =
    ["pdf", "txt", "md", "markdown", "docx", "xlsx", "xls", "ods", "csv", "pptx", "tex"];
const MAX_FILE: u64 = 200 * 1024 * 1024;
const MAX_ENTRY: u64 = 50 * 1024 * 1024;
const MAX_UNZIPPED: u64 = 200 * 1024 * 1024;
const PART_CHARS: usize = 3500;

pub struct Document {
    /// pdf | text | word | sheet | slides | tex
    pub kind: &'static str,
    pub pages: Vec<Page>,
}

fn extension(name: &str) -> String {
    Path::new(name).extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default()
}

pub fn check_supported(name: &str) -> Result<()> {
    let ext = extension(name);
    if !SUPPORTED.contains(&ext.as_str()) {
        bail!("Unsupported file type '.{ext}'. Supported: PDF, DOCX, XLSX, XLS, ODS, CSV, PPTX, TEX, TXT, MD.");
    }
    Ok(())
}

pub fn check_size(path: &Path) -> Result<()> {
    if fs::metadata(path)?.len() > MAX_FILE {
        bail!("That file is over 200 MB.");
    }
    Ok(())
}

pub fn document(path: &Path) -> Result<Document> {
    let name = path.to_string_lossy();
    check_supported(&name)?;
    check_size(path)?;
    let (kind, pages) = match extension(&name).as_str() {
        "pdf" => ("pdf", drop_references(clean_pages(&pdf(path)?))),
        "docx" => ("word", parts(&docx(path)?)),
        "xlsx" | "xls" | "ods" => ("sheet", sheets(path)?),
        "csv" => ("sheet", csv_pages(path)?),
        "pptx" => ("slides", pptx(path)?),
        "tex" => ("tex", parts(&latex(&text_of(path)?))),
        _ => ("text", clean_pages(&split_into_parts(&text_of(path)?))),
    };
    Ok(Document { kind, pages })
}

fn text_of(path: &Path) -> Result<String> {
    Ok(String::from_utf8_lossy(&fs::read(path)?).trim_start_matches('\u{feff}').to_string())
}

/// Group already-clean paragraphs into numbered parts.
fn parts(paragraphs: &[String]) -> Vec<Page> {
    split_into_parts(&paragraphs.join("\n\n"))
}

/// Leave out a paper's reference list: it is other people's titles, not this document's facts.
fn drop_references(mut pages: Vec<Page>) -> Vec<Page> {
    let half = pages.len() / 2;
    let mut skipping = false;
    for page in pages.iter_mut().skip(half) {
        let kept: Vec<&str> = page
            .text
            .split("\n\n")
            .filter(|p| {
                let head = p.trim_start_matches(|c: char| c.is_ascii_digit() || c == '.' || c == ' ').to_lowercase();
                if head == "references" || head == "bibliography" {
                    skipping = true;
                } else if head.starts_with("appendix") {
                    skipping = false;
                }
                !skipping
            })
            .collect();
        page.text = kept.join("\n\n");
    }
    pages
}

// --- PDF ---------------------------------------------------------------------

static PDFIUM: OnceLock<std::result::Result<Pdfium, String>> = OnceLock::new();

fn pdfium_dirs() -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = std::env::var_os("ANVITHA_PDFIUM").map(PathBuf::from).into_iter().collect();
    if let Some(dir) = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)) {
        dirs.push(dir.clone());
        dirs.push(dir.join("resources"));
    }
    dirs.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("../vendor/pdfium"));
    dirs
}

fn pdfium() -> Result<&'static Pdfium> {
    PDFIUM
        .get_or_init(|| {
            let lib = pdfium_dirs()
                .iter()
                .map(Pdfium::pdfium_platform_library_name_at_path)
                .find(|p| p.is_file())
                .ok_or("pdfium.dll is missing. Put it next to the program.".to_string())?;
            Pdfium::bind_to_library(lib).map(Pdfium::new).map_err(|e| format!("Could not load pdfium.dll: {e}"))
        })
        .as_ref()
        .map_err(|e| anyhow!("{e}"))
}

#[derive(Clone, Debug)]
struct Segment {
    left: f32,
    right: f32,
    top: f32,
    bottom: f32,
    text: String,
}

fn pdf(path: &Path) -> Result<Vec<Page>> {
    let document = pdfium()?.load_pdf_from_byte_vec(fs::read(path)?, None).map_err(|e| anyhow!("{e}"))?;
    let mut pages = vec![];
    for (i, page) in document.pages().iter().enumerate() {
        let text = page.text().map_err(|e| anyhow!("{e}"))?;
        let segments: Vec<Segment> = text
            .segments()
            .iter()
            .map(|s| {
                let b = s.bounds();
                Segment {
                    left: b.left().value,
                    right: b.right().value,
                    top: b.top().value,
                    bottom: b.bottom().value,
                    text: s.text(),
                }
            })
            .filter(|s| !s.text.trim().is_empty())
            .collect();
        // Single-column pages keep PDFium's own order; only columns need re-ordering.
        let content = columns(&segments, page.width().value).unwrap_or_else(|| text.all());
        pages.push(Page::new(i as i64 + 1, content));
    }
    Ok(pages)
}

/// x positions of the gaps between text columns, if the page has columns.
fn gutters(segments: &[Segment], width: f32) -> Vec<f32> {
    const BIN: f32 = 2.0;
    let mut cover = vec![0usize; (width / BIN) as usize + 1];
    for s in segments.iter().filter(|s| s.right - s.left < width * 0.6) {
        let (a, b) = ((s.left / BIN).max(0.0) as usize, (s.right / BIN).max(0.0) as usize);
        for bin in cover.iter_mut().take(b + 1).skip(a) {
            *bin += 1;
        }
    }
    let quiet = cover.iter().max().copied().unwrap_or(0) / 20;
    let mut found = vec![];
    let mut start = None;
    for (i, c) in cover.iter().enumerate() {
        match (*c <= quiet, start) {
            (true, None) => start = Some(i),
            (false, Some(a)) => {
                let (lo, hi) = (a as f32 * BIN, i as f32 * BIN);
                let mid = (lo + hi) / 2.0;
                if hi - lo >= 8.0 && mid > width * 0.15 && mid < width * 0.85 {
                    found.push(mid);
                }
                start = None;
            }
            _ => {}
        }
    }
    // A real column holds running text. Short entries on one side mean a table or a form.
    let prose = |from: f32, to: f32| {
        let mut lengths: Vec<usize> = segments
            .iter()
            .filter(|s| s.left >= from && s.right <= to)
            .map(|s| s.text.chars().count())
            .collect();
        lengths.sort_unstable();
        lengths.len() >= 5 && lengths[lengths.len() / 2] >= 20
    };
    let mut edges = vec![0.0];
    edges.extend(&found);
    edges.push(width + 1.0);
    if edges.windows(2).all(|w| prose(w[0], w[1])) {
        found
    } else {
        vec![]
    }
}

fn lines(mut segments: Vec<&Segment>) -> String {
    segments.sort_by(|a, b| b.top.total_cmp(&a.top));
    let mut rows: Vec<Vec<&Segment>> = vec![];
    for s in segments {
        match rows.last_mut() {
            Some(row) if (row[0].top + row[0].bottom - s.top - s.bottom).abs() / 2.0 < (row[0].top - row[0].bottom) * 0.6 => {
                row.push(s)
            }
            _ => rows.push(vec![s]),
        }
    }
    let mut out = String::new();
    let mut previous: Option<f32> = None;
    for mut row in rows {
        row.sort_by(|a, b| a.left.total_cmp(&b.left));
        let height = row[0].top - row[0].bottom;
        if previous.is_some_and(|bottom| bottom - row[0].top > height * 1.2) {
            out.push('\n');
        }
        previous = Some(row[0].bottom);
        out.push_str(&row.iter().map(|s| s.text.trim()).collect::<Vec<_>>().join(" "));
        out.push('\n');
    }
    out
}

/// Read a multi-column page column by column. Full-width lines (titles) split it into bands.
fn columns(segments: &[Segment], width: f32) -> Option<String> {
    let gutters = gutters(segments, width);
    if gutters.is_empty() {
        return None;
    }
    let crosses = |s: &Segment| gutters.iter().any(|g| s.left < *g && s.right > *g);
    let mut spanning: Vec<&Segment> = segments.iter().filter(|s| crosses(s)).collect();
    spanning.sort_by(|a, b| b.top.total_cmp(&a.top));

    let mut out = String::new();
    let mut ceiling = f32::MAX;
    let mut floors: Vec<(f32, Option<&Segment>)> = spanning.iter().map(|s| (s.top, Some(*s))).collect();
    floors.push((f32::MIN, None));
    for (floor, full) in floors {
        for column in 0..=gutters.len() {
            let inside: Vec<&Segment> = segments
                .iter()
                .filter(|s| !crosses(s) && s.top <= ceiling && s.top > floor)
                .filter(|s| gutters.iter().filter(|g| (s.left + s.right) / 2.0 > **g).count() == column)
                .collect();
            if !inside.is_empty() {
                out.push_str(&lines(inside));
                out.push('\n');
            }
        }
        if let Some(s) = full {
            out.push_str(s.text.trim());
            out.push('\n');
        }
        ceiling = floor;
    }
    Some(out)
}

// --- Office files -------------------------------------------------------------

struct Package {
    zip: zip::ZipArchive<File>,
    read: u64,
}

impl Package {
    fn open(path: &Path) -> Result<Package> {
        let zip = zip::ZipArchive::new(File::open(path)?).map_err(|_| anyhow!("The file is damaged or not a real Office file."))?;
        Ok(Package { zip, read: 0 })
    }

    fn entry(&mut self, name: &str) -> Result<Option<String>> {
        let Ok(file) = self.zip.by_name(name) else { return Ok(None) };
        let mut bytes = vec![];
        file.take(MAX_ENTRY + 1).read_to_end(&mut bytes)?;
        self.read += bytes.len() as u64;
        if bytes.len() as u64 > MAX_ENTRY || self.read > MAX_UNZIPPED {
            bail!("The file expands to more than ANVITHA will read.");
        }
        Ok(Some(String::from_utf8_lossy(&bytes).into_owned()))
    }
}

enum Xml<'a> {
    Open(&'a BytesStart<'a>),
    Close(&'a str),
    Text(&'a str),
}

/// Walk an XML document, handing tags (by local name) and decoded text to `f`.
fn walk(xml: &str, mut f: impl FnMut(Xml)) -> Result<()> {
    let mut reader = quick_xml::Reader::from_str(xml);
    loop {
        match reader.read_event().map_err(|e| anyhow!("Damaged XML: {e}"))? {
            Event::Start(e) => f(Xml::Open(&e)),
            Event::Empty(e) => {
                f(Xml::Open(&e));
                f(Xml::Close(e.local_name().as_ref()));
            }
            Event::End(e) => f(Xml::Close(e.local_name().as_ref())),
            Event::Text(e) => f(Xml::Text(&e.xml_content(XmlVersion::Implicit1_0))),
            Event::CData(e) => f(Xml::Text(&e)),
            Event::GeneralRef(e) => {
                // Only characters and the five built-in entities; nothing user-defined.
                if let Ok(Some(c)) = e.resolve_char_ref() {
                    f(Xml::Text(c.encode_utf8(&mut [0; 4])));
                } else if let Some(s) = quick_xml::escape::resolve_predefined_entity(&e) {
                    f(Xml::Text(s));
                }
            }
            Event::Eof => return Ok(()),
            _ => {}
        }
    }
}

/// Paragraphs of a WordprocessingML or DrawingML part. Table rows become one paragraph each.
fn office_paragraphs(xml: &str) -> Result<Vec<String>> {
    let mut out: Vec<String> = vec![];
    let (mut paragraph, mut cell, mut row): (String, Vec<String>, Vec<String>) = Default::default();
    let (mut in_text, mut table_depth) = (false, 0);
    walk(xml, |event| match event {
        Xml::Open(e) => match e.local_name().as_ref() {
            "t" => in_text = true,
            "tab" => paragraph.push(' '),
            "br" | "cr" => paragraph.push(' '),
            "tbl" => table_depth += 1,
            _ => {}
        },
        Xml::Text(t) if in_text => paragraph.push_str(t),
        Xml::Text(_) => {}
        Xml::Close(name) => match name {
            "t" => in_text = false,
            "p" => {
                let text = std::mem::take(&mut paragraph).split_whitespace().collect::<Vec<_>>().join(" ");
                if !text.is_empty() {
                    if table_depth > 0 {
                        cell.push(text);
                    } else {
                        out.push(text);
                    }
                }
            }
            "tc" => row.push(std::mem::take(&mut cell).join(" ")),
            "tr" => {
                let cells: Vec<String> = row.drain(..).filter(|c| !c.is_empty()).collect();
                if !cells.is_empty() {
                    out.push(format!("{}.", cells.join("; ").trim_end_matches('.')));
                }
            }
            "tbl" => table_depth -= 1,
            _ => {}
        },
    })?;
    Ok(out)
}

fn docx(path: &Path) -> Result<Vec<String>> {
    let xml = Package::open(path)?.entry("word/document.xml")?.ok_or_else(|| anyhow!("Not a Word document."))?;
    office_paragraphs(&xml)
}

static NOTES_TARGET: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"notesSlides/(notesSlide\d+\.xml)"#).unwrap());

fn pptx(path: &Path) -> Result<Vec<Page>> {
    let mut package = Package::open(path)?;
    // shortcut: slides are numbered by file name; read presentation.xml if reordered decks cite wrongly.
    let mut numbers: Vec<u32> = package
        .zip
        .file_names()
        .filter_map(|n| n.ok()?.strip_prefix("ppt/slides/slide")?.strip_suffix(".xml")?.parse().ok())
        .collect();
    numbers.sort_unstable();
    let mut pages = vec![];
    for (i, n) in numbers.iter().enumerate() {
        let slide = package.entry(&format!("ppt/slides/slide{n}.xml"))?.unwrap_or_default();
        let mut paragraphs = office_paragraphs(&slide)?;
        let rels = package.entry(&format!("ppt/slides/_rels/slide{n}.xml.rels"))?.unwrap_or_default();
        if let Some(m) = NOTES_TARGET.captures(&rels) {
            let notes = package.entry(&format!("ppt/notesSlides/{}", &m[1]))?.unwrap_or_default();
            // The notes page repeats the slide number as its own paragraph.
            paragraphs.extend(office_paragraphs(&notes)?.into_iter().filter(|p| p.parse::<u32>().is_err()));
        }
        pages.push(Page::new(i as i64 + 1, paragraphs.join("\n\n")));
    }
    Ok(pages)
}

// --- Spreadsheets ---------------------------------------------------------------

/// Each row as "Header: value; …", grouped into parts that say which sheet and rows they hold.
fn table_pages(sheet: &str, rows: &[Vec<String>], pages: &mut Vec<Page>) {
    let mut rows = rows.iter().enumerate().filter(|(_, r)| r.iter().any(|c| !c.is_empty()));
    let Some((_, header)) = rows.next() else { return };
    let mut chunk: Vec<(usize, String)> = vec![];
    let mut size = 0;
    let mut flush = |chunk: &mut Vec<(usize, String)>| {
        let (Some(first), Some(last)) = (chunk.first().map(|c| c.0), chunk.last().map(|c| c.0)) else { return };
        let mut text = vec![format!("Sheet {sheet}, rows {first}-{last}")];
        text.extend(chunk.drain(..).map(|c| c.1));
        pages.push(Page::new(pages.len() as i64 + 1, text.join("\n\n")));
    };
    for (i, row) in rows {
        let line = row
            .iter()
            .enumerate()
            .filter(|(_, v)| !v.is_empty())
            .map(|(c, v)| match header.get(c).filter(|h| !h.is_empty()) {
                Some(h) => format!("{h}: {v}"),
                None => v.clone(),
            })
            .collect::<Vec<_>>()
            .join("; ");
        if size + line.len() > PART_CHARS {
            flush(&mut chunk);
            size = 0;
        }
        size += line.len();
        chunk.push((i + 1, format!("{}.", line.trim_end_matches('.'))));
    }
    flush(&mut chunk);
}

fn cell_text(cell: &Data) -> String {
    match cell {
        Data::Empty | Data::Error(_) => String::new(),
        Data::DateTime(d) => d.as_datetime().map_or_else(|| d.to_string(), |d| d.to_string().replace(" 00:00:00", "")),
        Data::Float(f) => format!("{}", (f * 1e10).round() / 1e10),
        other => other.to_string().split_whitespace().collect::<Vec<_>>().join(" "),
    }
}

fn sheets(path: &Path) -> Result<Vec<Page>> {
    if extension(&path.to_string_lossy()) != "xls" {
        // Cap the unzipped size before the spreadsheet library reads it.
        let mut package = Package::open(path)?;
        let total: u64 = (0..package.zip.len()).filter_map(|i| package.zip.by_index(i).ok().map(|f| f.size())).sum();
        if total > MAX_UNZIPPED {
            bail!("The file expands to more than ANVITHA will read.");
        }
    }
    let mut book = open_workbook_auto(path).map_err(|e| anyhow!("{e}"))?;
    let mut pages = vec![];
    for name in book.sheet_names().to_vec() {
        let range = book.worksheet_range(&name).map_err(|e| anyhow!("{e}"))?;
        let rows: Vec<Vec<String>> = range.rows().map(|r| r.iter().map(cell_text).collect()).collect();
        table_pages(&name, &rows, &mut pages);
    }
    Ok(pages)
}

fn csv_pages(path: &Path) -> Result<Vec<Page>> {
    let text = text_of(path)?;
    let delimiter = *b",;\t"
        .iter()
        .max_by_key(|d| text.lines().next().unwrap_or("").bytes().filter(|b| b == *d).count())
        .unwrap();
    let rows = csv::ReaderBuilder::new()
        .has_headers(false)
        .flexible(true)
        .delimiter(delimiter)
        .from_reader(text.as_bytes())
        .records()
        .map(|r| Ok(r?.iter().map(|c| c.split_whitespace().collect::<Vec<_>>().join(" ")).collect()))
        .collect::<Result<Vec<Vec<String>>>>()?;
    let mut pages = vec![];
    table_pages(&path.file_stem().unwrap_or_default().to_string_lossy(), &rows, &mut pages);
    Ok(pages)
}

// --- LaTeX -----------------------------------------------------------------------

/// LaTeX source to paragraphs: structure and text kept, commands removed, maths left as written.
/// `\input` and `\include` are not followed.
fn latex(source: &str) -> Vec<String> {
    let re = |p: &str| Regex::new(p).unwrap();
    // Comments: an unescaped % to end of line.
    let mut s = re(r"(^|[^\\])%.*").replace_all(&source.replace("\r\n", "\n"), "${1}").into_owned();
    let title = re(r"\\title\s*\{([^{}]*)\}").captures(&s).map(|c| c[1].to_string());
    if let Some(start) = s.find(r"\begin{document}") {
        s = s[start + 16..].to_string();
    }
    if let Some(end) = s.find(r"\end{document}") {
        s.truncate(end);
    }
    // Maths is set aside untouched: unwrapping \frac{1}{2} would leave the number 12.
    let mut maths: Vec<String> = vec![];
    s = s.replace(r"\$", "\u{3}");
    s = re(r"(?s)\$\$.*?\$\$|\$[^$]*\$|\\\[.*?\\\]|\\begin\{(?:equation|align)\*?\}.*?\\end\{(?:equation|align)\*?\}")
        .replace_all(&s, |c: &regex::Captures| {
            maths.push(c[0].to_string());
            format!("\u{2}{}\u{2}", maths.len() - 1)
        })
        .into_owned();
    s = re(r"(?s)\\begin\{thebibliography\}.*?\\end\{thebibliography\}").replace_all(&s, "").into_owned();
    s = re(r"\\(?:sub)*(?:section|paragraph|chapter)\*?\s*\{((?:[^{}]|\{[^{}]*\})*)\}")
        .replace_all(&s, "\n\n${1}\n\n")
        .into_owned();
    s = re(r"\\(?:cite[tp]?|ref|eqref|label|includegraphics|bibliography(?:style)?|usepackage|input|include|vspace|hspace)\*?(?:\[[^\]]*\])?\{[^{}]*\}")
        .replace_all(&s, "")
        .into_owned();
    s = s.replace(r"\begin{abstract}", "\n\nAbstract\n\n");
    s = re(r"\\begin\{[^}]*\}(?:\[[^\]]*\])?(?:\{[lcr|p.\d\sa-z]*\})?|\\end\{[^}]*\}").replace_all(&s, "\n\n").into_owned();
    s = re(r"\\item(?:\[[^\]]*\])?\s*").replace_all(&s, "\n\n- ").into_owned();
    s = s.replace(r"\\", "\n\n").replace(r"\&", "\u{1}").replace('&', ";").replace('\u{1}', "&");
    s = s.replace(r"\%", "%").replace(r"\_", "_").replace(r"\#", "#").replace('~', " ").replace("``", "\"").replace("''", "\"");
    // Unwrap \command{text} from the inside out.
    let wrapped = re(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?\{([^{}]*)\}");
    for _ in 0..4 {
        s = wrapped.replace_all(&s, "${1}").into_owned();
    }
    s = re(r"\\[a-zA-Z]+\*?").replace_all(&s, "").into_owned();
    s = s.replace(['{', '}'], "").replace('\u{3}', "$");
    s = re(r" +([.,;:])").replace_all(&s, "${1}").into_owned();
    for (i, m) in maths.iter().enumerate() {
        s = s.replace(&format!("\u{2}{i}\u{2}"), m);
    }

    let mut seen = HashSet::new();
    title
        .into_iter()
        .chain(re(r"\n\s*\n").split(&s).map(str::to_string))
        .map(|p| p.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|p| p.chars().any(char::is_alphanumeric) && seen.insert(p.clone()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn office_file(dir: &Path, name: &str, entries: &[(&str, &str)]) -> PathBuf {
        let path = dir.join(name);
        let mut zip = zip::ZipWriter::new(File::create(&path).unwrap());
        for (entry, body) in entries {
            zip.start_file(*entry, zip::write::SimpleFileOptions::default()).unwrap();
            zip.write_all(body.as_bytes()).unwrap();
        }
        zip.finish().unwrap();
        path
    }

    #[test]
    fn word_paragraphs_and_table_rows() {
        let dir = tempfile::tempdir().unwrap();
        let xml = r#"<w:document><w:body><w:p><w:r><w:t>Heat &amp; Power</w:t></w:r></w:p>
            <w:tbl><w:tr><w:tc><w:p><w:r><w:t>Pump</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>3 kW</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
            </w:body></w:document>"#;
        let doc = document(&office_file(dir.path(), "a.docx", &[("word/document.xml", xml)])).unwrap();
        assert_eq!(doc.kind, "word");
        assert_eq!(doc.pages[0].text, "Heat & Power\n\nPump; 3 kW.");
    }

    #[test]
    fn slides_in_order_with_speaker_notes() {
        let dir = tempfile::tempdir().unwrap();
        let slide = |t: &str| format!("<p:sld><a:p><a:r><a:t>{t}</a:t></a:r></a:p></p:sld>");
        let (two, ten) = (slide("Second"), slide("Tenth"));
        let notes = slide("Say this aloud");
        let path = office_file(dir.path(), "a.pptx", &[
            ("ppt/slides/slide10.xml", &ten),
            ("ppt/slides/slide2.xml", &two),
            ("ppt/slides/_rels/slide2.xml.rels", r#"<R Target="../notesSlides/notesSlide1.xml"/>"#),
            ("ppt/notesSlides/notesSlide1.xml", &notes),
        ]);
        let doc = document(&path).unwrap();
        assert_eq!(doc.pages[0].text, "Second\n\nSay this aloud");
        assert_eq!((doc.pages[1].num, doc.pages[1].text.as_str()), (2, "Tenth"));
    }

    #[test]
    fn csv_rows_carry_their_headers() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("panels.csv");
        fs::write(&path, "Model;Watts;Note\nA1;350;\"tall; thin\"\n").unwrap();
        let doc = document(&path).unwrap();
        assert_eq!(doc.pages[0].text, "Sheet panels, rows 2-2\n\nModel: A1; Watts: 350; Note: tall; thin.");
    }

    #[test]
    fn latex_keeps_text_and_drops_commands() {
        let tex = "\\documentclass{article}\n\\title{Wind Study}\n\\begin{document}\n\\maketitle\n\
                   % hidden comment\n\\section{Results}\nOutput rose by 12\\% \\textbf{on \\emph{average}} \\cite{a}.\n\
                   \\begin{itemize}\\item Fast\\item $P = \\frac{1}{2} v^3$\\end{itemize}\n\
                   \\begin{thebibliography}{9}\\bibitem{a} Someone.\\end{thebibliography}\n\\end{document}";
        let out = latex(tex).join("\n");
        assert!(out.starts_with("Wind Study"), "{out}");
        assert!(out.contains("Results") && out.contains("Output rose by 12% on average."), "{out}");
        assert!(out.contains("- Fast") && out.contains(r"$P = \frac{1}{2} v^3$"), "{out}");
        assert!(!out.contains("hidden") && !out.contains("Someone") && !out.contains("\\documentclass"));
    }

    fn column_page(columns: usize) -> Vec<Segment> {
        let mut segments = vec![Segment { left: 50.0, right: 550.0, top: 780.0, bottom: 765.0, text: "A Full Width Title".into() }];
        let step = 500.0 / columns as f32;
        for row in 0..8 {
            for c in 0..columns {
                let left = 50.0 + step * c as f32;
                let top = 700.0 - 14.0 * row as f32;
                let text = format!("column {c} line {row} of running text");
                segments.push(Segment { left, right: left + step - 20.0, top, bottom: top - 10.0, text });
            }
        }
        segments
    }

    #[test]
    fn two_and_three_columns_are_read_column_by_column() {
        for n in [2, 3] {
            let out = columns(&column_page(n), 600.0).expect("columns found");
            assert!(out.starts_with("A Full Width Title"));
            assert!(out.find("column 0 line 7").unwrap() < out.find("column 1 line 0").unwrap(), "{out}");
        }
        assert!(columns(&column_page(1), 600.0).is_none());
    }

    #[test]
    fn reference_list_is_left_out() {
        let pages = vec![Page::new(1, "Intro\n\nReferences"), Page::new(2, "Body\n\nReferences\n\n[1] Someone.\n\nAppendix A\n\nMore")];
        assert_eq!(drop_references(pages)[1].text, "Body\n\nAppendix A\n\nMore");
    }
}
