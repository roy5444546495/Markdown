---
name: arxiv-grab
description: Use this skill when the user wants to convert an arXiv paper into local markdown with images. Triggers on phrases like "把这篇 arxiv 转 md", "下载这篇论文成 markdown", "convert this arxiv paper to markdown", "archive this arxiv link". Accepts abs/, pdf/, or html/ URLs as well as bare ids (e.g. 2605.24220). Do NOT use for non-arxiv preprint hosts (bioRxiv, OpenReview etc.) — they need different scrapers.
---

# arxiv-grab

Convert an arXiv paper into local markdown + downloaded figure images. Uses arXiv's official LaTeXML-rendered HTML (`https://arxiv.org/html/<id>`) — much cleaner than parsing PDFs, and keeps section structure, math (as LaTeX), tables, and figure captions intact.

## When to use

- The user gives an arXiv URL (`/abs/...`, `/pdf/...`, `/html/...`) or a bare id like `2605.24220` and wants markdown.
- They want offline copies, or want to feed the paper into their own notes pipeline.

## When NOT to use

- The paper has no HTML rendering (very old papers, or LaTeX that LaTeXML can't process). The script will tell you and exit; fall back to `pdftotext` or asking the user to grab a different version.
- Non-arXiv preprint hosts (bioRxiv, OpenReview, ACL Anthology, etc.) — different markup, needs its own skill.
- The user wants the bibliography fully expanded with links — arXiv's HTML often has empty `<ul class="ltx_biblist">` because LaTeXML couldn't resolve `\bibliography`. The script renders what's there but won't fabricate entries.

## How to run

```bash
python3 ~/.claude/skills/arxiv-grab/arxiv_grab.py <arxiv_url_or_id> [output_dir]
```

- `output_dir` defaults to the current directory.
- Output: `<output_dir>/<Paper Title>/index.md` plus an `images/` folder of downloaded figures.
- Stderr prints progress (`[+] id=…`, `[+] N figures`, `[fit] …`).
- Stdout prints the path to the written markdown file (so you can chain it).

## Multiple papers

Loop in the shell — one call per id:

```bash
for id in 2605.24220 2510.12345 2412.00789; do
  python3 ~/.claude/skills/arxiv-grab/arxiv_grab.py "$id" ./out
done
```

Each paper gets its own folder under `out/`.

## What it handles

- Title, authors, abstract
- Sections / subsections / subsubsections / paragraph headings (h2/h3/h4/h5)
- Paragraphs with inline formatting: bold, italic, smallcaps, typewriter (`code`), strikethrough, links
- Bulleted and numbered lists (`ltx_itemize` / `ltx_enumerate`)
- Inline and display math — emitted as `$...$` / `$$...$$` from LaTeXML's `alttext` attribute (the original LaTeX source)
- Figures: downloads `<img src="2605.24220v1/assets/foo.png">` to `images/`, preserves caption
- Tables: rendered as GitHub-flavored markdown tables when shape allows
- Cross-references (`<a class="ltx_ref">`) flattened to readable text
- Footnotes inlined as `[^N]` markers with a footnote section at the end
- Code blocks (`<pre>` / `ltx_listing`) preserved verbatim

## Known limitations

- **Bibliography** often comes through empty (LaTeXML can't always resolve `\bibliography{}` for the public render). Manually pull from the .bbl if it matters.
- **Listings rendered as SVG** (some papers use TikZ-style code blocks): the script extracts the `ltx_listing` text spans but loses syntax highlighting.
- **Complex multi-row table cells / nested tables** may degrade — markdown tables can't represent rowspan/colspan. The script falls back to a flat dump in that case and prints a warning to stderr.
- **Math rendering depends on alttext.** Some old papers have `ltx_math_unparsed` blocks where alttext is the raw glyphs only — those are passed through verbatim.

## Recommended flow

1. Verify HTML exists: `curl -sI "https://arxiv.org/html/<id>" | head -1` should be 200. Some papers only have PDF; the script will exit clearly if so.
2. Pick an output directory (default to the current directory unless the user said otherwise).
3. Run the script.
4. Skim the resulting markdown — flag any leftover `[MISSING]` markers (means a node type the script didn't know about).
5. If the user has many papers, batch the rest after the first one works and report the file list at the end.

## If the user CAN'T use this

- HTML doesn't exist for that paper → suggest `pdftotext -layout` on the PDF, or recommend ar5iv (`https://ar5iv.labs.arxiv.org/html/<id>`) which sometimes has HTML when the official one doesn't (different LaTeXML pipeline).
- The user wants searchable text for many papers → recommend the arXiv bulk dataset on Kaggle / S3 instead of scraping one-by-one.