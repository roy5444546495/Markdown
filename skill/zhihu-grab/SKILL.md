---
name: zhihu-grab
description: Use this skill when the user wants to convert a saved Zhihu article HTML file into local markdown with images. The user gives you a path to a `.html` file they already saved from their logged-in browser (zhuanlan.zhihu.com / zhihu.com/question/.../answer/...) — not a URL — because Zhihu's anti-scrape (zse-ck JS challenge) blocks direct fetches. Triggers on phrases like "把这个知乎抓成 md", "这个 zhihu html 转一下", "convert this zhihu page to markdown", "我存了知乎页面帮我转 md". Do NOT use when the user only gives a URL with no saved HTML — first tell them to save the page in their browser (⌘S → "Webpage, Complete" or "Webpage, HTML Only").
---

# zhihu-grab

Convert a saved Zhihu article HTML (single-file "Save Page As…") into local markdown + downloaded images.

## Why it works this way (read first)

Zhihu serves a JS-challenge stub (`zse-ck`) to any unauthenticated client (curl, WebFetch, headless scrapers all get 403). So this skill does NOT fetch the article — the user opens it in their logged-in browser and saves the HTML. The script then parses that HTML offline. Images on `zhimg.com` are NOT cookie-gated and download fine with just a `Referer: https://zhuanlan.zhihu.com/` header — the script handles that.

## When to use

- The user gives a path to a saved `.html` and asks to convert it.
- Path usually looks like `…/(99+ 封私信 _ N 条消息) <title> - 知乎.html` (default save name on Chrome/Arc when logged in).
- The user wants the article as markdown they can read / archive / paste into their notes.

## When NOT to use

- User only gives a `zhuanlan.zhihu.com/p/...` URL with no saved HTML → ask them to save the page first (one of):
  - Chrome/Arc/Edge: `⌘S` → choose "Webpage, HTML Only" (smaller; this skill doesn't need the `_files/` folder)
  - Or paste the page into a browser-side extractor (MarkDownload, Obsidian Web Clipper, SingleFile)
- User wants live, continuously-updated mirroring of a Zhihu column → not what this skill does.
- The HTML was saved while logged-OUT — Zhihu shows a paywall/login splash and the `Post-RichText` div has no real content. Tell the user to log in and re-save.

## How to run

The script lives next to this file:

```bash
python3 ~/.claude/skills/zhihu-grab/zhihu_grab.py <input.html> [output_dir] \
    [--no-images] [--keep-zhida] [--fit-width N]
```

- `output_dir` defaults to a sibling folder named after the article title (Chinese title is fine on macOS / modern Linux).
- `--no-images` — skip the download step, leave remote `zhimg.com` URLs in the markdown.
- `--keep-zhida` — keep the `zhida.zhihu.com/search?...` entity wrappers (Zhihu auto-links many nouns to an internal "encyclopedia" search). Default strips them to plain text.
- `--fit-width N` — for any image whose natural width exceeds N px, rewrite `![](…)` to `<img width="N" />` so it renders at a comfortable size in markdown previewers without losing the original file. Default 600. Set 0 to skip.
- Stderr prints progress; stdout prints the output markdown path (chainable).

## Output layout

```
<output_dir>/
  <title>.md
  images/
    v2-<hash>.jpg
    …
```

## What it handles

- Title (from `h1.Post-Title`, falling back to `<title>` with the `(N+)` and ` - 知乎` wrappers stripped)
- Author + publish date from `<meta itemProp="…">` (when present)
- Headings, paragraphs, lists, blockquotes, code blocks, inline code, bold/italic/links, figures + captions, tables, `<hr>`
- The "目录 / 收起" TOC block at the top — dropped automatically
- Zhihu's external-link redirector (`?target=<real url>`) — unwrapped to the real URL
- Zhihu entity links (`zhida.zhihu.com/search?…`) — stripped to plain text by default
- Images: pulls highest-res from `data-original` / `srcset` / `src`; falls back from local `./<page>_files/<basename>` refs by finding the matching remote `zhimg.com` URL elsewhere in the HTML
- Wide images: post-processed by `fit_images.py` to add a `width=` attribute (preserving the original high-res file on disk)
- `U+200B` zero-width spaces Zhihu sprinkles around inline elements — removed

## Known limitations

- **Question + answers pages** (`zhihu.com/question/<qid>/answer/<aid>`) use a different DOM than zhuanlan columns. The script targets `Post-RichText`; if it can't find that container, it falls back to the first `RichText` div, which usually catches single-answer saves but may pull in noise. Report the file if it looks wrong.
- **Multi-answer question pages** — the script only takes the first `RichText` block; if the user wants every answer, ask them to save each answer's standalone URL separately.
- **Video embeds** become empty `<img>`-less paragraphs; we can't host the video, only note its presence.
- **Math (KaTeX)** is rendered as MathML / inline images by Zhihu, not LaTeX source. The script keeps the alt text, which is often the raw `\latex…` source — works in most readers.

## Recommended flow

1. Read the `.html` size and confirm it's a real saved article, not the 650-byte JS-challenge stub (anything under ~50 KB is suspicious — that's an unlogged-in save).
2. Run the script, letting `output_dir` default.
3. Skim the produced `.md`:
   - any `‣` or visible zero-width chars → tell user
   - heading nesting reasonable?
   - images present in `images/` (count them vs. the `<img>` count in the source body)
4. If `fit-width` rewrote images, mention how many were narrowed so the user knows where to look if they want to adjust.
5. Hand back the output path.

## Batch usage

```bash
for f in *.html; do
  python3 ~/.claude/skills/zhihu-grab/zhihu_grab.py "$f"
done
```

Each article gets its own folder; no cross-file collisions.