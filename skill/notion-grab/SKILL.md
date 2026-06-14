---
name: notion-grab
description: Use this skill when the user wants to download / scrape / archive a public Notion page (a "publish to web" / *.notion.site / notion.so URL they don't own and can't export themselves) into local markdown with images. Triggers on phrases like "把这个 notion 抓下来", "save this notion page", "把别人的 notion 转成 md", "download notion to markdown", "archive this notion link". Do NOT use for pages the user can export normally from their own workspace — tell them to use Notion's built-in Export instead.
---

# notion-grab

Convert a public Notion page (publish-to-web URL) into local markdown + downloaded images. No Notion API token required — works on any page that has been "Published to web".

## When to use

- The user gives a Notion URL (`*.notion.site/...` or `notion.so/...`) and wants the content as local markdown.
- The user can READ the page in a browser but **does not own** the workspace and cannot Export it themselves.
- They want offline copies, or want to feed the content into their own notes pipeline.

## When NOT to use

- The user owns the workspace → tell them to use Notion's built-in Export (Markdown & CSV); it's faster and includes databases.
- The page requires login (private link) → this skill cannot authenticate; offer the alternatives in `alternatives.md`.
- The user wants a continuous Notion → markdown sync → recommend a real tool like `notion2md` with API token.

## How to run

The script lives next to this file. From the user's chosen output directory:

```bash
python3 ~/.claude/skills/notion-grab/notion_grab.py <notion_url> [output_dir]
```

- `output_dir` defaults to the current directory.
- Output: `<Page Title>.md` plus an `images/` folder of downloaded attachments.
- Stderr prints progress (`loaded N blocks`, `resolved K page mentions`).
- Stdout prints the path to the written markdown file (so you can chain it).

## Multiple pages

Loop in the shell — one call per URL:

```bash
for url in URL1 URL2 URL3; do
  python3 ~/.claude/skills/notion-grab/notion_grab.py "$url" ./out
done
```

Each page gets its own `.md` file; images all land in the shared `out/images/` (filenames are content-addressed, so collisions are rare and idempotent).

## What it handles

- Headings (h1/h2/h3), paragraphs, bulleted/numbered lists, todos
- Code blocks (with language), inline code, bold/italic/strikethrough/links
- Quotes, callouts (rendered as `> 💡`), dividers, equations (`$$...$$`)
- Toggles (rendered as `<details><summary>`)
- Images: signs Notion's `attachment:` URLs via `getSignedFileUrls` and downloads to `./images/`
- Page mentions and link previews (`‣`): resolves to real URLs (arxiv, HuggingFace, GitHub, etc.)
- Repairs whitespace-edge bold/italic markers

## Known limitations

- **Subpages are not followed** — only the page at the given URL. If the user wants a tree, ask them which subpage URLs to grab, or run the script on each one.
- **Databases / linked DBs / synced blocks** render as best-effort plain text; relations and rollups are lost. (This is a fundamental limit of the public API, not a bug to fix.)
- **Login-gated pages** return errors — the page must actually be published to web.
- If a `‣` block uses an annotation type other than `eoi` or `lm`, it stays as a literal `‣`. Rare; report and we'll add the type.

## Recommended flow

1. Confirm the URL is publicly accessible (`curl -sI <url> | head -1` should be 200).
2. Pick an output directory (default to the current directory unless the user said otherwise).
3. Run the script.
4. Skim the resulting markdown — flag any residual `‣` characters to the user (means a mention type the script doesn't yet handle).
5. If the user has many pages, after the first one works, batch the rest and report the file list at the end.

## If the user CAN'T use this

When the URL isn't publicly published, suggest in this order (see `alternatives.md` for full text):

1. Ask the page owner to **publish to web** (one click, no security cost for already-shared content).
2. Ask the owner to **add you as guest** — then you can Export Markdown yourself.
3. Use a browser extension like **MarkDownload** or **Obsidian Web Clipper** for one-off pages.
4. Last resort: copy-paste from the browser (Notion's HTML clipboard preserves most formatting).