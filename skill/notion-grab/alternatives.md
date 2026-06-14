# Alternatives when notion-grab can't be used

Use these when the page requires login (the script will fail on a non-public page).

## 1. Ask the owner to publish

Right-click on the page → **Share** → **Publish** → toggle on "Publish to web" → copy link. After this, `notion-grab` works.

This does NOT make the page indexable by search engines unless they also turn on "Search engines" — for a link-shared page it's effectively the same exposure as before, just with a different URL.

## 2. Ask the owner to add you as guest

In **Share** → **Invite** → enter the user's email → set permission to "Can read". The user can then open the page in their own Notion and use the built-in Export (Markdown & CSV).

## 3. Browser-side extraction (one page at a time)

These work on any page the user can see in the browser, including private pages:

- **MarkDownload** (Chrome/Firefox): https://github.com/deathau/markdownload
- **Obsidian Web Clipper**: https://obsidian.md/clipper
- **SingleFile**: saves the page as one HTML file; convert with `pandoc -f html -t markdown` afterwards.

Quality is lower than `notion-grab` (these read the rendered DOM, not the block tree), but they get content out of any page the user can read.

## 4. Manual copy-paste

Notion's HTML clipboard format preserves headings, lists, code blocks, and inline formatting. Open the page → `Cmd-A` → `Cmd-C` → paste into a markdown editor that supports HTML import (Obsidian, Typora, Bear). Inline images come through as referenced URLs.

## 5. With a Notion API token (if the user has one)

If the user has an integration token AND has been granted access to the workspace:

- `notion2md` (Python): https://github.com/echo724/notion2md
- `notion-md-crawler` (Node): https://github.com/yysun/notion-md-crawler

These use the official API and handle databases properly, but require token setup.