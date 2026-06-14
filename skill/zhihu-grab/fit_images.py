#!/usr/bin/env python3
"""Convert a saved Zhihu article HTML (single-file save) into markdown + images.

Stdlib only. Built for the Zhihu zhuanlan DOM (Post-RichText). Knows about:
  * the auto-generated <Catalog> (TOC) block at the top — drops it
  * `./<page>_files/` local image refs — falls back to remote zhimg.com URL
  * srcset / data-original / data-actualsrc — picks the highest-res source
  * `zhida.zhihu.com/search?...` entity link wrappers — unwraps to plain text
  * external link wrappers (`?target=<url>`) — unwraps to the real URL

Usage:
    python3 zhihu_grab.py <input.html> [output_dir] [--no-images] [--keep-zhida]

`output_dir` defaults to a sibling folder named after the article title.
"""
import argparse
import html
import os
import re
import sys
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path


HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Referer": "https://zhuanlan.zhihu.com/",
}


def fetch(url, dest):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as r, open(dest, "wb") as f:
        f.write(r.read())


# --- HTML slicing ---------------------------------------------------------------

def slice_first_div(text, start_match):
    """Given a match for an opening <div ...> tag, return inner HTML up to its
    balanced </div>."""
    start = start_match.end()
    depth = 1
    i = start
    div_open = re.compile(r"<div\b", re.I)
    div_close = re.compile(r"</div>", re.I)
    while depth and i < len(text):
        o = div_open.search(text, i)
        c = div_close.search(text, i)
        if not c:
            break
        if o and o.start() < c.start():
            depth += 1
            i = o.end()
        else:
            depth -= 1
            i = c.end()
    return text[start:i - len("</div>")]


def slice_richtext(html_text):
    """Return inner HTML of the article body, with the leading Catalog TOC removed."""
    m = re.search(r'<div[^>]*class="[^"]*Post-RichText[^"]*"[^>]*>', html_text)
    if not m:
        m = re.search(r'<div[^>]*class="[^"]*\bRichText\b[^"]*"[^>]*>', html_text)
    if not m:
        raise SystemExit("Could not find a RichText container in the HTML.")
    body = slice_first_div(html_text, m)

    # The TOC is wrapped in <div class="Catalog ...">…</div> and may contain many
    # nested divs, so we need balanced removal rather than a non-greedy regex.
    cat = re.search(r'<div[^>]*class="[^"]*\bCatalog\b[^"]*"[^>]*>', body)
    if cat:
        inner_end = cat.end() + len(slice_first_div(body, cat))
        # advance past the closing </div> for the Catalog wrapper itself
        outer_end = body.find("</div>", inner_end) + len("</div>")
        body = body[:cat.start()] + body[outer_end:]
    return body


# --- HTML → markdown ------------------------------------------------------------

class MDConverter(HTMLParser):
    def __init__(self, image_resolver, keep_zhida):
        super().__init__(convert_charrefs=True)
        self.out = []
        self.list_stack = []     # ['ul'|'ol', counter]
        self.in_pre = False
        self.skip_depth = 0      # noscript/script/style nesting
        self.href_stack = []
        self.suppress_link_text = []   # bool per <a> on the stack
        self.image_resolver = image_resolver
        self.keep_zhida = keep_zhida
        self.in_block = []
        self.in_table = 0
        self.row_cells = []
        self.table_rows = []
        self.in_cell = False
        self.cell_buf = []

    # --- emission helpers
    def emit(self, s):
        if not s:
            return
        if self.in_cell:
            self.cell_buf.append(s)
        elif self.suppress_link_text and self.suppress_link_text[-1]:
            # inside an <a> we're erasing (zhida entity wrapper) — keep text only,
            # we'll drop the brackets on </a>
            self.out.append(s)
        else:
            self.out.append(s)

    def newline_block(self):
        if self.out and not self.out[-1].endswith("\n\n"):
            if self.out[-1].endswith("\n"):
                self.out.append("\n")
            else:
                self.out.append("\n\n")

    # --- tag handlers
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls = a.get("class", "")

        if self.skip_depth:
            if tag in ("noscript", "script", "style"):
                self.skip_depth += 1
            return
        if tag in ("script", "style", "noscript"):
            self.skip_depth = 1
            return

        # Drop link cards rendered as <div class="LinkCard">…</div> — let inner <a> speak
        if tag == "br":
            self.emit("  \n")
            return

        if tag == "p":
            self.newline_block()
            return
        if tag == "div":
            # most divs are layout; only force block-break for known content wrappers
            return

        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self.newline_block()
            self.emit("#" * int(tag[1]) + " ")
            self.in_block.append(tag)
            return

        if tag == "blockquote":
            self.newline_block()
            self.in_block.append("blockquote")
            self.emit("> ")
            return

        if tag in ("ul", "ol"):
            self.list_stack.append([tag, 0])
            if not (self.out and self.out[-1].endswith("\n")):
                self.emit("\n")
            return

        if tag == "li":
            if not self.list_stack:
                self.list_stack.append(["ul", 0])
            kind, n = self.list_stack[-1]
            indent = "  " * (len(self.list_stack) - 1)
            if kind == "ol":
                self.list_stack[-1][1] = n + 1
                self.emit(f"{indent}{n + 1}. ")
            else:
                self.emit(f"{indent}- ")
            self.in_block.append("li")
            return

        if tag == "pre":
            self.newline_block()
            self.in_pre = True
            self.emit("```\n")
            return

        if tag == "code":
            if not self.in_pre:
                self.emit("`")
            return

        if tag in ("b", "strong"):
            self.emit("**")
            return
        if tag in ("i", "em"):
            self.emit("*")
            return

        if tag == "a":
            href = a.get("href", "")
            # Unwrap Zhihu's external link redirector: ?target=<url>
            m = re.search(r"[?&]target=([^&]+)", href)
            if m:
                href = urllib.parse.unquote(m.group(1))
            # zhida.zhihu.com is the entity-mention auto-link — drop the wrapping
            is_zhida = "zhida.zhihu.com" in href
            self.href_stack.append(href)
            if is_zhida and not self.keep_zhida:
                self.suppress_link_text.append(True)
                # emit nothing now; on </a> we just drop both ends
            else:
                self.suppress_link_text.append(False)
                self.emit("[")
            return

        if tag == "img":
            # Prefer the highest-res source we can find
            for k in ("data-original", "data-actualsrc",
                      "data-default-watermark-src", "src"):
                src = a.get(k)
                if src and not src.startswith("data:") and "zhihu.com/p/" not in src:
                    break
            else:
                src = a.get("src", "")
            alt = a.get("alt", "")
            if src:
                resolved = self.image_resolver(src)
                self.emit(f"![{alt}]({resolved})")
            return

        if tag == "figure":
            self.newline_block()
            return
        if tag == "figcaption":
            self.emit("\n*")
            self.in_block.append("figcaption")
            return

        if tag == "hr":
            self.newline_block()
            self.emit("---\n\n")
            return

        if tag == "table":
            self.in_table += 1
            self.table_rows = []
            return
        if tag == "tr" and self.in_table:
            self.row_cells = []
            return
        if tag in ("td", "th") and self.in_table:
            self.in_cell = True
            self.cell_buf = []
            return

    def handle_endtag(self, tag):
        if self.skip_depth:
            if tag in ("noscript", "script", "style"):
                self.skip_depth -= 1
            return

        if tag == "p":
            self.emit("\n\n")
            return
        if tag == "div":
            return

        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            if self.in_block and self.in_block[-1] == tag:
                self.in_block.pop()
            self.emit("\n\n")
            return
        if tag == "blockquote":
            if self.in_block and self.in_block[-1] == "blockquote":
                self.in_block.pop()
            self.emit("\n\n")
            return
        if tag in ("ul", "ol"):
            if self.list_stack:
                self.list_stack.pop()
            self.emit("\n")
            return
        if tag == "li":
            if self.in_block and self.in_block[-1] == "li":
                self.in_block.pop()
            self.emit("\n")
            return
        if tag == "pre":
            self.in_pre = False
            self.emit("\n```\n\n")
            return
        if tag == "code":
            if not self.in_pre:
                self.emit("`")
            return
        if tag in ("b", "strong"):
            self.emit("**")
            return
        if tag in ("i", "em"):
            self.emit("*")
            return
        if tag == "a":
            href = self.href_stack.pop() if self.href_stack else ""
            suppress = self.suppress_link_text.pop() if self.suppress_link_text else False
            if suppress:
                # we emitted nothing on opening and only the plain text in between;
                # nothing to close.
                return
            self.emit(f"]({href})")
            return
        if tag == "figcaption":
            if self.in_block and self.in_block[-1] == "figcaption":
                self.in_block.pop()
            self.emit("*\n\n")
            return
        if tag == "table" and self.in_table:
            self.in_table -= 1
            if self.table_rows:
                width = max(len(r) for r in self.table_rows)
                self.newline_block()
                for i, r in enumerate(self.table_rows):
                    padded = r + [""] * (width - len(r))
                    self.emit("| " + " | ".join(c.replace("\n", " ").strip() for c in padded) + " |\n")
                    if i == 0:
                        self.emit("|" + "---|" * width + "\n")
                self.emit("\n")
            return
        if tag == "tr" and self.in_table:
            self.table_rows.append(self.row_cells)
            self.row_cells = []
            return
        if tag in ("td", "th") and self.in_table:
            self.in_cell = False
            self.row_cells.append("".join(self.cell_buf))
            self.cell_buf = []
            return

    def handle_data(self, data):
        if self.skip_depth:
            return
        self.emit(data)

    def result(self):
        text = "".join(self.out)
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Clean up the U+200B zero-width-space Zhihu likes to sprinkle around
        text = text.replace("​", "")
        return text.strip() + "\n"


# --- Driver -------------------------------------------------------------------

def extract_title(raw, fallback):
    m = re.search(r'<h1[^>]*class="[^"]*Post-Title[^"]*"[^>]*>(.*?)</h1>', raw, re.S)
    if m:
        return re.sub(r"<[^>]+>", "", m.group(1)).strip()
    m = re.search(r"<title>(.*?)</title>", raw, re.S)
    if m:
        # Zhihu's <title> is often "(99+) ARTICLE - 知乎"; strip the wrappers
        t = re.sub(r"^\s*\(.*?\)\s*", "", m.group(1))
        t = re.sub(r"\s*-\s*知乎\s*$", "", t).strip()
        if t:
            return t
    return fallback


def extract_meta(raw):
    author = re.search(r'<meta itemProp="name" content="([^"]+)"', raw)
    pub = re.search(r'<meta itemProp="datePublished" content="([^"]+)"', raw)
    return (author.group(1) if author else "",
            pub.group(1) if pub else "")


def safe_dirname(name):
    return re.sub(r"[\\/:*?\"<>|]", "_", name).strip() or "untitled"


def build_image_resolver(raw_html, out_dir, no_images):
    img_dir = out_dir / "images"
    if not no_images:
        img_dir.mkdir(parents=True, exist_ok=True)
    seen = {}

    def resolve(src):
        # The saved HTML's <img src> often points at "./<page>_files/<basename>"
        # which doesn't exist if the user didn't save the _files dir. Find the
        # matching remote URL by stem in the raw HTML.
        if src.startswith("./") or src.startswith("file:"):
            base = os.path.basename(src)
            stem_match = re.match(r"(v2-[a-f0-9]+)", base)
            stem = stem_match.group(1) if stem_match else base.split(".")[0]
            mm = re.search(
                rf'https?://[a-z0-9.-]*zhimg\.com/[^\s"\'<>)]*{re.escape(stem)}[^\s"\'<>)]*',
                raw_html,
            )
            if mm:
                src = mm.group(0)
            else:
                return src
        src = html.unescape(src).split("?")[0]
        if src in seen:
            return seen[src]
        if no_images:
            seen[src] = src
            return src
        name = os.path.basename(urllib.parse.urlparse(src).path)
        dest = img_dir / name
        if not dest.exists():
            try:
                fetch(src, dest)
                print(f"  downloaded {name}", file=sys.stderr)
            except Exception as e:
                print(f"  FAILED {src}: {e}", file=sys.stderr)
                seen[src] = src
                return src
        rel = os.path.relpath(dest, out_dir)
        seen[src] = rel
        return rel
    return resolve


def fit_images(out_dir, width):
    """Run the sibling fit_images.py to wrap wide images with a width attr."""
    here = Path(__file__).resolve().parent
    fit = here / "fit_images.py"
    if not fit.exists():
        print(f"  [fit] {fit} not found, skipping", file=sys.stderr)
        return
    import subprocess
    subprocess.run(
        [sys.executable, str(fit), str(out_dir), "--width", str(width)],
        check=False,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("html_path", type=Path,
                   help="path to a saved Zhihu HTML file")
    p.add_argument("out_dir", type=Path, nargs="?",
                   help="output directory (default: <html-stem>/ next to the html)")
    p.add_argument("--no-images", action="store_true",
                   help="don't download images; keep remote URLs in markdown")
    p.add_argument("--keep-zhida", action="store_true",
                   help="keep zhida.zhihu.com entity wrappers as links")
    p.add_argument("--fit-width", type=int, default=600,
                   help="display width for wide images (default: 600). "
                        "Set 0 to disable.")
    args = p.parse_args()

    if not args.html_path.exists():
        sys.exit(f"file not found: {args.html_path}")

    raw = args.html_path.read_text(encoding="utf-8")
    title = extract_title(raw, args.html_path.stem)
    author, date = extract_meta(raw)

    out_dir = args.out_dir or (args.html_path.parent / safe_dirname(title))
    out_dir.mkdir(parents=True, exist_ok=True)

    body_html = slice_richtext(raw)
    resolve = build_image_resolver(raw, out_dir, args.no_images)
    conv = MDConverter(resolve, keep_zhida=args.keep_zhida)
    conv.feed(body_html)
    body_md = conv.result()

    front = [f"# {title}", ""]
    if author:
        front.append(f"**作者：** {author}  ")
    if date:
        front.append(f"**发表：** {date}  ")
    front.append("**来源：** zhuanlan.zhihu.com")
    front.append("")

    out_md = out_dir / f"{safe_dirname(title)}.md"
    out_md.write_text("\n".join(front) + "\n" + body_md, encoding="utf-8")
    print(f"\nWrote {out_md}", file=sys.stderr)

    if args.fit_width > 0:
        fit_images(out_dir, args.fit_width)

    print(out_md)


if __name__ == "__main__":
    main()