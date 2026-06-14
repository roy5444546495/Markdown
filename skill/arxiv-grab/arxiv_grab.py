#!/usr/bin/env python3
"""
Grab an arXiv paper's HTML rendering and convert to markdown.

Usage:
    python3 arxiv_grab.py <arxiv_url_or_id> [output_dir]

Inputs accepted (all resolve to the same id):
    2605.24220
    https://arxiv.org/abs/2605.24220
    https://arxiv.org/pdf/2605.24220
    https://arxiv.org/pdf/2605.24220v1
    https://arxiv.org/html/2605.24220
    https://arxiv.org/html/2605.24220v1

Strategy:
    arXiv ships a LaTeXML-rendered HTML at /html/<id> with stable `ltx_*` class
    names. We parse that into a small DOM tree (stdlib html.parser, no bs4),
    then render block-by-block to GitHub-flavored markdown. Math is read from
    the `alttext=` attribute of <math>, which holds the original LaTeX source.
    Figure images are downloaded to ./images/ alongside the .md.
"""
import html
import os
import re
import subprocess
import sys
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

DEFAULT_DISPLAY_WIDTH = int(os.environ.get("ARXIV_GRAB_DISPLAY_WIDTH", "600"))
USER_AGENT = "Mozilla/5.0 (arxiv-grab/0.1)"


# --- URL / id resolution -----------------------------------------------------

def resolve_id(arg: str):
    """Return (arxiv_id_with_optional_version, html_url).

    Accepts /abs/, /pdf/, /html/ URLs, or a bare id like '2605.24220' or
    '2605.24220v2'. Strips ".pdf" suffix and trailing slashes.
    """
    s = arg.strip()
    # Bare id
    m = re.fullmatch(r"(\d{4}\.\d{4,5}(v\d+)?)", s)
    if m:
        aid = m.group(1)
        return aid, f"https://arxiv.org/html/{aid}"
    # URL
    u = urllib.parse.urlparse(s)
    if "arxiv.org" not in u.netloc:
        raise ValueError(f"not an arxiv URL: {s}")
    last = u.path.rstrip("/").split("/")[-1]
    last = re.sub(r"\.pdf$", "", last)
    m = re.fullmatch(r"(\d{4}\.\d{4,5}(v\d+)?)", last)
    if not m:
        raise ValueError(f"could not extract arxiv id from URL: {s}")
    aid = m.group(1)
    return aid, f"https://arxiv.org/html/{aid}"


def fetch(url: str, binary=False):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    return data if binary else data.decode("utf-8", errors="replace")


# --- tiny DOM ----------------------------------------------------------------

VOID = {"img", "br", "hr", "meta", "link", "input", "source", "area", "base",
        "col", "embed", "param", "track", "wbr"}


class Node:
    __slots__ = ("tag", "attrs", "children", "parent")

    def __init__(self, tag, attrs=None):
        self.tag = tag                 # str; "" for text nodes (text in attrs["_t"])
        self.attrs = attrs or {}
        self.children = []
        self.parent = None

    def text_node(self):
        return self.tag == ""

    def cls(self):
        return self.attrs.get("class", "")

    def has_class(self, c):
        return c in self.cls().split()

    def get(self, k, default=""):
        return self.attrs.get(k, default)

    def itertext(self):
        if self.text_node():
            yield self.attrs.get("_t", "")
            return
        for c in self.children:
            yield from c.itertext()

    def text(self):
        return "".join(self.itertext())

    def find_all(self, predicate):
        out = []
        if not self.text_node() and predicate(self):
            out.append(self)
        for c in self.children:
            if not c.text_node():
                out.extend(c.find_all(predicate))
        return out


class Builder(HTMLParser):
    """Stream HTML into a Node tree. Tolerant of arXiv's lightly malformed bits."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node("#root")
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        n = Node(tag, dict(attrs))
        n.parent = self.stack[-1]
        self.stack[-1].children.append(n)
        if tag not in VOID:
            self.stack.append(n)

    def handle_startendtag(self, tag, attrs):
        n = Node(tag, dict(attrs))
        n.parent = self.stack[-1]
        self.stack[-1].children.append(n)

    def handle_endtag(self, tag):
        # Pop until we find a matching open tag (handles unclosed nesting).
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == tag:
                del self.stack[i:]
                return
        # No matching open — ignore.

    def handle_data(self, data):
        if not data:
            return
        t = Node("", {"_t": data})
        t.parent = self.stack[-1]
        self.stack[-1].children.append(t)


def parse_html(src: str) -> Node:
    b = Builder()
    b.feed(src)
    return b.root


# --- rendering ---------------------------------------------------------------

class Renderer:
    def __init__(self, html_base: str, img_dir: Path, page_id: str):
        self.base = html_base                 # used to resolve relative <img src>
        self.img_dir = img_dir
        self.page_id = page_id                # for image filename namespacing
        self.footnotes = []                   # list of (n, body_md)

    # ---- top-level orchestration ----

    def render(self, root: Node) -> str:
        article = root.find_all(lambda n: n.tag == "article" and n.has_class("ltx_document"))
        if not article:
            return "[arxiv-grab: no <article class=\"ltx_document\"> found]\n"
        out = []
        # Title
        for h in article[0].find_all(lambda n: n.tag == "h1" and n.has_class("ltx_title_document")):
            out.append(f"# {self.inline(h)}\n\n")
            break
        # Authors (best-effort)
        for au in article[0].find_all(lambda n: n.has_class("ltx_authors")):
            txt = squeeze(self.inline(au))
            if txt:
                out.append(f"_{txt}_\n\n")
            break
        # Body — walk article's children, emitting blocks
        for c in article[0].children:
            if c.text_node():
                continue
            # Skip the title/authors we already handled
            if c.tag in ("h1",) and "ltx_title_document" in c.cls():
                continue
            if c.has_class("ltx_authors") or c.has_class("ltx_author_notes"):
                continue
            out.append(self.block(c))
        # Footnotes
        if self.footnotes:
            out.append("\n---\n\n## Footnotes\n\n")
            for n, body in self.footnotes:
                out.append(f"[^{n}]: {body.strip()}\n\n")
        text = "".join(out)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text

    # ---- block-level dispatch ----

    def block(self, node: Node) -> str:
        cls = node.cls()
        tag = node.tag

        # Section-like
        if tag == "section" or node.has_class("ltx_section") or node.has_class("ltx_subsection") \
                or node.has_class("ltx_subsubsection") or node.has_class("ltx_paragraph") \
                or node.has_class("ltx_appendix"):
            parts = []
            for c in node.children:
                if c.text_node():
                    continue
                parts.append(self.block(c))
            return "".join(parts)

        # Headings
        if tag in ("h2", "h3", "h4", "h5", "h6"):
            level = {"h2": "## ", "h3": "### ", "h4": "#### ",
                     "h5": "##### ", "h6": "###### "}[tag]
            txt = squeeze(self.inline(node))
            if not txt:
                return ""
            # Drop "Abstract" double-heading from <h6 class=ltx_title_abstract> noise
            return f"\n{level}{txt}\n\n"

        if node.has_class("ltx_abstract"):
            parts = ["\n## Abstract\n\n"]
            for c in node.children:
                if c.text_node():
                    continue
                if c.tag in ("h6",) and "ltx_title_abstract" in c.cls():
                    continue
                parts.append(self.block(c))
            return "".join(parts)

        if node.has_class("ltx_para"):
            # ltx_para wraps ltx_p; flatten one level
            parts = []
            for c in node.children:
                if c.text_node():
                    continue
                parts.append(self.block(c))
            return "".join(parts)
        if tag == "p" or node.has_class("ltx_p"):
            txt = squeeze(self.inline(node))
            return (txt + "\n\n") if txt else ""

        if tag == "ul" or node.has_class("ltx_itemize"):
            return self.list_block(node, ordered=False) + "\n"
        if tag == "ol" or node.has_class("ltx_enumerate"):
            return self.list_block(node, ordered=True) + "\n"

        if tag == "figure" or node.has_class("ltx_figure") or node.has_class("ltx_table"):
            return self.figure(node)

        if tag == "table":
            # ltx_eqn_table wraps a display equation in a 3-cell row; render as
            # a $$...$$ block, not a markdown table.
            if node.has_class("ltx_eqn_table") or node.has_class("ltx_equation"):
                return self.display_equation(node)
            return self.table(node) + "\n"

        if node.has_class("ltx_bibliography"):
            return self.bibliography(node)

        if tag == "pre" or node.has_class("ltx_verbatim") or node.has_class("ltx_listing"):
            return self.code_block(node)

        if node.has_class("ltx_TOC") or node.has_class("ltx_pagination") or node.has_class("ltx_rdf"):
            return ""

        if node.has_class("ltx_equation") or node.has_class("ltx_equationgroup"):
            return self.display_equation(node)

        # Fallback: descend
        if not node.text_node():
            parts = []
            for c in node.children:
                if c.text_node():
                    continue
                parts.append(self.block(c))
            return "".join(parts)
        return ""

    # ---- inline rendering ----

    def inline(self, node: Node) -> str:
        if node.text_node():
            t = node.attrs.get("_t", "")
            # LaTeXML uses U+02DC (small tilde) as a non-breaking space marker
            # in cross-references like "Fig.˜3". Convert to a regular space.
            return t.replace("˜", " ").replace(" ", " ")
        cls = node.cls()
        tag = node.tag

        if tag == "math":
            return self.math(node)
        if tag == "img":
            return self.image_inline(node)
        if tag == "br":
            return "\n"
        if tag == "a":
            return self.link(node)

        # Citations. LaTeXML emits unresolved bib refs as <span class="ltx_ref
        # ltx_missing_citation">key</span> — there is no real target URL because
        # arxiv's biblist is empty. Wrap the key in a Google Scholar search so
        # the reader can click through. We do this BEFORE descending so the
        # surrounding <cite class="ltx_cite"> still renders its parentheses.
        if node.has_class("ltx_missing_citation"):
            key = squeeze(node.text())
            if key:
                q = urllib.parse.quote(key)
                return f"[{key}](https://scholar.google.com/scholar?q={q})"
            return ""

        # LaTeXML font wrappers
        inner = "".join(self.inline(c) for c in node.children)

        if tag == "code" or node.has_class("ltx_font_typewriter"):
            inner = inner.strip()
            if not inner:
                return ""
            return f"`{inner}`"
        if node.has_class("ltx_font_smallcaps"):
            return inner  # smallcaps has no markdown equivalent; leave as-is
        if tag in ("b", "strong") or node.has_class("ltx_font_bold"):
            core = inner.strip()
            if not core:
                return inner
            lead = inner[:len(inner) - len(inner.lstrip())]
            trail = inner[len(inner.rstrip()):]
            return f"{lead}**{core}**{trail}"
        if tag in ("i", "em") or node.has_class("ltx_emph") or node.has_class("ltx_font_italic"):
            core = inner.strip()
            if not core:
                return inner
            lead = inner[:len(inner) - len(inner.lstrip())]
            trail = inner[len(inner.rstrip()):]
            return f"{lead}*{core}*{trail}"
        if tag == "s" or tag == "del" or node.has_class("ltx_strike"):
            core = inner.strip()
            if not core:
                return inner
            return f"~~{core}~~"
        if tag == "sup":
            return f"^{inner}^"
        if tag == "sub":
            return f"~{inner}~"
        if node.has_class("ltx_note") and node.has_class("ltx_role_footnote"):
            return self.footnote(node)
        if node.has_class("ltx_note_mark") or node.has_class("ltx_note_outer"):
            # The footnote() handler consumes the whole ltx_note; bare marks
            # surfaced elsewhere we just render their text.
            return inner

        # Drop equation-only structural wrappers when they appear inline.
        if node.has_class("ltx_eqn_table"):
            return inner

        return inner

    # ---- specific elements ----

    def link(self, node: Node) -> str:
        href = node.get("href", "")
        text = "".join(self.inline(c) for c in node.children)
        text = squeeze(text)
        # ltx_ref crossrefs sometimes carry a trailing "˜" before the number;
        # the user only sees "Fig. 4", so just keep the text and drop the link
        # when href is an in-document anchor (#S3.F4 etc.).
        if href.startswith("#"):
            return text
        if not text:
            text = href
        if not href:
            return text
        return f"[{text}]({href})"

    def math(self, node: Node) -> str:
        alt = node.get("alttext", "").strip()
        display = node.get("display", "inline")
        if not alt:
            # No alttext: emit literal text as last resort
            alt = node.text().strip()
            if not alt:
                return ""
        if display == "block":
            return f"\n$$\n{alt}\n$$\n"
        # Inline: collapse newlines, ensure single spaces around delimiters
        alt = re.sub(r"\s+", " ", alt).strip()
        return f"${alt}$"

    def display_equation(self, node: Node) -> str:
        # ltx_equation usually wraps a <table class=ltx_eqn_table> with one math.
        ms = node.find_all(lambda n: n.tag == "math")
        if not ms:
            return ""
        # Pick the first display=block math, else fall through to inline join.
        for m in ms:
            if m.get("display") == "block":
                alt = m.get("alttext", "").strip()
                return f"\n$$\n{alt}\n$$\n\n"
        alt = ms[0].get("alttext", "").strip()
        return f"\n$$\n{alt}\n$$\n\n"

    def list_block(self, node: Node, ordered: bool, depth: int = 0) -> str:
        out = []
        idx = 1
        for c in node.children:
            if c.text_node() or not (c.tag == "li" or c.has_class("ltx_item")):
                continue
            marker = f"{idx}." if ordered else "-"
            indent = "  " * depth
            buf = []
            sub = []
            for cc in c.children:
                if cc.text_node():
                    buf.append(cc.attrs.get("_t", ""))
                    continue
                # LaTeXML emits a <span class="ltx_tag">1.</span> or "•" inside each
                # <li> — drop it, our generated marker replaces it.
                if cc.has_class("ltx_tag"):
                    continue
                if cc.tag in ("ul", "ol") or cc.has_class("ltx_itemize") or cc.has_class("ltx_enumerate"):
                    sub.append(self.list_block(
                        cc, ordered=(cc.tag == "ol" or cc.has_class("ltx_enumerate")),
                        depth=depth + 1))
                    continue
                if cc.has_class("ltx_para") or cc.tag == "p" or cc.has_class("ltx_p"):
                    buf.append(self.inline(cc))
                else:
                    buf.append(self.inline(cc))
            text = squeeze("".join(buf))
            out.append(f"{indent}{marker} {text}\n")
            for s in sub:
                out.append(s)
            idx += 1
        return "".join(out)

    def figure(self, node: Node) -> str:
        # Find first <img> and collect caption from <figcaption>.
        imgs = node.find_all(lambda n: n.tag == "img")
        # Tables-as-figures
        tables = [c for c in node.find_all(lambda n: n.tag == "table") if c.has_class("ltx_tabular")]
        cap_node = None
        for c in node.find_all(lambda n: n.tag == "figcaption" or n.has_class("ltx_caption")):
            cap_node = c
            break
        cap = squeeze(self.inline(cap_node)) if cap_node else ""

        if tables and not imgs:
            md = self.table(tables[0])
            if cap:
                md += f"\n*{cap}*\n"
            return "\n" + md + "\n"

        out = []
        for img in imgs:
            src = img.get("src", "")
            alt = img.get("alt", "")
            if not src:
                continue
            local = self.download_image(src)
            out.append(f"\n![{alt}]({local})\n")
        if cap:
            out.append(f"\n*{cap}*\n\n")
        return "".join(out)

    def image_inline(self, node: Node) -> str:
        src = node.get("src", "")
        alt = node.get("alt", "")
        if not src:
            return ""
        local = self.download_image(src)
        return f"![{alt}]({local})"

    def table(self, node: Node) -> str:
        """Render a <table class=ltx_tabular> as GFM. Bail out (return raw text)
        if any row has rowspan/colspan or shape mismatches."""
        rows = []
        for tr in node.find_all(lambda n: n.tag == "tr"):
            cells = []
            for cell in tr.children:
                if cell.text_node():
                    continue
                if cell.tag not in ("td", "th"):
                    continue
                if cell.get("rowspan") or cell.get("colspan"):
                    return self._table_fallback(node)
                txt = squeeze(self.inline(cell))
                txt = txt.replace("|", "\\|").replace("\n", " ")
                cells.append(txt)
            if cells:
                rows.append(cells)
        if not rows:
            return ""
        n = max(len(r) for r in rows)
        if any(len(r) != n for r in rows):
            return self._table_fallback(node)
        # Use first row as header; if it doesn't look bold-ish, fabricate one.
        header = rows[0]
        body = rows[1:]
        head_line = "| " + " | ".join(header) + " |"
        sep_line = "| " + " | ".join(["---"] * n) + " |"
        body_lines = ["| " + " | ".join(r) + " |" for r in body]
        return "\n".join([head_line, sep_line, *body_lines]) + "\n"

    def _table_fallback(self, node: Node) -> str:
        sys.stderr.write("[!] complex table dropped to flat text\n")
        return squeeze(self.inline(node)) + "\n"

    def bibliography(self, node: Node) -> str:
        items = node.find_all(lambda n: n.has_class("ltx_bibitem"))
        if not items:
            return ""
        out = ["\n## References\n\n"]
        for i, it in enumerate(items, 1):
            txt = squeeze(self.inline(it))
            if txt:
                out.append(f"{i}. {txt}\n")
        out.append("\n")
        return "".join(out)

    def code_block(self, node: Node) -> str:
        # Strip any embedded ltx_picture SVG noise — keep ltx_listing text spans only.
        listings = node.find_all(lambda n: n.has_class("ltx_listing") and n.tag != "code")
        body = ""
        if listings:
            body = "\n".join(squeeze_lines(l.text()) for l in listings)
        else:
            body = node.text()
        body = body.rstrip()
        if not body:
            return ""
        return f"\n```\n{body}\n```\n\n"

    def footnote(self, node: Node) -> str:
        n = len(self.footnotes) + 1
        # Body = content of ltx_note_content. Strip the leading marker (a
        # <sup class="ltx_note_mark">N</sup> followed by a <span class="ltx_tag">N</span>).
        content_nodes = node.find_all(lambda x: x.has_class("ltx_note_content"))
        body_md = ""
        if content_nodes:
            cn = content_nodes[0]
            parts = []
            for c in cn.children:
                if c.text_node():
                    parts.append(c.attrs.get("_t", ""))
                    continue
                if c.has_class("ltx_note_mark") or c.has_class("ltx_tag"):
                    continue
                parts.append(self.inline(c))
            body_md = squeeze("".join(parts))
        # Drop any stray leading digit run (covers footnote markers we missed)
        body_md = re.sub(r"^[\s\d]+", "", body_md)
        self.footnotes.append((n, body_md))
        return f"[^{n}]"

    # ---- image download ----

    def download_image(self, src: str) -> str:
        """Resolve src against the html base, download, return relative path."""
        url = urllib.parse.urljoin(self.base, src)
        # Filename: namespace by paper id + sanitized basename to avoid collisions
        basename = src.rsplit("/", 1)[-1].split("?")[0] or "image"
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", basename)
        fname = f"{self.page_id}_{safe}"
        self.img_dir.mkdir(parents=True, exist_ok=True)
        dest = self.img_dir / fname
        if not dest.exists():
            try:
                data = fetch(url, binary=True)
                dest.write_bytes(data)
            except Exception as e:
                sys.stderr.write(f"  download failed for {fname}: {e}\n")
                return url
        return f"images/{fname}"


# --- helpers -----------------------------------------------------------------

def squeeze(s: str) -> str:
    """Collapse runs of whitespace to single spaces, trim ends."""
    return re.sub(r"\s+", " ", s).strip()


def squeeze_lines(s: str) -> str:
    return "\n".join(line.rstrip() for line in s.splitlines() if line.strip())


# --- main --------------------------------------------------------------------

def main():
    if len(sys.argv) < 2:
        print(__doc__, file=sys.stderr)
        sys.exit(1)
    arg = sys.argv[1]
    parent_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(".")
    parent_dir.mkdir(parents=True, exist_ok=True)

    aid, html_url = resolve_id(arg)
    sys.stderr.write(f"[+] id={aid}\n[+] url={html_url}\n")

    src = fetch(html_url)
    if "Article identifier not recognized" in src or len(src) < 2000:
        sys.exit(f"[x] arxiv html unavailable for {aid}; try the PDF instead.")

    root = parse_html(src)

    # Extract title for the folder name
    article = root.find_all(lambda n: n.tag == "article" and n.has_class("ltx_document"))
    if article:
        title_nodes = article[0].find_all(
            lambda n: n.tag == "h1" and n.has_class("ltx_title_document"))
    else:
        title_nodes = []
    if title_nodes:
        title = squeeze("".join(title_nodes[0].itertext()))
    else:
        # Fall back to <title>
        ts = root.find_all(lambda n: n.tag == "title")
        title = squeeze(ts[0].text()) if ts else aid
    safe = re.sub(r"[^\w一-鿿 -]", "", title).strip() or aid
    page_dir = parent_dir / safe
    page_dir.mkdir(parents=True, exist_ok=True)
    img_dir = page_dir / "images"

    rend = Renderer(html_base=html_url, img_dir=img_dir, page_id=aid)
    md = rend.render(root)
    md = f"<!-- arxiv: {aid} | source: {html_url} -->\n\n" + md

    out_file = page_dir / "index.md"
    out_file.write_text(md, encoding="utf-8")
    sys.stderr.write(f"[✓] wrote {out_file}\n")

    # Reuse fit_images.py from the sibling notion-grab skill if present, else
    # the colocated copy. Both have identical behavior.
    here = Path(__file__).parent
    candidates = [
        here / "fit_images.py",
        here.parent / "notion-grab" / "fit_images.py",
    ]
    fit = next((p for p in candidates if p.exists()), None)
    if fit and DEFAULT_DISPLAY_WIDTH:
        try:
            r = subprocess.run(
                [sys.executable, str(fit), str(page_dir),
                 "--width", str(DEFAULT_DISPLAY_WIDTH)],
                capture_output=True, text=True, timeout=60,
            )
            for line in r.stdout.splitlines():
                if line.startswith("[fit]") or line.startswith("[md]"):
                    sys.stderr.write(f"{line}\n")
            if r.returncode != 0:
                sys.stderr.write(f"[fit] non-zero exit; stderr:\n{r.stderr}\n")
        except Exception as e:
            sys.stderr.write(f"[fit] skipped: {e}\n")

    print(out_file)


if __name__ == "__main__":
    main()