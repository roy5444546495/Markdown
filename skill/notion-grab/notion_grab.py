#!/usr/bin/env python3
"""
Grab a public Notion page (publish-to-web URL) and convert to markdown.

Usage:
    python3 notion_grab.py <notion_public_url> [output_dir]

What it does:
    - Resolves page id + space id from the URL.
    - Pages through the anonymous loadPageChunk API to fetch every block.
    - Resolves ‣ page-mention placeholders to their real URLs (external_object_instance).
    - Signs every attachment URL via getSignedFileUrls and downloads images to ./images/.
    - Renders blocks to GitHub-flavored markdown (headings, lists, todos, code, quote,
      callout, toggle, divider, equation, bookmark, image).
    - Repairs misplaced bold/italic markers around whitespace edges.

No Notion API token required — works on any page that has been "Published to web".
"""
import json
import os
import re
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

# Display width (px) for the <img> tags written next to wide images. The image
# files themselves are kept full-resolution — clarity should never be lost,
# only screen real estate. 0 disables the post-process step entirely.
DEFAULT_DISPLAY_WIDTH = int(os.environ.get("NOTION_GRAB_DISPLAY_WIDTH", "600"))


def post(host, path, payload):
    req = urllib.request.Request(
        f"{host}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def parse_url(url):
    """Return (host, page_id) for a Notion public URL.

    Handles two URL shapes:
      - Standard: .../<title>-<32hex>?... → page id is the trailing 32-hex run.
      - Short alias: .../<word>            → fetch the rendered HTML and pull the
        first UUID it references; that's the page id.
    """
    u = urllib.parse.urlparse(url)
    host = f"{u.scheme}://{u.netloc}"
    last = u.path.rstrip("/").split("/")[-1]
    m = re.search(r"([0-9a-f]{32})", last)
    if m:
        raw = m.group(1)
        return host, f"{raw[0:8]}-{raw[8:12]}-{raw[12:16]}-{raw[16:20]}-{raw[20:32]}"
    # Short alias: pull the page id out of the rendered HTML
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        html = r.read().decode("utf-8", errors="replace")
    m = re.search(r"\"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\"", html)
    if not m:
        raise ValueError(f"Could not resolve page id from URL: {url}")
    return host, m.group(1)


def load_all_blocks(host, page_id):
    blocks = {}
    space_id = None
    cursor = {"stack": []}
    chunk = 0
    while True:
        data = post(host, "/api/v3/loadPageChunk", {
            "pageId": page_id, "limit": 100, "cursor": cursor,
            "chunkNumber": chunk, "verticalColumns": False,
        })
        for bid, rec in data.get("recordMap", {}).get("block", {}).items():
            v = rec.get("value", {}).get("value") or rec.get("value")
            if v:
                blocks[bid] = v
                space_id = space_id or rec.get("spaceId") or rec.get("value", {}).get("spaceId")
        cursor = data.get("cursor", {})
        if not cursor.get("stack"):
            break
        chunk += 1
    return blocks, space_id


def resolve_eois(host, blocks, space_id):
    """Resolve all 'eoi' (external_object_instance) ids referenced from rich text -> {id: url}."""
    eoi_ids = set()
    for v in blocks.values():
        for prop in (v.get("properties") or {}).values():
            for seg in prop:
                if len(seg) > 1 and seg[1]:
                    for ann in seg[1]:
                        if ann and ann[0] == "eoi" and len(ann) > 1:
                            eoi_ids.add(ann[1])
    if not eoi_ids:
        return {}
    requests = [{"pointer": {"table": "block", "id": i, "spaceId": space_id}, "version": -1}
                for i in eoi_ids]
    data = post(host, "/api/v3/syncRecordValuesSpace", {"requests": requests})
    out = {}
    for bid, rec in data.get("recordMap", {}).get("block", {}).items():
        v = rec.get("value", {}).get("value") or rec.get("value")
        if not v:
            continue
        url = (v.get("format") or {}).get("original_url")
        if url:
            out[bid] = url
    return out


def sign_and_download_image(host, src, block_id, out_dir):
    """Sign an attachment URL and download it; return local relative path.

    Notion attachment URL shape: `attachment:<file_uuid>:<original_filename>`.
    The same original filename (e.g. "image.png") is used by many blocks, so we
    must namespace by file_uuid to avoid silent overwrite collisions.
    """
    try:
        data = post(host, "/api/v3/getSignedFileUrls", {
            "urls": [{"url": src, "permissionRecord": {"table": "block", "id": block_id}}]
        })
        signed = data["signedUrls"][0]
    except Exception as e:
        sys.stderr.write(f"  sign failed for {src[:60]}: {e}\n")
        return src

    # Parse attachment:<uuid>:<original_name>
    parts = src.split(":", 2)
    file_uuid = parts[1] if len(parts) >= 3 else block_id
    raw_name = parts[2] if len(parts) >= 3 else src.rsplit("/", 1)[-1]
    raw_name = raw_name.split("/")[-1].split("?")[0]
    # extension comes from the original name; fall back to .bin
    ext = ""
    if "." in raw_name:
        ext = "." + raw_name.rsplit(".", 1)[-1].lower()
        ext = re.sub(r"[^a-z0-9.]", "", ext)[:6] or ".bin"
    else:
        ext = ".bin"
    safe_uuid = re.sub(r"[^A-Za-z0-9-]", "", file_uuid) or block_id
    fname = f"{safe_uuid}{ext}"

    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / fname
    if not dest.exists():
        try:
            req = urllib.request.Request(signed, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
                f.write(r.read())
        except Exception as e:
            sys.stderr.write(f"  download failed for {fname}: {e}\n")
            return signed
    return f"images/{fname}"


def rich_text(rt, eoi_map):
    """Notion rich-text array → markdown inline. Repairs bold edge whitespace."""
    if not rt:
        return ""
    out = []
    for seg in rt:
        if not seg:
            continue
        text = seg[0]
        anns = seg[1] if len(seg) > 1 else []
        bold = ital = code = strike = False
        link = None
        eoi = None
        lm_url = None
        lm_title = None
        for a in anns or []:
            tag = a[0]
            if tag == "b": bold = True
            elif tag == "i": ital = True
            elif tag == "c": code = True
            elif tag == "s": strike = True
            elif tag == "a" and len(a) > 1: link = a[1]
            elif tag == "eoi" and len(a) > 1: eoi = a[1]
            elif tag == "lm" and len(a) > 1 and isinstance(a[1], dict):
                lm_url = a[1].get("href")
                lm_title = a[1].get("title")

        # ‣ placeholder → resolved URL (eoi external object, or lm link mention)
        if text == "‣":
            url = eoi_map.get(eoi) if eoi else None
            url = url or lm_url
            if url:
                label = lm_title or url
                out.append(f"[{label}]({url})")
                continue

        # Repair: don't wrap pure whitespace with formatting; move spaces outside.
        m = re.match(r"^(\s*)(.*?)(\s*)$", text, flags=re.S)
        lead, core, trail = m.group(1), m.group(2), m.group(3)
        if not core:
            out.append(text)
            continue
        if code: core = f"`{core}`"
        if bold: core = f"**{core}**"
        if ital: core = f"*{core}*"
        if strike: core = f"~~{core}~~"
        if link: core = f"[{core}]({link})"
        out.append(lead + core + trail)
    return "".join(out)


def render(block_id, blocks, eoi_map, host, img_dir, depth=0, seen=None):
    seen = seen or set()
    if block_id in seen:
        return ""
    seen.add(block_id)
    b = blocks.get(block_id)
    if not b:
        return ""
    btype = b.get("type", "")
    props = b.get("properties", {}) or {}
    title = rich_text(props.get("title", []), eoi_map)
    indent = "  " * depth
    out = []

    if btype == "page":
        out.append(f"# {title}\n\n")
    elif btype == "header":
        out.append(f"\n## {title}\n\n")
    elif btype == "sub_header":
        out.append(f"\n### {title}\n\n")
    elif btype == "sub_sub_header":
        out.append(f"\n#### {title}\n\n")
    elif btype == "text":
        out.append(f"{indent}{title}\n\n" if title else "\n")
    elif btype == "bulleted_list":
        out.append(f"{indent}- {title}\n")
    elif btype == "numbered_list":
        out.append(f"{indent}1. {title}\n")
    elif btype == "to_do":
        checked = (props.get("checked") or [["No"]])[0][0] == "Yes"
        out.append(f"{indent}- [{'x' if checked else ' '}] {title}\n")
    elif btype == "quote":
        out.append(f"\n> {title}\n\n")
    elif btype == "callout":
        out.append(f"\n> 💡 {title}\n\n")
    elif btype == "code":
        lang = (props.get("language") or [["text"]])[0][0].lower().replace(" ", "")
        raw = (props.get("title") or [[""]])[0][0]  # raw, no inline formatting
        out.append(f"\n```{lang}\n{raw}\n```\n\n")
    elif btype == "divider":
        out.append("\n---\n\n")
    elif btype == "image":
        fmt = b.get("format") or {}
        src = fmt.get("display_source") or (props.get("source") or [[""]])[0][0]
        cap = (props.get("title") or [[""]])[0][0]
        if src.startswith("attachment:"):
            src = sign_and_download_image(host, src, block_id, img_dir)
        out.append(f"\n![{cap}]({src})\n\n")
    elif btype == "bookmark":
        link = (props.get("link") or [[""]])[0][0]
        out.append(f"\n[{title or link}]({link})\n\n")
    elif btype == "equation":
        raw = (props.get("title") or [[""]])[0][0]
        out.append(f"\n$$\n{raw}\n$$\n\n")
    elif btype == "toggle":
        out.append(f"\n<details><summary>{title}</summary>\n\n")
    else:
        if title:
            out.append(f"{indent}{title}\n\n")

    # children — bump depth only for list-like containers
    bump = btype in ("bulleted_list", "numbered_list", "to_do", "toggle")
    for cid in b.get("content", []) or []:
        out.append(render(cid, blocks, eoi_map, host, img_dir,
                          depth + 1 if bump else depth, seen))

    if btype == "toggle":
        out.append("\n</details>\n\n")
    return "".join(out)


def main():
    if len(sys.argv) < 2:
        print(__doc__, file=sys.stderr)
        sys.exit(1)
    url = sys.argv[1]
    parent_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(".")
    parent_dir.mkdir(parents=True, exist_ok=True)

    host, page_id = parse_url(url)
    sys.stderr.write(f"[+] host={host}\n[+] page_id={page_id}\n")

    blocks, space_id = load_all_blocks(host, page_id)
    sys.stderr.write(f"[+] loaded {len(blocks)} blocks (space {space_id})\n")

    eoi_map = resolve_eois(host, blocks, space_id) if space_id else {}
    sys.stderr.write(f"[+] resolved {len(eoi_map)} page mentions\n")

    # Each page gets its own folder: <parent>/<safe-title>/{index.md, images/}
    page = blocks.get(page_id, {})
    title = ((page.get("properties") or {}).get("title") or [["Untitled"]])[0][0]
    safe = re.sub(r"[^\w一-鿿 -]", "", title).strip() or "Untitled"
    page_dir = parent_dir / safe
    page_dir.mkdir(parents=True, exist_ok=True)
    img_dir = page_dir / "images"

    md = render(page_id, blocks, eoi_map, host, img_dir)
    md = re.sub(r"\n{3,}", "\n\n", md)

    out_file = page_dir / "index.md"
    out_file.write_text(md, encoding="utf-8")
    sys.stderr.write(f"[✓] wrote {out_file}\n")

    # Rewrite wide images as <img width="..."> for comfortable rendering.
    # Image files themselves are untouched — only the markdown reference changes.
    fit_script = Path(__file__).parent / "fit_images.py"
    if fit_script.exists() and DEFAULT_DISPLAY_WIDTH:
        try:
            r = subprocess.run(
                [sys.executable, str(fit_script), str(page_dir),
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