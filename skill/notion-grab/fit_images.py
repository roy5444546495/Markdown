#!/usr/bin/env python3
"""
Rewrite wide image references in markdown files as HTML <img> tags with a
display-width attribute, so they render at a comfortable size without losing
the original high-resolution file.

Strategy:
    - Walk a folder tree.
    - For every .md file, find ![alt](images/foo.ext) references.
    - Read the referenced image's pixel width (Pillow if available; otherwise
      fall back to a tiny stdlib sniffer for PNG/JPEG dimensions).
    - If the image's natural width > display_width, rewrite the reference as:
          <img src="images/foo.ext" alt="alt" width="600" />
      (preserves alt text, keeps the file untouched, just constrains rendering).
    - Smaller images are left as-is — they fit naturally already.

This is idempotent: re-running it on a file that already has <img width="..."> tags
won't change them, and it skips already-narrow images.

Usage:
    python3 fit_images.py <folder> [--width N]
"""
import argparse
import re
import struct
import sys
from pathlib import Path


def png_size(path):
    """Read PNG width/height from the IHDR chunk. Returns (w,h) or None."""
    try:
        with open(path, "rb") as f:
            head = f.read(24)
        if head[:8] != b"\x89PNG\r\n\x1a\n":
            return None
        w, h = struct.unpack(">II", head[16:24])
        return w, h
    except Exception:
        return None


def jpeg_size(path):
    """Walk JPEG markers to find SOFn frame and read width/height."""
    try:
        with open(path, "rb") as f:
            data = f.read()
        if data[:2] != b"\xff\xd8":
            return None
        i = 2
        while i < len(data) - 9:
            if data[i] != 0xFF:
                i += 1
                continue
            marker = data[i + 1]
            i += 2
            if marker in (0xD8, 0xD9):  # SOI / EOI
                continue
            if marker == 0xDA:  # SOS
                break
            seg_len = struct.unpack(">H", data[i:i+2])[0]
            # SOF0..SOF3, SOF5..SOF7, SOF9..SOF11, SOF13..SOF15
            if marker in (0xC0, 0xC1, 0xC2, 0xC3,
                          0xC5, 0xC6, 0xC7,
                          0xC9, 0xCA, 0xCB,
                          0xCD, 0xCE, 0xCF):
                h = struct.unpack(">H", data[i+3:i+5])[0]
                w = struct.unpack(">H", data[i+5:i+7])[0]
                return w, h
            i += seg_len
    except Exception:
        return None
    return None


def gif_size(path):
    try:
        with open(path, "rb") as f:
            head = f.read(10)
        if head[:6] not in (b"GIF87a", b"GIF89a"):
            return None
        w, h = struct.unpack("<HH", head[6:10])
        return w, h
    except Exception:
        return None


def image_width(path: Path):
    """Return image pixel width, or None if unreadable."""
    ext = path.suffix.lower()
    sniffer = {
        ".png": png_size,
        ".jpg": jpeg_size,
        ".jpeg": jpeg_size,
        ".gif": gif_size,
    }.get(ext)
    if sniffer:
        size = sniffer(path)
        if size:
            return size[0]
    # Fallback to Pillow for anything else (webp etc.)
    try:
        from PIL import Image
        with Image.open(path) as img:
            return img.size[0]
    except Exception:
        return None


# Match a markdown image: ![alt](path)
# - alt may contain any chars except newline
# - path must NOT be a URL (we only act on relative refs to images/ on disk)
MD_IMG = re.compile(r"!\[([^\]]*)\]\((?!https?://)([^)\s]+)\)")


def rewrite_md(md_path: Path, display_width: int):
    """Rewrite wide image refs in one markdown file. Returns (n_rewritten, n_kept)."""
    text = md_path.read_text(encoding="utf-8")
    base_dir = md_path.parent
    rewritten = kept = 0

    def sub(m):
        nonlocal rewritten, kept
        alt, rel = m.group(1), m.group(2)
        img_path = (base_dir / rel).resolve()
        if not img_path.exists():
            kept += 1
            return m.group(0)
        w = image_width(img_path)
        if w is None or w <= display_width:
            kept += 1
            return m.group(0)
        rewritten += 1
        # HTML-escape alt's quotes; keep everything else
        alt_safe = alt.replace('"', "&quot;")
        return f'<img src="{rel}" alt="{alt_safe}" width="{display_width}" />'

    new = MD_IMG.sub(sub, text)
    if new != text:
        md_path.write_text(new, encoding="utf-8")
    return rewritten, kept


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--width", type=int, default=600,
                   help="display width (px) for images wider than this")
    args = p.parse_args()

    if not args.folder.exists():
        sys.exit(f"folder not found: {args.folder}")

    md_files = sorted(args.folder.rglob("*.md"))
    if not md_files:
        print("no markdown files found")
        return

    total_r = total_k = 0
    for md in md_files:
        r, k = rewrite_md(md, args.width)
        total_r += r
        total_k += k
        if r:
            print(f"[fit] {r} wide → narrow, {k} small kept  {md.relative_to(args.folder)}")
    print(f"[md] total: {total_r} images set to width={args.width}, {total_k} left as-is")


if __name__ == "__main__":
    main()