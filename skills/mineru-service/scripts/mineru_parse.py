#!/usr/bin/env python3
"""Call the MinerU 4.0 service (/file_parse) and return parsed content.

Stdlib-only so it runs inside any agent sandbox. Points at the new3.py
deployment (default http://127.0.0.1:7434, override with --url or
MINERU_SERVICE_URL).

Usage:
  mineru_parse.py FILE [--tier standard] [--pages 3-10] [--json] [--out DIR]
  mineru_parse.py --check

Exit codes: 0 ok, 1 service/parse error, 2 usage error.
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import sys
import urllib.error
import urllib.request
import uuid
from typing import Any

DEFAULT_URL = os.environ.get("MINERU_SERVICE_URL", "http://127.0.0.1:7434")

# Skill-facing tier -> /file_parse 3.x form fields (server-side mapping in new3.py:
# pipeline->basic, vlm-*->standard, effort=high->advanced).
TIER_TO_FORM: dict[str, dict[str, str]] = {
    "basic": {"backend": "pipeline"},
    "standard": {"backend": "vlm-engine"},
    "advanced": {"backend": "vlm-engine", "effort": "high"},
}

SUPPORTED_EXTENSIONS = frozenset(
    {
        ".pdf", ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff", ".tif", ".jp2",
        ".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx", ".rtf",
        ".odt", ".ods", ".odp", ".epub", ".ofd", ".html", ".htm", ".shtml", ".mhtml", ".mht", ".csv", ".tsv",
    }
)
PLAIN_TEXT_EXTENSIONS = frozenset({".txt", ".md", ".markdown", ".rst", ".tex"})


def http_json(method: str, url: str, data: bytes | None = None, timeout: float = 600.0) -> dict[str, Any]:
    req = urllib.request.Request(url, data=data, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            parsed = {"success": False, "message": body}
        return {"__http_status__": exc.code, **parsed}


def build_multipart(path: str, fields: dict[str, str]) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts: list[bytes] = []
    for key, value in fields.items():
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode()
        )
    filename = os.path.basename(path)
    mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n"
        f"Content-Type: {mime}\r\n\r\n".encode()
    )
    with open(path, "rb") as fh:
        parts.append(fh.read())
    parts.append(f"\r\n--{boundary}--\r\n".encode())
    return b"".join(parts), boundary


def parse_pages(value: str) -> tuple[int, int]:
    """1-based inclusive 'A-B'/'A' -> 0-based (start_page_id, end_page_id)."""
    if "-" in value:
        left, right = value.split("-", 1)
        return int(left) - 1, int(right) - 1
    page = int(value)
    return page - 1, page - 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Parse a document via the MinerU 4.0 /file_parse service.")
    parser.add_argument("file", nargs="?", help="Path to the document to parse")
    parser.add_argument("--url", default=DEFAULT_URL, help=f"Service base URL (default {DEFAULT_URL})")
    parser.add_argument("--tier", choices=sorted(TIER_TO_FORM), default="standard",
                        help="Parsing tier: basic (fast, no VLM) / standard (default) / advanced")
    parser.add_argument("--pages", default="", help="1-based page range for PDF/images, e.g. 1-10 or 4")
    parser.add_argument("--parse-method", choices=["auto", "txt", "ocr"], default="auto")
    parser.add_argument("--out", default="", help="Write <name>.md and images/ into this directory")
    parser.add_argument("--json", action="store_true", help="Print the raw service JSON response")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--check", action="store_true", help="Check service health and exit")
    args = parser.parse_args()

    if args.check:
        try:
            status = http_json("GET", args.url.rstrip("/") + "/health", timeout=10)
        except (urllib.error.URLError, OSError) as exc:
            print(f"service unreachable at {args.url}: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(status, ensure_ascii=False))
        return 0

    if not args.file:
        parser.error("file is required unless --check")
    if not os.path.isfile(args.file):
        print(f"file not found: {args.file} (ask the user for a readable path)", file=sys.stderr)
        return 2
    ext = os.path.splitext(args.file)[1].lower()
    if ext in PLAIN_TEXT_EXTENSIONS:
        print(f"{ext} is plain text; read the file directly instead of parsing", file=sys.stderr)
        return 2
    if ext not in SUPPORTED_EXTENSIONS:
        print(f"unsupported format {ext}; see skill's supported inputs table", file=sys.stderr)
        return 2

    fields = dict(TIER_TO_FORM[args.tier])
    fields["parse_method"] = args.parse_method
    fields["return_md"] = "true"
    fields["return_content_list"] = "true"
    fields["return_middle_json"] = "false"
    fields["return_images"] = "true"
    fields["inline_images"] = "false"
    if args.pages:
        try:
            start, end = parse_pages(args.pages)
        except ValueError:
            print(f"invalid --pages {args.pages!r}; use 'A' or 'A-B' (1-based)", file=sys.stderr)
            return 2
        fields["start_page_id"] = str(start)
        fields["end_page_id"] = str(end)

    body, boundary = build_multipart(args.file, fields)
    req = urllib.request.Request(
        args.url.rstrip("/") + "/file_parse",
        data=body,
        method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        print(f"parse failed with HTTP {exc.code}: {raw[:2000]}", file=sys.stderr)
        return 1
    except (urllib.error.URLError, OSError) as exc:
        print(f"service unreachable at {args.url}: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(payload, ensure_ascii=False))
        return 0

    results = payload.get("results") or {}
    if not results:
        print(f"empty results: {json.dumps(payload, ensure_ascii=False)[:2000]}", file=sys.stderr)
        return 1
    name, data = next(iter(results.items()))
    markdown = data.get("markdown") or data.get("md_content") or ""
    images: dict[str, str] = data.get("images") or payload.get("images") or {}

    if args.out:
        os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
        md_path = os.path.join(args.out, f"{name}.md")
        with open(md_path, "w", encoding="utf-8") as fh:
            fh.write(markdown)
        for img_name, data_uri in images.items():
            try:
                raw = base64.b64decode(data_uri.split(",", 1)[1])
            except (ValueError, IndexError):
                continue
            with open(os.path.join(args.out, "images", os.path.basename(img_name)), "wb") as fh:
                fh.write(raw)
        content_list = data.get("content_list")
        if content_list:
            with open(os.path.join(args.out, f"{name}_content_list.json"), "w", encoding="utf-8") as fh:
                fh.write(content_list if isinstance(content_list, str) else json.dumps(content_list, ensure_ascii=False))
        print(md_path)
    else:
        sys.stdout.write(markdown)
        if images and not markdown:
            print(f"[warn] markdown empty but {len(images)} images returned", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
