#!/usr/bin/env python
"""mcp_server.py - MCP adapter for the MinerU 4.x self-hosted services.

The services it fronts:
  new3.py           synchronous parse API   POST /v2/parse/file        (:7434)
  mineru-api        official task API       POST /v1/tasks             (:7436)
  mineru server     Doclib (document library, UDS)                     (lazy import)

MCP clients speak JSON-RPC tools; this process declares the tools, forwards
each call over HTTP (or the Doclib client) and returns text/JSON. The Doclib
tools import ``mineru`` lazily, so parse tools keep working on any machine that
can reach the parse service.

Input coverage is the full community set (29 extensions):
  PDF                          pdf
  images                       png jpg jpeg webp gif bmp tiff tif jp2
  Word / PowerPoint / Excel    doc docx ppt pptx xls xlsx
  Rich text / OpenDocument     rtf odt ods odp
  E-book / Chinese OFD         epub ofd
  Web                          html htm shtml mhtml mht
  Tables                       csv tsv
Output: markdown (default) plus 9 render targets: html, latex,
structured_content, content_list, content_list_v2, docx, epub, pdf.

Transports (same code path, chosen at launch):
  stdio  - local AI clients spawn this as a subprocess:
             python mcp_server.py --transport stdio
  http   - one long-running process shared by several clients:
             python mcp_server.py --transport http --host 127.0.0.1 --port 7435
             endpoint: http://<host>:7435/mcp

Client config (stdio, Trae / Claude Desktop / Cursor style):
  {"mcpServers": {"mineru": {
      "command": "/path/to/python",
      "args": ["/data-shunhong/mineru/mcp_server.py", "--transport", "stdio"],
      "env": {"MINERU_SERVICE_URL": "http://127.0.0.1:7434"}}}}

Client config (streamable HTTP):
  {"mcpServers": {"mineru": {"url": "http://<host>:7435/mcp"}}}

Environment / flags:
  MINERU_SERVICE_URL     --base-url       parse service base URL (http://127.0.0.1:7434)
  MINERU_TASK_URL        --task-url       official task API base URL (http://127.0.0.1:7436)
  MINERU_MCP_HOST        --host           HTTP bind host (127.0.0.1)
  MINERU_MCP_PORT        --port           HTTP bind port (7435)
  MINERU_MCP_TIMEOUT     --timeout        per-parse timeout in seconds (600)
  MINERU_MCP_OUTPUT_DIR  --output-dir     where docx/epub/pdf/images are saved (/tmp/mineru-mcp)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import binascii
import json
import mimetypes
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import httpx
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import Field

# Lazy ``mineru`` imports (Doclib tools) must bind the installed package, not a
# repo checkout that happens to contain a mineru/ source tree. Same guard as
# new3.py; harmless when this file runs elsewhere.
_HERE = str(Path(__file__).resolve().parent)
if _HERE not in ("", "/"):
    sys.path[:] = [p for p in sys.path if not p or Path(p).resolve() != Path(_HERE)]

# Full community input set, grouped so the capabilities tool can explain it.
INPUT_CATEGORIES: dict[str, tuple[str, ...]] = {
    "pdf": ("pdf",),
    "image": ("png", "jpg", "jpeg", "webp", "gif", "bmp", "tiff", "tif", "jp2"),
    "office": ("doc", "docx", "ppt", "pptx", "xls", "xlsx"),
    "rich_text_opendocument": ("rtf", "odt", "ods", "odp"),
    "ebook_ofd": ("epub", "ofd"),
    "web": ("html", "htm", "shtml", "mhtml", "mht"),
    "table": ("csv", "tsv"),
}
INPUT_EXTENSIONS = frozenset(ext for group in INPUT_CATEGORIES.values() for ext in group)
PDF_EXTENSIONS = frozenset({"pdf"})

TEXT_FORMATS = frozenset({"html", "latex", "structured_content", "content_list", "content_list_v2"})
BINARY_FORMATS = frozenset({"docx", "epub", "pdf"})
RENDER_FORMATS = TEXT_FORMATS | BINARY_FORMATS
TIERS = ("flash", "basic", "standard", "advanced")
OCR_MODES = ("auto", "txt", "ocr")
RENDER_MODES = ("", "default", "full")
PDF_LAYOUTS = ("", "auto", "original", "reflow")
TASK_OUTPUT_FORMATS = ("default", "docx", "html", "latex")

SERVER_INSTRUCTIONS = (
    "MinerU document parsing on a self-hosted GPU service. parse_document handles one file, "
    "parse_documents several files in one batch, service_capabilities lists every accepted "
    "input type and output format, service_health checks the backend. Input types: PDF; images "
    "(png/jpg/jpeg/webp/gif/bmp/tiff/tif/jp2); Word/PowerPoint/Excel (doc/docx/ppt/pptx/xls/xlsx); "
    "RTF and OpenDocument (rtf/odt/ods/odp); EPUB and OFD; HTML/MHTML (html/htm/shtml/mhtml/mht); "
    "CSV/TSV. Output: Markdown by default, plus html, latex, structured_content, content_list, "
    "content_list_v2, docx, epub, pdf. submit_parse_task/get_parse_task/cancel_parse_task/"
    "download_task_result use the official asynchronous task API. doclib_* tools manage a local "
    "document library (needs `mineru server start`)."
)


@dataclass(frozen=True)
class ServiceConfig:
    base_url: str
    task_url: str
    timeout: float
    output_dir: Path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _error_text(response: httpx.Response) -> str:
    """Render a FastAPI error body (detail) or the service envelope as one line."""
    try:
        body = response.json()
    except ValueError:
        return f"HTTP {response.status_code}: {response.text[:500]}"
    if isinstance(body, dict):
        detail = body.get("detail") or body.get("error") or body.get("message")
        if detail:
            return f"HTTP {response.status_code}: {detail}"
    return f"HTTP {response.status_code}: {json.dumps(body, ensure_ascii=False)[:500]}"


def _check_extension(name: str) -> str:
    """Reject unsupported input before uploading; return the lower-case suffix."""
    suffix = Path(name).suffix.lstrip(".").lower()
    if not suffix:
        raise ToolError(
            "The file name has no extension. The suffix selects the parser. "
            f"Supported: {', '.join(sorted(INPUT_EXTENSIONS))}."
        )
    if suffix not in INPUT_EXTENSIONS:
        raise ToolError(
            f"Unsupported file type '.{suffix}'. Supported input types: "
            f"{', '.join(sorted(INPUT_EXTENSIONS))}."
        )
    return suffix


def _load_source(file_path: str, file_base64: str, filename: str) -> tuple[bytes, str]:
    """Resolve one tool argument pair into (bytes, filename)."""
    has_path = bool(file_path.strip())
    has_base64 = bool(file_base64.strip())
    if has_path == has_base64:
        raise ToolError("Provide exactly one of file_path or file_base64.")
    if has_path:
        path = Path(file_path).expanduser()
        if not path.is_file():
            raise ToolError(f"file_path is not a readable file: {path}")
        _check_extension(path.name)
        return path.read_bytes(), path.name

    name = filename.strip()
    if not Path(name).suffix:
        raise ToolError("filename with an extension is required for file_base64 (the suffix selects the parser).")
    _check_extension(name)
    raw = file_base64.strip()
    if raw.startswith("data:") and "," in raw:
        raw = raw.split(",", 1)[1]
    try:
        return base64.b64decode(raw, validate=True), name
    except (binascii.Error, ValueError) as exc:
        raise ToolError(f"file_base64 is not valid base64: {exc}") from exc


def _text(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


async def _post_files(config: ServiceConfig, sources: list[tuple[bytes, str]], fields: dict[str, str]) -> dict:
    """POST one or more files to /v2/parse/file and return the JSON payload."""
    files = [
        ("file", (name, data, mimetypes.guess_type(name)[0] or "application/octet-stream"))
        for data, name in sources
    ]
    try:
        async with httpx.AsyncClient(timeout=config.timeout) as client:
            response = await client.post(f"{config.base_url}/v2/parse/file", files=files, data=fields)
    except httpx.HTTPError as exc:
        raise ToolError(f"Cannot reach MinerU service at {config.base_url}: {exc}") from exc
    if response.status_code != 200:
        raise ToolError(_error_text(response))
    return response.json()


def _base_fields(
    *,
    tier: str,
    parse_method: str,
    image_analysis: bool,
    page_range: str,
    return_content_list: bool,
    return_middle_json: bool,
    return_model_output: bool,
    return_images: bool,
    render_mode: str,
    asset_base_url: str,
    source_encoding: str,
    inline_images: bool,
) -> dict[str, str]:
    """Map tool arguments to the /v2/parse/file form fields.

    inline_images defaults to false: image references stay as images/... paths
    instead of base64 data URIs, because an LLM cannot read inline blobs but
    would pay their token cost.
    """
    fields = {
        "return_md": "true",
        "image_analysis": "true" if image_analysis else "false",
        "return_content_list": "true" if return_content_list else "false",
        "return_middle_json": "true" if return_middle_json else "false",
        "return_model_output": "true" if return_model_output else "false",
        "return_images": "true" if return_images else "false",
        "inline_images": "true" if inline_images else "false",
    }
    if tier.strip():
        fields["tier"] = tier.strip().lower()
    if parse_method.strip():
        fields["parse_method"] = parse_method.strip().lower()
    if page_range.strip():
        fields["page_range"] = page_range.strip()
    if render_mode.strip():
        fields["render_mode"] = render_mode.strip().lower()
    if asset_base_url.strip():
        fields["asset_base_url"] = asset_base_url.strip()
    if source_encoding.strip():
        fields["source_encoding"] = source_encoding.strip()
    return fields


def _validate_options(
    *,
    tier: str,
    parse_method: str,
    fmt: str,
    render_mode: str,
    pdf_layout: str,
    sources: list[tuple[bytes, str]],
    page_range: str,
) -> None:
    """Fail before upload with a concrete message instead of a server 400."""
    if tier.strip() and tier.strip().lower() not in TIERS:
        raise ToolError(f"Invalid tier '{tier}'. Allowed: {', '.join(TIERS)}.")
    if parse_method.strip() and parse_method.strip().lower() not in OCR_MODES:
        raise ToolError(f"Invalid parse_method '{parse_method}'. Allowed: {', '.join(OCR_MODES)}.")
    if fmt and fmt not in RENDER_FORMATS:
        raise ToolError(f"Invalid format '{fmt}'. Allowed: {', '.join(sorted(RENDER_FORMATS))}.")
    if render_mode.strip() and render_mode.strip().lower() not in RENDER_MODES:
        raise ToolError(f"Invalid render_mode '{render_mode}'. Allowed: default, full.")
    if pdf_layout.strip() and pdf_layout.strip().lower() not in PDF_LAYOUTS:
        raise ToolError(f"Invalid pdf_layout '{pdf_layout}'. Allowed: auto, original, reflow.")
    if pdf_layout.strip() and fmt != "pdf":
        raise ToolError("pdf_layout requires format=pdf.")
    if page_range.strip():
        non_pdf = [name for _, name in sources if Path(name).suffix.lstrip(".").lower() not in PDF_EXTENSIONS]
        if non_pdf:
            raise ToolError(
                "page_range is only supported for PDF files; "
                f"non-PDF input in this call: {', '.join(non_pdf)}. Remove page_range."
            )


def _header(payload: dict) -> str:
    return "\n".join(
        [
            f"backend: {payload.get('backend', '')}",
            f"version: {payload.get('version', '')}",
            f"pages: {payload.get('pages', 0)}",
        ]
    )


def _first_result(payload: dict) -> dict:
    results = payload.get("results")
    if isinstance(results, dict) and results:
        return next(iter(results.values()))
    return {}


def _save_binary(config: ServiceConfig, payload: dict, name: str, fmt: str) -> str:
    encoded = payload.get("format_content_b64")
    if not encoded:
        raise ToolError(f"Service returned no binary content for format={fmt}.")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    path = config.output_dir / f"{Path(name).stem}.{fmt}"
    path.write_bytes(base64.b64decode(encoded))
    return str(path)


def _save_images(config: ServiceConfig, payload: dict, name: str) -> list[str]:
    """Write the returned image map next to binary render targets."""
    images = payload.get("images")
    if not isinstance(images, dict) or not images:
        return []
    target = config.output_dir / "images" / Path(name).stem
    target.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for image_name, data_uri in images.items():
        if not isinstance(data_uri, str) or "," not in data_uri:
            continue
        try:
            target.joinpath(Path(image_name).name).write_bytes(base64.b64decode(data_uri.split(",", 1)[1]))
            saved.append(str(target / Path(image_name).name))
        except (binascii.Error, ValueError, OSError):
            continue
    return saved


def _single_result(
    config: ServiceConfig,
    payload: dict,
    name: str,
    fmt: str,
    *,
    return_content_list: bool,
    return_middle_json: bool,
    return_model_output: bool,
    return_images: bool,
) -> str:
    parts = [_header(payload)]
    markdown = payload.get("markdown")
    parts.extend(["", markdown or "(no text extracted)"])

    if fmt:
        content = payload.get("format_content")
        if isinstance(content, (dict, list)):
            content = json.dumps(content, ensure_ascii=False)
        if isinstance(content, str):
            parts.extend(["", f"===== {fmt} =====", content])
        elif fmt in BINARY_FORMATS:
            parts.extend(["", f"===== {fmt} =====", f"binary output: {_save_binary(config, payload, name, fmt)}"])

    per_file = _first_result(payload)
    if return_content_list:
        value = per_file.get("content_list") or payload.get("content_list")
        if value:
            parts.extend(["", "===== content_list =====", value if isinstance(value, str) else _text(value)])
    if return_middle_json:
        value = per_file.get("middle_json")
        if value:
            parts.extend(["", "===== middle_json =====", value if isinstance(value, str) else _text(value)])
    if return_model_output:
        value = per_file.get("model_output") or payload.get("model_output")
        if value:
            parts.extend(["", "===== model_output =====", value if isinstance(value, str) else _text(value)])
    if return_images:
        saved = _save_images(config, payload, name)
        if saved:
            parts.extend(["", f"===== images ({len(saved)}) =====", "\n".join(saved)])
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


def build_server(config: ServiceConfig, *, host: str, port: int) -> FastMCP:
    """Create the MCP server; tools close over ``config`` instead of globals."""
    server = FastMCP(
        name="mineru",
        instructions=SERVER_INSTRUCTIONS,
        host=host,
        port=port,
        streamable_http_path="/mcp",
    )

    # ---- synchronous parsing -------------------------------------------------

    async def parse_document(
        file_path: Annotated[str, Field(description="Local path to the document. Use this OR file_base64.")] = "",
        file_base64: Annotated[
            str, Field(description="Base64 file content for remote callers. Requires filename. Use this OR file_path.")
        ] = "",
        filename: Annotated[str, Field(description="Original name including extension; required with file_base64.")] = "",
        tier: Annotated[
            str,
            Field(description="Quality tier for PDF/images: flash, basic, standard, advanced. Empty = service default."),
        ] = "",
        parse_method: Annotated[
            str, Field(description="PDF/image OCR mode: auto, txt, ocr. Empty = service default.")
        ] = "",
        image_analysis: Annotated[bool, Field(description="Enable image/chart analysis (VLM tiers).")] = True,
        page_range: Annotated[
            str, Field(description='PDF page ranges, e.g. "1-5,8,r3-r1". Empty = all pages. PDF only.')
        ] = "",
        format: Annotated[
            str,
            Field(
                description=(
                    "Optional render target: html, latex, structured_content, content_list, "
                    "content_list_v2, docx, epub, pdf. Empty = Markdown only."
                )
            ),
        ] = "",
        render_mode: Annotated[
            str, Field(description="Markdown/HTML view: default (merged) or full (per-page). Empty = default.")
        ] = "",
        source_encoding: Annotated[
            str, Field(description="HTML/MHTML only: byte encoding such as gbk/big5. Empty = auto-detect.")
        ] = "",
        asset_base_url: Annotated[
            str, Field(description="Prefix for images/... references in markdown/html/content_list. Empty = relative.")
        ] = "",
        pdf_layout: Annotated[
            str, Field(description="format=pdf only: auto, original, reflow.")
        ] = "",
        include_source_map: Annotated[
            bool, Field(description="format=html only: tag elements with data-docvortex-sources.")
        ] = False,
        inline_images: Annotated[
            bool,
            Field(description="Inline images into Markdown as base64 data URIs. Keep false when feeding an LLM."),
        ] = False,
        return_content_list: Annotated[bool, Field(description="Also return the content_list JSON.")] = False,
        return_middle_json: Annotated[bool, Field(description="Also return the raw middle_json protocol.")] = False,
        return_model_output: Annotated[
            bool, Field(description="Also return the raw pre-postprocess model pages (large).")
        ] = False,
        return_images: Annotated[
            bool, Field(description="Save parsed images to output_dir and list their paths.")
        ] = False,
    ) -> str:
        """Parse one document and return Markdown plus any requested render target."""
        data, name = _load_source(file_path, file_base64, filename)
        fmt = format.strip().lower()
        _validate_options(
            tier=tier,
            parse_method=parse_method,
            fmt=fmt,
            render_mode=render_mode,
            pdf_layout=pdf_layout,
            sources=[(data, name)],
            page_range=page_range,
        )
        fields = _base_fields(
            tier=tier,
            parse_method=parse_method,
            image_analysis=image_analysis,
            page_range=page_range,
            return_content_list=return_content_list,
            return_middle_json=return_middle_json,
            return_model_output=return_model_output,
            return_images=return_images,
            render_mode=render_mode,
            asset_base_url=asset_base_url,
            source_encoding=source_encoding,
            inline_images=inline_images,
        )
        if fmt:
            fields["format"] = fmt
        if pdf_layout.strip():
            fields["pdf_layout"] = pdf_layout.strip().lower()
        if include_source_map:
            fields["include_source_map"] = "true"
        payload = await _post_files(config, [(data, name)], fields)
        return _single_result(
            config,
            payload,
            name,
            fmt,
            return_content_list=return_content_list,
            return_middle_json=return_middle_json,
            return_model_output=return_model_output,
            return_images=return_images,
        )

    async def parse_documents(
        file_paths: Annotated[list[str], Field(description="Local paths to the documents to parse in one batch.")],
        tier: Annotated[
            str,
            Field(description="Quality tier for PDF/images: flash, basic, standard, advanced. Empty = service default."),
        ] = "",
        parse_method: Annotated[
            str, Field(description="PDF/image OCR mode: auto, txt, ocr. Empty = service default.")
        ] = "",
        image_analysis: Annotated[bool, Field(description="Enable image/chart analysis (VLM tiers).")] = True,
        page_range: Annotated[str, Field(description='PDF page ranges, e.g. "1-5,8". PDF only.')] = "",
        render_mode: Annotated[str, Field(description="default or full. Empty = default.")] = "",
        asset_base_url: Annotated[str, Field(description="Prefix for images/... references. Empty = relative.")] = "",
    ) -> str:
        """Parse several documents in one batch and return the concatenated Markdown, each part marked with its source file."""
        if not file_paths:
            raise ToolError("file_paths is empty.")
        sources = [_load_source(path, "", "") for path in file_paths]
        _validate_options(
            tier=tier,
            parse_method=parse_method,
            fmt="",
            render_mode=render_mode,
            pdf_layout="",
            sources=sources,
            page_range=page_range,
        )
        fields = _base_fields(
            tier=tier,
            parse_method=parse_method,
            image_analysis=image_analysis,
            page_range=page_range,
            return_content_list=False,
            return_middle_json=False,
            return_model_output=False,
            return_images=False,
            render_mode=render_mode,
            asset_base_url=asset_base_url,
            source_encoding="",
            inline_images=False,
        )
        payload = await _post_files(config, sources, fields)
        return "\n".join([_header(payload), "", payload.get("markdown") or "(no text extracted)"])

    async def service_capabilities() -> str:
        """List every accepted input type, output format and parse option, plus live service status."""
        result: dict[str, Any] = {
            "input_extensions": sorted(INPUT_EXTENSIONS),
            "input_categories": {key: list(value) for key, value in INPUT_CATEGORIES.items()},
            "input_count": len(INPUT_EXTENSIONS),
            "output_formats": sorted(RENDER_FORMATS),
            "output_text_formats": sorted(TEXT_FORMATS),
            "output_binary_formats": sorted(BINARY_FORMATS),
            "default_output": "markdown",
            "tiers": list(TIERS),
            "ocr_modes": list(OCR_MODES),
            "task_output_formats": list(TASK_OUTPUT_FORMATS),
            "notes": [
                "tier applies to PDF and images; Office/RTF/OpenDocument/EPUB/OFD/HTML/MHTML/CSV/TSV are parsed natively.",
                "page_range applies to PDF only; other formats are parsed as a whole document.",
                "docx, epub and pdf outputs are saved to output_dir and their paths are returned.",
            ],
        }
        try:
            async with httpx.AsyncClient(timeout=min(config.timeout, 30.0)) as client:
                response = await client.get(f"{config.base_url}/health")
            if response.status_code == 200:
                health = response.json()
                result["service"] = {
                    "status": health.get("status"),
                    "version": health.get("version"),
                    "supported_extensions": health.get("supported_extensions"),
                    "formats": health.get("formats"),
                    "vlm_engine": health.get("vlm_engine"),
                    "vlm_server_url": health.get("vlm_server_url"),
                }
            else:
                result["service"] = {"error": _error_text(response)}
        except httpx.HTTPError as exc:
            result["service"] = {"error": f"Cannot reach {config.base_url}: {exc}"}
        return _text(result)

    async def service_health() -> str:
        """Report MinerU service liveness, version, tiers, formats and the active VLM engine."""
        try:
            async with httpx.AsyncClient(timeout=min(config.timeout, 30.0)) as client:
                response = await client.get(f"{config.base_url}/health")
        except httpx.HTTPError as exc:
            raise ToolError(f"Cannot reach MinerU service at {config.base_url}: {exc}") from exc
        if response.status_code != 200:
            raise ToolError(_error_text(response))
        return _text(response.json())

    # ---- official async task API --------------------------------------------

    async def service_task_health() -> str:
        """Report the official task API liveness and supported tiers/models."""
        try:
            async with httpx.AsyncClient(timeout=min(config.timeout, 30.0)) as client:
                response = await client.get(f"{config.task_url}/v1/health")
        except httpx.HTTPError as exc:
            raise ToolError(f"Cannot reach task API at {config.task_url}: {exc}") from exc
        if response.status_code != 200:
            raise ToolError(_error_text(response))
        return _text(response.json())

    async def submit_parse_task(
        file_paths: Annotated[list[str] | None, Field(description="Local paths to submit. Use this OR file_base64.")] = None,
        file_base64: Annotated[
            str, Field(description="Base64 content for a single remote file; requires filename.")
        ] = "",
        filename: Annotated[str, Field(description="Name with extension; required with file_base64.")] = "",
        tier: Annotated[
            str, Field(description="Tier for PDF/images: flash, basic, standard, advanced. Empty = server default.")
        ] = "",
        ocr_mode: Annotated[str, Field(description="PDF/image OCR mode: auto, txt, ocr.")] = "auto",
        page_range: Annotated[str, Field(description="PDF page ranges. Empty = all pages.")] = "",
        output_formats: Annotated[
            list[str] | None,
            Field(description="Task result formats: default, docx, html, latex. Empty = default (zip)."),
        ] = None,
    ) -> str:
        """Submit an asynchronous parse task: creates the task, uploads bytes and returns the task_id."""
        sources: list[tuple[bytes, str]] = []
        if file_paths:
            sources.extend(_load_source(path, "", "") for path in file_paths)
        if file_base64.strip():
            sources.append(_load_source("", file_base64, filename))
        if not sources:
            raise ToolError("Provide file_paths or file_base64.")
        if tier.strip() and tier.strip().lower() not in TIERS:
            raise ToolError(f"Invalid tier '{tier}'. Allowed: {', '.join(TIERS)}.")
        formats = [item.strip().lower() for item in (output_formats or []) if item.strip()]
        invalid = [item for item in formats if item not in TASK_OUTPUT_FORMATS]
        if invalid:
            raise ToolError(f"Invalid output_formats {invalid}. Allowed: {', '.join(TASK_OUTPUT_FORMATS)}.")

        body: dict[str, Any] = {
            "files": [{"file_name": name, "bytes": len(data)} for data, name in sources],
            "ocr_mode": ocr_mode.strip().lower() or "auto",
        }
        if tier.strip():
            body["tier"] = tier.strip().lower()
        if page_range.strip():
            body["page_range"] = page_range.strip()
        if formats:
            body["output_formats"] = formats

        try:
            async with httpx.AsyncClient(timeout=config.timeout) as client:
                created = await client.post(f"{config.task_url}/v1/tasks", json=body)
                if created.status_code != 202:
                    raise ToolError(_error_text(created))
                payload = created.json()
                uploads = 0
                for item, (data, _) in zip(payload.get("files", []), sources):
                    upload = item.get("upload")
                    if not upload:
                        continue
                    response = await client.put(
                        upload["url"],
                        content=data,
                        headers=upload.get("headers") or {"Content-Type": "application/octet-stream"},
                    )
                    if response.status_code not in (200, 201, 202, 204):
                        raise ToolError(_error_text(response))
                    uploads += 1
        except httpx.HTTPError as exc:
            raise ToolError(f"Cannot reach task API at {config.task_url}: {exc}") from exc

        payload["uploaded_files"] = uploads
        return _text(payload)

    async def get_parse_task(
        task_id: Annotated[str, Field(description="Task id returned by submit_parse_task.")],
    ) -> str:
        """Return task status, per-file state and result URLs."""
        try:
            async with httpx.AsyncClient(timeout=min(config.timeout, 60.0)) as client:
                response = await client.get(f"{config.task_url}/v1/tasks/{task_id}")
        except httpx.HTTPError as exc:
            raise ToolError(f"Cannot reach task API at {config.task_url}: {exc}") from exc
        if response.status_code != 200:
            raise ToolError(_error_text(response))
        return _text(response.json())

    async def cancel_parse_task(
        task_id: Annotated[str, Field(description="Task id to cancel.")],
    ) -> str:
        """Cancel a running or waiting parse task; completed files keep their results."""
        try:
            async with httpx.AsyncClient(timeout=min(config.timeout, 60.0)) as client:
                response = await client.post(f"{config.task_url}/v1/tasks/{task_id}/cancel")
        except httpx.HTTPError as exc:
            raise ToolError(f"Cannot reach task API at {config.task_url}: {exc}") from exc
        if response.status_code != 200:
            raise ToolError(_error_text(response))
        return _text(response.json())

    async def download_task_result(
        task_id: Annotated[str, Field(description="Completed task id.")],
    ) -> str:
        """Download every completed file's result into output_dir and return the saved paths."""
        try:
            async with httpx.AsyncClient(timeout=config.timeout) as client:
                response = await client.get(f"{config.task_url}/v1/tasks/{task_id}")
                if response.status_code != 200:
                    raise ToolError(_error_text(response))
                task = response.json()
                target = config.output_dir / "tasks" / task_id
                target.mkdir(parents=True, exist_ok=True)
                saved: list[str] = []
                for item in task.get("files", []):
                    result_url = item.get("result_url")
                    if not result_url:
                        continue
                    download = await client.get(result_url)
                    if download.status_code != 200:
                        raise ToolError(
                            f"Result download failed for {item.get('file_name')}: {_error_text(download)}"
                        )
                    extension = _result_extension(download.headers.get("content-type", ""))
                    path = target / f"{Path(item.get('file_name', 'result')).stem}{extension}"
                    path.write_bytes(download.content)
                    saved.append(str(path))
        except httpx.HTTPError as exc:
            raise ToolError(f"Cannot reach task API at {config.task_url}: {exc}") from exc
        if not saved:
            raise ToolError("No completed result files were found for this task.")
        return _text({"task_id": task_id, "saved": saved})

    # ---- Doclib (lazy mineru import) ----------------------------------------

    async def doclib_status() -> str:
        """Report the local Doclib server status (requires `mineru server start`)."""
        return _text(await asyncio.to_thread(_doclib_call, "get_server_status"))

    async def doclib_scan(
        path: Annotated[str, Field(description="Directory or file to index into the document library.")],
        kind: Annotated[str, Field(description="Scan kind, e.g. manual.")] = "manual",
        source: Annotated[str, Field(description="Scan source label: sdk, cli, api, watch, system or unknown.")] = "sdk",
    ) -> str:
        """Scan a directory/file and register its documents in Doclib."""
        return _text(
            await asyncio.to_thread(
                _doclib_call,
                "create_scan",
                request=_doclib_model("ScanRequest", path=path, kind=kind, source=source),
            )
        )

    async def doclib_parse(
        path: Annotated[str, Field(description="Document path already known to Doclib.")],
        tier: Annotated[str, Field(description="Tier: flash, basic, standard, advanced. Empty = default.")] = "",
        page_range: Annotated[str, Field(description="PDF page ranges. Empty = all pages.")] = "",
        force: Annotated[bool, Field(description="Re-parse even when a cached result exists.")] = False,
        remote: Annotated[bool, Field(description="Use the remote parse server instead of the local one.")] = False,
    ) -> str:
        """Ensure a document is parsed into Doclib (cached where possible)."""
        return _text(
            await asyncio.to_thread(
                _doclib_call,
                "ensure_parse",
                request=_doclib_model(
                    "ParseRequest",
                    path=path,
                    tier=tier.strip() or None,
                    page_range=page_range.strip() or None,
                    force=force,
                    remote=remote,
                ),
            )
        )

    async def doclib_search(
        query: Annotated[str, Field(description="Full-text query.")],
        file_type: Annotated[str, Field(description="Optional file type filter, e.g. pdf, docx.")] = "",
        tier: Annotated[str, Field(description="Optional parse tier filter.")] = "",
        limit: Annotated[int, Field(description="Maximum results.")] = 20,
        offset: Annotated[int, Field(description="Pagination offset.")] = 0,
    ) -> str:
        """Search indexed document content in Doclib."""
        return _text(
            await asyncio.to_thread(
                _doclib_call,
                "search",
                query=query,
                file_type=file_type.strip() or None,
                tier=tier.strip() or None,
                limit=limit,
                offset=offset,
            )
        )

    async def doclib_list_docs(
        file_type: Annotated[str, Field(description="Optional file type filter.")] = "",
        limit: Annotated[int, Field(description="Maximum documents.")] = 50,
        offset: Annotated[int, Field(description="Pagination offset.")] = 0,
    ) -> str:
        """List documents known to Doclib."""
        return _text(
            await asyncio.to_thread(
                _doclib_call,
                "list_docs", file_type=file_type.strip() or None, limit=limit, offset=offset
            )
        )

    async def doclib_read(
        locator: Annotated[str, Field(description="Content locator (page range). Use this OR doc_ref+tier.")] = "",
        doc_ref: Annotated[str, Field(description="Document reference (sha256 or short id).")] = "",
        tier: Annotated[str, Field(description="Tier required with doc_ref.")] = "",
        format: Annotated[str, Field(description="Content format: markdown, text, json.")] = "markdown",
        page_range: Annotated[str, Field(description="Optional PDF page range.")] = "",
        after: Annotated[str, Field(description="Continuation cursor from a previous truncated response.")] = "",
        limit: Annotated[int, Field(description="Maximum characters.")] = 30000,
    ) -> str:
        """Read parsed document content from Doclib, by locator or by document reference."""
        if locator.strip():
            return _text(
                await asyncio.to_thread(
                    _doclib_call,
                    "read_content",
                    locator=locator.strip(),
                    after=after.strip() or None,
                    limit=limit,
                    format=format.strip() or "markdown",
                )
            )
        if not doc_ref.strip():
            raise ToolError("Provide locator, or doc_ref with tier.")
        if not tier.strip():
            raise ToolError("tier is required when reading by doc_ref.")
        return _text(
            await asyncio.to_thread(
                _doclib_call,
                "get_doc_content",
                doc_ref=doc_ref.strip(),
                tier=tier.strip(),
                page_range=page_range.strip() or None,
                after=after.strip() or None,
                limit=limit,
                format=format.strip() or "markdown",
            )
        )

    server.add_tool(parse_document, name="parse_document")
    server.add_tool(parse_documents, name="parse_documents")
    server.add_tool(service_capabilities, name="service_capabilities")
    server.add_tool(service_health, name="service_health")
    server.add_tool(service_task_health, name="service_task_health")
    server.add_tool(submit_parse_task, name="submit_parse_task")
    server.add_tool(get_parse_task, name="get_parse_task")
    server.add_tool(cancel_parse_task, name="cancel_parse_task")
    server.add_tool(download_task_result, name="download_task_result")
    server.add_tool(doclib_status, name="doclib_status")
    server.add_tool(doclib_scan, name="doclib_scan")
    server.add_tool(doclib_parse, name="doclib_parse")
    server.add_tool(doclib_search, name="doclib_search")
    server.add_tool(doclib_list_docs, name="doclib_list_docs")
    server.add_tool(doclib_read, name="doclib_read")
    return server


# ---------------------------------------------------------------------------
# Doclib helpers
# ---------------------------------------------------------------------------


def _doclib_model(name: str, **kwargs: Any) -> Any:
    """Build a Doclib request model without importing mineru at module load."""
    try:
        from mineru.doclib import types as doclib_types
    except Exception as exc:  # noqa: BLE001 - surfaced as a tool error
        raise ToolError(
            "Doclib tools need the installed mineru package with doclib support. "
            f"Run this server with the MinerU environment's python. Import error: {exc}"
        ) from exc
    model = getattr(doclib_types, name, None)
    if model is None:
        raise ToolError(f"Installed mineru.doclib has no model {name}.")
    return model(**kwargs)


def _doclib_call(method: str, **kwargs: Any) -> Any:
    """Run one synchronous DoclibClient call and serialize its response."""
    try:
        from mineru.doclib.client import DoclibClient
    except Exception as exc:  # noqa: BLE001 - surfaced as a tool error
        raise ToolError(
            "Doclib tools need the installed mineru package. "
            f"Run this server with the MinerU environment's python. Import error: {exc}"
        ) from exc

    try:
        client = DoclibClient(timeout=120)
    except Exception as exc:  # noqa: BLE001 - surfaced as a tool error
        raise ToolError(
            "Doclib server is not reachable. Start it with `mineru server start` and retry. "
            f"Detail: {exc}"
        ) from exc
    try:
        result = getattr(client, method)(**kwargs)
    except Exception as exc:  # noqa: BLE001 - surfaced as a tool error
        raise ToolError(f"Doclib {method} failed: {exc}") from exc
    finally:
        client.close()
    if hasattr(result, "model_dump"):
        return result.model_dump(mode="json")
    if isinstance(result, list):
        return [item.model_dump(mode="json") if hasattr(item, "model_dump") else item for item in result]
    return result


def _result_extension(content_type: str) -> str:
    media = content_type.split(";", 1)[0].strip().lower()
    return {
        "application/zip": ".zip",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
        "text/html": ".html",
        "text/x-tex": ".tex",
        "application/x-latex": ".tex",
        "application/json": ".json",
        "text/markdown": ".md",
    }.get(media, ".bin")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MCP adapter for the MinerU self-hosted services.")
    parser.add_argument(
        "--transport",
        choices=("stdio", "http"),
        default=os.environ.get("MINERU_MCP_TRANSPORT", "stdio"),
        help="stdio: spawned by a local client; http: shared streamable-HTTP endpoint (default: stdio)",
    )
    parser.add_argument("--host", default=os.environ.get("MINERU_MCP_HOST", "127.0.0.1"), help="HTTP bind host")
    parser.add_argument("--port", type=int, default=int(os.environ.get("MINERU_MCP_PORT", "7435")), help="HTTP bind port")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("MINERU_SERVICE_URL", "http://127.0.0.1:7434"),
        help="Synchronous parse service base URL",
    )
    parser.add_argument(
        "--task-url",
        default=os.environ.get("MINERU_TASK_URL", "http://127.0.0.1:7436"),
        help="Official task API base URL",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=float(os.environ.get("MINERU_MCP_TIMEOUT", "600")),
        help="Per-parse timeout in seconds",
    )
    parser.add_argument(
        "--output-dir",
        default=os.environ.get("MINERU_MCP_OUTPUT_DIR", "/tmp/mineru-mcp"),
        help="Directory for binary render targets, images and task results",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    config = ServiceConfig(
        base_url=args.base_url.rstrip("/"),
        task_url=args.task_url.rstrip("/"),
        timeout=args.timeout,
        output_dir=Path(args.output_dir).expanduser(),
    )
    server = build_server(config, host=args.host, port=args.port)
    # stdout belongs to the MCP protocol in stdio mode; FastMCP logs to stderr.
    server.run(transport="streamable-http" if args.transport == "http" else "stdio")


if __name__ == "__main__":
    main()
