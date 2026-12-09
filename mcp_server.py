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

Large files should not travel as base64. The HTTP transport also exposes:
  POST /upload?filename=NAME   raw octet-stream body -> {file_id}
  GET  /files/{asset_id}/{name}  published images and binary renders
Pass the returned file_id to parse_document; image references in Markdown are
rewritten to public /files URLs.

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
  MINERU_MCP_OUTPUT_DIR  --output-dir     persistent uploads/assets/task results (~/.mineru/mcp)
  MINERU_MCP_PUBLIC_URL  --public-url     externally reachable base URL for /files links
  MINERU_MCP_API_KEY     --api-key        optional bearer token for /mcp, /upload and /files
  MINERU_MCP_ALLOW_ANY_LOCAL_PATH --allow-any-local-path  disable file_path root checks
  MINERU_MCP_ASSET_TTL_HOURS      --asset-ttl-hours       delete stale assets (24)
  MINERU_MCP_MAX_INLINE_CHARS     --max-inline-chars      larger JSON becomes a resource link
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import binascii
import hmac
import json
import mimetypes
import os
import shutil
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import quote

import httpx
import uvicorn
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import CallToolResult, ResourceLink, TextContent
from pydantic import Field
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response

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

# Uploaded inputs and published outputs live under output_dir and are reachable
# over the MCP HTTP port, so external clients get URLs instead of base64 blobs
# or server-local paths.
UPLOAD_DIRNAME = "uploads"
ASSET_DIRNAME = "served"
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
DEFAULT_ASSET_TTL_HOURS = 24
DEFAULT_MAX_INLINE_CHARS = 120_000

SERVER_INSTRUCTIONS = (
    "MinerU document parsing on a self-hosted GPU service. parse_document handles one file, "
    "parse_documents several files in one batch, service_capabilities lists every accepted "
    "input type and output format, service_health checks the backend. Input types: PDF; images "
    "(png/jpg/jpeg/webp/gif/bmp/tiff/tif/jp2); Word/PowerPoint/Excel (doc/docx/ppt/pptx/xls/xlsx); "
    "RTF and OpenDocument (rtf/odt/ods/odp); EPUB and OFD; HTML/MHTML (html/htm/shtml/mhtml/mht); "
    "CSV/TSV. Output: Markdown by default, plus html, latex, structured_content, content_list, "
    "content_list_v2, docx, epub, pdf. Images and binary outputs are returned as resource_link "
    "items; base64 is never returned. Large JSON payloads are published as files too. Large inputs "
    "can be uploaded first via POST /upload?filename=NAME and then parsed with file_id. "
    "submit_parse_task/get_parse_task/cancel_parse_task/download_task_result use the official "
    "asynchronous task API. doclib_* tools manage a local document library "
    "(needs `mineru server start`)."
)


@dataclass(frozen=True)
class ServiceConfig:
    base_url: str
    task_url: str
    timeout: float
    output_dir: Path
    public_url: str
    api_key: str = ""
    allow_any_local_path: bool = False
    local_roots: tuple[Path, ...] = ()
    asset_ttl_seconds: int = DEFAULT_ASSET_TTL_HOURS * 3600
    max_inline_chars: int = DEFAULT_MAX_INLINE_CHARS

    @property
    def uploads_dir(self) -> Path:
        return self.output_dir / UPLOAD_DIRNAME

    @property
    def assets_dir(self) -> Path:
        return self.output_dir / ASSET_DIRNAME


@dataclass
class AssetPublisher:
    """Publish generated files and expose them as URLs or file:// resources."""

    config: ServiceConfig
    asset_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    directory: Path | None = None

    def __post_init__(self) -> None:
        if self.directory is None:
            self.directory = self.config.assets_dir / self.asset_id
        self.directory.mkdir(parents=True, exist_ok=True)

    @property
    def root(self) -> Path:
        assert self.directory is not None
        return self.directory

    def uri(self, name: str) -> str:
        """Public URL when serving HTTP, otherwise a local file:// URI."""
        path = self.root / Path(name).name
        if self.config.public_url:
            return f"{self.config.public_url}/files/{self.asset_id}/{quote(path.name)}"
        return path.as_uri()

    def write(self, name: str, data: bytes) -> tuple[Path, str]:
        path = self.root / Path(name).name
        path.write_bytes(data)
        return path, self.uri(path.name)

    def link(self, name: str, mime_type: str | None = None) -> ResourceLink:
        path = self.root / Path(name).name
        size = path.stat().st_size if path.exists() else None
        return ResourceLink(
            type="resource_link",
            uri=self.uri(path.name),
            name=path.name,
            mimeType=mime_type or mimetypes.guess_type(path.name)[0] or "application/octet-stream",
            size=size,
        )


class StaticBearerAuth:
    """ASGI middleware requiring ``Authorization: Bearer <key>`` on every route
    except /healthz. Empty key disables auth; FastMCP's OAuth verifier needs a
    full OAuth setup, which is overkill for an internal static token."""

    def __init__(self, app: Any, api_key: str) -> None:
        self.app = app
        self.api_key = api_key

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope.get("type") == "http" and scope.get("path") != "/healthz":
            headers = {key.lower(): value for key, value in scope.get("headers", [])}
            header = headers.get(b"authorization", b"").decode("latin-1")
            valid = header.lower().startswith("bearer ") and hmac.compare_digest(
                header[7:].strip(), self.api_key
            )
            if not valid:
                await send(
                    {
                        "type": "http.response.start",
                        "status": 401,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"www-authenticate", b"Bearer"),
                        ],
                    }
                )
                await send({"type": "http.response.body", "body": b'{"error":"Unauthorized"}'})
                return
        await self.app(scope, receive, send)


_last_cleanup = 0.0


def _maybe_cleanup(config: ServiceConfig) -> None:
    """Delete stale uploads/assets at most once every ten minutes."""
    global _last_cleanup
    if config.asset_ttl_seconds <= 0:
        return
    now = time.monotonic()
    if now - _last_cleanup < 600:
        return
    _last_cleanup = now
    cutoff = time.time() - config.asset_ttl_seconds
    for base in (config.uploads_dir, config.assets_dir):
        if not base.is_dir():
            continue
        for child in base.iterdir():
            try:
                if child.stat().st_mtime < cutoff:
                    shutil.rmtree(child, ignore_errors=True) if child.is_dir() else child.unlink(missing_ok=True)
            except OSError:
                continue


def _authorized(config: ServiceConfig, request: Request) -> bool:
    if not config.api_key:
        return True
    header = request.headers.get("authorization", "")
    if not header.lower().startswith("bearer "):
        return False
    return hmac.compare_digest(header[7:].strip(), config.api_key)


def _restricted_path(config: ServiceConfig) -> bool:
    return not config.allow_any_local_path and bool(config.local_roots or config.output_dir)


_STARTED_AT = time.time()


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


def _load_source(
    config: ServiceConfig,
    file_path: str,
    file_base64: str,
    filename: str,
    file_id: str = "",
) -> tuple[bytes, str]:
    """Resolve one tool argument into (bytes, filename).

    Exactly one of file_path, file_base64 or file_id must be supplied. In HTTP
    mode file_path is limited to output_dir and configured --local-root paths
    unless --allow-any-local-path is set.
    """
    provided = [bool(file_path.strip()), bool(file_base64.strip()), bool(file_id.strip())]
    if sum(provided) != 1:
        raise ToolError("Provide exactly one of file_path, file_base64 or file_id.")
    if file_path.strip():
        path = Path(file_path).expanduser()
        if not path.is_file():
            raise ToolError(f"file_path is not a readable file: {path}")
        if _restricted_path(config):
            resolved = path.resolve()
            roots = (config.output_dir, *config.local_roots)
            if not any(resolved.is_relative_to(root.expanduser().resolve()) for root in roots):
                allowed = ", ".join(str(root) for root in roots)
                raise ToolError(
                    f"file_path is outside the allowed roots ({allowed}). "
                    "Upload the file via POST /upload and pass file_id, or configure --local-root."
                )
        _check_extension(path.name)
        return path.read_bytes(), path.name
    if file_id.strip():
        upload_id = file_id.strip()
        if not upload_id.isalnum():
            raise ToolError(f"Invalid file_id: {upload_id}")
        directory = config.uploads_dir / upload_id
        files = sorted(item for item in directory.glob("*") if item.is_file()) if directory.is_dir() else []
        if not files:
            raise ToolError(f"Unknown or expired file_id: {upload_id}. Upload it again via POST /upload.")
        path = files[0]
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


def _publish_binary(publisher: AssetPublisher, payload: dict, name: str, fmt: str) -> ResourceLink:
    encoded = payload.get("format_content_b64")
    if not encoded:
        raise ToolError(f"Service returned no binary content for format={fmt}.")
    path, _ = publisher.write(f"{Path(name).stem}.{fmt}", base64.b64decode(encoded))
    return publisher.link(path.name)


def _publish_images(publisher: AssetPublisher, payload: dict) -> list[tuple[str, ResourceLink]]:
    """Decode the returned image map into files and resource links.

    Returns ``(original_name, ResourceLink)`` pairs; base64 never reaches the client.
    """
    images = payload.get("images")
    if not isinstance(images, dict) or not images:
        return []
    published: list[tuple[str, ResourceLink]] = []
    for image_name, data_uri in images.items():
        if not isinstance(data_uri, str) or "," not in data_uri:
            continue
        try:
            path, _ = publisher.write(image_name, base64.b64decode(data_uri.split(",", 1)[1]))
        except (binascii.Error, ValueError, OSError):
            continue
        published.append((Path(image_name).name, publisher.link(path.name)))
    return published


def _rewrite_image_refs(text: str, published: list[tuple[str, ResourceLink]]) -> str:
    """Point relative image references at their published resource URI.

    Covers Markdown links, HTML src attributes and CSS url().
    """
    for image_name, link in published:
        url = str(link.uri)
        candidates = {image_name, Path(image_name).name}
        if "_" in image_name:
            candidates.add(image_name.rsplit("_", 1)[1])
        for candidate in candidates:
            for ref in (
                f"](images/{candidate})",
                f'src="images/{candidate}"',
                f"src='images/{candidate}'",
                f"url(images/{candidate})",
            ):
                text = text.replace(ref, ref.replace(f"images/{candidate}", url))
    return text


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
    rewrite_images: bool,
) -> CallToolResult:
    parts = [_header(payload)]
    markdown = payload.get("markdown") or ""
    links: list[ResourceLink] = []
    publisher: AssetPublisher | None = None

    def ensure_publisher() -> AssetPublisher:
        nonlocal publisher
        if publisher is None:
            publisher = AssetPublisher(config)
        return publisher

    published: list[tuple[str, ResourceLink]] = []
    if isinstance(payload.get("images"), dict) and payload["images"]:
        published = _publish_images(ensure_publisher(), payload)
        if rewrite_images and markdown:
            markdown = _rewrite_image_refs(markdown, published)
        if return_images:
            links.extend(link for _, link in published)

    parts.extend(["", markdown or "(no text extracted)"])

    if fmt:
        content = payload.get("format_content")
        if isinstance(content, (dict, list)):
            content = json.dumps(content, ensure_ascii=False)
        if isinstance(content, str):
            if rewrite_images and fmt == "html" and published:
                content = _rewrite_image_refs(content, published)
            parts.extend(["", f"===== {fmt} =====", content])
        elif fmt in BINARY_FORMATS:
            link = _publish_binary(ensure_publisher(), payload, name, fmt)
            links.append(link)
            parts.extend(["", f"===== {fmt} =====", f"download: {link.uri}"])

    def add_json(label: str, value: Any) -> None:
        text = value if isinstance(value, str) else _text(value)
        if len(text) <= config.max_inline_chars:
            parts.extend(["", f"===== {label} =====", text])
            return
        path, _ = ensure_publisher().write(
            f"{Path(name).stem}_{label}.json", text.encode("utf-8")
        )
        link = ensure_publisher().link(path.name, "application/json")
        links.append(link)
        parts.extend(["", f"===== {label} =====", f"large output: {link.uri}"])

    per_file = _first_result(payload)
    if return_content_list:
        value = per_file.get("content_list") or payload.get("content_list")
        if value:
            add_json("content_list", value)
    if return_middle_json:
        value = per_file.get("middle_json")
        if value:
            add_json("middle_json", value)
    if return_model_output:
        value = per_file.get("model_output") or payload.get("model_output")
        if value:
            add_json("model_output", value)
    if return_images and published:
        parts.extend(["", f"===== images ({len(published)}) ====="])

    structured: dict[str, Any] = {
        "backend": payload.get("backend"),
        "version": payload.get("version"),
        "pages": payload.get("pages"),
        "markdown": markdown or None,
        "format": fmt or None,
        "images": [
            {"name": link.name, "uri": str(link.uri), "mimeType": link.mimeType}
            for _, link in published
        ],
        "outputs": [
            {"name": link.name, "uri": str(link.uri), "mimeType": link.mimeType}
            for link in links
            if link not in [item for _, item in published]
        ],
    }
    return CallToolResult(
        content=[TextContent(type="text", text="\n".join(parts)), *links],
        structuredContent=structured,
    )


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


def build_server(config: ServiceConfig, *, host: str, port: int) -> FastMCP:
    """Create the MCP server; tools close over ``config`` instead of globals."""
    _maybe_cleanup(config)
    server = FastMCP(
        name="mineru",
        instructions=SERVER_INSTRUCTIONS,
        host=host,
        port=port,
        streamable_http_path="/mcp",
    )

    # ---- HTTP file endpoints -------------------------------------------------
    # External MCP clients cannot resolve server-local paths. Raw inputs can be
    # POSTed here, and every generated image/binary is served from /files.

    @server.custom_route("/healthz", methods=["GET"])
    async def healthz(request: Request) -> Response:
        return JSONResponse(
            {
                "status": "ok",
                "service": "mineru-mcp",
                "uptime_seconds": round(time.time() - _STARTED_AT, 1),
                "public_url": config.public_url or None,
                "auth_required": bool(config.api_key),
            }
        )

    @server.custom_route("/upload", methods=["POST", "PUT"])
    async def upload(request: Request) -> Response:
        if not _authorized(config, request):
            return JSONResponse(
                {"error": "Unauthorized"}, status_code=401, headers={"WWW-Authenticate": "Bearer"}
            )
        _maybe_cleanup(config)
        filename = request.query_params.get("filename") or request.headers.get("x-filename") or ""
        name = Path(filename).name
        try:
            _check_extension(name)
        except ToolError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

        upload_id = uuid.uuid4().hex
        directory = config.uploads_dir / upload_id
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / name
        size = 0
        try:
            with path.open("wb") as handle:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        raise ValueError("too large")
                    handle.write(chunk)
        except ValueError:
            path.unlink(missing_ok=True)
            return JSONResponse(
                {"error": f"Upload exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)}MB."}, status_code=413
            )
        if size == 0:
            path.unlink(missing_ok=True)
            return JSONResponse({"error": "Empty upload."}, status_code=400)
        return JSONResponse(
            {
                "file_id": upload_id,
                "file_name": name,
                "size": size,
                "parse_hint": {"tool": "parse_document", "arguments": {"file_id": upload_id}},
            }
        )

    @server.custom_route("/files/{asset_id}/{name:path}", methods=["GET"])
    async def serve_file(request: Request) -> Response:
        if not _authorized(config, request):
            return JSONResponse(
                {"error": "Unauthorized"}, status_code=401, headers={"WWW-Authenticate": "Bearer"}
            )
        asset_id = request.path_params.get("asset_id", "")
        name = request.path_params.get("name", "")
        if not asset_id.isalnum() or not name:
            return JSONResponse({"error": "Not found."}, status_code=404)
        root = (config.assets_dir / asset_id).resolve()
        path = (root / name).resolve()
        if root not in path.parents or not path.is_file():
            return JSONResponse({"error": "Not found."}, status_code=404)
        return FileResponse(path, media_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream")

    # ---- synchronous parsing -------------------------------------------------

    async def parse_document(
        file_path: Annotated[str, Field(description="Local path to the document. Use this OR file_base64 OR file_id.")] = "",
        file_base64: Annotated[
            str,
            Field(description="Base64 content for small remote files. Requires filename. Prefer file_id for large files."),
        ] = "",
        file_id: Annotated[
            str,
            Field(description="Upload id from POST /upload?filename=NAME. Use this OR file_path/file_base64."),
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
            Field(description="Inline images into Markdown as base64 data URIs. Not recommended: very large."),
        ] = False,
        return_content_list: Annotated[bool, Field(description="Also return the content_list JSON.")] = False,
        return_middle_json: Annotated[bool, Field(description="Also return the raw middle_json protocol.")] = False,
        return_model_output: Annotated[
            bool, Field(description="Also return the raw pre-postprocess model pages (large).")
        ] = False,
        return_images: Annotated[
            bool, Field(description="Publish parsed images and list their resource links (base64 is never returned).")
        ] = True,
    ) -> Any:
        """Parse one document and return Markdown plus any requested render target. Images become resource links."""
        data, name = _load_source(config, file_path, file_base64, filename, file_id)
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
            rewrite_images=not inline_images and not asset_base_url.strip(),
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
    ) -> Any:
        """Parse several documents in one batch and return the concatenated Markdown, each part marked with its source file."""
        if not file_paths:
            raise ToolError("file_paths is empty.")
        sources = [_load_source(config, path, "", "") for path in file_paths]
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
            return_images=True,
            render_mode=render_mode,
            asset_base_url=asset_base_url,
            source_encoding="",
            inline_images=False,
        )
        payload = await _post_files(config, sources, fields)
        markdown = payload.get("markdown") or ""
        links: list[ResourceLink] = []
        images_structured: list[dict[str, Any]] = []
        results = payload.get("results")
        if not asset_base_url.strip() and isinstance(results, dict):
            for file_name, data in results.items():
                images = data.get("images") if isinstance(data, dict) else None
                if not isinstance(images, dict) or not images:
                    continue
                published = _publish_images(AssetPublisher(config), {"images": images})
                marker = f"<!-- file: {file_name} -->"
                start = markdown.find(marker)
                if start >= 0:
                    following = markdown.find("<!-- file: ", start + len(marker))
                    end = following if following != -1 else len(markdown)
                    markdown = (
                        markdown[:start]
                        + _rewrite_image_refs(markdown[start:end], published)
                        + markdown[end:]
                    )
                for _, link in published:
                    links.append(link)
                    images_structured.append(
                        {"name": link.name, "uri": str(link.uri), "mimeType": link.mimeType}
                    )
        text = "\n".join([_header(payload), "", markdown or "(no text extracted)"])
        return CallToolResult(
            content=[TextContent(type="text", text=text), *links],
            structuredContent={
                "backend": payload.get("backend"),
                "version": payload.get("version"),
                "pages": payload.get("pages"),
                "markdown": markdown or None,
                "images": images_structured,
            },
        )

    async def service_capabilities() -> dict[str, Any]:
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
            "upload": (
                {
                    "url": f"{config.public_url}/upload?filename=NAME",
                    "method": "POST",
                    "content_type": "application/octet-stream",
                    "max_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
                    "then": "call parse_document with file_id=<returned file_id>",
                }
                if config.public_url
                else {"mode": "stdio", "note": "Use file_path or file_base64; no HTTP listener is running."}
            ),
            "file_serving": (
                {"url": f"{config.public_url}/files/{{asset_id}}/{{name}}"}
                if config.public_url
                else {"mode": "stdio", "note": "Generated files use file:// resource links."}
            ),
            "notes": [
                "tier applies to PDF and images; Office/RTF/OpenDocument/EPUB/OFD/HTML/MHTML/CSV/TSV are parsed natively.",
                "page_range applies to PDF only; other formats are parsed as a whole document.",
                "Images and docx/epub/pdf outputs are returned as resource_link items; base64 is never returned.",
                "Prefer POST /upload + file_id over base64 for large remote inputs.",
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
        return result

    async def service_health() -> dict[str, Any]:
        """Report MinerU service liveness, version, tiers, formats and the active VLM engine."""
        try:
            async with httpx.AsyncClient(timeout=min(config.timeout, 30.0)) as client:
                response = await client.get(f"{config.base_url}/health")
        except httpx.HTTPError as exc:
            raise ToolError(f"Cannot reach MinerU service at {config.base_url}: {exc}") from exc
        if response.status_code != 200:
            raise ToolError(_error_text(response))
        return response.json()

    # ---- official async task API --------------------------------------------

    async def service_task_health() -> dict[str, Any]:
        """Report the official task API liveness and supported tiers/models."""
        try:
            async with httpx.AsyncClient(timeout=min(config.timeout, 30.0)) as client:
                response = await client.get(f"{config.task_url}/v1/health")
        except httpx.HTTPError as exc:
            raise ToolError(f"Cannot reach task API at {config.task_url}: {exc}") from exc
        if response.status_code != 200:
            raise ToolError(_error_text(response))
        return response.json()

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
    ) -> dict[str, Any]:
        """Submit an asynchronous parse task: creates the task, uploads bytes and returns the task_id."""
        sources: list[tuple[bytes, str]] = []
        if file_paths:
            sources.extend(_load_source(config, path, "", "") for path in file_paths)
        if file_base64.strip():
            sources.append(_load_source(config, "", file_base64, filename))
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
        return payload

    async def get_parse_task(
        task_id: Annotated[str, Field(description="Task id returned by submit_parse_task.")],
    ) -> dict[str, Any]:
        """Return task status, per-file state and result URLs."""
        try:
            async with httpx.AsyncClient(timeout=min(config.timeout, 60.0)) as client:
                response = await client.get(f"{config.task_url}/v1/tasks/{task_id}")
        except httpx.HTTPError as exc:
            raise ToolError(f"Cannot reach task API at {config.task_url}: {exc}") from exc
        if response.status_code != 200:
            raise ToolError(_error_text(response))
        return response.json()

    async def cancel_parse_task(
        task_id: Annotated[str, Field(description="Task id to cancel.")],
    ) -> dict[str, Any]:
        """Cancel a running or waiting parse task; completed files keep their results."""
        try:
            async with httpx.AsyncClient(timeout=min(config.timeout, 60.0)) as client:
                response = await client.post(f"{config.task_url}/v1/tasks/{task_id}/cancel")
        except httpx.HTTPError as exc:
            raise ToolError(f"Cannot reach task API at {config.task_url}: {exc}") from exc
        if response.status_code != 200:
            raise ToolError(_error_text(response))
        return response.json()

    async def download_task_result(
        task_id: Annotated[str, Field(description="Completed task id.")],
    ) -> dict[str, Any]:
        """Download every completed file's result and return resource links."""
        try:
            async with httpx.AsyncClient(timeout=config.timeout) as client:
                response = await client.get(f"{config.task_url}/v1/tasks/{task_id}")
                if response.status_code != 200:
                    raise ToolError(_error_text(response))
                task = response.json()
                publisher = AssetPublisher(config)
                saved: list[dict[str, Any]] = []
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
                    file_name = f"{Path(item.get('file_name', 'result')).stem}{extension}"
                    path, uri = publisher.write(file_name, download.content)
                    saved.append({"name": path.name, "uri": uri, "mimeType": mimetypes.guess_type(path.name)[0]})
        except httpx.HTTPError as exc:
            raise ToolError(f"Cannot reach task API at {config.task_url}: {exc}") from exc
        if not saved:
            raise ToolError("No completed result files were found for this task.")
        return {"task_id": task_id, "files": saved}

    # ---- Doclib (lazy mineru import) ----------------------------------------

    async def doclib_status() -> dict[str, Any]:
        """Report the local Doclib server status (requires `mineru server start`)."""
        return await asyncio.to_thread(_doclib_call, "get_server_status")

    async def doclib_scan(
        path: Annotated[str, Field(description="Directory or file to index into the document library.")],
        kind: Annotated[str, Field(description="Scan kind, e.g. manual.")] = "manual",
        source: Annotated[str, Field(description="Scan source label: sdk, cli, api, watch, system or unknown.")] = "sdk",
    ) -> dict[str, Any]:
        """Scan a directory/file and register its documents in Doclib."""
        return await asyncio.to_thread(
            _doclib_call,
            "create_scan",
            request=_doclib_model("ScanRequest", path=path, kind=kind, source=source),
        )

    async def doclib_parse(
        path: Annotated[str, Field(description="Document path already known to Doclib.")],
        tier: Annotated[str, Field(description="Tier: flash, basic, standard, advanced. Empty = default.")] = "",
        page_range: Annotated[str, Field(description="PDF page ranges. Empty = all pages.")] = "",
        force: Annotated[bool, Field(description="Re-parse even when a cached result exists.")] = False,
        remote: Annotated[bool, Field(description="Use the remote parse server instead of the local one.")] = False,
    ) -> dict[str, Any]:
        """Ensure a document is parsed into Doclib (cached where possible)."""
        return await asyncio.to_thread(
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

    async def doclib_search(
        query: Annotated[str, Field(description="Full-text query.")],
        file_type: Annotated[str, Field(description="Optional file type filter, e.g. pdf, docx.")] = "",
        tier: Annotated[str, Field(description="Optional parse tier filter.")] = "",
        limit: Annotated[int, Field(description="Maximum results.")] = 20,
        offset: Annotated[int, Field(description="Pagination offset.")] = 0,
    ) -> dict[str, Any]:
        """Search indexed document content in Doclib."""
        return await asyncio.to_thread(
            _doclib_call,
            "search",
            query=query,
            file_type=file_type.strip() or None,
            tier=tier.strip() or None,
            limit=limit,
            offset=offset,
        )

    async def doclib_list_docs(
        file_type: Annotated[str, Field(description="Optional file type filter.")] = "",
        limit: Annotated[int, Field(description="Maximum documents.")] = 50,
        offset: Annotated[int, Field(description="Pagination offset.")] = 0,
    ) -> dict[str, Any]:
        """List documents known to Doclib."""
        return await asyncio.to_thread(
            _doclib_call, "list_docs", file_type=file_type.strip() or None, limit=limit, offset=offset
        )

    async def doclib_read(
        locator: Annotated[str, Field(description="Content locator (page range). Use this OR doc_ref+tier.")] = "",
        doc_ref: Annotated[str, Field(description="Document reference (sha256 or short id).")] = "",
        tier: Annotated[str, Field(description="Tier required with doc_ref.")] = "",
        format: Annotated[str, Field(description="Content format: markdown, text, json.")] = "markdown",
        page_range: Annotated[str, Field(description="Optional PDF page range.")] = "",
        after: Annotated[str, Field(description="Continuation cursor from a previous truncated response.")] = "",
        limit: Annotated[int, Field(description="Maximum characters.")] = 30000,
    ) -> dict[str, Any]:
        """Read parsed document content from Doclib, by locator or by document reference."""
        if locator.strip():
            return await asyncio.to_thread(
                _doclib_call,
                "read_content",
                locator=locator.strip(),
                after=after.strip() or None,
                limit=limit,
                format=format.strip() or "markdown",
            )
        if not doc_ref.strip():
            raise ToolError("Provide locator, or doc_ref with tier.")
        if not tier.strip():
            raise ToolError("tier is required when reading by doc_ref.")
        return await asyncio.to_thread(
            _doclib_call,
            "get_doc_content",
            doc_ref=doc_ref.strip(),
            tier=tier.strip(),
            page_range=page_range.strip() or None,
            after=after.strip() or None,
            limit=limit,
            format=format.strip() or "markdown",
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
        default=os.environ.get("MINERU_MCP_OUTPUT_DIR", str(Path.home() / ".mineru" / "mcp")),
        help="Persistent directory for uploads, published files and task results",
    )
    parser.add_argument(
        "--public-url",
        default=os.environ.get("MINERU_MCP_PUBLIC_URL", ""),
        help="Externally reachable base URL for published files; empty in stdio mode yields file:// URIs",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("MINERU_MCP_API_KEY", ""),
        help="Optional bearer token required for /mcp, /upload and /files",
    )
    parser.add_argument(
        "--local-root",
        action="append",
        default=[],
        help="Allow file_path inputs under this root (repeatable). output_dir is always allowed.",
    )
    parser.add_argument(
        "--allow-any-local-path",
        action="store_true",
        default=os.environ.get("MINERU_MCP_ALLOW_ANY_LOCAL_PATH", "").strip().lower() in ("1", "true", "yes", "on"),
        help="Disable the file_path root restriction (trusted local deployments)",
    )
    parser.add_argument(
        "--asset-ttl-hours",
        type=float,
        default=float(os.environ.get("MINERU_MCP_ASSET_TTL_HOURS", str(DEFAULT_ASSET_TTL_HOURS))),
        help="Delete uploads/published files older than this many hours (0 disables)",
    )
    parser.add_argument(
        "--max-inline-chars",
        type=int,
        default=int(os.environ.get("MINERU_MCP_MAX_INLINE_CHARS", str(DEFAULT_MAX_INLINE_CHARS))),
        help="Larger JSON sections are published as resource links instead of inline text",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.transport == "stdio":
        # No HTTP listener in stdio mode: published files use file:// URIs and
        # local paths are trusted like any other local MCP server.
        public_url = args.public_url.rstrip("/")
        allow_any_local = True
    else:
        public_url = (args.public_url or f"http://127.0.0.1:{args.port}").rstrip("/")
        allow_any_local = args.allow_any_local_path
    config = ServiceConfig(
        base_url=args.base_url.rstrip("/"),
        task_url=args.task_url.rstrip("/"),
        timeout=args.timeout,
        output_dir=Path(args.output_dir).expanduser(),
        public_url=public_url,
        api_key=args.api_key.strip() if args.transport == "http" else "",
        allow_any_local_path=allow_any_local,
        local_roots=tuple(Path(root).expanduser() for root in args.local_root),
        asset_ttl_seconds=max(0, int(args.asset_ttl_hours * 3600)),
        max_inline_chars=max(0, args.max_inline_chars),
    )
    server = build_server(config, host=args.host, port=args.port)
    if args.transport == "http":
        app = server.streamable_http_app()
        if config.api_key:
            app = StaticBearerAuth(app, config.api_key)
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    else:
        # stdout belongs to the MCP protocol in stdio mode; FastMCP logs to stderr.
        server.run(transport="stdio")


if __name__ == "__main__":
    main()
