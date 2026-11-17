#!/usr/bin/env python
"""mcp_server.py - MCP adapter for the new3.py MinerU 4.x HTTP service.

new3.py exposes REST (multipart POST /v2/parse/file); MCP clients speak JSON-RPC
tools. This process is the adapter: it declares three tools, forwards each call
to the HTTP service and returns plain text. It never imports mineru, so it runs
on any machine that can reach the service.

Transports (same code path, chosen at launch):
  stdio  - local AI clients spawn this as a subprocess:
             python mcp_server.py --transport stdio
  http   - one long-running process shared by several clients:
             python mcp_server.py --transport http --host 0.0.0.0 --port 7435
             endpoint: http://<host>:7435/mcp

Client config (stdio, Trae / Claude Desktop / Cursor style):
  {"mcpServers": {"mineru": {
      "command": "/path/to/python",
      "args": ["/data-shunhong/mineru/mcp_server.py", "--transport", "stdio"],
      "env": {"MINERU_SERVICE_URL": "http://127.0.0.1:7434"}}}}

Client config (streamable HTTP):
  {"mcpServers": {"mineru": {"url": "http://<host>:7435/mcp"}}}

Environment / flags:
  MINERU_SERVICE_URL     --base-url   MinerU service base URL (http://127.0.0.1:7434)
  MINERU_MCP_HOST        --host       HTTP bind host (127.0.0.1)
  MINERU_MCP_PORT        --port       HTTP bind port (7435)
  MINERU_MCP_TIMEOUT     --timeout    per-parse timeout in seconds (600)
  MINERU_MCP_OUTPUT_DIR  --output-dir where docx/epub/pdf renders are saved (/tmp/mineru-mcp)
"""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import mimetypes
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import httpx
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import Field

# MCP tool results are plain text. Binary render targets are written next to the
# calling process (not the service) so a remote deployment still yields a file.
TEXT_FORMATS = frozenset({"html", "latex", "structured_content", "content_list", "content_list_v2"})
BINARY_FORMATS = frozenset({"docx", "epub", "pdf"})
SUPPORTED_FORMATS = TEXT_FORMATS | BINARY_FORMATS

SERVER_INSTRUCTIONS = (
    "MinerU document parsing on a self-hosted GPU service. Use parse_document for one file, "
    "parse_documents for several files, and service_health to check the backend. Accepts PDF, "
    "images (png/jpg/webp/gif/bmp/tiff/jp2), Word/PowerPoint/Excel, RTF, OpenDocument, EPUB, "
    "OFD, HTML/MHTML and CSV/TSV. Text inputs are not parsed; read them directly."
)


@dataclass(frozen=True)
class ServiceConfig:
    base_url: str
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


def _load_source(file_path: str, file_base64: str, filename: str) -> tuple[bytes, str]:
    """Resolve one tool argument pair into (bytes, filename).

    The extension drives parser selection on the service, so base64 input must
    carry a ``filename`` with a suffix.
    """
    has_path = bool(file_path.strip())
    has_base64 = bool(file_base64.strip())
    if has_path == has_base64:
        raise ToolError("Provide exactly one of file_path or file_base64.")
    if has_path:
        path = Path(file_path).expanduser()
        if not path.is_file():
            raise ToolError(f"file_path is not a readable file: {path}")
        return path.read_bytes(), path.name

    name = filename.strip()
    if not Path(name).suffix:
        raise ToolError("filename with an extension is required for file_base64 (the suffix selects the parser).")
    raw = file_base64.strip()
    if raw.startswith("data:") and "," in raw:
        raw = raw.split(",", 1)[1]
    try:
        return base64.b64decode(raw, validate=True), name
    except (binascii.Error, ValueError) as exc:
        raise ToolError(f"file_base64 is not valid base64: {exc}") from exc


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


def _base_fields(tier: str, page_range: str) -> dict[str, str]:
    # inline_images=false keeps images/... refs instead of base64 data URIs: an
    # LLM cannot read inline blobs but would pay their token cost.
    fields = {"inline_images": "false"}
    if tier.strip():
        fields["tier"] = tier.strip().lower()
    if page_range.strip():
        fields["page_range"] = page_range.strip()
    return fields


def _header(payload: dict) -> str:
    return "\n".join(
        [
            f"backend: {payload.get('backend', '')}",
            f"version: {payload.get('version', '')}",
            f"pages: {payload.get('pages', 0)}",
        ]
    )


def _save_binary(config: ServiceConfig, payload: dict, name: str, fmt: str) -> str:
    encoded = payload.get("format_content_b64")
    if not encoded:
        raise ToolError(f"Service returned no binary content for format={fmt}.")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    path = config.output_dir / f"{Path(name).stem}.{fmt}"
    path.write_bytes(base64.b64decode(encoded))
    return str(path)


def _single_result(config: ServiceConfig, payload: dict, name: str, fmt: str) -> str:
    parts = [_header(payload), "", payload.get("markdown") or "(no text extracted)"]
    if not fmt:
        return "\n".join(parts)

    content = payload.get("format_content")
    if isinstance(content, str):
        parts.extend(["", f"===== {fmt} =====", content])
    elif fmt in BINARY_FORMATS:
        parts.extend(["", f"===== {fmt} =====", f"binary output: {_save_binary(config, payload, name, fmt)}"])
    else:
        parts.extend(["", f"===== {fmt} =====", json.dumps(content, ensure_ascii=False)])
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

    async def parse_document(
        file_path: Annotated[str, Field(description="Local path to the document. Use this OR file_base64.")] = "",
        file_base64: Annotated[
            str, Field(description="Base64 file content for remote callers. Requires filename. Use this OR file_path.")
        ] = "",
        filename: Annotated[str, Field(description="Original name including extension; required with file_base64.")] = "",
        tier: Annotated[
            str, Field(description="Quality tier: flash, basic, standard, advanced. Empty = service default.")
        ] = "",
        page_range: Annotated[str, Field(description='PDF page ranges, e.g. "1-5,8,r3-r1". Empty = all pages.')] = "",
        format: Annotated[
            str,
            Field(
                description=(
                    "Optional render target: html, latex, docx, epub, pdf, "
                    "content_list, content_list_v2, structured_content."
                )
            ),
        ] = "",
    ) -> str:
        """Parse one document and return its Markdown text (plus an optional rendered format)."""
        data, name = _load_source(file_path, file_base64, filename)
        fmt = format.strip().lower()
        if fmt and fmt not in SUPPORTED_FORMATS:
            raise ToolError(f"Invalid format '{format}'. Allowed: {', '.join(sorted(SUPPORTED_FORMATS))}.")
        fields = _base_fields(tier, page_range)
        if fmt:
            fields["format"] = fmt
        payload = await _post_files(config, [(data, name)], fields)
        return _single_result(config, payload, name, fmt)

    async def parse_documents(
        file_paths: Annotated[list[str], Field(description="Local paths to the documents to parse in one batch.")],
        tier: Annotated[
            str, Field(description="Quality tier: flash, basic, standard, advanced. Empty = service default.")
        ] = "",
        page_range: Annotated[str, Field(description='PDF page ranges, e.g. "1-5,8,r3-r1". Empty = all pages.')] = "",
    ) -> str:
        """Parse several documents in one batch and return the concatenated Markdown, each part marked with its source file."""
        if not file_paths:
            raise ToolError("file_paths is empty.")
        sources = [_load_source(path, "", "") for path in file_paths]
        payload = await _post_files(config, sources, _base_fields(tier, page_range))
        return "\n".join([_header(payload), "", payload.get("markdown") or "(no text extracted)"])

    async def service_health() -> str:
        """Report MinerU service liveness, version, tiers, formats and the active VLM engine."""
        try:
            async with httpx.AsyncClient(timeout=min(config.timeout, 30.0)) as client:
                response = await client.get(f"{config.base_url}/health")
        except httpx.HTTPError as exc:
            raise ToolError(f"Cannot reach MinerU service at {config.base_url}: {exc}") from exc
        if response.status_code != 200:
            raise ToolError(_error_text(response))
        return json.dumps(response.json(), ensure_ascii=False, indent=2)

    server.add_tool(parse_document, name="parse_document")
    server.add_tool(parse_documents, name="parse_documents")
    server.add_tool(service_health, name="service_health")
    return server


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MCP adapter for the new3.py MinerU parsing service.")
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
        help="MinerU service base URL",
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
        help="Directory for binary render targets (docx/epub/pdf)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    config = ServiceConfig(
        base_url=args.base_url.rstrip("/"),
        timeout=args.timeout,
        output_dir=Path(args.output_dir).expanduser(),
    )
    server = build_server(config, host=args.host, port=args.port)
    # stdout belongs to the MCP protocol in stdio mode; FastMCP logs to stderr.
    server.run(transport="streamable-http" if args.transport == "http" else "stdio")


if __name__ == "__main__":
    main()
