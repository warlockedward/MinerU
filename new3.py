#!/usr/bin/env python
"""new3.py - MinerU 4.0 parsing service with the FastGPT /v2/parse/file contract.

Built fresh on the MinerU 4.0.x public SDK (mineru.parser / mineru.render).
No 3.x internals are imported anywhere. Scope decisions (2026-09):
  - Only the externally-consumed surface is kept: POST /v2/parse/file (FastGPT
    customPdfParse) and GET /health. The old /file_parse, /tasks/*, gradio and
    self-test endpoints had no other consumers and are NOT ported.
  - The MinerU-Popo tree stage (external VLM post-processing, not community
    MinerU) was dropped by decision.
  - Everything new is opt-in via request params and defaults keep the legacy
    shape: tier (flash/basic/standard/advanced, default from env), format
    (html/latex/docx/epub/pdf/...), page_range ("1-5,8,r3-r1").

Version determinism: when run from the repo root, sys.path[0] is the repo root,
whose legacy mineru/ source tree (3.4.5) would shadow the installed 4.0.x in
site-packages. We strip the script directory from sys.path BEFORE importing
mineru so this file always binds to 4.0.x regardless of cwd.

FastGPT contract (frozen):
  request : multipart/form-data, single "file" field (+ optional extras)
  response: {"success": true, "pages": int, "markdown": str, "md_content": str,
             "images": {name: dataURI}, "content_list": str, "results": {...}, ...}
  images inside markdown are inlined as base64 data URIs (FastGPT re-hosts them).

Run (via mineru.sh, which sets MINERU_HOME/GPU/tier):
  bash mineru.sh                       # new3 on GPU 7, default tier from env
  MINERU_HOME=$(pwd)/model_home MINERU3_TIER=standard python new3.py --port 7434
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import mimetypes
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Annotated, Any, Optional

# --- bind to the installed MinerU 4.0.x, never the repo-root 3.4.5 tree -------
_HERE = str(Path(__file__).resolve().parent)
sys.path[:] = [p for p in sys.path if p and Path(p).resolve() != Path(_HERE)]

import click  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import JSONResponse, Response  # noqa: E402

import mineru.version  # noqa: E402
from mineru.parser import HtmlSourceContext, MinerUParser, ParseResult  # noqa: E402
from mineru.types import MiddleJson  # noqa: E402
from docvortex.export import materialize_middle  # noqa: E402

logger = logging.getLogger("mineru-new3")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MAX_FILE_SIZE = 100 * 1024 * 1024  # 100MB per file, same as new2.py
# Cap for the whole request. MAX_FILE_SIZE alone lets a multi-file request hold
# N x 100MB of uploads plus their parsed results at once, which is the actual
# memory risk; this fails the batch before any GPU work starts.
MAX_TOTAL_SIZE_MB = int(os.environ.get("MINERU3_MAX_TOTAL_MB", "200"))
MAX_TOTAL_SIZE = MAX_TOTAL_SIZE_MB * 1024 * 1024
DEFAULT_TIER = os.environ.get("MINERU3_TIER", "standard").strip().lower()
# FastGPT-facing /v2/parse/file can pin its own tier independently of the
# community-native /file_parse default; falls back to MINERU3_TIER when unset.
FASTGPT_TIER = os.environ.get("MINERU3_FASTGPT_TIER", "").strip().lower() or DEFAULT_TIER
DEFAULT_OCR_MODE = os.environ.get("MINERU3_OCR_MODE", "auto").strip().lower()
TIERS = ("flash", "basic", "standard", "advanced")
OCR_MODES = ("auto", "txt", "ocr")
RENDER_TEXT_FORMATS = ("html", "latex", "structured_content", "content_list", "content_list_v2")
RENDER_BINARY_FORMATS = ("docx", "epub", "pdf")
RENDER_FORMATS = RENDER_TEXT_FORMATS + RENDER_BINARY_FORMATS

# --- /file_parse compatibility mapping (new2.py 3.x caller surface -> 4.0 tier) ---
# pipeline: small models + OCR, no VLM            -> basic
# vlm-engine / hybrid-engine (local VLM)          -> standard
# vlm-http-client / hybrid-http-client + effort   -> tier by effort
# explicit effort overrides the backend-derived tier.
LEGACY_BACKEND_TO_TIER: dict[str, str] = {
    "pipeline": "basic",
    "vlm-engine": "standard",
    "vlm-http-client": "standard",
    "hybrid-engine": "standard",
    "hybrid-http-client": "standard",
}
LEGACY_EFFORT_TO_TIER: dict[str, str] = {"medium": "standard", "high": "advanced"}

# --- LLM-aided postprocess (4.0 `llm_aided`), injected into the mineru config
# singleton at startup so we never touch $MINERU_HOME/config.yaml. Standard
# OpenAI-compatible Chat Completions client. Off unless a feature flag AND an
# API key are provided.
LLM_AIDED_ENABLED_TITLE = os.environ.get("MINERU3_LLM_TITLE_LEVELING", "").strip().lower() in ("1", "true", "yes", "on")
LLM_AIDED_ENABLED_TABLE = os.environ.get("MINERU3_LLM_TABLE_MERGE", "").strip().lower() in ("1", "true", "yes", "on")
LLM_AIDED_BASE_URL = os.environ.get("MINERU3_LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1").strip()
LLM_AIDED_API_KEY = os.environ.get("MINERU3_LLM_API_KEY", "").strip()
LLM_AIDED_MODEL = os.environ.get("MINERU3_LLM_MODEL", "qwen3.5-plus").strip()
LLM_AIDED_THINKING_RAW = os.environ.get("MINERU3_LLM_ENABLE_THINKING", "").strip().lower()
LLM_AIDED_MAX_CONCURRENCY = int(os.environ.get("MINERU3_LLM_MAX_CONCURRENCY", "16"))

# --- VLM engine pin ---------------------------------------------------------
# MinerU's `auto` engine choice falls back to llama-cpp (GGUF repo) when vllm is
# not importable, which fails on machines where that repo was never downloaded
# ("Model repo MinerU2.5-Pro-2605-1.2B-GGUF is not ready ... missing:
# .mineru_complete"). Pinning the engine makes the failure explicit ("install
# vllm") instead of a confusing model-download error. Empty = keep SDK auto.
VLM_ENGINE = os.environ.get("MINERU3_VLM_ENGINE", "").strip().lower()
VLM_ENGINES = ("", "auto", "vllm", "lmdeploy", "llama-cpp", "mlx")

# --- Flash native-PDF layout fallback threshold (4.3.0) ---------------------
# 4.3.0 按逐页伪置信度决定 Flash/TXT 原生 PDF 是否回退整页布局模型，
# 阈值来自 config.flash.layout_confidence_threshold（官方默认 0.90）。
# 空 = 保持官方默认；设置时必须是 [0, 1] 内的浮点数。
FLASH_LAYOUT_CONFIDENCE_RAW = os.environ.get("MINERU3_FLASH_LAYOUT_CONFIDENCE", "").strip()

# --- Startup VLM pre-warm ---------------------------------------------------
# The VLM engine (vLLM) loads lazily on the first VLM-tier parse: cold ~50s,
# warm ~2s. Pre-warming it in the background right after uvicorn starts removes
# that stall from the first real request (ModelSingleton is a shared, thread-safe
# cache, so a racing parse waits on the same initialization instead of double
# loading). Off by default; enable with MINERU3_PREWARM_VLM=1.
PREWARM_VLM = os.environ.get("MINERU3_PREWARM_VLM", "").strip().lower() in ("1", "true", "yes", "on")
# Pages in the synthetic warm-up document. The SDK batches VLM pages size 8 on
# >=16GB VRAM (4 on >=8GB, 1 below), so checking 8 covers a full batch's CUDA
# graph entry and skips the first-run graph capture on real multi-page PDFs.
PREWARM_PAGES = max(1, int(os.environ.get("MINERU3_PREWARM_PAGES", "8")))

# --- Deterministic transcription fixes (opt-in) ----------------------------
# Vision/OCR models occasionally misread small, stylised or low-contrast text
# (e.g. the BÁRDI oval logo -> "BAARDI"). MinerU 4.0 exposes no OCR dictionary
# or per-word correction hook, so known-vocabulary fixes are applied to every
# text span and table cell after parsing, before any renderer runs. Format:
#   MINERU3_TEXT_FIXES="BAARDI=>BÁRDI,foo=>bar"
# Rules run in order; matching is ASCII-case-insensitive and bounded by Latin
# letters/digits so substrings inside other words are left alone.
_TEXT_FIX_BOUNDARY = "0-9A-Za-z\\u00C0-\\u024F"


def _compile_text_fix_rules(raw: str) -> tuple[tuple[re.Pattern[str], str], ...]:
    """Compile ``wrong=>right`` pairs; malformed items are ignored."""
    rules: list[tuple[re.Pattern[str], str]] = []
    for item in raw.split(","):
        source, sep, target = item.partition("=>")
        source = source.strip()
        target = target.strip()
        if not sep or not source or not target:
            continue
        pattern = re.compile(
            rf"(?<![{_TEXT_FIX_BOUNDARY}]){re.escape(source)}(?![{_TEXT_FIX_BOUNDARY}])",
            re.IGNORECASE,
        )
        rules.append((pattern, target))
    return tuple(rules)


TEXT_FIX_RULES = _compile_text_fix_rules(os.environ.get("MINERU3_TEXT_FIXES", ""))

# 4.0 parses PDF/images with tiers; everything else goes through DocVortex flash.
INPUT_EXTENSIONS = frozenset(
    {"pdf", "png", "jpg", "jpeg", "webp", "gif", "bmp", "tiff", "tif", "jp2",
     "doc", "docx", "ppt", "pptx", "xls", "xlsx", "rtf",
     "odt", "ods", "odp", "epub", "ofd", "html", "htm", "shtml", "mhtml", "mht", "csv", "tsv"}
)
PDF_IMAGE_EXTENSIONS = frozenset(
    {"pdf", "png", "jpg", "jpeg", "webp", "gif", "bmp", "tiff", "tif", "jp2"}
)
# Non-PDF visuals: a single rasterized page. Kept apart from PDF_IMAGE_EXTENSIONS
# because render mode is chosen per input kind (see parse_one).
IMAGE_EXTENSIONS = PDF_IMAGE_EXTENSIONS - {"pdf"}

_format_semaphore: Optional[asyncio.Semaphore] = None
# Set once at startup by _apply_vlm_engine(); surfaced by /health and the
# warm-up log so operators can see the engine that will actually be used.
_resolved_vlm_engine: str = ""

app = FastAPI(
    title="MinerU 4.0 API (FastGPT-compatible)",
    description="Document parsing on the MinerU 4.0 SDK; /v2/parse/file keeps the FastGPT contract.",
    version=mineru.version.__version__,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Tiers that route through the local VLM engine (shared ModelSingleton); flash
# and basic never touch it, so pre-warming is only worthwhile when a default
# tier actually needs it.
_VLM_TIERS = frozenset({"standard", "advanced"})


def _vlm_pre_warm_needed() -> bool:
    """True when pre-warming the VLM engine is both enabled and worthwhile."""
    if not PREWARM_VLM:
        return False
    active = {DEFAULT_TIER, FASTGPT_TIER}
    return bool(active & _VLM_TIERS)


@app.on_event("startup")
async def _pre_warm_vlm() -> None:
    """Warm the VLM engine and first-inference kernels so the first real parse is fast.

    Runs in a daemon thread after uvicorn binds the socket, so the server
    immediately accepts /health and flash/basic requests while warm-up proceeds.
    Two phases:
      1. Load the VLM engine (vLLM) into the shared, thread-safe ModelSingleton
         (~36s). A concurrent VLM-tier parse waits on this initialization rather
         than re-loading the model.
      2. Run one tiny end-to-end VLM parse (~12s) so Triton kernels (rotary,
         slot-mapping) JIT-compile ahead of the first real request — otherwise
         that compile cost lands on the user's first parse.
    Warm-up is best-effort: any failure is logged, never fatal, and the engine
    simply loads lazily on the first real parse.
    """
    if not _vlm_pre_warm_needed():
        logger.info("vlm pre-warm: skipped (PREWARM_VLM off or no VLM default tier)")
        return

    # Pick a VLM tier to warm; prefer the higher one if several are active.
    active = [t for t in ("advanced", "standard") if t in {DEFAULT_TIER, FASTGPT_TIER}]
    warm_tier = active[0]

    def _load() -> None:
        started = time.perf_counter()
        try:
            # Phase 1: engine load (shared ModelSingleton).
            from mineru.model.vlm.client import get_vlm_predictor

            get_vlm_predictor()
            logger.info("vlm pre-warm: engine ready in %.1fs", time.perf_counter() - started)

            # Phase 2: tiny VLM parse to force first-inference Triton JIT.
            _run_dummy_vlm_parse(warm_tier)
            logger.info("vlm pre-warm: fully warm in %.1fs total", time.perf_counter() - started)
        except Exception as error:
            engine = _resolved_vlm_engine or "auto"
            if "GGUF" in str(error):
                logger.error(
                    "vlm pre-warm failed: engine=%s needs the GGUF model repo, which is not downloaded "
                    "under %s/models. Install vllm (set MINERU3_VLM_ENGINE=vllm) or run "
                    "`mineru-models download` for the GGUF repo. First VLM-tier parse will fail until fixed.",
                    engine, os.environ.get("MINERU_HOME", "~/.mineru"),
                )
            else:
                logger.exception("vlm pre-warm failed; first VLM-tier parse will load it lazily")

    threading.Thread(target=_load, name="vlm-prewarm", daemon=True).start()
    logger.info("vlm pre-warm: started (background), tier=%s", warm_tier)


def _run_dummy_vlm_parse(tier: str) -> None:
    """Parse a synthetic multi-page document at a VLM tier to warm all hot shapes.

    A single page only exercises the batch-size-1 CUDA-graph entry, so a real
    multi-page PDF still pays graph capture and Triton JIT on its first run.
    The SDK batches VLM pages with a VRAM-derived batch size (8 for >=16GB), so
    warming PREWARM_PAGES pages (default: that batch size) covers the shapes a
    real document hits. Every page gets distinct text so layout/OCR run for real.
    Runs in the caller thread; all heavy deps import lazily. Never raises.
    """
    from PIL import Image, ImageDraw

    pages = PREWARM_PAGES
    tmp_dir = Path(tempfile.mkdtemp(prefix="mineru3-warm-"))
    try:
        pdf = tmp_dir / "warm.pdf"
        frames: list[Image.Image] = []
        for idx in range(pages):
            img = Image.new("RGB", (1240, 1754), "white")  # A4 @150dpi
            draw = ImageDraw.Draw(img)
            draw.text((60, 60), f"MinerU pre-warm page {idx + 1}/{pages}", fill="black")
            draw.text((60, 140), "Layout detection, OCR and VLM extraction warm-up.", fill="black")
            draw.rectangle((60, 220, 1180, 520), outline="black")
            frames.append(img)
        frames[0].save(pdf, "PDF", save_all=True, append_images=frames[1:], resolution=150.0)

        from mineru.parser import MinerUParser

        parser = MinerUParser(tier=tier, parse_mode="auto", image_analysis=True)
        parser.parse(pdf, page_range="")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@dataclass
class ParseRequest:
    files: list[UploadFile]
    tier: str
    parse_method: str
    image_analysis: bool
    page_range: str
    start_page_id: int
    end_page_id: int
    return_md: bool
    return_content_list: bool
    return_middle_json: bool
    return_images: bool
    response_format_zip: bool
    fmt: Optional[str]
    source_encoding: str = ""
    # Legacy /file_parse surface (new2.py 3.x callers): extra artifacts and the
    # task-status envelope in the JSON response.
    legacy: bool = False
    return_model_output: bool = False
    # FastGPT-only markdown post-processing switches. /file_parse keeps them
    # OFF so its output stays faithful to community-native MinerU behavior
    # (markdown references images/... and spreadsheets keep HTML <table>);
    # /v2/parse/file turns them ON for the FastGPT contract.
    inline_images: bool = True
    spreadsheet_pipe: bool = True
    # Community-native render options (/file_parse surface; defaults keep the
    # historical behavior):
    #   render_mode  - "" (DEFAULT: merged view) or "full" (per-page view with
    #                  page separators, no cross-page merges) for markdown/html.
    #   asset_base_url - prefix for images/... refs in markdown/content_list/
    #                  html/structured_content; empty = relative refs as-is.
    #   pdf_layout   - fmt=pdf only: auto | original | reflow (community default auto).
    #   include_source_map - fmt=html only: tag each rendered element with
    #                  data-docvortex-sources so output traces back to the
    #                  MiddleJson block it came from (MinerU 4.2.x).
    render_mode: str = ""
    asset_base_url: str = ""
    pdf_layout: str = ""
    include_source_map: bool = False


@dataclass
class FileResult:
    name: str
    markdown: str = ""
    images: dict[str, str] = field(default_factory=dict)
    content_list: Optional[list[dict[str, Any]]] = None
    middle_json: Optional[dict[str, Any]] = None
    model_output: Optional[dict[str, Any]] = None
    pages: int = 0
    rendered: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers (image inlining kept semantically identical to new2.py)
# ---------------------------------------------------------------------------

_IMAGE_REF_PATTERNS = (
    re.compile(r"!\[([^\]]*)\]\(([^)]*?/?images/[^)]+)\)"),
    re.compile(r"!\[([^\]]*)\]\((\./[^)]*?/?images/[^)]+)\)"),
    re.compile(r"!\[([^\]]*)\]\(([^)]*?_images/[^)]+)\)"),
)
_HTML_IMG_SRC = re.compile(r'(<img[^>]*\bsrc=")([^"]*?images/[^"]+)(")')


def replace_markdown_images(markdown: str, images_data: dict[str, str]) -> str:
    if not markdown or not images_data:
        return markdown

    def repl(match: re.Match) -> str:
        alt = match.group(1)
        filename = match.group(2).split("/")[-1]
        data_uri = images_data.get(filename)
        if not data_uri:
            return match.group(0)
        return f"![{alt if alt else filename}]({data_uri})"

    result = markdown
    for pattern in _IMAGE_REF_PATTERNS:
        result = pattern.sub(repl, result)

    def html_repl(match: re.Match) -> str:
        filename = match.group(2).split("/")[-1]
        data_uri = images_data.get(filename)
        return f"{match.group(1)}{data_uri or match.group(2)}{match.group(3)}"

    return _HTML_IMG_SRC.sub(html_repl, result)


def stitch_consecutive_markdown_images(markdown: str) -> str:
    """Collapse repeated adjacent standalone image lines into one line each."""
    if not markdown:
        return markdown
    pattern = re.compile(r"(!\[[^\]]*\]\(data:image/[^)]+\))(?:\s*\n\s*\1)+", re.MULTILINE)
    return pattern.sub(lambda m: m.group(1), markdown)


def validate_and_fix_images(result: FileResult) -> FileResult:
    """Drop unreferenced leftover images; nothing else to fix on 4.0 output."""
    if not result.images or not result.markdown:
        return result
    referenced = {m.split("/")[-1] for m in re.findall(r"\(([^)]*?images/[^)]+)\)", result.markdown)}
    referenced |= {m.split("/")[-1] for m in re.findall(r'src="([^"]*?images/[^"]+)"', result.markdown)}
    if referenced:
        result.images = {k: v for k, v in result.images.items() if k in referenced}
    return result


def normalize_stem(filename: str, index: int) -> str:
    stem = Path(filename or f"upload-{index}").stem
    stem = re.sub(r"[^\w\-.\u4e00-\u9fff]+", "_", stem).strip("._") or f"document-{index}"
    return stem


def _page_range_for(req: ParseRequest, suffix: str) -> str:
    """Explicit page_range wins; legacy start/end window only for PDF/images."""
    if req.page_range:
        return req.page_range
    if suffix not in PDF_IMAGE_EXTENSIONS:
        return ""
    start, end = req.start_page_id, req.end_page_id
    if start <= 0 and end >= 99999:
        return ""
    if end >= 99999:
        return f"{max(start + 1, 1)}-"
    return f"{max(start + 1, 1)}-{end + 1}"


def _effective_tier(tier: str, suffix: str) -> str:
    """Office/HTML/CSV/EPUB/OFD are flash-only native in 4.0; don't load a VLM for them."""
    if suffix not in PDF_IMAGE_EXTENSIONS:
        return "flash"
    return tier


def _html_tables_to_pipe(markdown: str) -> str:
    """Convert embedded HTML <table> blocks in markdown to pipe tables.

    FastGPT's native xlsx reader (SheetJS) always emits pipe tables, and its
    chunker/UI handle them far better than large HTML tables. DocVortex keeps
    rowspan/colspan structure as HTML; here we flatten spans into every covered
    cell (anchor text on the top-left, empties elsewhere) so the layout matches
    the original spreadsheet's visual grid. Tables too rich for pipe syntax
    (nested tables / images) are left as-is.
    """
    from bs4 import BeautifulSoup

    def span_attr(cell, name: str) -> int:
        try:
            return max(int(str(cell.get(name) or 1)), 1)
        except (TypeError, ValueError):
            return 1

    def cell_text(cell) -> str:
        parts = [p.get_text(" ", strip=True) for p in cell.find_all("p")]
        text = "<br>".join(p for p in parts if p) or cell.get_text(" ", strip=True)
        return text.replace("|", "\\|").replace("\n", " ").strip()

    def convert(match: re.Match) -> str:
        raw = match.group(0)
        soup = BeautifulSoup(raw, "html.parser")
        table = soup.find("table")
        if table is None or table.find("table") is not None or table.find("img") is not None:
            return raw
        rows = table.find_all("tr")
        if not rows:
            return raw

        grid: dict[tuple[int, int], str] = {}

        def ensure(r: int) -> None:
            width = max((c for (rr, c) in grid if rr == r), default=-1)
            for c in range(width + 1):
                grid.setdefault((r, c), "")

        for r, tr in enumerate(rows):
            ensure(r)
            c = 0
            for td in tr.find_all(["td", "th"], recursive=False):
                while (r, c) in used:
                    c += 1
                colspan, rowspan = span_attr(td, "colspan"), span_attr(td, "rowspan")
                text = cell_text(td)
                for dr in range(rowspan):
                    for dc in range(colspan):
                        used.add((r + dr, c + dc))
                        grid[(r + dr, c + dc)] = text if (dr == 0 and dc == 0) else ""
                c += colspan

        if not grid:
            return raw
        n_rows = max(r for r, _ in grid) + 1
        n_cols = max(c for _, c in grid) + 1
        body = [[grid.get((r, c), "") for c in range(n_cols)] for r in range(n_rows)]
        lines = ["| " + " | ".join(body[0]) + " |", "| " + " | ".join(["---"] * n_cols) + " |"]
        for row in body[1:]:
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)

    used: set[tuple[int, int]] = set()
    out_parts: list[str] = []
    last = 0
    for m in re.finditer(r"<table\b.*?</table>", markdown, flags=re.DOTALL):
        used.clear()
        out_parts.append(markdown[last : m.start()])
        out_parts.append(convert(m))
        last = m.end()
    out_parts.append(markdown[last:])
    return "".join(out_parts)


def _build_source_context(suffix: str, src: Path, req: ParseRequest) -> Optional[HtmlSourceContext]:
    """HTML/MHTML: give the analyzer the file's directory as the resource root so
    relative <img src=...> can resolve, plus an explicit transport encoding for
    non-UTF-8 documents. Single uploads land in their own temp dir, so the root
    never leaks other tenants' files."""
    if suffix not in ("html", "htm", "shtml", "mhtml", "mht"):
        return None
    encoding = req.source_encoding.strip() or None
    if encoding:
        try:
            "".encode(encoding)  # validate the codec name early
        except LookupError as exc:
            raise ValueError(f"unknown source_encoding: {encoding}") from exc
    return HtmlSourceContext(
        source_uri=src.as_uri(),
        local_resource_root=src.parent,
        transport_encoding=encoding,
    )


class _ModelOutputParser(MinerUParser):
    """在同步分析路径上截获原始 ModelJson。

    4.2.x 起 ``ParseResult`` 不再暴露 model output（官方将其内部化），但
    ``MinerUParser._run_analysis`` 仍返回 ``(MiddleJson, ModelJson)``，``parse``
    会把 ModelJson 丢弃。这里保留引用，供 return_model_output=true 使用。
    """

    model_output: Any = None

    def _run_analysis(self, prepared: Any) -> tuple[MiddleJson, Any]:
        middle_json, model_output = super()._run_analysis(prepared)
        self.model_output = model_output
        return middle_json, model_output


def _run_parse_sync(
    file_bytes: bytes, name: str, suffix: str, req: ParseRequest
) -> tuple[ParseResult, Optional[Any]]:
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"mineru3_{uuid.uuid4().hex[:8]}_"))
    try:
        src = tmp_dir / f"{name}.{suffix}"
        src.write_bytes(file_bytes)
        parser = _ModelOutputParser(
            tier=_effective_tier(req.tier, suffix),  # type: ignore[arg-type]
            parse_mode=req.parse_method,  # type: ignore[arg-type]
            image_analysis=req.image_analysis,
        )
        result = parser.parse(
            src,
            page_range=_page_range_for(req, suffix),
            source_context=_build_source_context(suffix, src, req),
        )
        # Only retain the (potentially large) raw model pages when requested.
        return result, (parser.model_output if req.return_model_output else None)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


SPREADSHEET_SUFFIXES = frozenset({"xlsx", "xls", "ods"})


def _fix_text(value: str) -> str:
    """Apply the configured transcription fixes to one string."""
    for pattern, target in TEXT_FIX_RULES:
        value = pattern.sub(target, value)
    return value


def _fix_content_strings(node: Any) -> bool:
    """Rewrite every ``content`` string in a serialized middle-json payload."""
    changed = False
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "content" and isinstance(value, str):
                fixed = _fix_text(value)
                if fixed != value:
                    node[key] = fixed
                    changed = True
            elif _fix_content_strings(value):
                changed = True
    elif isinstance(node, list):
        for item in node:
            if _fix_content_strings(item):
                changed = True
    return changed


def _apply_text_fixes(middle_json: MiddleJson) -> MiddleJson:
    """Correct known misread terms before materialization and rendering.

    Rewrites text spans and table content in the shared protocol, so every
    rendered target and the returned middle_json carry the same corrected text.
    """
    if not TEXT_FIX_RULES:
        return middle_json
    payload = middle_json.to_dict()
    if not _fix_content_strings(payload):
        return middle_json
    return MiddleJson.from_dict(payload)


def _needs_materialize(req: ParseRequest) -> bool:
    """Skip the image-materialization pass when no requested output references images.

    materialize_middle rasterizes/crops every visual block through a PDFium
    render pool — the dominant post-parse cost for image-heavy PDFs. Markdown,
    content_list, images-map, ZIP and asset-consuming render targets all embed
    or reference materialized image paths, so skipping is only safe when the
    response carries just middle_json/model_output (pure protocol output).
    """
    if req.return_md or req.return_content_list or req.return_images or req.response_format_zip:
        return True
    if req.fmt:
        return True
    return False


async def parse_one(file_bytes: bytes, name: str, suffix: str, req: ParseRequest) -> FileResult:
    if _format_semaphore is not None:
        async with _format_semaphore:
            result, model_output = await asyncio.to_thread(_run_parse_sync, file_bytes, name, suffix, req)
    else:
        result, model_output = await asyncio.to_thread(_run_parse_sync, file_bytes, name, suffix, req)

    # Opt-in vocabulary corrections for known OCR/VLM misreads; no-op when unset.
    if TEXT_FIX_RULES:
        result.middle_json = await asyncio.to_thread(_apply_text_fixes, result.middle_json)

    out = FileResult(name=name, pages=len(result.pages))

    # Materialize on demand: image assets become images/xxx refs + bytes (3.x shape).
    if _needs_materialize(req):
        middle_mat, assets = await asyncio.to_thread(materialize_middle, result.middle_json)
    else:
        middle_mat, assets = result.middle_json, {}
    materialized = ParseResult(middle_mat)

    from mineru.render import RenderMode

    # Single-image inputs have no running page header/footer, yet the layout/VLM
    # stage often labels a lone title band (or the only text) as `header` /
    # `aside_text`. DEFAULT mode intentionally drops those auxiliary blocks, so
    # an image could come back with an empty markdown while content_list still
    # held the text. FULL keeps every block for images; PDFs keep the caller's
    # choice because repeated headers there really are noise.
    md_mode = (
        RenderMode.FULL
        if req.render_mode == "full" or suffix in IMAGE_EXTENSIONS
        else RenderMode.DEFAULT
    )
    if req.return_md:
        out.markdown = await asyncio.to_thread(
            lambda: materialized.markdown(mode=md_mode, asset_base_url=req.asset_base_url)
        )
        # Spreadsheets (FastGPT path only): flatten DocVortex's HTML tables into
        # pipe tables to match SheetJS shape. Community-native /file_parse keeps
        # the HTML <table> with rowspan/colspan. See _html_tables_to_pipe.
        if req.spreadsheet_pipe and suffix in SPREADSHEET_SUFFIXES and "<table" in out.markdown:
            out.markdown = _html_tables_to_pipe(out.markdown)
    if req.return_content_list:
        from mineru.render import ContentListRenderOptions, RenderFormat, render

        out.content_list = await asyncio.to_thread(
            render,
            materialized.middle_json,
            RenderFormat.CONTENT_LIST,
            options=ContentListRenderOptions(asset_base_url=req.asset_base_url),
        )
    if req.return_middle_json:
        out.middle_json = await asyncio.to_thread(materialized.to_dict)
    if req.return_model_output and model_output is not None:
        # 3.x's _model.json equivalent: the raw pre-postprocess model pages.
        out.model_output = await asyncio.to_thread(
            lambda: model_output
            if isinstance(model_output, dict)
            else model_output.model_dump(mode="json", by_alias=True)
        )
    if req.return_images and assets:
        images: dict[str, str] = {}
        for rel_path, payload in assets.items():
            filename = os.path.basename(rel_path)
            mime = mimetypes.guess_type(filename)[0] or "image/jpeg"
            # GIF (and other unknown types) fall back to their declared mime.
            images[filename] = f"data:{mime};base64,{base64.b64encode(payload).decode()}"
        out.images = images
        # Community-native mode (inline_images=False, i.e. /file_parse): markdown
        # keeps images/xxx references like mineru-kit output; the data-URI map is
        # still returned for clients that want to resolve them.
        if out.markdown and req.inline_images:
            out.markdown = replace_markdown_images(out.markdown, out.images)
            out.markdown = stitch_consecutive_markdown_images(out.markdown)
            validate_and_fix_images(out)
    if req.fmt:
        from mineru.render import (
            DocxRenderOptions,
            EpubRenderOptions,
            HtmlRenderOptions,
            PdfRenderOptions,
            RenderFormat,
            render,
        )

        def asset_resolver(rel_path: str) -> bytes:
            key = rel_path.lstrip("./")
            if key in assets:
                return assets[key]
            basename = os.path.basename(key)
            for rel, payload in assets.items():
                if os.path.basename(rel) == basename:
                    return payload
            raise KeyError(f"asset not found: {rel_path}")

        fmt_upper = req.fmt.upper()
        options = None
        if req.fmt == "docx":
            options = DocxRenderOptions(asset_resolver=asset_resolver)
        elif req.fmt == "epub":
            options = EpubRenderOptions(asset_resolver=asset_resolver)
        elif req.fmt == "pdf":
            from mineru.render import PdfLayout

            layout = PdfLayout[req.pdf_layout.upper()] if req.pdf_layout else PdfLayout.AUTO
            options = PdfRenderOptions(asset_resolver=asset_resolver, layout=layout)
        elif req.fmt == "html":
            options = HtmlRenderOptions(
                mode=md_mode,
                asset_base_url=req.asset_base_url,
                include_source_map=req.include_source_map,
            )
        # The per-format options types are disjoint overloads of render(); the
        # dynamic fmt decision is validated above, so erase the literal types.
        fmt_enum: Any = RenderFormat[fmt_upper]
        render_options: Any = options
        render_result = await asyncio.to_thread(
            render, materialized.middle_json, fmt_enum, options=render_options
        )
        out.rendered[req.fmt] = render_result
    return out


def _join_markdown(results: list[FileResult]) -> str:
    """Concatenate per-file markdown for multi-file responses.

    FastGPT reads only the top-level ``markdown``/``pages`` fields, so leaving
    them empty while ``success`` is true looks like a successful parse of an
    empty document. Each part is prefixed with an HTML comment naming the source
    file (invisible once rendered) so callers can still tell them apart.
    """
    parts: list[str] = []
    for r in results:
        if not r.markdown:
            continue
        parts.append(f"<!-- file: {r.name} -->\n\n{r.markdown.strip()}")
    return "\n\n".join(parts)


def build_payload(results: list[FileResult], req: ParseRequest) -> dict[str, Any]:
    """Assemble the frozen FastGPT contract response (superset of markdown/pages)."""
    per_file: dict[str, dict[str, Any]] = {}
    for r in results:
        data: dict[str, Any] = {}
        if req.return_md:
            data["markdown"] = r.markdown
            data["md_content"] = r.markdown
        if req.return_content_list and r.content_list is not None:
            data["content_list"] = json.dumps(r.content_list, ensure_ascii=False)
        if req.return_middle_json and r.middle_json is not None:
            data["middle_json"] = json.dumps(r.middle_json, ensure_ascii=False)
        if req.return_model_output and r.model_output is not None:
            data["model_output"] = json.dumps(r.model_output, ensure_ascii=False)
        if req.return_images and r.images:
            data["images"] = r.images
        per_file[r.name] = data

    payload: dict[str, Any] = {
        "backend": f"mineru4-{req.tier}",
        "version": mineru.version.__version__,
        "results": per_file,
        "success": True,
        "message": "",
    }

    if len(results) == 1:
        single = results[0]
        payload["markdown"] = single.markdown
        payload["md_content"] = single.markdown
        payload["images"] = single.images
        payload["pages"] = single.pages
        if single.content_list is not None:
            payload["content_list"] = json.dumps(single.content_list, ensure_ascii=False)
        if req.return_model_output and single.model_output is not None:
            payload["model_output"] = json.dumps(single.model_output, ensure_ascii=False)
        # NOTE: new2.py keeps middle_json ONLY inside results.{name}; the
        # top-level payload has no middle_json key. Stay byte-compatible.
        if req.fmt and req.fmt in single.rendered:
            content = single.rendered[req.fmt]
            payload["format"] = req.fmt
            if isinstance(content, bytes):
                payload["format_content_b64"] = base64.b64encode(content).decode()
            elif isinstance(content, str):
                payload["format_content"] = content
            else:
                payload["format_content"] = content
    else:
        # Top-level fields are the only ones FastGPT reads; aggregate them so a
        # multi-file request cannot come back as "success with empty markdown".
        payload["markdown"] = _join_markdown(results)
        payload["md_content"] = payload["markdown"]
        merged_images: dict[str, str] = {}
        for single in results:
            for img_name, data_uri in single.images.items():
                key = img_name if img_name not in merged_images else f"{single.name}_{img_name}"
                merged_images[key] = data_uri
        payload["images"] = merged_images
        payload["pages"] = sum(single.pages for single in results)
    return payload


def build_zip_response(results: list[FileResult]) -> Response:
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for r in results:
            if r.markdown:
                zf.writestr(f"{r.name}/{r.name}.md", r.markdown)
            if r.content_list is not None:
                zf.writestr(f"{r.name}/{r.name}_content_list.json", json.dumps(r.content_list, ensure_ascii=False))
            if r.middle_json is not None:
                zf.writestr(f"{r.name}/{r.name}_middle.json", json.dumps(r.middle_json, ensure_ascii=False))
            if r.model_output is not None:
                zf.writestr(f"{r.name}/{r.name}_model.json", json.dumps(r.model_output, ensure_ascii=False))
            for img_name, data_uri in r.images.items():
                try:
                    zf.writestr(f"{r.name}/images/{img_name}", base64.b64decode(data_uri.split(",", 1)[1]))
                except Exception:
                    continue
            for fmt, content in r.rendered.items():
                if isinstance(content, bytes):
                    zf.writestr(f"{r.name}/{r.name}.{fmt}", content)
                elif isinstance(content, str):
                    zf.writestr(f"{r.name}/{r.name}.{fmt}", content)
                else:
                    zf.writestr(f"{r.name}/{r.name}.{fmt}.json", json.dumps(content, ensure_ascii=False))
    buf.seek(0)
    return Response(
        content=buf.read(),
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="mineru4_results.zip"'},
    )


def _validate_render_options(render_mode: str, pdf_layout: str, fmt: Optional[str]) -> tuple[str, str]:
    """Normalize and validate the community-native render option fields."""
    mode = (render_mode or "").strip().lower()
    if mode not in ("", "default", "full"):
        raise HTTPException(status_code=400, detail=f"Invalid render_mode '{render_mode}'. Allowed: default, full")
    mode = "" if mode in ("", "default") else "full"
    layout = (pdf_layout or "").strip().lower()
    if layout not in ("", "auto", "original", "reflow"):
        raise HTTPException(status_code=400, detail=f"Invalid pdf_layout '{pdf_layout}'. Allowed: auto, original, reflow")
    if layout and fmt != "pdf":
        raise HTTPException(status_code=400, detail="pdf_layout requires format=pdf")
    return mode, layout


async def parse_request_form(
    files: Annotated[Optional[list[UploadFile]], File(description="PDF, images, DOCX/PPTX/XLSX/DOC/PPT/XLS, RTF, ODF, EPUB, OFD, HTML/MHTML, CSV/TSV")] = None,
    # list, not a single UploadFile: FastAPI silently keeps ONLY the last part
    # when a client sends `file` more than once, which dropped files without any
    # error. A single part still arrives as a one-element list.
    file: Annotated[Optional[list[UploadFile]], File(description="FastGPT single-file field; repeated parts are all accepted")] = None,
    tier: Annotated[str, Form(description="Quality tier: flash, basic, standard, advanced")] = FASTGPT_TIER,
    parse_method: Annotated[str, Form(description="OCR mode for PDF/images: auto, txt, ocr")] = DEFAULT_OCR_MODE,
    image_analysis: Annotated[bool, Form(description="Enable image/chart analysis (VLM tiers)")] = True,
    page_range: Annotated[str, Form(description='4.0 page ranges for PDF, e.g. "1-5,8,r3-r1"; empty = all')] = "",
    start_page_id: Annotated[int, Form()] = 0,
    end_page_id: Annotated[int, Form()] = 99999,
    return_md: Annotated[bool, Form()] = True,
    return_content_list: Annotated[bool, Form()] = True,
    return_middle_json: Annotated[bool, Form()] = True,
    return_model_output: Annotated[bool, Form(description="Include the raw pre-postprocess model pages (model_output) in the response")] = False,
    return_images: Annotated[bool, Form()] = True,
    response_format_zip: Annotated[bool, Form()] = False,
    format: Annotated[Optional[str], Form(description="Optional 4.0 render target: html/latex/docx/epub/pdf/content_list/content_list_v2/structured_content")] = None,
    source_encoding: Annotated[str, Form(description="HTML/MHTML only: byte-stream encoding (e.g. gbk, big5); empty = auto-detect. Relative <img> in the HTML is resolved against the upload only.")] = "",
    render_mode: Annotated[str, Form(description="Markdown/HTML render mode: default (merged view) or full (per-page view). FastGPT path keeps default.")] = "",
    asset_base_url: Annotated[str, Form(description="Prefix for images/... refs in markdown/html/content_list outputs; empty = relative refs.")] = "",
    pdf_layout: Annotated[str, Form(description="format=pdf only: auto | original | reflow")] = "",
    include_source_map: Annotated[bool, Form(description="format=html only: tag elements with data-docvortex-sources so output traces back to MiddleJson blocks")] = False,
    inline_images: Annotated[bool, Form(description="Inline parsed images into markdown as base64 data URIs (FastGPT style). Set false to keep images/... refs, e.g. when the markdown is fed to an LLM")] = True,
) -> ParseRequest:
    actual_files: list[UploadFile] = []
    if files:
        actual_files.extend(files)
    if file:
        actual_files.extend(file)
    if not actual_files:
        raise HTTPException(status_code=400, detail="No files uploaded. Use 'file' or 'files' field.")

    actual_tier = (tier or FASTGPT_TIER).strip().lower()
    if actual_tier not in TIERS:
        raise HTTPException(status_code=400, detail=f"Invalid tier '{tier}'. Allowed: {', '.join(TIERS)}")
    actual_mode = (parse_method or DEFAULT_OCR_MODE).strip().lower()
    if actual_mode not in OCR_MODES:
        raise HTTPException(status_code=400, detail=f"Invalid parse_method '{parse_method}'. Allowed: {', '.join(OCR_MODES)}")
    actual_format: Optional[str] = None
    if format is not None and str(format).strip():
        actual_format = str(format).strip().lower()
        if actual_format not in RENDER_FORMATS:
            raise HTTPException(status_code=400, detail=f"Invalid format '{format}'. Allowed: {', '.join(RENDER_FORMATS)}")
    render_mode_norm, pdf_layout_norm = _validate_render_options(render_mode, pdf_layout, actual_format)

    return ParseRequest(
        files=actual_files,
        tier=actual_tier,
        parse_method=actual_mode,
        image_analysis=image_analysis,
        page_range=(page_range or "").strip(),
        start_page_id=start_page_id,
        end_page_id=end_page_id,
        return_md=return_md,
        return_content_list=return_content_list,
        return_middle_json=return_middle_json,
        return_model_output=return_model_output,
        return_images=return_images,
        response_format_zip=response_format_zip,
        fmt=actual_format,
        source_encoding=(source_encoding or "").strip(),
        render_mode=render_mode_norm,
        asset_base_url=(asset_base_url or "").strip(),
        pdf_layout=pdf_layout_norm,
        include_source_map=bool(include_source_map),
        inline_images=bool(inline_images),
    )


async def run_parse_jobs(request_options: ParseRequest) -> list[FileResult]:
    """Read and validate every upload, then parse them concurrently.

    Validation runs first so an oversized or unsupported batch fails before any
    GPU work. Parsing then fans out: parse_one gates the heavy VLM call behind
    the global _format_semaphore, so the files fill the engine without exceeding
    the configured concurrency, and gather keeps the request order.
    """
    prepared: list[tuple[bytes, str, str]] = []
    seen_stems: set[str] = set()
    total_bytes = 0
    for index, upload in enumerate(request_options.files):
        original_name = upload.filename or f"upload-{index}"
        file_bytes = await upload.read()
        if len(file_bytes) > MAX_FILE_SIZE:
            raise HTTPException(status_code=413, detail=f"File too large: {original_name}")
        if not file_bytes:
            raise HTTPException(status_code=400, detail=f"Empty file: {original_name}")
        total_bytes += len(file_bytes)
        if total_bytes > MAX_TOTAL_SIZE:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"Upload too large: {total_bytes / 1024 / 1024:.1f}MB total exceeds "
                    f"{MAX_TOTAL_SIZE_MB}MB (MINERU3_MAX_TOTAL_MB)"
                ),
            )
        suffix = Path(original_name).suffix.lstrip(".").lower()
        if suffix not in INPUT_EXTENSIONS:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {original_name}")

        stem = normalize_stem(original_name, index)
        while stem in seen_stems:
            stem = f"{stem}_{index}"
        seen_stems.add(stem)

        prepared.append((file_bytes, stem, suffix))

    if len(prepared) == 1:
        data, stem, suffix = prepared[0]
        return [await parse_one(data, stem, suffix, request_options)]
    return list(await asyncio.gather(*(parse_one(data, stem, suffix, request_options) for data, stem, suffix in prepared)))


@app.get("/health")
async def health() -> dict[str, Any]:
    from mineru.config import get_config

    cfg = get_config()
    return {
        "status": "healthy",
        "version": mineru.version.__version__,
        "default_tier": DEFAULT_TIER,
        "fastgpt_tier": FASTGPT_TIER,
        "tiers": list(TIERS),
        "formats": list(RENDER_FORMATS),
        "supported_extensions": sorted(INPUT_EXTENSIONS),
        "max_file_size_mb": MAX_FILE_SIZE / 1024 / 1024,
        "model_home": os.environ.get("MINERU_HOME", ""),
        "vlm_engine": _resolved_vlm_engine or cfg.model.vlm.engine,
        "vlm_server_url": bool(cfg.model.vlm.server_url),
        "small_backend": cfg.model.small_backend,
        "flash_layout_confidence_threshold": cfg.flash.layout_confidence_threshold,
        "text_fixes": len(TEXT_FIX_RULES),
        "llm_aided": {
            "title_leveling": cfg.llm_aided.features.title_leveling,
            "cross_page_table_cell_merge": cfg.llm_aided.features.cross_page_table_cell_merge,
            "model": cfg.llm_aided.model if (cfg.llm_aided.features.title_leveling or cfg.llm_aided.features.cross_page_table_cell_merge) else None,
        },
    }


@app.post(
    "/v2/parse/file",
    summary="Parse files (FastGPT customPdfParse compatible)",
)
async def file_parse(
    request_options: Annotated[ParseRequest, Depends(parse_request_form)],
):
    try:
        results = await run_parse_jobs(request_options)
    except HTTPException:
        raise
    except Exception as exc:
        from mineru.errors import InvalidRequestError

        if isinstance(exc, InvalidRequestError):  # 4.2.x input-boundary errors: encrypted/corrupted/unsupported file
            return JSONResponse(
                status_code=400,
                content={"success": False, "message": "Task execution failed", "error": str(exc)},
            )
        logger.exception("parse failed")
        return JSONResponse(
            status_code=409,
            content={"success": False, "message": "Task execution failed", "error": str(exc)},
        )

    if request_options.response_format_zip:
        return build_zip_response(results)
    return JSONResponse(status_code=200, content=build_payload(results, request_options))


async def parse_request_form_legacy(
    files: Annotated[Optional[list[UploadFile]], File(description="Upload files for parsing (PDF, images, office docs, ODF, EPUB, OFD, HTML/MHTML, CSV/TSV)")] = None,
    file: Annotated[Optional[list[UploadFile]], File(description="Single-file alias; repeated parts are all accepted")] = None,
    backend: Annotated[str, Form(description="3.x backend name, mapped to a 4.0 tier: pipeline->basic, vlm-*/hybrid*->standard")] = "pipeline",
    effort: Annotated[Optional[str], Form(description="(hybrid/vlm only) medium->standard, high->advanced")] = None,
    parse_method: Annotated[str, Form()] = "auto",
    image_analysis: Annotated[bool, Form()] = True,
    return_md: Annotated[bool, Form()] = True,
    return_middle_json: Annotated[bool, Form()] = True,
    return_model_output: Annotated[bool, Form()] = False,
    return_content_list: Annotated[bool, Form()] = True,
    return_images: Annotated[bool, Form()] = True,
    response_format_zip: Annotated[bool, Form()] = False,
    start_page_id: Annotated[int, Form()] = 0,
    end_page_id: Annotated[int, Form()] = 99999,
    lang_list: Annotated[Optional[list[str]], Form(description="(ignored on 4.0; language is handled natively)")] = None,
    formula_enable: Annotated[bool, Form(description="(4.0 always on)")] = True,
    table_enable: Annotated[bool, Form(description="(4.0 always on)")] = True,
    server_url: Annotated[Optional[str], Form(description="(ignored on 4.0; VLM engine is set service-side)")] = None,
    return_original_file: Annotated[bool, Form(description="(not supported on 4.0 yet)")] = False,
    client_side_output_generation: Annotated[bool, Form(description="(not supported on 4.0; server always generates)")] = False,
    inline_images: Annotated[bool, Form(description="Community /file_parse keeps markdown image refs (images/...); set true to inline base64 data URIs (FastGPT style). The images map is always returned with return_images=true.")] = False,
    render_mode: Annotated[str, Form(description="Community render mode for markdown/html: default (merged view) or full (per-page view with page separators)")] = "",
    asset_base_url: Annotated[str, Form(description="Prefix for images/... refs in markdown/content_list outputs; empty = relative refs")] = "",
) -> ParseRequest:
    actual_files: list[UploadFile] = []
    if files:
        actual_files.extend(files)
    if file:
        actual_files.extend(file)
    if not actual_files:
        raise HTTPException(status_code=400, detail="No files uploaded. Use 'file' or 'files' field.")

    actual_backend = (backend or "pipeline").strip().lower()
    if actual_backend not in LEGACY_BACKEND_TO_TIER:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid backend '{backend}'. Allowed: {', '.join(LEGACY_BACKEND_TO_TIER)}",
        )
    actual_tier = LEGACY_BACKEND_TO_TIER[actual_backend]
    if effort is not None and str(effort).strip():
        mapped = LEGACY_EFFORT_TO_TIER.get(str(effort).strip().lower())
        if mapped is None:
            raise HTTPException(status_code=400, detail=f"Invalid effort '{effort}'. Allowed: medium, high")
        actual_tier = mapped

    actual_mode = (parse_method or "auto").strip().lower()
    if actual_mode not in OCR_MODES:
        raise HTTPException(status_code=400, detail=f"Invalid parse_method '{parse_method}'. Allowed: {', '.join(OCR_MODES)}")

    render_mode_norm, _ = _validate_render_options(render_mode, "", None)

    return ParseRequest(
        files=actual_files,
        tier=actual_tier,
        parse_method=actual_mode,
        image_analysis=image_analysis,
        page_range="",
        start_page_id=start_page_id,
        end_page_id=end_page_id,
        return_md=return_md,
        return_content_list=return_content_list,
        return_middle_json=return_middle_json,
        return_images=return_images,
        response_format_zip=response_format_zip,
        fmt=None,
        legacy=True,
        return_model_output=return_model_output,
        inline_images=bool(inline_images),
        spreadsheet_pipe=False,
        render_mode=render_mode_norm,
        asset_base_url=(asset_base_url or "").strip(),
    )


@app.post(
    "/file_parse",
    summary="Synchronously parse uploaded files (MinerU native surface, 3.x-compatible form)",
)
async def file_parse_legacy(
    request_options: Annotated[ParseRequest, Depends(parse_request_form_legacy)],
):
    import time

    task_id = f"sync-{uuid.uuid4().hex[:12]}"
    created_at = time.time()
    try:
        results = await run_parse_jobs(request_options)
    except HTTPException:
        raise
    except Exception as exc:
        from mineru.errors import InvalidRequestError

        if isinstance(exc, InvalidRequestError):  # 4.2.x input-boundary errors: encrypted/corrupted/unsupported file
            return JSONResponse(
                status_code=400,
                content={
                    "task_id": task_id,
                    "status": "failed",
                    "backend": f"mineru4-{request_options.tier}",
                    "file_names": [],
                    "created_at": created_at,
                    "started_at": created_at,
                    "completed_at": time.time(),
                    "error": str(exc),
                    "message": "Task execution failed",
                },
            )
        logger.exception("file_parse failed")
        return JSONResponse(
            status_code=409,
            content={
                "task_id": task_id,
                "status": "failed",
                "backend": f"mineru4-{request_options.tier}",
                "file_names": [],
                "created_at": created_at,
                "started_at": created_at,
                "completed_at": time.time(),
                "error": str(exc),
                "message": "Task execution failed",
            },
        )

    if request_options.response_format_zip:
        return build_zip_response(results)

    payload = build_payload(results, request_options)
    # new2.py's /file_parse envelope carries the terminal task status inline.
    payload = {
        "task_id": task_id,
        "status": "completed",
        "backend": payload["backend"],
        "file_names": [r.name for r in results],
        "created_at": created_at,
        "started_at": created_at,
        "completed_at": time.time(),
        "error": None,
        **payload,
    }
    return JSONResponse(status_code=200, content=payload)


def _apply_llm_aided_config() -> str:
    """Swap an env-built LLMAidedConfig into the mineru process config.

    `backend.analyze.doc_analyze` reads `get_config().llm_aided` per request, so
    a startup mutation applies to every parse without touching
    $MINERU_HOME/config.yaml. The constructor re-validates the enabled-feature
    credential requirements, so a half-configured rollout fails fast here.
    """
    if not (LLM_AIDED_ENABLED_TITLE or LLM_AIDED_ENABLED_TABLE):
        return "disabled"
    if not LLM_AIDED_API_KEY:
        raise RuntimeError(
            "MINERU3_LLM_TITLE_LEVELING / MINERU3_LLM_TABLE_MERGE is enabled "
            "but MINERU3_LLM_API_KEY is empty"
        )
    from mineru.config import LLMAidedConfig, LLMAidedFeaturesConfig, get_config

    enable_thinking: Optional[bool] = None
    if LLM_AIDED_THINKING_RAW in ("1", "true", "yes", "on"):
        enable_thinking = True
    elif LLM_AIDED_THINKING_RAW in ("0", "false", "no", "off"):
        enable_thinking = False
    get_config().llm_aided = LLMAidedConfig(
        api_key=LLM_AIDED_API_KEY,
        base_url=LLM_AIDED_BASE_URL,
        model=LLM_AIDED_MODEL,
        enable_thinking=enable_thinking,
        max_concurrency=LLM_AIDED_MAX_CONCURRENCY,
        features=LLMAidedFeaturesConfig(
            title_leveling=LLM_AIDED_ENABLED_TITLE,
            cross_page_table_cell_merge=LLM_AIDED_ENABLED_TABLE,
        ),
    )
    return f"title_leveling={LLM_AIDED_ENABLED_TITLE} table_merge={LLM_AIDED_ENABLED_TABLE} model={LLM_AIDED_MODEL}"


def _apply_vlm_engine() -> str:
    """Pin the VLM engine when MINERU3_VLM_ENGINE is set; return the effective name.

    MinerU's `auto` selection silently picks llama-cpp when vllm is not
    installed in the running interpreter, and llama-cpp needs the GGUF repo. On
    a machine that never downloaded it, that surfaces as a confusing "Model repo
    ... is not ready" error at first VLM-tier parse. Pinning the engine
    (typically `vllm`) plus verifying its modules here turns that into a clear
    missing-dependency failure at startup instead.
    """
    global _resolved_vlm_engine
    if VLM_ENGINE not in VLM_ENGINES:
        raise RuntimeError(f"MINERU3_VLM_ENGINE must be one of {VLM_ENGINES}, got {VLM_ENGINE!r}")
    from mineru.config import get_config

    if VLM_ENGINE:
        get_config().model.vlm.engine = VLM_ENGINE
    from mineru.model.runtime.device import module_available
    from mineru.model.vlm.selector import VLM_REQUIRED_MODULES, resolve_vlm_engine

    resolved = resolve_vlm_engine(get_config().model.vlm.engine)
    # `auto` only checks find_spec(); an explicit pin bypasses that check entirely,
    # so verify the chosen engine's modules against THIS interpreter at startup.
    # Otherwise the failure only appears later inside the background warm-up and
    # reads like a model-download error.
    missing = [name for name in VLM_REQUIRED_MODULES.get(resolved, ()) if not module_available(name)]
    if missing:
        raise RuntimeError(
            f"VLM engine {resolved!r} is selected, but {', '.join(missing)} is not installed for "
            f"{sys.executable}. Install it in that interpreter or set MINERU_PY to an env that has "
            f"it; use MINERU3_VLM_ENGINE=llama-cpp only if you also have the GGUF repo."
        )
    _resolved_vlm_engine = resolved
    return resolved


def _apply_flash_config() -> str:
    """Apply MINERU3_FLASH_LAYOUT_CONFIDENCE to the 4.3.0 Flash fallback threshold.

    The value lives in the process config singleton and is read per request by
    the Flash/TXT native PDF path. Empty keeps the official default (0.90).
    """
    from mineru.config import get_config

    cfg = get_config()
    raw = FLASH_LAYOUT_CONFIDENCE_RAW
    if not raw:
        return f"{cfg.flash.layout_confidence_threshold:.2f} (default)"
    try:
        value = float(raw)
    except ValueError as exc:
        raise RuntimeError(
            f"MINERU3_FLASH_LAYOUT_CONFIDENCE must be a float in [0, 1], got {raw!r}"
        ) from exc
    if not 0.0 <= value <= 1.0:
        raise RuntimeError(f"MINERU3_FLASH_LAYOUT_CONFIDENCE must be in [0, 1], got {value}")
    cfg.flash.layout_confidence_threshold = value
    return f"{value:.2f}"


def main() -> None:
    global _format_semaphore

    @click.command()
    @click.option("--host", default="0.0.0.0", help="Bind host (FastGPT reaches this over the network)")
    @click.option("--port", default=int(os.environ.get("MINERU3_PORT", "7434")), help="Bind port")
    @click.option("--concurrency", default=int(os.environ.get("MINERU3_CONCURRENCY", "3")), help="Max concurrent parses")
    @click.option("--enable-docs/--no-docs", default=True, help="Expose /docs")
    def cli(host: str, port: int, concurrency: int, enable_docs: bool) -> None:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        # vLLM's engine core shells out to `ninja` (and other toolchain binaries)
        # that live next to the interpreter in the conda env's bin. When this
        # service is launched by absolute path (mineru.sh), that dir is not on
        # PATH, so the engine core dies with `FileNotFoundError: 'ninja'`.
        bin_dir = str(Path(sys.executable).resolve().parent)
        path_parts = os.environ.get("PATH", "").split(os.pathsep)
        if bin_dir not in path_parts:
            os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
        _format_semaphore = asyncio.Semaphore(max(concurrency, 1))
        if not enable_docs:
            app.docs_url = None
            app.redoc_url = None
            app.openapi_url = None
        if not os.environ.get("MINERU_HOME"):
            logger.warning("MINERU_HOME is not set; 4.0 will use ~/.mineru/models")
        llm_aided_status = _apply_llm_aided_config()
        vlm_engine = _apply_vlm_engine()
        flash_confidence = _apply_flash_config()
        logger.info(
            "MinerU %s | python=%s | default tier=%s | model_home=%s | cwd=%s | llm_aided=%s | text_fixes=%d "
            "| concurrency=%d | prewarm=%s(%dp) | vlm_engine=%s | flash_conf=%s",
            mineru.version.__version__, sys.executable, DEFAULT_TIER, os.environ.get("MINERU_HOME", ""), os.getcwd(),
            llm_aided_status, len(TEXT_FIX_RULES), max(concurrency, 1),
            "on" if _vlm_pre_warm_needed() else "off", PREWARM_PAGES, vlm_engine, flash_confidence,
        )
        uvicorn.run(app, host=host, port=port, log_level="info")

    cli()


if __name__ == "__main__":
    main()
