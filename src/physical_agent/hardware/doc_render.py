"""Render the docs library for Design Studio ``/reference``.

Studio Documentation is a multi-page library under ``docs/library/``, indexed
by ``docs/library/manifest.md``. Do not reintroduce a hardcoded parallel copy
of product docs in ``app.py``.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import yaml

from physical_agent.safety import repository_root

_INLINE_CODE = re.compile(r"`([^`]+)`")
_BOLD = re.compile(r"\*\*([^*]+)\*\*")
_LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_HEADING = re.compile(r"^(#{1,3})\s+(.+)$")
_YAML_FENCE = re.compile(
    r"```yaml\s*\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)


@dataclass(frozen=True)
class DocPage:
    slug: str
    title: str
    file: str


@dataclass(frozen=True)
class DocSection:
    id: str
    title: str
    pages: tuple[DocPage, ...]


def docs_library_root() -> Path:
    """Absolute path to ``docs/library``."""

    return repository_root() / "docs" / "library"


def docs_manifest_path() -> Path:
    return docs_library_root() / "manifest.md"


def product_docs_path() -> Path:
    """Legacy single-file product reference (still in repo for agents)."""

    return repository_root() / "docs" / "franklin.md"


def _slug(title: str) -> str:
    text = title.strip().lower()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    return text.strip("-") or "section"


@lru_cache(maxsize=1)
def load_docs_manifest(path: Path | None = None) -> tuple[DocSection, ...]:
    """Parse the YAML TOC embedded in ``manifest.md``."""

    target = path or docs_manifest_path()
    text = target.read_text(encoding="utf-8")
    match = _YAML_FENCE.search(text)
    if not match:
        raise ValueError(f"no yaml fence in docs manifest: {target}")
    data = yaml.safe_load(match.group(1))
    sections: list[DocSection] = []
    for raw in data.get("sections") or []:
        pages = tuple(
            DocPage(
                slug=str(page["slug"]),
                title=str(page["title"]),
                file=str(page["file"]),
            )
            for page in (raw.get("pages") or [])
        )
        sections.append(
            DocSection(
                id=str(raw["id"]),
                title=str(raw["title"]),
                pages=pages,
            )
        )
    return tuple(sections)


def iter_doc_pages(
    sections: tuple[DocSection, ...] | None = None,
) -> list[DocPage]:
    """Flat list of pages in manifest order."""

    toc = sections if sections is not None else load_docs_manifest()
    return [page for section in toc for page in section.pages]


def resolve_doc_page(slug: str) -> DocPage | None:
    """Look up a page by slug; also accept bare filenames without ``.md``."""

    key = slug.strip().strip("/")
    if key.endswith(".md"):
        key = key[:-3]
    for page in iter_doc_pages():
        if page.slug == key:
            return page
    # Allow serving alias markdown files that are not in the TOC.
    candidate = docs_library_root() / f"{key}.md"
    if candidate.is_file() and ".." not in key and "/" not in key:
        return DocPage(slug=key, title=key.replace("-", " ").title(), file=f"{key}.md")
    return None


def library_page_path(page: DocPage) -> Path:
    root = docs_library_root().resolve()
    target = (root / page.file).resolve()
    if not str(target).startswith(str(root)) or not target.is_file():
        raise FileNotFoundError(page.file)
    return target


def _doc_href(href: str, *, prefix: str = "/reference") -> str:
    """Map relative ``foo.md`` / ``foo`` links onto ``{prefix}/foo``."""

    if href.startswith(("http://", "https://", "/", "#", "mailto:")):
        return href
    path, _, frag = href.partition("#")
    name = path.strip()
    if name.endswith(".md"):
        name = name[:-3]
    if not name or "/" in name or "\\" in name or name.startswith("."):
        return href
    base = f"{prefix.rstrip('/')}/{name}"
    return f"{base}#{frag}" if frag else base


def _inline(text: str, *, link_prefix: str = "/reference", render_links: bool = True) -> str:
    """Escape, then apply a few markdown inline forms."""

    parts: list[str] = []
    last = 0
    for match in _INLINE_CODE.finditer(text):
        parts.append(html.escape(text[last : match.start()]))
        parts.append(f"<code>{html.escape(match.group(1))}</code>")
        last = match.end()
    parts.append(html.escape(text[last:]))
    escaped = "".join(parts)

    def bold(match: re.Match[str]) -> str:
        return f"<b>{match.group(1)}</b>"

    escaped = _BOLD.sub(bold, escaped)

    def link(match: re.Match[str]) -> str:
        label = match.group(1)
        href = _doc_href(match.group(2), prefix=link_prefix)
        return f'<a href="{html.escape(href, quote=True)}">{label}</a>'

    return _LINK.sub(link, escaped) if render_links else escaped


def _is_table_row(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and stripped.endswith("|")


def _is_table_sep(line: str) -> bool:
    stripped = line.strip().strip("|")
    if not stripped:
        return False
    return all(ch in "-:| " for ch in stripped) and "-" in stripped


def _table_cells(line: str) -> list[str]:
    inner = line.strip().strip("|")
    return [cell.strip() for cell in inner.split("|")]


def markdown_to_html(
    source: str, *, page_toc: bool = True, link_prefix: str = "/reference", render_links: bool = True
) -> str:
    """Small markdown subset → HTML for Studio docs pages."""

    lines = source.replace("\r\n", "\n").split("\n")
    out: list[str] = []
    toc: list[tuple[str, str]] = []
    i = 0
    paragraph: list[str] = []
    list_items: list[str] = []
    in_code = False
    code_lines: list[str] = []

    def inline(text: str) -> str:
        return _inline(text, link_prefix=link_prefix, render_links=render_links)

    def flush_paragraph() -> None:
        nonlocal paragraph
        if paragraph:
            out.append(f"<p class='lede'>{inline(' '.join(paragraph))}</p>")
            paragraph = []

    def flush_list() -> None:
        nonlocal list_items
        if list_items:
            items = "".join(f"<li>{inline(item)}</li>" for item in list_items)
            out.append(f"<ul class='doc-list'>{items}</ul>")
            list_items = []

    while i < len(lines):
        line = lines[i]
        if in_code:
            if line.startswith("```"):
                body = html.escape("\n".join(code_lines))
                out.append(f"<pre><code>{body}</code></pre>")
                code_lines = []
                in_code = False
            else:
                code_lines.append(line)
            i += 1
            continue

        if line.startswith("```"):
            flush_paragraph()
            flush_list()
            in_code = True
            code_lines = []
            i += 1
            continue

        if line.strip() == "---":
            flush_paragraph()
            flush_list()
            out.append("<hr class='doc-rule'>")
            i += 1
            continue

        heading = _HEADING.match(line)
        if heading:
            flush_paragraph()
            flush_list()
            level = len(heading.group(1))
            title = heading.group(2).strip()
            anchor = _slug(title)
            if level <= 2:
                toc.append((anchor, title))
            tag = f"h{level}"
            alias = ""
            if anchor.startswith("check-reference"):
                alias = " id='checks'"
            elif anchor == "check-reference-tables":
                alias = " id='checks'"
            out.append(
                f"<{tag} id='{html.escape(anchor)}'{alias}>{inline(title)}</{tag}>"
            )
            i += 1
            continue

        if _is_table_row(line) and i + 1 < len(lines) and _is_table_sep(lines[i + 1]):
            flush_paragraph()
            flush_list()
            headers = _table_cells(line)
            i += 2
            rows: list[list[str]] = []
            while i < len(lines) and _is_table_row(lines[i]):
                rows.append(_table_cells(lines[i]))
                i += 1
            head = "".join(f"<th>{inline(cell)}</th>" for cell in headers)
            body_rows = []
            for row in rows:
                while len(row) < len(headers):
                    row.append("")
                body_rows.append(
                    "<tr>"
                    + "".join(
                        f"<td>{inline(cell)}</td>" for cell in row[: len(headers)]
                    )
                    + "</tr>"
                )
            out.append(
                "<table class='ref'><thead><tr>"
                + head
                + "</tr></thead><tbody>"
                + "".join(body_rows)
                + "</tbody></table>"
            )
            continue

        stripped = line.strip()
        if stripped.startswith(("- ", "* ")):
            flush_paragraph()
            list_items.append(stripped[2:].strip())
            i += 1
            continue

        if not stripped:
            flush_paragraph()
            flush_list()
            i += 1
            continue

        flush_list()
        paragraph.append(stripped)
        i += 1

    flush_paragraph()
    flush_list()
    if in_code and code_lines:
        out.append(f"<pre><code>{html.escape(chr(10).join(code_lines))}</code></pre>")

    nav_html = ""
    if page_toc and toc:
        # Skip the page H1 in the mini-TOC when present.
        entries = [(a, t) for a, t in toc if a != _slug(toc[0][1]) or len(toc) == 1]
        if len(toc) > 1:
            entries = toc[1:]
        if entries:
            nav = " · ".join(
                f"<a href='#{html.escape(anchor)}'>{html.escape(title)}</a>"
                for anchor, title in entries
            )
            nav_html = f"<p class='note doc-toc'>{nav}</p>"
    return "<div class='doc'>" + nav_html + "".join(out) + "</div>"


def render_library_nav(*, active: str | None = None) -> str:
    """Sidebar HTML for the docs library."""

    sections = load_docs_manifest()
    chunks: list[str] = [
        "<nav class='docs-nav' aria-label='Documentation'>",
        "<a class='docs-nav-home' href='/reference'>Docs library</a>",
    ]
    for section in sections:
        chunks.append(f"<div class='docs-nav-section'>")
        chunks.append(
            f"<div class='docs-nav-heading'>{html.escape(section.title)}</div>"
        )
        chunks.append("<ul>")
        for page in section.pages:
            cls = " class='active'" if page.slug == active else ""
            chunks.append(
                "<li>"
                f"<a href='/reference/{html.escape(page.slug, quote=True)}'{cls}>"
                f"{html.escape(page.title)}</a></li>"
            )
        chunks.append("</ul></div>")
    chunks.append("</nav>")
    return "".join(chunks)


def render_library_index() -> str:
    """Landing page listing every section and page."""

    sections = load_docs_manifest()
    parts: list[str] = [
        "<div class='doc'>",
        "<h1 id='docs-library'>Docs library</h1>",
        "<p class='lede'>Franklin product documentation for Design Studio, "
        "MCP agents, and the CLI. Agents propose; verifiers decide. "
        "Source pages live under <code>docs/library/</code>.</p>",
    ]
    for section in sections:
        parts.append(f"<h2 id='{html.escape(_slug(section.title))}'>"
                     f"{html.escape(section.title)}</h2>")
        parts.append("<ul class='doc-list'>")
        for page in section.pages:
            parts.append(
                "<li>"
                f"<a href='/reference/{html.escape(page.slug, quote=True)}'>"
                f"{html.escape(page.title)}</a></li>"
            )
        parts.append("</ul>")
    parts.append("</div>")
    return "".join(parts)


def render_library_page(slug: str) -> tuple[str, str, str]:
    """Return ``(title, body_html, source_name)`` for a library slug.

    Raises ``FileNotFoundError`` when the slug is unknown or the file is
    missing.
    """

    page = resolve_doc_page(slug)
    if page is None:
        raise FileNotFoundError(slug)
    path = library_page_path(page)
    body = markdown_to_html(path.read_text(encoding="utf-8"))
    return page.title, body, path.name


def wrap_docs_shell(*, title: str, body: str, active: str | None = None,
                    footnote: str = "") -> str:
    """Nav + article layout used by Studio Documentation."""

    nav = render_library_nav(active=active)
    return (
        f"<div class='docs-shell'>{nav}"
        f"<article class='docs-article'>{body}{footnote}</article></div>"
    )


def render_product_docs(*, path: Path | None = None) -> str:
    """Load and render the legacy monolith ``docs/franklin.md``.

    Prefer the docs library for Studio; this remains for tests and agents that
    still open the single file.
    """

    target = path or product_docs_path()
    if not target.is_file():
        return (
            "<h1>Documentation</h1>"
            "<p class='lede'>Product reference markdown is missing at "
            f"<code>{html.escape(str(target))}</code>.</p>"
        )
    return markdown_to_html(target.read_text(encoding="utf-8"))


def clear_docs_caches() -> None:
    """Drop cached manifest (used by tests)."""

    load_docs_manifest.cache_clear()


__all__ = [
    "DocPage",
    "DocSection",
    "clear_docs_caches",
    "docs_library_root",
    "docs_manifest_path",
    "iter_doc_pages",
    "load_docs_manifest",
    "markdown_to_html",
    "product_docs_path",
    "render_library_index",
    "render_library_nav",
    "render_library_page",
    "render_product_docs",
    "resolve_doc_page",
    "wrap_docs_shell",
]
