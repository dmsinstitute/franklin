"""Studio Documentation serves the docs library under docs/library/."""

from __future__ import annotations

from physical_agent.hardware.doc_render import (
    clear_docs_caches,
    docs_library_root,
    docs_manifest_path,
    iter_doc_pages,
    load_docs_manifest,
    markdown_to_html,
    product_docs_path,
    render_library_index,
    render_library_page,
    resolve_doc_page,
)


def setup_function() -> None:
    clear_docs_caches()


def test_manifest_and_pages_exist() -> None:
    assert docs_manifest_path().is_file()
    sections = load_docs_manifest()
    assert len(sections) >= 8
    pages = iter_doc_pages(sections)
    assert len(pages) >= 40
    root = docs_library_root()
    missing = [p.file for p in pages if not (root / p.file).is_file()]
    assert missing == []


def test_library_index_lists_sections() -> None:
    page = render_library_index()
    assert "Docs library" in page
    assert "Getting started" in page
    assert "/reference/overview" in page
    assert "/reference/mcp-design" in page
    assert "/reference/check-tables" in page


def test_library_page_renders_and_rewrites_links() -> None:
    title, body, source = render_library_page("overview")
    assert title == "What Franklin is"
    assert source == "overview.md"
    assert "Physical IDE" in body
    assert 'href="/reference/studio"' in body
    assert "studio.md" not in body or "/reference/studio" in body


def test_resolve_unknown_slug() -> None:
    assert resolve_doc_page("no-such-page-xyz") is None


def test_markdown_tables_and_headings_render() -> None:
    html = markdown_to_html(
        "# Title\n\n## Section One\n\nHello **world** and `code`.\n\n"
        "| A | B |\n| --- | --- |\n| 1 | 2 |\n\n- item\n"
        "[Studio](studio.md)\n"
    )
    assert "<h1 id='title'>Title</h1>" in html
    assert "<h2 id='section-one'>Section One</h2>" in html
    assert "<b>world</b>" in html
    assert "<code>code</code>" in html
    assert "<table class='ref'>" in html
    assert "<li>item</li>" in html
    assert 'href="/reference/studio"' in html


def test_reference_index_page() -> None:
    from physical_agent.hardware import app as studio_app

    class _Fake:
        pass

    page = studio_app._Handler._reference_page(_Fake()).decode("utf-8")
    assert "Docs library" in page
    assert "docs/library" in page
    assert "/reference/campaign" in page
    assert "docs-nav" in page


def test_reference_slug_page() -> None:
    from physical_agent.hardware import app as studio_app

    class _Fake:
        pass

    page = studio_app._Handler._reference_page(_Fake(), slug="campaign").decode("utf-8")
    assert "Design campaign" in page
    assert "campaign.md" in page
    assert "docs-nav" in page
    assert "run_design_campaign" in page or "design_campaign" in page


def test_legacy_franklin_md_still_present() -> None:
    assert product_docs_path().is_file()
