"""Add the institute's links to HTML served by the public sites."""

from html.parser import HTMLParser
import re

from .public_hosts import PUBLIC_HOSTS, is_bio_public_host, request_hostname

HUB = "https://dmsinstitute.org"


class _PageRegions(HTMLParser):
    """Find insertion offsets without reserializing the existing page."""

    def __init__(self, source: str) -> None:
        super().__init__(convert_charrefs=False)
        self._line_start = [0, *(match.end() for match in re.finditer("\n", source))]
        self.after: dict[str, int] = {}
        self.before: dict[str, int] = {}

    def _offset(self) -> int:
        line, column = self.getpos()
        return self._line_start[line - 1] + column

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "h1":
            self.before.setdefault("h1", self._offset())
        if tag in {"body", "main"}:
            raw = self.get_starttag_text()
            if raw is not None:
                self.after.setdefault(tag, self._offset() + len(raw))

    def handle_endtag(self, tag: str) -> None:
        if tag in {"nav", "header", "footer", "main", "body", "html"}:
            self.before.setdefault(tag, self._offset())


def public_institute_links(payload: bytes, host: str | None, kind: str) -> bytes:
    """Add navigation and attribution to full HTML documents on public hosts."""
    if request_hostname(host) not in PUBLIC_HOSTS or kind.split(";", 1)[0] != "text/html":
        return payload

    source = payload.decode("utf-8")
    if 'data-dms-institute="nav"' in source:
        return payload
    regions = _PageRegions(source)
    regions.feed(source)
    regions.close()
    # Some standalone pages omit body tags. Use the first visible region
    # and place the footer before the final closing tag, if one is present.
    body_start = regions.after.get("body", regions.before.get("h1"))
    main_start = regions.after.get("main", body_start)
    if main_start is None:
        return payload
    body_end = regions.before.get("body", regions.before.get("html", len(source)))

    header_end = regions.before.get("header", regions.before.get("nav"))
    link = (
        f'<a href="{HUB}" data-dms-institute="nav" '
        'style="color:inherit;font-size:.75rem;white-space:nowrap">DMS Institute</a>'
    )
    if header_end is None:
        header_end = main_start
        link = f'<nav aria-label="Institute" style="margin-bottom:.55rem">{link}</nav>'

    prefix = "PhysIDE is"
    if is_bio_public_host(host):
        prefix = 'Franklin Bio is part of <a href="https://physide.org">PhysIDE</a>,'
    attribution = (
        f'<div data-dms-institute="footer" style="font-size:.75rem;line-height:1.5">'
        f'{prefix} a project of the <a href="{HUB}">Dynamical Motif Systems Institute</a>. '
        f'<a href="{HUB}/tools/">Tools</a> · <a href="{HUB}/contact/">Contact</a></div>'
    )
    footer_end = regions.before.get("footer")
    if footer_end is None:
        footer_end = regions.before.get("main", body_end)
        attribution = f'<footer style="margin-top:1rem">{attribution}</footer>'

    for offset, fragment in sorted(((header_end, link), (footer_end, attribution)), reverse=True):
        source = source[:offset] + fragment + source[offset:]
    return source.encode("utf-8")
