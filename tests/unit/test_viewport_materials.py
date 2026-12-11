"""The viewport's material table must cover the catalogue.

A material with no appearance does not raise anywhere — it silently falls back
to default grey plastic, so a chrome shaft, a PCB and a zinc casting all render
as the same matte nothing. That is exactly what had happened to POM, FR-4, cast
zinc, silicone rubber and chrome-plated steel: five materials shipped, none of
them visible as itself.

The appearance table therefore lives in Python next to the catalogue, and this
file is what makes adding a material without an appearance a failing test.
"""

from __future__ import annotations

import json
import re

import pytest

from physical_agent.hardware.catalogue import CATALOGUE, SAMPLE_ARGUMENTS
from physical_agent.hardware.partspec import MATERIAL_COLOUR
from physical_agent.hardware.printed import PRINTED_PARTS
from physical_agent.hardware.ui import (EDITOR_HTML, MATERIAL_ALIASES,
                                        MATERIAL_APPEARANCE)


def _shader_surface_classes() -> set[int]:
    """Surface classes the fragment shader actually branches on.

    Read out of the shader source rather than written down as ``range(8)``.
    The hardcoded form was a second copy of a fact the shader already states,
    and it went stale the moment terrain added classes 8 and 9: the test
    reported "surface class 8 has no branch in the shader" about a branch that
    was right there. Deriving it means adding a class to the shader is enough,
    and *removing* one still fails loudly for any material left pointing at it.
    """

    classes = {int(value) for value in
               re.findall(r"surface\s*==\s*(\d+)", EDITOR_HTML)}
    # Class 0 is the default path — no branch, so it never appears in a
    # comparison, and every material that names it is correct.
    return classes | {0}


#: Surface classes the fragment shader actually branches on.
KNOWN_SURFACE_CLASSES = _shader_surface_classes()


def materials_in_use() -> set[str]:
    used: set[str] = set()
    for name, builder in CATALOGUE.items():
        for solid in builder(**SAMPLE_ARGUMENTS.get(name, {})).solids:
            used.add(solid.material)
    for builder in PRINTED_PARTS.values():
        for solid in builder().part.solids:
            used.add(solid.material)
    return used


def test_every_material_in_the_catalogue_has_an_appearance() -> None:
    missing = sorted(materials_in_use() - set(MATERIAL_APPEARANCE))
    assert not missing, (
        f"these materials would render as default grey plastic: {missing}"
    )


def materials_in_saved_designs() -> dict[str, int]:
    """Every material named by a document on disk, and how many solids use it."""

    import collections
    import pathlib

    counts: collections.Counter[str] = collections.Counter()
    for path in sorted(pathlib.Path("designs").glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for instance in payload.get("assembly", {}).get("instances", []):
            for solid in instance.get("part", {}).get("solids", []):
                name = solid.get("material")
                if name:
                    counts[name] += 1
    return dict(counts)


def test_saved_designs_do_not_render_as_grey_plastic() -> None:
    """The coverage test above walks builders; the machines are documents.

    Those are different vocabularies and nothing reconciled them. The catalogue
    builders say "6061-T6 aluminium" and the architecture generators that made
    the quadruped and the quadcopter say "aluminium_6061", so 700 of the 3309
    solids on disk — 421 of them the structural aluminium of FS3 — resolved to
    no appearance at all. Every one rendered as the default grey plastic, and
    the builder-only test passed throughout.
    """

    counts = materials_in_saved_designs()
    if not counts:
        pytest.skip("no saved designs in this checkout")
    uncovered = {name: n for name, n in counts.items()
                 if name not in MATERIAL_APPEARANCE}
    solids = sum(uncovered.values())
    assert not uncovered, (
        f"{solids} solid(s) across the saved designs render as default grey "
        f"plastic: {sorted(uncovered)}")


def test_an_alias_resolves_to_its_target_appearance() -> None:
    for alias, target in MATERIAL_ALIASES.items():
        assert target in MATERIAL_APPEARANCE, (
            f"alias {alias!r} points at {target!r}, which is not a material")
        assert MATERIAL_APPEARANCE[alias] == MATERIAL_APPEARANCE[target]


def test_appearances_are_physically_plausible() -> None:
    for name, (metallic, roughness, surface) in MATERIAL_APPEARANCE.items():
        assert metallic in (0.0, 1.0), f"{name}: metallic is a binary channel"
        assert 0.02 <= roughness <= 1.0, f"{name}: roughness {roughness}"
        assert surface in KNOWN_SURFACE_CLASSES, (
            f"{name}: surface class {surface} has no branch in the shader"
        )
        # A metal with no diffuse colour must not also be perfectly smooth, or
        # it renders as a black mirror of an analytic sky.
        if metallic == 1.0:
            assert roughness >= 0.05, f"{name}: unusably smooth metal"


def test_metals_and_polymers_are_actually_distinguished() -> None:
    """If everything shares one appearance the table is decorative."""

    metals = {n for n, v in MATERIAL_APPEARANCE.items() if v[0] == 1.0}
    polymers = {n for n, v in MATERIAL_APPEARANCE.items() if v[0] == 0.0}
    assert len(metals) >= 6 and len(polymers) >= 6
    roughnesses = {v[1] for v in MATERIAL_APPEARANCE.values()}
    assert len(roughnesses) >= 10, "materials must not all share a roughness"
    surfaces = {v[2] for v in MATERIAL_APPEARANCE.values()}
    assert len(surfaces) >= 5, "surface detail must vary by material family"


def _linear_luminance(hex_colour: str) -> float:
    """Rec. 709 luminance of a stored colour, in the linear space the shader
    works in — the hex is sRGB and the fragment shader applies ``pow(c, 2.2)``.
    """

    channels = [int(hex_colour[i:i + 2], 16) / 255.0 for i in (1, 3, 5)]
    r, g, b = (c ** 2.2 for c in channels)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def test_bare_metals_span_their_real_reflectance_range() -> None:
    """A metal has no diffuse term, so its colour *is* its reflectance.

    The palette used to place every bare metal within a few percent of one
    blue-grey, which made an aluminium extrusion, a steel rail and a hardened
    carriage read as a single mass in the viewport. Aluminium reflects ~0.91
    and iron ~0.56 at normal incidence, so anything under about 1.4x here means
    the table has drifted back to decoration.
    """

    bright = _linear_luminance(MATERIAL_COLOUR["6061-T6 aluminium"])
    dark = _linear_luminance(MATERIAL_COLOUR["carbon steel"])
    assert bright / dark >= 1.4, (
        "aluminium and carbon steel must not render as the same grey: "
        f"{bright:.3f} vs {dark:.3f}"
    )


def test_every_material_with_an_appearance_has_a_colour() -> None:
    """Roughness alone cannot separate two parts that share an albedo."""

    metals = {n for n, v in MATERIAL_APPEARANCE.items() if v[0] == 1.0}
    uncoloured = sorted(m for m in metals if m not in MATERIAL_COLOUR)
    assert not uncoloured, (
        f"these metals fall back to the 'unspecified' grey: {uncoloured}"
    )


def test_the_page_is_rendered_with_no_placeholder_left() -> None:
    assert "__MATERIAL_APPEARANCE__" not in EDITOR_HTML
    # The table really is embedded, with its real values.
    assert '"chrome-plated steel"' in EDITOR_HTML
    assert '"FR-4"' in EDITOR_HTML
    match = re.search(r"const MATERIALS = (\{.*?\n\});", EDITOR_HTML, re.S)
    assert match, "the material table must be embedded as a JS object literal"
    embedded = json.loads(match.group(1))
    assert set(embedded) == set(MATERIAL_APPEARANCE)
    for name, value in embedded.items():
        assert value == list(MATERIAL_APPEARANCE[name])


def test_the_page_stays_offline() -> None:
    """No CDN, no font host, no remote asset — the studio must run air-gapped."""

    for forbidden in ("http://", "https://", "//cdn.", "fonts.googleapis"):
        assert forbidden not in EDITOR_HTML, f"page reaches out to {forbidden}"


def test_the_render_pipeline_declares_its_fallbacks() -> None:
    """Shadows and occlusion are optional; the page must still draw without."""

    # A sampler with nothing bound is an INVALID_OPERATION even when a uniform
    # disables the branch, so a fallback texture has to exist.
    assert "blankTexture" in EDITOR_HTML
    assert "uHasShadow" in EDITOR_HTML
    # SSAO and shadows are both gated on the extensions they need.
    assert "caps.depthTexture" in EDITOR_HTML
    assert "caps.derivatives" in EDITOR_HTML


# --- workspace chrome -------------------------------------------------------- #


def test_the_studio_defines_every_standard_view() -> None:
    """A view cube whose faces do not all resolve leaves dead buttons."""

    from physical_agent.hardware.ui import EDITOR_HTML

    faces = set(re.findall(r'class="face" data-view="(\w+)"', EDITOR_HTML))
    assert faces == {"front", "back", "right", "left", "top", "bottom"}
    for name in faces | {"iso"}:
        assert re.search(rf"\b{name}:\s*\[", EDITOR_HTML), (
            f"the view cube offers {name!r} but VIEWS has no entry for it"
        )


def test_standard_views_avoid_the_pole() -> None:
    """At pitch = pi/2 exactly the up vector degenerates and the view flips."""

    from physical_agent.hardware.ui import EDITOR_HTML

    assert "const POLE = Math.PI / 2 - 0.0175" in EDITOR_HTML
    # Only the pitch matters: yaw of +/- pi/2 is an ordinary front or back view.
    block = EDITOR_HTML.split("const VIEWS")[1][:400]
    for name in ("top", "bottom"):
        pitch = re.search(rf"{name}:\s*\[[^,]+,\s*(-?\s*\w+)", block)
        assert pitch and "POLE" in pitch.group(1), (
            f"{name} view must stop short of the pole, not sit on it"
        )


def test_panel_layout_is_driven_by_variables_the_splitters_set() -> None:
    from physical_agent.hardware.ui import EDITOR_HTML

    # The property under test is that the splitters drive the layout, not the
    # particular default widths — those are a design choice and have already
    # been retuned once, which broke this assertion without breaking anything
    # a user would notice.
    grid = re.search(
        r"grid-template-columns:\s*var\(--left-w[^;]*;", EDITOR_HTML
    )
    assert grid, "the main layout must be a grid driven by --left-w / --right-w"
    assert "var(--right-w" in grid.group(0), grid.group(0)
    for handle in ("splitL", "splitR"):
        assert f'id="{handle}"' in EDITOR_HTML
        assert f'wireSplitter("{handle}"' in EDITOR_HTML
    # Layout persists, or it is not a workspace.
    assert "localStorage.setItem(LAYOUT_KEY" in EDITOR_HTML


def test_the_section_plane_is_a_shader_clip_not_a_hidden_part() -> None:
    """Cutting must discard fragments, so you see into a part rather than past it."""

    from physical_agent.hardware.ui import EDITOR_HTML

    assert "uniform vec4 uClip;" in EDITOR_HTML
    assert "if (dot(vWorld, uClip.xyz) > uClip.w) discard;" in EDITOR_HTML
    assert 'gl.uniform4fv(uni("uClip"), clipPlane());' in EDITOR_HTML
    # Off is expressed as an unreachable offset, so one program serves both
    # states and there is no branch uniform to get out of step.
    assert "return [1, 0, 0, 1e9];" in EDITOR_HTML
    for control in ("btnSection", "secAxis", "secOffset", "secFlip"):
        assert f'id="{control}"' in EDITOR_HTML


def test_every_menu_item_names_a_command_that_exists() -> None:
    """A menu entry pointing at nothing is a dead item that looks alive."""

    from physical_agent.hardware.ui import EDITOR_HTML

    commands = set(re.findall(r'data-cmd="([\w-]+)"', EDITOR_HTML))
    assert len(commands) >= 15, "the menu bar should cover the command surface"
    actions = set(re.findall(r'"([\w-]+)":\s*\(\) =>', EDITOR_HTML))
    element_ids = set(re.findall(r'id="([\w]+)"', EDITOR_HTML))
    unresolved = sorted(commands - actions - element_ids)
    assert not unresolved, (
        f"these menu items resolve to neither an action nor a control: "
        f"{unresolved}"
    )


def test_the_tab_strip_says_what_switching_actually_does() -> None:
    """One session, so a switch is a save-and-load. The UI must not imply more."""

    from physical_agent.hardware.ui import EDITOR_HTML

    assert 'id="tabstrip"' in EDITOR_HTML
    assert "Switching saves the current one first" in EDITOR_HTML
    # persistActive must run before the load, or a switch discards the design.
    switch = EDITOR_HTML.split("function switchTab")[1][:600]
    assert switch.index("persistActive") < switch.index('api("/load"')


def test_no_shader_source_contains_a_backtick() -> None:
    """Shaders live in JS template literals, so a backtick ends the string.

    A GLSL comment written as `rough` silently terminated the page's only
    script: the browser reported no error, the console was empty, and every
    control simply did nothing. Cheap to prevent, invisible to debug.
    """

    from physical_agent.hardware.ui import EDITOR_HTML

    script = re.search(r"<script>(.*)</script>", EDITOR_HTML, re.S)
    assert script, "the studio page must contain exactly one inline script"
    # Balanced template literals: an odd count means one was left open.
    assert script.group(1).count("`") % 2 == 0, (
        "unbalanced backtick in the page script — a shader comment probably "
        "used one and closed its template literal early"
    )


def test_every_shader_source_is_a_whole_shader() -> None:
    """A backtick inside a shader silently truncates it, and nothing else notices.

    ``test_no_shader_source_contains_a_backtick`` only checks parity, so a GLSL
    comment written with a *pair* of them keeps the count even and passes. The
    pair still closes the template literal early; what the parser then sees is
    ``SHADOW_GLSL`` followed by a template — a tagged template, which is valid
    JavaScript, so the node parse check passes too. The failure surfaces only at
    runtime as ``SHADOW_GLSL is not a function``, with an empty console and a
    page whose every control silently does nothing.

    Reading each shader the way the browser does — up to the *first* closing
    backtick — a truncated one stops looking like a shader, which is cheap to
    assert and does not need a JavaScript tokenizer to decide.
    """

    from physical_agent.hardware.ui import EDITOR_HTML

    names = re.findall(r"const (\w+_(?:VS|FS)) = `", EDITOR_HTML)
    assert names, "the page defines no shaders"
    truncated = []
    for name in names:
        opener = f"const {name} = `"
        start = EDITOR_HTML.index(opener) + len(opener)
        body = EDITOR_HTML[start : EDITOR_HTML.index("`", start)]
        if "void main" not in body or body.rstrip()[-1:] != "}":
            truncated.append(name)
    assert not truncated, (
        "these shader sources end early — a comment inside one almost certainly "
        f"used a backtick and closed its template literal: {truncated}"
    )


def test_the_page_script_is_syntactically_valid() -> None:
    """The whole script is one parse unit: one typo disables every control."""

    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    node = shutil.which("node") or shutil.which("nodejs")
    if node is None:  # pragma: no cover - depends on the host
        import pytest

        pytest.skip("node is not available to parse-check the page script")

    from physical_agent.hardware.ui import EDITOR_HTML

    # Non-greedy, and every block. A greedy match ran from the first
    # ``<script>`` to the *last* ``</script>``, so once the page grew a second
    # block the captured text contained ``</script><script>`` in the middle and
    # node rejected it as a stray ``<``. That reads as a broken page script,
    # but the real effect was worse: the check could never pass, so nothing was
    # syntax-checking the page at all.
    blocks = re.findall(r"<script>(.*?)</script>", EDITOR_HTML, re.S)
    assert blocks, "the editor page has no inline script to check"
    for index, script in enumerate(blocks):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / f"page_{index}.js"
            target.write_text(script, encoding="utf-8")
            result = subprocess.run(
                [node, "--check", str(target)], capture_output=True, text=True
            )
        assert result.returncode == 0, (
            f"script block {index} of {len(blocks)}:\n{result.stderr[:600]}"
        )


def test_ambient_specular_uses_the_split_sum_approximation() -> None:
    """Bare Fresnel with no geometry term is not energy conserving."""

    from physical_agent.hardware.ui import EDITOR_HTML

    assert "vec2 envBRDF(float ndv, float rough)" in EDITOR_HTML
    assert "vec3 specularIBL = prefiltered*(F0*dfg.x + dfg.y);" in EDITOR_HTML
    # Diffuse must be reduced by what the specular lobe already took.
    assert "vec3 kD = (1.0 - (F0*dfg.x + dfg.y))*(1.0 - metallic);" in EDITOR_HTML
    # The environment has to carry sources with a finite size or there is
    # nothing for a polished face to reflect and every metal reads as a flat
    # grey. This used to be a single ``tightness``-shaped sun disc; it is now a
    # set of rectangular softboxes, which is the same requirement met with a
    # shape that has edges — a straight highlight across a rail is what reads as
    # a machined surface rather than a lit blob.
    assert "skyRadiance" in EDITOR_HTML
    assert "float softbox(" in EDITOR_HTML
    # Blurring a source across roughness must not manufacture energy.
    assert "float normalise = (halfSize.x*halfSize.y)/(spread.x*spread.y);" in (
        EDITOR_HTML
    )


def test_the_studio_surfaces_the_fault_vocabulary() -> None:
    """A checker with no route into the app is a module, not a feature."""

    from physical_agent.hardware.ui import EDITOR_HTML

    for hook in ('id="btnVerify"', 'id="btnProcedure"', 'id="faults"',
                 'id="faultCount"', "function renderFaults"):
        assert hook in EDITOR_HTML, f"missing {hook}"
    # A report that did not run every check must not read as clean on screen.
    assert "did not run" in EDITOR_HTML
