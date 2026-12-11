"""The Design Studio editor page: palette, 3D viewport, gizmos, inspector.

A single self-contained document. It talks to the session API over fetch, so
every mutation goes through the same validated editor the tests exercise — the
page holds no design state of its own beyond selection, camera, and the
in-progress drag.

Resolution matters here. Robot design works at fastener scale, so the viewport
carries a metric grid that adapts to zoom, the camera goes down to millimetre
framing with a tight depth range, transforms are entered at 0.01 mm, and drag
gizmos snap to a selectable increment.
"""

from __future__ import annotations

import json

#: How each catalogue material looks: metallic, roughness, and a surface class
#: selecting the procedural detail in the fragment shader.
#:
#: 0 none · 1 sawn timber · 2 brushed mill finish · 3 fused deposition layers
#: 4 moulded rubber · 5 cast and painted · 6 machined steel · 7 fibreglass board
#:
#: This lives in Python rather than in the page so that a material added to the
#: catalogue without an appearance is a test failure rather than a part that
#: silently renders as default grey plastic — which is exactly what happened to
#: POM, FR-4, cast zinc, silicone and chrome-plated steel.
MATERIAL_APPEARANCE: dict[str, tuple[float, float, int]] = {
    "6063-T5 aluminium": (1.0, 0.36, 2),
    "6061-T6 aluminium": (1.0, 0.30, 2),
    "carbon steel": (1.0, 0.22, 6),
    "stainless A2": (1.0, 0.14, 6),
    "bearing steel": (1.0, 0.08, 6),
    "chrome-plated steel": (1.0, 0.055, 6),
    "electrical steel": (1.0, 0.40, 5),
    "cast zinc": (1.0, 0.48, 5),
    "brass": (1.0, 0.24, 6),
    "PETG": (0.0, 0.42, 3),
    "optical glass": (0.0, 0.09, 0),
    "PLA": (0.0, 0.46, 3),
    "ABS": (0.0, 0.54, 3),
    "nylon": (0.0, 0.58, 3),
    "TPU": (0.0, 0.70, 3),
    "POM acetal": (0.0, 0.34, 0),
    "NBR rubber": (0.0, 0.86, 4),
    "silicone rubber": (0.0, 0.78, 4),
    "birch plywood": (0.0, 0.70, 1),
    "MDF": (0.0, 0.78, 1),
    "FR-4": (0.0, 0.44, 7),
    "lithium-ion cell": (0.0, 0.32, 0),
    "lithium-polymer battery pack": (0.0, 0.52, 5),
    "polyimide": (0.0, 0.38, 0),
    "copper wire": (1.0, 0.27, 6),
    "copper winding": (1.0, 0.34, 6),
    "potted electronics": (0.0, 0.64, 5),
    "carbon-fibre composite": (0.0, 0.24, 7),
    "propeller swept-volume proxy": (0.0, 0.92, 0),
    # -- generated ground -------------------------------------------------- #
    #
    # One entry per surface the world generator names, so terrain reaches the
    # same procedural finish system as every part instead of falling through to
    # DEFAULT_MATERIAL, which is a mid-rough plastic and looks like one.
    # Surface class 8 is granular ground, 9 is ice and wet.
    "terrain concrete": (0.0, 0.88, 8),
    "terrain asphalt": (0.0, 0.93, 8),
    "terrain gravel": (0.0, 0.96, 8),
    "terrain plywood": (0.0, 0.74, 1),
    "terrain steel_plate": (1.0, 0.34, 6),
    "terrain rubber_mat": (0.0, 0.88, 4),
    "terrain wet_tile": (0.0, 0.20, 9),
    "terrain ice": (0.0, 0.09, 9),
}

MATERIAL_APPEARANCE.update({
    # -- alloys and grades the broadened material table can name ---------- #
    "7075-T6 aluminium": (1.0, 0.28, 2),
    "5052-H32 aluminium": (1.0, 0.38, 2),
    "2024-T3 aluminium": (1.0, 0.32, 2),
    "cast A356-T6 aluminium": (1.0, 0.52, 5),
    "1018 steel": (1.0, 0.24, 6),
    "4140 steel": (1.0, 0.18, 6),
    "cast iron": (1.0, 0.62, 5),
    "304 stainless": (1.0, 0.16, 6),
    "316 stainless": (1.0, 0.16, 6),
    "17-4 PH stainless": (1.0, 0.12, 6),
    "Ti-6Al-4V": (1.0, 0.34, 6),
    "AZ31B magnesium": (1.0, 0.44, 2),
    "bronze": (1.0, 0.36, 6),
    "copper": (1.0, 0.22, 6),
    "ASA": (0.0, 0.56, 3),
    "PC polycarbonate": (0.0, 0.28, 3),
    "PEEK": (0.0, 0.40, 0),
    "UHMW polyethylene": (0.0, 0.62, 0),
    "PTFE": (0.0, 0.72, 0),
    "cast acrylic": (0.0, 0.10, 0),
    "carbon fibre laminate": (0.0, 0.24, 7),
    "carbon fibre tube": (0.0, 0.28, 7),
    "glass fibre laminate": (0.0, 0.40, 7),
    "lithium-polymer cell": (0.0, 0.46, 5),
    "neodymium magnet": (1.0, 0.30, 6),
    "ferrite magnet": (0.0, 0.66, 0),
    "unspecified": (0.0, 0.48, 0),
})

#: Spellings that mean a material already in the table above.
#:
#: The catalogue builders and the saved designs do not share one vocabulary.
#: Builders say "6061-T6 aluminium"; the architecture generators that produced
#: the quadruped and the quadcopter say "aluminium_6061". Nothing reconciled
#: them, so 700 of the 3309 solids across the saved designs — 421 of them the
#: structural aluminium of FS3 — resolved to no appearance and rendered as the
#: default grey plastic. The whole machine was matte nothing and no test said
#: so, because the coverage test walks the CATALOGUE builders and never looks
#: at a document.
#:
#: Aliases rather than a rename: the documents on disk are evidence, and
#: rewriting their material names to suit the renderer would edit the record to
#: fit the picture.
MATERIAL_ALIASES: dict[str, str] = {
    "aluminium_6061": "6061-T6 aluminium",
    "aluminium_7075": "7075-T6 aluminium",
    "aluminium": "6061-T6 aluminium",
    "steel_52100": "bearing steel",
    "steel": "carbon steel",
    "stainless": "stainless A2",
    "stainless_steel": "stainless A2",
    "tinplate": "carbon steel",
    "fr4": "FR-4",
    "FR4": "FR-4",
    "FR4 / glass": "FR-4",
    "FR4 PCB": "FR-4",
    "PETG light grey": "PETG",
    "PETG dark visor": "PETG",
    "PETG-CF": "PETG",
    "polycarbonate": "PC polycarbonate",
    "PA nylon": "nylon",
    "TPU 95A": "TPU",
    "rubber": "NBR rubber",
    "lithium_ion": "lithium-ion cell",
    "lithium polymer": "lithium-polymer battery pack",
    "lithium_polymer": "lithium-polymer battery pack",
    "nylon_copper": "copper winding",
    "glass": "FR-4",
    "carbon_fibre": "carbon-fibre composite",
    # Printed nylon. The catalogue generator spells this
    # "PA12-CF (SLS)"; the viewer table calls it "nylon", and an alias
    # has to point at a name THIS table has.
    "pa12_sls": "nylon",
    "pa12": "nylon",
    "titanium": "stainless A2",
    # Written by the world generator before terrain surfaces were named
    # individually; designs saved in that window still carry it.
    "terrain": "terrain gravel",
}

MATERIAL_APPEARANCE.update({
    alias: MATERIAL_APPEARANCE[target]
    for alias, target in MATERIAL_ALIASES.items()
    if target in MATERIAL_APPEARANCE
})

_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Franklin Design Studio</title>
<style>
@font-face {
  font-family: "Syne"; font-style: normal; font-weight: 400;
  font-display: swap; src: url("/static/fonts/Syne-Regular.ttf") format("truetype");
}
@font-face {
  font-family: "Syne"; font-style: normal; font-weight: 700;
  font-display: swap; src: url("/static/fonts/Syne-Bold.ttf") format("truetype");
}
@font-face {
  font-family: "IBM Plex Sans"; font-style: normal; font-weight: 400;
  font-display: swap;
  src: url("/static/fonts/IBMPlexSans-Regular.ttf") format("truetype");
}
@font-face {
  font-family: "IBM Plex Sans"; font-style: normal; font-weight: 500;
  font-display: swap;
  src: url("/static/fonts/IBMPlexSans-Medium.ttf") format("truetype");
}
@font-face {
  font-family: "IBM Plex Sans"; font-style: normal; font-weight: 600;
  font-display: swap;
  src: url("/static/fonts/IBMPlexSans-SemiBold.ttf") format("truetype");
}
@font-face {
  font-family: "IBM Plex Mono"; font-style: normal; font-weight: 400;
  font-display: swap;
  src: url("/static/fonts/IBMPlexMono-Regular.ttf") format("truetype");
}
:root {
  color-scheme: dark;
  /* Quiet product CAD: cool slate, glass overlays, accent for state only. */
  --font: "IBM Plex Sans", "Segoe UI", sans-serif;
  --font-brand: "Syne", "IBM Plex Sans", "Segoe UI", sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, monospace;
  --bg0: #0c0f14;
  --bg1: #141920;
  --panel: #1a2028;
  --panel-solid: #1a2028;
  --viewport: #080a0e;
  --line: #2c343f;
  --line-strong: #424c5c;
  --text: #eef0f5;
  --dim: #9aa4b4;
  --mute: #6e7788;
  --accent: #d4d8e0;
  --accent-2: #7a8fa8;
  --accent-dim: rgba(59, 130, 246, 0.14);
  --select: #3b82f6;
  --select-hi: #60a5fa;
  --ok: #4ade80;
  --bad: #f87171;
  --warn: #fbbf24;
  --teal: #2a9d8f;
  --glass: rgba(14, 18, 24, 0.78);
  --glass-border: rgba(255,255,255,0.07);
  --shadow: 0 1px 0 rgba(255,255,255,.05), 0 18px 44px rgba(0,0,0,.48);
  --radius: 8px;
  --radius-lg: 14px;
  --ease: cubic-bezier(0.2, 0.8, 0.2, 1);
  --ui-base: 13.5px;
  --ui-scale: 1;
  font-family: var(--font);
}
html[data-font="syne"] {
  --font: "Syne", "IBM Plex Sans", "Segoe UI", sans-serif;
}
html[data-font="system"] {
  --font: system-ui, "Segoe UI", sans-serif;
}
html[data-theme="contrast"] {
  --bg0: #08090c; --bg1: #12151a; --panel: #181c24; --panel-solid: #181c24;
  --viewport: #050608; --line: #3a4250; --line-strong: #556074;
  --text: #f3f5f8; --dim: #c0c7d4; --mute: #8b93a3;
}
html[data-theme="soft"] {
  --bg0: #181c22; --bg1: #1f242c; --panel: #262c36; --panel-solid: #262c36;
  --viewport: #12151a; --line: #353b46; --line-strong: #454d5c;
  --text: #e8eaee; --dim: #a4acba; --mute: #7a8292;
}
html[data-accent="steel"] {
  --select: #7d92ab; --select-hi: #9eb0c4;
  --accent-dim: rgba(125, 146, 171, 0.14);
}
html[data-accent="amber"] {
  --select: #d97706; --select-hi: #f59e0b;
  --accent-dim: rgba(217, 119, 6, 0.14);
}
html[data-accent="teal"] {
  --select: #2a9d8f; --select-hi: #43c4b3;
  --accent-dim: rgba(42, 157, 143, 0.16);
}
html[data-accent="teal"] button.primary,
html[data-accent="teal"] .group button.primary {
  border-color: #1f7a70;
}
* { box-sizing: border-box; }
html, body {
  margin: 0; height: 100%; overflow: hidden; color: var(--text);
  font-size: calc(var(--ui-base) * var(--ui-scale));
  background: var(--bg0);
  scrollbar-width: auto;
  scrollbar-color: var(--line-strong) transparent;
}
*::-webkit-scrollbar { width: 11px; height: 11px; }
*::-webkit-scrollbar-thumb {
  background: var(--line-strong); border-radius: 6px;
  border: 2px solid transparent; background-clip: padding-box;
}
*::-webkit-scrollbar-track { background: var(--bg0); }
#app {
  display: grid;
  /* Panel widths are CSS variables so the splitters can drive them, and they
     are restored from localStorage on load: a workspace layout that resets
     every reload is the thing that makes a tool feel like a web page. */
  grid-template-columns: var(--left-w, 248px) 4px minmax(0, 1fr) 4px var(--right-w, 292px);
  grid-template-rows: auto auto minmax(0, 1fr) 4px var(--bottom-h, 128px) auto;
  height: 100vh;
}
.splitter {
  cursor: col-resize; background: transparent; position: relative;
  min-height: 0; z-index: 6;
}
.splitter::after {
  content: ""; position: absolute; inset: 0 2px;
  background: var(--line); transition: background 0.15s var(--ease);
}
.splitter:hover::after, .splitter.dragging::after { background: var(--select); }
.splitter.row {
  cursor: row-resize; grid-column: 1 / -1;
}
.splitter.row::after {
  inset: 2px 0;
}
body.resizing { cursor: col-resize; user-select: none; }
body.resizing-row { cursor: row-resize; user-select: none; }

/* Collapsible panel sections. A flat stack of headings is where information
   density goes to die: everything is visible, so nothing is prominent. */
aside .sect > summary {
  list-style: none; cursor: pointer; display: flex; align-items: center;
  gap: 0.4rem; padding: 0.35rem 0.1rem 0.3rem 0;
  font-size: 0.72rem; letter-spacing: 0; text-transform: none;
  color: var(--dim); font-weight: 600; user-select: none;
  border-bottom: 1px solid var(--line);
}
aside .sect > summary::-webkit-details-marker { display: none; }
aside .sect > summary::before {
  content: ""; width: 0; height: 0; flex: 0 0 auto;
  border-left: 4px solid currentColor;
  border-top: 3.2px solid transparent; border-bottom: 3.2px solid transparent;
  transition: transform 0.16s var(--ease);
}
aside .sect[open] > summary::before { transform: rotate(90deg); }
aside .sect > summary:hover { color: var(--text); }
aside .sect > .body { padding: 0.5rem 0 0.7rem; }
aside .sect .badge {
  margin-left: auto; font-size: 0.66rem; letter-spacing: 0.02em;
  text-transform: none; color: var(--mute);
  background: transparent; border: 0; border-radius: 0; padding: 0;
  font-family: var(--mono);
}

/* View cube. Tracks the camera so the model's orientation is always legible,
   and its faces are the named standard views. */
#viewcube {
  position: absolute; top: 0.75rem; right: 0.75rem; width: 76px; height: 76px;
  perspective: 420px; z-index: 5; pointer-events: none;
}
#viewcube .cube {
  width: 44px; height: 44px; margin: 16px auto; position: relative;
  transform-style: preserve-3d; pointer-events: none;
}
#viewcube .face {
  position: absolute; width: 44px; height: 44px; display: grid;
  place-items: center; font-size: 0.56rem; letter-spacing: 0.06em;
  text-transform: uppercase; font-weight: 600; color: var(--dim);
  background: var(--glass); border: 1px solid var(--line-strong);
  pointer-events: auto; cursor: pointer; backface-visibility: hidden;
  transition: background 0.14s var(--ease), color 0.14s var(--ease),
              border-color 0.14s var(--ease);
  backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
}
#viewcube .face:hover { background: #2a3038; color: var(--text); }
#viewcube .face.on {
  background: rgba(59, 130, 246, 0.28); color: #fff;
  border-color: var(--select-hi);
}
#viewcube .home {
  position: absolute; bottom: -2px; left: 50%; transform: translateX(-50%);
  pointer-events: auto; font-size: 0.6rem; padding: 0.12rem 0.5rem;
}
#viewcube .home.on { border-color: var(--select); color: var(--select-hi); }
header {
  grid-column: 1 / -1;
  display: flex; align-items: center; gap: 0.5rem;
  padding: 0 0.85rem;
  height: 48px;
  border-bottom: 1px solid var(--line);
  background:
    linear-gradient(180deg, rgba(255,255,255,0.035), transparent 42%),
    linear-gradient(180deg, #1c232c 0%, var(--bg1) 100%);
  position: relative; z-index: 4;
}
.brand {
  display: flex; align-items: center; gap: 0.6rem;
  margin-right: 0.25rem; text-decoration: none; color: inherit;
}
.brand-mark {
  display: block; width: 1.05rem; height: 1.05rem; border-radius: 5px;
  background: linear-gradient(135deg, var(--select) 0 46%, var(--teal) 54% 100%);
  flex: 0 0 auto; align-self: center;
  box-shadow: 0 0 0 1px rgba(255,255,255,0.12) inset, 0 6px 14px rgba(0,0,0,0.4);
}
.brand-text { display: flex; align-items: baseline; gap: 0.45rem; line-height: 1; }
a.demo-chip {
  font: 0.62rem var(--mono); color: var(--warn);
  border: 1px solid color-mix(in srgb, var(--warn) 55%, var(--line));
  border-radius: 999px; padding: 0.12rem 0.55rem; text-decoration: none;
  white-space: nowrap; margin-right: 0.25rem;
}
a.demo-chip:hover { color: var(--text); border-color: var(--warn); }
.brand-text strong {
  font-family: var(--font-brand); font-weight: 700; font-size: 1.22rem;
  letter-spacing: -0.04em; color: var(--text);
}
.brand-text span {
  font-size: 0.66rem; text-transform: none; letter-spacing: 0.04em;
  color: var(--mute); font-weight: 500;
}
#fidelityChip {
  position: absolute; left: 0.7rem; top: 0.6rem; z-index: 5;
  font-size: 0.62rem; letter-spacing: 0.02em; text-transform: none;
  font-weight: 500; color: var(--dim); pointer-events: none;
  background: var(--glass); border: 1px solid var(--line);
  border-radius: 999px; padding: 0.22rem 0.55rem;
  font-family: var(--mono);
  backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
}
#fidelityChip.warn { color: var(--warn); border-color: #6a5a28; }
#fidelityChip.ok { color: var(--ok); border-color: #3f5a34; }
#welcome {
  position: absolute; inset: 0; z-index: 7; display: grid; place-items: center;
  pointer-events: none; text-align: left; padding: min(2rem, 3vh);
  grid-template-rows: minmax(0, 1fr);
  background:
    radial-gradient(ellipse 62% 48% at 48% 38%, rgba(59, 130, 246, 0.12), transparent 62%),
    radial-gradient(ellipse 46% 38% at 72% 68%, rgba(42, 157, 143, 0.09), transparent 55%);
}
#welcome[hidden] { display: none; }
#welcome .card {
  pointer-events: auto; max-width: 28rem; max-height: 100%; box-sizing: border-box;
  position: relative;
  padding: 1.45rem 1.45rem 1.3rem;
  border: 1px solid var(--line-strong);
  border-radius: var(--radius-lg);
  background: var(--glass);
  box-shadow: var(--shadow);
  backdrop-filter: blur(20px); -webkit-backdrop-filter: blur(20px);
  overflow: auto;
}
#welcome .card::before {
  content: ""; position: absolute; inset: 0 auto auto 0; width: 100%; height: 3px;
  background: linear-gradient(90deg, var(--select), var(--teal));
}
#welcome .dismiss {
  position: absolute; top: 0.45rem; right: 0.45rem;
  width: 1.7rem; height: 1.7rem; padding: 0; border: 0;
  background: transparent; color: var(--mute); cursor: pointer;
  font-size: 1.2rem; line-height: 1;
}
#welcome .dismiss:hover { color: var(--text); }
#welcome .card strong {
  font-family: var(--font-brand); font-size: 1.28rem; letter-spacing: -0.03em;
  display: block; margin-bottom: 0.35rem; font-weight: 700;
}
#welcome .card p {
  margin: 0 0 0.85rem; color: var(--dim); font-size: 0.8rem; line-height: 1.5;
}
#welcome .card p.hint {
  margin: -0.35rem 0 0.95rem; font-size: 0.72rem; color: var(--mute); line-height: 1.45;
}
#welcome .actions { display: flex; flex-wrap: wrap; gap: 0.4rem; }
main.empty #hud, main.empty #hint, main.empty #fidelityChip { display: none; }
main.empty #scaleBar { display: none; }
/* Graphical scale reference. The HUD already prints the grid pitch, but a
   number has to be read and converted; a bar is judged directly against the
   part next to it, which is the question ("how big is this thing?") an
   engineer is actually asking of a viewport. Lives in the #tools column so
   the tool row cannot cover it, and so terrain / section strips push it up
   instead of overlapping it. */
#scaleBar {
  pointer-events: none; font-family: var(--mono); font-size: 0.64rem;
  color: var(--dim); font-variant-numeric: tabular-nums;
  display: flex; flex-direction: column; gap: 0.15rem; align-items: flex-start;
  max-width: 12rem;
}
#scaleBar .bar {
  height: 0.42rem; box-sizing: border-box;
  border: 1px solid rgba(226, 232, 240, 0.75); border-top: none;
  background: linear-gradient(90deg,
    rgba(226,232,240,0.75) 0 1px, transparent 1px calc(100% - 1px),
    rgba(226,232,240,0.75) calc(100% - 1px) 100%);
}
#scaleBar .label { text-shadow: 0 1px 2px rgba(0,0,0,0.85); }
#sculptPanel {
  /* Clears the viewcube, which occupies the top-right corner from 0.75rem for
     76px. At the old 2.1rem this panel sat straight on top of it: the cube was
     unreachable and its labels showed through the panel's own text. */
  position: absolute; right: 0.55rem; top: 6.4rem; width: 15rem;
  max-height: calc(100% - 8rem); overflow-y: auto;
  background: var(--glass); border: 1px solid var(--line);
  border-radius: 10px; padding: 0.5rem; font-size: 0.7rem;
  flex-direction: column; gap: 0.35rem; z-index: 4;
  backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
  box-shadow: var(--shadow);
}
/* display:flex must not live on the default #sculptPanel rule: an ID
   selector beats the UA [hidden] { display: none }, which is how this
   panel sat on the viewcube for every session. Show only with .open. */
#sculptPanel.open { display: flex; }
#sculptPanel:not(.open), #sculptPanel[hidden], #btnSculpt[hidden] {
  display: none !important;
}
#sculptPanel .row {
  display: flex; align-items: center; gap: 0.3rem; flex-wrap: wrap;
}
#sculptPanel input[type=range] { flex: 1 1 5rem; min-width: 4rem; }
#sculptPanel button.on { outline: 1px solid var(--accent); }
#sculptHint { opacity: 0.7; line-height: 1.4; }
#hud {
  position: absolute; left: 0.7rem; top: 2.85rem; font-size: 0.66rem;
  max-width: min(22rem, calc(100% - 1.6rem));
  color: var(--dim); pointer-events: none; line-height: 1.5;
  font-family: var(--mono); font-variant-numeric: tabular-nums;
  background: var(--glass); border: 1px solid var(--line);
  border-radius: var(--radius); padding: 0.35rem 0.5rem;
  backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
}
header h1 { display: none; }
.divider {
  width: 1px; height: 1.1rem; background: var(--line); margin: 0 0.1rem;
  flex: 0 0 auto;
}
.group { display: flex; align-items: center; gap: 0.3rem; }
header input#designName {
  background: var(--bg0); border: 1px solid var(--line);
  color: inherit; border-radius: 999px; padding: 0.22rem 0.7rem; font: inherit;
  width: 12rem;
}
header input#designName:focus {
  outline: none; border-color: var(--select);
  box-shadow: 0 0 0 3px var(--accent-dim);
}
.spacer { flex: 1; }
.menubar { display: flex; align-items: center; gap: 0.05rem; }
.menu { position: relative; }
.menu > button {
  background: transparent; border: 1px solid transparent; color: var(--dim);
  padding: 0.22rem 0.5rem; border-radius: var(--radius); font: inherit; cursor: pointer;
}
.menu > button:hover, .menu.open > button {
  background: rgba(59, 130, 246, 0.12); color: var(--text);
}
.menu .items {
  display: none; position: absolute; top: calc(100% + 6px); left: 0; z-index: 40;
  min-width: 13.5rem; padding: 0.28rem;
  background: var(--glass); border: 1px solid var(--line-strong);
  border-radius: 10px; box-shadow: var(--shadow);
  backdrop-filter: blur(18px); -webkit-backdrop-filter: blur(18px);
}
.menu.open .items { display: block; }
.menu .items button {
  display: flex; width: 100%; align-items: center; gap: 0.55rem;
  background: transparent; border: 0; color: var(--text); font: inherit;
  padding: 0.34rem 0.5rem; border-radius: 6px; cursor: pointer; text-align: left;
}
.menu .items button:hover { background: var(--select); color: #fff; }
.menu .items button.danger:hover { background: var(--bad); color: #fff; }
.menu .items .key { margin-left: auto; color: var(--mute); font-size: 0.66rem; font-family: var(--mono); }
.menu .items button:hover .key { color: inherit; opacity: .75; }
.menu .items hr { border: 0; border-top: 1px solid var(--line); margin: 0.22rem 0.2rem; }
#hiddenCommands { display: none; }

/* Document tabs. */
#tabstrip {
  grid-column: 1 / -1; display: flex; align-items: stretch; gap: 1px;
  padding: 0 0.7rem; background: var(--bg0);
  border-bottom: 1px solid var(--line); overflow-x: auto; min-height: 2.15rem;
}
#tabstrip .tab {
  display: flex; align-items: center; gap: 0.45rem; padding: 0.32rem 0.75rem;
  border: 1px solid transparent; border-bottom: 0; cursor: pointer;
  border-radius: 7px 7px 0 0; color: var(--dim); font-size: 0.76rem;
  white-space: nowrap; background: transparent;
}
#tabstrip .tab:hover { color: var(--text); background: rgba(59, 130, 246, 0.07); }
#tabstrip .tab.active {
  color: var(--text); background: var(--panel); border-color: var(--line);
  box-shadow: inset 0 2px 0 var(--select);
}
#tabstrip .tab .x {
  opacity: .5; font-size: 0.9rem; line-height: 1; padding: 0 0.1rem;
}
#tabstrip .tab .x:hover { opacity: 1; color: var(--bad); }
#tabstrip .tab .dirty { color: var(--accent); font-size: 1.1rem; line-height: 0.6; }
#tabAdd {
  align-self: center; margin-left: 0.2rem; background: transparent;
  border: 1px solid var(--line); color: var(--dim); border-radius: var(--radius);
  padding: 0.14rem 0.5rem; cursor: pointer; font: inherit;
}
#tabAdd:hover { color: var(--text); border-color: var(--accent); }
aside {
  border-right: 1px solid var(--line); overflow-y: scroll; padding: 0.85rem 0.8rem 1.2rem;
  background: var(--panel);
  min-height: 0;
}
aside.right { border-right: none; border-left: 1px solid var(--line); }
#paletteSearch {
  width: 100%; box-sizing: border-box; margin: 0.1rem 0 0.4rem;
  padding: 0.3rem 0.45rem; font-size: 0.75rem; border-radius: var(--radius);
  border: 1px solid var(--line); background: var(--bg0); color: inherit;
}
#paletteSearch:focus {
  outline: none; border-color: var(--select);
  box-shadow: 0 0 0 3px var(--accent-dim);
}
#paletteCount {
  font-size: 0.62rem; color: var(--mute); margin-bottom: 0.35rem;
  letter-spacing: 0; text-transform: none; font-weight: 500;
}
#playbar {
  position: absolute; left: 50%; transform: translateX(-50%);
  bottom: 0.75rem; display: flex; align-items: center; gap: 0.35rem;
  background: var(--glass); border: 1px solid var(--line-strong);
  border-radius: 999px; padding: 0.32rem 0.55rem; font-size: 0.7rem;
  z-index: 5; box-shadow: var(--shadow);
  backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
}
#playbar[hidden] { display: none; }
#playbar input[type=range] { width: 14rem; }
#playbar button { padding: 0.28rem 0.5rem; min-width: 1.9rem; }
#playTime { font-family: var(--mono); font-variant-numeric: tabular-nums; min-width: 3.6rem; }
#playInfo { color: var(--dim); max-width: 20rem; white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; }
#playContacts { color: #ff9b7a; font-family: var(--mono); min-width: 0; }
#sketcher {
  position: absolute; inset: 0; background: rgba(6, 10, 14, 0.72);
  display: flex; align-items: center; justify-content: center; z-index: 20;
  backdrop-filter: blur(6px); animation: fade 0.2s var(--ease);
}
#sketcher[hidden] { display: none; }
.sk-panel {
  width: min(920px, 94vw); background: var(--panel-solid);
  border: 1px solid var(--line-strong); border-radius: 12px;
  box-shadow: var(--shadow); overflow: hidden; animation: rise 0.28s var(--ease);
}
.sk-bar {
  display: flex; align-items: center; gap: 0.6rem; padding: 0.65rem 0.85rem;
  border-bottom: 1px solid var(--line);
  background: linear-gradient(180deg, rgba(255,255,255,0.03), transparent);
}
.sk-bar strong { font-family: var(--font-brand); font-weight: 700; letter-spacing: -0.02em; }
.sk-body { display: grid; grid-template-columns: 1fr 210px; min-height: 420px; }
#skCanvas { width: 100%; height: 420px; background: #0b1117; cursor: crosshair; }
.sk-tools {
  padding: 0.7rem; border-left: 1px solid var(--line);
  display: flex; flex-direction: column; gap: 0.35rem;
}
.sk-tools button { width: 100%; }
#skReport {
  white-space: pre-wrap; font-size: 0.66rem; max-height: 10rem;
  overflow: auto; margin: 0; font-family: var(--mono);
}
#aerialLab, #codesignLab {
  position: absolute; inset: 0; z-index: 22; display: flex;
  align-items: center; justify-content: center; padding: 0.7rem;
  background: rgba(5, 9, 13, 0.76); backdrop-filter: blur(7px);
  animation: fade 0.2s var(--ease);
}
#aerialLab[hidden], #codesignLab[hidden] { display: none; }
.aerial-panel {
  width: min(1120px, 98%); height: min(760px, 97%); min-height: 460px;
  display: flex; flex-direction: column; overflow: hidden;
  background: var(--panel-solid); border: 1px solid var(--line-strong);
  border-radius: 12px; box-shadow: var(--shadow); animation: rise 0.28s var(--ease);
}
.aerial-bar {
  display: flex; align-items: center; gap: 0.55rem; padding: 0.65rem 0.85rem;
  border-bottom: 1px solid var(--line);
  background: linear-gradient(180deg, rgba(255,255,255,0.035), transparent);
}
.aerial-bar strong {
  font-family: var(--font-brand); font-weight: 700; letter-spacing: -0.02em;
}
.aerial-body {
  display: grid; grid-template-columns: 265px minmax(0, 1fr);
  flex: 1; min-height: 0;
}
.aerial-form {
  overflow-y: auto; padding: 0.8rem; border-right: 1px solid var(--line);
  background: rgba(8, 13, 18, 0.48);
}
.aerial-form h2 { margin-top: 0.9rem; }
.aerial-form h2:first-child { margin-top: 0; }
.aerial-form .params label { grid-template-columns: 1fr 6.5rem; }
.aerial-form details {
  margin-top: 0.75rem; padding-top: 0.55rem; border-top: 1px solid var(--line);
}
.aerial-form details summary {
  color: var(--dim); cursor: pointer; font-size: 0.72rem; margin-bottom: 0.45rem;
}
.aerial-results { overflow-y: auto; padding: 0.85rem; min-width: 0; }
.aerial-empty {
  min-height: 100%; display: grid; place-items: center; text-align: center;
  color: var(--dim); line-height: 1.6;
}
.aerial-empty strong { color: var(--text); font-family: var(--font-brand); }
.aerial-hero {
  display: flex; align-items: flex-start; gap: 0.7rem; margin-bottom: 0.75rem;
}
.aerial-hero h3 {
  margin: 0; font-family: var(--font-brand); font-size: 1.05rem;
  letter-spacing: -0.025em;
}
.aerial-hero p { margin: 0.18rem 0 0; color: var(--dim); font-size: 0.72rem; }
.aerial-kpis {
  display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.45rem; margin-bottom: 0.6rem;
}
.aerial-kpi, .aerial-card {
  background: var(--bg0); border: 1px solid var(--line);
  border-radius: var(--radius);
}
.aerial-kpi { padding: 0.55rem 0.6rem; min-width: 0; }
.aerial-kpi span {
  display: block; color: var(--mute); font-size: 0.58rem;
  text-transform: uppercase; letter-spacing: 0.08em;
}
.aerial-kpi strong {
  display: block; margin-top: 0.18rem; font: 600 0.92rem var(--mono);
  color: var(--text); white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.aerial-checks { display: flex; flex-wrap: wrap; gap: 0.3rem; margin-bottom: 0.6rem; }
.aerial-check {
  border-radius: var(--radius); padding: 0.18rem 0.4rem; font-size: 0.62rem;
  background: transparent; border: 1px solid var(--line);
}
.aerial-check.ok { color: var(--ok); border-color: rgba(95,211,154,.28); }
.aerial-check.bad { color: var(--bad); border-color: rgba(239,122,106,.28); }
.aerial-grid {
  display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.55rem; margin-bottom: 0.55rem;
}
.aerial-card { padding: 0.65rem; min-width: 0; }
.aerial-card h4 {
  margin: 0 0 0.45rem; color: var(--dim); font-size: 0.63rem;
  text-transform: uppercase; letter-spacing: 0.09em;
}
.aerial-components { display: grid; grid-template-columns: auto 1fr; gap: 0.28rem 0.6rem; }
.aerial-components dt { color: var(--mute); font-size: 0.66rem; }
.aerial-components dd {
  margin: 0; min-width: 0; overflow: hidden; text-overflow: ellipsis;
  font: 0.67rem var(--mono); white-space: nowrap;
}
.aerial-chart { width: 100%; height: 150px; display: block; }
.aerial-chart text { fill: #718294; font: 10px var(--mono); }
.aerial-chart .grid { stroke: rgba(148,172,196,.12); stroke-width: 1; }
.aerial-chart .axis { stroke: rgba(148,172,196,.32); stroke-width: 1; }
.aerial-chart .series { fill: none; stroke-width: 2; vector-effect: non-scaling-stroke; }
.aerial-findings { display: grid; gap: 0.28rem; }
.aerial-finding {
  display: grid; grid-template-columns: auto 1fr; gap: 0.45rem;
  align-items: start; padding-top: 0.32rem; border-top: 1px solid rgba(255,255,255,.04);
  font-size: 0.68rem; color: var(--dim);
}
.aerial-finding code { color: var(--text); font: 0.64rem var(--mono); }
.aerial-missing { display: flex; flex-wrap: wrap; gap: 0.25rem; }
.aerial-missing code {
  padding: 0.18rem 0.4rem; border-radius: 5px; color: var(--warn);
  background: rgba(224,179,90,.08); border: 1px solid rgba(224,179,90,.18);
  font-size: 0.62rem;
}
#aerialQuick { margin-top: 0.45rem; }
#aerialQuick strong { font-family: var(--mono); color: var(--text); }
#codesignQuick { margin-top: 0.45rem; }
#codesignQuick strong { font-family: var(--mono); color: var(--text); }
.codesign-json {
  width: 100%; min-height: 430px; resize: vertical; padding: 0.65rem;
  color: var(--text); background: #0b1016; border: 1px solid var(--line-strong);
  border-radius: var(--radius); font: 0.66rem/1.45 var(--mono); tab-size: 2;
}
@media (max-width: 900px) {
  .aerial-body { grid-template-columns: 220px minmax(0, 1fr); }
  .aerial-kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .aerial-grid { grid-template-columns: 1fr; }
}
.jointrow {
  display: grid; grid-template-columns: 1fr auto; gap: 0.2rem 0.5rem;
  font-size: 0.72rem; margin-bottom: 0.5rem;
}
.jointrow input[type=range] { grid-column: 1 / -1; width: 100%; }
.jointrow .val {
  color: var(--accent); font-family: var(--mono); font-variant-numeric: tabular-nums;
}
main {
  position: relative; min-width: 0; min-height: 0; overflow: hidden;
  background: var(--viewport);
}
canvas { display: block; width: 100%; height: 100%; touch-action: none; }
h2 {
  font-size: 0.68rem; text-transform: none; letter-spacing: 0;
  color: var(--mute); margin: 0.85rem 0 0.35rem; font-weight: 600;
}
h2:first-child { margin-top: 0.1rem; }
button, select, input { font: inherit; font-size: 0.75rem; }
button {
  padding: 0.28rem 0.62rem; border-radius: var(--radius); border: 1px solid var(--line-strong);
  background: linear-gradient(180deg, #2a313c 0%, #232a33 100%);
  color: var(--text);
  cursor: pointer;
  transition: background 0.12s var(--ease), border-color 0.12s var(--ease),
              transform 0.12s var(--ease), box-shadow 0.12s var(--ease);
}
button:hover:not(:disabled) {
  background: linear-gradient(180deg, #343c48 0%, #2a313c 100%);
  border-color: #556070;
}
button:active:not(:disabled) { background: #252a33; }
button:disabled { opacity: 0.45; cursor: default; }
button.primary {
  background: linear-gradient(180deg, #4a90f6 0%, var(--select) 100%);
  border-color: #2563eb; color: #fff; font-weight: 600;
  box-shadow: 0 1px 0 rgba(255,255,255,0.18) inset, 0 6px 14px rgba(37, 99, 235, 0.22);
}
button.primary:hover:not(:disabled) {
  background: linear-gradient(180deg, #5b9af8 0%, #2563eb 100%);
}
button.danger {
  background: #3a2426; border-color: #5a3438; color: #fecaca;
}
button.on {
  background: rgba(59, 130, 246, 0.18); border-color: var(--select); color: #dbeafe;
  box-shadow: inset 0 0 0 1px color-mix(in srgb, var(--select) 35%, transparent);
}
header > button.primary {
  background: transparent; border-color: var(--line-strong); color: var(--text);
  font-weight: 500; box-shadow: none; height: 28px; padding: 0 0.7rem;
}
header > button.primary:hover:not(:disabled) {
  background: rgba(59, 130, 246, 0.12); border-color: var(--select);
}
.group button.primary {
  background: linear-gradient(180deg, #4a90f6 0%, var(--select) 100%);
  border-color: #2563eb; color: #fff; font-weight: 600;
  box-shadow: 0 1px 0 rgba(255,255,255,0.18) inset, 0 6px 14px rgba(37, 99, 235, 0.22);
}
.group button.primary:hover:not(:disabled) {
  background: linear-gradient(180deg, #5b9af8 0%, #2563eb 100%);
}
select, input[type=number], input[type=text] {
  background: var(--bg0); border: 1px solid var(--line); color: inherit;
  border-radius: var(--radius); padding: 0.22rem 0.4rem; width: 100%;
}
select:focus, input[type=number]:focus, input[type=text]:focus, textarea:focus {
  outline: none; border-color: var(--select);
  box-shadow: 0 0 0 3px var(--accent-dim);
}
.palette-item {
  display: grid;
  grid-template-columns: 44px 1fr;
  gap: 0.2rem 0.55rem;
  border: 1px solid var(--line); border-radius: 10px;
  padding: 0.5rem 0.55rem; margin-bottom: 0.4rem; cursor: pointer;
  background: var(--bg0);
  transition: border-color 0.15s var(--ease), background 0.15s var(--ease),
              transform 0.12s var(--ease);
  align-items: start;
}
.palette-item:hover {
  border-color: color-mix(in srgb, var(--select) 45%, var(--line));
  background: rgba(59, 130, 246, 0.07);
  transform: translateY(-1px);
}
.palette-item .thumb {
  width: 44px; height: 44px; border-radius: var(--radius); grid-row: 1 / span 3;
  background: #0b1117; border: 1px solid var(--line); object-fit: cover;
}
.palette-item .thumb.missing {
  display: flex; align-items: center; justify-content: center;
  color: var(--mute); font-size: 0.5rem; letter-spacing: 0.05em;
  text-transform: uppercase;
}
.palette-item .name { font-size: 0.8rem; font-weight: 500; }
.palette-item .std { font-size: 0.66rem; color: var(--dim); margin-top: 0.14rem; }
.palette-item .params { grid-column: 1 / -1; }
.aside-tabs {
  display: flex; gap: 0; margin: 0 0 0.55rem;
  padding: 0; border-radius: 0; background: transparent;
  border: 0; border-bottom: 1px solid var(--line);
}
.aside-tabs button {
  flex: 1; padding: 0.4rem 0.35rem; border: 0; background: transparent;
  color: var(--dim); font-size: 0.72rem; font-weight: 600;
  letter-spacing: 0; text-transform: none;
  border-bottom: 2px solid transparent; border-radius: 0;
}
.aside-tabs button:hover { color: var(--text); background: rgba(59, 130, 246, 0.06); }
.aside-tabs button.on {
  background: transparent;
  color: var(--text); border-bottom-color: var(--select); border-radius: 0;
  box-shadow: none;
}
#libraryPane { display: none; }
#libraryPane.on { display: block; }
#partsPane.off { display: none; }
.library-card {
  display: grid; grid-template-columns: 72px 1fr; gap: 0.55rem;
  padding: 0.55rem; margin-bottom: 0.55rem;
  border: 1px solid var(--line); border-radius: var(--radius);
  background: var(--bg0);
}
.library-card img {
  width: 72px; height: 72px; border-radius: var(--radius);
  background: #0b1117; border: 1px solid var(--line); object-fit: cover;
}
.library-card .name { font-size: 0.84rem; font-weight: 600; }
.library-card .std { font-size: 0.68rem; color: var(--dim); margin: 0.25rem 0 0.45rem; line-height: 1.4; }
.library-card button { width: 100%; }
.cat {
  font-size: 0.58rem; text-transform: uppercase; letter-spacing: 0.1em;
  color: var(--mute); margin: 0; font-weight: 600; cursor: pointer;
  list-style: none; display: flex; align-items: center; gap: 0.35rem;
  padding: 0.45rem 0 0.2rem;
}
.cat::-webkit-details-marker { display: none; }
.cat::before {
  content: ""; width: 0; height: 0;
  border-left: 4px solid currentColor;
  border-top: 3px solid transparent; border-bottom: 3px solid transparent;
  transition: transform 0.14s var(--ease);
}
details.cat-group[open] > .cat::before { transform: rotate(90deg); }
details.cat-group { margin: 0.15rem 0 0.35rem; }
.cat .badge {
  margin-left: auto; font-size: 0.62rem; letter-spacing: 0.02em;
  text-transform: none; color: var(--mute);
  background: transparent; border-radius: 0; padding: 0;
  font-family: var(--mono);
}
.params { margin: 0.4rem 0 0.15rem; display: grid; gap: 0.3rem; }
.params label {
  display: grid; grid-template-columns: 1fr 5.6rem; gap: 0.4rem;
  align-items: center; font-size: 0.72rem; color: var(--dim);
}
.row { display: flex; gap: 0.35rem; align-items: center; margin: 0.4rem 0; flex-wrap: wrap; }
.grid3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.28rem; }
.grid3 label { font-size: 0.62rem; color: var(--dim); display: block; margin-bottom: 0.12rem; }
.axl { display: inline-block; width: 0.5rem; }
.ax { color: #ff6f66; } .ay { color: #63d17c; } .az { color: #6fa8ff; }
ul.parts { list-style: none; margin: 0; padding: 0; }
ul.parts li {
  padding: 0.34rem 0.45rem; border-radius: var(--radius); cursor: pointer;
  font-size: 0.77rem; display: flex; justify-content: space-between; gap: 0.4rem;
  transition: background 0.12s var(--ease);
}
ul.parts li:hover { background: rgba(59, 130, 246, 0.06); }
ul.parts li.sel {
  background: rgba(59, 130, 246, 0.14); box-shadow: inset 2px 0 0 var(--select);
}
ul.parts li .tag { color: var(--dim); font-size: 0.66rem; font-family: var(--mono); }
.pill {
  display: inline-block; font-size: 0.62rem; padding: 0 0.15rem;
  border-radius: 0; font-weight: 600; letter-spacing: 0; font-family: var(--mono);
  background: transparent; border: 0;
}
.pass { color: var(--ok); }
.fail { color: var(--bad); }
.warn { color: var(--warn); }
.unknown { color: var(--mute); }
.rule {
  display: flex; justify-content: space-between; align-items: center;
  gap: 0.4rem; padding: 0.32rem 0; border-bottom: 1px solid rgba(255,255,255,0.04);
  font-size: 0.75rem;
}
.rule span.d { color: var(--dim); font-size: 0.69rem; }
#toast {
  position: absolute; left: 50%; bottom: 1rem; transform: translateX(-50%);
  padding: 0.55rem 0.95rem; border-radius: 999px; font-size: 0.79rem; max-width: 80%;
  display: none; z-index: 9; box-shadow: var(--shadow);
  backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
}
#toast.err {
  background: #3a1c1c; color: #ffd9d2; border: 1px solid #6d2f2f;
  animation: toastIn 0.22s var(--ease);
}
#toast.ok {
  background: #163028; color: #c8f0dc; border: 1px solid #2f6b52;
  animation: toastIn 0.22s var(--ease);
}
#busy {
  position: absolute; inset: 0; z-index: 8; pointer-events: all;
  background: rgba(6, 10, 14, 0.28); backdrop-filter: blur(1px);
  display: none;
}
#busy.on { display: block; cursor: progress; }
#picker {
  border: 1px solid var(--line-strong); border-radius: var(--radius-lg);
  background: var(--glass); color: var(--text);
  padding: 0; width: min(28rem, 92vw); box-shadow: var(--shadow);
  backdrop-filter: blur(18px); -webkit-backdrop-filter: blur(18px);
}
#picker::backdrop { background: rgba(4, 8, 12, 0.58); }
#settingsDialog {
  border: 1px solid var(--line-strong); border-radius: var(--radius-lg);
  background: var(--glass); color: var(--text); padding: 0;
  width: min(28rem, 94vw); box-shadow: var(--shadow);
  backdrop-filter: blur(18px); -webkit-backdrop-filter: blur(18px);
}
#settingsDialog::backdrop { background: rgba(4, 8, 12, 0.55); }
.settings-body {
  padding: 0.75rem 0.85rem 0.95rem; display: grid; gap: 0.85rem;
}
.settings-row { display: grid; gap: 0.35rem; }
.settings-row .field-label {
  font-size: 0.72rem; font-weight: 600; color: var(--dim);
}
.settings-seg { display: flex; flex-wrap: wrap; gap: 0.25rem; }
.settings-seg button {
  flex: 1 1 auto; min-width: 4.5rem; justify-content: center;
  font-size: 0.72rem; padding: 0.32rem 0.45rem;
}
.settings-hint { margin: 0; color: var(--mute); font-size: 0.68rem; line-height: 1.4; }
.settings-actions {
  display: flex; gap: 0.35rem; justify-content: flex-end; padding-top: 0.15rem;
  border-top: 1px solid var(--line); margin-top: 0.15rem; padding-top: 0.65rem;
}
.picker-bar {
  display: flex; align-items: center; gap: 0.6rem;
  padding: 0.7rem 0.85rem; border-bottom: 1px solid var(--line);
}
.picker-bar strong { font-family: var(--font-brand); letter-spacing: -0.02em; }
#pickerList {
  max-height: 22rem; overflow: auto; padding: 0.45rem;
  display: flex; flex-direction: column; gap: 0.2rem;
}
#pickerList button {
  width: 100%; text-align: left; justify-content: flex-start;
  background: transparent; border: 1px solid transparent;
}
#pickerList button:hover {
  border-color: var(--line-strong); background: rgba(148,172,196,.08);
}
#pickerList .meta { color: var(--mute); font-size: 0.68rem; margin-left: auto; }
#hint {
  position: absolute; right: 0.85rem; bottom: 0.7rem; font-size: 0.68rem;
  color: var(--mute); pointer-events: none; text-align: right; line-height: 1.55;
}
main.measuring #hint, main.sectioning #hint, main.mating #hint { display: none; }
.parts li.dim { opacity: 0.4; }
.parts li .tag { text-transform: lowercase; }
#readout {
  position: absolute; left: 50%; top: 0.7rem; transform: translateX(-50%);
  font-size: 0.75rem; color: var(--text); background: var(--glass);
  border: 1px solid var(--line-strong); padding: 0.3rem 0.7rem;
  border-radius: 999px; display: none; font-family: var(--mono);
  font-variant-numeric: tabular-nums; pointer-events: none;
  box-shadow: var(--shadow); animation: toastIn 0.2s var(--ease);
  backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
}
#tools {
  position: absolute; left: 0.85rem; bottom: 0.85rem;
  display: flex; flex-direction: column; align-items: flex-start; gap: 0.4rem;
  max-width: calc(100% - 1.7rem);
  /* The column is as wide as the tool row. Pass clicks through empty space
     (the gap beside the scale bar) so orbit and select still reach the canvas. */
  pointer-events: none;
}
#toolRow, #sectionTools, #terrainRow { pointer-events: auto; }
#toolRow {
  display: flex; gap: 0.28rem; flex-wrap: nowrap;
  max-width: 100%; overflow-x: scroll;
  padding: 0.28rem; border-radius: 12px; border: 1px solid var(--line);
  background: var(--glass);
  box-shadow: var(--shadow);
  scrollbar-width: auto;
  backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
}
#toolRow button { padding: 0.26rem 0.52rem; font-size: 0.72rem; }
#sectionTools {
  display: none; align-items: center; gap: 0.3rem;
  padding: 0.28rem 0.4rem; border-radius: var(--radius); border: 1px solid var(--line);
  background: var(--panel);
}
#sectionTools.on { display: flex; }
#terrainRow {
  display: flex; align-items: center; gap: 0.4rem; flex-wrap: nowrap;
  max-width: 100%; overflow-x: scroll;
  padding: 0.32rem 0.45rem; border-radius: 10px;
  border: 1px solid var(--line); background: var(--glass);
  box-shadow: var(--shadow);
  scrollbar-width: auto;
  backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
}
#terrainRow[hidden] { display: none; }
#terrainRow label { display: flex; align-items: center; gap: 0.28rem; }
#terrainRow b { color: var(--select); font-variant-numeric: tabular-nums; }
#terrainReadout { font-variant-numeric: tabular-nums; }
.note { color: var(--warn); font-size: 0.7rem; line-height: 1.45; }
.empty { color: var(--dim); font-size: 0.76rem; line-height: 1.5; }
.mm { color: var(--mute); font-size: 0.62rem; text-transform: uppercase;
  letter-spacing: 0.08em; font-weight: 600; }
.std { color: var(--dim); font-size: 0.72rem; line-height: 1.45; }
@keyframes toastIn {
  from { opacity: 0; transform: translateX(-50%) translateY(8px); }
  to { opacity: 1; transform: translateX(-50%) translateY(0); }
}
@keyframes rise {
  from { opacity: 0; transform: translateY(6px); }
  to { opacity: 1; transform: translateY(0); }
}
@keyframes fade { from { opacity: 0; } to { opacity: 1; } }
@media (max-width: 1100px) {
  #app { grid-template-columns: 220px 5px 1fr 5px 280px; }
  .brand-text span { display: none; }
  .command-trigger span { display: none; }
  .command-trigger { min-width: 2.4rem; padding: 0 0.45rem; justify-content: center; }
}

/* Cockpit: modes, domain rail, workbench, status, command palette */
.mode-switch {
  display: flex; align-items: stretch; gap: 0; flex: 0 0 auto;
  border: 1px solid var(--line); border-radius: 999px;
  background: var(--bg0); padding: 2px; height: 30px;
}
.mode-switch button {
  background: transparent; border: 0; border-bottom: 0;
  color: var(--dim); font: 500 0.74rem var(--font); letter-spacing: 0;
  text-transform: none; padding: 0 0.72rem; cursor: pointer; height: 24px;
  border-radius: 999px;
}
@media (max-width: 800px) {
  header > .mode-switch { order: -1; }
}
.mode-switch button:last-child { border-right: 0; }
.mode-switch button:hover { color: var(--text); background: rgba(59, 130, 246, 0.08); }
.mode-switch button.on {
  color: var(--text); background: rgba(59, 130, 246, 0.18);
  box-shadow: inset 0 0 0 1px color-mix(in srgb, var(--select) 40%, transparent);
}
.mode-switch button[data-mode="ai"] {
  letter-spacing: 0.02em; font-weight: 600;
}
.mode-switch button[data-mode="ai"]:not(.on) {
  color: var(--text);
}
.command-trigger {
  display: flex; align-items: center; gap: 0.55rem;
  min-width: 11rem; height: 28px; padding: 0 0.5rem 0 0.65rem;
  border: 1px solid var(--line); border-radius: 999px;
  background: var(--bg0); color: var(--mute); cursor: pointer;
  font: 0.7rem var(--font);
}
.command-trigger:hover { border-color: var(--select); color: var(--dim); background: rgba(59, 130, 246, 0.06); }
.domain-nav button:hover { color: var(--text); background: rgba(59, 130, 246, 0.08); }
.domain-nav button.on {
  color: var(--text); background: rgba(59, 130, 246, 0.1); border-left-color: var(--select);
}
.wb-tabs button.on { color: var(--text); border-bottom-color: var(--select); }
.aside-tabs button.on {
  background: transparent;
  color: var(--text); border-bottom-color: var(--select); border-radius: 0;
  box-shadow: none;
}
#systemGraph .g-node circle { fill: #1c2129; stroke: #6b7382; stroke-width: 1.1; }
#systemGraph .g-node.on circle { fill: var(--select); stroke: var(--select-hi); }
.pass { color: var(--ok); }
.fail { color: var(--bad); }
.warn { color: var(--warn); }
.command-trigger kbd {
  margin-left: auto; font: 0.6rem var(--mono); color: var(--mute);
  border: 1px solid var(--line); border-radius: var(--radius); padding: 0 0.22rem;
}
#projectRail, aside.right {
  background: var(--panel); backdrop-filter: none;
}
#projectRail {
  display: flex; flex-direction: column; min-height: 0; padding: 0;
  overflow: hidden;
}
.domain-nav {
  display: flex; flex-direction: column; gap: 0; flex: 0 0 auto;
  border-bottom: 1px solid var(--line); background: var(--bg1);
  padding: 0.25rem 0;
}
.domain-nav button {
  text-align: left; border: 0; background: transparent; color: var(--dim);
  border-radius: 0; padding: 0.28rem 0.65rem; font-size: 0.72rem;
  border-left: 2px solid transparent;
}
.domain-nav button:hover { color: var(--text); background: rgba(59, 130, 246, 0.08); }
.domain-nav button.on {
  color: var(--text); background: rgba(59, 130, 246, 0.1); border-left-color: var(--select);
}
.domain-panes { flex: 1; min-height: 0; overflow-y: scroll; padding: 0.45rem 0.55rem 0.7rem; }
.domain-pane[hidden] { display: none; }
#projectRail .project-block { margin-bottom: 0.55rem; }
#app[data-mode="simulate"] .domain-nav button[data-domain="mechanical"] { opacity: 0.55; }
#app[data-mode="build"] .domain-nav button[data-domain="mechanical"] { opacity: 0.7; }
#app[data-mode="simulate"] #sectAerial { display: none; }
#app[data-mode="build"] #sectJoints { display: none; }
#app[data-mode="design"] .wb-sim-hint,
#app[data-mode="build"] .wb-sim-hint,
#app[data-mode="ai"] .wb-sim-hint { opacity: 0.55; }
#app[data-mode="simulate"] #toolRow { outline: 1px solid color-mix(in srgb, var(--select) 35%, var(--line)); }
#app[data-mode="ai"] #projectRail { display: none; }
#app[data-mode="ai"] #aiChatRail { display: flex; }

/* AI workspace. Manual mode keeps the full editor grid. */
#modeAi { order: -1; }
#app[data-mode="ai"] {
  grid-template-columns: minmax(18rem, 28rem) minmax(0, 1fr);
  grid-template-rows: auto auto minmax(0, 1fr);
  height: 100dvh;
}
#app[data-mode="ai"] > main,
#app[data-mode="ai"] > #aiChatRail { min-width: 0; min-height: 0; }
#app[data-mode="ai"] :is(#inspectorRail, #workbench, #statusbar, .splitter),
#app[data-mode="ai"] header > :is(h1, .divider, #btnCommand, #btnAerial, #btnCodesign, #btnConnections, #btnAnalysePrint),
#app[data-mode="ai"] header > .group > :is(.mm, #snapPick, #shareViewport),
#app[data-mode="ai"] :is(#modeSimulate, #modeBuild, #sectionTools, #terrainRow, #sketcher, #sculptPanel),
#app[data-mode="ai"] #toolRow > :not(#btnFit, #btnRenderStyle),
#app[data-mode="ai"] #menubar > .menu:not([data-menu="file"]),
#app[data-mode="ai"] #aiChatRail :is(#btnAiApply, #btnAiReject):disabled {
  display: none;
}
#app[data-mode="ai"] #designName { min-width: 0; }
#aiChatRail .ai-head { padding: .9rem 1rem .7rem; }
#aiChatRail .ai-compose { padding: .7rem 1rem .9rem; }
#aiChatRail .ai-compose textarea, #aiChatRail .ai-bubble { font-size: .87rem; }
#aiChatRail .ai-secondary { margin-top: .2rem; font-size: .75rem; color: var(--dim); }
#aiChatRail .ai-secondary summary { cursor: pointer; }
#aiChatRail .ai-secondary .row { margin-top: .35rem; }
#aiProposalSlot { flex: 0 1 auto; min-height: 0; max-height: 26%; overflow: auto; padding: 0 .85rem; }
#aiProposalSlot[hidden], #aiSignIn[hidden] { display: none; }
#aiChatRail #aiSignIn { margin-top: .5rem; color: var(--select-hi); }
@media (max-width: 800px) {
  #app[data-mode="ai"] {
    grid-template-columns: minmax(0, 1fr);
    grid-template-rows: auto auto minmax(10rem, 1fr) minmax(8rem, .68fr);
  }
  #app[data-mode="ai"] > main { grid-row: 4; }
  #app[data-mode="ai"] header {
    height: auto; min-height: 48px; flex-wrap: wrap; padding-block: .35rem;
  }
  #app[data-mode="ai"] header > :is(#designName, #demoChip) { display: none; }
}
#aiChatRail {
  display: none; flex-direction: column; min-height: 0;
  background: var(--panel); border-right: 1px solid var(--line);
  overflow: hidden;
}
#aiChatRail .ai-head {
  flex: 0 0 auto; padding: 0.7rem 0.75rem 0.55rem;
  border-bottom: 1px solid var(--line);
  background:
    linear-gradient(180deg, rgba(59, 130, 246, 0.07), transparent 70%),
    var(--bg1);
}
#aiChatRail .ai-head h2 {
  margin: 0; font: 700 0.92rem var(--font-brand); letter-spacing: -0.03em; color: var(--text);
}
#aiChatRail .ai-head p {
  margin: 0.3rem 0 0; font-size: 0.68rem; color: var(--mute); line-height: 1.45;
}
#aiChatRail .ai-claude-link {
  display: inline-block; margin-top: 0.45rem; padding: 0.28rem 0.62rem;
  border: 1px solid #2563eb; border-radius: var(--radius);
  background: #2563eb; color: #fff; font-size: 0.75rem; font-weight: 600;
  text-decoration: none;
}
#aiChatRail .ai-claude-link:hover { background: #1d4ed8; }
#aiChatRail .ai-head p a { color: var(--select-hi); }
#aiChatRail .ai-status {
  margin-top: 0.45rem; font-size: 0.64rem; color: var(--warn);
  font-family: var(--mono);
  display: inline-flex; align-items: center; gap: 0.35rem;
  padding: 0.12rem 0.45rem; border-radius: 999px;
  border: 1px solid color-mix(in srgb, var(--warn) 35%, var(--line));
  background: rgba(251, 191, 36, 0.08);
}
#aiChatRail .ai-status.ok {
  color: var(--ok);
  border-color: color-mix(in srgb, var(--ok) 35%, var(--line));
  background: rgba(74, 222, 128, 0.08);
}
#aiChatRail .ai-progress {
  flex: 0 0 auto; margin: 0.35rem 0.55rem; padding: 0.45rem 0.55rem;
  border: 1px solid var(--line); border-radius: var(--radius); background: var(--bg0);
}
#aiChatRail .ai-progress[hidden] { display: none; }
#aiChatRail .ai-progress-head {
  display: flex; align-items: center; justify-content: space-between; gap: 0.4rem;
  font-size: 0.72rem; margin-bottom: 0.3rem;
}
#aiChatRail .ai-progress-head strong { font: 600 0.74rem var(--font); color: var(--text); }
#aiChatRail .ai-progress-elapsed {
  font: 0.62rem var(--mono); color: var(--mute);
}
#aiChatRail .ai-progress-list {
  list-style: none; margin: 0; padding: 0; display: grid; gap: 0.22rem;
  max-height: 9rem; overflow-y: scroll;
}
#aiChatRail .ai-progress-list li {
  display: grid; grid-template-columns: 0.7rem 1fr auto; gap: 0.4rem;
  align-items: start; font-size: 0.68rem; color: var(--mute);
}
#aiChatRail .ai-progress-list li .mark {
  font: 0.62rem var(--mono); line-height: 1.35; color: var(--dim);
}
#aiChatRail .ai-progress-list li.running { color: var(--text); }
#aiChatRail .ai-progress-list li.running .mark { color: var(--select); }
#aiChatRail .ai-progress-list li.done .mark { color: var(--ok); }
#aiChatRail .ai-progress-list li.error { color: var(--err, #c44); }
#aiChatRail .ai-progress-list li.error .mark { color: var(--err, #c44); }
#aiChatRail .ai-progress-list li.skipped { color: var(--dim); }
#aiChatRail .ai-progress-list .detail {
  display: block; font: 0.6rem var(--mono); color: var(--dim); margin-top: 0.1rem;
}
#aiChatRail .ai-progress-list .tms {
  font: 0.58rem var(--mono); color: var(--dim); white-space: nowrap;
}
#aiChatRail .ai-compose .row button:disabled {
  opacity: 0.45; cursor: not-allowed;
}
#aiChatRail .ai-log {
  flex: 1; min-height: 0; overflow-y: scroll; padding: 0.55rem 0.65rem;
  display: flex; flex-direction: column; gap: 0.45rem;
}
#aiChatRail .ai-bubble {
  max-width: 100%; padding: 0.5rem 0.6rem; border-radius: 10px;
  font-size: 0.74rem; line-height: 1.5; border: 1px solid var(--line);
  white-space: pre-wrap; word-break: break-word;
}
#aiChatRail .ai-bubble.user {
  align-self: flex-end; background: rgba(59, 130, 246, 0.16);
  border-color: color-mix(in srgb, var(--select) 45%, var(--line));
  border-bottom-right-radius: 3px;
}
#aiChatRail .ai-bubble.assistant {
  align-self: stretch; background: var(--bg0); color: var(--text);
  border-bottom-left-radius: 3px;
}
#aiChatRail .ai-bubble .meta {
  display: block; margin-bottom: 0.2rem; font-size: 0.62rem;
  color: var(--mute); font-family: var(--mono);
}
#aiChatRail .ai-tools {
  font-size: 0.66rem; font-family: var(--mono); color: var(--dim);
  border-left: 2px solid var(--select); padding-left: 0.45rem; margin: 0.15rem 0;
}
#aiChatRail .ai-compose {
  flex: 0 0 auto; border-top: 1px solid var(--line); padding: 0.55rem 0.65rem 0.65rem;
  display: grid; gap: 0.4rem; background: var(--bg1);
}
#aiChatRail .ai-compose textarea {
  width: 100%; min-height: 4.4rem; resize: vertical;
  background: var(--bg0); color: var(--text); border: 1px solid var(--line);
  border-radius: 10px; padding: 0.5rem 0.6rem; font: 0.76rem var(--font);
}
#aiChatRail .ai-compose textarea:focus {
  outline: none; border-color: var(--select);
  box-shadow: 0 0 0 3px var(--accent-dim);
}
#aiChatRail .ai-compose .row { display: flex; gap: 0.3rem; flex-wrap: wrap; }
#aiChatRail .fab-ready-panel {
  flex: 0 0 auto; margin: 0.35rem 0.55rem; padding: 0.45rem 0.55rem;
  border: 1px solid var(--line); border-radius: var(--radius); background: var(--bg0);
}
#aiChatRail .fab-ready-head {
  display: flex; align-items: center; justify-content: space-between; gap: 0.4rem;
  font-size: 0.74rem;
}
#aiChatRail .fab-badge {
  font: 600 0.66rem var(--mono); padding: 0.12rem 0.4rem; border-radius: 999px;
  border: 1px solid var(--line); color: var(--mute);
}
#aiChatRail .fab-badge.pass {
  color: var(--ok); border-color: color-mix(in srgb, var(--ok) 45%, var(--line));
}
#aiChatRail .fab-badge.blocked, #aiChatRail .fab-badge.fail {
  color: var(--err, #c44); border-color: color-mix(in srgb, #c44 45%, var(--line));
}
#aiChatRail .fab-badge.shop {
  color: var(--warn); border-color: color-mix(in srgb, var(--warn) 45%, var(--line));
}
#aiChatRail .fab-causes {
  margin: 0.35rem 0 0; padding-left: 1.1rem; font-size: 0.68rem; color: var(--text);
}
#aiChatRail .fab-causes li.missing { color: var(--warn); }
#aiChatRail .fab-causes li.unmet { color: var(--err, #c44); }
#aiPreviewPanel .req-row {
  display: grid; grid-template-columns: 1fr auto; gap: 0.25rem 0.5rem;
  padding: 0.22rem 0; border-bottom: 1px solid var(--line); font-size: 0.7rem;
}
#aiPreviewPanel .assumptions {
  margin: 0.35rem 0 0; padding-left: 1rem; color: var(--mute); font-size: 0.66rem;
}
#workbench {
  grid-column: 1 / -1;
  display: flex; flex-direction: column; min-height: 0;
  border-top: 1px solid var(--line); background: var(--bg1);
}
.wb-tabs {
  display: flex; align-items: stretch; gap: 0; flex: 0 0 auto;
  border-bottom: 1px solid var(--line); background: var(--bg1);
  padding: 0 0.25rem;
}
.wb-tabs button {
  background: transparent; border: 0; border-bottom: 2px solid transparent;
  color: var(--dim); font: 500 0.7rem var(--font); letter-spacing: 0;
  text-transform: none; padding: 0.35rem 0.55rem; cursor: pointer;
}
.wb-tabs button:hover { color: var(--text); background: rgba(59, 130, 246, 0.06); }
.wb-tabs button.on { color: var(--text); border-bottom-color: var(--select); }
.wb-body { flex: 1; min-height: 0; overflow-y: scroll; padding: 0.4rem 0.55rem; }
.wb-pane[hidden] { display: none; }
.wb-row {
  display: grid; grid-template-columns: auto 1fr auto; gap: 0.35rem 0.55rem;
  align-items: start; padding: 0.22rem 0.1rem; border-bottom: 1px solid var(--line);
  font-size: 0.72rem; cursor: pointer;
}
.wb-row:hover { background: rgba(59, 130, 246, 0.06); }
.wb-row .meta { color: var(--mute); font-family: var(--mono); font-size: 0.64rem; }
.wb-actions { display: flex; gap: 0.3rem; margin-bottom: 0.4rem; flex-wrap: wrap; }
.wb-actions button:disabled { opacity: 0.45; cursor: not-allowed; }
.proposal-card {
  border: 1px solid var(--line-strong); background: var(--bg0);
  padding: 0.55rem 0.65rem; margin: 0 0 0.55rem; border-radius: var(--radius);
}
.proposal-card h3 {
  margin: 0 0 0.35rem; font-size: 0.78rem; font-weight: 600; color: var(--text);
}
.proposal-effects {
  margin: 0 0 0.5rem; padding: 0; list-style: none;
  font: 0.72rem/1.45 var(--mono); color: var(--dim);
}
.proposal-effects .plus { color: var(--ok); }
.proposal-effects .minus { color: var(--bad); }
.proposal-effects .same { color: var(--mute); }
#statusbar {
  grid-column: 1 / -1;
  display: flex; align-items: center; gap: 0.75rem; flex-wrap: nowrap;
  padding: 0 0.7rem; min-height: 24px;
  border-top: 1px solid var(--line);
  background: linear-gradient(180deg, var(--bg1), var(--bg0));
  color: var(--mute); font: 0.62rem var(--mono); letter-spacing: 0;
  overflow-x: auto;
}
#statusbar .stat { color: var(--dim); white-space: nowrap; }
#statusbar .stat b { font-weight: 600; color: var(--text); }
#statusbar .stat.fail b { color: var(--bad); }
#statusbar .stat.pass b { color: var(--ok); }
#statusbar .stat.warn b { color: var(--warn); }
#statusbar .status-spacer { flex: 1; }
.command-backdrop {
  position: fixed; inset: 0; z-index: 50;
  background: rgba(4, 8, 12, 0.55); display: grid; place-items: start center;
  padding-top: 12vh;
  backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
}
.command-backdrop[hidden] { display: none; }
.command-menu {
  width: min(540px, 92vw); background: var(--glass); border: 1px solid var(--line-strong);
  border-radius: var(--radius-lg); box-shadow: var(--shadow); overflow: hidden;
  backdrop-filter: blur(22px); -webkit-backdrop-filter: blur(22px);
}
.command-input {
  display: flex; align-items: center; gap: 0.5rem; padding: 0.7rem 0.8rem;
  border-bottom: 1px solid var(--line);
}
.command-input input {
  flex: 1; background: transparent; border: 0; color: var(--text);
  font: 0.9rem var(--font); outline: none;
}
.command-input kbd {
  font: 0.6rem var(--mono); color: var(--mute);
  border: 1px solid var(--line); border-radius: var(--radius); padding: 0.05rem 0.25rem;
}
.command-results { max-height: 22rem; overflow: auto; padding: 0.28rem; }
.command-results button {
  display: flex; width: 100%; align-items: flex-start; gap: 0.55rem;
  text-align: left; background: transparent; border: 0; color: var(--text);
  padding: 0.48rem 0.55rem; border-radius: 8px; cursor: pointer; font: inherit;
}
.command-results button:hover, .command-results button.active {
  background: rgba(59, 130, 246, 0.16);
}
.command-results button strong { display: block; font-size: 0.78rem; font-weight: 600; }
.command-results button small {
  display: block; color: var(--mute); font-size: 0.66rem; margin-top: 0.1rem;
}
.command-results button kbd {
  margin-left: auto; font: 0.6rem var(--mono); color: var(--mute);
}
#systemGraph svg { width: 100%; height: 240px; background: var(--bg0);
  border: 1px solid var(--line); border-radius: var(--radius); }
#systemGraph .g-node { cursor: pointer; }
#systemGraph .g-node circle { fill: #1c2129; stroke: #6b7382; stroke-width: 1.1; }
#systemGraph .g-node.on circle { fill: var(--select); stroke: var(--select-hi); }
#systemGraph .g-node text { fill: var(--dim); font: 9px var(--mono); }
#systemGraph .g-edge { fill: none; stroke: #3a414d; stroke-width: 1.1; }
#systemGraph .g-edge.drive { stroke: var(--warn); stroke-dasharray: 4 3; }
#systemGraph .g-edge.net_power { stroke: #a86a5a; }
#systemGraph .g-edge.net_signal { stroke: #6a8aaa; stroke-dasharray: 2 2; }
.graph-view-switch { display: flex; gap: 0.25rem; margin-bottom: 0.35rem; }
#proposalBanner:not(:empty) { display: none; }
</style></head>
<body>
<script>
(function () {
  try {
    var c = JSON.parse(localStorage.getItem("franklin.studio.appearance") || "{}");
    var r = document.documentElement;
    if (c.scale) r.style.setProperty("--ui-scale", String(c.scale));
    if (c.font) r.dataset.font = c.font;
    if (c.theme) r.dataset.theme = c.theme;
    if (c.accent) r.dataset.accent = c.accent;
  } catch (e) {}
})();
</script>
<div id="app" data-mode="ai">
<header>
  <a class="brand" href="/" title="Franklin">
    <span class="brand-mark" aria-hidden="true"></span>
    <span class="brand-text">
      <strong>Franklin</strong>
      <span>Design Studio</span>
    </span>
  </a>
  <a id="demoChip" class="demo-chip" href="/" hidden
     title="This online Studio is a limited demo. Real work runs locally.">Limited demo — run locally</a>
  <h1>Franklin Design Studio</h1>
  <div class="divider" aria-hidden="true"></div>
  <nav class="menubar" id="menubar">
    <div class="menu" data-menu="file"><button type="button">File</button>
      <div class="items">
        <button data-cmd="tab-new">New design<span class="key">Ctrl+N</span></button>
        <button data-cmd="open">Open…</button>
        <button data-cmd="btnSave">Save<span class="key">Ctrl+S</span></button>
        <hr>
        <button data-cmd="btnImportStep">Import STEP or STL…</button>
        <button data-cmd="btnImportPackage">Import device package (.fdev.zip)…</button>
        <button data-cmd="btnExportStep">Export STEP</button>
        <button data-cmd="build-quote">Request a build quote</button>
        <button data-cmd="btnExportDxf">Export DXF profiles</button>
        <button data-cmd="btnShopPackage">Download shop kit (zip)</button>
        <button data-cmd="btnPublishPackage">Publish device package (.fdev.zip)…</button>
        <button data-cmd="btnPackagePage">Open package page</button>
        <button data-cmd="btnFab">Fabrication package</button>
        <hr>
        <button data-cmd="btnClear" class="danger">Clear design</button>
      </div>
    </div>
    <div class="menu" data-menu="edit"><button type="button">Edit</button>
      <div class="items">
        <button data-cmd="btnUndo">Undo<span class="key">Ctrl+Z</span></button>
        <button data-cmd="btnRedo">Redo<span class="key">Ctrl+Shift+Z</span></button>
        <hr>
        <button data-cmd="mode-move">Move mode<span class="key">G</span></button>
        <button data-cmd="mode-rotate">Rotate mode<span class="key">R</span></button>
        <button data-cmd="delete" class="danger">Delete selected
          <span class="key">Del</span></button>
      </div>
    </div>
    <div class="menu" data-menu="view"><button type="button">View</button>
      <div class="items">
        <button data-cmd="view-iso">Isometric<span class="key">0</span></button>
        <button data-cmd="view-front">Front<span class="key">1</span></button>
        <button data-cmd="view-top">Top<span class="key">5</span></button>
        <hr>
        <button data-cmd="btnFit">Fit all<span class="key">F</span></button>
        <button data-cmd="btnZoomSel">Zoom to part</button>
        <hr>
        <button data-cmd="btnSection">Toggle section<span class="key">S</span></button>
        <button data-cmd="mode-measure">Measure<span class="key">M</span></button>
        <button data-cmd="mode-mate">Mate connectors<span class="key">C</span></button>
        <button data-cmd="btnIsolate">Isolate selection<span class="key">I</span></button>
        <button data-cmd="btnHide">Hide selection<span class="key">H</span></button>
        <button data-cmd="btnShowAll">Show all<span class="key">Alt+H</span></button>
        <button data-cmd="btnShot">Snapshot</button>
      </div>
    </div>
    <div class="menu" data-menu="insert"><button type="button">Insert</button>
      <div class="items">
        <button data-cmd="sample">Load sample…</button>
        <button data-cmd="btnPadRect">Pad rectangle</button>
        <button data-cmd="btnOpenSketcher">Constrained sketcher…</button>
        <button data-cmd="btnSculpt">Sculpt printed part<span class="key">Ctrl/⌘+B</span></button>
      </div>
    </div>
    <div class="menu" data-menu="analyse"><button type="button">Analyse</button>
      <div class="items">
        <button data-cmd="btnCodesign">Physical co-design compiler</button>
        <button data-cmd="btnAerial">Aerial design &amp; wind lab</button>
        <button data-cmd="btnConnections">Creative connections</button>
        <hr>
        <button data-cmd="btnSim">Physics test</button>
        <button data-cmd="btnAnalysePrint">Analyse printability</button>
        <button data-cmd="btnGuide">Build guide</button>
        <button data-cmd="btnBuildability">Buildability report</button>
        <button data-cmd="btnEvidence">Evidence</button>
        <button data-cmd="btnPhysics">Physics</button>
        <button data-cmd="btnDiscover">Discover equations</button>
        <button data-cmd="btnDrawing">2D drawing</button>
        <button data-cmd="btnShopping">Shopping list</button>
      </div>
    </div>
    <div class="menu" data-menu="settings"><button type="button">Settings</button>
      <div class="items">
        <button data-cmd="appearance">Appearance…</button>
        <button data-cmd="text-larger">Larger text</button>
        <button data-cmd="text-smaller">Smaller text</button>
        <hr>
        <button data-cmd="appearance-reset">Reset appearance</button>
        <button id="studioUpdate" type="button" hidden>Check for Studio updates</button>
      </div>
    </div>
    <div class="menu" data-menu="help"><button type="button">Help</button>
      <div class="items">
        <button data-cmd="mode-ai">AI mode…</button>
        <button data-cmd="btnReference">Documentation</button>
        <button data-cmd="btnRefChecks">Check reference</button>
        <hr>
        <button data-cmd="btnCommand">Command palette<span class="key">&#8984;K</span></button>
      </div>
    </div>
  </nav>
  <div class="divider" aria-hidden="true"></div>
  <div class="mode-switch" role="group" aria-label="Studio mode">
    <button type="button" data-mode="design" id="modeDesign" aria-pressed="false">Manual</button>
    <button type="button" data-mode="simulate" id="modeSimulate">Simulate</button>
    <button type="button" data-mode="build" id="modeBuild">Build</button>
    <button type="button" class="on" data-mode="ai" id="modeAi" aria-pressed="true">AI</button>
  </div>
  <div class="divider" aria-hidden="true"></div>
  <input id="designName" value="Untitled design" title="Design name">
  <div class="spacer"></div>
  <button type="button" class="command-trigger" id="btnCommand"
          title="Open command palette">
    <span>Search or run a command</span><kbd>⌘K</kbd>
  </button>
  <button id="btnAerial" class="primary"
          title="Grounded multirotor sizing, wind sweep, and 6-DoF flight test">
    Aerial Lab
  </button>
  <button id="btnCodesign" class="primary"
          title="Requirements to structure, grounded drives, packaging, and verification">
    Physical Compiler
  </button>
  <button id="btnConnections" class="primary"
          title="Search distant mechanisms and formalize falsifiable design hypotheses">
    Connections
  </button>
  <button id="btnAnalysePrint" class="primary"
          title="Recommend FFF bed orientation and support estimate for custom/printed parts">
    Printability
  </button>
  <div class="group">
    <span class="mm">snap</span>
    <select id="snapPick" style="width:6.2rem">
      <option value="0">off</option>
      <option value="0.0001">0.1 mm</option>
      <option value="0.001" selected>1 mm</option>
      <option value="0.005">5 mm</option>
      <option value="0.01">10 mm</option>
    </select>
    <button id="shareViewport" title="Invite others to watch your 3D viewport">Share live view</button>
    <button id="btnPublishPackageHeader" title="Package whole device locally (.fdev.zip)">Publish</button>
    <button id="btnUndo2" title="Undo (Ctrl+Z)">Undo</button>
    <button id="btnRedo2" title="Redo (Ctrl+Shift+Z)">Redo</button>
    <button id="btnSave2" class="primary" title="Save (Ctrl+S)">Save</button>
  </div>
  <!-- The real controls. Menu items click these rather than duplicating their
       handlers, so there is exactly one implementation of every command. -->
  <div id="hiddenCommands">
    <select id="samplePick"><option value="">Load sample…</option></select>
    <select id="documentPick"><option value="">Open design…</option></select>
    <button id="btnImportStep">Import…</button>
    <input id="stepFile" type="file" accept=".step,.stp,.stl,model/step,model/stl" hidden>
    <button id="btnImportPackage">Import package…</button>
    <input id="packageFile" type="file" accept=".fdev.zip,.zip" hidden>
    <button id="btnPublishPackage">Publish device package</button>
    <button id="btnPackagePage">Package page</button>
    <button id="btnUndo">Undo</button>
    <button id="btnRedo">Redo</button>
    <button id="btnFab">Fabrication</button>
    <button id="btnExportStep">Export STEP</button>
    <button id="btnExportDxf">Export DXF</button>
    <button id="btnShopPackage">Shop kit</button>
    <button id="btnSave">Save</button>
    <button id="btnGuide">Build guide</button>
    <button id="btnBuildability" title="Fasteners, drilling, mass, electronics, bearings, frames">Buildability</button>
    <button id="btnEvidence" title="Maturity stage, predictions vs measurements, and why a number is what it is">Evidence</button>
    <button id="btnPhysics" title="Scene anomalies, manufacture, supply and dynamics">Physics</button>
    <button id="btnDiscover" title="Discover ODE/PDE equations from observations">Discover</button>
    <button id="btnDrawing" title="Dimensioned orthographic views with a hole table">Drawing</button>
    <button id="btnShopping">Shopping list</button>
    <button id="btnSim">Physics test</button>
    <button id="btnReference" title="Concepts, the design loop, and what every check does and does not know">Docs</button>
    <button id="btnRefChecks" title="Every check, its evidence class, and its limits">Check reference</button>
    <button id="btnClear" class="danger">Clear</button>
  </div>
</header>

<div id="tabstrip" role="tablist" aria-label="Open designs"
     title="Each tab is a saved design. Switching saves the current one first."></div>
<aside id="projectRail">
  <nav class="domain-nav" aria-label="Project domains">
    <button type="button" class="on" data-domain="assembly">Assembly</button>
    <button type="button" data-domain="mechanical">Mechanical</button>
    <button type="button" data-domain="electronics">Electronics</button>
    <button type="button" data-domain="requirements">Requirements</button>
    <button type="button" data-domain="graph">System graph</button>
    <button type="button" data-domain="build">Build</button>
    <button type="button" data-domain="science">Science modules</button>
  </nav>
  <div class="domain-panes">
    <div class="domain-pane" id="domainAssembly">
      <details class="sect project-block" id="sectTree" open>
        <summary>Model tree<span class="badge" id="count">0</span></summary>
        <div class="body"><ul class="parts" id="tree"></ul></div>
      </details>
    </div>
    <div class="domain-pane" id="domainMechanical" hidden>
      <div class="aside-tabs" role="tablist" aria-label="Catalogue">
        <button type="button" class="on" id="tabParts" role="tab" aria-selected="true">Parts</button>
        <button type="button" id="tabLibrary" role="tab" aria-selected="false">Library</button>
      </div>
      <div id="partsPane">
        <h2>Parts catalogue</h2>
        <input id="paletteSearch" type="search" placeholder="Search parts, standards…"
               autocomplete="off">
        <div id="paletteCount"></div>
        <div id="palette"></div>
        <div class="custom-block">
          <h2>Custom part</h2>
          <p class="std" style="margin:.2rem 0 .45rem">Constrained sketch → pad.
            Dimensions are metres at the API; enter millimetres here.</p>
          <div class="params" style="display:grid">
            <label>width (mm)<input id="skW" type="number" value="100" step="0.1"></label>
            <label>height (mm)<input id="skH" type="number" value="60" step="0.1"></label>
            <label>depth (mm)<input id="skD" type="number" value="6" step="0.1"></label>
          </div>
          <div class="row" style="margin-top:.45rem">
            <button class="primary" id="btnPadRect">Pad rectangle</button>
            <button id="btnOpenSketcher">Sketcher…</button>
          </div>
          <div id="sketchStatus" class="std" style="margin-top:.35rem"></div>
        </div>
      </div>
      <div id="libraryPane">
        <h2>Mechanism library</h2>
        <p class="std" style="margin:.2rem 0 .55rem">Verified compounds — open one into
          the live session and edit from there.</p>
        <div id="library"></div>
      </div>
    </div>
    <div class="domain-pane" id="domainElectronics" hidden>
      <h2>Electrical</h2>
      <div class="wb-actions">
        <button type="button" id="btnRefreshElectrical">Refresh</button>
      </div>
      <div id="electricalPanel"><p class="empty">No electrical analysis yet.</p></div>
    </div>
    <div class="domain-pane" id="domainRequirements" hidden>
      <h2>Requirements</h2>
      <div id="reqsSide"><p class="empty">None declared.</p></div>
    </div>
    <div class="domain-pane" id="domainGraph" hidden>
      <div class="graph-view-switch">
        <button type="button" class="on" data-graph-view="dependency">Dependency</button>
        <button type="button" data-graph-view="energy">Energy</button>
        <button type="button" data-graph-view="signal">Signal</button>
      </div>
      <div id="systemGraphSide"><p class="empty">No graph yet.</p></div>
    </div>
    <div class="domain-pane" id="domainBuild" hidden>
      <h2>Build</h2>
      <div class="wb-actions">
        <button type="button" id="btnFabSide">Fabrication package</button>
        <button type="button" id="btnPrintSide">Analyse printability</button>
        <button type="button" id="btnGuideSide">Build guide</button>
        <button type="button" id="btnBuildabilitySide">Buildability report</button>
        <button type="button" id="btnEvidenceSide">Evidence</button>
        <button type="button" id="btnPhysicsSide">Physics</button>
        <button type="button" id="btnDrawingSide">2D drawing</button>
        <button type="button" id="btnShopSide">Shopping list</button>
        <button type="button" id="btnReferenceSide">Documentation</button>
      </div>
      <div id="printabilityPanel"><p class="empty">Run Analyse printability for custom / printed parts.</p></div>
      <div id="sourcingPanel"><p class="empty">Open Build mode and refresh sourcing.</p></div>
    </div>
    <div class="domain-pane" id="domainScience" hidden>
      <h2>Science modules</h2>
      <p class="std" style="margin:.2rem 0 .55rem">Optional modules that ship
        outside Franklin Core. Core runs whether or not they are installed, so
        an absent one reports why rather than failing.</p>
      <div id="sciencePanel"><p class="empty">Loading…</p></div>
      <div class="wb-actions" style="margin-top:.5rem">
        <button type="button" id="btnRefreshScience">Refresh</button>
      </div>
    </div>
  </div>
</aside>

<aside id="aiChatRail" aria-label="AI mode chat">
  <div class="ai-head">
    <h2>AI mode</h2>
    <!-- hosted-claude-sign-in -->
    <p>Describe what you want to build. Review the proposal in 3D before applying it.</p>
    <div class="ai-status" id="aiLlmStatus">Checking AI availability…</div>
    <a id="aiSignIn" href="/auth/google/login" target="_blank" rel="noopener" hidden>Sign in with Google</a>
  </div>
  <div class="ai-progress" id="aiProgressPanel" hidden aria-live="polite">
    <div class="ai-progress-head">
      <strong id="aiProgressTitle">Working…</strong>
      <span class="ai-progress-elapsed" id="aiProgressElapsed">0.0s</span>
    </div>
    <ul class="ai-progress-list" id="aiProgressList"></ul>
  </div>
  <div class="ai-log" id="aiChatLog" aria-live="polite"></div>
  <div id="aiProposalSlot" hidden></div>
  <div id="fabReadyPanel" class="fab-ready-panel" hidden>
    <div class="fab-ready-head">
      <strong>Part-0 fab_ready</strong>
      <span id="fabReadyBadge" class="fab-badge">—</span>
    </div>
    <p class="meta" id="fabReadyMeta"></p>
    <ul id="fabReadyCauses" class="fab-causes"></ul>
    <p class="note">fab_ready = software fabrication gates only — not a built robot,
      not physical_validation.</p>
    <div class="row">
      <button type="button" id="btnShopKitDownload">Download shop kit</button>
    </div>
  </div>
  <div class="ai-compose">
    <textarea id="aiChatInput" aria-label="Design goal" placeholder="Describe your design and any constraints…"
      rows="3"></textarea>
    <div class="row">
      <button type="button" class="primary" id="btnAiSend">Preview design</button>
      <button type="button" id="btnAiApply" disabled>Apply</button>
      <button type="button" id="btnAiReject" disabled>Reject</button>
    </div>
    <details class="ai-secondary">
      <summary>More AI tools</summary>
      <div class="row">
        <button type="button" id="btnFabReady">Build from goal</button>
        <button type="button" id="btnAiRevise">Revise contracts</button>
        <button type="button" id="btnAiClear">Clear chat</button>
      </div>
    </details>
  </div>
</aside>

<div class="splitter" id="splitL" role="separator" aria-orientation="vertical"
     aria-label="Resize the parts panel"></div>
<main>
  <canvas id="view"></canvas>
  <div id="fidelityChip" aria-live="polite">display —</div>
  <div id="welcome" hidden>
    <div class="card">
      <button type="button" class="dismiss" id="welcomeDismiss"
              aria-label="Dismiss welcome">×</button>
      <strong>Franklin</strong>
      <p>Physical IDE — place verified catalogue parts, mate them, and let
         deterministic checks decide what is true.</p>
      <p class="hint">Click <strong>AI</strong> in the header, then try
         “3 DoF arm”. Generated machines compile as dressed joint modules
         and tapered links. This card hides in AI mode, while a proposal is
         staged, and after you dismiss it (Esc).</p>
      <div class="actions">
        <button class="primary" id="welcomeOpen">Open design…</button>
        <button id="welcomeSample">Load sample</button>
        <button id="welcomeAi">Open AI mode</button>
        <button id="welcomePad">Pad rectangle</button>
      </div>
    </div>
  </div>
  <div id="viewcube" aria-label="View orientation">
    <div class="cube" id="cube">
      <div class="face" data-view="front" title="Front view (1)">Front</div>
      <div class="face" data-view="back" title="Back view (2)">Back</div>
      <div class="face" data-view="right" title="Right view (3)">Right</div>
      <div class="face" data-view="left" title="Left view (4)">Left</div>
      <div class="face" data-view="top" title="Top view (5)">Top</div>
      <div class="face" data-view="bottom" title="Bottom view (6)">Bot</div>
    </div>
    <button class="home" data-view="iso" title="Isometric view (0)">Iso</button>
  </div>
  <div id="hud"></div>
  <div id="sculptPanel" hidden>
    <!-- Click target for Insert, the command palette, and B. Lives inside
         the panel so it cannot paint on the viewport while the mode is off. -->
    <button id="btnSculpt" hidden
        title="Sculpt a printed part by brushing a mesh (Ctrl/⌘+B)">Sculpt</button>
    <div class="row"><strong>Sculpt</strong>
      <span id="sculptStatus" class="mm">no sculpt open</span></div>
    <div class="row" id="sculptStart">
      <select id="sculptBase">
        <option value="sphere">sphere</option>
        <option value="box">box</option>
        <option value="cylinder">cylinder</option>
      </select>
      <input id="sculptName" type="text" value="sculpt" size="8">
      <button id="sculptBegin">New</button>
    </div>
    <div class="row" id="sculptBrushes"></div>
    <label class="row">radius
      <input id="sculptRadius" type="range" min="1" max="30" step="0.5" value="6">
      <span id="sculptRadiusValue" class="mm">6.0 mm</span></label>
    <label class="row">strength
      <input id="sculptStrength" type="range" min="5" max="100" step="5" value="45">
      <span id="sculptStrengthValue" class="mm">0.45</span></label>
    <div class="row">mirror
      <label><input type="checkbox" id="sculptSymX"> X</label>
      <label><input type="checkbox" id="sculptSymY"> Y</label>
      <label><input type="checkbox" id="sculptSymZ"> Z</label>
    </div>
    <div class="row">
      <button id="sculptSubdivide" title="Quadruple the triangle count">Subdivide</button>
      <button id="sculptUndo" title="Drop the last stroke">Undo stroke</button>
      <button id="sculptAnalyse" title="Process checks measured from the mesh">Check</button>
      <button id="sculptDone">Done</button>
    </div>
    <div class="mm" id="sculptHint">
      drag to sculpt · alt inverts · middle-drag orbits
    </div>
  </div>
  <div id="readout"></div>
  <div id="busy" aria-hidden="true"></div>
  <div id="tools">
    <div id="scaleBar"><div class="bar"></div><span class="label"></span></div>
    <div id="sectionTools">
      <select id="secAxis" title="Section axis" style="width:3.4rem">
        <option value="x">X</option><option value="y">Y</option>
        <option value="z">Z</option>
      </select>
      <input id="secOffset" type="range" style="width:7rem" title="Section offset">
      <button id="secFlip" title="Flip which side is kept">Flip</button>
      <span id="secReadout" class="std"></span>
    </div>
    <div id="toolRow">
      <button id="modeMove" class="on">Move</button>
      <button id="modeRotate">Rotate</button>
      <button id="modeMeasure">Measure</button>
      <button id="modeMate" title="Click two mate connectors (C)">Mate</button>
      <button id="btnFit">Fit</button>
      <button id="btnCablePaths" title="Show draft cable paths at the design pose" aria-pressed="true" hidden>Cables</button>
      <label class="std" title="Camera distance (also mouse wheel)">Zoom
        <input id="zoomSlider" type="range" min="0" max="100" value="40"
               style="width:6.2rem" aria-label="Viewport zoom">
      </label>
      <button id="btnZoomSel">Zoom to part</button>
      <button id="btnGrid" title="Hide the drafting grid (Shift+3)">Grid</button>
      <button id="btnGround" title="Show or hide the ground plane and cast shadow">Ground</button>
    <button id="btnProjection"
        title="Perspective / orthographic projection (O)">Persp</button>
      <button id="btnRenderStyle"
        title="Drafting edges / realistic shading (V)">Drafting</button>
      <button id="btnIsolate" title="Isolate selection (I)">Isolate</button>
      <button id="btnHide" title="Hide selection (H)">Hide</button>
      <button id="btnShot">Snapshot</button>
      <button id="btnSection" title="Cut the model with a plane (S)">Section</button>
      <button id="btnTerrain"
        title="Put the machine in a generated test environment (T)">Terrain</button>
      <button id="btnTerrainRemove"
        title="Remove generated test environment from the document">Remove</button>
    </div>
    <!-- Generated test environment. Hidden until asked for: most of the time
         the subject is the machine, and ground that cannot be turned off is
         ground in the way. -->
    <div id="terrainRow" hidden>
      <select id="terrainKind" title="Which world to generate"></select>
      <label class="std">seed
        <input id="terrainSeed" type="number" min="0" max="9999" step="1"
               value="1" style="width:4.2rem">
      </label>
      <label class="std">difficulty
        <input id="terrainDifficulty" type="range" min="0" max="100" step="1"
               value="50" style="width:6rem">
        <b id="terrainDifficultyValue">0.50</b>
      </label>
      <button id="btnTerrainReroll" title="Advance the seed">Reroll</button>
      <button id="btnTerrainClear" title="Back to the default plane">Remove</button>
      <span id="terrainReadout" class="std"></span>
    </div>
  </div>
  <dialog id="picker">
    <div class="picker-bar">
      <strong id="pickerTitle">Open</strong>
      <div class="spacer"></div>
      <button type="button" id="pickerClose">Close</button>
    </div>
    <div id="pickerList"></div>
  </dialog>
  <dialog id="settingsDialog" aria-label="Appearance settings">
    <div class="picker-bar">
      <strong>Appearance</strong>
      <div class="spacer"></div>
      <button type="button" id="settingsClose">Close</button>
    </div>
    <div class="settings-body">
      <p class="settings-hint">Stored in this browser only. Does not change verifier
        evidence or engineering defaults.</p>
      <div class="settings-row">
        <span class="field-label">Text size</span>
        <div class="settings-seg" data-setting="scale" role="group" aria-label="Text size">
          <button type="button" data-value="0.92">Small</button>
          <button type="button" data-value="1">Default</button>
          <button type="button" data-value="1.15">Large</button>
          <button type="button" data-value="1.3">XL</button>
        </div>
      </div>
      <div class="settings-row">
        <span class="field-label">UI font</span>
        <div class="settings-seg" data-setting="font" role="group" aria-label="UI font">
          <button type="button" data-value="plex">IBM Plex</button>
          <button type="button" data-value="syne">Syne</button>
          <button type="button" data-value="system">System</button>
        </div>
      </div>
      <div class="settings-row">
        <span class="field-label">Theme</span>
        <div class="settings-seg" data-setting="theme" role="group" aria-label="Theme">
          <button type="button" data-value="quiet">Quiet</button>
          <button type="button" data-value="soft">Soft</button>
          <button type="button" data-value="contrast">Contrast</button>
        </div>
      </div>
      <div class="settings-row">
        <span class="field-label">Selection accent</span>
        <div class="settings-seg" data-setting="accent" role="group" aria-label="Accent">
          <button type="button" data-value="blue">Blue</button>
          <button type="button" data-value="steel">Steel</button>
          <button type="button" data-value="amber">Amber</button>
          <button type="button" data-value="teal">Teal</button>
        </div>
      </div>
      <div class="settings-actions">
        <button type="button" id="settingsReset">Reset</button>
        <button type="button" class="primary" id="settingsDone">Done</button>
      </div>
    </div>
  </dialog>
  <dialog id="publishPackageModal" aria-label="Publish whole-device package">
    <div class="picker-bar">
      <strong>Publish Whole-Device Package (.fdev.zip)</strong>
      <div class="spacer"></div>
      <button type="button" id="pubClose">Close</button>
    </div>
    <div class="settings-body" style="display:grid;gap:.55rem;">
      <p class="settings-hint">Private by default: saved locally in this Studio session as a signed-hash <code>.fdev.zip</code> archive and OKH manifest. Nothing is uploaded remotely.</p>
      <label class="field-label">Device Title <input id="pubTitle" type="text" style="width:100%"></label>
      <div style="display:grid;grid-template-columns:2fr 1fr;gap:.5rem;">
        <label class="field-label">Package ID <input id="pubPkgId" type="text" placeholder="auto from design" style="width:100%"></label>
        <label class="field-label">Version <input id="pubVersion" type="text" value="0.1.0" style="width:100%"></label>
      </div>
      <label class="field-label">Author Name <input id="pubAuthor" type="text" placeholder="missing" style="width:100%"></label>
      <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:.5rem;">
        <label class="field-label">Hardware License (SPDX)
          <select id="pubLicHw" style="width:100%">
            <option value="LicenseRef-Franklin-Private" selected>Private (default)</option>
            <option value="CERN-OHL-S-2.0">CERN-OHL-S-2.0</option>
            <option value="CERN-OHL-P-2.0">CERN-OHL-P-2.0</option>
            <option value="CERN-OHL-W-2.0">CERN-OHL-W-2.0</option>
            <option value="CC-BY-SA-4.0">CC-BY-SA-4.0</option>
          </select>
        </label>
        <label class="field-label">Software License (SPDX)
          <select id="pubLicSw" style="width:100%">
            <option value="LicenseRef-Franklin-Private" selected>Private (default)</option>
            <option value="Apache-2.0">Apache-2.0</option>
            <option value="MIT">MIT</option>
            <option value="GPL-3.0-only">GPL-3.0-only</option>
          </select>
        </label>
        <label class="field-label">Docs License (SPDX)
          <select id="pubLicDocs" style="width:100%">
            <option value="LicenseRef-Franklin-Private" selected>Private (default)</option>
            <option value="CC-BY-SA-4.0">CC-BY-SA-4.0</option>
            <option value="CC-BY-4.0">CC-BY-4.0</option>
            <option value="CC0-1.0">CC0-1.0</option>
          </select>
        </label>
      </div>
      <label class="field-label">Description <input id="pubDescription" type="text" style="width:100%"></label>
      <label class="field-label">Changelog Note <input id="pubNote" type="text" value="Local package export from Studio" style="width:100%"></label>
      <div class="settings-actions">
        <button type="button" id="pubCancel">Cancel</button>
        <button type="button" class="primary" id="pubSubmit">Publish locally &amp; Open Page</button>
      </div>
    </div>
  </dialog>
  <div id="playbar" hidden>
    <button id="btnStepBack" title="Previous frame">&#9664;&#9664;</button>
    <button id="btnPlay" title="Play / pause">&#9654;</button>
    <button id="btnStepFwd" title="Next frame">&#9654;&#9654;</button>
    <input id="scrub" type="range" min="0" max="0" step="1" value="0">
    <button id="btnLoop" title="Loop playback">&#8635;</button>
    <span id="playTime">0.00 s</span>
    <span id="playContacts"></span>
    <span id="playInfo"></span>
    <button id="btnCloseSim" title="Close simulation">&times;</button>
  </div>
  <p id="hint">drag gizmo axis to move &middot; drag empty space to orbit<br>
    wheel zoom &middot; click select &middot; Shift = fine &middot; Del remove</p>
  <div id="toast"></div>
  <div id="sketcher" hidden>
    <div class="sk-panel">
      <div class="sk-bar">
        <strong>Constrained sketcher</strong>
        <span class="std">points · lines · H/V/distance · solve</span>
        <div class="spacer"></div>
        <button id="skClose">Close</button>
      </div>
      <div class="sk-body">
        <canvas id="skCanvas" width="640" height="420"></canvas>
        <div class="sk-tools">
          <button id="skToolPoint" class="on">Point</button>
          <button id="skToolLine">Line</button>
          <button id="skHoriz">Horizontal</button>
          <button id="skVert">Vertical</button>
          <button id="skDist">Distance</button>
          <button id="skSolve" class="primary">Solve</button>
          <button id="skBuild">Build pad</button>
          <p id="skHint" class="std">Click to place points. Select two points
            then Distance. Select a line then H/V.</p>
          <pre id="skReport" class="std"></pre>
        </div>
      </div>
    </div>
  </div>
  <div id="aerialLab" hidden>
    <div class="aerial-panel" role="dialog" aria-modal="true"
         aria-labelledby="aerialTitle">
      <div class="aerial-bar">
        <strong id="aerialTitle">Aerial physical-program lab</strong>
        <span class="pill pass">grounded catalogue</span>
        <span class="pill fail">provisional fidelity</span>
        <div class="spacer"></div>
        <button id="airClose" type="button">Close</button>
      </div>
      <div class="aerial-body">
        <div class="aerial-form">
          <h2>Physical objective</h2>
          <div class="params" style="display:grid">
            <label>Payload (kg)<input id="airPayload" type="number"
              value="0.5" min="0" step="0.1"></label>
            <label>Endurance (min)<input id="airEndurance" type="number"
              value="10" min="0.1" step="1"></label>
            <label>Wind (m/s)<input id="airWind" type="number"
              value="8" min="0" step="1"></label>
            <label>Max rotor span (m)<input id="airMaxSpan" type="number"
              min="0.01" step="0.01" placeholder="Optional"></label>
            <label>Rotors<select id="airRotors">
              <option value="4" selected>4</option>
              <option value="6">6</option><option value="8">8</option>
            </select></label>
            <label>Min thrust/weight<input id="airTwr" type="number"
              value="2" min="1.01" step="0.1"></label>
            <label>Altitude (m)<input id="airAltitude" type="number"
              value="2" min="0.1" step="0.5"></label>
          </div>
          <h2>Test scenario</h2>
          <div class="params" style="display:grid">
            <label>Duration (s)<input id="airDuration" type="number"
              value="12" min="0.1" max="120" step="1"></label>
            <label>Gust sigma (m/s)<input id="airGust" type="number"
              value="0.8" min="0" step="0.1"></label>
            <label>Random seed<input id="airSeed" type="number"
              value="42" step="1"></label>
            <label>Frame mass (kg)<input id="airFrameMass" type="number"
              placeholder="estimate" min="0.01" step="0.05"></label>
          </div>
          <details>
            <summary>Pin exact component part numbers</summary>
            <div class="params" style="display:grid">
              <label>Battery<input id="airBattery" type="text"
                placeholder="automatic"></label>
              <label>Motor<input id="airMotor" type="text"
                placeholder="automatic"></label>
              <label>ESC<input id="airEsc" type="text"
                placeholder="automatic"></label>
              <label>Propeller<input id="airPropeller" type="text"
                placeholder="automatic"></label>
            </div>
          </details>
          <button id="airRun" class="primary" style="width:100%;margin-top:.8rem">
            Compile &amp; test design
          </button>
          <p class="note">Runs real catalogue enumeration, assembly collision,
            analytical flow, and seeded 6-DoF regression. It is not CFD or an
            airworthiness determination.</p>
        </div>
        <div class="aerial-results" id="airResults">
          <div class="aerial-empty"><div>
            <strong>Prompt-to-tested multirotor</strong><br>
            Enter the target physical outcome, then compile. The selected
            hardware and solved assembly will replace the viewport only after
            every adapter has completed.
          </div></div>
        </div>
      </div>
    </div>
  </div>
  <div id="codesignLab" hidden>
    <div class="aerial-panel" role="dialog" aria-modal="true"
         aria-labelledby="codesignTitle">
      <div class="aerial-bar">
        <strong id="codesignTitle">Integrated physical co-design compiler</strong>
        <span class="pill pass">atomic rebuild</span>
        <span class="pill fail">estimated physics</span>
        <div class="spacer"></div>
        <button id="codesignClose" type="button">Close</button>
      </div>
      <div class="aerial-body" style="grid-template-columns:minmax(320px,42%) minmax(0,1fr)">
        <div class="aerial-form">
          <h2>Physical program</h2>
          <p class="std">Author a general functional morphology or explicit articulated
            graph. The backend contains no body template or hidden component choice.</p>
          <textarea id="codesignSpec" class="codesign-json" spellcheck="false"
                    aria-label="Co-design JSON program"></textarea>
          <div class="row" style="margin-top:.55rem">
            <button id="codesignExample" type="button">Reset example</button>
            <button id="codesignSchema" type="button">Schema</button>
          </div>
          <label class="check std" style="display:flex;gap:.45rem;align-items:center;margin-top:.65rem">
            <input id="codesignFel" type="checkbox" checked>
            Record requirements and compiler verdicts through FEL
          </label>
          <button id="codesignRun" class="primary" style="width:100%;margin-top:.55rem">
            Compile · select · rebuild · verify
          </button>
          <p class="note">Manufacturer data remains grounded; missing tolerances,
            plant calibration, contact validation, and physical tests remain missing.</p>
        </div>
        <div class="aerial-results" id="codesignResults">
          <div class="aerial-empty"><div>
            <strong>One real morphology-to-verdict workflow</strong><br>
            Structure synthesis → load calculation → grounded motor/reducer selection →
            physical joint interposition → installed-mass rebuild → deterministic checks.
          </div></div>
        </div>
      </div>
    </div>
  </div>
</main>

<div class="splitter" id="splitR" role="separator" aria-orientation="vertical"
     aria-label="Resize the properties panel"></div>
<aside class="right" id="inspectorRail">
  <details class="sect" id="sectInspector" open>
    <summary>Properties</summary>
    <div class="body"><div id="inspector"><p class="empty">Nothing selected.</p></div></div>
  </details>
  <details class="sect" id="sectJoints" open>
    <summary>Motion<span class="badge" id="jointCount">0</span></summary>
    <div class="body"><div id="joints"><p class="empty">No joints declared.</p></div></div>
  </details>
  <details class="sect" id="sectReqs">
    <summary>Requirements<span class="badge" id="reqCount">0</span></summary>
    <div class="body"><div id="reqs"><p class="empty">None declared.</p></div></div>
  </details>
  <details class="sect" id="sectAiPreview" open>
    <summary>AI proposal<span class="badge" id="aiPreviewBadge">—</span></summary>
    <div class="body">
      <div id="aiPreviewPanel"><p class="empty">Enter a goal in AI mode to preview
        morphology and capability requirements. Apply is digest-gated.</p></div>
    </div>
  </details>
  <details class="sect" id="sectAerial" open>
    <summary>Aerial program<span class="badge" id="aerialBadge">ready</span></summary>
    <div class="body">
      <button id="btnAerialSide" class="primary" style="width:100%">
        Open Aerial Lab
      </button>
      <div id="aerialQuick" class="std">
        Grounded sizing → solved assembly → wind sweep → seeded 6-DoF test.
      </div>
    </div>
  </details>
  <details class="sect" id="sectCodesign" open>
    <summary>Physical compiler<span class="badge" id="codesignBadge">ready</span></summary>
    <div class="body">
      <button id="btnCodesignSide" class="primary" style="width:100%">
        Open Co-design Compiler
      </button>
      <div id="codesignQuick" class="std">
        Requirements → structure → grounded drives → rebuild → verdicts.
      </div>
    </div>
  </details>
  <details class="sect" id="sectRules" open>
    <summary>Design rules</summary>
    <div class="body"><div id="rules"><p class="empty">Add a part to begin.</p></div></div>
  </details>
  <details class="sect" id="sectFaults" open>
    <summary>Faults<span class="badge" id="faultCount">—</span></summary>
    <div class="body">
      <div class="row" style="gap:.35rem;margin-bottom:.4rem">
        <button id="btnVerify" class="primary">Verify</button>
        <button id="btnProcedure">Build procedure</button>
      </div>
      <div id="faults"><p class="empty">Run Verify to check the design.</p></div>
    </div>
  </details>
</aside>

<div class="splitter row" id="splitB" role="separator" aria-orientation="horizontal"
     aria-label="Resize the workbench"></div>
<div id="workbench">
  <div class="wb-tabs" role="tablist" aria-label="Workbench">
    <button type="button" data-wb="timeline">Timeline</button>
    <button type="button" data-wb="validation">Validation</button>
    <button type="button" data-wb="ai">AI activity</button>
    <button type="button" data-wb="graph">System graph</button>
    <button type="button" data-wb="terminal">Terminal</button>
    <button type="button" data-wb="sim" class="wb-sim-hint">Sim results</button>
  </div>
  <div class="wb-body">
    <div class="wb-pane" id="wbTimeline">
      <p class="empty">Session undo / redo, plus any pending proposal diff.</p>
      <div id="timelineList"></div>
    </div>
    <div class="wb-pane" id="wbValidation" hidden>
      <div class="wb-actions">
        <button type="button" id="btnRefreshValidation">Refresh</button>
        <button type="button" id="btnVerifyWb">Verify</button>
      </div>
      <div id="validationList"><p class="empty">No validation yet.</p></div>
    </div>
    <div class="wb-pane" id="wbAi" hidden>
      <div id="proposalCardHost"></div>
      <div class="wb-actions">
        <button type="button" id="btnRefreshTranscripts">Refresh transcripts</button>
        <button type="button" id="btnPreviewProposal"
          title="Dry-run mutating calls onto a scratch copy">
          Preview
        </button>
        <button type="button" id="btnApplyProposal" disabled>Apply</button>
        <button type="button" id="btnModifyProposal" disabled
          title="Modify lands in a later cut">Modify</button>
        <button type="button" id="btnRejectProposal" disabled>Reject</button>
      </div>
      <p class="std" style="margin:0 0 .45rem">AI changes are reviewable transactions.
        Preview dry-runs mutators when digests match; Apply is one undoable replace.</p>
      <div id="proposalBanner" class="std"></div>
      <div id="transcriptList"><p class="empty">No transcripts loaded.</p></div>
      <div id="transcriptDetail"></div>
    </div>
    <div class="wb-pane" id="wbGraph" hidden>
      <div class="wb-actions">
        <button type="button" id="btnRefreshGraph">Refresh graph</button>
      </div>
      <div id="systemGraph"><p class="empty">No graph yet.</p></div>
    </div>
    <div class="wb-pane" id="wbTerminal" hidden>
      <pre id="logTerminal">Studio ready.</pre>
    </div>
    <div class="wb-pane" id="wbSim" hidden>
      <p class="empty">Run Physics test or a joint drive to populate results.</p>
      <div id="simResults"></div>
    </div>
  </div>
</div>
<footer id="statusbar">
  <span class="stat" id="statReqs">Requirements <b>—</b></span>
  <span class="stat" id="statGeom">Geometry <b>—</b></span>
  <span class="stat" id="statDyn">Dynamics <b>—</b></span>
  <span class="stat" id="statElec">Electrical <b>—</b></span>
  <span class="stat" id="statBuild">Buildability <b>—</b></span>
  <span class="stat" id="statusMode">Design</span>
  <div class="status-spacer"></div>
  <span id="statusHint">⌘K · click a failure to select</span>
</footer>
</div>

<div class="command-backdrop" id="commandBackdrop" hidden>
  <div class="command-menu" role="dialog" aria-modal="true" aria-label="Command menu">
    <div class="command-input">
      <span aria-hidden="true">⌕</span>
      <input id="commandInput" placeholder="Search commands…" autocomplete="off">
      <kbd>ESC</kbd>
    </div>
    <div class="command-results" id="commandResults"></div>
  </div>
</div>

<script>
"use strict";
const $ = (id) => document.getElementById(id);
function esc(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;").replace(/</g, "&lt;")
    .replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

// Metallic/roughness per catalogue material. Aluminium is a rough mill finish,
// bearing races are polished, printed polymer is matte. This is what stops
// every part reading as the same grey plastic.
const MATERIALS = __MATERIAL_APPEARANCE__;
const DEFAULT_MATERIAL = [0.0, 0.5, 0];
let scene = null, selected = null, hovered = null, specs = [], busy = false;
let aerialResult = null, codesignResult = null;
let studioMode = "ai";
let studioModePreference = null;
let aiNeedsSignIn = false;
let welcomeDismissed = false;
try {
  welcomeDismissed = sessionStorage.getItem("franklin.studio.welcomeDismissed") === "1";
} catch (e) {}
let workbenchTab = "timeline";
let projectDomain = "assembly";
let graphView = "dependency";
let validationPayload = null;
let transcriptSummaries = [];
let activeTranscript = null;
let activeTranscriptName = null;
let pendingProposal = null;
let ghostScene = null; // { before_ghosts, after_ghosts, roles, full_replace }
let instanceRanges = {};
let edgeInstanceRanges = {};
let baseEdgePositions = null;
let liveEdgePositions = null;
let basePositions = null, baseNormals = null;
let livePositions = null, liveNormals = null;
// A recorded MuJoCo run, and where playback is in it.
let sim = null, playFrame = 0, playing = false, lastPlayTick = 0;
let yaw = -0.9, pitch = 0.42, dist = 0.8, target = [0, 0, 0];
let mode = "move", snap = 0.001;
let measureFrom = null;
let measurePair = null;
// Click-to-mate: first port is the child (moved), second is the parent.
let mateFrom = null;
let hoveredPort = null;
// Viewport clutter control — Onshape Isolate / Fusion Hide muscle memory.
const hidden = new Set();
let isolated = null;
// Key light. Elevation is deliberately moderate: a near-overhead light puts
// every shadow directly under its part where the part itself hides it, and the
// scene reads as though it has no shadows at all.
//
// It was still too high. At the previous 40 degrees a shop-scale machine — long,
// wide and only tens of millimetres tall — threw a shadow about 57 mm from its
// own centreline, which is less than its own half-width, so the shadow landed
// underneath the part and was never visible from any normal viewing angle. The
// shadow map was correct the whole time; there was simply nowhere for it to
// show. 30 degrees roughly doubles the throw and puts it out on the floor.
const LIGHT_DIR = [0.40, -0.58, 0.40];
// Sculpt mode. The mesh lives on the server — every deformation is a POST — so
// this holds only what the viewport needs to aim a brush and draw the result:
// the current triangles for ray-casting, and the stroke being painted.
//
// Nothing here reimplements a brush. The page projects a cursor onto the
// surface and reports where it landed; what that does to the geometry is the
// Python module's answer, which is the only way the drag the user sees and the
// stroke that gets recorded stay the same shape.
//: A sculpt is a printed part, so it takes the printed-polymer appearance
//: rather than inventing one — the same table every other part reads.
const MATERIALS_SCULPT_MATERIAL = "PLA";
const MATERIALS_SCULPT_COLOUR = "#C8722F";
let sculpt = {
  active: false, name: "", brush: "draw", radius_m: 0.006, strength: 0.45,
  symmetry: [false, false, false], invert: false, origin: [0, 0, 0],
  mesh: null,            // {vertices: Float32Array, triangles: Int32Array}
  buffers: null, vertexCount: 0,
  stroke: null,          // samples accumulated during the current drag
  cursor: null,          // world point under the pointer, for the brush ring
  pending: false, queued: false, operations: 0,
};
// Live drag preview, applied in the shader so no server round-trip is needed.
let drag = null;
let preview = { offset: [0,0,0], rot: identity3(), pivot: [0,0,0] };

// ------------------------------------------------------------- maths
function identity3() { return [1,0,0, 0,1,0, 0,0,1]; }
function mul3(a, b) {  // column-major 3x3, a*b
  const out = new Array(9);
  for (let c = 0; c < 3; c++) for (let r = 0; r < 3; r++) {
    out[c*3+r] = a[r]*b[c*3] + a[3+r]*b[c*3+1] + a[6+r]*b[c*3+2];
  }
  return out;
}
function apply3(m, v) {
  return [m[0]*v[0]+m[3]*v[1]+m[6]*v[2],
          m[1]*v[0]+m[4]*v[1]+m[7]*v[2],
          m[2]*v[0]+m[5]*v[1]+m[8]*v[2]];
}
function eulerToMat(rx, ry, rz) {  // R = Rz*Ry*Rx, matching the Python side
  const cx=Math.cos(rx), sx=Math.sin(rx), cy=Math.cos(ry), sy=Math.sin(ry),
        cz=Math.cos(rz), sz=Math.sin(rz);
  // column-major
  return [ cz*cy,            sz*cy,           -sy,
           cz*sy*sx - sz*cx, sz*sy*sx + cz*cx, cy*sx,
           cz*sy*cx + sz*sx, sz*sy*cx - cz*sx, cy*cx ];
}
function matToEuler(m) {  // inverse of eulerToMat
  const r20 = m[2];
  const sy = Math.max(-1, Math.min(1, -r20));
  const ry = Math.asin(sy);
  let rx, rz;
  if (Math.abs(sy) < 1 - 1e-9) {
    rx = Math.atan2(m[5], m[8]);
    rz = Math.atan2(m[1], m[0]);
  } else {
    rx = Math.atan2(-m[7], m[4]); rz = 0;
  }
  return [rx, ry, rz];
}
function axisAngleMat(axis, angle) {
  const [x,y,z] = axis, c = Math.cos(angle), s = Math.sin(angle), t = 1-c;
  return [ t*x*x+c,   t*x*y+s*z, t*x*z-s*y,
           t*x*y-s*z, t*y*y+c,   t*y*z+s*x,
           t*x*z+s*y, t*y*z-s*x, t*z*z+c ];
}
const sub = (a,b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
const add = (a,b) => [a[0]+b[0], a[1]+b[1], a[2]+b[2]];
const scale = (a,s) => [a[0]*s, a[1]*s, a[2]*s];
const dot = (a,b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const cross = (a,b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2],
                        a[0]*b[1]-a[1]*b[0]];
function norm(a) { const l = Math.hypot(...a) || 1; return scale(a, 1/l); }
function snapTo(value, increment) {
  return increment > 0 ? Math.round(value/increment)*increment : value;
}

// ---------------------------------------------------------------- api
async function api(path, body) {
  const options = body === undefined ? {}
    : { method:"POST", headers:{"Content-Type":"application/json"},
        body: JSON.stringify(body) };
  const response = await fetch("/api" + path, options);
  const data = await response.json();
  // Typed Build-from-goal failures are application results, not transport errors.
  if (data && data.ok === false && data.schema === "franklin.prompt_to_fab_ready.v1") {
    return data;
  }
  if (!response.ok || data.error) throw new Error(data.error || "request failed");
  return data;
}
const studioUpdate = $("studioUpdate");
if (["127.0.0.1:8788", "localhost:8788"].includes(location.host)) {
  studioUpdate.hidden = false;
  studioUpdate.addEventListener("click", () => guard(async () => {
    const info = await api("/studio-update", {action: "check"});
    if (!info.available) {
      toast("Studio is up to date.", "ok");
      return;
    }
    if (!window.confirm("An update is available. Save any work before continuing. Apply the update and restart Studio?")) return;
    const result = await api("/studio-update", {action: "apply"});
    if (!result.updated) {
      toast("Studio is up to date.", "ok");
      return;
    }
    toast("Update installed. Waiting for Studio to restart…", "ok");
    await new Promise(resolve => setTimeout(resolve, 950));
    for (let attempt = 0; attempt < 45; attempt++) {
      try {
        const response = await fetch("/studio", {method: "GET", cache: "no-store"});
        if (response.ok) {
          location.reload();
          return;
        }
      } catch (_) { /* Studio is restarting. */ }
      await new Promise(resolve => setTimeout(resolve, 500));
    }
    throw new Error("Studio is taking longer than expected to restart. Reload to reconnect.");
  }));
}

function toast(message, kind) {
  const box = $("toast");
  box.textContent = message;
  box.className = kind === "ok" ? "ok" : "err";
  box.style.display = "block";
  clearTimeout(box._timer);
  box._timer = setTimeout(() => { box.style.display = "none"; }, 4200);
  logTerminal((kind === "ok" ? "ok" : "err") + ": " + message);
}
function logTerminal(line) {
  const el = $("logTerminal");
  if (!el) return;
  const stamp = new Date().toISOString().slice(11, 19);
  el.textContent = (el.textContent + "\n[" + stamp + "] " + line).slice(-8000);
  el.scrollTop = el.scrollHeight;
}
async function guard(fn) {
  if (busy) return;
  busy = true;
  const veil = $("busy");
  if (veil) veil.classList.add("on");
  try { await fn(); }
  catch (e) { toast(e.message || String(e), "err"); }
  finally {
    busy = false;
    if (veil) veil.classList.remove("on");
  }
}

// ---------------------------------------------------------- aerial program
function aerialNumber(id) {
  const value = Number($(id).value);
  if (!Number.isFinite(value)) throw new Error(`${id}: enter a finite number`);
  return value;
}
function aerialOptional(id) {
  const value = $(id).value.trim();
  return value || null;
}
function aerialPayload() {
  const frame = $("airFrameMass").value.trim();
  return {
    payload_kg: aerialNumber("airPayload"),
    endurance_min: aerialNumber("airEndurance"),
    wind_m_s: aerialNumber("airWind"),
    rotor_count: aerialNumber("airRotors"),
    max_rotor_span_m: aerialOptional("airMaxSpan"),
    minimum_thrust_to_weight: aerialNumber("airTwr"),
    target_altitude_m: aerialNumber("airAltitude"),
    flight_duration_s: aerialNumber("airDuration"),
    gust_m_s: aerialNumber("airGust"),
    seed: aerialNumber("airSeed"),
    frame_mass_kg: frame ? Number(frame) : null,
    battery_part_number: aerialOptional("airBattery"),
    motor_part_number: aerialOptional("airMotor"),
    esc_part_number: aerialOptional("airEsc"),
    propeller_part_number: aerialOptional("airPropeller"),
  };
}
function fmt(value, digits=2) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(digits) : "missing";
}
function aerialCheck(label, passed) {
  return `<span class="aerial-check ${passed ? "ok" : "bad"}">` +
    `${passed ? "✓" : "×"} ${esc(label)}</span>`;
}
function aerialLineChart(points, xKey, series, xLabel, yLabel) {
  const rows = (points || []).filter((point) =>
    Number.isFinite(Number(point[xKey])) &&
    series.some((item) => Number.isFinite(Number(point[item.key]))));
  if (!rows.length) return `<p class="empty">No trace points.</p>`;
  const width = 520, height = 150, left = 42, right = 12, top = 20, bottom = 28;
  const xs = rows.map((point) => Number(point[xKey]));
  const ys = rows.flatMap((point) => series
    .map((item) => Number(point[item.key])).filter(Number.isFinite));
  let xmin = Math.min(...xs), xmax = Math.max(...xs);
  let ymin = Math.min(...ys), ymax = Math.max(...ys);
  if (xmin === xmax) { xmin -= 0.5; xmax += 0.5; }
  if (ymin === ymax) { ymin -= 0.5; ymax += 0.5; }
  const ypad = Math.max((ymax-ymin)*0.08, 1e-9);
  ymin = Math.min(0, ymin-ypad); ymax += ypad;
  const px = (value) => left + (Number(value)-xmin)/(xmax-xmin)*(width-left-right);
  const py = (value) => top + (ymax-Number(value))/(ymax-ymin)*(height-top-bottom);
  const grid = Array.from({length: 5}, (_, index) => {
    const ratio = index/4;
    const y = top + ratio*(height-top-bottom);
    const value = ymax-ratio*(ymax-ymin);
    return `<line class="grid" x1="${left}" y1="${y}" x2="${width-right}" y2="${y}"/>` +
      `<text x="${left-5}" y="${y+3}" text-anchor="end">${fmt(value, 1)}</text>`;
  }).join("");
  const paths = series.map((item) => {
    const pointsText = rows
      .filter((point) => Number.isFinite(Number(point[item.key])))
      .map((point) => `${px(point[xKey]).toFixed(2)},${py(point[item.key]).toFixed(2)}`)
      .join(" ");
    return `<polyline class="series" stroke="${item.color}" points="${pointsText}"/>`;
  }).join("");
  const legend = series.map((item, index) =>
    `<line x1="${left+index*110}" y1="10" x2="${left+14+index*110}" y2="10" ` +
    `stroke="${item.color}" stroke-width="2"/>` +
    `<text x="${left+19+index*110}" y="13">${esc(item.label)}</text>`).join("");
  return `<svg class="aerial-chart" viewBox="0 0 ${width} ${height}" ` +
    `role="img" aria-label="${esc(yLabel)} by ${esc(xLabel)}">` +
    `${grid}<line class="axis" x1="${left}" y1="${height-bottom}" ` +
    `x2="${width-right}" y2="${height-bottom}"/>${paths}${legend}` +
    `<text x="${left}" y="${height-7}">${fmt(xmin, 1)}</text>` +
    `<text x="${width-right}" y="${height-7}" text-anchor="end">${fmt(xmax, 1)}</text>` +
    `<text x="${(left+width-right)/2}" y="${height-7}" text-anchor="middle">${esc(xLabel)}</text>` +
    `<text x="4" y="${top+8}">${esc(yLabel)}</text></svg>`;
}
function renderAerialQuick(result) {
  const badge = $("aerialBadge");
  const sizing = result.design.report;
  badge.textContent = result.status;
  $("aerialQuick").innerHTML =
    `<strong>${fmt(sizing.mass.takeoff_mass_kg, 2)} kg · ` +
    `${fmt(sizing.estimated_endurance_s/60, 1)} min · ` +
    `${fmt(sizing.thrust_to_weight, 2)} T/W</strong><br>` +
    `${esc(sizing.selection.motor.manufacturer)} ` +
    `${esc(sizing.selection.motor.part_number)} · ` +
    `${result.status === "pass" ? "all five gates passed" : "review failed gates"}`;
}
function renderAerialResult(result) {
  const sizing = result.design.report;
  const selection = sizing.selection;
  const wind = result.wind_tunnel;
  const flight = result.flight_simulation;
  const metrics = flight.metrics;
  const windRows = (wind.points || [])
    .filter((point) => Number(point.yaw_deg) === 0)
    .sort((a, b) => a.speed_m_s-b.speed_m_s);
  const flightRows = (flight.trace || []).map((frame) => ({
    time_s: frame.time_s,
    altitude_m: frame.position_m[2],
    target_m: frame.target_position_m[2],
  }));
  const maximumDrag = Math.max(0, ...(wind.points || []).map((point) => point.drag_n));
  const findings = [
    ...(sizing.findings || []),
    ...(result.assembly.interference.findings || []),
    ...(wind.findings || []),
    ...(flight.findings || []),
  ];
  const noteworthy = findings.filter((item) => item.status !== "pass");
  const shownFindings = (noteworthy.length ? noteworthy : findings).slice(0, 12);
  const componentRows = [
    ["Battery", selection.battery],
    ["Motor × " + sizing.requirement.rotor_count, selection.motor],
    ["ESC × " + sizing.requirement.rotor_count, selection.esc],
    ["Propeller × " + sizing.requirement.rotor_count, selection.propeller],
  ];
  const components = componentRows.map(([role, component]) =>
    `<dt>${esc(role)}</dt><dd title="${esc(component.component_id)}">` +
    `${esc(component.manufacturer)} · ${esc(component.part_number)}</dd>`).join("");
  const missing = (result.missing_evidence || []).length
    ? result.missing_evidence.map((code) => `<code>${esc(code)}</code>`).join("")
    : `<span class="std">No missing sizing findings.</span>`;
  const findingRows = shownFindings.map((item) =>
    `<div class="aerial-finding">` +
    `<code>${esc(item.status)}</code><div><strong>${esc(item.code)}</strong><br>` +
    `${esc(item.detail)}</div></div>`).join("");
  $("airResults").innerHTML = `
    <div class="aerial-hero">
      <span class="pill ${result.status === "pass" ? "pass" : "fail"}">
        ${esc(result.status.toUpperCase())}
      </span>
      <div><h3>${sizing.requirement.rotor_count}-rotor physical program compiled</h3>
        <p>${esc(result.qualification)} qualification · airworthiness
          ${esc(result.airworthiness_status)} · deterministic seed
          ${flight.scenario.seed}</p></div>
    </div>
    <div class="aerial-kpis">
      <div class="aerial-kpi"><span>Takeoff mass</span>
        <strong>${fmt(sizing.mass.takeoff_mass_kg)} kg</strong></div>
      <div class="aerial-kpi"><span>Endurance</span>
        <strong>${fmt(sizing.estimated_endurance_s/60, 1)} min</strong></div>
      <div class="aerial-kpi"><span>Thrust / weight</span>
        <strong>${fmt(sizing.thrust_to_weight, 2)}</strong></div>
      <div class="aerial-kpi"><span>Catalogue search</span>
        <strong>${result.design.passing_candidates} / ${result.design.evaluated_candidates}</strong></div>
      <div class="aerial-kpi"><span>Maximum drag</span>
        <strong>${fmt(maximumDrag, 2)} N</strong></div>
      <div class="aerial-kpi"><span>Horizontal error</span>
        <strong>${fmt(metrics.final_horizontal_error_m, 3)} m</strong></div>
      <div class="aerial-kpi"><span>Maximum tilt</span>
        <strong>${fmt(metrics.maximum_tilt_deg, 1)}°</strong></div>
      <div class="aerial-kpi"><span>Mean flight power</span>
        <strong>${fmt(metrics.mean_electrical_power_w, 1)} W</strong></div>
    </div>
    <div class="aerial-checks">
      ${aerialCheck("sizing", sizing.passed)}
      ${aerialCheck("typed interfaces", result.assembly.interfaces_passed)}
      ${aerialCheck("interference", result.assembly.interference.passed)}
      ${aerialCheck("analytical wind", wind.passed)}
      ${aerialCheck("seeded 6-DoF", flight.passed)}
    </div>
    <div class="aerial-grid">
      <div class="aerial-card"><h4>Grounded component selection</h4>
        <dl class="aerial-components">${components}</dl></div>
      <div class="aerial-card"><h4>Solved assembly</h4>
        <dl class="aerial-components">
          <dt>Instances / mates</dt><dd>${result.assembly.instance_count} / ${result.assembly.mate_count}</dd>
          <dt>Estimated mass</dt><dd>${fmt(result.assembly.estimated_mass_kg, 3)} kg</dd>
          <dt>Artifact</dt><dd title="${esc(result.assembly.content_sha256)}">${esc(result.assembly.content_sha256.slice(0, 16))}…</dd>
          <dt>Flight trace</dt><dd title="${esc(flight.trace_sha256)}">${esc(flight.trace_sha256.slice(0, 16))}… · ${metrics.simulated_steps} steps</dd>
        </dl></div>
      <div class="aerial-card"><h4>Analytical drag — zero yaw</h4>
        ${aerialLineChart(windRows, "speed_m_s",
          [{key:"drag_n", label:"drag N", color:"#60a5fa"}], "wind m/s", "drag N")}</div>
      <div class="aerial-card"><h4>6-DoF altitude trace</h4>
        ${aerialLineChart(flightRows, "time_s", [
          {key:"altitude_m", label:"actual", color:"#60a5fa"},
          {key:"target_m", label:"target", color:"#e0b35a"},
        ], "time s", "altitude m")}</div>
      <div class="aerial-card"><h4>Evidence still missing</h4>
        <div class="aerial-missing">${missing}</div>
        <p class="note">Missing evidence remains missing; analytical passes do
          not promote it to published or verified evidence.</p></div>
      <div class="aerial-card"><h4>Findings</h4>
        ${(result.build_blockers || []).length ? `<div class="aerial-findings">
          <strong>Build blockers</strong>
          <ul>${result.build_blockers.map(item => `<li>${esc(item.detail)}</li>`).join("")}</ul>
        </div>` : ""}
        <div class="aerial-findings">${findingRows ||
          `<p class="empty">No findings returned.</p>`}</div></div>
    </div>
    <p class="note">Wind result: ${esc(wind.fidelity)}. Flight result:
      ${esc(flight.fidelity)}. Neither adapter includes blade-resolved CFD,
      certification, flight-control hardware selection, or physical testing.</p>`;
  renderAerialQuick(result);
}
function openAerialLab() {
  $("aerialLab").hidden = false;
  if (aerialResult) renderAerialResult(aerialResult);
}
$("btnAerial").addEventListener("click", openAerialLab);
$("btnAerialSide").addEventListener("click", openAerialLab);
$("airClose").addEventListener("click", () => { $("aerialLab").hidden = true; });
$("airRun").addEventListener("click", () => guard(async () => {
  const button = $("airRun");
  const oldText = button.textContent;
  button.disabled = true;
  button.textContent = "Compiling · enumerating · simulating…";
  try {
    const result = await api("/aerial-design", aerialPayload());
    aerialResult = result;
    selected = null;
    await refresh(true);
    if (tabs[activeTab]) {
      tabs[activeTab].name = scene.name;
      saveTabs(); renderTabs();
    }
    renderAerialResult(result);
    if (result.assembly_installed === false) {
      const reason = result.assembly_rejection === "rotor_span" ? "Rotor span exceeds the limit" : "Parts interfere";
      toast(`${reason}. Current design preserved.`, "err");
      return;
    }
    toast(`Aerial program ${result.status}: ${result.assembly.instance_count} solved parts`,
      result.status === "pass" ? "ok" : "err");
  } finally {
    button.disabled = false;
    button.textContent = oldText;
  }
}));

// ------------------------------------------------------ physical co-design
// This is an editable example, not a backend morphology preset. The JSON sent
// here is the same schema an MCP client uses and is stored with its hashes.
const CODESIGN_EXAMPLE = {
  id: "generic_architecture_codesign",
  name: "Generic architecture co-design",
  architecture_intent: {
    id: "generic_architecture",
    name: "Generic architecture",
    description: "Example rooted architecture brief; replace every topology, dimension, load, and requirement.",
    root_transform: {position_m:[0,0,0], rotation_euler_xyz_rad:[0,0,0]},
    free_standing: false,
    root: {
      id:"base", name:"Base member", span_m:[0,0,0.12],
      section:{method:"explicit", section_m:[0.08,0.08], wall_thickness_m:0.004,
        manufacturing:{process:"machined hollow member", tolerance_m:0.0002,
          tolerance_status:"declared", load_rating_force_n:1200,
          load_rating_moment_nm:45, load_rating_status:"declared",
          source:"example design requirement"}}
    },
    chains: [
      {
        id:"driven_chain", name:"Driven chain", parent:"base",
        parent_attachment_m:[0,0,0.12], end_offset_m:[0,0,0.28],
        joints:[{name:"Joint one", kind:"revolute", axis_in_parent:[0,1,0], limits:[-1.2,1.2]}],
        section:{method:"bending_screen", load_force_n:250, wall_thickness_m:0.003,
          manufacturing:{process:"machined hollow member", tolerance_m:0.0002,
          tolerance_status:"declared", load_rating_force_n:800,
          load_rating_moment_nm:30, load_rating_status:"declared",
          source:"example design requirement"}}
      }
    ]
  },
  drive_policy:{default_acceleration_rad_s2:2.0, design_margin:1.5,
    require_grounded_components:true},
  maximum_iterations:3,
  require_packaging_pass:true,
  random_seed:31,
  note:"General example only; no product morphology is implied."
};
function resetCodesignExample() {
  $("codesignSpec").value = JSON.stringify(CODESIGN_EXAMPLE, null, 2);
}
function codesignCheck(label, passed) { return aerialCheck(label, Boolean(passed)); }
function renderCodesignResult(result) {
  const fel = result.fel || null;
  const dynamics = result.dynamics || null;
  const tendon = result.end_effector || null;
  const selections = result.final_selection || [];
  const iterations = result.iterations || [];
  const causes = result.causes || [];
  const recovery = result.recovery_options || [];
  const selectedRows = selections.length ? selections.map((item) => `
    <div class="aerial-finding"><code>${esc(item.logical_joint)}</code><div>
      <strong>${esc(item.motor_manufacturer || item.motor_frame)} ·
      ${esc(item.motor_part_number || "estimated motor")}</strong><br>
      ${esc(item.reducer_manufacturer || item.reducer_size)} ·
      ${esc(item.reducer_part_number || item.reducer_size)} · ${item.ratio}:1 ·
      ${fmt(item.required_peak_torque_nm, 2)} / ${fmt(item.available_peak_torque_nm, 2)} N·m
    </div></div>`).join("") : `<p class="empty">No per-joint modules selected.</p>`;
  const iterationRows = iterations.map((item) => `
    <div class="aerial-finding"><code>#${item.index + 1}</code><div>
      <strong>${esc(item.detail || "iteration")}</strong><br>
      selected ${item.selected_joint_count} · refused ${item.refused_joint_count} ·
      mass ${fmt(item.installed_mass_kg, 3)} kg · packaging
      ${item.packaging_passed ? "pass" : "fail"}
    </div></div>`).join("");
  const issueRows = causes.length ? causes.map((cause, index) => `
    <div class="aerial-finding"><code>block</code><div><strong>${esc(cause)}</strong><br>
      ${esc(recovery[index] || "Inspect the stored verifier evidence.")}</div></div>`).join("")
    : `<p class="empty">No blocking verifier causes.</p>`;
  $("codesignResults").innerHTML = `
    <div class="aerial-hero">
      <span class="pill ${result.passed ? "pass" : "fail"}">
        ${result.passed ? "PASS" : "INCOMPLETE"}
      </span>
      <div><h3>${esc(result.assembly_id || "Physical program")} compiled</h3>
        <p>${esc(result.fidelity)} · seed ${result.random_seed} · physical validation false</p>
      </div>
    </div>
    <div class="aerial-kpis">
      <div class="aerial-kpi"><span>Iterations</span><strong>${iterations.length}</strong></div>
      <div class="aerial-kpi"><span>Drive modules</span><strong>${selections.length}</strong></div>
      <div class="aerial-kpi"><span>Requirements</span>
        <strong>${result.requirements?.passed ? "pass" : "fail"}</strong></div>
      <div class="aerial-kpi"><span>Structural</span>
        <strong>${result.structural?.passed ? "pass" : "fail"}</strong></div>
      <div class="aerial-kpi"><span>Dynamics</span>
        <strong>${!dynamics?.requested ? "not requested" : dynamics.evaluated ?
          (dynamics.passed ? "pass" : "fail") : "not run"}</strong></div>
    </div>
    <div class="aerial-checks">
      ${codesignCheck("converged rebuild", result.converged)}
      ${codesignCheck("requirements", result.requirements?.passed)}
      ${codesignCheck("joint packaging", result.packaging?.passed)}
      ${codesignCheck("structural evidence", result.structural?.passed)}
      ${codesignCheck("tendon / tactile", !tendon || tendon.ok)}
      ${tendon ? codesignCheck("tendon mechanics", tendon.tendon_mechanics_passed) : ""}
      ${dynamics?.requested ? codesignCheck("requested dynamics", dynamics.passed) : ""}
      ${fel ? codesignCheck("FEL evidence coverage", fel.releasable) : ""}
    </div>
    <div class="aerial-grid">
      <div class="aerial-card"><h4>Grounded selections</h4>${selectedRows}</div>
      <div class="aerial-card"><h4>Coupled rebuild trace</h4>${iterationRows}</div>
      <div class="aerial-card"><h4>Blocking evidence</h4>${issueRows}</div>
      <div class="aerial-card"><h4>Artifact identity</h4>
        <dl class="aerial-components">
          <dt>Specification</dt><dd title="${esc(result.specification_sha256)}">
            ${esc((result.specification_sha256 || "").slice(0,16))}…</dd>
          <dt>Output design</dt><dd title="${esc(result.output_design_sha256)}">
            ${esc((result.output_design_sha256 || "").slice(0,16))}…</dd>
          <dt>Report</dt><dd title="${esc(result.artifact_sha256)}">
            ${esc((result.artifact_sha256 || "").slice(0,16))}…</dd>
          ${fel ? `<dt>FEL coverage</dt><dd>${esc(fel.verdict || "unresolved")}</dd>
          <dt>FEL release</dt><dd>${fel.releasable ? "not blocked" : "not established"}</dd>` : ""}
        </dl>
        <p class="note">The viewport was replaced only after the full source program
          compiled. A failed schema, mount, or tendon route leaves the prior design intact.</p>
      </div>
    </div>`;
  $("codesignBadge").textContent = result.passed ? "pass" : "incomplete";
  $("codesignQuick").innerHTML = `<strong>${selections.length} modules · ` +
    `${iterations.length} rebuilds · ${result.converged ? "converged" : "not converged"}</strong><br>` +
    `${result.passed ? "All requested software-verifiable gates passed." : `${causes.length} blockers remain.`}`;
}
function openCodesignLab() {
  $("codesignLab").hidden = false;
  if (!$("codesignSpec").value.trim()) resetCodesignExample();
  if (codesignResult) renderCodesignResult(codesignResult);
}
$("btnCodesign").addEventListener("click", openCodesignLab);
$("btnCodesignSide").addEventListener("click", openCodesignLab);
$("btnConnections").addEventListener("click", () => { window.open("/connections", "_blank"); });
$("codesignClose").addEventListener("click", () => { $("codesignLab").hidden = true; });
$("codesignExample").addEventListener("click", resetCodesignExample);
$("codesignSchema").addEventListener("click", () => guard(async () => {
  const result = await api(
    $("codesignFel").checked ? "/fel/codesign/schema" : "/codesign/schema"
  );
  const schema = result.schema || result.fel_schema;
  $("codesignResults").innerHTML = `<div class="aerial-card"><h4>Co-design JSON Schema</h4>` +
    `<pre style="white-space:pre-wrap;max-height:620px;overflow:auto">` +
    `${esc(JSON.stringify(schema, null, 2))}</pre></div>`;
}));
$("codesignRun").addEventListener("click", () => guard(async () => {
  let specification;
  try { specification = JSON.parse($("codesignSpec").value); }
  catch (error) { throw new Error(`Physical program JSON: ${error.message}`); }
  const button = $("codesignRun");
  const oldText = button.textContent;
  button.disabled = true;
  button.textContent = "Synthesizing · selecting · rebuilding · verifying…";
  try {
    const throughFel = $("codesignFel").checked;
    const result = throughFel ? await api("/fel/codesign", {
      fel_design: {
        name: `${specification.name || specification.id || "physical"}_fel`,
        compiler_programs: [{
          identifier: specification.id || "physical_program",
          compiler: "franklin.codesign.v1",
          specification,
          note: "Studio-authored compiler request; FEL retains the evidence ledger."
        }]
      },
      program_id: specification.id || "physical_program"
    }) : await api("/codesign", {specification});
    codesignResult = throughFel ? {
      ...result.codesign,
      fel: {releasable: result.fel_releasable, verdict: result.coverage?.verdict || ""}
    } : result;
    selected = null;
    await refresh(true);
    renderCodesignResult(codesignResult);
    toast(`Physical compiler: ${codesignResult.converged ? "converged" : "incomplete"}, ` +
      `${(codesignResult.final_selection || []).length} grounded joint modules`,
      codesignResult.passed ? "ok" : "err");
  } finally {
    button.disabled = false;
    button.textContent = oldText;
  }
}));

// ------------------------------------------------------------- palette
function paramInputs(spec) {
  return spec.parameters.map((p) => {
    const id = `p_${spec.builder}_${p.name}`;
    if (p.kind === "choice") {
      const options = p.choices
        .map((c) => `<option ${c===p.default?"selected":""}>${c}</option>`).join("");
      return `<label>${p.name}<select id="${id}">${options}</select></label>`;
    }
    if (p.kind === "boolean") {
      return `<label>${p.name}<input id="${id}" type="checkbox"
        ${p.default ? "checked" : ""}></label>`;
    }
    const step = p.name === "teeth" ? 1 : 0.0001;
    return `<label>${p.name}<input id="${id}" type="number" value="${p.default}"
      step="${step}" min="${p.minimum ?? 0}"></label>`;
  }).join("");
}
function renderPalette() {
  // 50+ builders is past the point where scrolling finds anything.
  const needle = ($("paletteSearch")?.value || "").trim().toLowerCase();
  const shown = needle
    ? specs.filter((s) => `${s.builder} ${s.label} ${s.standard} ${s.category}`
        .toLowerCase().includes(needle))
    : specs;
  $("paletteCount").textContent = needle
    ? `${shown.length} of ${specs.length} parts`
    : `${specs.length} parts`;
  const groups = {};
  shown.forEach((s) => (groups[s.category] ??= []).push(s));
  const order = ["structure","fastener","bearing","linear_motion","transmission",
                 "actuation","panel","hardware","printed","imported","custom"];
  const cats = order.filter((c) => groups[c])
    .concat(Object.keys(groups).filter((c) => !order.includes(c)).sort());
  $("palette").innerHTML = cats.map((cat) => `
    <details class="cat-group" ${needle ? "open" : "open"}>
      <summary class="cat">${cat.replace(/_/g," ")}
        <span class="badge">${groups[cat].length}</span></summary>
      ${groups[cat].map((s) => {
      const env = (s.envelope_mm || []).map((v) => v.toFixed(1)).join(" × ");
      const mass = s.mass_kg_estimated != null
        ? (s.mass_kg_estimated < 0.01
            ? `${(s.mass_kg_estimated * 1000).toFixed(1)} g`
            : `${s.mass_kg_estimated.toFixed(3)} kg`)
        : "";
      const meta = [env ? `${env} mm` : "", mass].filter(Boolean).join(" · ");
      const thumb = s.thumb_url
        ? `<img class="thumb" src="${s.thumb_url}" alt="" loading="lazy" width="44" height="44">`
        : `<div class="thumb missing" aria-hidden="true">part</div>`;
      return `
      <div class="palette-item" data-b="${s.builder}">
        ${thumb}
        <div class="name">${s.label}</div>
        <div class="std">${s.standard}</div>
        ${meta ? `<div class="std">${meta}</div>` : ""}
        <div class="params" id="params_${s.builder}" style="display:none">
          ${paramInputs(s)}
          <button class="primary" data-add="${s.builder}">Place part</button>
        </div>
      </div>`;
    }).join("")}
    </details>`).join("");

  $("palette").querySelectorAll(".palette-item").forEach((el) => {
    el.addEventListener("click", (event) => {
      if (event.target.dataset.add) return;
      const box = el.querySelector(".params");
      const open = box.style.display === "grid";
      $("palette").querySelectorAll(".params")
        .forEach((b) => (b.style.display = "none"));
      box.style.display = open ? "none" : "grid";
    });
  });
  $("palette").querySelectorAll("[data-add]").forEach((button) => {
    button.addEventListener("click", (event) => {
      event.stopPropagation(); addPart(button.dataset.add);
    });
  });
}
function renderLibrary(entries) {
  const box = $("library");
  if (!box) return;
  if (!entries || !entries.length) {
    box.innerHTML = `<p class="empty">No library compounds packaged. Run
      <code>pa generate-thumbs</code>.</p>`;
    return;
  }
  box.innerHTML = entries.map((item) => {
    const thumb = item.thumb_url
      ? `<img src="${item.thumb_url}" alt="" loading="lazy" width="72" height="72">`
      : `<div class="thumb missing" style="width:72px;height:72px">mech</div>`;
    const disabled = item.available ? "" : "disabled";
    return `<div class="library-card" data-lib="${item.id}">
      ${thumb}
      <div>
        <div class="name">${item.name}</div>
        <div class="std">${item.description || ""}</div>
        <button class="primary" data-open-lib="${item.id}" ${disabled}>Open</button>
      </div>
    </div>`;
  }).join("");
  box.querySelectorAll("[data-open-lib]").forEach((button) => {
    button.addEventListener("click", () => guard(async () => {
      const r = await api("/open-library", {id: button.dataset.openLib});
      selected = null;
      if (r.name) $("designName").value = r.name;
      await refresh(true);
      toast(`Opened ${r.name || button.dataset.openLib}`, "ok");
    }));
  });
}
function setAsideTab(which) {
  const parts = which === "parts";
  $("tabParts").classList.toggle("on", parts);
  $("tabLibrary").classList.toggle("on", !parts);
  $("tabParts").setAttribute("aria-selected", parts ? "true" : "false");
  $("tabLibrary").setAttribute("aria-selected", parts ? "false" : "true");
  $("partsPane").classList.toggle("off", !parts);
  $("libraryPane").classList.toggle("on", !parts);
}
function addPart(builder) {
  const spec = specs.find((s) => s.builder === builder);
  const parameters = {};
  spec.parameters.forEach((p) => {
    const el = $(`p_${builder}_${p.name}`);
    if (!el) return;
    if (p.kind === "choice") parameters[p.name] = el.value;
    else if (p.kind === "boolean") parameters[p.name] = el.checked;
    else parameters[p.name] = Number(el.value);
  });
  const x = scene && !scene.empty ? scene.bounds_m.maximum[0] + 0.06 : 0;
  guard(async () => {
    const r = await api("/add", {builder, parameters, position_m:[x,0,0]});
    await refresh(); select(r.instance_id);
  });
}

// -------------------------------------------------------------- render
const canvas = $("view");
const gl = canvas.getContext("webgl",
  {antialias:true, depth:true, stencil:true});
let solidProgram, lineProgram, curveProgram, curveDepthProgram;
let solidBuffers, lineBuffers, featureEdgeBuffers, curveGridBuffer;
let vertexCount = 0;
let featureEdgeCount = 0;
let curveVertexCount = 0;
let curveInstances = [];
// The procedural surface path is retained for controlled rollout, but the
// default is the cached loft BREP: it is visually authoritative and browser
// independent. Enable with ?curves=1 only when the GPU shader path is known to
// render correctly on the target browser.
let curveRendering = new URLSearchParams(location.search).get("curves") === "1";
let depthProgram, skyProgram, ssaoProgram, blurProgram, compositeProgram;
let blitProgram;
let groundProgram, groundBuffer;
let quadBuffer, sceneTarget, aoTarget, aoBlurTarget, shadowTarget, blankTexture;
let accumTarget = null;
let caps = {depthTexture:false, derivatives:false};

// Progressive refinement. The assembly is ~20k triangles and does not move
// between edits, so once the camera stops there is nothing to spend the GPU on.
// Re-rendering with a sub-pixel jitter and keeping a running mean converges the
// image the way an offline render settles: SUPERSAMPLE alone gives 2x2 fixed
// samples, this gives ACCUM_SAMPLES more on top, at zero cost to interaction
// because it only ever runs after the last input.
//: Raised now that each sample costs a quarter of what it did. Sixteen jittered
//: samples resolve edges better than the 2x2 grid they replaced, and they are
//: spent only while the camera is still.
const ACCUM_SAMPLES = 16;

//: True while the camera or a drag is moving. Drives the interactive tier: no
//: occlusion pass, no procedural surface detail, fewer shadow taps. None of
//: that survives a frame the user is throwing away by continuing to move, and
//: all of it comes back the moment they stop.
let interacting = false;
let interactionTimer = null;
function beginInteraction() {
  interacting = true;
  if (interactionTimer !== null) clearTimeout(interactionTimer);
  // Settle before spending on the expensive path, or a slow drag flickers
  // between tiers as the pointer pauses.
  interactionTimer = setTimeout(() => {
    interacting = false;
    interactionTimer = null;
    draw();
  }, 90);
}
let accumSample = 0;
let accumFrame = null;
// Halton (2,3), the standard low-discrepancy jitter: successive samples fall in
// the gaps the previous ones left instead of clumping the way random offsets do
// at these very low sample counts.
function halton(index, base) {
  let result = 0, f = 1, i = index;
  while (i > 0) { f /= base; result += f * (i % base); i = Math.floor(i / base); }
  return result;
}

// Supersampling factor for the offscreen scene pass. Mechanical parts are full
// of thin edges — a 12 mm rail lip, a screw socket — and MSAA alone leaves them
// crawling. Rendering at 2x and box-filtering down is the cheap fix that works.
//: Spatial supersampling is off. It cost 4x the fill *on every frame* to buy
//: antialiasing that the temporal accumulator below already produces for free
//: once the camera stops — and paying it during a drag, when the result is
//: thrown away a frame later, is the worst possible trade. A 2560x1600 panel
//: was shading 5.7 Mpix of a shader carrying 4-octave noise and 25 shadow taps
//: before anything else ran.
//:
//: The strategy is now: cheap while moving, converge when still. Quality is a
//: function of how long you look at something, which is how a CAD viewport is
//: actually used — seconds of orbiting, then minutes of staring.
const SUPERSAMPLE = 1;
const SHADOW_SIZE = 2048;

// Shared preamble: the drag preview has to displace vertices identically in
// the lit pass and the shadow pass, or a part being dragged casts its shadow
// from where it used to be.
const DRAG_GLSL = `
uniform mat3 uDragRot; uniform vec3 uDragOffset, uDragPivot;
vec3 dragged(vec3 p, float sel) {
  return sel > 0.5 ? uDragPivot + uDragRot*(p - uDragPivot) + uDragOffset : p;
}`;

// Shared soft-shadow lookup, used by both the parts and the floor so a leg and
// the ground under it agree about where the shadow is.
//
// The penumbra widens with the distance between the blocker and the receiver,
// which is what makes a shadow look attached: sharp where a foot meets the
// floor, soft a metre away. A fixed-radius blur gives the same edge everywhere
// and reads as a decal.
const SHADOW_GLSL = `
uniform sampler2D uShadowMap;
uniform float uShadowTexel, uHasShadow, uDepthRange, uTexelWorld;
const float LIGHT_ANGULAR_SIZE = 0.035;

float softShadow(vec3 coord, float bias) {
  if (uHasShadow < 0.5) return 1.0;
  if (coord.x < 0.0 || coord.x > 1.0 || coord.y < 0.0 || coord.y > 1.0
      || coord.z > 1.0) return 1.0;

  // Blocker search: how far in front of this fragment is whatever shadows it?
  float blockerSum = 0.0, blockerCount = 0.0;
  for (int i = 0; i < 9; i++) {
    vec2 o = vec2(float(i - (i/3)*3) - 1.0, float(i/3) - 1.0)*2.0*uShadowTexel;
    float d = texture2D(uShadowMap, coord.xy + o).r;
    if (d < coord.z - bias) { blockerSum += d; blockerCount += 1.0; }
  }
  if (blockerCount < 0.5) return 1.0;

  float gap = (coord.z - blockerSum/blockerCount)*uDepthRange;
  float radius = clamp(gap*LIGHT_ANGULAR_SIZE/max(uTexelWorld, 1e-9),
                       1.0, 9.0)*uShadowTexel;

  float lit = 0.0;
  for (int y = -2; y <= 1; y++) {
    for (int x = -2; x <= 1; x++) {
      vec2 o = (vec2(float(x), float(y)) + 0.5)*radius*0.9;
      lit += step(coord.z - bias, texture2D(uShadowMap, coord.xy + o).r);
    }
  }
  return lit/16.0;
}`;

const SOLID_VS = `attribute vec3 aPos, aNormal, aColor; attribute float aSel, aHover;
attribute vec3 aMR;
uniform mat4 uProj, uView, uLightMatrix;
uniform vec3 uModelMin;
${DRAG_GLSL}
varying vec3 vNormal, vColor, vWorld, vLocal; varying float vSel, vHover;
varying vec3 vMR; varying vec4 vShadowCoord; varying vec3 vViewPos;
void main(){
  vLocal = aPos - uModelMin;
  vec3 p = dragged(aPos, aSel);
  vec3 n = aSel > 0.5 ? uDragRot*aNormal : aNormal;
  vWorld = p; vNormal = n; vColor = aColor; vSel = aSel; vHover = aHover; vMR = aMR;
  vShadowCoord = uLightMatrix*vec4(p, 1.0);
  vec4 viewPos = uView*vec4(p,1.0);
  vViewPos = viewPos.xyz;
   gl_Position = uProj*viewPos; }`;

// Procedural loft surface. Rasterization still uses triangles internally, but
// the viewport no longer receives or expands a dense BREP for curve-authored
// parts. A compact section recipe is evaluated on a fixed parametric grid in
// the vertex shader; normals come from neighbouring surface samples.
const CURVE_GEOMETRY_GLSL = `
uniform vec4 uS0, uS1, uS2, uS3, uS4, uS5, uS6, uS7;
uniform vec4 uE0, uE1, uE2, uE3, uE4, uE5, uE6, uE7;
uniform float uCurveCount, uStationMin, uStationSpan, uCurveAxis;
void curvePair(float u, out vec4 a, out vec4 b, out vec4 ea, out vec4 eb) {
  a=uS0; b=uS1; ea=uE0; eb=uE1;
  if (uCurveCount < 2.0 || u <= uS1.x) { a=uS0; b=uS1; ea=uE0; eb=uE1; }
  else if (uCurveCount < 3.0 || u <= uS2.x) { a=uS1; b=uS2; ea=uE1; eb=uE2; }
  else if (uCurveCount < 4.0 || u <= uS3.x) { a=uS2; b=uS3; ea=uE2; eb=uE3; }
  else if (uCurveCount < 5.0 || u <= uS4.x) { a=uS3; b=uS4; ea=uE3; eb=uE4; }
  else if (uCurveCount < 6.0 || u <= uS5.x) { a=uS4; b=uS5; ea=uE4; eb=uE5; }
  else if (uCurveCount < 7.0 || u <= uS6.x) { a=uS5; b=uS6; ea=uE5; eb=uE6; }
  else { a=uS6; b=uS7; ea=uE6; eb=uE7; }
}
vec3 curvePoint(float u, float v) {
  vec4 a, b, ea, eb;
  curvePair(clamp(u, 0.0, 1.0), a, b, ea, eb);
  float span = max(b.x-a.x, 1e-5);
  float t = clamp((u-a.x)/span, 0.0, 1.0);
  float station = uStationMin + mix(a.x, b.x, t)*uStationSpan;
  float width = mix(a.y, b.y, t);
  float height = mix(a.z, b.z, t);
  float rise = mix(a.w, b.w, t);
  float sweep = mix(ea.x, eb.x, t);
  float twist = radians(mix(ea.y, eb.y, t));
  float angle = v*6.28318530718;
  vec2 cross = vec2(cos(angle)*width*0.5, sin(angle)*height*0.5);
  float c = cos(twist), s = sin(twist);
  cross = vec2(cross.x*c-cross.y*s, cross.x*s+cross.y*c);
  if (uCurveAxis < 0.5) return vec3(station, cross.x+sweep, cross.y+rise);
  if (uCurveAxis < 1.5) return vec3(cross.x+sweep, station, cross.y+rise);
  return vec3(cross.x+sweep, cross.y+rise, station);
}`;
const CURVE_VS = `attribute vec2 aUV;
uniform mat4 uProj, uView, uLightMatrix, uWorld;
uniform vec3 uModelMin, uCurveColor, uCurveMR;
uniform float uCurveSelected, uCurveHovered;
${DRAG_GLSL}
${CURVE_GEOMETRY_GLSL}
varying vec3 vNormal, vColor, vWorld, vLocal; varying float vSel, vHover;
varying vec3 vMR; varying vec4 vShadowCoord; varying vec3 vViewPos;
void main(){
  vec3 local = curvePoint(aUV.x, aUV.y);
  float du = 1.0/256.0, dv = 1.0/128.0;
  vec3 pu = curvePoint(min(1.0, aUV.x+du), aUV.y);
  vec3 pv = curvePoint(aUV.x, min(1.0, aUV.y+dv));
  vec3 normal = normalize(cross(pv-local, pu-local));
  vec3 world = (uWorld*vec4(local,1.0)).xyz;
  vec3 p = dragged(world, uCurveSelected);
  vec3 n = uCurveSelected > 0.5 ? uDragRot*normal : normal;
  vLocal = local-uModelMin; vWorld=p; vNormal=n; vColor=uCurveColor;
  vSel=uCurveSelected; vHover=uCurveHovered; vMR=uCurveMR;
  vShadowCoord=uLightMatrix*vec4(p,1.0);
  vViewPos=(uView*vec4(p,1.0)).xyz;
  gl_Position=uProj*vec4(vViewPos,1.0);
}`;
const CURVE_DEPTH_VS = `attribute vec2 aUV;
uniform mat4 uProj, uView, uWorld;
uniform float uCurveSelected;
${DRAG_GLSL}
${CURVE_GEOMETRY_GLSL}
void main(){
  vec3 p=(uWorld*vec4(curvePoint(aUV.x,aUV.y),1.0)).xyz;
  gl_Position=uProj*uView*vec4(dragged(p,uCurveSelected),1.0);
}`;

// The studio environment, shared by the lit shader and the backdrop so a
// polished face reflects the same room that is visible behind it. It used to be
// copy-pasted into both with three constants quietly different between them,
// which is a drift waiting to happen; ``uEnvGain`` carries the one difference
// that was ever intentional.
//
// The important property is dynamic range, not colour. The previous model was a
// gradient from 0.58 to 0.88 with a small sun on top: nowhere for a metal to be
// dark, so every metal came out a flat light grey no matter how it was shaped.
// A real product studio is a dark room containing a few very bright rectangles,
// and the contrast between "reflecting a softbox" and "reflecting the room" is
// the entire reason metal reads as metal. Base level here is ~0.05 and the
// sources are 6-14, a ratio of well over 100:1.
const ENV_GLSL = `
uniform float uEnvGain;

// One rectangular area source. The direction is projected onto the plane the
// box faces, which gives a real rectangle with straight edges rather than a
// blob, and roughness blurs the edge as a stand-in for prefiltering: a mirror
// sees a crisp panel, a satin finish sees a soft glow.
float softbox(vec3 d, vec3 fwd, vec3 right, vec3 up, vec2 halfSize, float rough) {
  float facing = dot(d, fwd);
  if (facing <= 0.03) return 0.0;
  vec2 uv = vec2(dot(d, right), dot(d, up))/facing;
  float soft = 0.02 + rough*1.35;
  vec2 inside = smoothstep(halfSize + soft, halfSize - soft*0.3, abs(uv));
  // Conserve energy across the blur. Without this the same radiance is smeared
  // over a far larger solid angle as roughness rises, so a rough surface — and
  // in particular the diffuse irradiance, which samples at roughness 1 — ends
  // up receiving several times the light the source actually emits.
  vec2 spread = halfSize + soft;
  float normalise = (halfSize.x*halfSize.y)/(spread.x*spread.y);
  return inside.x*inside.y*normalise;
}
void softboxFrame(vec3 fwd, out vec3 right, out vec3 up) {
  vec3 world = abs(fwd.z) > 0.94 ? vec3(0.0,1.0,0.0) : vec3(0.0,0.0,1.0);
  right = normalize(cross(fwd, world));
  up = cross(right, fwd);
}
vec3 skyRadiance(vec3 d, float rough) {
  float height = clamp(d.z*0.5 + 0.5, 0.0, 1.0);
  // The room. A first pass at this put the base at 0.03-0.08 on the reasoning
  // that a product studio is a dark room, and it measured out with 97% of the
  // frame below mid-grey: a metal reflecting a 0.05 room *is* 0.05, so the
  // machine went to a dark silhouette with a few bright streaks on it. What a
  // real studio actually does is surround the subject with large bright
  // surfaces and leave the darkness in the gaps between them. The base is
  // therefore a proper mid level and the contrast comes from the panels being
  // several times brighter, not from the room being near-black.
  vec3 room = mix(vec3(0.16,0.17,0.20), vec3(0.42,0.45,0.52), pow(height, 0.8));
  vec3 total = room;

  vec3 right, up;
  // Key softbox, aligned with the light the shadow map is cast from — the
  // panel a part reflects has to be the panel its shadow comes from. Large,
  // the way a real key is: it wraps the subject rather than spotting it.
  vec3 keyDir = normalize(uLightDir);
  softboxFrame(keyDir, right, up);
  total += vec3(4.6, 4.4, 4.05)*softbox(d, keyDir, right, up, vec2(0.62, 0.46), rough);

  // Overhead strip, long along the world X axis. This is the signature of
  // product photography on anything cylindrical: it draws one continuous
  // highlight down the length of a rail, a shaft or a ball screw, which is what
  // makes a cylinder read as round rather than as a flat grey band.
  vec3 stripDir = normalize(vec3(0.05, 0.10, 1.0));
  softboxFrame(stripDir, right, up);
  total += vec3(3.4, 3.5, 3.7)*softbox(d, stripDir, right, up, vec2(1.30, 0.085), rough);

  // Cool fill from the opposite side, so the shadow side is modelled rather
  // than black, and edges facing away still separate from the background.
  vec3 fillDir = normalize(vec3(-0.72, 0.42, 0.22));
  softboxFrame(fillDir, right, up);
  total += vec3(0.85, 0.95, 1.20)*softbox(d, fillDir, right, up, vec2(0.80, 0.62), rough);

  // Floor bounce: a dim warm-grey lift from below, no structure.
  float below = max(-d.z, 0.0);
  total += vec3(0.16, 0.157, 0.150)*below*below;
  return total*uEnvGain;
}
vec3 environment(vec3 d) { return skyRadiance(d, 1.0); }`;

// Depth-only pass, used for the shadow map.
const DEPTH_VS = `attribute vec3 aPos; attribute float aSel;
uniform mat4 uProj, uView;
${DRAG_GLSL}
void main(){ gl_Position = uProj*uView*vec4(dragged(aPos, aSel),1.0); }`;
const DEPTH_FS = `precision highp float;
void main(){ gl_FragColor = vec4(1.0); }`;
const SOLID_FS = `
#extension GL_OES_standard_derivatives : enable
precision highp float;
varying vec3 vNormal, vColor, vWorld, vLocal; varying float vSel, vHover;
varying vec3 vMR; varying vec4 vShadowCoord; varying vec3 vViewPos;
uniform vec3 uEye, uLightDir;
uniform float uHasSelection;
// 0 while the camera moves. The procedural surface classes below are the
// hot loop in this shader -- four octaves of sin-hash noise per pixel -- and
// none of it is legible on geometry that is sliding across the screen.
uniform float uDetail;
// Section plane: xyz is the outward normal, w the signed offset along it.
// Disabled by pushing w past any real coordinate rather than by a branch
// uniform, so the same program runs either way.
uniform vec4 uClip;
${SHADOW_GLSL}

float shadowFactor(vec3 N, vec3 L) {
  vec3 coord = vShadowCoord.xyz/vShadowCoord.w;
  coord = coord*0.5 + 0.5;
  // Slope-scaled bias: a surface nearly edge-on to the light needs far more
  // tolerance than one facing it, and a constant bias either acnes the first
  // or peter-pans the second.
  float ndl = max(dot(N, L), 0.0);
  float bias = clamp(0.0016*tan(acos(clamp(ndl, 0.0, 0.999))), 0.0, 0.012)
             + 0.0006;
  return softShadow(coord, bias);
}

${ENV_GLSL}

// Split-sum environment BRDF (Karis). Without this the ambient specular has no
// geometry term at all: it is a bare Fresnel multiplied by a reflection, which
// gains energy at grazing angles on rough surfaces and loses it on smooth ones.
// A metal lit only by the environment is exactly the case where that shows.
vec2 envBRDF(float ndv, float rough) {
  vec4 c0 = vec4(-1.0, -0.0275, -0.572,  0.022);
  vec4 c1 = vec4( 1.0,  0.0425,  1.04,  -0.04);
  vec4 r = rough*c0 + c1;
  float a004 = min(r.x*r.x, exp2(-9.28*ndv))*r.x + r.y;
  return vec2(-1.04, 1.04)*a004 + r.zw;
}
float ggx(float ndh, float a) {
  float a2 = a*a; float d = ndh*ndh*(a2-1.0)+1.0;
  return a2/(3.14159265*d*d);
}
// Anisotropic GGX. A brushed extrusion and a turned shaft do not have round
// highlights — the lay of the finish stretches the lobe across the direction
// the tool moved, and that stretched streak is most of what identifies the
// material by eye. The isotropic lobe above is why every metal here read as the
// same satin regardless of which surface class it claimed.
float ggxAniso(float ndh, float tdh, float bdh, float aT, float aB) {
  float d = tdh*tdh/(aT*aT) + bdh*bdh/(aB*aB) + ndh*ndh;
  return 1.0/(3.14159265*aT*aB*d*d);
}
float smithG(float ndv, float ndl, float a) {
  float k = a*0.5;
  return (ndv/(ndv*(1.0-k)+k)) * (ndl/(ndl*(1.0-k)+k));
}
// Tangent frame for a directional finish, built in the part's local space so it
// follows the part rather than the camera. The axis argument is the lay
// reference: for a
// brushed extrusion the marks run along the extrusion axis, for a turned or
// faced surface they run circumferentially around it.
void layFrame(vec3 N, vec3 axis, bool circumferential, out vec3 T, out vec3 B) {
  vec3 ref = circumferential ? cross(axis, N) : axis;
  vec3 projected = ref - N*dot(N, ref);
  float len = length(projected);
  // Degenerate where the surface faces along the reference axis — an end face
  // of an extrusion has no axial lay to show. Falling back to any tangent with
  // zero anisotropy is handled by the caller shrinking the effect there.
  T = len > 1e-4 ? projected/len : normalize(cross(N, vec3(0.0, 1.0, 0.0)) + vec3(1e-5));
  B = cross(N, T);
}
vec3 aces(vec3 x) {
  return clamp((x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14), 0.0, 1.0);
}
float hash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
}
float valueNoise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  vec2 u = f*f*(3.0-2.0*f);
  return mix(mix(hash(i), hash(i+vec2(1,0)), u.x),
             mix(hash(i+vec2(0,1)), hash(i+vec2(1,1)), u.x), u.y);
}
float fbm(vec2 p) {
  float total = 0.0, amp = 0.5;
  for (int i = 0; i < 4; i++) { total += valueNoise(p)*amp; p *= 2.03; amp *= 0.5; }
  return total;
}
// Detail fades out once its period drops below a pixel, so fine features do
// not alias into noise when the camera pulls back.
float detailFade(float period) {
  float footprint = max(fwidth(vLocal.x) + fwidth(vLocal.y) + fwidth(vLocal.z),
                        1e-9);
  return 1.0 - smoothstep(0.35, 1.4, footprint/period);
}

void main(){
  // Cut away everything in front of the section plane. Discarding rather than
  // capping means the cut face is open: you are looking into the part, which
  // is the point of a section, and no surface is invented to close it.
  if (dot(vWorld, uClip.xyz) > uClip.w) discard;
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uEye - vWorld);
  if (dot(N,V) < 0.0) N = -N;
  vec3 albedo = pow(vColor, vec3(2.2));
  float metallic = vMR.x;
  float rough = clamp(vMR.y, 0.045, 1.0);
  int surface = uDetail > 0.5 ? int(vMR.z + 0.5) : 0;
  // Strength and direction of the finish's lay, filled in by the surface
  // classes that have one. Zero means an isotropic lobe, which is correct for
  // moulded, cast, printed and sawn surfaces.
  float aniso = 0.0;
  bool layCircumferential = false;

  // Surface detail. Everything is procedural and scale-aware; nothing here is
  // an image asset, so the page stays self-contained.
  if (surface == 1) {
    // Sawn timber: grain along the long axis plus slow colour drift, so a
    // panel is no longer one flat slab.
    float fade = detailFade(0.0025);
    vec2 uv = vec2(vLocal.x*38.0, vLocal.y*3.0 + vLocal.z*3.0);
    float wobble = fbm(uv*0.9);
    float grain = fract(vLocal.x*46.0 + wobble*3.4);
    float ring = smoothstep(0.0, 0.42, abs(grain-0.5));
    float patch = fbm(vec2(vLocal.x*5.0, vLocal.y*5.0));
    albedo *= mix(1.0, 0.80 + 0.34*ring, fade);
    albedo *= mix(1.0, 0.90 + 0.20*patch, 0.85);
    albedo *= vec3(1.02, 0.99, 0.94);
    rough = clamp(rough + mix(0.0, (ring-0.5)*0.16, fade), 0.2, 1.0);
  } else if (surface == 2) {
    // Brushed mill finish: fine unidirectional streaks modulating roughness.
    float fade = detailFade(0.00035);
    float streak = valueNoise(vec2(vLocal.z*2600.0, vLocal.x*26.0 + vLocal.y*26.0));
    float coarse = fbm(vec2(vLocal.z*90.0, vLocal.x*10.0));
    rough = clamp(rough + mix(0.0, (streak-0.5)*0.30, fade)
                        + (coarse-0.5)*0.05, 0.06, 1.0);
    albedo *= 0.94 + 0.12*mix(0.5, streak, fade);
    // Mill and brush marks run along the extrusion axis. This is the strongest
    // anisotropy of the set: a 2020 extrusion is the most common part in the
    // catalogue and its stretched highlight is how it is recognised.
    aniso = 0.72;
  } else if (surface == 3) {
    // Fused deposition: layer banding across the build direction.
    float layerHeight = 0.0002;
    float fade = detailFade(layerHeight);
    float band = abs(fract(vLocal.z/layerHeight) - 0.5)*2.0;
    float ridge = smoothstep(0.25, 1.0, band);
    rough = clamp(rough + mix(0.0, ridge*0.22 - 0.06, fade), 0.2, 1.0);
    albedo *= mix(1.0, 0.90 + 0.16*ridge, fade);
    albedo *= 0.94 + 0.10*fbm(vec2(vLocal.x*260.0, vLocal.y*260.0));
  } else if (surface == 4) {
    // Moulded rubber: matte with a fine pebbled texture.
    float fade = detailFade(0.0006);
    float pebble = fbm(vec2(vLocal.x*900.0, vLocal.y*900.0));
    rough = clamp(rough + mix(0.0, (pebble-0.5)*0.16, fade), 0.5, 1.0);
    albedo *= 0.90 + 0.16*pebble;
  } else if (surface == 5) {
    // Cast and painted: slight orange-peel.
    float fade = detailFade(0.0015);
    float peel = fbm(vec2(vLocal.x*420.0, vLocal.y*420.0));
    rough = clamp(rough + mix(0.0, (peel-0.5)*0.18, fade), 0.2, 1.0);
    albedo *= 0.93 + 0.14*peel;
  } else if (surface == 6) {
    // Machined steel: faint turning marks.
    float fade = detailFade(0.00025);
    float turn = valueNoise(vec2(vLocal.x*3200.0 + vLocal.y*3200.0, vLocal.z*40.0));
    rough = clamp(rough + mix(0.0, (turn-0.5)*0.16, fade), 0.05, 1.0);
    albedo *= 0.96 + 0.08*turn;
    // Turning marks are circumferential, not axial: the tool goes round the
    // work. A ball screw and a linear shaft get their highlight banded across
    // the axis rather than stretched along it, which is the visible difference
    // between a turned shaft and an extruded one.
    aniso = 0.55;
    layCircumferential = true;
  } else if (surface == 7) {
    // Woven laminate: FR-4 glass weave, carbon twill, GFRP.
    //
    // Five materials named this class and the shader had no branch for it, so
    // every PCB and every carbon tube in the catalogue rendered with no finish
    // at all — indistinguishable from class 0. Nothing failed; the test that
    // should have caught it hardcoded the classes 0 to 7 and so agreed with
    // itself. (No backticks in here: the shader source is a JS template
    // literal, and one closes it.)
    float fade = detailFade(0.0004);
    // Two perpendicular tows. The beat between them is the weave, and it has
    // to be in the part frame or the cloth swims as the camera orbits.
    float warp = sin(vLocal.x*1900.0);
    float weft = sin(vLocal.y*1900.0);
    float tow = warp*weft;
    // Twill reads as diagonal because the crossings step along; the product of
    // the two carriers already does that without a second pattern.
    float cloth = smoothstep(-0.35, 0.35, tow);
    rough = clamp(rough + mix(0.0, (cloth-0.5)*0.20, fade), 0.08, 1.0);
    albedo *= mix(1.0, 0.86 + 0.28*cloth, fade);
    // Resin sits in the interstices and is glossier than the fibre over it.
    rough = clamp(rough - mix(0.0, 0.06*(1.0-cloth), fade), 0.06, 1.0);
    // The weave is anisotropic along whichever tow faces the viewer; a modest
    // value, because a laminate is not a brushed extrusion.
    aniso = 0.28;
  } else if (surface == 8) {
    // Granular ground: gravel, broken rock, coarse concrete.
    //
    // Ground drawn with a part's finish reads as a large grey object rather
    // than as ground, which is the difference between a screenshot and a demo.
    // Worked in WORLD space, not vLocal: terrain is a single instance tens of
    // metres across, so a part-local frame would stretch one grain pattern
    // over the whole field.
    float coarse = fbm(vWorld.xy*3.2);
    float fine = fbm(vWorld.xy*24.0);
    float grit = fbm(vWorld.xy*140.0);
    // Slope decides material. Loose grains do not sit on steep faces, so rock
    // shows through where the ground tips over — the cue that makes a
    // heightfield read as terrain instead of as a painted sheet.
    float slope = 1.0 - clamp(N.z, 0.0, 1.0);
    float steep = smoothstep(0.16, 0.55, slope);
    albedo *= 0.80 + 0.34*coarse;
    albedo *= 0.88 + 0.22*fine;
    albedo = mix(albedo, albedo*vec3(0.86, 0.82, 0.78), steep);
    // Crevice darkening. The SSAO pass handles the large hollows; this is the
    // sub-sample self-shadowing it cannot resolve.
    albedo *= mix(1.0, 0.78, steep*0.85);
    albedo *= 0.94 + 0.12*grit;
    rough = clamp(rough + (coarse-0.5)*0.14 + steep*0.06, 0.55, 1.0);
  } else if (surface == 9) {
    // Ice and wet surfaces: smooth, low roughness, faint flow structure. The
    // one terrain that should carry a specular highlight, because the reason
    // it is in the world at all is that a foot cannot grip it.
    float swirl = fbm(vWorld.xy*7.0);
    float fine = fbm(vWorld.xy*46.0);
    albedo *= 0.92 + 0.16*swirl;
    albedo = mix(albedo, albedo*vec3(0.90, 0.96, 1.04), 0.6);
    rough = clamp(rough + (swirl-0.5)*0.10 + (fine-0.5)*0.04, 0.045, 0.35);
  }

  float a = rough*rough;
  vec3 F0 = mix(vec3(0.04), albedo, metallic);

  // Lay of the finish. vLocal is the part's own frame, so the marks stay put on
  // the part as the camera orbits instead of swimming with the view. An end
  // face has no axial lay to show, so the effect is faded out where the surface
  // turns to face the reference axis and the tangent stops being meaningful.
  vec3 layT, layB;
  layFrame(N, vec3(0.0, 0.0, 1.0), layCircumferential, layT, layB);
  aniso *= 1.0 - smoothstep(0.86, 0.995, abs(dot(N, vec3(0.0, 0.0, 1.0))));
  // Split the roughness across the lay. Clamped so the narrow axis cannot
  // collapse to a mirror line that aliases into a crawling white streak.
  float aT = max(a*(1.0 + aniso*0.9), 0.0022);
  float aB = max(a*(1.0 - aniso*0.75), 0.0022);

  // Three-point studio rig: a warm key that casts the shadow, a cool fill from
  // the opposite side, and a rim behind to separate parts from the background.
  vec3 lit = vec3(0.0);
  vec3 keyL = normalize(uLightDir);
  float shadow = shadowFactor(N, keyL);
  for (int i = 0; i < 3; i++) {
    vec3 L = i == 0 ? keyL
           : i == 1 ? normalize(vec3(-0.55,-0.42,0.30))
                    : normalize(vec3(-0.30, 0.78,-0.10));
    // Cut back hard from the values this rig carried when it was the only
    // light in the scene. The environment now contains real softboxes, so the
    // analytic lights are here for the diffuse shaping and the cast shadow —
    // leaving them at full strength would light every highlight twice, once
    // from the panel and once from the point light standing in for it.
    vec3 radiance = i == 0 ? vec3(1.05,1.01,0.93)*shadow
                  : i == 1 ? vec3(0.14,0.16,0.20)
                           : vec3(0.11,0.12,0.15);
    vec3 H = normalize(V+L);
    float ndl = max(dot(N,L), 0.0);
    float ndv = max(dot(N,V), 1e-4);
    float ndh = max(dot(N,H), 0.0);
    float vdh = max(dot(V,H), 0.0);
    vec3 F = F0 + (1.0-F0)*pow(1.0-vdh, 5.0);
    float D = aniso > 0.001
            ? ggxAniso(ndh, dot(layT, H), dot(layB, H), aT, aB)
            : ggx(ndh, a);
    vec3 spec = (D*smithG(ndv,ndl,a)*F)/(4.0*ndv*ndl + 1e-4);
    lit += ((1.0-F)*(1.0-metallic)*albedo/3.14159265 + spec)*radiance*ndl;
  }
  // Reflection vector, bent along the lay. Leaving it unbent would give a
  // brushed face a stretched *direct* highlight and a perfectly round
  // *environment* reflection, which is a worse tell than having no anisotropy
  // at all. Bending the normal toward the plane the lay sweeps out is the
  // standard cheap stand-in for a properly anisotropic prefilter.
  vec3 bentN = N;
  if (aniso > 0.001) {
    vec3 sweep = cross(layB, V);
    vec3 normalAlongSweep = normalize(cross(sweep, layB));
    bentN = normalize(mix(N, normalAlongSweep, aniso));
  }
  vec3 R = reflect(-V, bentN);
  float ndv = max(dot(N,V), 1e-4);
  // Split-sum: prefiltered radiance times the environment BRDF. The scale and
  // bias carry the geometry term the old bare-Fresnel version was missing.
  vec2 dfg = envBRDF(ndv, rough);
  // The lay also widens what the surface gathers, so a brushed face reflects a
  // softer sky than its roughness alone would suggest.
  vec3 prefiltered = skyRadiance(R, clamp(rough + aniso*0.10, 0.0, 1.0));
  vec3 specularIBL = prefiltered*(F0*dfg.x + dfg.y);
  // Diffuse irradiance is the sky averaged over the hemisphere, so it is read
  // at full roughness rather than along the mirror direction.
  vec3 irradiance = skyRadiance(N, 1.0);
  // Energy left over after the specular lobe has taken its share; without this
  // a rough dielectric is brighter than the light falling on it.
  vec3 kD = (1.0 - (F0*dfg.x + dfg.y))*(1.0 - metallic);
  // Ambient specular is dimmed in shadow too, or a shadowed metal face still
  // reflects a full sky and reads as if it were lit.
  vec3 ambient = irradiance*albedo*kD*0.85
               + specularIBL*mix(0.55, 1.0, shadow);
  vec3 colour = lit + ambient;
  // CAD selection: rim highlight on the pick, dim everything else.
  // Hover is a quieter preview so stacked parts read before the click.
  float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.4);
  colour += vec3(0.42, 0.58, 0.62) * fresnel * vSel * 0.72;
  colour += vec3(0.38, 0.55, 0.60) * fresnel * vHover * (1.0 - vSel) * 0.45;
  colour = mix(colour, colour * 1.14 + vec3(0.025), vSel * 0.5);
  colour = mix(colour, colour * 1.06 + vec3(0.015), vHover * (1.0 - vSel));
  colour *= mix(1.0, 0.52, uHasSelection * (1.0 - vSel));
  // Tone mapped here, gamma applied in the composite pass after occlusion.
  gl_FragColor = vec4(aces(colour), 1.0); }`;
const LINE_VS = `attribute vec3 aPos; attribute vec3 aColor;
uniform mat4 uProj, uView; varying vec3 vColor;
void main(){ gl_Position = uProj*uView*vec4(aPos,1.0); vColor = aColor; }`;
const LINE_FS = `precision mediump float; varying vec3 vColor;
void main(){ gl_FragColor = vec4(vColor, 1.0); }`;

// Fullscreen triangle for every post pass.
const BLIT_FS = `precision mediump float;
varying vec2 vUV; uniform sampler2D uSource;
void main(){ gl_FragColor = vec4(texture2D(uSource, vUV).rgb, 1.0); }`;
const QUAD_VS = `attribute vec2 aPos; varying vec2 vUV;
void main(){ vUV = aPos*0.5 + 0.5; gl_Position = vec4(aPos, 0.0, 1.0); }`;

// A real ground plane, not a line grid. Lines cannot receive a shadow map, so
// without a surface at z=0 the key light casts onto nothing and every part
// floats. The grid is drawn procedurally here instead, which also anti-aliases
// it properly and stops it z-fighting with parts resting on the floor.
const GROUND_VS = `attribute vec2 aPos;
uniform mat4 uProj, uView; uniform vec2 uCentre; uniform float uExtent;
uniform mat4 uLightMatrix;
varying vec3 vWorld; varying vec4 vShadowCoord;
void main(){
  vWorld = vec3(uCentre + aPos*uExtent, 0.0);
  vShadowCoord = uLightMatrix*vec4(vWorld, 1.0);
  gl_Position = uProj*uView*vec4(vWorld, 1.0); }`;

const GROUND_FS = `
#extension GL_OES_standard_derivatives : enable
precision highp float;
varying vec3 vWorld; varying vec4 vShadowCoord;
uniform vec3 uEye; uniform vec2 uCentre;
uniform float uMinor, uMajor, uFade, uGridGain, uFloorGain, uShadowDepth;
${SHADOW_GLSL}

// One anti-aliased grid line set: width follows the pixel footprint, so lines
// stay one pixel wide at every zoom instead of aliasing into moire.
//
// The fade is the part that matters. Once a cell is only a couple of pixels
// across, every pixel is "on a line" and the mask saturates to 1 — the grid
// stops being a grid and becomes a flat wash the colour of its own lines,
// which is what was washing out the whole floor and hiding the shadow.
float gridMask(vec2 p, float spacing) {
  vec2 coord = p/spacing;
  vec2 deriv = fwidth(coord);
  vec2 grid = abs(fract(coord - 0.5) - 0.5)/max(deriv, 1e-8);
  float line = 1.0 - min(min(grid.x, grid.y), 1.0);
  float fade = 1.0 - smoothstep(0.10, 0.42, max(deriv.x, deriv.y));
  return line*fade;
}
float shadowFactor() {
  vec3 coord = vShadowCoord.xyz/vShadowCoord.w;
  return softShadow(coord*0.5 + 0.5, 0.0012);
}
vec3 aces(vec3 x) {
  return clamp((x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14), 0.0, 1.0);
}
void main(){
  float minor = gridMask(vWorld.xy, uMinor);
  float major = gridMask(vWorld.xy, uMajor);
  // The grid is a reference, not the subject. These had been dimmed once
  // already, but the dimming was undone downstream by the exposure multiply at
  // the end of this shader: pushed through aces() and the composite's gamma, a
  // major line landed at 0.675 displayed and the base floor at 0.359, so the
  // brightest thing on screen was the floor and the eye went to the lattice
  // instead of the machine. Values are now chosen against the *displayed*
  // result — base 0.20, minor 0.29, major 0.40 — which keeps the whole floor
  // below every lit metal face on the assembly.
  // A floor this dark cannot show a shadow: multiplying 0.024 by 0.3 is a
  // change of 0.017, which is nothing. That is why the machine read as floating
  // in both modes. Realistic mode lifts the floor to a studio sweep so the cast
  // shadow has somewhere to land, which is the single strongest cue that an
  // object is sitting on something rather than hovering over it.
  vec3 base = vec3(0.0237, 0.0291, 0.0382)*uFloorGain;
  vec3 col = mix(base, vec3(0.0424,0.0522,0.0644), minor*0.55*uGridGain);
  col = mix(col, vec3(0.0704,0.0857,0.1041), major*0.62*uGridGain);
  // Axis lines, in the same colours the gizmo uses.
  float axisX = 1.0 - min(abs(vWorld.y)/max(fwidth(vWorld.y),1e-8), 1.0);
  float axisY = 1.0 - min(abs(vWorld.x)/max(fwidth(vWorld.x),1e-8), 1.0);
  col = mix(col, vec3(0.34,0.15,0.15), axisX*0.62);
  col = mix(col, vec3(0.15,0.32,0.17), axisY*0.62);

  // The floor is lit by the key plus the sky; a shadow removes the key and
  // leaves the ambient, which is what a soft studio shadow looks like.
  float shadow = shadowFactor();
  col *= mix(uShadowDepth, 1.0, shadow);

  // A pool of light around the design, so the eye goes to the parts rather
  // than to an infinite plane of grid.
  // Falls off sooner and further, so the grid is legible near the design and
  // gone by the horizon instead of filling the frame.
  float toCentre = length(vWorld.xy - uCentre);
  col *= mix(1.0, 0.18, smoothstep(0.0, uFade*0.42, toCentre));

  // Fade to the horizon so the plane has no visible edge.
  float d = length(vWorld.xy - uEye.xy);
  float fade = 1.0 - smoothstep(uFade*0.35, uFade, d);
  // Exposure 1.0. The 2.1 that used to be here is what silently re-brightened
  // every constant above it; the constants now mean what they say.
  gl_FragColor = vec4(aces(col), fade); }`;

// The background is the same analytic environment the materials reflect, so a
// polished race mirrors the sky it is actually sitting under.
const SKY_FS = `precision highp float;
varying vec2 vUV;
uniform vec3 uEye, uTarget; uniform float uTanHalf, uAspect;
// The background shares skyRadiance with the lit shader, so the sun a polished
// face reflects is the same sun visible behind it. Two sky models would drift
// and the reflections would stop agreeing with the backdrop.
uniform vec3 uLightDir;
// Sky radiance. The old version was a two-stop vertical gradient, which gives
// every specular highlight the same featureless smear: there is nothing in the
// environment for a polished face to reflect. This adds the three things a real
// room has — a bright source with a finite size, a warm glow around the
// horizon, and a floor that bounces light back up.
//
// The roughness argument widens the sun and flattens the gradient, a cheap
// stand-in for prefiltering the environment per roughness. A mirror sees a small
// hard sun; a satin finish sees a broad soft one.
${ENV_GLSL}

// Split-sum environment BRDF (Karis). Without this the ambient specular has no
// geometry term at all: it is a bare Fresnel multiplied by a reflection, which
// gains energy at grazing angles on rough surfaces and loses it on smooth ones.
// A metal lit only by the environment is exactly the case where that shows.
vec2 envBRDF(float ndv, float rough) {
  vec4 c0 = vec4(-1.0, -0.0275, -0.572,  0.022);
  vec4 c1 = vec4( 1.0,  0.0425,  1.04,  -0.04);
  vec4 r = rough*c0 + c1;
  float a004 = min(r.x*r.x, exp2(-9.28*ndv))*r.x + r.y;
  return vec2(-1.04, 1.04)*a004 + r.zw;
}
vec3 aces(vec3 x) {
  return clamp((x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14), 0.0, 1.0);
}
void main(){
  vec3 fwd = normalize(uTarget - uEye);
  vec3 right = normalize(cross(fwd, vec3(0.0,0.0,1.0)));
  vec3 up = cross(right, fwd);
  vec2 ndc = vUV*2.0 - 1.0;
  vec3 dir = normalize(fwd + right*ndc.x*uTanHalf*uAspect + up*ndc.y*uTanHalf);
  // Darkened well below the horizon so the grid still reads against it, and
  // darker again now that the metals carry their real reflectance: the subject
  // has to be the brightest thing in frame, and a backdrop that sat within
  // ~2.5x of a lit steel face was not leaving it room.
  vec3 col = environment(dir)*mix(0.26, 0.48, smoothstep(-0.5, 0.25, dir.z));
  gl_FragColor = vec4(aces(col), 1.0); }`;

// Screen-space ambient occlusion. For an assembly this is the single largest
// realism cue: it is what puts a carriage *into* a rail rather than floating a
// few pixels above it, and no amount of direct lighting substitutes for it.
const SSAO_FS = `
#extension GL_OES_standard_derivatives : enable
precision highp float;
varying vec2 vUV;
uniform sampler2D uDepth;
uniform vec2 uResolution;
uniform float uNear, uFar, uTanHalf, uAspect, uRadius;

float linearDepth(float ndc) {
  float z = ndc*2.0 - 1.0;
  return (2.0*uNear*uFar)/(uFar + uNear - z*(uFar - uNear));
}
vec3 viewPos(vec2 uv, float depth) {
  float z = linearDepth(depth);
  vec2 ndc = uv*2.0 - 1.0;
  return vec3(ndc.x*uTanHalf*uAspect*z, ndc.y*uTanHalf*z, -z);
}
void main(){
  float depth = texture2D(uDepth, vUV).r;
  if (depth >= 0.99999) { gl_FragColor = vec4(1.0); return; }
  vec3 origin = viewPos(vUV, depth);
  // Normals from the depth buffer rather than a second render target: one
  // fewer attachment, and the derivative is exact across a flat facet.
  vec3 normal = normalize(cross(dFdx(origin), dFdy(origin)));
  if (normal.z < 0.0) normal = -normal;

  float occlusion = 0.0;
  const int SAMPLES = 16;
  // A golden-angle spiral: even coverage without a random texture, and the
  // per-pixel rotation stops the pattern printing itself onto flat surfaces.
  float rotation = fract(sin(dot(vUV*uResolution, vec2(12.9898,78.233)))
                         *43758.5453)*6.2831853;
  for (int i = 0; i < SAMPLES; i++) {
    float t = (float(i) + 0.5)/float(SAMPLES);
    float angle = rotation + t*float(SAMPLES)*2.39996323;
    float radius = uRadius*sqrt(t);
    // Project the world-space radius into screen space at this depth.
    vec2 offset = vec2(cos(angle), sin(angle))*radius
                / (-origin.z*uTanHalf*2.0);
    vec2 uv = vUV + vec2(offset.x/uAspect, offset.y);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) continue;
    float sampleDepth = texture2D(uDepth, uv).r;
    if (sampleDepth >= 0.99999) continue;
    vec3 samplePos = viewPos(uv, sampleDepth);
    vec3 diff = samplePos - origin;
    float dist = length(diff);
    if (dist < 1e-7) continue;
    // A small angular bias stops a flat surface occluding itself through
    // depth-buffer quantisation, which otherwise shows as uniform grey haze.
    float cosine = max(dot(normal, diff/dist) - 0.04, 0.0);
    // Range check: a foreground object far in front must not darken the
    // background behind it, which is the classic SSAO halo.
    float attenuation = 1.0 - smoothstep(uRadius*0.6, uRadius, dist);
    occlusion += cosine*attenuation*step(0.015*uRadius, dist);
  }
  // Strength and contrast: at 1.45 the mean occlusion came out at 0.99, which
  // is arithmetically present and visually nothing.
  float ao = 1.0 - occlusion/float(SAMPLES)*3.2;
  gl_FragColor = vec4(pow(clamp(ao, 0.0, 1.0), 1.7)); }`;

const BLUR_FS = `precision highp float;
varying vec2 vUV;
uniform sampler2D uSource; uniform vec2 uStep;
void main(){
  // Separable 9-tap: SSAO from 16 samples is noisy, and a blur is cheaper than
  // more samples.
  float total = 0.0, weightSum = 0.0;
  for (int i = -4; i <= 4; i++) {
    float w = exp(-float(i*i)/8.0);
    total += texture2D(uSource, vUV + uStep*float(i)).r*w;
    weightSum += w;
  }
  gl_FragColor = vec4(total/weightSum); }`;

const COMPOSITE_FS = `
#extension GL_OES_standard_derivatives : enable
precision highp float;
varying vec2 vUV;
uniform sampler2D uColor, uAO, uDepth;
uniform vec2 uTexel; uniform float uAOStrength, uNear, uFar, uEdge;
float linearDepth(float ndc) {
  float z = ndc*2.0 - 1.0;
  return (2.0*uNear*uFar)/(uFar + uNear - z*(uFar - uNear));
}
void main(){
  // Box-filter the supersampled colour target down to the canvas.
  vec3 col = texture2D(uColor, vUV + vec2(-0.25,-0.25)*uTexel).rgb
           + texture2D(uColor, vUV + vec2( 0.25,-0.25)*uTexel).rgb
           + texture2D(uColor, vUV + vec2(-0.25, 0.25)*uTexel).rgb
           + texture2D(uColor, vUV + vec2( 0.25, 0.25)*uTexel).rgb;
  col *= 0.25;
  float ao = mix(1.0, texture2D(uAO, vUV).r, uAOStrength);
  col *= ao;
  // Screen-space crease from depth: makes AABB proxies read as assembled
  // parts rather than foam blocks, without inventing geometry.
  float depth = texture2D(uDepth, vUV).r;
  if (depth < 0.99999 && uEdge > 0.0) {
    float d = linearDepth(depth);
    float edge = length(vec2(dFdx(d), dFdy(d)));
    col *= 1.0 - smoothstep(0.0, uEdge, edge) * 0.38;
  }
  gl_FragColor = vec4(pow(col, vec3(1.0/2.2)), 1.0); }`;

function compile(vs, fs) {
  const make = (type, src) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS))
      throw new Error(gl.getShaderInfoLog(s));
    return s;
  };
  const p = gl.createProgram();
  gl.attachShader(p, make(gl.VERTEX_SHADER, vs));
  gl.attachShader(p, make(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS))
    throw new Error(gl.getProgramInfoLog(p));
  return p;
}
function makeTarget(width, height, opts) {
  // A colour texture plus, optionally, a sampleable depth texture. Falls back
  // to a renderbuffer when WEBGL_depth_texture is missing, which costs SSAO
  // and shadows but still renders.
  const wantDepthTexture = opts.depthTexture && caps.depthTexture;
  const fbo = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);

  let colour = null;
  if (opts.colour !== false) {
    colour = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, colour);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, width, height, 0, gl.RGBA,
                  gl.UNSIGNED_BYTE, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0,
                            gl.TEXTURE_2D, colour, 0);
  }

  let depth = null, depthBuffer = null;
  if (opts.depth) {
    if (wantDepthTexture) {
      depth = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, depth);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.DEPTH_COMPONENT, width, height, 0,
                    gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT,
                              gl.TEXTURE_2D, depth, 0);
    } else {
      depthBuffer = gl.createRenderbuffer();
      gl.bindRenderbuffer(gl.RENDERBUFFER, depthBuffer);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT16,
                             width, height);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT,
                                 gl.RENDERBUFFER, depthBuffer);
    }
  }
  const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  return {fbo, colour, depth, depthBuffer, width, height, ok};
}

function ensureTargets(w, h) {
  const sw = w*SUPERSAMPLE, sh = h*SUPERSAMPLE;
  if (!sceneTarget || sceneTarget.width !== sw || sceneTarget.height !== sh) {
    sceneTarget = makeTarget(sw, sh, {depth:true, depthTexture:true});
    aoTarget = makeTarget(w, h, {depth:false});
    aoBlurTarget = makeTarget(w, h, {depth:false});
    const accum = makeTarget(w, h, {depth:false});
    // Accumulation is a quality extra, never a dependency: if the target will
    // not allocate, every frame composites straight to the canvas exactly as
    // before and the only thing lost is the convergence.
    accumTarget = accum.ok ? accum : null;
  }
}

function initGL() {
  caps.derivatives = !!gl.getExtension("OES_standard_derivatives");
  caps.depthTexture = !!gl.getExtension("WEBGL_depth_texture");
  // Feature edges are drawn into the supersampled target, so a 1-pixel line is
  // half a canvas pixel by the time the composite box-filters it down — half
  // coverage against a lit face, which no amount of darkening can fix because
  // the ink is already near zero. Widening the line to SUPERSAMPLE restores a
  // full canvas pixel. Drivers are allowed to clamp this range to [1,1]; where
  // they do the edges thin out again rather than disappear, so this stays a
  // quality knob and not a correctness dependency.
  const lineRange = gl.getParameter(gl.ALIASED_LINE_WIDTH_RANGE);
  caps.edgeLineWidth = Math.min(SUPERSAMPLE, lineRange ? lineRange[1] : 1);
  solidProgram = compile(SOLID_VS, SOLID_FS);
  if (curveRendering) try {
    curveProgram = compile(CURVE_VS, SOLID_FS);
    curveDepthProgram = compile(CURVE_DEPTH_VS, DEPTH_FS);
    curveRendering = true;
  } catch (error) {
    // Older WebGL drivers may reject the procedural surface shader. Keep the
    // proxy triangles in the main buffer rather than making the body disappear.
    curveRendering = false;
    console.warn("procedural curve renderer unavailable; using mesh proxies", error);
  }
  lineProgram = compile(LINE_VS, LINE_FS);
  depthProgram = compile(DEPTH_VS, DEPTH_FS);
  skyProgram = compile(QUAD_VS, SKY_FS);
  groundProgram = compile(GROUND_VS, GROUND_FS);
  ssaoProgram = compile(QUAD_VS, SSAO_FS);
  blurProgram = compile(QUAD_VS, BLUR_FS);
  compositeProgram = compile(QUAD_VS, COMPOSITE_FS);
  blitProgram = compile(QUAD_VS, BLIT_FS);
  gl.enable(gl.DEPTH_TEST);
  gl.enable(gl.CULL_FACE);
  solidBuffers = {pos:gl.createBuffer(), nrm:gl.createBuffer(),
                  col:gl.createBuffer(), sel:gl.createBuffer(),
                  hover:gl.createBuffer(), mr:gl.createBuffer()};
  lineBuffers = {pos:gl.createBuffer(), col:gl.createBuffer(), count:0};
  featureEdgeBuffers = {pos:gl.createBuffer(), col:gl.createBuffer()};
  curveGridBuffer = gl.createBuffer();
  const curveGrid = [];
  const curveU = 32, curveV = 16;
  for (let y = 0; y < curveV; y++) {
    for (let x = 0; x < curveU-1; x++) {
      const u0 = x/(curveU-1), u1 = (x+1)/(curveU-1);
      const v0 = y/curveV, v1 = (y+1)/curveV;
      curveGrid.push(u0,v0, u1,v0, u1,v1, u0,v0, u1,v1, u0,v1);
    }
  }
  curveVertexCount = curveGrid.length/2;
  gl.bindBuffer(gl.ARRAY_BUFFER, curveGridBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(curveGrid), gl.STATIC_DRAW);
  quadBuffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, quadBuffer);
  gl.bufferData(gl.ARRAY_BUFFER,
                new Float32Array([-1,-1, 3,-1, -1,3]), gl.STATIC_DRAW);
  groundBuffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, groundBuffer);
  gl.bufferData(gl.ARRAY_BUFFER,
    new Float32Array([-1,-1, 1,-1, 1,1, -1,-1, 1,1, -1,1]), gl.STATIC_DRAW);
  if (caps.depthTexture) {
    shadowTarget = makeTarget(SHADOW_SIZE, SHADOW_SIZE,
                              {colour:true, depth:true, depthTexture:true});
    if (!shadowTarget.ok) shadowTarget = null;
  }
  // A sampler with no texture bound makes the draw call an INVALID_OPERATION
  // even when a uniform says the branch will not be taken — the driver
  // validates the unit, not the control flow. An empty design has no shadow
  // map, so it needs something valid to point at.
  blankTexture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, blankTexture);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA,
                gl.UNSIGNED_BYTE, new Uint8Array([255,255,255,255]));
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
}

function bindShadowMap(program, uniformName, light) {
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, light ? shadowTarget.depth : blankTexture);
  gl.uniform1i(gl.getUniformLocation(program, uniformName), 0);
}

function curveWorldMatrix(inst) {
  const radians = (value) => Number(value || 0) * Math.PI / 180;
  const [rx, ry, rz] = (inst.rotation_deg || [0,0,0]).map(radians);
  const [cx, sx] = [Math.cos(rx), Math.sin(rx)];
  const [cy, sy] = [Math.cos(ry), Math.sin(ry)];
  const [cz, sz] = [Math.cos(rz), Math.sin(rz)];
  // Python's Transform is Rz * Ry * Rx; this is column-major WebGL storage.
  const r00 = cz*cy, r01 = cz*sy*sx - sz*cx, r02 = cz*sy*cx + sz*sx;
  const r10 = sz*cy, r11 = sz*sy*sx + cz*cx, r12 = sz*sy*cx - cz*sx;
  const r20 = -sy, r21 = cy*sx, r22 = cy*cx;
  const p = inst.position_m || [0,0,0];
  return [r00,r10,r20,0, r01,r11,r21,0, r02,r12,r22,0, p[0],p[1],p[2],1];
}

function setCurveRecipe(program, inst, proj, view, light, depthOnly) {
  const recipe = inst.curve_surface || {};
  const sections = (recipe.sections || []).slice(0, 8);
  const stations = sections.map((section) => Number(section.station_m || 0));
  const start = Math.min(...stations, 0), end = Math.max(...stations, 1);
  const span = Math.max(1e-9, end-start);
  const sec = [], extra = [];
  for (let i = 0; i < 8; i++) {
    const row = sections[i] || sections[sections.length-1] || {};
    const station = (Number(row.station_m || start)-start)/span;
    sec.push([station, Number(row.width_m || 0), Number(row.height_m || 0), Number(row.rise_m || 0)]);
    extra.push([Number(row.sweep_m || 0), Number(row.twist_deg || 0),
      Number(row.thickness_ratio || 0.12), Number(row.camber_ratio || 0.04)]);
  }
  gl.uniformMatrix4fv(gl.getUniformLocation(program, "uProj"), false, proj);
  gl.uniformMatrix4fv(gl.getUniformLocation(program, "uView"), false, view);
  gl.uniformMatrix4fv(gl.getUniformLocation(program, "uWorld"), false, curveWorldMatrix(inst));
  gl.uniform1f(gl.getUniformLocation(program, "uCurveCount"), sections.length);
  gl.uniform1f(gl.getUniformLocation(program, "uStationMin"), start);
  gl.uniform1f(gl.getUniformLocation(program, "uStationSpan"), span);
  gl.uniform1f(gl.getUniformLocation(program, "uCurveAxis"),
    recipe.axis === "x" ? 0 : recipe.axis === "y" ? 1 : 2);
  for (let i = 0; i < 8; i++) {
    gl.uniform4fv(gl.getUniformLocation(program, `uS${i}`), sec[i]);
    gl.uniform4fv(gl.getUniformLocation(program, `uE${i}`), extra[i]);
  }
  gl.uniform1f(gl.getUniformLocation(program, "uCurveSelected"), inst.instance_id === selected ? 1 : 0);
  gl.uniform1f(gl.getUniformLocation(program, "uCurveHovered"), inst.instance_id === hovered ? 1 : 0);
  gl.uniformMatrix3fv(gl.getUniformLocation(program, "uDragRot"), false, preview.rot);
  gl.uniform3fv(gl.getUniformLocation(program, "uDragOffset"), preview.offset);
  gl.uniform3fv(gl.getUniformLocation(program, "uDragPivot"), preview.pivot);
  if (depthOnly) return;
  const rgb = hexToRgb(inst.curve_color || "#7EB6FF");
  const mr = MATERIALS[inst.material] || DEFAULT_MATERIAL;
  gl.uniform3fv(gl.getUniformLocation(program, "uCurveColor"), rgb);
  gl.uniform3fv(gl.getUniformLocation(program, "uCurveMR"), mr);
  gl.uniform3fv(gl.getUniformLocation(program, "uModelMin"),
    scene && !scene.empty ? scene.bounds_m.minimum : [0,0,0]);
  gl.uniformMatrix4fv(gl.getUniformLocation(program, "uLightMatrix"), false,
    light ? light.matrix : new Array(16).fill(0));
  gl.uniform3fv(gl.getUniformLocation(program, "uEye"), eyePosition());
  gl.uniform3fv(gl.getUniformLocation(program, "uLightDir"), LIGHT_DIR);
  gl.uniform1f(gl.getUniformLocation(program, "uHasSelection"), selected ? 1 : 0);
  gl.uniform1f(gl.getUniformLocation(program, "uDetail"), interacting ? 0 : 1);
  gl.uniform4fv(gl.getUniformLocation(program, "uClip"), clipPlane());
  gl.uniform1f(gl.getUniformLocation(program, "uEnvGain"), 1.35);
  gl.uniform1f(gl.getUniformLocation(program, "uHasShadow"), light ? 1 : 0);
  gl.uniform1f(gl.getUniformLocation(program, "uShadowTexel"), 1/SHADOW_SIZE);
  gl.uniform1f(gl.getUniformLocation(program, "uDepthRange"), light ? light.depthRange : 1);
  gl.uniform1f(gl.getUniformLocation(program, "uTexelWorld"), light ? light.texelWorld : 1);
  bindShadowMap(program, "uShadowMap", light);
}

function drawCurveSurfaces(program, proj, view, light, depthOnly) {
  if (!curveVertexCount || !curveInstances.length) return;
  gl.useProgram(program);
  useAttribs(program, [[curveGridBuffer, 2, "aUV"]]);
  for (const inst of curveInstances) {
    setCurveRecipe(program, inst, proj, view, light, depthOnly);
    gl.drawArrays(gl.TRIANGLES, 0, curveVertexCount);
  }
}

function drawQuad(program) {
  gl.useProgram(program);
  useAttribs(program, [[quadBuffer, 2, "aPos"]]);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}

// Orthographic light frustum fitted to the scene, so shadow-map resolution is
// spent on the design rather than on empty floor.
function lightMatrix() {
  if (!scene || scene.empty) return null;
  const lo = scene.bounds_m.minimum, hi = scene.bounds_m.maximum;
  const centre = [(lo[0]+hi[0])/2, (lo[1]+hi[1])/2, (lo[2]+hi[2])/2];
  const radius = Math.max(1e-3, 0.5*Math.hypot(hi[0]-lo[0], hi[1]-lo[1], hi[2]-lo[2]));
  // Include the floor: parts cast onto z=0, which may sit below the bounds.
  const span = Math.max(radius, Math.abs(centre[2]) + radius)*1.6;
  const eye = add(centre, scale(LIGHT_DIR, span*2.0));
  const up = Math.abs(LIGHT_DIR[2]) > 0.95 ? [0,1,0] : [0,0,1];
  const view = lookAtFrom(eye, centre, up);
  const near = 0.01*span, far = span*4.5;
  const proj = ortho(-span, span, -span, span, near, far);
  return {
    proj, view, matrix: multiply(proj, view),
    // Metres per unit of stored depth, and metres per shadow texel: the
    // penumbra estimate needs both to turn a depth difference into a blur
    // radius that means the same thing at any zoom.
    depthRange: far - near,
    texelWorld: span*2.0/SHADOW_SIZE,
  };
}
function ortho(l, r, b, t, n, f) {
  return [2/(r-l),0,0,0, 0,2/(t-b),0,0, 0,0,-2/(f-n),0,
          -(r+l)/(r-l), -(t+b)/(t-b), -(f+n)/(f-n), 1];
}
function lookAtFrom(eye, at, up) {
  const z = norm(sub(eye, at));
  const x = norm(cross(up, z));
  const y = cross(z, x);
  return [x[0],y[0],z[0],0, x[1],y[1],z[1],0, x[2],y[2],z[2],0,
    -dot(x,eye), -dot(y,eye), -dot(z,eye), 1];
}
function multiply(a, b) {
  const out = new Array(16).fill(0);
  for (let c = 0; c < 4; c++)
    for (let r = 0; r < 4; r++)
      for (let k = 0; k < 4; k++)
        out[c*4+r] += a[k*4+r]*b[c*4+k];
  return out;
}
function hexToRgb(hex) {
  return [1,3,5].map((i) => parseInt(hex.substr(i,2),16)/255);
}
let enabledLocations = new Set();
function useAttribs(program, specs) {
  // Enable exactly the attributes this program needs and disable any left
  // enabled by the previous program, whose locations point at other buffers.
  const wanted = new Set();
  for (const [buffer, size, name] of specs) {
    const loc = gl.getAttribLocation(program, name);
    if (loc < 0) continue;
    wanted.add(loc);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0);
  }
  for (const loc of enabledLocations)
    if (!wanted.has(loc)) gl.disableVertexAttribArray(loc);
  enabledLocations = wanted;
}
function upload(buffer, data) {
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.DYNAMIC_DRAW);
}

// Dihedral feature edges from triangle adjacency. Position-keyed so it works
// for both welded BREP meshes and split-vertex primitives. Crease angle matches
// the Python crease_split_mesh default (35°).
const FEATURE_CREASE_COS = Math.cos(35 * Math.PI / 180);
//: Linear-space value every feature edge is drawn at. The composite pass gamma
//: encodes, so this displays at EDGE_INK^(1/2.2) ~= 0.24 whatever the part is
//: made of — dark enough to read as CAD ink against a lit metal face, light
//: enough to read as a highlight against a black moulding.
const EDGE_INK = 0.05;
function featureEdgeSegments(solid) {
  const pos = [], col = [];
  const verts = solid.vertices, tris = solid.triangles;
  if (!verts || !tris || !tris.length) return {pos, col};
  const key = (v) =>
    `${v[0].toFixed(5)},${v[1].toFixed(5)},${v[2].toFixed(5)}`;
  const faceN = [];
  for (const tri of tris) {
    const a = verts[tri[0]], b = verts[tri[1]], c = verts[tri[2]];
    faceN.push(norm(cross(sub(b, a), sub(c, a))));
  }
  const edges = new Map();
  for (let fi = 0; fi < tris.length; fi++) {
    const tri = tris[fi];
    const corners = [0, 1, 2].map((i) => ({
      i: tri[i], k: key(verts[tri[i]]), p: verts[tri[i]],
    }));
    for (let e = 0; e < 3; e++) {
      const u = corners[e], v = corners[(e + 1) % 3];
      const ek = u.k < v.k ? u.k + "|" + v.k : v.k + "|" + u.k;
      let entry = edges.get(ek);
      if (!entry) {
        entry = {a: u.p, b: v.p, faces: []};
        edges.set(ek, entry);
      }
      entry.faces.push(fi);
    }
  }
  // Edge ink. These lines land in the *linear* scene target, and the composite
  // pass gamma-encodes it, so the old 0.42 scale displayed at 0.42^(1/2.2) ~=
  // 0.68 — a mid-grey line on a light grey face, roughly 1.4:1 contrast, which
  // is why the silhouette read as one undifferentiated mass. Every CAD package
  // draws near-black edges regardless of face colour; 0.045 linear displays at
  // ~0.22, which is that. A trace of the face hue is kept so a green board and
  // a steel rail do not share one ink, but the value is carried by the darkest
  // channel so a saturated part cannot produce a bright edge.
  const face = hexToRgb(solid.color_hex || "#9AA5AF");
  const peak = Math.max(face[0], face[1], face[2], 1e-3);
  const rgb = face.map((c) => (c / peak) * EDGE_INK);
  for (const edge of edges.values()) {
    let draw = false;
    if (edge.faces.length === 1) {
      draw = true;
    } else if (edge.faces.length >= 2) {
      const n0 = faceN[edge.faces[0]], n1 = faceN[edge.faces[1]];
      const d = n0[0]*n1[0] + n0[1]*n1[1] + n0[2]*n1[2];
      draw = d < FEATURE_CREASE_COS;
    }
    if (!draw) continue;
    pos.push(edge.a[0], edge.a[1], edge.a[2],
             edge.b[0], edge.b[1], edge.b[2]);
    col.push(rgb[0], rgb[1], rgb[2], rgb[0], rgb[1], rgb[2]);
  }
  return {pos, col};
}

// ------------------------------------------------------------- sculpt
//: Held in world space, because everything that touches it — the ray from the
//: cursor, the brush ring, the draw pass — is in world space. The server works
//: in the sculpt's own frame, so the origin is added here on the way in and
//: subtracted from stroke samples on the way out. Getting this wrong is
//: invisible until the body is placed anywhere but the origin, at which point
//: every stroke lands offset from the pointer.
function sculptSetMesh(payload, origin) {
  if (!payload) { sculpt.mesh = null; sculpt.vertexCount = 0; return; }
  if (origin) sculpt.origin = origin.slice();
  const o = sculpt.origin || [0, 0, 0];
  const world = new Float32Array(payload.vertices.length);
  for (let i = 0; i < world.length; i += 3) {
    world[i]   = payload.vertices[i]   + o[0];
    world[i+1] = payload.vertices[i+1] + o[1];
    world[i+2] = payload.vertices[i+2] + o[2];
  }
  sculpt.mesh = {vertices: world, triangles: new Int32Array(payload.triangles)};
  sculptBuildBuffers();
}
function sculptToLocal(point) {
  const o = sculpt.origin || [0, 0, 0];
  return [point[0] - o[0], point[1] - o[1], point[2] - o[2]];
}

//: Vertex normals, area-weighted, matching what the Python side computes. They
//: are recalculated here rather than sent because the payload crosses the wire
//: once per frame of a drag, and normals are a third of it.
function sculptNormals(v, t) {
  const n = new Float32Array(v.length);
  for (let f = 0; f < t.length; f += 3) {
    const a = t[f]*3, b = t[f+1]*3, c = t[f+2]*3;
    const ux = v[b]-v[a], uy = v[b+1]-v[a+1], uz = v[b+2]-v[a+2];
    const wx = v[c]-v[a], wy = v[c+1]-v[a+1], wz = v[c+2]-v[a+2];
    // Unnormalised cross product: its length is twice the area, which is the
    // weighting we want.
    const nx = uy*wz - uz*wy, ny = uz*wx - ux*wz, nz = ux*wy - uy*wx;
    for (const base of [a, b, c]) {
      n[base] += nx; n[base+1] += ny; n[base+2] += nz;
    }
  }
  for (let i = 0; i < n.length; i += 3) {
    const len = Math.hypot(n[i], n[i+1], n[i+2]) || 1;
    n[i] /= len; n[i+1] /= len; n[i+2] /= len;
  }
  return n;
}

function sculptBuildBuffers() {
  if (!sculpt.mesh) return;
  const {vertices: v, triangles: t} = sculpt.mesh;
  const normals = sculptNormals(v, t);
  const count = t.length;
  const pos = new Float32Array(count*3), nrm = new Float32Array(count*3);
  const col = new Float32Array(count*3), mr = new Float32Array(count*3);
  const sel = new Float32Array(count), hov = new Float32Array(count);
  const rgb = hexToRgb(MATERIALS_SCULPT_COLOUR);
  const appearance = MATERIALS[MATERIALS_SCULPT_MATERIAL] || DEFAULT_MATERIAL;
  for (let i = 0; i < count; i++) {
    const src = t[i]*3, dst = i*3;
    pos[dst] = v[src]; pos[dst+1] = v[src+1]; pos[dst+2] = v[src+2];
    nrm[dst] = normals[src]; nrm[dst+1] = normals[src+1]; nrm[dst+2] = normals[src+2];
    col[dst] = rgb[0]; col[dst+1] = rgb[1]; col[dst+2] = rgb[2];
    mr[dst] = appearance[0]; mr[dst+1] = appearance[1]; mr[dst+2] = appearance[2];
  }
  if (!sculpt.buffers) {
    sculpt.buffers = {pos: gl.createBuffer(), nrm: gl.createBuffer(),
                      col: gl.createBuffer(), sel: gl.createBuffer(),
                      hover: gl.createBuffer(), mr: gl.createBuffer()};
  }
  upload(sculpt.buffers.pos, pos); upload(sculpt.buffers.nrm, nrm);
  upload(sculpt.buffers.col, col); upload(sculpt.buffers.mr, mr);
  upload(sculpt.buffers.sel, sel); upload(sculpt.buffers.hover, hov);
  sculpt.vertexCount = count;
}

//: Nearest triangle hit by the cursor ray, in world space. Möller-Trumbore over
//: the whole mesh: at the tens of thousands of triangles a sculpt runs to this
//: is well under a millisecond, and an acceleration structure would have to be
//: rebuilt after every stroke anyway.
function sculptRaycast(px, py) {
  if (!sculpt.mesh) return null;
  const {eye, dir} = rayFrom(px, py);
  const v = sculpt.mesh.vertices, t = sculpt.mesh.triangles;
  let best = Infinity, hit = null;
  for (let f = 0; f < t.length; f += 3) {
    const a = t[f]*3, b = t[f+1]*3, c = t[f+2]*3;
    const e1 = [v[b]-v[a], v[b+1]-v[a+1], v[b+2]-v[a+2]];
    const e2 = [v[c]-v[a], v[c+1]-v[a+1], v[c+2]-v[a+2]];
    const p = cross(dir, e2);
    const det = dot(e1, p);
    if (Math.abs(det) < 1e-12) continue;
    const inv = 1/det;
    const tv = [eye[0]-v[a], eye[1]-v[a+1], eye[2]-v[a+2]];
    const u = dot(tv, p)*inv;
    if (u < 0 || u > 1) continue;
    const q = cross(tv, e1);
    const w = dot(dir, q)*inv;
    if (w < 0 || u + w > 1) continue;
    const distance = dot(e2, q)*inv;
    if (distance > 1e-6 && distance < best) {
      best = distance;
      hit = [eye[0]+dir[0]*distance, eye[1]+dir[1]*distance, eye[2]+dir[2]*distance];
    }
  }
  return hit;
}

//: Face normal of the triangle nearest a world point, for orienting the brush
//: ring. Only the ring uses it — the deformation takes its normals from the
//: Python side, so an approximation here cannot affect the geometry.
function sculptSurfaceNormal(point) {
  if (!sculpt.mesh) return [0, 0, 1];
  const v = sculpt.mesh.vertices, t = sculpt.mesh.triangles;
  let best = Infinity, normal = [0, 0, 1];
  for (let f = 0; f < t.length; f += 3) {
    const a = t[f]*3;
    const d = (v[a]-point[0])**2 + (v[a+1]-point[1])**2 + (v[a+2]-point[2])**2;
    if (d >= best) continue;
    best = d;
    const b = t[f+1]*3, c = t[f+2]*3;
    normal = norm(cross(
      [v[b]-v[a], v[b+1]-v[a+1], v[b+2]-v[a+2]],
      [v[c]-v[a], v[c+1]-v[a+1], v[c+2]-v[a+2]]));
  }
  return normal;
}

async function sculptPost(payload) {
  const result = await api("/sculpt", payload);
  if (result && result.mesh) sculptSetMesh(result.mesh, result.origin_m);
  if (typeof result.operations === "number") sculpt.operations = result.operations;
  sculptStatus(result);
  return result;
}

//: Send the whole drag every time, not the new samples.
//:
//: A stroke freezes its vertex normals for its length, so painting a drag as
//: two operations produces a different surface from painting it as one. Sending
//: the accumulated path keeps the preview identical to what is finally
//: recorded. ``queued`` collapses the frames that arrive while a request is in
//: flight, so a fast drag sends the newest path rather than a backlog of stale
//: ones.
async function sculptFlush(preview) {
  if (!sculpt.stroke) return;
  if (sculpt.pending) { sculpt.queued = true; return; }
  sculpt.pending = true;
  try {
    await sculptPost({
      action: "stroke", name: sculpt.name, preview,
      operation: {
        id: sculpt.stroke.id, kind: "stroke", brush: sculpt.stroke.brush,
        samples: sculpt.stroke.samples.map(sculptToLocal),
        radius_m: sculpt.stroke.radius_m,
        strength: sculpt.stroke.strength, symmetry: sculpt.stroke.symmetry,
        direction: sculpt.stroke.direction || null,
      },
    });
    draw();
  } catch (err) {
    toast(String(err && err.message || err), "bad");
    sculpt.stroke = null;
  } finally {
    sculpt.pending = false;
    if (sculpt.queued && sculpt.stroke) { sculpt.queued = false; sculptFlush(true); }
  }
}

function sculptBeginStroke(point) {
  sculpt.stroke = {
    id: `s${sculpt.operations}_${Date.now().toString(36)}`,
    brush: sculpt.brush, samples: [point],
    radius_m: sculpt.radius_m,
    // Alt inverts, the way every sculpting tool does: carve with the same
    // brush rather than hunting for a second one.
    strength: sculpt.invert ? -sculpt.strength : sculpt.strength,
    symmetry: sculpt.symmetry.slice(),
    direction: sculpt.brush === "grab" ? [0, 0, 0] : null,
  };
}

async function sculptEndStroke() {
  if (!sculpt.stroke) return;
  const stroke = sculpt.stroke;
  if (stroke.samples.length === 0) { sculpt.stroke = null; return; }
  await sculptFlush(false);
  sculpt.stroke = null;
  await refresh();
}

function sculptStatus(result) {
  const el = $("sculptStatus");
  if (!el) return;
  if (!sculpt.active) { el.textContent = "no sculpt open"; return; }
  const tris = result && result.triangles;
  el.textContent =
    `${sculpt.name} · ${sculpt.operations} ops` +
    (tris ? ` · ${tris.toLocaleString()} triangles` : "");
}

function partVisible(inst) {
  // While a sculpt is open the live mesh is drawn from its own buffers, so the
  // committed instance has to step aside or the two z-fight along every face.
  if (sculpt.active && inst && inst.part_id === sculpt.name) return false;
  if (!inst) return false;
  if (hidden.has(inst.instance_id)) return false;
  if (isolated && inst.instance_id !== isolated) return false;
  return true;
}
function portId(port) {
  return typeof port === "string" ? port : port.id;
}
function portList(inst) {
  return (inst && inst.ports) ? inst.ports : [];
}
function guessMateIntent(childKind, parentKind) {
  const shafty = new Set(["shaft", "clearance_hole"]);
  const holey = new Set(["bore", "clearance_hole", "tapped_hole"]);
  if (shafty.has(childKind) && holey.has(parentKind)) return "insert";
  if (childKind === "bore" && parentKind === "shaft") return "concentric";
  if (parentKind === "tslot" || childKind === "tslot") return "slide";
  if (childKind === "face" && parentKind === "face") return "flush";
  if (childKind === "bolt_pattern" || parentKind === "bolt_pattern") return "flush";
  return "flush";
}
function decodeSceneAsset(buffer) {
  // FSC1: quantized positions, signed normals, and indexed triangles. The
  // server keeps the source/BREP path separate; this is only a fast GPU upload
  // representation for the viewport.
  const view = new DataView(buffer);
  let offset = 0;
  const magic = String.fromCharCode(
    view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3)
  );
  if (magic !== "FSC1") throw new Error("unsupported scene asset format");
  offset = 4;
  const chunkCount = view.getUint32(offset, true); offset += 4;
  const text = new TextDecoder();
  const solids = [];
  for (let chunk = 0; chunk < chunkCount; chunk++) {
    const vertexCount = view.getUint32(offset, true); offset += 4;
    const indexCount = view.getUint32(offset, true); offset += 4;
    const indexWidth = view.getUint8(offset); offset += 1;
    const normalFlag = view.getUint8(offset); offset += 1;
    const materialLength = view.getUint16(offset, true); offset += 2;
    const low = [view.getFloat32(offset, true), view.getFloat32(offset + 4, true),
      view.getFloat32(offset + 8, true)];
    const high = [view.getFloat32(offset + 12, true), view.getFloat32(offset + 16, true),
      view.getFloat32(offset + 20, true)];
    offset += 24;
    const color = [view.getUint8(offset), view.getUint8(offset + 1), view.getUint8(offset + 2)];
    offset += 3;
    const material = text.decode(new Uint8Array(buffer, offset, materialLength));
    offset += materialLength;
    const span = [high[0] - low[0], high[1] - low[1], high[2] - low[2]];
    const vertices = new Array(vertexCount);
    for (let index = 0; index < vertexCount; index++) {
      vertices[index] = [0, 1, 2].map((axis) => {
        const value = view.getUint16(offset, true); offset += 2;
        return low[axis] + (value / 65535) * span[axis];
      });
    }
    const normals = [];
    if (normalFlag) {
      for (let index = 0; index < vertexCount; index++) {
        normals.push([0, 1, 2].map(() => {
          const value = view.getInt16(offset, true); offset += 2;
          return value / 32767;
        }));
      }
    }
    const triangles = [];
    for (let index = 0; index < indexCount; index += 3) {
      const readIndex = () => {
        const value = indexWidth === 2
          ? view.getUint16(offset, true)
          : view.getUint32(offset, true);
        offset += indexWidth;
        return value;
      };
      triangles.push([readIndex(), readIndex(), readIndex()]);
    }
    solids.push({
      color_hex: `#${color.map((value) => value.toString(16).padStart(2, "0")).join("")}`,
      material, vertices, normals, triangles,
    });
  }
  return solids;
}

async function hydrateSceneAssets(manifest) {
  const pending = (manifest.instances || []).filter((item) => item.asset_pending);
  await Promise.all(pending.map(async (instance) => {
    try {
      // The epoch is a cache key, not a parameter: assets are served
      // `immutable` for a year and revision restarts at zero every server
      // start, so without it a browser happily reuses geometry cached for a
      // different design that happened to reach the same revision number.
      const query = `?instance_id=${encodeURIComponent(instance.instance_id)}`
        + `&revision=${manifest.revision}`
        + `&epoch=${encodeURIComponent(manifest.asset_epoch || "0")}`;
      const response = await fetch(`/api/scene-asset${query}`, { cache: "force-cache" });
      if (!response.ok) throw new Error(`asset ${response.status}`);
      instance.solids = decodeSceneAsset(await response.arrayBuffer());
      instance.display_source = "display_mesh";
    } catch (error) {
      // The manifest already contains a usable proxy; a failed visual upgrade
      // must not make the editable design unavailable.
      console.warn("display asset unavailable", instance.instance_id, error);
    }
  }));
}

function cableSolids(route) {
  const solids = [];
  const radius = route.outside_diameter_m / 2;
  const path = route.points_m;
  if (!(radius > 0)) return solids;
  for (let i = 1; i < path.length; i++) {
    const start = path[i-1], end = path[i], direction = sub(end, start);
    if (Math.hypot(...direction) < 1e-8) continue;
    const axis = norm(direction);
    const side = norm(cross(axis, Math.abs(axis[2]) < .9 ? [0,0,1] : [0,1,0]));
    const up = cross(axis, side);
    const vertices = [], normals = [], triangles = [];
    for (let j = 0; j < 12; j++) {
      const angle = j * Math.PI / 6;
      const normal = add(scale(side, Math.cos(angle)), scale(up, Math.sin(angle)));
      const offset = scale(normal, radius);
      vertices.push(add(start, offset), add(end, offset));
      normals.push(normal, normal);
      const a = j * 2, b = ((j + 1) % 12) * 2;
      triangles.push([a,b,b+1], [a,b+1,a+1]);
    }
    solids.push({ vertices, normals, triangles, color_hex: "#303A45", material: "polymer" });
  }
  return solids;
}

// The H02 CAD model uses a single box. Draw a lens at its optical port
// without changing the checked assembly geometry or the camera specification.
function cameraLensSolid(instance) {
  if (instance.part_id !== "betafpv_h02_aio_camera_25mw") return null;
  const lens = instance.ports?.find(port => port.id === "lens");
  if (!lens || !instance.position_m) return null;
  const direction = sub(lens.origin_m, instance.position_m);
  if (Math.hypot(...direction) < 1e-8) return null;
  const axis = norm(direction);
  const side = norm(cross(axis, Math.abs(axis[2]) < 0.9 ? [0, 0, 1] : [0, 1, 0]));
  const up = cross(axis, side);
  const vertices = [add(lens.origin_m, scale(axis, 0.00065))];
  const normals = [axis];
  const triangles = [];
  const segments = 32;
  const radius = 0.0033;
  for (let j = 0; j < segments; j++) {
    const angle = j * 2 * Math.PI / segments;
    const radial = add(scale(side, Math.cos(angle)), scale(up, Math.sin(angle)));
    vertices.push(add(add(lens.origin_m, scale(axis, 0.0001)), scale(radial, radius)));
    normals.push(norm(add(axis, scale(radial, 0.33))));
    triangles.push([0, j + 1, (j + 1) % segments + 1]);
  }
  return { vertices, normals, triangles, material: "optical glass", color_hex: "#192431" };
}

function buildBuffers() {
  const pos=[], nrm=[], col=[], sel=[], hover=[], mr=[];
  const edgePos=[], edgeCol=[];
  instanceRanges = {};
  edgeInstanceRanges = {};
  curveInstances = [];
  const pushInstance = (inst, opts) => {
    if (!opts.ghost && !opts.cable && !partVisible(inst)) return;
    if (!opts.ghost && curveRendering && inst.curve_surface) {
      curveInstances.push(inst);
    }
    const isSel = !opts.ghost && inst.instance_id === selected ? 1 : 0;
    const isHover = (!opts.ghost && !isSel && inst.instance_id === hovered) ? 1 : 0;
    const rangeStart = pos.length/3;
    const edgeStart = edgePos.length/3;
    const role = opts.role || "";
    const lens = cameraLensSolid(inst);
    const solids = inst.solids || [];
    for (const solid of (lens ? [...solids, lens] : solids)) {
      let rgb = hexToRgb(solid.color_hex);
      if (opts.ghost) {
        if (role === "removed") rgb = [0.85, 0.35, 0.30].map((c) => c * 0.55);
        else if (role === "added") rgb = rgb.map((c) => c * 0.85);
        else rgb = [0.90, 0.72, 0.28].map((c) => c * 0.55);
      }
      const [metal, rough, surface] =
        MATERIALS[solid.material] || DEFAULT_MATERIAL;
      const smooth = solid.normals && solid.normals.length === solid.vertices.length;
      for (const tri of solid.triangles) {
        const a=solid.vertices[tri[0]], b=solid.vertices[tri[1]],
              c=solid.vertices[tri[2]];
        const flat = smooth ? null : norm(cross(sub(b,a), sub(c,a)));
        for (let k = 0; k < 3; k++) {
          const v = [a,b,c][k];
          const n = smooth ? solid.normals[tri[k]] : flat;
          pos.push(v[0],v[1],v[2]); nrm.push(n[0],n[1],n[2]);
          col.push(rgb[0],rgb[1],rgb[2]); sel.push(isSel); hover.push(isHover);
          mr.push(opts.ghost ? 0.0 : metal, opts.ghost ? 0.85 : rough, surface);
        }
      }
      // Edges are drawn for collision proxies too. Gating them on
      // display_mesh meant a scene like linear-axis — where the endstop, PSU,
      // driver and controller are all proxies — had four parts with no
      // silhouette at all, which is most of what made the assembly read as one
      // grey mass. A proxy's edges are the edges of the box it actually is;
      // display_source still reports which it was, so nothing is claimed.
      if (!opts.ghost && !opts.cable) {
        const edges = featureEdgeSegments(solid);
        const dim = (selected && !isSel) ? 0.52 : 1.0;
        for (let i = 0; i < edges.col.length; i++) edges.col[i] *= dim;
        edgePos.push(...edges.pos);
        edgeCol.push(...edges.col);
      }
    }
    if (!opts.ghost && !opts.cable) {
      instanceRanges[inst.instance_id] =
        {start: rangeStart, count: pos.length/3 - rangeStart};
      edgeInstanceRanges[inst.instance_id] =
        {start: edgeStart, count: edgePos.length/3 - edgeStart};
    }
  };
  const fullReplace = !!(ghostScene && ghostScene.full_replace);
  if (scene && !scene.empty && !fullReplace) {
    for (const inst of scene.instances) pushInstance(inst, {ghost: false});
    if ($("btnCablePaths").getAttribute("aria-pressed") === "true") {
      for (const route of scene.cable_polylines || []) {
        pushInstance({instance_id: route.id, solids: cableSolids(route)}, {cable: true});
      }
    }
  }
  if (ghostScene) {
    if (!fullReplace) {
      for (const inst of ghostScene.before_ghosts || []) {
        pushInstance(inst, {ghost: true, role: inst.ghost_role || "removed"});
      }
    }
    for (const inst of ghostScene.after_ghosts || []) {
      const role = inst.ghost_role || "added";
      if (fullReplace) {
        // Whole-machine proposals (serial-arm codesign) replace the live
        // demo. Draw the candidate as the scene, dress colours included —
        // not a green overlay on the parts that are about to go away.
        pushInstance(inst, {ghost: false});
      } else if (role === "added") {
        pushInstance(inst, {ghost: true, role: "added"});
      }
    }
  }
  vertexCount = pos.length/3;
  featureEdgeCount = edgePos.length/3;
  // Kept so a simulated frame can be applied by transforming the drawn
  // geometry, rather than asking the server for a new mesh 30 times a second.
  basePositions = new Float32Array(pos);
  baseNormals = new Float32Array(nrm);
  livePositions = new Float32Array(pos);
  liveNormals = new Float32Array(nrm);
  baseEdgePositions = new Float32Array(edgePos);
  liveEdgePositions = new Float32Array(edgePos);
  upload(solidBuffers.pos, pos);
  upload(solidBuffers.nrm, nrm);
  upload(solidBuffers.col, col);
  upload(solidBuffers.sel, sel);
  upload(solidBuffers.hover, hover);
  upload(solidBuffers.mr, mr);
  if (featureEdgeBuffers) {
    upload(featureEdgeBuffers.pos, edgePos);
    upload(featureEdgeBuffers.col, edgeCol);
  }
  // Hover/select rebuilds selection colours from the design pose. Re-apply the
  // live sim frame so playback does not snap back while the playbar is open.
  if (sim && sim.frames && sim.frames.length) {
    applyFrame(playFrame);
  }
}

// ---------------------------------------------------------- playback
// Pose-only playback: mesh stays resident; each frame ships sparse 3x4
// deltas for movers only. Vertex math + bufferSubData touch those ranges.
// Between discrete MuJoCo samples the client interpolates so 20 Hz feels
// continuous. Contact markers and joint ticks ride the live pose.
let simDirtyIds = new Set();
let playLoop = false;
let playTimeS = 0;
let simContacts = [];
function _restoreInstanceCpu(id) {
  const range = instanceRanges[id];
  if (range && basePositions && livePositions) {
    const start = range.start * 3, end = start + range.count * 3;
    livePositions.set(basePositions.subarray(start, end), start);
    liveNormals.set(baseNormals.subarray(start, end), start);
  }
  const edgeRange = edgeInstanceRanges[id];
  if (edgeRange && baseEdgePositions && liveEdgePositions) {
    const start = edgeRange.start * 3, end = start + edgeRange.count * 3;
    liveEdgePositions.set(baseEdgePositions.subarray(start, end), start);
  }
}
function _transformInstanceCpu(id, m) {
  const range = instanceRanges[id];
  if (range) {
    const end = (range.start + range.count) * 3;
    for (let i = range.start * 3; i < end; i += 3) {
      const x = basePositions[i], y = basePositions[i+1], z = basePositions[i+2];
      livePositions[i]   = m[0]*x + m[1]*y + m[2]*z + m[9];
      livePositions[i+1] = m[3]*x + m[4]*y + m[5]*z + m[10];
      livePositions[i+2] = m[6]*x + m[7]*y + m[8]*z + m[11];
      const nx = baseNormals[i], ny = baseNormals[i+1], nz = baseNormals[i+2];
      liveNormals[i]   = m[0]*nx + m[1]*ny + m[2]*nz;
      liveNormals[i+1] = m[3]*nx + m[4]*ny + m[5]*nz;
      liveNormals[i+2] = m[6]*nx + m[7]*ny + m[8]*nz;
    }
  }
  const edgeRange = edgeInstanceRanges[id];
  if (edgeRange && liveEdgePositions && baseEdgePositions) {
    const end = (edgeRange.start + edgeRange.count) * 3;
    for (let i = edgeRange.start * 3; i < end; i += 3) {
      const x = baseEdgePositions[i], y = baseEdgePositions[i+1],
            z = baseEdgePositions[i+2];
      liveEdgePositions[i]   = m[0]*x + m[1]*y + m[2]*z + m[9];
      liveEdgePositions[i+1] = m[3]*x + m[4]*y + m[5]*z + m[10];
      liveEdgePositions[i+2] = m[6]*x + m[7]*y + m[8]*z + m[11];
    }
  }
}
function _lerpDelta(a, b, u) {
  if (!a) return b;
  if (!b) return a;
  const out = new Array(12);
  for (let i = 0; i < 12; i++) out[i] = a[i] + (b[i] - a[i]) * u;
  return out;
}
function _blendDeltas(a, b, u) {
  const keys = new Set([...Object.keys(a || {}), ...Object.keys(b || {})]);
  const out = {};
  for (const id of keys) out[id] = _lerpDelta((a || {})[id], (b || {})[id], u);
  return out;
}
function _frameAtTime(t) {
  const frames = sim.frames;
  if (!frames.length) return null;
  if (t <= frames[0].t) return { index: 0, u: 0, a: frames[0], b: frames[0] };
  const last = frames.length - 1;
  if (t >= frames[last].t) return { index: last, u: 0, a: frames[last], b: frames[last] };
  let lo = 0, hi = last;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].t <= t) lo = mid; else hi = mid;
  }
  const a = frames[lo], b = frames[hi];
  const span = Math.max(1e-9, b.t - a.t);
  return { index: lo, u: (t - a.t) / span, a, b };
}
function _applyDeltas(deltas) {
  const moving = Object.keys(deltas);
  const partial = !!(sim.sparse && moving.length <= 8);
  if (partial) {
    for (const id of simDirtyIds) {
      if (!deltas[id]) _restoreInstanceCpu(id);
    }
    for (const [id, m] of Object.entries(deltas)) _transformInstanceCpu(id, m);
    const touched = new Set([...moving, ...simDirtyIds]);
    for (const id of touched) {
      const range = instanceRanges[id];
      if (!range) continue;
      const start = range.start * 3, count = range.count * 3;
      const srcPos = deltas[id] ? livePositions : basePositions;
      const srcNrm = deltas[id] ? liveNormals : baseNormals;
      gl.bindBuffer(gl.ARRAY_BUFFER, solidBuffers.pos);
      gl.bufferSubData(gl.ARRAY_BUFFER, start * 4, srcPos.subarray(start, start + count));
      gl.bindBuffer(gl.ARRAY_BUFFER, solidBuffers.nrm);
      gl.bufferSubData(gl.ARRAY_BUFFER, start * 4, srcNrm.subarray(start, start + count));
    }
    if (featureEdgeBuffers && liveEdgePositions && featureEdgeCount) {
      for (const id of touched) {
        const range = edgeInstanceRanges[id];
        if (!range || !baseEdgePositions) continue;
        const start = range.start * 3, count = range.count * 3;
        const src = deltas[id] ? liveEdgePositions : baseEdgePositions;
        gl.bindBuffer(gl.ARRAY_BUFFER, featureEdgeBuffers.pos);
        gl.bufferSubData(gl.ARRAY_BUFFER, start * 4, src.subarray(start, start + count));
      }
    }
  } else {
    livePositions.set(basePositions);
    liveNormals.set(baseNormals);
    if (liveEdgePositions && baseEdgePositions) {
      liveEdgePositions.set(baseEdgePositions);
    }
    for (const [id, m] of Object.entries(deltas)) _transformInstanceCpu(id, m);
    gl.bindBuffer(gl.ARRAY_BUFFER, solidBuffers.pos);
    gl.bufferData(gl.ARRAY_BUFFER, livePositions, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, solidBuffers.nrm);
    gl.bufferData(gl.ARRAY_BUFFER, liveNormals, gl.DYNAMIC_DRAW);
    if (featureEdgeBuffers && liveEdgePositions && featureEdgeCount) {
      gl.bindBuffer(gl.ARRAY_BUFFER, featureEdgeBuffers.pos);
      gl.bufferData(gl.ARRAY_BUFFER, liveEdgePositions, gl.DYNAMIC_DRAW);
    }
  }
  simDirtyIds = new Set(moving);
}
function _syncJointUi(joints) {
  if (!joints) return;
  for (const [id, value] of Object.entries(joints)) {
    const axis = jointAxes.find((a) => a.instance_id === id);
    if (!axis) continue;
    const shown = axis.si_unit === "m" ? value * 1000 : value * 180 / Math.PI;
    const label = $(`jv_${id}`);
    if (label) label.textContent = `${shown.toFixed(2)} ${axis.unit}`;
    const slider = document.querySelector(`[data-joint="${id}"]`);
    if (slider && document.activeElement !== slider) {
      slider.value = String(shown);
    }
  }
}
function _lerpJoints(a, b, u) {
  const keys = new Set([...Object.keys(a || {}), ...Object.keys(b || {})]);
  const out = {};
  for (const id of keys) {
    const av = (a || {})[id], bv = (b || {})[id];
    if (av === undefined) out[id] = bv;
    else if (bv === undefined) out[id] = av;
    else out[id] = av + (bv - av) * u;
  }
  return out;
}
function applyPoseAtTime(t, {scrubIndex = null} = {}) {
  if (!sim || !basePositions || !sim.frames.length) return;
  const span = _frameAtTime(t);
  if (!span) return;
  const deltas = span.u < 1e-6
    ? (span.a.deltas || {})
    : _blendDeltas(span.a.deltas, span.b.deltas, span.u);
  _applyDeltas(deltas);
  const joints = span.u < 1e-6
    ? span.a.joints
    : _lerpJoints(span.a.joints, span.b.joints, span.u);
  _syncJointUi(joints);
  // Contacts snap to the nearer sample — interpolated positions would lie.
  simContacts = (span.u < 0.5 ? span.a.contacts : span.b.contacts) || [];
  playTimeS = t;
  playFrame = scrubIndex !== null ? scrubIndex : span.index;
  const scrub = Math.max(0, Math.min(
    sim.frames.length - 1,
    scrubIndex !== null ? scrubIndex : Math.round(span.index + span.u)
  ));
  $("scrub").value = scrub;
  $("playTime").textContent = `${t.toFixed(2)} s`;
  const hit = $("playContacts");
  if (hit) {
    hit.textContent = simContacts.length
      ? `${simContacts.length} contact${simContacts.length === 1 ? "" : "s"}`
      : "";
  }
  draw();
}
function applyFrame(index) {
  if (!sim || !sim.frames.length) return;
  const i = Math.max(0, Math.min(index, sim.frames.length - 1));
  applyPoseAtTime(sim.frames[i].t, {scrubIndex: i});
}
function restoreDesignPose() {
  if (!basePositions) return;
  simDirtyIds = new Set();
  simContacts = [];
  gl.bindBuffer(gl.ARRAY_BUFFER, solidBuffers.pos);
  gl.bufferData(gl.ARRAY_BUFFER, basePositions, gl.DYNAMIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, solidBuffers.nrm);
  gl.bufferData(gl.ARRAY_BUFFER, baseNormals, gl.DYNAMIC_DRAW);
  if (featureEdgeBuffers && baseEdgePositions && featureEdgeCount) {
    gl.bindBuffer(gl.ARRAY_BUFFER, featureEdgeBuffers.pos);
    gl.bufferData(gl.ARRAY_BUFFER, baseEdgePositions, gl.DYNAMIC_DRAW);
  }
  draw();
}
function playTick(now) {
  if (!playing || !sim) return;
  if (!lastPlayTick) lastPlayTick = now;
  const dt = Math.min(0.05, (now - lastPlayTick) / 1000);
  lastPlayTick = now;
  const endT = sim.frames[sim.frames.length - 1].t;
  playTimeS += dt;
  if (playTimeS >= endT) {
    if (playLoop && endT > 0) {
      playTimeS = playTimeS % endT;
    } else {
      playTimeS = endT;
      applyPoseAtTime(playTimeS);
      setPlaying(false);
      return;
    }
  }
  applyPoseAtTime(playTimeS);
  requestAnimationFrame(playTick);
}
function setPlaying(state) {
  playing = state;
  $("btnPlay").innerHTML = state ? "&#10074;&#10074;" : "&#9654;";
  if (state) { lastPlayTick = 0; requestAnimationFrame(playTick); }
}
function setPlayLoop(state) {
  playLoop = state;
  $("btnLoop").classList.toggle("on", state);
}
function closeSim() {
  setPlaying(false); sim = null; playFrame = 0; playTimeS = 0;
  simContacts = [];
  $("playbar").hidden = true;
  const hit = $("playContacts");
  if (hit) hit.textContent = "";
  restoreDesignPose();
}
function jointTargetSi(el) {
  const display = Number(el.value);
  return el.dataset.si === "m" ? display / 1000 : display * Math.PI / 180;
}
async function runSimulation(mode) {
  const targets = {};
  document.querySelectorAll("[data-joint]").forEach((el) => {
    targets[el.dataset.joint] = jointTargetSi(el);
  });
  if (mode === "drive" && !Object.keys(targets).length) {
    toast("Mate a prismatic or revolute joint first", "warn");
    return;
  }
  await guard(async () => {
    const result = await api("/simulate-motion", {
      mode,
      targets,
      duration_s: 2.5,
      frame_rate: 20,
      profile: "smooth",
      auto_stroke: true,
    });
    simDirtyIds = new Set();
    simContacts = [];
    sim = result;
    playFrame = 0;
    playTimeS = 0;
    $("playbar").hidden = false;
    $("scrub").max = String(Math.max(0, result.frames.length - 1));
    const contactFrames = (result.frames || []).filter(
      (f) => f.contacts && f.contacts.length
    ).length;
    const bits = [`${result.frames.length} frames`, `MuJoCo ${result.backend_version}`];
    if (mode === "drive") {
      bits.push(result.profile || "smooth");
      if (result.auto_stroked) bits.push("auto stroke");
      bits.push(result.tracked
        ? "tracked"
        : `error ${formatTrackingError(result.max_error)}`);
    }
    bits.push(result.settled ? "settled" : "still moving");
    if (contactFrames) bits.push(`${contactFrames} hit frames`);
    else if (result.self_collisions) bits.push(`${result.self_collisions} contacts`);
    if (result.sparse) bits.push("sparse");
    $("playInfo").textContent = bits.join(" · ");
    const simBox = $("simResults");
    if (simBox) {
      simBox.innerHTML = `<div class="wb-row"><span class="pill pass">SIM</span>
        <span>${esc(mode)} · ${esc(bits.join(" · "))}</span>
        <span class="meta">${result.frames.length}f</span></div>`;
      setWorkbenchTab("sim", false);
    }
    applyFrame(0);
    setPlaying(true);
  });
}
function formatTrackingError(maxError) {
  const err = Number(maxError) || 0;
  const kinds = new Set(jointAxes.map((a) => a.si_unit));
  if (kinds.size === 1 && kinds.has("rad")) {
    return `${(err * 180 / Math.PI).toFixed(2)} deg`;
  }
  return `${(err * 1000).toFixed(2)} mm`;
}

// ------------------------------------------------------- grid + gizmo
function gridSpacing() {
  // Spacing follows zoom so the grid stays a usable ruler at every scale. The
  // lines themselves are drawn procedurally by the ground shader.
  const raw = dist/12;
  const magnitude = Math.pow(10, Math.floor(Math.log10(raw)));
  const minor = [1,2,5,10].map(m => m*magnitude)
    .find(v => v >= raw) || magnitude*10;
  return {minor, major: minor*10};
}
function gizmoLines(origin) {
  if (!origin) return {pos:[], col:[]};
  const pos = [], col = [];
  const len = dist*0.13;
  const axes = [
    [[1,0,0], [1.0,0.42,0.38]],
    [[0,1,0], [0.36,0.82,0.45]],
    [[0,0,1], [0.42,0.62,1.0]],
  ];
  const push = (a,b,c) => {
    pos.push(a[0],a[1],a[2], b[0],b[1],b[2]);
    col.push(c[0],c[1],c[2], c[0],c[1],c[2]);
  };
  if (mode === "move") {
    for (const [axis, colour] of axes) {
      const tip = add(origin, scale(axis, len));
      push(origin, tip, colour);
      // Arrow head as a short cross at the tip.
      const side = norm(cross(axis, [0.3,0.5,0.8]));
      const back = add(origin, scale(axis, len*0.86));
      push(tip, add(back, scale(side, len*0.06)), colour);
      push(tip, add(back, scale(side, -len*0.06)), colour);
    }
  } else {
    const steps = 64;
    for (const [axis, colour] of axes) {
      const u = norm(cross(axis, Math.abs(axis[2])>0.9 ? [1,0,0] : [0,0,1]));
      const v = cross(axis, u);
      for (let i = 0; i < steps; i++) {
        const t0 = 2*Math.PI*i/steps, t1 = 2*Math.PI*(i+1)/steps;
        const p0 = add(origin, add(scale(u, len*Math.cos(t0)),
                                   scale(v, len*Math.sin(t0))));
        const p1 = add(origin, add(scale(u, len*Math.cos(t1)),
                                   scale(v, len*Math.sin(t1))));
        push(p0, p1, colour);
      }
    }
  }
  return {pos, col};
}
let jointAxes = [];
function jointAxisLines() {
  if (!jointAxes.length) return {pos:[], col:[]};
  const pos = [], col = [];
  const colour = [0.35, 0.82, 0.78];
  const tickColour = [1.0, 0.86, 0.35];
  let jointsNow = null;
  if (sim && sim.frames && sim.frames.length) {
    const span = _frameAtTime(playTimeS);
    if (span) {
      jointsNow = span.u < 1e-6
        ? span.a.joints
        : _lerpJoints(span.a.joints, span.b.joints, span.u);
    }
  }
  for (const axis of jointAxes) {
    if (!axis.origin_m || !axis.direction) continue;
    const dir = norm(axis.direction);
    // Travel length in metres when prismatic; otherwise a short hinge mark.
    let half = dist * 0.22;
    if (axis.kind === "prismatic" && axis.si_unit === "m") {
      const travel = Math.abs(Number(axis.upper) - Number(axis.lower)) / 1000;
      if (Number.isFinite(travel) && travel > 0) half = Math.max(travel * 0.55, dist * 0.08);
    }
    const a = add(axis.origin_m, scale(dir, -half));
    const b = add(axis.origin_m, scale(dir, half));
    pos.push(a[0],a[1],a[2], b[0],b[1],b[2]);
    col.push(colour[0],colour[1],colour[2], colour[0],colour[1],colour[2]);
    // Seat tick at the design origin.
    const side = norm(cross(dir, Math.abs(dir[2]) > 0.9 ? [1,0,0] : [0,0,1]));
    const tick = dist * 0.018;
    const t0 = add(axis.origin_m, scale(side, tick));
    const t1 = add(axis.origin_m, scale(side, -tick));
    pos.push(t0[0],t0[1],t0[2], t1[0],t1[1],t1[2]);
    col.push(colour[0],colour[1],colour[2], colour[0],colour[1],colour[2]);
    // Live pose marker: where the joint is during playback / scrub.
    if (jointsNow && jointsNow[axis.instance_id] !== undefined) {
      const designSi = axis.si_unit === "m"
        ? Number(axis.pose) / 1000
        : Number(axis.pose) * Math.PI / 180;
      const live = jointsNow[axis.instance_id];
      const along = axis.kind === "prismatic" ? (live - designSi) : 0;
      const mark = axis.kind === "prismatic"
        ? add(axis.origin_m, scale(dir, along))
        : axis.origin_m;
      const arm = dist * 0.028;
      if (axis.kind === "prismatic") {
        const m0 = add(mark, scale(side, arm));
        const m1 = add(mark, scale(side, -arm));
        pos.push(m0[0],m0[1],m0[2], m1[0],m1[1],m1[2]);
        col.push(tickColour[0],tickColour[1],tickColour[2],
                 tickColour[0],tickColour[1],tickColour[2]);
      } else {
        // Revolute: short radial arm that rotates with the joint value.
        const ang = live - designSi;
        const c = Math.cos(ang), s = Math.sin(ang);
        const k = dir;
        const rotated = [
          side[0]*c + (k[1]*side[2]-k[2]*side[1])*s + k[0]*(k[0]*side[0]+k[1]*side[1]+k[2]*side[2])*(1-c),
          side[1]*c + (k[2]*side[0]-k[0]*side[2])*s + k[1]*(k[0]*side[0]+k[1]*side[1]+k[2]*side[2])*(1-c),
          side[2]*c + (k[0]*side[1]-k[1]*side[0])*s + k[2]*(k[0]*side[0]+k[1]*side[1]+k[2]*side[2])*(1-c),
        ];
        const tip = add(mark, scale(norm(rotated), arm * 1.6));
        pos.push(mark[0],mark[1],mark[2], tip[0],tip[1],tip[2]);
        col.push(tickColour[0],tickColour[1],tickColour[2],
                 tickColour[0],tickColour[1],tickColour[2]);
      }
    }
  }
  return {pos, col};
}
//: The brush ring, drawn on the surface at the true brush radius so the size
//: on screen is the size of the effect. A fixed-pixel cursor would lie about
//: reach the moment the camera moves.
function sculptCursorLines() {
  if (!sculpt.active || !sculpt.cursor) return {pos:[], col:[]};
  const [centre, normal] = sculpt.cursor;
  // Any two axes spanning the tangent plane will do; pick the one least
  // parallel to the normal so the basis never degenerates.
  const reference = Math.abs(normal[2]) > 0.9 ? [0,1,0] : [0,0,1];
  const u = norm(cross(normal, reference));
  const v = cross(normal, u);
  const pos = [], col = [];
  const colour = sculpt.invert ? [1.0, 0.45, 0.35] : [0.45, 0.85, 1.0];
  const steps = 48;
  for (let i = 0; i < steps; i++) {
    for (const step of [i, (i + 1) % steps]) {
      const angle = step * 2 * Math.PI / steps;
      const c = Math.cos(angle) * sculpt.radius_m;
      const s = Math.sin(angle) * sculpt.radius_m;
      // Lifted a hair along the normal so it is not buried in the surface.
      const lift = sculpt.radius_m * 0.02;
      pos.push(centre[0] + u[0]*c + v[0]*s + normal[0]*lift,
               centre[1] + u[1]*c + v[1]*s + normal[1]*lift,
               centre[2] + u[2]*c + v[2]*s + normal[2]*lift);
      col.push(colour[0], colour[1], colour[2]);
    }
  }
  return {pos, col};
}
function contactMarkerLines() {
  if (!simContacts || !simContacts.length) return {pos:[], col:[]};
  const pos = [], col = [];
  const colour = [1.0, 0.42, 0.28];
  const arm = Math.max(dist * 0.02, 0.004);
  for (const hit of simContacts) {
    const p = hit.pos_m;
    if (!p || p.length < 3) continue;
    // Three-axis cross at the contact point.
    const axes = [[arm,0,0],[0,arm,0],[0,0,arm]];
    for (const a of axes) {
      pos.push(p[0]-a[0], p[1]-a[1], p[2]-a[2],
               p[0]+a[0], p[1]+a[1], p[2]+a[2]);
      col.push(colour[0],colour[1],colour[2], colour[0],colour[1],colour[2]);
    }
  }
  return {pos, col};
}
function measureLines() {
  const colour = [0.45, 0.82, 0.95];
  const pos = [], col = [];
  const push = (a, b) => {
    pos.push(a[0],a[1],a[2], b[0],b[1],b[2]);
    col.push(colour[0],colour[1],colour[2], colour[0],colour[1],colour[2]);
  };
  const pair = measurePair || (measureFrom && selected && measureFrom !== selected
    ? {a: measureFrom, b: selected} : null);
  if (!pair || !scene || scene.empty) return {pos, col};
  const a = scene.instances.find((i) => i.instance_id === pair.a);
  const b = scene.instances.find((i) => i.instance_id === pair.b);
  if (!a || !b) return {pos, col};
  push(a.position_m, b.position_m);
  return {pos, col};
}
function portConnectorLines() {
  // Onshape-style mate connectors: short outward axis on each port of the
  // selected part (always) and every part while mating.
  const pos = [], col = [];
  if (!scene || scene.empty) return {pos, col};
  const colour = [0.95, 0.72, 0.22];
  const pickColour = [0.20, 0.95, 0.55];
  const len = Math.max(dist * 0.035, 0.004);
  const showAll = mode === "mate";
  for (const inst of scene.instances) {
    if (!partVisible(inst)) continue;
    if (!showAll && inst.instance_id !== selected) continue;
    for (const port of portList(inst)) {
      if (typeof port === "string" || !port.origin_m || !port.z_axis) continue;
      const origin = port.origin_m;
      const tip = add(origin, scale(norm(port.z_axis), len));
      const picked = mateFrom
        && mateFrom.instance_id === inst.instance_id
        && mateFrom.port_id === port.id;
      const rgb = picked ? pickColour : colour;
      pos.push(origin[0],origin[1],origin[2], tip[0],tip[1],tip[2]);
      col.push(rgb[0],rgb[1],rgb[2], rgb[0],rgb[1],rgb[2]);
      // Cross tick so the connector reads as a seat, not a free vector.
      const side = norm(cross(norm(port.z_axis),
        Math.abs(port.z_axis[2]) > 0.9 ? [1,0,0] : [0,0,1]));
      const tick = len * 0.28;
      const t0 = add(origin, scale(side, tick));
      const t1 = add(origin, scale(side, -tick));
      pos.push(t0[0],t0[1],t0[2], t1[0],t1[1],t1[2]);
      col.push(rgb[0],rgb[1],rgb[2], rgb[0],rgb[1],rgb[2]);
    }
  }
  return {pos, col};
}
function mateGhostLines() {
  const pos = [], col = [];
  if (mode !== "mate" || !mateFrom || !hoveredPort) return {pos, col};
  const a = mateFrom.origin_m;
  const b = hoveredPort.origin_m;
  if (!a || !b) return {pos, col};
  const rgb = [0.35, 0.85, 0.95];
  pos.push(a[0],a[1],a[2], b[0],b[1],b[2]);
  col.push(rgb[0],rgb[1],rgb[2], rgb[0],rgb[1],rgb[2]);
  return {pos, col};
}
function selectedOrigin() {
  if (!scene || scene.empty || !selected) return null;
  const inst = scene.instances.find((i) => i.instance_id === selected);
  if (!inst) return null;
  return add(inst.position_m, preview.offset);
}

// ------------------------------------------------------------- camera
function perspective(fov, aspect, near, far) {
  const f = 1/Math.tan(fov/2);
  return [f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)/(near-far),-1,
          0,0,2*far*near/(near-far),0];
}

//: Vertical field of view. The old 0.8 rad (45.8 deg) is a game camera, not a
//: mechanical one: on a part that is mostly one long axis — a linear axis, a
//: rail, an extrusion — it foreshortens the far end hard enough that an
//: engineer reads the proportions as wrong without being able to say why. CAD
//: convention is orthographic, or a long lens when it is not.
const FOV_PERSPECTIVE = 28 * Math.PI / 180;
//: Pseudo-orthographic: a very long lens with the eye pulled back to match, so
//: the assembly keeps its framed size while convergence goes to nearly nothing.
//: A true orthographic matrix would be cheap here, but every downstream pass —
//: the sky ray directions, the SSAO view-space reconstruction, the composite's
//: linearDepth — assumes a perspective divide. Staying perspective keeps all of
//: that valid for the price of a projection that is parallel to within a
//: fraction of a pixel at this scale.
const FOV_ORTHOGRAPHIC = 2.5 * Math.PI / 180;
let projectionMode = "perspective";

//: Drafting draws a dark line on every dihedral edge, which is what makes a
//: part countable and measurable by eye — and also exactly the recipe for a
//: cartoon, because uniform outlines around flat fills is what cel shading is.
//: Realistic drops the outlines and the depth crease and lets the softboxes,
//: occlusion and contact shadows do the separating, which is how every
//: production renderer shows a mechanical assembly. Neither is the "right"
//: one; they answer different questions about the same geometry.
let renderStyle = "drafting";
// The floor grid is a drafting aid. It is useful for placing a part and it is
// the first thing anybody wants gone when looking at the machine itself, so it
// is a toggle rather than a consequence of the render style.
let showGrid = true;
let showGround = true;
function realistic() { return renderStyle === "realistic"; }

function cameraFov() {
  return projectionMode === "ortho" ? FOV_ORTHOGRAPHIC : FOV_PERSPECTIVE;
}
//: How much further back the eye sits than the framing distance. ``dist`` stays
//: the *framing* distance throughout — gizmo sizes, grid pitch, AO radius and
//: the crease threshold all read it as "how big is what I am looking at", and
//: pulling the eye back must not change any of them.
function eyePullback() {
  return Math.tan(FOV_PERSPECTIVE/2) / Math.tan(cameraFov()/2);
}
function eyeDistance() { return dist * eyePullback(); }

function depthRange() {
  const eyeDist = eyeDistance();
  // Bracket the eye rather than scaling one number by 4000. In ortho the eye is
  // ~11x further out, and a fixed ratio would put the whole assembly in the far
  // tail of the depth buffer where a 24-bit z stops separating coplanar faces.
  const near = Math.max(eyeDist - dist*6, eyeDist*0.02, 0.0002);
  return {near, far: eyeDist + dist*60};
}

function eyePosition() {
  const eyeDist = eyeDistance();
  return [target[0]+eyeDist*Math.cos(pitch)*Math.cos(yaw),
          target[1]+eyeDist*Math.cos(pitch)*Math.sin(yaw),
          target[2]+eyeDist*Math.sin(pitch)];
}
function lookAt(eye, at, up) {
  const z = norm(sub(eye, at));
  const x = norm(cross(up, z));
  const y = cross(z, x);
  return [x[0],y[0],z[0],0, x[1],y[1],z[1],0, x[2],y[2],z[2],0,
    -dot(x,eye), -dot(y,eye), -dot(z,eye), 1];
}
function matrices() {
  const w = canvas.width, h = canvas.height;
  const {near, far} = depthRange();
  return {
    proj: perspective(cameraFov(), Math.max(0.2, w/h), near, far),
    view: lookAt(eyePosition(), target, [0,0,1]),
  };
}
// Every existing caller of draw() means "something changed", so draw() restarts
// the accumulation and renderFrame() is the one that actually renders. Nothing
// at a call site has to know progressive refinement exists.
function draw() {
  if (accumFrame !== null) { cancelAnimationFrame(accumFrame); accumFrame = null; }
  accumSample = 0;
  renderFrame();
  scheduleAccumulation();
}
function accumulationWanted() {
  // Not while something is genuinely animating: playback and drags repaint
  // continuously, and queueing refinement frames behind them would only
  // compete for the GPU with the interaction the user is mid-way through.
  return accumTarget && !playing && !drag && !interacting && vertexCount > 0;
}
function scheduleAccumulation() {
  if (!accumulationWanted() || accumSample >= ACCUM_SAMPLES) return;
  accumFrame = requestAnimationFrame(() => {
    accumFrame = null;
    accumSample += 1;
    renderFrame();
    scheduleAccumulation();
  });
}
function renderFrame() {
  if (!solidProgram) return;
  const w = Math.max(1, Math.floor(canvas.clientWidth*devicePixelRatio));
  const h = Math.max(1, Math.floor(canvas.clientHeight*devicePixelRatio));
  if (canvas.width!==w || canvas.height!==h) { canvas.width=w; canvas.height=h; }
  ensureTargets(w, h);
  const {proj, view} = matrices();
  const {near, far} = depthRange();
  const tanHalf = Math.tan(cameraFov()/2);
  const aspect = Math.max(0.2, w/h);
  const eye = eyePosition();

  // Sub-pixel jitter for the accumulation pass. Shifting clip-space x/y by a
  // constant in NDC moves the whole sample grid by a fraction of a pixel; the
  // running mean of those offsets is what converges the edges. Sample 0 is
  // unjittered so a single frame — the interactive case — is exactly what it
  // was before.
  const accumulating = accumulationWanted() && accumSample > 0;
  if (accumulating) {
    const jx = (halton(accumSample, 2) - 0.5);
    const jy = (halton(accumSample, 3) - 0.5);
    proj[8] -= jx * 2 / w;
    proj[9] -= jy * 2 / h;
  }

  // ---- pass 1: shadow map, from the key light ----
  const light = shadowTarget ? lightMatrix() : null;
  if (light && (vertexCount || curveInstances.length)) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, shadowTarget.fbo);
    gl.viewport(0, 0, SHADOW_SIZE, SHADOW_SIZE);
    gl.clearColor(1,1,1,1);
    gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    gl.useProgram(depthProgram);
    useAttribs(depthProgram, [[solidBuffers.pos,3,"aPos"],
                              [solidBuffers.sel,1,"aSel"]]);
    const du = (n) => gl.getUniformLocation(depthProgram, n);
    gl.uniformMatrix4fv(du("uProj"), false, light.proj);
    gl.uniformMatrix4fv(du("uView"), false, light.view);
    gl.uniformMatrix3fv(du("uDragRot"), false, preview.rot);
    gl.uniform3fv(du("uDragOffset"), preview.offset);
    gl.uniform3fv(du("uDragPivot"), preview.pivot);
    // Front-face culling during the depth pass pushes acne to faces that are
    // already unlit, which is cheaper than tuning bias alone.
    gl.cullFace(gl.FRONT);
    gl.drawArrays(gl.TRIANGLES, 0, vertexCount);
    drawCurveSurfaces(curveDepthProgram, light.proj, light.view, light, true);
    gl.cullFace(gl.BACK);
  }

  // ---- pass 2: the scene, supersampled, into an offscreen target ----
  gl.bindFramebuffer(gl.FRAMEBUFFER, sceneTarget.fbo);
  gl.viewport(0, 0, sceneTarget.width, sceneTarget.height);
  gl.clearColor(0.05,0.07,0.095,1);
  gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);

  // sky, behind everything
  gl.disable(gl.DEPTH_TEST);
  gl.useProgram(skyProgram);
  gl.uniform3fv(gl.getUniformLocation(skyProgram,"uEye"), eye);
  gl.uniform3fv(gl.getUniformLocation(skyProgram,"uLightDir"), LIGHT_DIR);
  gl.uniform3fv(gl.getUniformLocation(skyProgram,"uTarget"), target);
  gl.uniform1f(gl.getUniformLocation(skyProgram,"uTanHalf"), tanHalf);
  gl.uniform1f(gl.getUniformLocation(skyProgram,"uAspect"), aspect);
  gl.uniform1f(gl.getUniformLocation(skyProgram,"uEnvGain"), 1.0);
  drawQuad(skyProgram);
  gl.enable(gl.DEPTH_TEST);

  // ground plane: grid, axes and the cast shadow, all in one surface
  const grid = gridSpacing();
  const gizmo = gizmoLines(selectedOrigin());
  const joints = jointAxisLines();
  const measure = measureLines();
  const ports = portConnectorLines();
  const mateGhost = mateGhostLines();
  const contacts = contactMarkerLines();
  const brush = sculptCursorLines();
  const overlay = {
    pos: gizmo.pos.concat(joints.pos, measure.pos, ports.pos, mateGhost.pos,
                          contacts.pos, brush.pos),
    col: gizmo.col.concat(joints.col, measure.col, ports.col, mateGhost.col,
                          contacts.col, brush.col),
  };
  if (showGround) {
  gl.useProgram(groundProgram);
  const gu = (n) => gl.getUniformLocation(groundProgram, n);
  gl.uniformMatrix4fv(gu("uProj"), false, proj);
  gl.uniformMatrix4fv(gu("uView"), false, view);
  gl.uniformMatrix4fv(gu("uLightMatrix"), false,
    light ? light.matrix : new Array(16).fill(0));
  gl.uniform1f(gu("uHasShadow"), light ? 1.0 : 0.0);
  gl.uniform1f(gu("uShadowTexel"), 1.0/SHADOW_SIZE);
  gl.uniform1f(gu("uDepthRange"), light ? light.depthRange : 1.0);
  gl.uniform1f(gu("uTexelWorld"), light ? light.texelWorld : 1.0);
  gl.uniform2f(gu("uCentre"), target[0], target[1]);
  gl.uniform1f(gu("uExtent"), dist*26.0);
  gl.uniform1f(gu("uMinor"), grid.minor);
  gl.uniform1f(gu("uMajor"), grid.major);
  gl.uniform1f(gu("uFade"), dist*9.0);
  // A ruled floor is a drafting instrument. Under a studio backdrop it reads as
  // graph paper, so realistic mode keeps only enough of it to place the part on
  // a surface and leaves the size reference to the scale bar.
  gl.uniform1f(gu("uGridGain"),
    showGrid ? (realistic() ? 0.18 : 1.0) : 0.0);
  gl.uniform1f(gu("uFloorGain"), realistic() ? 5.2 : 1.0);
  gl.uniform1f(gu("uShadowDepth"), realistic() ? 0.16 : 0.30);
  gl.uniform3fv(gu("uEye"), eye);
  bindShadowMap(groundProgram, "uShadowMap", light);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  gl.disable(gl.CULL_FACE);
  useAttribs(groundProgram, [[groundBuffer, 2, "aPos"]]);
  gl.drawArrays(gl.TRIANGLES, 0, 6);
  gl.enable(gl.CULL_FACE);
  gl.disable(gl.BLEND);
  }

  if (vertexCount) {
    gl.useProgram(solidProgram);
    useAttribs(solidProgram, [[solidBuffers.pos,3,"aPos"],
      [solidBuffers.nrm,3,"aNormal"], [solidBuffers.col,3,"aColor"],
      [solidBuffers.sel,1,"aSel"], [solidBuffers.hover,1,"aHover"],
      [solidBuffers.mr,3,"aMR"]]);
    const uni = (name) => gl.getUniformLocation(solidProgram, name);
    gl.uniformMatrix4fv(uni("uProj"), false, proj);
    gl.uniformMatrix4fv(uni("uView"), false, view);
    gl.uniformMatrix3fv(uni("uDragRot"), false, preview.rot);
    gl.uniform3fv(uni("uDragOffset"), preview.offset);
    gl.uniform3fv(uni("uDragPivot"), preview.pivot);
    gl.uniform3fv(uni("uEye"), eye);
    gl.uniform4fv(uni("uClip"), clipPlane());
    gl.uniform3fv(uni("uLightDir"), LIGHT_DIR);
    // Metals have no diffuse term, so a part is only ever as bright as what it
    // reflects; the solids sample the room a little hotter than the backdrop
    // shows it so the subject stays brighter than its own background.
    gl.uniform1f(uni("uEnvGain"), 1.35);
    gl.uniform1f(uni("uHasSelection"), selected ? 1.0 : 0.0);
    gl.uniform1f(uni("uDetail"), interacting ? 0.0 : 1.0);
    gl.uniform3fv(uni("uModelMin"), scene && !scene.empty
      ? scene.bounds_m.minimum : [0,0,0]);
    gl.uniformMatrix4fv(uni("uLightMatrix"), false,
      light ? light.matrix : new Array(16).fill(0));
    gl.uniform1f(uni("uHasShadow"), light ? 1.0 : 0.0);
    gl.uniform1f(uni("uShadowTexel"), 1.0/SHADOW_SIZE);
    gl.uniform1f(uni("uDepthRange"), light ? light.depthRange : 1.0);
    gl.uniform1f(uni("uTexelWorld"), light ? light.texelWorld : 1.0);
    bindShadowMap(solidProgram, "uShadowMap", light);
     gl.drawArrays(gl.TRIANGLES, 0, vertexCount);
     drawCurveSurfaces(curveProgram, proj, view, light, false);
  }

  // The live sculpt, drawn with the same program and the same lighting as
  // every other solid — a surface judged by eye has to be lit the way the rest
  // of the machine is lit or the judgement does not transfer.
  if (sculpt.active && sculpt.vertexCount && sculpt.buffers) {
    gl.useProgram(solidProgram);
    useAttribs(solidProgram, [[sculpt.buffers.pos,3,"aPos"],
      [sculpt.buffers.nrm,3,"aNormal"], [sculpt.buffers.col,3,"aColor"],
      [sculpt.buffers.sel,1,"aSel"], [sculpt.buffers.hover,1,"aHover"],
      [sculpt.buffers.mr,3,"aMR"]]);
    const su = (name) => gl.getUniformLocation(solidProgram, name);
    gl.uniformMatrix4fv(su("uProj"), false, proj);
    gl.uniformMatrix4fv(su("uView"), false, view);
    gl.uniformMatrix3fv(su("uDragRot"), false, identity3());
    gl.uniform3fv(su("uDragOffset"), [0,0,0]);
    gl.uniform3fv(su("uDragPivot"), [0,0,0]);
    gl.uniform3fv(su("uEye"), eye);
    gl.uniform4fv(su("uClip"), clipPlane());
    gl.uniform3fv(su("uLightDir"), LIGHT_DIR);
    gl.uniform1f(su("uHasSelection"), 0.0);
    gl.uniform1f(su("uDetail"), interacting ? 0.0 : 1.0);
    gl.uniform1f(su("uEnvGain"), 1.35);
    gl.uniform3fv(su("uModelMin"), scene && !scene.empty
      ? scene.bounds_m.minimum : [0,0,0]);
    gl.uniformMatrix4fv(su("uLightMatrix"), false,
      light ? light.matrix : new Array(16).fill(0));
    gl.uniform1f(su("uHasShadow"), light ? 1.0 : 0.0);
    gl.uniform1f(su("uShadowTexel"), 1.0/SHADOW_SIZE);
    gl.uniform1f(su("uDepthRange"), light ? light.depthRange : 1.0);
    gl.uniform1f(su("uTexelWorld"), light ? light.texelWorld : 1.0);
    bindShadowMap(solidProgram, "uShadowMap", light);
    gl.drawArrays(gl.TRIANGLES, 0, sculpt.vertexCount);
  }

  // CAD feature edges: depth-tested so they sit on the BREP silhouette
  // instead of floating like the gizmo overlay. Drafting only.
  if (featureEdgeCount > 0 && featureEdgeBuffers && !realistic()) {
    gl.useProgram(lineProgram);
    gl.depthFunc(gl.LEQUAL);
    gl.uniformMatrix4fv(gl.getUniformLocation(lineProgram,"uProj"), false, proj);
    gl.uniformMatrix4fv(gl.getUniformLocation(lineProgram,"uView"), false, view);
    useAttribs(lineProgram, [[featureEdgeBuffers.pos,3,"aPos"],
                             [featureEdgeBuffers.col,3,"aColor"]]);
    gl.lineWidth(caps.edgeLineWidth || 1);
    gl.drawArrays(gl.LINES, 0, featureEdgeCount);
    gl.lineWidth(1);
    gl.depthFunc(gl.LESS);
  }

  $("btnCablePaths").hidden = !scene?.cable_polylines?.length;

  // gizmo + joint axes on top
  if (overlay.pos.length) {
    gl.disable(gl.DEPTH_TEST);
    gl.useProgram(lineProgram);
    gl.uniformMatrix4fv(gl.getUniformLocation(lineProgram,"uProj"), false, proj);
    gl.uniformMatrix4fv(gl.getUniformLocation(lineProgram,"uView"), false, view);
    upload(lineBuffers.pos, overlay.pos);
    upload(lineBuffers.col, overlay.col);
    useAttribs(lineProgram, [[lineBuffers.pos,3,"aPos"],
                             [lineBuffers.col,3,"aColor"]]);
    gl.drawArrays(gl.LINES, 0, overlay.pos.length/3);
    gl.enable(gl.DEPTH_TEST);
  }

  // ---- pass 3: ambient occlusion from the scene depth ----
  // Occlusion is the second-largest per-pixel cost and is invisible during
  // motion; it returns on the first still frame.
  const wantAO = caps.depthTexture && caps.derivatives && sceneTarget.depth
                 && vertexCount > 0 && !interacting;
  if (wantAO) {
    gl.disable(gl.DEPTH_TEST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, aoTarget.fbo);
    gl.viewport(0, 0, aoTarget.width, aoTarget.height);
    gl.useProgram(ssaoProgram);
    const su = (n) => gl.getUniformLocation(ssaoProgram, n);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, sceneTarget.depth);
    gl.uniform1i(su("uDepth"), 0);
    gl.uniform2f(su("uResolution"), aoTarget.width, aoTarget.height);
    gl.uniform1f(su("uNear"), near);
    gl.uniform1f(su("uFar"), far);
    gl.uniform1f(su("uTanHalf"), tanHalf);
    gl.uniform1f(su("uAspect"), aspect);
    // The occlusion radius follows the zoom, so the effect reads the same
    // whether the camera is framing a desk or a single M3 screw. Realistic mode
    // widens it: with the ink edges gone, the soft pool of occlusion the part
    // casts onto the floor around itself is doing most of the work of saying
    // the machine is resting on something.
    gl.uniform1f(su("uRadius"), dist*(realistic() ? 0.14 : 0.05));
    drawQuad(ssaoProgram);

    // separable blur: horizontal into aoBlur, vertical back into ao
    const bu = (n) => gl.getUniformLocation(blurProgram, n);
    gl.bindFramebuffer(gl.FRAMEBUFFER, aoBlurTarget.fbo);
    gl.useProgram(blurProgram);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, aoTarget.colour);
    gl.uniform1i(bu("uSource"), 0);
    gl.uniform2f(bu("uStep"), 1.0/aoTarget.width, 0);
    drawQuad(blurProgram);

    gl.bindFramebuffer(gl.FRAMEBUFFER, aoTarget.fbo);
    gl.useProgram(blurProgram);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, aoBlurTarget.colour);
    gl.uniform1i(bu("uSource"), 0);
    gl.uniform2f(bu("uStep"), 0, 1.0/aoTarget.height);
    drawQuad(blurProgram);
    gl.enable(gl.DEPTH_TEST);
  }

  // ---- pass 4: composite, into the accumulator when one is available ----
  const useAccum = accumulationWanted();
  gl.bindFramebuffer(gl.FRAMEBUFFER, useAccum ? accumTarget.fbo : null);
  gl.viewport(0, 0, w, h);
  gl.disable(gl.DEPTH_TEST);
  gl.useProgram(compositeProgram);
  const cu = (n) => gl.getUniformLocation(compositeProgram, n);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, sceneTarget.colour);
  gl.uniform1i(cu("uColor"), 0);
  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_2D, wantAO ? aoTarget.colour : sceneTarget.colour);
  gl.uniform1i(cu("uAO"), 1);
  gl.activeTexture(gl.TEXTURE2);
  gl.bindTexture(gl.TEXTURE_2D,
    (caps.derivatives && sceneTarget.depth) ? sceneTarget.depth : blankTexture);
  gl.uniform1i(cu("uDepth"), 2);
  gl.uniform2f(cu("uTexel"), 1.0/sceneTarget.width, 1.0/sceneTarget.height);
  // Occlusion carries more of the load once the ink edges are gone: it is the
  // only thing left saying a carriage sits *in* a rail rather than near it.
  gl.uniform1f(cu("uAOStrength"), wantAO ? (realistic() ? 1.25 : 1.0) : 0.0);
  gl.uniform1f(cu("uNear"), near);
  gl.uniform1f(cu("uFar"), far);
  // The depth crease is a drafting aid too — it darkens every silhouette from
  // the depth gradient, which reads as an outline the moment the ink edges are
  // gone. Realistic mode leaves separation to occlusion and shadow.
  gl.uniform1f(cu("uEdge"),
    (caps.derivatives && sceneTarget.depth && vertexCount && !realistic())
      ? dist * 0.012 : 0.0);
  if (useAccum && accumSample > 0) {
    // Running mean: weight the incoming sample 1/(n+1) against everything
    // already accumulated. Keeps the accumulator a true average at every step,
    // so the image is correct if the user interrupts part-way through rather
    // than only once the last sample lands.
    gl.enable(gl.BLEND);
    gl.blendColor(0, 0, 0, 1/(accumSample + 1));
    gl.blendFunc(gl.CONSTANT_ALPHA, gl.ONE_MINUS_CONSTANT_ALPHA);
    drawQuad(compositeProgram);
    gl.disable(gl.BLEND);
  } else {
    drawQuad(compositeProgram);
  }

  // ---- pass 5: show the accumulator ----
  if (useAccum) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, w, h);
    gl.useProgram(blitProgram);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, accumTarget.colour);
    gl.uniform1i(gl.getUniformLocation(blitProgram, "uSource"), 0);
    drawQuad(blitProgram);
  }
  gl.activeTexture(gl.TEXTURE0);
  gl.enable(gl.DEPTH_TEST);

  updateHud(grid);
  updateScaleBar();
}

//: Pixels per metre at the pivot plane. Exact everywhere in the pseudo-ortho
//: projection; in perspective it is exact at the pivot and drifts with depth,
//: which is the same caveat every scale bar in every 3D viewport carries.
function pixelsPerMetre() {
  const cssHeight = canvas.clientHeight;
  const worldHeight = 2 * Math.tan(cameraFov()/2) * eyeDistance();
  return worldHeight > 1e-9 ? cssHeight / worldHeight : 0;
}
function updateScaleBar() {
  const el = $("scaleBar");
  if (!el) return;
  const perMetre = pixelsPerMetre();
  if (!(perMetre > 0)) { el.style.visibility = "hidden"; return; }
  // Longest 1-2-5 length that still fits the target width, so the bar shows a
  // round number rather than a round pixel count.
  const target = 120;
  const raw = target / perMetre;
  const magnitude = Math.pow(10, Math.floor(Math.log10(raw)));
  let span = magnitude;
  for (const step of [1, 2, 5, 10]) {
    if (step * magnitude <= raw) span = step * magnitude;
  }
  const mm = span * 1000;
  el.style.visibility = "visible";
  el.querySelector(".bar").style.width = `${(span * perMetre).toFixed(1)}px`;
  el.querySelector(".label").textContent =
    mm >= 1000 ? `${(mm/1000).toFixed(mm % 1000 ? 2 : 0)} m`
    : mm >= 1 ? `${mm.toFixed(mm < 10 ? 1 : 0)} mm`
    : `${mm.toFixed(2)} mm`;
}
function updateHud(grid) {
  const lines = [];
  if (scene && !scene.empty) {
    const lo = scene.bounds_m.minimum, hi = scene.bounds_m.maximum;
    lines.push(`${scene.instances.length} parts`);
    lines.push(`extent ${((hi[0]-lo[0])*1000).toFixed(1)} × ` +
      `${((hi[1]-lo[1])*1000).toFixed(1)} × ${((hi[2]-lo[2])*1000).toFixed(1)} mm`);
  } else lines.push("empty design");
  if (!sim && scene?.cable_polylines?.length && $("btnCablePaths").getAttribute("aria-pressed") === "true") {
    lines.push(`${scene.cable_polylines.length} draft cable paths`);
  }
  lines.push(`grid ${(grid.minor*1000).toFixed(grid.minor<0.001?2:1)} mm`);
  const inst = selectedInstance();
  if (inst) {
    const lo = inst.bounds_m.minimum, hi = inst.bounds_m.maximum;
    lines.push(`sel ${((hi[0]-lo[0])*1000).toFixed(2)} × ` +
      `${((hi[1]-lo[1])*1000).toFixed(2)} × ${((hi[2]-lo[2])*1000).toFixed(2)} mm`);
    if (inst.display_source)
      lines.push(`mesh ${inst.display_source.replace("_", " ")}`);
  }
  $("hud").innerHTML = lines.join("<br>");
  updateFidelityChip();
}
function updateFidelityChip() {
  const el = $("fidelityChip");
  if (!el) return;
  if (!scene || scene.empty) {
    el.textContent = "display —";
    el.className = "";
    return;
  }
  const fidelity = scene.display_fidelity || "collision_proxy";
  if (fidelity === "display_mesh") {
    el.textContent = "display mesh";
    el.className = "ok";
  } else if (fidelity === "mixed") {
    el.textContent = "mixed fidelity";
    el.className = "warn";
  } else {
    el.textContent = "collision proxy";
    el.className = "warn";
  }
}
function selectedInstance() {
  if (!scene || scene.empty || !selected) return null;
  return scene.instances.find((i) => i.instance_id === selected) || null;
}
//: Framing distance for a bounding sphere of the given span, at the current
//: field of view. This used to be a bare multiplier tuned by eye against the
//: 45.8 deg camera; with the FOV now a variable, a constant would silently
//: re-crop every view. ``margin`` is the headroom factor around the subject.
function distanceToFrame(span, margin) {
  return (span * 0.5 / Math.tan(cameraFov()/2)) * margin;
}
function unionInstanceBounds(instances) {
  let lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  let any = false;
  for (const inst of instances || []) {
    const box = inst && inst.bounds_m;
    if (!box || !box.minimum || !box.maximum) continue;
    any = true;
    for (let i = 0; i < 3; i++) {
      lo[i] = Math.min(lo[i], box.minimum[i]);
      hi[i] = Math.max(hi[i], box.maximum[i]);
    }
  }
  return any ? {minimum: lo, maximum: hi} : null;
}
function framingBounds() {
  if (ghostScene && ghostScene.full_replace) {
    const proposed = unionInstanceBounds(ghostScene.after_ghosts);
    if (proposed) return proposed;
  }
  if (scene && !scene.empty) return scene.bounds_m;
  const added = unionInstanceBounds(ghostScene && ghostScene.after_ghosts);
  if (added) return added;
  return {minimum: [-0.2, -0.2, 0], maximum: [0.2, 0.2, 0.2]};
}
function frameAll(animate) {
  const box = framingBounds();
  const lo = box.minimum, hi = box.maximum;
  const nextTarget = [0,1,2].map((i) => (lo[i]+hi[i])/2);
  const span = Math.max(...[0,1,2].map((i) => hi[i]-lo[i]), 0.03);
  const nextDist = distanceToFrame(span, 1.23);
  if (animate) settleCamera(nextTarget, nextDist);
  else { target = nextTarget; dist = nextDist; }
  syncZoomSlider();
}
function frameSelected() {
  const inst = selectedInstance();
  if (!inst) return;
  const lo = inst.bounds_m.minimum, hi = inst.bounds_m.maximum;
  const nextTarget = [0,1,2].map((i) => (lo[i]+hi[i])/2);
  const span = Math.max(...[0,1,2].map((i) => hi[i]-lo[i]), 0.004);
  settleCamera(nextTarget, distanceToFrame(span, 2.03));
}
let cameraSettle = null;
function settleCamera(nextTarget, nextDist) {
  const fromTarget = target.slice();
  const fromDist = dist;
  const started = performance.now();
  const duration = 320;
  if (cameraSettle) cancelAnimationFrame(cameraSettle);
  const step = (now) => {
    const t = Math.min(1, (now - started) / duration);
    const e = 1 - Math.pow(1 - t, 3);
    target = [0,1,2].map((i) => fromTarget[i] + (nextTarget[i] - fromTarget[i]) * e);
    dist = fromDist + (nextDist - fromDist) * e;
    syncZoomSlider();
    draw();
    if (t < 1) cameraSettle = requestAnimationFrame(step);
    else cameraSettle = null;
  };
  cameraSettle = requestAnimationFrame(step);
}

// ------------------------------------------------------------- picking
function rayFrom(px, py) {
  const rect = canvas.getBoundingClientRect();
  const ndcX = ((px-rect.left)/rect.width)*2-1;
  const ndcY = 1-((py-rect.top)/rect.height)*2;
  const eye = eyePosition();
  const forward = norm(sub(target, eye));
  const right = norm(cross(forward, [0,0,1]));
  const up = cross(right, forward);
  const tan = Math.tan(cameraFov()/2), aspect = rect.width/rect.height;
  const dir = norm(add(forward, add(scale(right, ndcX*tan*aspect),
                                    scale(up, ndcY*tan))));
  return {eye, dir};
}
function project(point, proj, view) {
  const x = view[0]*point[0]+view[4]*point[1]+view[8]*point[2]+view[12];
  const y = view[1]*point[0]+view[5]*point[1]+view[9]*point[2]+view[13];
  const z = view[2]*point[0]+view[6]*point[1]+view[10]*point[2]+view[14];
  const w = -z;
  if (w <= 1e-9) return null;
  const rect = canvas.getBoundingClientRect();
  return [((proj[0]*x)/w*0.5+0.5)*rect.width,
          (1-((proj[5]*y)/w*0.5+0.5))*rect.height];
}
function pickGizmo(px, py) {
  const origin = selectedOrigin();
  if (!origin) return null;
  const {proj, view} = matrices();
  const rect = canvas.getBoundingClientRect();
  const mouse = [px-rect.left, py-rect.top];
  const len = dist*0.13;
  const axes = [[1,0,0],[0,1,0],[0,0,1]];
  let best = null, bestDistance = 14;
  const o2 = project(origin, proj, view);
  if (!o2) return null;
  axes.forEach((axis, index) => {
    const sample = mode === "move"
      ? [add(origin, scale(axis, len))]
      : (() => {
          const u = norm(cross(axis, Math.abs(axis[2])>0.9?[1,0,0]:[0,0,1]));
          const v = cross(axis, u);
          const points = [];
          for (let i = 0; i < 32; i++) {
            const t = 2*Math.PI*i/32;
            points.push(add(origin, add(scale(u, len*Math.cos(t)),
                                        scale(v, len*Math.sin(t)))));
          }
          return points;
        })();
    for (const world of sample) {
      const p = project(world, proj, view);
      if (!p) continue;
      const d = mode === "move"
        ? distanceToSegment(mouse, o2, p)
        : Math.hypot(mouse[0]-p[0], mouse[1]-p[1]);
      if (d < bestDistance) { bestDistance = d; best = index; }
    }
  });
  return best;
}
function distanceToSegment(p, a, b) {
  const vx=b[0]-a[0], vy=b[1]-a[1];
  const len2 = vx*vx+vy*vy || 1;
  let t = ((p[0]-a[0])*vx + (p[1]-a[1])*vy)/len2;
  t = Math.max(0, Math.min(1, t));
  return Math.hypot(p[0]-(a[0]+vx*t), p[1]-(a[1]+vy*t));
}
function rayTriangle(origin, dir, a, b, c) {
  // Möller–Trumbore. Returns t along the ray, or null.
  const eps = 1e-9;
  const ab = sub(b, a), ac = sub(c, a);
  const pvec = cross(dir, ac);
  const det = dot(ab, pvec);
  if (Math.abs(det) < eps) return null;
  const inv = 1.0 / det;
  const tvec = sub(origin, a);
  const u = dot(tvec, pvec) * inv;
  if (u < 0 || u > 1) return null;
  const qvec = cross(tvec, ab);
  const v = dot(dir, qvec) * inv;
  if (v < 0 || u + v > 1) return null;
  const t = dot(ac, qvec) * inv;
  return t > eps ? t : null;
}
function pickPort(px, py) {
  if (!scene || scene.empty) return null;
  const showAll = mode === "mate";
  const {proj, view} = matrices();
  const rect = canvas.getBoundingClientRect();
  const mouse = [px - rect.left, py - rect.top];
  let best = null, bestD = 14;
  for (const inst of scene.instances) {
    if (!partVisible(inst)) continue;
    if (!showAll && mode !== "mate" && inst.instance_id !== selected) continue;
    for (const port of portList(inst)) {
      if (typeof port === "string" || !port.origin_m) continue;
      const screen = project(port.origin_m, proj, view);
      if (!screen) continue;
      const d = Math.hypot(mouse[0] - screen[0], mouse[1] - screen[1]);
      if (d < bestD) {
        bestD = d;
        best = {
          instance_id: inst.instance_id,
          port_id: port.id,
          kind: port.kind || "face",
          origin_m: port.origin_m,
          z_axis: port.z_axis,
        };
      }
    }
  }
  return best;
}
function pickPart(px, py) {
  if (!scene || scene.empty) return null;
  const {eye, dir} = rayFrom(px, py);
  let best = null, bestT = Infinity;
  for (const inst of scene.instances) {
    if (!partVisible(inst)) continue;
    // Cheap AABB reject, then triangle hit so stacked rails don't steal picks.
    const lo = inst.bounds_m.minimum, hi = inst.bounds_m.maximum;
    let t0 = -Infinity, t1 = Infinity, ok = true;
    for (let i = 0; i < 3; i++) {
      if (Math.abs(dir[i]) < 1e-12) {
        if (eye[i] < lo[i] || eye[i] > hi[i]) { ok = false; break; }
        continue;
      }
      let a = (lo[i]-eye[i])/dir[i], b = (hi[i]-eye[i])/dir[i];
      if (a > b) [a,b] = [b,a];
      t0 = Math.max(t0,a); t1 = Math.min(t1,b);
      if (t0 > t1) { ok = false; break; }
    }
    if (!ok || t1 <= 0) continue;
    let hitT = null;
    for (const solid of inst.solids || []) {
      const verts = solid.vertices, tris = solid.triangles;
      if (!verts || !tris) continue;
      for (const tri of tris) {
        const t = rayTriangle(eye, dir, verts[tri[0]], verts[tri[1]], verts[tri[2]]);
        if (t !== null && t < bestT) { bestT = t; hitT = t; }
      }
    }
    if (hitT === null && t0 < bestT) {
      // Proxy / empty mesh fallback.
      bestT = Math.max(t0, 0);
      best = inst.instance_id;
    } else if (hitT !== null) {
      best = inst.instance_id;
    }
  }
  return best;
}

// --------------------------------------------------------------- drag
function axisParameter(origin, axis, px, py) {
  // Closest point on the axis line to the mouse ray, as a scalar along axis.
  const {eye, dir} = rayFrom(px, py);
  const w0 = sub(origin, eye);
  const A = dot(axis,axis), B = dot(axis,dir), C = dot(dir,dir);
  const D = dot(axis,w0), E = dot(dir,w0);
  const denominator = A*C - B*B;
  if (Math.abs(denominator) < 1e-12) return 0;
  return (B*E - C*D)/denominator;
}
function planeAngle(origin, axis, px, py) {
  const {eye, dir} = rayFrom(px, py);
  const denominator = dot(dir, axis);
  if (Math.abs(denominator) < 1e-9) return null;
  const t = dot(sub(origin, eye), axis)/denominator;
  if (t <= 0) return null;
  const hit = add(eye, scale(dir, t));
  const u = norm(cross(axis, Math.abs(axis[2])>0.9?[1,0,0]:[0,0,1]));
  const v = cross(axis, u);
  const local = sub(hit, origin);
  return Math.atan2(dot(local,v), dot(local,u));
}
function beginDrag(axisIndex, px, py) {
  const inst = selectedInstance();
  if (!inst) return;
  const axis = [[1,0,0],[0,1,0],[0,0,1]][axisIndex];
  const origin = inst.position_m.slice();
  drag = {axisIndex, axis, origin, mode,
          startPosition: inst.position_m.slice(),
          startRotation: inst.rotation_deg.slice()};
  if (mode === "move") drag.start = axisParameter(origin, axis, px, py);
  else {
    drag.start = planeAngle(origin, axis, px, py);
    preview.pivot = origin;
  }
  $("readout").style.display = "block";
}
function updateDrag(px, py, fine) {
  if (!drag) return;
  const increment = fine ? (snap > 0 ? snap/10 : 0.0001) : snap;
  if (drag.mode === "move") {
    const now = axisParameter(drag.origin, drag.axis, px, py);
    let delta = now - drag.start;
    delta = snapTo(delta, increment);
    preview.offset = scale(drag.axis, delta);
    drag.delta = delta;
    $("readout").textContent =
      `${"XYZ"[drag.axisIndex]}  ${(delta*1000).toFixed(3)} mm`;
  } else {
    const now = planeAngle(drag.origin, drag.axis, px, py);
    if (now === null || drag.start === null) return;
    const angleIncrement = fine ? Math.PI/180*0.1 : Math.PI/180*(snap>0?5:0);
    let delta = now - drag.start;
    delta = snapTo(delta, angleIncrement);
    preview.rot = axisAngleMat(drag.axis, delta);
    drag.delta = delta;
    $("readout").textContent =
      `${"XYZ"[drag.axisIndex]}  ${(delta*180/Math.PI).toFixed(2)}°`;
  }
  draw();
}
function endDrag() {
  if (!drag) return;
  const finished = drag;
  drag = null;
  $("readout").style.display = "none";
  const reset = () => {
    preview = {offset:[0,0,0], rot:identity3(), pivot:[0,0,0]};
  };
  if (!finished.delta) { reset(); draw(); return; }

  if (finished.mode === "move") {
    const position = add(finished.startPosition,
                         scale(finished.axis, finished.delta));
    guard(async () => {
      await api("/place", {instance_id: selected,
        position_m: position, rotation_deg: finished.startRotation});
      reset(); await refresh();
    });
  } else {
    const current = eulerToMat(...finished.startRotation.map(d => d*Math.PI/180));
    const delta = axisAngleMat(finished.axis, finished.delta);
    const euler = matToEuler(mul3(delta, current)).map(r => r*180/Math.PI);
    guard(async () => {
      await api("/place", {instance_id: selected,
        position_m: finished.startPosition, rotation_deg: euler});
      reset(); await refresh();
    });
  }
}

// ------------------------------------------------------------ inspector
function select(id) { selected = id; buildBuffers(); draw(); renderSide();
  if (workbenchTab === "graph") refreshSystemGraph(); }

function renderSide() {
  const list = (scene && !scene.empty) ? scene.instances : [];
  $("count").textContent = list.length;
  const depthOf = (id) => {
    const byId = Object.fromEntries(list.map((item) => [item.instance_id, item]));
    let depth = 0, cur = id, seen = new Set();
    while (byId[cur] && byId[cur].parent_instance_id) {
      const parent = byId[cur].parent_instance_id;
      if (seen.has(parent)) break;
      seen.add(parent);
      cur = parent;
      depth += 1;
    }
    return depth;
  };
  $("tree").innerHTML = list.map((i) => {
    const vis = !partVisible(i) ? "dim" : "";
    const mark = isolated === i.instance_id ? "iso"
      : (hidden.has(i.instance_id) ? "hid" : (i.mated_to ? "mated" : ""));
    const pad = 4 + depthOf(i.instance_id) * 12;
    return `
    <li class="${i.instance_id===selected?"sel":""} ${vis}" data-i="${i.instance_id}"
        style="padding-left:${pad}px">
      <span>${i.part_name}</span>
      <span class="tag">${mark}</span></li>`;
  }).join("");
  $("tree").querySelectorAll("li").forEach((el) =>
    el.addEventListener("click", () => select(el.dataset.i)));

  const inst = list.find((i) => i.instance_id === selected);
  if (!inst) {
    $("inspector").innerHTML = '<p class="empty">Nothing selected.</p>';
    return;
  }
  const others = list.filter((i) => i.instance_id !== selected);
  const ports = portList(inst).map(portId);
  const lo = inst.bounds_m.minimum, hi = inst.bounds_m.maximum;
  $("inspector").innerHTML = `
    <div style="font-size:.8rem;margin-bottom:.15rem">${inst.part_name}</div>
    <div class="mm">${inst.standard} · ${inst.material}</div>
    ${inst.order_as
      ? `<div class="mm">type this <code>${esc(inst.order_as)}</code></div>`
      : (inst.designation
        ? `<div class="mm">designation ${esc(inst.designation)}</div>`
        : "")}
    <div class="mm">size ${((hi[0]-lo[0])*1000).toFixed(2)} ×
      ${((hi[1]-lo[1])*1000).toFixed(2)} ×
      ${((hi[2]-lo[2])*1000).toFixed(2)} mm</div>
    <div class="mm">${inst.display_source === "display_mesh"
      ? `mesh · ${inst.display_status || "tessellated"}`
      : "collision proxy · estimated"}</div>
    <div class="row" style="margin:.35rem 0">
      <button id="btnIsoOne">Isolate</button>
      <button id="btnHideOne">Hide</button>
      <button id="btnShowAll">Show all</button>
    </div>
    ${paramEditor(inst)}
    <h2>Position (mm)</h2>
    <div class="grid3">
      ${["x","y","z"].map((a,k)=>`<div>
        <label><span class="axl a${a}">■</span> ${a}</label>
        <input type="number" step="0.01" id="px${k}"
          value="${(inst.position_m[k]*1000).toFixed(3)}"></div>`).join("")}
    </div>
    <h2>Rotation (°)</h2>
    <div class="grid3">
      ${["x","y","z"].map((a,k)=>`<div>
        <label><span class="axl a${a}">■</span> r${a}</label>
        <input type="number" step="0.1" id="rx${k}"
          value="${inst.rotation_deg[k].toFixed(3)}"></div>`).join("")}
    </div>
    <div class="row"><button class="primary" id="btnApply">Apply</button>
      <button id="btnDup">Duplicate</button>
      <button class="danger" id="btnDel">Delete</button></div>
    <h2>Mate to another part</h2>
    <p class="mm">Or press <b>C</b> and click two connectors in the viewport.</p>
    ${others.length===0 ? '<p class="empty">Add another part first.</p>' : `
      <div class="params">
        <label>this port<select id="mChildPort">
          ${ports.map(p=>`<option>${p}</option>`).join("")}</select></label>
        <label>to part<select id="mParent">
          ${others.map(o=>`<option value="${o.instance_id}">${o.part_name}</option>`)
            .join("")}</select></label>
        <label>its port<select id="mParentPort"></select></label>
        <label>offset (mm)<input type="number" step="0.01" id="mOffset"
          value="0"></label>
      </div>
      <div class="row"><button class="primary" id="btnMate">Mate</button>
        ${inst.mated_to?'<button id="btnUnmate">Unmate</button>':""}</div>
      ${inst.mated_to?`<div class="mm">mated to ${inst.mated_to}</div>`:""}`}`;

  wireParamEditor();
  $("btnIsoOne").addEventListener("click", () => toggleIsolateSelected());
  $("btnHideOne").addEventListener("click", () => toggleHideSelected());
  $("btnShowAll").addEventListener("click", () => clearVisibility());
  const parentSelect = $("mParent");
  if (parentSelect) {
    const fillPorts = () => {
      const other = list.find((i) => i.instance_id === parentSelect.value);
      $("mParentPort").innerHTML =
        portList(other).map((p) => `<option>${portId(p)}</option>`).join("");
    };
    parentSelect.addEventListener("change", fillPorts); fillPorts();
    $("btnMate").addEventListener("click", () => guard(async () => {
      await api("/mate", {child: selected, child_port: $("mChildPort").value,
        parent: parentSelect.value, parent_port: $("mParentPort").value,
        offset_m: Number($("mOffset").value)/1000});
      await refresh();
    }));
    if ($("btnUnmate")) $("btnUnmate").addEventListener("click", () =>
      guard(async () => { await api("/unmate", {instance_id: selected});
                          await refresh(); }));
  }
  $("btnApply").addEventListener("click", () => guard(async () => {
    await api("/place", {instance_id: selected,
      position_m: [0,1,2].map((k)=>Number($(`px${k}`).value)/1000),
      rotation_deg: [0,1,2].map((k)=>Number($(`rx${k}`).value))});
    await refresh();
  }));
  $("btnDup").addEventListener("click", () => guard(async () => {
    const r = await api("/duplicate", {instance_id: selected});
    await refresh(); select(r.instance_id);
  }));
  $("btnDel").addEventListener("click", () => guard(async () => {
    await api("/remove", {instance_id: selected});
    selected = null; await refresh();
  }));
}

function renderRules(report) {
  if (report.empty) {
    $("rules").innerHTML = '<p class="empty">Add a part to begin.</p>';
    return;
  }
  const pill = (ok) =>
    `<span class="pill ${ok?"pass":"fail"}">${ok?"PASS":"FAIL"}</span>`;
  $("rules").innerHTML = `
    <div class="rule"><span>Interference</span>
      <span>${pill(report.interference.passed)}</span></div>
    <div class="rule"><span>Stability
      <span class="d">${(report.stability.margin_m*1000).toFixed(1)} mm</span></span>
      <span>${pill(report.stability.passed)}</span></div>
    <div class="rule"><span>Deflection
      <span class="d">${(report.deflection.worst_m*1000).toFixed(3)} mm</span></span>
      <span>${pill(report.deflection.passed)}</span></div>
    <div class="rule"><span>Fastener access</span>
      <span>${pill(report.access.passed)}</span></div>
    <div class="rule"><span>Mass</span>
      <span class="d">${report.mass_kg.toFixed(3)} kg</span></div>
    ${report.interference.failing.length ? `<p class="note">Overlapping:
      ${report.interference.failing.join(", ")}</p>` : ""}
    ${report.access.blocked.length ? `<p class="note">Buried fasteners:
      ${report.access.blocked.join(", ")}</p>` : ""}`;
}

function dismissWelcome() {
  welcomeDismissed = true;
  try { sessionStorage.setItem("franklin.studio.welcomeDismissed", "1"); }
  catch (e) {}
  syncWelcome();
}
function syncWelcome() {
  const welcome = $("welcome");
  const main = document.querySelector("main");
  const occupied = !!(
    (scene && !scene.empty) ||
    ghostScene ||
    pendingProposal ||
    studioMode === "ai"
  );
  if (welcome) welcome.hidden = occupied || welcomeDismissed;
  if (main) {
    main.classList.toggle(
      "empty",
      !!(scene && scene.empty) && !ghostScene && !pendingProposal
    );
  }
}

// --------------------------------------------------------------- events
async function refresh(reframe) {
  if (sim) closeSim();   // geometry changed, so the recording no longer matches
  scene = await api("/scene-manifest");
  const manifest = scene;
  const assetPromise = hydrateSceneAssets(manifest);
  $("designName").value = scene.name;
  syncWelcome();
  if (reframe) frameAll(true);
  if (selected && (scene.empty ||
      !scene.instances.some((i) => i.instance_id === selected))) selected = null;
  buildBuffers(); draw(); renderSide();
  $("btnUndo").disabled = !scene.can_undo;
  $("btnRedo").disabled = !scene.can_redo;
  renderJoints(scene.empty ? {axes: []} : await api("/joints"));
  renderRequirements(await api("/requirements"));
  renderTimeline();
  // Design rules and validation can take minutes on large assemblies (interference
  // + build-access planning). Run them after the geometry is on screen so the busy
  // veil never hides a design that has already loaded. They start after the part
  // meshes arrive so they do not compete with the asset requests on the server.
  await assetPromise;
  if (scene === manifest) {
    buildBuffers(); draw();
    if (reframe) frameAll(true);
  }
  refreshChecks();
}

let checksRunning = false;
let checksPending = false;
function showChecking() {
  if (scene && scene.empty) return;
  const rules = $("rules");
  if (rules) rules.innerHTML = '<p class="empty">Checking design rules… (large designs can take a minute or two)</p>';
  const vlist = $("validationList");
  if (vlist) vlist.innerHTML = '<p class="empty">Running validation in the background…</p>';
}
async function refreshChecks() {
  showChecking();
  if (checksRunning) { checksPending = true; return; }
  checksRunning = true;
  try {
    do {
      checksPending = false;
      showChecking();
      const rules = $("rules");
      try { renderRules(await api("/report")); }
      catch (e) { if (rules) rules.innerHTML = `<p class="empty">${esc(e.message || e)}</p>`; }
      await refreshValidation();
    } while (checksPending);
  } finally {
    checksRunning = false;
  }
}

function renderJoints(payload) {
  const axes = (payload && payload.axes) || [];
  jointAxes = axes;
  const jc = $("jointCount");
  if (jc) jc.textContent = axes.length;
  if (!axes.length) {
    $("joints").innerHTML =
      `<p class="empty">No joints declared. Mate a part with a prismatic or ` +
      `revolute joint to give the design a degree of freedom.</p>`;
    draw();
    return;
  }
  $("joints").innerHTML = axes.map((a) => `
    <div class="jointrow">
      <span>${a.instance_id} <span class="std">${a.kind}</span></span>
      <span class="val" id="jv_${a.instance_id}">${a.pose.toFixed(2)} ${a.unit}</span>
      <input type="range" data-joint="${a.instance_id}" data-si="${a.si_unit}"
             min="${a.lower}" max="${a.upper}" value="${a.pose}"
             step="${(a.upper-a.lower)/200}">
    </div>`).join("") +
    `<div style="display:flex;gap:.35rem;margin-top:.3rem">
       <button class="primary" id="btnDrive">Simulate move</button>
       <button id="btnDrop">Drop test</button>
     </div>`;

  $("joints").querySelectorAll("[data-joint]").forEach((el) => {
    const scale = el.dataset.si === "m" ? 1000 : 180/Math.PI;
    el.addEventListener("input", () => {
      $(`jv_${el.dataset.joint}`).textContent =
        `${Number(el.value).toFixed(2)} ${el.dataset.si === "m" ? "mm" : "deg"}`;
      // Live pose: send SI, the slider is already in display units.
      el.dataset.target = String(Number(el.value)/scale*(el.dataset.si==="m"?1:1));
    });
    el.addEventListener("change", () => {
      const si = Number(el.value)/(el.dataset.si === "m" ? 1000 : 180/Math.PI);
      el.dataset.target = String(si);
      guard(async () => {
        await api("/pose", {instance_id: el.dataset.joint, value: si});
        await refresh();
      });
    });
  });
  $("btnDrive").addEventListener("click", () => runSimulation("drive"));
  $("btnDrop").addEventListener("click", () => runSimulation("drop"));
}

function renderRequirements(payload) {
  const rc = $("reqCount");
  if (rc) {
    const results = (payload && payload.results) || [];
    rc.textContent = results.length
      ? `${payload.passed_count}/${payload.total}` : "0";
  }
  if (!payload || payload.empty || !payload.results || !payload.results.length) {
    $("reqs").innerHTML =
      `<p class="empty">None declared. A requirement is a target stored with ` +
      `the design and rechecked on every edit.</p>`;
    return;
  }
  const rows = payload.results.map((r) => {
    const state = !r.evaluated ? "unknown" : (r.passed ? "pass" : "fail");
    const measured = r.measured === null || r.measured === undefined
      ? "—" : `${Number(r.measured).toPrecision(4)} ${r.unit}`;
    const target = r.target === null || r.target === undefined
      ? "" : `${r.comparator} ${Number(r.target).toPrecision(4)}`;
    const subject = r.subject || "";
    return `<div class="jointrow" data-select="${esc(subject)}" title="${esc(r.detail||'')}">
      <span><span class="pill ${state}">${state.toUpperCase()}</span> ${esc(r.id)}</span>
      <span class="val">${measured} ${target}</span></div>`;
  }).join("");
  $("reqs").innerHTML =
    `<p class="std">${payload.passed_count} of ${payload.total} met</p>${rows}`;
  $("reqs").querySelectorAll("[data-select]").forEach((el) => {
    el.addEventListener("click", () => {
      const id = el.dataset.select;
      if (id && sceneHasInstance(id)) select(id);
    });
  });
  syncRequirementsSide();
}

let orbiting = false, lastX = 0, lastY = 0, moved = 0;
canvas.addEventListener("pointerdown", (e) => {
  canvas.setPointerCapture(e.pointerId);
  moved = 0; lastX = e.clientX; lastY = e.clientY;
  if (studioMode === "ai") { orbiting = true; return; }
  // Sculpting owns the left button while a sculpt is open; orbiting moves to
  // the middle button and to left-drag off the mesh, so the camera is still
  // reachable without leaving the mode.
  if (sculpt.active && e.button === 0) {
    const hit = sculptRaycast(e.clientX, e.clientY);
    if (hit) {
      sculpt.invert = e.altKey;
      sculptBeginStroke(hit);
      sculptFlush(true);
      return;
    }
  }
  if (mode !== "measure") {
    const handle = pickGizmo(e.clientX, e.clientY);
    if (handle !== null) { beginDrag(handle, e.clientX, e.clientY); return; }
  }
  orbiting = true;
});
canvas.addEventListener("pointermove", (e) => {
  if (drag) { beginInteraction(); updateDrag(e.clientX, e.clientY, e.shiftKey); return; }
  if (sculpt.active && !orbiting) {
    const hit = sculptRaycast(e.clientX, e.clientY);
    if (sculpt.stroke) {
      if (hit) {
        // Skip samples that have barely moved: a stationary pointer would
        // otherwise pile dabs on one spot and punch a hole through the surface.
        const last = sculpt.stroke.samples[sculpt.stroke.samples.length - 1];
        const step = Math.hypot(hit[0]-last[0], hit[1]-last[1], hit[2]-last[2]);
        if (step > sculpt.radius_m * 0.25) {
          sculpt.stroke.samples.push(hit);
          sculptFlush(true);
        }
      }
      sculpt.cursor = hit ? [hit, sculptSurfaceNormal(hit)] : null;
      draw();
      return;
    }
    sculpt.cursor = hit ? [hit, sculptSurfaceNormal(hit)] : null;
    canvas.style.cursor = hit ? "none" : "crosshair";
    draw();
    if (hit) return;
  }
  if (!orbiting) {
    if (studioMode === "ai") return;
    const portHit = (mode === "mate" || selected) ? pickPort(e.clientX, e.clientY) : null;
    hoveredPort = portHit;
    const nextHover = portHit ? portHit.instance_id : pickPart(e.clientX, e.clientY);
    if (nextHover !== hovered) {
      hovered = nextHover;
      buildBuffers();
    }
    canvas.style.cursor =
      pickGizmo(e.clientX, e.clientY) !== null ? "grab"
      : (portHit ? "pointer"
      : (hovered ? "crosshair" : "crosshair"));
    if (mode === "mate") {
      $("readout").style.display = "block";
      if (mateFrom && portHit) {
        $("readout").textContent =
          `mate: ${mateFrom.port_id} → ${portHit.instance_id}.${portHit.port_id}`;
      } else if (mateFrom) {
        $("readout").textContent =
          `mate: from ${mateFrom.instance_id}.${mateFrom.port_id} — click parent connector`;
      } else if (portHit) {
        $("readout").textContent =
          `mate: ${portHit.instance_id}.${portHit.port_id} (${portHit.kind})`;
      } else {
        $("readout").textContent = "mate: click the child connector";
      }
    }
    draw();
    return;
  }
  beginInteraction();
  moved += Math.abs(e.clientX-lastX) + Math.abs(e.clientY-lastY);
  yaw += (e.clientX-lastX)*0.01;
  pitch = Math.max(-1.5, Math.min(1.5, pitch + (e.clientY-lastY)*0.01));
  activeView = null;
  lastX = e.clientX; lastY = e.clientY; updateCube(); draw();
});
canvas.addEventListener("pointerup", (e) => {
  if (drag) { endDrag(); orbiting = false; return; }
  if (sculpt.stroke) { orbiting = false; sculptEndStroke(); return; }
  orbiting = false;
  if (studioMode === "ai" || moved >= 4) return;
  if (mode === "mate") {
    mateClick(pickPort(e.clientX, e.clientY));
    return;
  }
  const hit = pickPart(e.clientX, e.clientY);
  if (mode === "measure") { measureClick(hit); return; }
  select(hit);
});
canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  // Down to 3 mm framing so a fastener head fills the view.
  beginInteraction();
  dist = Math.max(0.003, Math.min(30, dist + e.deltaY*dist*0.0012));
  syncZoomSlider();
  draw();
}, {passive:false});
window.addEventListener("keydown", (e) => {
  const target = e.target;
  if (e.defaultPrevented || e.isComposing ||
      (target instanceof HTMLElement &&
       (target.isContentEditable || target.closest("input, textarea, select")))) return;
  if (studioMode === "ai" &&
      (e.key === "Delete" || ["b", "g", "r", "m", "c", "t"].includes(e.key.toLowerCase()))) return;
  if (e.key === "Delete" && selected)
    guard(async () => { await api("/remove", {instance_id: selected});
                        selected = null; await refresh(); });
  if (e.key === "f") { frameAll(true); }
  if (e.key === "o" && !e.ctrlKey && !e.metaKey) toggleProjection();
  if (e.key === "#" || (e.key === "3" && e.shiftKey)) toggleGrid();
  if (e.key === "v" && !e.ctrlKey && !e.metaKey) toggleRenderStyle();
  if (e.key === "t" && !e.ctrlKey && !e.metaKey) setTerrainOpen(!terrainOpen);
  if (e.key.toLowerCase() === "b" && (e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey) {
    e.preventDefault();
    if (!e.repeat) $("btnSculpt").click();
  }
  if (e.key === "s" && !e.ctrlKey && !e.metaKey) { $("btnSection").click(); }
  if (e.key === "g") setMode("move");
  if (e.key === "r") setMode("rotate");
  if (e.key === "m") setMode("measure");
  if (e.key === "c" && !e.ctrlKey && !e.metaKey) setMode("mate");
  if (e.key === "h" && !e.altKey) toggleHideSelected();
  if (e.key === "h" && e.altKey) { e.preventDefault(); clearVisibility(); }
  if (e.key === "i" && !e.ctrlKey && !e.metaKey) toggleIsolateSelected();
  if (e.key === "Escape") {
    if (mode === "mate" && mateFrom) {
      mateFrom = null;
      $("readout").textContent = "mate: click the child connector";
      draw();
    } else if (isolated || hidden.size) {
      clearVisibility();
    }
  }
  // Numeric standard views, the convention every CAD package shares: the
  // view cube's faces are reachable without moving the pointer off the model.
  const NUM_VIEWS = {
    "0": "iso", "1": "front", "2": "back", "3": "right",
    "4": "left", "5": "top", "6": "bottom",
  };
  if (NUM_VIEWS[e.key] && !e.ctrlKey && !e.metaKey) setView(NUM_VIEWS[e.key]);
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
    e.preventDefault(); $("btnSave").click();
  }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "n") {
    e.preventDefault(); newTab();
  }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
    e.preventDefault();
    guard(async () => {
      await api(e.shiftKey ? "/redo" : "/undo", {}); await refresh();
    });
  }
});
new ResizeObserver(draw).observe(canvas);

function setMode(next) {
  mode = next;
  measurePair = null;
  mateFrom = null;
  hoveredPort = null;
  $("modeMove").classList.toggle("on", mode === "move");
  $("modeRotate").classList.toggle("on", mode === "rotate");
  $("modeMeasure").classList.toggle("on", mode === "measure");
  $("modeMate").classList.toggle("on", mode === "mate");
  document.querySelector("main").classList.toggle("measuring", mode === "measure");
  document.querySelector("main").classList.toggle("mating", mode === "mate");
  canvas.style.cursor = (mode === "measure" || mode === "mate") ? "crosshair" : "";
  if (mode === "measure") {
    measureFrom = null;
    $("readout").style.display = "block";
    $("readout").textContent = "measure: click the first part";
  } else if (mode === "mate") {
    $("readout").style.display = "block";
    $("readout").textContent = "mate: click the child connector";
  } else {
    measureFrom = null;
    $("readout").style.display = "none";
  }
  draw();
}
async function mateClick(portHit) {
  if (!portHit) {
    mateFrom = null;
    $("readout").textContent = "mate: click the child connector";
    draw();
    return;
  }
  if (!mateFrom) {
    mateFrom = portHit;
    selected = portHit.instance_id;
    buildBuffers();
    $("readout").textContent =
      `mate: from ${portHit.instance_id}.${portHit.port_id} — click parent connector`;
    draw();
    return;
  }
  if (mateFrom.instance_id === portHit.instance_id
      && mateFrom.port_id === portHit.port_id) {
    mateFrom = null;
    $("readout").textContent = "mate: click the child connector";
    draw();
    return;
  }
  const child = mateFrom;
  const parent = portHit;
  mateFrom = null;
  const intent = guessMateIntent(child.kind, parent.kind);
  await guard(async () => {
    const result = await api("/mate-intent", {
      child: child.instance_id,
      child_port: child.port_id,
      parent: parent.instance_id,
      parent_port: parent.port_id,
      intent,
    });
    if (result.ok) {
      toast(`Mated ${child.port_id} → ${parent.port_id} (${intent})`, "ok");
    } else {
      toast(result.failure || result.error || "Mate rejected", "err");
    }
    await refresh();
    select(child.instance_id);
    $("readout").style.display = "block";
    $("readout").textContent = result.ok
      ? `mate: ${intent} applied — click next child connector`
      : `mate: failed — ${result.failure || "see checks"}`;
  });
}
function toggleHideSelected() {
  if (!selected) { toast("Select a part to hide", "err"); return; }
  if (hidden.has(selected)) hidden.delete(selected);
  else hidden.add(selected);
  if (isolated === selected) isolated = null;
  buildBuffers(); draw(); renderSide();
  toast(hidden.has(selected) ? `Hidden ${selected}` : `Shown ${selected}`, "ok");
}
function toggleIsolateSelected() {
  if (!selected) { toast("Select a part to isolate", "err"); return; }
  isolated = (isolated === selected) ? null : selected;
  buildBuffers(); draw(); renderSide();
  toast(isolated ? `Isolated ${isolated}` : "Isolation cleared", "ok");
}
function clearVisibility() {
  hidden.clear();
  isolated = null;
  buildBuffers(); draw(); renderSide();
  toast("All parts visible", "ok");
}

// Distance between two parts: centre to centre, per axis, and the shortest
// gap between their envelopes -- which is the number that tells you whether
// something fits.
function measureClick(instanceId) {
  if (!instanceId) { measureFrom = null; measurePair = null;
    $("readout").textContent = "measure: click the first part"; draw(); return; }
  if (!measureFrom) {
    measureFrom = instanceId; measurePair = null;
    selected = instanceId; buildBuffers(); draw();
    $("readout").textContent =
      `measure: from ${instanceId} — click the second part`;
    return;
  }
  const list = scene.instances;
  const a = list.find((i) => i.instance_id === measureFrom);
  const b = list.find((i) => i.instance_id === instanceId);
  const from = measureFrom;
  measureFrom = null;
  if (!a || !b || a === b) {
    measurePair = null;
    $("readout").textContent = "measure: pick two different parts"; draw(); return;
  }
  measurePair = {a: from, b: instanceId};
  selected = instanceId; buildBuffers();
  const d = [0,1,2].map((k) => b.position_m[k] - a.position_m[k]);
  const centre = Math.hypot(...d);
  // Axis-wise separation of the two bounding boxes; zero on an axis means they
  // overlap along it, so the reported gap is a true 3D clearance.
  const gaps = [0,1,2].map((k) => Math.max(
    a.bounds_m.minimum[k] - b.bounds_m.maximum[k],
    b.bounds_m.minimum[k] - a.bounds_m.maximum[k], 0));
  const clearance = Math.hypot(...gaps);
  const mm = (v) => (v*1000).toFixed(3);
  $("readout").innerHTML =
    `<b>${a.part_name}</b> → <b>${b.part_name}</b> &nbsp; ` +
    `centre ${mm(centre)} mm &nbsp; ` +
    `Δ ${mm(d[0])}, ${mm(d[1])}, ${mm(d[2])} mm &nbsp; ` +
    `gap ${clearance < 1e-9 ? "0 (touching or overlapping)" : mm(clearance)+" mm"}`;
  draw();
}
$("modeMove").addEventListener("click", () => setMode("move"));
$("modeRotate").addEventListener("click", () => setMode("rotate"));
$("modeMeasure").addEventListener("click", () => setMode("measure"));
$("modeMate").addEventListener("click", () => setMode("mate"));
$("btnIsolate").addEventListener("click", () => toggleIsolateSelected());
$("btnHide").addEventListener("click", () => toggleHideSelected());
$("btnUndo").addEventListener("click", () => guard(async () => {
  await api("/undo", {}); await refresh();
}));
$("btnRedo").addEventListener("click", () => guard(async () => {
  await api("/redo", {}); await refresh();
}));
$("btnFab").addEventListener("click", () => window.open("/fabrication", "_blank"));
$("btnBuildability").addEventListener("click", () => window.open("/buildability", "_blank"));
$("btnEvidence").addEventListener("click", () => window.open("/evidence", "_blank"));
$("btnPhysics").addEventListener("click", () => window.open("/physics", "_blank"));
$("btnDiscover").addEventListener("click", () => window.open("/discover", "_blank"));
$("btnPhysicsSide").addEventListener("click", () => $("btnPhysics").click());
$("btnEvidenceSide").addEventListener("click", () => $("btnEvidence").click());
$("btnReference").addEventListener("click", () => window.open("/reference", "_blank"));
$("btnRefChecks").addEventListener("click", () =>
  window.open("/reference/check-tables", "_blank"));
$("btnReferenceSide").addEventListener("click", () => $("btnReference").click());
$("btnBuildabilitySide").addEventListener("click", () => $("btnBuildability").click());
$("btnDrawing").addEventListener("click", () => {
  // Draw what is selected when something is; otherwise the page picks the
  // first part that actually has to be made.
  const sel = selected ? `?instance=${encodeURIComponent(selected)}` : "";
  window.open(`/drawing${sel}`, "_blank");
});
$("btnDrawingSide").addEventListener("click", () => $("btnDrawing").click());
$("btnExportStep").addEventListener("click", () => guard(async () => {
  const r = await api("/export-step", {});
  toast(`STEP exported to ${r.path} (${r.sha256.slice(0,12)}…)`, "ok");
}));
$("btnExportDxf").addEventListener("click", () => guard(async () => {
  const r = await api("/export-dxf", {});
  const n = r.profile_count ?? 0;
  toast(
    `DXF exported to ${r.path} (${n} profile${n === 1 ? "" : "s"}; estimated, not measured)`,
    "ok"
  );
}));
async function downloadShopKit(path) {
  const url = path || "/api/shop-package";
  const res = await fetch(url, { credentials: "same-origin" });
  const type = (res.headers.get("content-type") || "").toLowerCase();
  if (!res.ok || type.indexOf("json") >= 0) {
    if (path && path.indexOf("prompt-to-fab-ready") >= 0) {
      return downloadShopKit("/api/shop-package");
    }
    let msg = "shop kit unavailable";
    try {
      const body = await res.json();
      msg = body.error || msg;
    } catch (err) {}
    toast(msg, "err");
    return;
  }
  const blob = await res.blob();
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = path && path.indexOf("fab-ready") >= 0
    ? "physide-fab-kit.zip"
    : "physide-shop-package.zip";
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(a.href);
}
if ($("btnShopPackage")) {
  $("btnShopPackage").addEventListener("click", () => guard(async () => {
    await downloadShopKit("/api/shop-package");
    toast("Shop kit from this host disk (not S3)", "ok");
  }));
}
function openPublishPackageModal() {
  const modal = $("publishPackageModal");
  if (!modal) return;
  if ($("pubTitle") && !$("pubTitle").value) $("pubTitle").value = $("designName").value || "";
  if (typeof modal.showModal === "function") modal.showModal();
  else modal.setAttribute("open", "");
}
function closePublishPackageModal() {
  const modal = $("publishPackageModal");
  if (!modal) return;
  if (typeof modal.close === "function") modal.close();
  else modal.removeAttribute("open");
}
if ($("btnPublishPackage")) $("btnPublishPackage").addEventListener("click", openPublishPackageModal);
if ($("btnPublishPackageHeader")) $("btnPublishPackageHeader").addEventListener("click", openPublishPackageModal);
if ($("pubClose")) $("pubClose").addEventListener("click", closePublishPackageModal);
if ($("pubCancel")) $("pubCancel").addEventListener("click", closePublishPackageModal);
if ($("btnPackagePage")) $("btnPackagePage").addEventListener("click", () => window.open("/package", "_blank"));
if ($("pubSubmit")) {
  $("pubSubmit").addEventListener("click", () => guard(async () => {
    const payload = {
      title: ($("pubTitle") && $("pubTitle").value.trim()) || $("designName").value || "Untitled device",
      package_id: ($("pubPkgId") && $("pubPkgId").value.trim()) || "",
      version: ($("pubVersion") && $("pubVersion").value.trim()) || "0.1.0",
      author_name: ($("pubAuthor") && $("pubAuthor").value.trim()) || "",
      license_hardware: ($("pubLicHw") && $("pubLicHw").value) || "LicenseRef-Franklin-Private",
      license_software: ($("pubLicSw") && $("pubLicSw").value) || "LicenseRef-Franklin-Private",
      license_documentation: ($("pubLicDocs") && $("pubLicDocs").value) || "LicenseRef-Franklin-Private",
      description: ($("pubDescription") && $("pubDescription").value.trim()) || "",
      note: ($("pubNote") && $("pubNote").value.trim()) || "Published locally from Studio",
    };
    const r = await api("/device-package/export", payload);
    closePublishPackageModal();
    toast(`Published ${r.package_id} (${String(r.package_sha256 || "").slice(0, 12)})`, "ok");
    if (r.page_url) window.open(r.page_url, "_blank");
  }));
}
if ($("btnImportPackage")) {
  $("btnImportPackage").addEventListener("click", () => $("packageFile").click());
}
if ($("packageFile")) {
  $("packageFile").addEventListener("change", (e) => {
    const file = e.target.files && e.target.files[0];
    e.target.value = "";
    if (!file) return;
    guard(async () => {
      const data_url = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = () => reject(new Error("failed to read .fdev.zip file"));
        reader.readAsDataURL(file);
      });
      const r = await api("/device-package/import", {filename: file.name, data_url});
      selected = null;
      await refresh(true);
      const diffs = (r.evidence_diff || []).filter((d) => d.status === "differ").length;
      toast(`Imported ${r.package_id} (${r.instance_count} parts, ${diffs} evidence diff(s))`, "ok");
      if (r.page_url) window.open(r.page_url, "_blank");
    });
  });
}
$("btnImportStep").addEventListener("click", () => $("stepFile").click());
$("stepFile").addEventListener("change", (e) => {
  const file = e.target.files && e.target.files[0];
  e.target.value = "";
  if (!file) return;
  guard(async () => {
    const data_url = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(new Error("failed to read STEP file"));
      reader.readAsDataURL(file);
    });
    const r = await api("/upload-step", {filename: file.name, data_url});
    selected = r.instance_id;
    await refresh(true);
    toast(`Imported ${file.name} (${r.display_triangle_count} tris)`, "ok");
  });
});
$("btnFit").addEventListener("click", () => { frameAll(true); });
$("btnCablePaths").addEventListener("click", (event) => {
  const button = event.currentTarget;
  button.setAttribute("aria-pressed", button.getAttribute("aria-pressed") === "true" ? "false" : "true");
  buildBuffers();
  draw();
});
function syncZoomSlider() {
  const el = $("zoomSlider");
  if (!el) return;
  const lo = 0.003, hi = 30;
  const t = Math.log(Math.max(lo, dist) / lo) / Math.log(hi / lo);
  el.value = String(Math.round(Math.max(0, Math.min(100, t * 100))));
}
function applyZoomSlider() {
  const el = $("zoomSlider");
  if (!el) return;
  const t = Number(el.value) / 100;
  dist = 0.003 * Math.pow(30 / 0.003, t);
  draw();
}
if ($("zoomSlider")) {
  $("zoomSlider").addEventListener("input", applyZoomSlider);
  syncZoomSlider();
}

function setProjection(next) {
  projectionMode = next === "ortho" ? "ortho" : "perspective";
  const btn = $("btnProjection");
  btn.textContent = projectionMode === "ortho" ? "Ortho" : "Persp";
  btn.classList.toggle("on", projectionMode === "ortho");
  draw();
}
function toggleProjection() {
  setProjection(projectionMode === "ortho" ? "perspective" : "ortho");
}
$("btnProjection").addEventListener("click", toggleProjection);

function setRenderStyle(next) {
  renderStyle = next === "realistic" ? "realistic" : "drafting";
  const btn = $("btnRenderStyle");
  btn.textContent = realistic() ? "Realistic" : "Drafting";
  btn.classList.toggle("on", realistic());
  // The grid is a drafting instrument: against a studio backdrop it reads as a
  // floor made of graph paper. Kept, because losing the size reference
  // entirely is worse, but pushed right down.
  draw();
}
function toggleRenderStyle() {
  setRenderStyle(realistic() ? "drafting" : "realistic");
}
$("btnRenderStyle").addEventListener("click", toggleRenderStyle);

function setGrid(next) {
  showGrid = Boolean(next);
  const btn = $("btnGrid");
  if (btn) {
    btn.textContent = showGrid ? "Grid" : "No grid";
    btn.classList.toggle("on", !showGrid);
  }
  draw();
}
function toggleGrid() { setGrid(!showGrid); }
if ($("btnGrid")) $("btnGrid").addEventListener("click", toggleGrid);
function setGround(next) {
  showGround = Boolean(next);
  const btn = $("btnGround");
  if (btn) {
    btn.textContent = showGround ? "Ground" : "No ground";
    btn.classList.toggle("on", !showGround);
  }
  draw();
}
function toggleGround() { setGround(!showGround); }
if ($("btnGround")) $("btnGround").addEventListener("click", toggleGround);

// --------------------------------------------------- generated environment
//
// The terrain is not drawn by anything new. `world_instances()` returns
// ordinary instances carrying a display mesh and `category="environment"`, so
// they go through the same scene manifest, asset cache and PBR path as every
// part. What had been missing was not a renderer — it was anyone putting a
// world into a document.
let terrainOpen = false;
let terrainKindsLoaded = false;
let terrainBusy = false;
let terrainPending = null;
let terrainEpoch = 0;

function terrainSetReadout(text, warn) {
  const box = $("terrainReadout");
  if (!box) return;
  box.textContent = text || "";
  box.style.color = warn ? "var(--warn, #c08a2e)" : "";
}

async function ensureTerrainKinds() {
  if (terrainKindsLoaded) return;
  const payload = await api("/environment/kinds");
  const select = $("terrainKind");
  select.innerHTML = (payload.kinds || [])
    .map((row) => `<option value="${row.kind}" title="${(row.notes || "").replace(/"/g, "&quot;")}"`
                  + `${row.kind === "rough" ? " selected" : ""}>${row.kind}</option>`)
    .join("");
  if (payload.active && payload.active.kind) {
    select.value = payload.active.kind;
    if (payload.active.seed != null) $("terrainSeed").value = payload.active.seed;
  }
  terrainKindsLoaded = true;
}

async function applyTerrain() {
  // Coalesce rather than queue. Dragging the difficulty slider produces
  // requests far faster than terrain can be generated and meshed, and a queue
  // would spend a second replaying every intermediate value the pointer
  // happened to cross.
  if (terrainBusy) {
    terrainPending = true;
    return;
  }
  terrainBusy = true;
  const epoch = ++terrainEpoch;
  try {
    do {
      terrainPending = false;
      const payload = await api("/environment", {
        kind: $("terrainKind").value,
        seed: Number($("terrainSeed").value) || 0,
        difficulty: Number($("terrainDifficulty").value) / 100,
      });
      if (epoch !== terrainEpoch) return;
      const display = payload.display || {};
      const field = display.terrain;
      const bits = [`${payload.kind}#${payload.seed}`,
                    `${display.collision_geoms} collision geom(s)`,
                    `${(display.triangles || 0).toLocaleString()} tris`];
      if (field) {
        bits.push(`${field.relief_m.toFixed(2)} m relief`);
        bits.push(`max ${field.max_slope_deg.toFixed(0)}°`);
      }
      bits.push(`spawn ${payload.spawn_m.map((v) => v.toFixed(1)).join(", ")}`);
      terrainSetReadout(bits.join(" · "),
                        field ? field.max_slope_deg > 40 : false);
      await spliceEnvironment(payload);
    } while (terrainPending);
  } catch (error) {
    terrainSetReadout(`terrain failed: ${error.message}`, true);
  } finally {
    // Released in `finally` and never inside the loop. Held across a failing
    // await, this flag latches on and the whole panel stops responding with no
    // visible cause — which is exactly what it did the first time.
    terrainBusy = false;
  }
}

// Replace only the environment instances in the live scene.
//
// The alternative, `refresh()`, rebuilds the manifest for every instance in
// the document: 25 MB and three seconds to change one piece of ground. The
// server already returns the manifest entries for what it touched, so this
// removes the old environment, appends the new, and asks the existing asset
// loader for the mesh — about 50 KB.
async function spliceEnvironment(payload) {
  if (!scene || !Array.isArray(scene.instances)) {
    await refresh(false);
    return;
  }
  const dropped = new Set(payload.removed_ids || []);
  scene.instances = scene.instances.filter((item) => !dropped.has(item.instance_id));
  for (const entry of payload.manifest || []) {
    scene.instances.push(entry);
  }
  if (payload.revision != null) scene.revision = payload.revision;
  // Hydrate BEFORE building buffers, not after.
  //
  // The obvious order — draw the proxy immediately, upgrade when the asset
  // lands — is right when the asset is slow. Measured, it is not: the fetch is
  // 6 ms because it is a small gzipped binary from a warm cache, while
  // buildBuffers is 1.2 s because it rebuilds every instance in the document.
  // Drawing the proxy first bought a frame nobody sees and cost a second
  // rebuild of all seventy-six.
  await hydrateSceneAssets({ revision: scene.revision,
                             instances: payload.manifest || [] });
  buildBuffers(); draw(); renderSide();
}

async function setTerrainOpen(next) {
  const want = Boolean(next);
  if (!want) {
    await clearTerrain();
    return;
  }
  terrainOpen = true;
  const row = $("terrainRow");
  const btn = $("btnTerrain");
  if (row) row.hidden = false;
  if (btn) btn.classList.toggle("on", true);
  await ensureTerrainKinds();
  await applyTerrain();
}

async function clearTerrain() {
  // Invalidate any in-flight generate. Otherwise Remove races applyTerrain
  // and the ground comes back after the user asked it gone.
  terrainEpoch += 1;
  terrainPending = false;
  try {
    const payload = await api("/environment", { kind: null });
    terrainSetReadout(payload.detail || "cleared — back on the default plane");
    await spliceEnvironment(payload);
    terrainOpen = false;
    const row = $("terrainRow");
    const btn = $("btnTerrain");
    if (row) row.hidden = true;
    if (btn) btn.classList.remove("on");
  } catch (error) {
    terrainSetReadout(`clear failed: ${error.message}`, true);
  }
}

if ($("btnTerrain")) {
  $("btnTerrain").addEventListener("click", () => setTerrainOpen(!terrainOpen));
}
if ($("btnTerrainRemove")) {
  $("btnTerrainRemove").addEventListener("click", () => { clearTerrain(); });
}
if ($("terrainKind")) $("terrainKind").addEventListener("change", applyTerrain);
if ($("terrainSeed")) $("terrainSeed").addEventListener("change", applyTerrain);
if ($("terrainDifficulty")) {
  $("terrainDifficulty").addEventListener("input", () => {
    $("terrainDifficultyValue").textContent =
      (Number($("terrainDifficulty").value) / 100).toFixed(2);
  });
  $("terrainDifficulty").addEventListener("change", applyTerrain);
}
if ($("btnTerrainReroll")) {
  $("btnTerrainReroll").addEventListener("click", () => {
    $("terrainSeed").value = String((Number($("terrainSeed").value) || 0) + 1);
    applyTerrain();
  });
}
if ($("btnTerrainClear")) $("btnTerrainClear").addEventListener("click", clearTerrain);

// ------------------------------------------------------------- sculpt panel
const SCULPT_BRUSHES = [
  ["draw", "lay a ridge along the stroke"],
  ["inflate", "swell the region outward"],
  ["grab", "drag the surface bodily"],
  ["smooth", "average toward the neighbours"],
  ["flatten", "pull the patch onto its own plane"],
  ["pinch", "draw the surface toward the stroke"],
];
$("sculptBrushes").innerHTML = SCULPT_BRUSHES.map(([id, hint]) =>
  `<button type="button" data-brush="${id}" title="${esc(hint)}">${id}</button>`
).join("");
function sculptSelectBrush(next) {
  sculpt.brush = next;
  document.querySelectorAll("#sculptBrushes button").forEach((btn) => {
    btn.classList.toggle("on", btn.dataset.brush === next);
  });
}
$("sculptBrushes").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-brush]");
  if (btn) sculptSelectBrush(btn.dataset.brush);
});
sculptSelectBrush("draw");

function sculptSyncSliders() {
  sculpt.radius_m = Number($("sculptRadius").value) / 1000;
  sculpt.strength = Number($("sculptStrength").value) / 100;
  $("sculptRadiusValue").textContent = `${(sculpt.radius_m*1000).toFixed(1)} mm`;
  $("sculptStrengthValue").textContent = sculpt.strength.toFixed(2);
  draw();
}
$("sculptRadius").addEventListener("input", sculptSyncSliders);
$("sculptStrength").addEventListener("input", sculptSyncSliders);
for (const [id, axis] of [["sculptSymX",0], ["sculptSymY",1], ["sculptSymZ",2]]) {
  $(id).addEventListener("change", () => {
    sculpt.symmetry[axis] = $(id).checked;
  });
}

function setSculptMode(on) {
  sculpt.active = !!on;
  $("sculptPanel").hidden = !sculpt.active;
  $("sculptPanel").classList.toggle("open", sculpt.active);
  $("btnSculpt").classList.toggle("on", sculpt.active);
  if (!sculpt.active) {
    sculpt.cursor = null; sculpt.stroke = null;
    sculpt.mesh = null; sculpt.vertexCount = 0;
  }
  buildBuffers();
  draw();
}
$("btnSculpt").addEventListener("click", () => {
  setSculptMode(!sculpt.active);
  if (sculpt.active && !sculpt.name) $("sculptName").focus();
});

$("sculptBegin").addEventListener("click", () => guard(async () => {
  const name = ($("sculptName").value || "sculpt").trim();
  const kind = $("sculptBase").value;
  sculpt.name = name;
  setSculptMode(true);
  const result = await sculptPost({
    action: "begin", name, base: {kind, subdivisions: 3},
    material: MATERIALS_SCULPT_MATERIAL,
  });
  sculpt.operations = result.operations || 0;
  await refresh();
  frameAll(true);
  toast(`sculpting ${name} — ${result.triangles.toLocaleString()} triangles`, "ok");
}));

$("sculptSubdivide").addEventListener("click", () => guard(async () => {
  const result = await sculptPost({action: "subdivide", name: sculpt.name, levels: 1});
  draw();
  toast(`subdivided to ${result.triangles.toLocaleString()} triangles`, "ok");
}));

$("sculptUndo").addEventListener("click", () => guard(async () => {
  await sculptPost({action: "undo", name: sculpt.name});
  draw();
}));

$("sculptDone").addEventListener("click", () => guard(async () => {
  await sculptPost({action: "commit", name: sculpt.name});
  setSculptMode(false);
  await refresh();
  toast(`placed ${sculpt.name}`, "ok");
}));

$("sculptAnalyse").addEventListener("click", () => guard(async () => {
  const report = await api("/sculpt-check", {name: sculpt.name});
  const failed = (report.checks || []).filter((c) => !c.passed);
  if (!failed.length) {
    toast(`${sculpt.name}: all process checks pass`, "ok");
    return;
  }
  // Name the evidence class, because "overhang failed" from a measurement and
  // from a probe that found nothing are different problems.
  const detail = failed.map((c) =>
    `${c.name} (${(c.measured && c.measured.evidence) || "unknown"})`).join(", ");
  toast(`${sculpt.name}: ${detail}`, "warn");
}));

// ----------------------------------------------------------- cockpit shell
function sceneHasInstance(id) {
  return !!(scene && scene.instances &&
    scene.instances.some((i) => i.instance_id === id));
}
function setStudioMode(next, persist) {
  if (!["design", "simulate", "build", "ai"].includes(next)) return;
  studioMode = next;
  $("app").dataset.mode = next;
  document.querySelectorAll(".mode-switch button").forEach((btn) => {
    const active = btn.dataset.mode === next;
    btn.classList.toggle("on", active);
    btn.setAttribute("aria-pressed", String(active));
  });
  const proposal = $("sectAiPreview");
  if (next === "ai") $("aiProposalSlot").append(proposal);
  else $("inspectorRail").insertBefore(proposal, $("sectAerial"));
  const status = $("statusMode");
  if (status) status.textContent = next === "ai" ? "AI" : next[0].toUpperCase() + next.slice(1);
  if (next === "design") setProjectDomain("mechanical", false);
  if (next === "simulate") {
    setProjectDomain("graph", false);
    setWorkbenchTab("sim", false);
  }
  if (next === "build") {
    setProjectDomain("build", false);
    setWorkbenchTab("validation", false);
    refreshSourcingPanel();
  }
  if (next === "ai") {
    proposal.open = true;
    if (sculpt.active) setSculptMode(false);
    refreshAiLlmStatus();
    renderAiChatLog();
    try { draw(); } catch (e) {}
  }
  if (persist !== false) {
    studioModePreference = next;
    saveLayout();
  }
  syncWelcome();
}
function setProjectDomain(name, persist) {
  const panes = {
    assembly: "domainAssembly",
    mechanical: "domainMechanical",
    electronics: "domainElectronics",
    requirements: "domainRequirements",
    graph: "domainGraph",
    build: "domainBuild",
    science: "domainScience",
  };
  if (!panes[name]) return;
  projectDomain = name;
  document.querySelectorAll(".domain-nav button").forEach((btn) => {
    btn.classList.toggle("on", btn.dataset.domain === name);
  });
  Object.entries(panes).forEach(([key, id]) => {
    const el = $(id);
    if (el) el.hidden = key !== name;
  });
  if (name === "electronics") refreshElectricalPanel();
  if (name === "requirements") syncRequirementsSide();
  if (name === "graph") refreshSystemGraph();
  if (name === "build") refreshSourcingPanel();
  if (name === "science") refreshSciencePanel();
  if (persist !== false) saveLayout();
}

// Optional modules (Franklin Bio, Franklin Nano) ship outside Franklin Core and
// Core must run without them, so this panel is written around absence: it asks
// the server what is installed and prints the reason when something is not,
// rather than offering a button that would 500.
let scienceLoaded = false;
async function refreshSciencePanel(force) {
  const host = $("sciencePanel");
  if (!host || (scienceLoaded && !force)) return;
  scienceLoaded = true;
  host.innerHTML = '<p class="empty">Loading…</p>';
  let data;
  try {
    data = await (await fetch("/api/modules")).json();
  } catch (err) {
    scienceLoaded = false;
    host.innerHTML = '<p class="empty">Could not reach the server.</p>';
    return;
  }
  const rows = (data && data.modules) || [];
  const fel = '<details class="sect project-block" open><summary>FEL world model'
    + ' <span class="badge">language</span></summary>'
    + '<div class="body"><p class="std" style="margin:.15rem 0 .5rem">'
    + "DMS Institute knowledge language (published at dmsinstitute.org/fel/). "
    + "Local Studio still has a workstation compiler at /fel. Not physical_validation.</p>"
    + '<button type="button" class="primary" id="btnOpenFel">Open FEL</button>'
    + "</div></details>";
  if (!rows.length) {
    host.innerHTML = fel + '<p class="empty">No optional modules registered.</p>';
    const onlyFel = host.querySelector("#btnOpenFel");
    if (onlyFel) onlyFel.addEventListener("click", () => window.open("https://dmsinstitute.org/fel/", "_blank"));
    return;
  }
  host.innerHTML = fel + rows.map((m) => {
    const on = !!m.available;
    const title = esc(m.title) + (on
      ? ' <span class="badge">v' + esc(m.version) + "</span>"
      : ' <span class="badge">unavailable</span>');
    const body = on
      ? '<button type="button" class="primary" data-science-open="' + esc(m.id)
        + '">Open ' + esc(m.title) + "</button>"
      : '<p class="std" style="color:var(--warn)">' + esc(m.reason) + "</p>";
    return '<details class="sect project-block" open><summary>' + title + "</summary>"
      + '<div class="body"><p class="std" style="margin:.15rem 0 .5rem">'
      + esc(m.blurb) + "</p>" + body + "</div></details>";
  }).join("");
  const felBtn = host.querySelector("#btnOpenFel");
  if (felBtn) felBtn.addEventListener("click", () => window.open("https://dmsinstitute.org/fel/", "_blank"));
  host.querySelectorAll("[data-science-open]").forEach((btn) => {
    btn.addEventListener("click", () =>
      window.open("/modules/" + btn.dataset.scienceOpen, "_blank"));
  });
}
function setWorkbenchTab(name, persist) {
  const panes = {
    timeline: "wbTimeline",
    validation: "wbValidation",
    ai: "wbAi",
    graph: "wbGraph",
    terminal: "wbTerminal",
    sim: "wbSim",
  };
  if (!panes[name]) return;
  workbenchTab = name;
  document.querySelectorAll(".wb-tabs button").forEach((btn) => {
    btn.classList.toggle("on", btn.dataset.wb === name);
  });
  Object.entries(panes).forEach(([key, id]) => {
    const el = $(id);
    if (el) el.hidden = key !== name;
  });
  if (name === "ai") refreshTranscriptList();
  if (name === "validation") refreshValidation();
  if (name === "graph") refreshSystemGraph();
  if (name === "timeline") renderTimeline();
  if (persist !== false) saveLayout();
}
function renderTimeline() {
  const box = $("timelineList");
  if (!box || !scene) return;
  const rows = [];
  rows.push(`<div class="wb-row"><span class="pill ${scene.can_undo ? "pass" : "unknown"}">UNDO</span>
    <span>${scene.can_undo ? "Undo available" : "Nothing to undo"}</span>
    <span class="meta">rev ${scene.revision ?? "—"}</span></div>`);
  rows.push(`<div class="wb-row"><span class="pill ${scene.can_redo ? "pass" : "unknown"}">REDO</span>
    <span>${scene.can_redo ? "Redo available" : "Nothing to redo"}</span>
    <span class="meta">${(scene.instances || []).length} parts</span></div>`);
  if (pendingProposal) {
    rows.push(`<div class="wb-row"><span class="pill warn">PROPOSAL</span>
      <span>${esc(pendingProposal.diff_summary || "pending")}
        <div class="meta">${esc(pendingProposal.transcript_name || "")} ·
          ${esc(pendingProposal.provenance || "")}</div></span>
      <span class="meta">ghost</span></div>`);
  }
  box.innerHTML = rows.join("");
}
function syncProposalButtons() {
  const has = !!pendingProposal;
  $("btnApplyProposal").disabled = !has;
  $("btnRejectProposal").disabled = !has;
  const aiApply = $("btnAiApply");
  const aiReject = $("btnAiReject");
  if (aiApply) aiApply.disabled = !has;
  if (aiReject) aiReject.disabled = !has;
  $("aiProposalSlot").hidden = !has;
  const host = $("proposalCardHost");
  if (!host) return;
  if (!has) { host.innerHTML = ""; return; }
  const diff = pendingProposal.diff || {};
  const effects = [];
  (diff.added_instances || []).forEach((id) =>
    effects.push(`<li class="plus">+ Added instance ${esc(id)}</li>`));
  (diff.removed_instances || []).forEach((id) =>
    effects.push(`<li class="minus">– Removed instance ${esc(id)}</li>`));
  (diff.changed_instances || []).forEach((row) =>
    effects.push(`<li class="same">~ Changed ${esc(row.instance_id)} (${esc((row.fields||[]).join(", "))})</li>`));
  (diff.added_mates || []).forEach((m) =>
    effects.push(`<li class="plus">+ Mate ${esc(m)}</li>`));
  (diff.removed_mates || []).forEach((m) =>
    effects.push(`<li class="minus">– Mate ${esc(m)}</li>`));
  if (!effects.length) {
    effects.push(`<li class="same">${esc(pendingProposal.diff_summary || "no structural delta")}</li>`);
  }
  host.innerHTML = `
    <div class="proposal-card">
      <h3>Proposed revision: ${esc(pendingProposal.transcript_name || "transcript")}</h3>
      <ul class="proposal-effects">${effects.join("")}</ul>
      <div class="meta">${esc(pendingProposal.provenance || "")} ·
        ${(pendingProposal.applied_calls || []).length} mutators · ghosts in viewport</div>
    </div>`;
}
async function clearGhosts() {
  ghostScene = null;
  pendingProposal = null;
  syncProposalButtons();
  buildBuffers(); draw();
  renderTimeline();
  syncWelcome();
}
async function loadProposalGhosts() {
  try {
    ghostScene = await api("/proposal-ghost");
    buildBuffers();
    if (ghostScene && (ghostScene.full_replace || (ghostScene.after_ghosts || []).length)) {
      frameAll(true);
    } else {
      draw();
    }
    syncWelcome();
  } catch (e) {
    logTerminal("ghost: " + (e.message || e));
  }
}
async function previewActiveTranscript(force) {
  if (!activeTranscriptName) {
    toast("Select a transcript first", "err");
    return;
  }
  const body = { transcript: activeTranscriptName, force: !!force };
  const result = await api("/proposal-preview", body);
  pendingProposal = result;
  syncProposalButtons();
  renderTimeline();
  await loadProposalGhosts();
  setWorkbenchTab("timeline", false);
  toast(`Preview: ${result.diff_summary}`, "ok");
}
async function applyPendingProposal() {
  if (!pendingProposal) return;
  startAiProgress("apply", [
    { id: "digest_check", label: "Checking proposal digests…", status: "running", t_ms: 0 },
    { id: "replace_assembly", label: "Applying replace_assembly…", status: "pending", t_ms: 0 },
  ]);
  let result;
  try {
    result = await api("/proposal-apply", {
      proposal_id: pendingProposal.proposal_id,
    });
  } catch (e) {
    finishAiProgress({
      operation: "apply",
      status: "error",
      elapsed_ms: Date.now() - aiProgressStartedAt,
      stages: [{ id: "error", label: String(e.message || e), status: "error", t_ms: Date.now() - aiProgressStartedAt }],
      physical_validation: false,
    });
    throw e;
  }
  finishAiProgress(result.progress);
  const trail = progressLines(result.progress);
  if (trail) {
    aiChatHistory.push({ role: "progress", content: trail });
    renderAiChatLog();
  }
  await clearGhosts();
  await refresh(true);
  toast(`Applied · undo reverts (${(result.scene_sha256 || "").slice(0, 10)}…)`, "ok");
}
async function rejectPendingProposal() {
  if (!pendingProposal) return;
  await api("/proposal-reject", { proposal_id: pendingProposal.proposal_id });
  await clearGhosts();
  toast("Proposal rejected", "ok");
}

// ----------------------------------------------------------- AI mode chat
let aiChatHistory = [];
let aiProgressTimer = null;
let aiProgressPoll = null;
let aiProgressStartedAt = 0;
const AI_OP_TITLES = {
  propose: "Propose in progress",
  build_from_goal: "Build from goal in progress",
  apply: "Apply in progress",
};
function setAiActionBusy(busyState) {
  ["btnAiSend", "btnFabReady", "btnAiRevise", "btnAiApply", "btnAiReject", "btnAiClear"].forEach((id) => {
    const el = $(id);
    if (!el) return;
    if (busyState) {
      el.dataset.wasDisabled = el.disabled ? "1" : "0";
      el.disabled = true;
    } else if (id === "btnAiApply" || id === "btnAiReject") {
      // restore via syncProposalButtons below
    } else {
      el.disabled = false;
    }
  });
  const input = $("aiChatInput");
  if (input) input.disabled = !!busyState;
  if (!busyState) syncProposalButtons();
}
function formatAiElapsed(ms) {
  const sec = Math.max(0, Number(ms) || 0) / 1000;
  return sec < 10 ? sec.toFixed(1) + "s" : Math.round(sec) + "s";
}
function progressMark(status) {
  if (status === "done") return "✓";
  if (status === "running") return "●";
  if (status === "error") return "×";
  if (status === "skipped") return "–";
  return "·";
}
function renderAiProgress(progress) {
  const panel = $("aiProgressPanel");
  const list = $("aiProgressList");
  const title = $("aiProgressTitle");
  const elapsed = $("aiProgressElapsed");
  if (!panel || !list || !title || !elapsed) return;
  if (!progress || progress.status === "idle") {
    panel.hidden = true;
    list.innerHTML = "";
    return;
  }
  panel.hidden = false;
  const op = progress.operation || "work";
  const label = AI_OP_TITLES[op] || (op + " in progress");
  title.textContent = progress.status === "running"
    ? label
    : (progress.status === "error" ? (op + " failed") : (op + " finished"));
  const ms = progress.elapsed_ms != null
    ? progress.elapsed_ms
    : (Date.now() - aiProgressStartedAt);
  elapsed.textContent = formatAiElapsed(ms);
  const stages = progress.stages || [];
  list.innerHTML = stages.length
    ? stages.map((stage) => {
      const st = stage.status || "pending";
      const detail = stage.detail
        ? `<span class="detail">${esc(stage.detail)}</span>` : "";
      const tms = stage.t_ms != null
        ? `<span class="tms">${esc(formatAiElapsed(stage.t_ms))}</span>` : "";
      return `<li class="${esc(st)}"><span class="mark">${progressMark(st)}</span>` +
        `<span>${esc(stage.label || stage.id || "")}${detail}</span>${tms}</li>`;
    }).join("")
    : `<li class="running"><span class="mark">●</span><span>Starting…</span></li>`;
}
function stopAiProgressPoll() {
  if (aiProgressPoll) {
    clearInterval(aiProgressPoll);
    aiProgressPoll = null;
  }
  if (aiProgressTimer) {
    clearInterval(aiProgressTimer);
    aiProgressTimer = null;
  }
}
function startAiProgress(operation, seedStages) {
  stopAiProgressPoll();
  aiProgressStartedAt = Date.now();
  setAiActionBusy(true);
  renderAiProgress({
    operation,
    status: "running",
    elapsed_ms: 0,
    stages: seedStages || [{ id: "start", label: "Starting…", status: "running", t_ms: 0 }],
    physical_validation: false,
  });
  aiProgressTimer = setInterval(() => {
    const elapsed = $("aiProgressElapsed");
    if (elapsed) elapsed.textContent = formatAiElapsed(Date.now() - aiProgressStartedAt);
  }, 250);
  aiProgressPoll = setInterval(async () => {
    try {
      const data = await api("/ai-mode/progress");
      if (data && data.status && data.status !== "idle") renderAiProgress(data);
    } catch (_e) { /* keep local elapsed */ }
  }, 700);
}
function finishAiProgress(progress) {
  stopAiProgressPoll();
  if (progress) renderAiProgress(progress);
  setAiActionBusy(false);
  // Keep the finished trail visible briefly, then leave it until next op.
}
function progressLines(progress) {
  if (!progress || !(progress.stages || []).length) return "";
  return (progress.stages || []).map((s) => {
    const mark = progressMark(s.status || "");
    const t = s.t_ms != null ? ` @${formatAiElapsed(s.t_ms)}` : "";
    return `${mark} ${s.label || s.id}${t}`;
  }).join("\n");
}
async function refreshAiLlmStatus() {
  const el = $("aiLlmStatus");
  if (!el) return;
  try {
    const status = await api("/ai-mode/status");
    aiNeedsSignIn = false;
    $("aiSignIn").hidden = true;
    if (status.provider === "claude-code" && status.signed_in === false) {
      el.className = "ai-status";
      el.textContent = "Claude Code is signed out. Use Sign in with Google for Claude above.";
    } else if (status.configured) {
      el.className = "ai-status ok";
      const limits = (status.max_per_hour != null && status.max_per_day != null)
        ? ` · ≤${status.max_per_hour}/h ≤${status.max_per_day}/d`
        : "";
      el.textContent = `LLM configured · ${status.model || "model"}${limits} · commentary provisional`;
    } else {
      el.className = "ai-status";
      el.textContent = "LLM unavailable · Propose / Build from goal still work (offline morphology)";
    }
    if (status.progress && status.progress.status === "running") {
      renderAiProgress(status.progress);
    }
  } catch (e) {
    el.className = "ai-status";
    aiNeedsSignIn = e.message === "authentication_required";
    $("aiSignIn").hidden = !aiNeedsSignIn;
    el.textContent = aiNeedsSignIn
      ? "Sign in to preview AI designs. Manual mode is also available."
      : `AI status unavailable: ${e.message || e}`;
  }
}
document.addEventListener("studio-claude-login-closed", refreshAiLlmStatus);
function renderAiChatLog() {
  const box = $("aiChatLog");
  if (!box) return;
  if (!aiChatHistory.length) {
    box.innerHTML = "";
    return;
  }
  box.innerHTML = aiChatHistory.map((msg) => {
    if (msg.role === "tools") {
      return `<div class="ai-tools">${esc(msg.content)}</div>`;
    }
    if (msg.role === "progress") {
      return `<div class="ai-tools">${esc(msg.content)}</div>`;
    }
    const meta = msg.status ? `<span class="meta">${esc(msg.status)}${msg.provider ? " · " + esc(msg.provider) : ""}</span>` : "";
    return `<div class="ai-bubble ${esc(msg.role)}">${meta}${esc(msg.content)}</div>`;
  }).join("");
  box.scrollTop = box.scrollHeight;
}
function renderAiProposalPreview(payload) {
  const panel = $("aiPreviewPanel");
  const badge = $("aiPreviewBadge");
  if (!panel) return;
  const proposal = payload.proposal || {};
  const morph = proposal.morphology || {};
  const cap = proposal.capability || {};
  const reqs = payload.requirements || proposal.capability_requirements || [];
  const ee = (morph.end_effectors || [])[0] || {};
  if (badge) {
    badge.textContent = proposal.kind || (payload.pending ? "pending" : "—");
  }
  const reqRows = reqs.map((row) => {
    const check = ((proposal.requirement_check || {}).results || [])
      .find((r) => r.id === row.id);
    let mark = "—";
    if (check) {
      if (!check.evaluated) mark = "missing";
      else mark = check.passed ? "pass" : "fail";
    }
    return `<div class="req-row"><span>${esc(row.kind)} · ${esc(row.id)}
      <div class="meta">${esc(row.note || "")}</div></span>
      <span class="${mark === "pass" ? "pass" : mark === "fail" || mark === "missing" ? "fail" : "warn"}">${esc(mark)}</span></div>`;
  }).join("");
  const assumptions = (proposal.assumptions || []).map((a) => `<li>${esc(a)}</li>`).join("");
  const decomp = proposal.decomposition || {};
  const unmet = new Set(decomp.unmet || []);
  const subRows = (decomp.subcomponents || []).map((s) => {
    const mark = unmet.has(s.id) ? "unmet" : "built";
    return `<div class="req-row"><span>${esc(s.id)} · ${esc(s.goal || s.title || "")}
      <div class="meta">${esc(s.parent_id ? "attaches to " + s.parent_id : "root")}</div></span>
      <span class="${mark === "built" ? "pass" : "fail"}">${esc(mark)}</span></div>`;
  }).join("");
  panel.innerHTML = `
    <p class="std"><strong>${esc(proposal.kind || "proposal")}</strong> ·
      physical_validation=false</p>
    ${subRows ? `<p class="std">Subcomponents</p>${subRows}` : ""}
    <p class="std">Base ${esc(morph.base || "—")} · arm links ${esc(morph.arm_link_count ?? "—")} ·
      EE ${esc(ee.kind || "none")} · fingers ${esc(ee.fingers ?? "—")} ·
      grasp DoF ${esc(morph.grasp_dof ?? cap.grasp_dof_min ?? "—")}</p>
    ${reqRows || `<p class="empty">No capability requirements staged.</p>`}
    ${assumptions ? `<ul class="assumptions">${assumptions}</ul>` : ""}
    <p class="note">${esc(proposal.note || payload.note || "")}</p>`;
}
async function sendAiChatGoal() {
  if (aiNeedsSignIn) { $("aiSignIn").focus(); return; }
  const input = $("aiChatInput");
  const goal = (input && input.value || "").trim();
  if (!goal) {
    toast("Enter a design goal", "err");
    return;
  }
  aiChatHistory.push({ role: "user", content: goal });
  renderAiChatLog();
  if (input) input.value = "";
  startAiProgress("propose", [
    { id: "parse_goal", label: "Parsing goal…", status: "running", t_ms: 0 },
    { id: "decompose", label: "Splitting into subcomponents…", status: "pending", t_ms: 0 },
    { id: "calling_llm", label: "Calling LLM / offline morphology…", status: "pending", t_ms: 0 },
    { id: "dry_run", label: "Dry-run transcript…", status: "pending", t_ms: 0 },
    { id: "staging", label: "Staging proposal…", status: "pending", t_ms: 0 },
  ]);
  let result;
  try {
    result = await api("/ai-mode/chat", { goal });
  } catch (e) {
    finishAiProgress({
      operation: "propose",
      status: "error",
      elapsed_ms: Date.now() - aiProgressStartedAt,
      stages: [{ id: "error", label: String(e.message || e), status: "error", t_ms: Date.now() - aiProgressStartedAt }],
      physical_validation: false,
    });
    throw e;
  }
  finishAiProgress(result.progress);
  const trail = progressLines(result.progress);
  if (trail) aiChatHistory.push({ role: "progress", content: trail });
  (result.messages || []).filter((m) => m.role === "assistant").forEach((m) => {
    aiChatHistory.push({
      role: "assistant",
      content: m.content || "",
      status: m.status || (result.llm && result.llm.status),
      provider: m.provider,
    });
  });
  const tools = (result.tool_stream || []).map((t) =>
    `${t.tool} · ${t.status}`).join(" → ");
  if (tools) aiChatHistory.push({ role: "tools", content: tools });
  renderAiChatLog();
  renderAiProposalPreview(result);
  if (result.ok && result.pending && result.preview) {
    pendingProposal = {
      ...result.preview,
      proposal_id: result.proposal_id || (result.preview && result.preview.proposal_id),
      transcript_name: (result.preview && result.preview.transcript_name) || "ai-mode",
    };
    syncProposalButtons();
    renderTimeline();
    await loadProposalGhosts();
    setWorkbenchTab("validation", false);
    toast(`AI preview staged · Apply is digest-gated`, "ok");
  } else if (result.ok) {
    toast(result.note || "Parsed — no mutating proposal", "ok");
  } else {
    toast(result.error || "AI propose failed", "err");
  }
  await refreshAiLlmStatus();
}
function clearAiChat() {
  aiChatHistory = [];
  stopAiProgressPoll();
  renderAiChatLog();
  const progress = $("aiProgressPanel");
  if (progress) progress.hidden = true;
  const panel = $("aiPreviewPanel");
  if (panel) {
    panel.innerHTML = `<p class="empty">Enter a goal in AI mode to preview
      morphology and capability requirements. Apply is digest-gated.</p>`;
  }
  const badge = $("aiPreviewBadge");
  if (badge) badge.textContent = "—";
  const fab = $("fabReadyPanel");
  if (fab) fab.hidden = true;
}

function renderFabReadyPanel(payload) {
  const box = $("fabReadyPanel");
  const badge = $("fabReadyBadge");
  const meta = $("fabReadyMeta");
  const causesEl = $("fabReadyCauses");
  if (!box || !badge || !meta || !causesEl) return;
  box.hidden = false;
  const fabReady = !!payload.fab_ready;
  const shop = !!payload.shop_buildable;
  const status = payload.status || (fabReady ? "success" : "failed");
  let cls = "fail";
  let label = status;
  if (fabReady) { cls = "pass"; label = "fab_ready"; }
  else if (shop) { cls = "shop"; label = "shop_only"; }
  else if (status === "blocked") { cls = "blocked"; label = "blocked"; }
  badge.className = "fab-badge " + cls;
  badge.textContent = label;
  meta.textContent = [
    `status=${status}`,
    `fab_ready=${fabReady}`,
    `shop_buildable=${shop}`,
    "physical_validation=false",
  ].join(" · ");
  const items = [];
  (payload.causes || []).forEach((c) => {
    items.push(`<li class="unmet">${esc(c)}</li>`);
  });
  (payload.capability_unmet || []).forEach((row) => {
    items.push(`<li class="unmet">capability unmet · ${esc(row.kind || row.id)} · ${esc(row.detail || "")}</li>`);
  });
  (payload.capability_missing || []).forEach((row) => {
    items.push(`<li class="missing">capability missing · ${esc(row.kind || row.id)} · ${esc(row.detail || "unevaluated")}</li>`);
  });
  causesEl.innerHTML = items.length
    ? items.join("")
    : `<li>${fabReady ? "No blocking causes reported." : "No typed causes listed."}</li>`;
}

async function runPromptToFabReady() {
  if (aiNeedsSignIn) { $("aiSignIn").focus(); return; }
  const input = $("aiChatInput");
  const goal = (input && input.value || "").trim();
  if (!goal) {
    toast("Enter a design goal", "err");
    return;
  }
  aiChatHistory.push({ role: "user", content: goal });
  renderAiChatLog();
  if (input) input.value = "";
  startAiProgress("build_from_goal", [
    { id: "parse_goal", label: "Parsing goal…", status: "running", t_ms: 0 },
    { id: "seed_brief", label: "Seeding design brief…", status: "pending", t_ms: 0 },
    { id: "fab_ready_loop", label: "Designer + Part-0 fab_ready gates…", status: "pending", t_ms: 0 },
    { id: "capability_check", label: "Capability requirements…", status: "pending", t_ms: 0 },
    { id: "staging", label: "Staging Apply proposal…", status: "pending", t_ms: 0 },
  ]);
  toast("Building from goal…", "ok");
  let result;
  try {
    result = await api("/prompt-to-fab-ready", { goal, seed: 0 });
  } catch (e) {
    finishAiProgress({
      operation: "build_from_goal",
      status: "error",
      elapsed_ms: Date.now() - aiProgressStartedAt,
      stages: [{ id: "error", label: String(e.message || e), status: "error", t_ms: Date.now() - aiProgressStartedAt }],
      physical_validation: false,
    });
    throw e;
  }
  finishAiProgress(result.progress);
  const trail = progressLines(result.progress);
  if (trail) aiChatHistory.push({ role: "progress", content: trail });
  if (result.ok && result.path === "part0") {
    renderFabReadyPanel(result);
  } else {
    const fab = $("fabReadyPanel");
    if (fab) fab.hidden = true;
  }
  const summary = result.ok
    ? [
        `fab_ready=${!!result.fab_ready}`,
        `shop_buildable=${!!result.shop_buildable}`,
        `status=${result.status || "—"}`,
        "physical_validation=false",
      ].join(" · ")
    : (result.error || result.detail || "Build from goal failed");
  aiChatHistory.push({
    role: "assistant",
    content: summary + (result.note ? "\n" + result.note : ""),
    status: result.ok
      ? (result.fab_ready ? "fab_ready" : (result.status || "blocked"))
      : (result.status || "harness_failed"),
  });
  if ((result.causes || []).length) {
    aiChatHistory.push({
      role: "tools",
      content: "causes · " + (result.causes || []).join(", "),
    });
  }
  if ((result.recovery_options || []).length && !result.ok) {
    aiChatHistory.push({
      role: "tools",
      content: "recovery · " + result.recovery_options.join("; "),
    });
  }
  renderAiChatLog();
  if (result.ok && result.pending && result.preview) {
    pendingProposal = {
      ...result.preview,
      proposal_id: result.proposal_id || (result.preview && result.preview.proposal_id),
      transcript_name: (result.preview && result.preview.transcript_name) || "prompt-to-fab-ready",
    };
    syncProposalButtons();
    renderTimeline();
    await loadProposalGhosts();
    setWorkbenchTab("validation", false);
    toast(
      result.fab_ready
        ? "fab_ready staged · Apply is digest-gated (not physical_validation)"
        : "Staged with open gates · review causes before Apply",
      result.fab_ready ? "ok" : "err"
    );
  } else if (result.ok) {
    toast(result.detail || result.note || "Run finished — nothing staged", "ok");
  } else {
    await clearGhosts();
    toast(result.error || result.detail || "prompt→fab_ready failed", "err");
  }
}

async function refreshSystemGraph() {
  const targets = [$("systemGraph"), $("systemGraphSide")].filter(Boolean);
  if (!targets.length) return;
  let payload;
  try { payload = await api("/system-graph"); }
  catch (e) {
    targets.forEach((box) => { box.innerHTML = `<p class="empty">${esc(e.message || e)}</p>`; });
    return;
  }
  if (payload.empty) {
    targets.forEach((box) => {
      box.innerHTML = `<p class="empty">Add parts to see mates, drives, and nets.</p>`;
    });
    return;
  }
  let edges = payload.edges || [];
  if (graphView === "energy") edges = edges.filter((e) => e.kind === "drive" || e.kind === "net_power" || e.kind === "mate");
  if (graphView === "signal") edges = edges.filter((e) => e.kind === "net_signal" || e.kind === "drive");
  const nodes = payload.nodes || [];
  const width = 640, height = 240;
  const cols = Math.max(1, Math.ceil(Math.sqrt(nodes.length)));
  const layout = {};
  nodes.forEach((node, i) => {
    const col = i % cols;
    const row = Math.floor(i / cols);
    layout[node.id] = {
      x: 40 + col * (width - 80) / Math.max(cols - 1, 1),
      y: 36 + row * (height - 60) / Math.max(Math.ceil(nodes.length / cols) - 1, 1),
    };
  });
  const edgeSvg = edges.map((edge) => {
    const a = layout[edge.source], b = layout[edge.target];
    if (!a || !b) return "";
    return `<path class="g-edge ${esc(edge.kind)}" d="M${a.x},${a.y} L${b.x},${b.y}"
      data-select="${esc(edge.source)}"></path>`;
  }).join("");
  const nodeSvg = nodes.map((node) => {
    const p = layout[node.id];
    const on = node.id === selected ? "on" : "";
    return `<g class="g-node ${on}" data-select="${esc(node.id)}">
      <circle cx="${p.x}" cy="${p.y}" r="7"></circle>
      <text x="${p.x + 11}" y="${p.y + 3}">${esc(node.id)}</text></g>`;
  }).join("");
  const counts = payload.counts || {};
  const html = `
    <p class="std">${counts.nodes || 0} nodes · view ${esc(graphView)} ·
      ${edges.length} edges shown</p>
    <svg viewBox="0 0 ${width} ${height}" role="img" aria-label="System graph">
      ${edgeSvg}${nodeSvg}
    </svg>`;
  targets.forEach((box) => {
    box.innerHTML = html;
    box.querySelectorAll("[data-select]").forEach((el) => {
      el.addEventListener("click", () => {
        const id = el.dataset.select;
        if (id && sceneHasInstance(id)) select(id);
      });
    });
  });
}
function setStat(id, text, cls) {
  const el = $(id);
  if (!el) return;
  el.className = "stat" + (cls ? " " + cls : "");
  const b = el.querySelector("b");
  if (b) b.textContent = text;
}
function updateStatusBar(payload) {
  if (!payload || payload.empty) {
    setStat("statReqs", "—", "");
    setStat("statGeom", "—", "");
    setStat("statDyn", "—", "");
    setStat("statElec", "—", "");
    setStat("statBuild", "—", "");
    return;
  }
  const items = payload.items || [];
  const by = (source) => items.filter((i) => i.source === source);
  const score = (rows) => {
    if (!rows.length) return { text: "—", cls: "" };
    const fail = rows.filter((r) => r.status === "fail").length;
    const uneval = rows.filter((r) => r.status === "unevaluated").length;
    if (fail) return { text: fail + " failure" + (fail === 1 ? "" : "s"), cls: "fail" };
    if (uneval) return { text: uneval + " unevaluated", cls: "warn" };
    return { text: "✓", cls: "pass" };
  };
  const reqs = by("requirements");
  if (reqs.length) {
    const pass = reqs.filter((r) => r.status === "pass").length;
    setStat("statReqs", pass + "/" + reqs.length,
      pass === reqs.length ? "pass" : "fail");
  } else setStat("statReqs", "none", "");
  const geom = score(by("report"));
  setStat("statGeom", geom.text, geom.cls);
  setStat("statDyn", "sim", "");
  const elec = score(by("electrical"));
  setStat("statElec", elec.text, elec.cls);
  const total = items.length || 1;
  const passed = items.filter((i) => i.status === "pass").length;
  const pct = Math.round(100 * passed / total);
  setStat("statBuild", pct + "%", pct >= 80 ? "pass" : (pct >= 50 ? "warn" : "fail"));
}
async function refreshValidation() {
  const list = $("validationList");
  try {
    validationPayload = await api("/validation-summary");
  } catch (e) {
    setStat("statGeom", "err", "fail");
    if (list) list.innerHTML = `<p class="empty">${esc(e.message || e)}</p>`;
    return;
  }
  updateStatusBar(validationPayload);
  if (!list) return;
  if (validationPayload.empty) {
    list.innerHTML = `<p class="empty">Add parts to run validation.</p>`;
    return;
  }
  const items = validationPayload.items || [];
  list.innerHTML = items.map((item) => `
    <div class="wb-row" data-select="${esc(item.instance_id || "")}">
      <span class="pill ${item.status === "pass" ? "pass"
        : (item.status === "fail" ? "fail" : "warn")}">${esc(item.status)}</span>
      <span><b>${esc(item.source)}</b> ${esc(item.label)}
        ${item.detail ? `<div class="meta">${esc(item.detail)}</div>` : ""}</span>
      <span class="meta">${esc(item.instance_id || "")}</span>
    </div>`).join("");
  list.querySelectorAll("[data-select]").forEach((el) => {
    el.addEventListener("click", () => {
      const id = el.dataset.select;
      if (id && sceneHasInstance(id)) select(id);
    });
  });
}
async function refreshElectricalPanel() {
  const box = $("electricalPanel");
  if (!box) return;
  try {
    const payload = await api("/electrical");
    if (payload.empty) {
      box.innerHTML = `<p class="empty">No electrical parts in the assembly.</p>`;
      return;
    }
    const findings = payload.findings || [];
    box.innerHTML = `
      <p class="std">${payload.passed ? "pass" : "fail"} · demand ${payload.demand_a || 0} A ·
        supply ${payload.supply_capacity_a || 0} A</p>
      ${findings.map((f) => `
        <div class="wb-row" data-select="${esc(f.instance_id || "")}">
          <span class="pill ${f.passed ? "pass" : "fail"}">${f.passed ? "ok" : "fail"}</span>
          <span>${esc(f.code)} <div class="meta">${esc(f.detail || "")}</div></span>
          <span class="meta">${esc(f.instance_id || "")}</span>
        </div>`).join("") || `<p class="empty">No findings.</p>`}`;
    box.querySelectorAll("[data-select]").forEach((el) => {
      el.addEventListener("click", () => {
        const id = el.dataset.select;
        if (id && sceneHasInstance(id)) select(id);
      });
    });
  } catch (e) {
    box.innerHTML = `<p class="empty">${esc(e.message || e)}</p>`;
  }
}
async function refreshSourcingPanel() {
  const box = $("sourcingPanel");
  if (!box) return;
  try {
    const payload = await api("/sourcing");
    const shop = (payload.shopping_list && payload.shopping_list.order) || [];
    box.innerHTML = `
      <p class="std">${esc(payload.note || "designations only — Franklin does not purchase")}</p>
      ${shop.slice(0, 40).map((row) => `
        <div class="wb-row">
          <span class="pill same">BOM</span>
          <span>${esc(row.order_as || row.designation || row.part_id || "?")}
            <div class="meta">${esc(row.type_this || row.source || "")}</div></span>
          <span class="meta">${esc(String(row.quantity || 1))}</span>
        </div>`).join("") || `<p class="empty">Nothing to order yet.</p>`}`;
  } catch (e) {
    box.innerHTML = `<p class="empty">${esc(e.message || e)}</p>`;
  }
}
function syncRequirementsSide() {
  const src = $("reqs");
  const dst = $("reqsSide");
  if (src && dst) dst.innerHTML = src.innerHTML;
}
function instanceIdFromArgs(args) {
  if (!args || typeof args !== "object") return "";
  for (const key of ["instance_id", "child", "parent", "subject", "joint"]) {
    if (typeof args[key] === "string" && args[key]) return args[key];
  }
  return "";
}
async function refreshTranscriptList() {
  const box = $("transcriptList");
  if (!box) return;
  try {
    const payload = await api("/design-transcripts");
    transcriptSummaries = payload.transcripts || [];
  } catch (e) {
    box.innerHTML = `<p class="empty">${esc(e.message || e)}</p>`;
    return;
  }
  if (!transcriptSummaries.length) {
    box.innerHTML = `<p class="empty">No transcripts under benchmarks/design_episodes
      or artifacts/design_transcripts.</p>`;
    return;
  }
  box.innerHTML = transcriptSummaries.map((t) => `
    <div class="wb-row" data-transcript="${esc(t.name)}">
      <span class="pill ${t.ok ? (t.recorded_by === "model" ? "pass" : "warn") : "fail"}">
        ${esc(t.recorded_by || "?")}</span>
      <span>${esc(t.name)}
        <div class="meta">${t.ok
          ? `${t.call_count} calls · ${esc((t.transcript_sha256 || "").slice(0, 12))}`
          : esc(t.error || "invalid")}</div></span>
      <span class="meta">${esc(t.session_id || "")}</span>
    </div>`).join("");
  box.querySelectorAll("[data-transcript]").forEach((el) => {
    el.addEventListener("click", () => openTranscript(el.dataset.transcript));
  });
}
async function openTranscript(name) {
  const detail = $("transcriptDetail");
  if (!detail) return;
  activeTranscriptName = name;
  try {
    activeTranscript = await api("/design-transcripts/" + encodeURIComponent(name));
  } catch (e) {
    detail.innerHTML = `<p class="empty">${esc(e.message || e)}</p>`;
    return;
  }
  if (!activeTranscript.ok) {
    detail.innerHTML = `<p class="empty">${esc(activeTranscript.error || "load failed")}</p>`;
    return;
  }
  const calls = activeTranscript.calls || [];
  detail.innerHTML = `
    <p class="std" style="margin:.55rem 0 .35rem">${esc(name)} ·
      ${esc(activeTranscript.recorded_by)} · ${calls.length} calls ·
      sha ${esc((activeTranscript.transcript_sha256 || "").slice(0, 16))}…
      · initial ${(activeTranscript.initial_scene_sha256 || "").slice(0, 10) || "—"}</p>
    ${calls.map((call) => {
      const id = instanceIdFromArgs(call.arguments);
      const argSummary = esc(JSON.stringify(call.arguments || {}).slice(0, 120));
      return `<div class="wb-row" data-select="${esc(id)}">
        <span class="pill ${call.ok ? "pass" : "fail"}">${call.ok ? "OK" : "ERR"}</span>
        <span><b>${esc(call.tool)}</b>
          <div class="meta">${argSummary}</div>
          ${call.error ? `<div class="meta">${esc(call.error)}</div>` : ""}</span>
        <span class="meta">#${call.index}</span>
      </div>`;
    }).join("")}`;
  detail.querySelectorAll("[data-select]").forEach((el) => {
    el.addEventListener("click", () => {
      const id = el.dataset.select;
      if (id && sceneHasInstance(id)) select(id);
    });
  });
}

const COMMANDS = [
  { id: "save", title: "Save design", hint: "Persist the open document", run: () => $("btnSave").click() },
  { id: "undo", title: "Undo", hint: "Revert last edit", run: () => $("btnUndo").click() },
  { id: "redo", title: "Redo", hint: "Reapply undone edit", run: () => $("btnRedo").click() },
  { id: "verify", title: "Verify design", hint: "Run static fault checks", run: () => $("btnVerify").click() },
  { id: "report", title: "Refresh validation", hint: "Aggregate report / requirements / electrical", run: () => refreshValidation() },
  { id: "sample", title: "Load sample…", hint: "Open a sample assembly", run: () => showPicker("sample") },
  { id: "open", title: "Open design…", hint: "Open a saved document", run: () => showPicker("document") },
  { id: "mode-design", title: "Mode: Design", hint: "Author geometry and mates", run: () => setStudioMode("design") },
  { id: "mode-simulate", title: "Mode: Simulate", hint: "Emphasize motion and sim results", run: () => setStudioMode("simulate") },
  { id: "mode-build", title: "Mode: Build", hint: "Emphasize fabrication checks", run: () => setStudioMode("build") },
  { id: "mode-ai", title: "Mode: AI", hint: "Describe a design and preview changes", run: () => setStudioMode("ai") },
  { id: "wb-timeline", title: "Workbench: Timeline", hint: "Session undo / redo", run: () => setWorkbenchTab("timeline") },
  { id: "wb-validation", title: "Workbench: Validation", hint: "Findings list", run: () => setWorkbenchTab("validation") },
  { id: "wb-ai", title: "Workbench: AI activity", hint: "MCP design transcripts", run: () => setWorkbenchTab("ai") },
  { id: "wb-graph", title: "Workbench: System graph", hint: "Mates, drives, nets", run: () => setWorkbenchTab("graph") },
  { id: "wb-terminal", title: "Workbench: Terminal", hint: "Studio log", run: () => setWorkbenchTab("terminal") },
  { id: "wb-sim", title: "Workbench: Sim results", hint: "Physics playback summary", run: () => setWorkbenchTab("sim") },
  { id: "preview-proposal", title: "Preview transcript proposal", hint: "Dry-run mutators when digests match", run: () => guard(() => previewActiveTranscript(false)) },
  { id: "apply-proposal", title: "Apply pending proposal", hint: "One undoable replace_assembly", run: () => guard(applyPendingProposal) },
  { id: "reject-proposal", title: "Reject pending proposal", hint: "Discard dry-run", run: () => guard(rejectPendingProposal) },
  { id: "clear", title: "Clear design", hint: "Remove all instances", run: () => $("btnClear").click() },
  { id: "sim", title: "Physics test", hint: "Open simulation page", run: () => $("btnSim").click() },
  { id: "printability", title: "Analyse printability", hint: "FFF bed orientation for custom/printed parts", run: () => $("btnAnalysePrint").click() },
  { id: "guide", title: "Build guide", hint: "Open sequenced instructions", run: () => $("btnGuide").click() },
  { id: "publish-package", title: "Publish device package…", hint: "Export private .fdev.zip and open package view", run: () => $("btnPublishPackage").click() },
  { id: "import-package", title: "Import device package (.fdev.zip)…", hint: "Validate, rerun checks, and diff evidence", run: () => $("btnImportPackage").click() },
  { id: "open-package", title: "Open package page", hint: "Inspect latest published or imported package", run: () => $("btnPackagePage").click() },
  { id: "physics", title: "Physics and manufacture", hint: "Scene anomalies, manufacture, supply, dynamics", run: () => $("btnPhysics").click() },
  { id: "discover", title: "Discover equations", hint: "ODE/PDE structure search from observations", run: () => $("btnDiscover").click() },
  { id: "evidence", title: "Evidence", hint: "Maturity stage, predictions vs measurements, and why a number is what it is", run: () => $("btnEvidence").click() },
  { id: "buildability", title: "Buildability report", hint: "Fasteners, drilling, mass provenance, electronics, bearings, frames", run: () => $("btnBuildability").click() },
  { id: "connections", title: "Creative connections", hint: "Search distant mechanisms and build falsifiable hypotheses", run: () => $("btnConnections").click() },
  { id: "drawing", title: "2D drawing", hint: "Dimensioned orthographic views of the selected part", run: () => $("btnDrawing").click() },
  { id: "docs", title: "Documentation", hint: "Concepts, the design loop, and what every check does and does not know", run: () => $("btnReference").click() },
  { id: "fit", title: "Fit all", hint: "Frame the assembly", run: () => frameAll(true) },
  { id: "projection", title: "Perspective / orthographic", hint: "Long lens for measuring proportions, perspective for reading depth", run: () => toggleProjection() },
  { id: "render-style", title: "Drafting / realistic shading", hint: "Edges and grid for reading geometry, studio lighting for showing it", run: () => toggleRenderStyle() },
  { id: "ground", title: "Show / hide ground plane", hint: "Inspect the top and underside of the assembly", run: () => toggleGround() },
  { id: "sculpt", title: "Sculpt printed part", hint: "Brush a mesh into a printed body (Ctrl/⌘+B)", run: () => $("btnSculpt").click() },
  { id: "appearance", title: "Appearance…", hint: "Text size, font, theme, accent", run: () => openSettings() },
  { id: "text-larger", title: "Larger text", hint: "Increase UI text size", run: () => nudgeTextSize(1) },
  { id: "text-smaller", title: "Smaller text", hint: "Decrease UI text size", run: () => nudgeTextSize(-1) },
];
function renderCommandResults(query) {
  const q = (query || "").trim().toLowerCase();
  const box = $("commandResults");
  const hits = COMMANDS.filter((cmd) =>
    !q || cmd.title.toLowerCase().includes(q) || cmd.hint.toLowerCase().includes(q) ||
    cmd.id.includes(q));
  box.innerHTML = hits.map((cmd, i) => `
    <button type="button" data-cmd-id="${esc(cmd.id)}" class="${i === 0 ? "active" : ""}">
      <div><strong>${esc(cmd.title)}</strong><small>${esc(cmd.hint)}</small></div>
    </button>`).join("") ||
    `<p class="empty" style="padding:.6rem">No matching commands.</p>`;
  box.querySelectorAll("button").forEach((btn) => {
    btn.addEventListener("click", () => runCommand(btn.dataset.cmdId));
  });
}
function openCommands() {
  $("commandBackdrop").hidden = false;
  const input = $("commandInput");
  input.value = "";
  renderCommandResults("");
  input.focus();
}
function closeCommands() { $("commandBackdrop").hidden = true; }
function runCommand(id) {
  const cmd = COMMANDS.find((item) => item.id === id);
  closeCommands();
  if (cmd) cmd.run();
}
$("btnCommand").addEventListener("click", openCommands);
$("commandBackdrop").addEventListener("pointerdown", (event) => {
  if (event.target.id === "commandBackdrop") closeCommands();
});
$("commandInput").addEventListener("input", (event) => {
  renderCommandResults(event.target.value);
});
document.querySelectorAll(".mode-switch button").forEach((btn) => {
  btn.addEventListener("click", () => setStudioMode(btn.dataset.mode));
});
document.querySelectorAll(".domain-nav button").forEach((btn) => {
  btn.addEventListener("click", () => setProjectDomain(btn.dataset.domain));
});
document.querySelectorAll("[data-graph-view]").forEach((btn) => {
  btn.addEventListener("click", () => {
    graphView = btn.dataset.graphView;
    document.querySelectorAll("[data-graph-view]").forEach((b) =>
      b.classList.toggle("on", b === btn));
    refreshSystemGraph();
  });
});
document.querySelectorAll(".wb-tabs button").forEach((btn) => {
  btn.addEventListener("click", () => setWorkbenchTab(btn.dataset.wb));
});
$("btnRefreshValidation").addEventListener("click", () => guard(refreshValidation));
$("btnVerifyWb").addEventListener("click", () => $("btnVerify").click());
$("btnRefreshTranscripts").addEventListener("click", () => guard(refreshTranscriptList));
$("btnPreviewProposal").addEventListener("click", () => guard(() => previewActiveTranscript(false)));
$("btnApplyProposal").addEventListener("click", () => guard(applyPendingProposal));
$("btnRejectProposal").addEventListener("click", () => guard(rejectPendingProposal));
$("btnRefreshGraph").addEventListener("click", () => guard(refreshSystemGraph));
const btnRefreshScience = $("btnRefreshScience");
if (btnRefreshScience) {
  btnRefreshScience.addEventListener("click", () => guard(() => refreshSciencePanel(true)));
}
const btnAiSend = $("btnAiSend");
if (btnAiSend) btnAiSend.addEventListener("click", () => guard(sendAiChatGoal));
const btnFabReady = $("btnFabReady");
if (btnFabReady) btnFabReady.addEventListener("click", () => guard(runPromptToFabReady));
const btnAiRevise = $("btnAiRevise");
if (btnAiRevise) {
  btnAiRevise.addEventListener("click", () => guard(async () => {
    const r = await api("/apply-revise", {});
    const n = (r.actions || []).length;
    const skipped = (r.skipped || []).length;
    await refresh(true);
    toast(
      r.closed
        ? `Revise closed ${n} unambiguous fault(s)`
        : `Revise applied ${n}; ${skipped} plan-only (requirement unchanged)`,
      r.closed ? "ok" : "ok"
    );
  }));
}
const btnShopKitDownload = $("btnShopKitDownload");
if (btnShopKitDownload) {
  btnShopKitDownload.addEventListener("click", () => guard(async () => {
    await downloadShopKit("/api/prompt-to-fab-ready/package");
  }));
}
const btnAiApply = $("btnAiApply");
if (btnAiApply) btnAiApply.addEventListener("click", () => guard(applyPendingProposal));
const btnAiReject = $("btnAiReject");
if (btnAiReject) btnAiReject.addEventListener("click", () => guard(rejectPendingProposal));
const btnAiClear = $("btnAiClear");
if (btnAiClear) btnAiClear.addEventListener("click", clearAiChat);
const aiChatInput = $("aiChatInput");
if (aiChatInput) {
  aiChatInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
      event.preventDefault();
      guard(sendAiChatGoal);
    }
  });
}
const btnElec = $("btnRefreshElectrical");
if (btnElec) btnElec.addEventListener("click", () => guard(refreshElectricalPanel));
const btnFabSide = $("btnFabSide");
if (btnFabSide) btnFabSide.addEventListener("click", () => $("btnFab").click());
const btnPrintSide = $("btnPrintSide");
if (btnPrintSide) btnPrintSide.addEventListener("click", () => $("btnAnalysePrint").click());
const btnGuideSide = $("btnGuideSide");
if (btnGuideSide) btnGuideSide.addEventListener("click", () => $("btnGuide").click());
const btnShopSide = $("btnShopSide");
if (btnShopSide) btnShopSide.addEventListener("click", () => $("btnShopping").click());
syncProposalButtons();

// ------------------------------------------------------- layout and views
// Panel widths and section open/closed state persist. A tool that forgets how
// you arranged it every reload is a web page, not a workspace.
const LAYOUT_KEY = "franklin.studio.layout";
function loadLayout() {
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem(LAYOUT_KEY) || "{}"); } catch (e) {}
  if (saved.left) document.documentElement.style.setProperty("--left-w", saved.left);
  if (saved.right) document.documentElement.style.setProperty("--right-w", saved.right);
  if (saved.bottom) document.documentElement.style.setProperty("--bottom-h", saved.bottom);
  if (saved.sections) {
    for (const [id, open] of Object.entries(saved.sections)) {
      const el = $(id);
      if (el) el.open = !!open;
    }
  }
  const requestedMode = new URLSearchParams(location.search).get("mode");
  const allowed = ["ai", "design", "simulate", "build"];
  studioModePreference = allowed.includes(saved.modePreference) ? saved.modePreference : null;
  const initialMode = requestedMode === "manual" ? "design" :
    (allowed.includes(requestedMode) ? requestedMode : studioModePreference || "ai");
  setStudioMode(initialMode, false);
  if (saved.workbench) setWorkbenchTab(saved.workbench, false);
  if (saved.projectDomain) setProjectDomain(saved.projectDomain, false);
  if (saved.ground !== undefined) setGround(saved.ground, false);
}
function saveLayout() {
  const style = document.documentElement.style;
  const sections = {};
  document.querySelectorAll("aside .sect").forEach((el) => {
    if (el.id) sections[el.id] = el.open;
  });
  try {
    localStorage.setItem(LAYOUT_KEY, JSON.stringify({
      left: style.getPropertyValue("--left-w") || "260px",
      right: style.getPropertyValue("--right-w") || "320px",
      bottom: style.getPropertyValue("--bottom-h") || "168px",
      sections,
      modePreference: studioModePreference,
      workbench: workbenchTab,
      projectDomain: projectDomain,
      ground: showGround,
    }));
  } catch (e) {}
}
function wireSplitter(id, variable, edge) {
  const handle = $(id);
  if (!handle) return;
  handle.addEventListener("pointerdown", (ev) => {
    ev.preventDefault();
    handle.setPointerCapture(ev.pointerId);
    handle.classList.add("dragging");
    document.body.classList.add("resizing");
    const move = (e) => {
      const raw = edge === "left" ? e.clientX : window.innerWidth - e.clientX;
      const width = Math.max(180, Math.min(560, raw));
      document.documentElement.style.setProperty(variable, width + "px");
      resize();
      draw();
    };
    const up = (e) => {
      handle.releasePointerCapture(ev.pointerId);
      handle.classList.remove("dragging");
      document.body.classList.remove("resizing");
      handle.removeEventListener("pointermove", move);
      handle.removeEventListener("pointerup", up);
      saveLayout();
    };
    handle.addEventListener("pointermove", move);
    handle.addEventListener("pointerup", up);
  });
  // Double-click restores the default width.
  handle.addEventListener("dblclick", () => {
    document.documentElement.style.setProperty(
      variable, edge === "left" ? "260px" : "320px");
    resize(); draw(); saveLayout();
  });
}
function wireRowSplitter(id, variable) {
  const handle = $(id);
  if (!handle) return;
  handle.addEventListener("pointerdown", (ev) => {
    ev.preventDefault();
    handle.setPointerCapture(ev.pointerId);
    handle.classList.add("dragging");
    document.body.classList.add("resizing-row");
    const move = (e) => {
      const raw = window.innerHeight - e.clientY - 28;
      const height = Math.max(96, Math.min(420, raw));
      document.documentElement.style.setProperty(variable, height + "px");
      resize();
      draw();
    };
    const up = () => {
      handle.releasePointerCapture(ev.pointerId);
      handle.classList.remove("dragging");
      document.body.classList.remove("resizing-row");
      handle.removeEventListener("pointermove", move);
      handle.removeEventListener("pointerup", up);
      saveLayout();
    };
    handle.addEventListener("pointermove", move);
    handle.addEventListener("pointerup", up);
  });
  handle.addEventListener("dblclick", () => {
    document.documentElement.style.setProperty(variable, "168px");
    resize(); draw(); saveLayout();
  });
}
wireSplitter("splitL", "--left-w", "left");
wireSplitter("splitR", "--right-w", "right");
wireRowSplitter("splitB", "--bottom-h");
document.querySelectorAll("aside .sect").forEach((el) => {
  el.addEventListener("toggle", saveLayout);
});

// Named standard views. The camera is spherical about a Z-up target, so each
// view is an exact (yaw, pitch) rather than an animation guess. Top and bottom
// stop just short of the pole, where the up vector degenerates.
const POLE = Math.PI / 2 - 0.0175;
const VIEWS = {
  front:  [-Math.PI / 2, 0],
  back:   [ Math.PI / 2, 0],
  right:  [0, 0],
  left:   [Math.PI, 0],
  top:    [-Math.PI / 2,  POLE],
  bottom: [-Math.PI / 2, -POLE],
  iso:    [-0.9, 0.42],
};
function setView(name) {
  const v = VIEWS[name];
  if (!v) return;
  settleOrientation(v[0], v[1]);
  activeView = name;
  updateCube();
}
let activeView = "iso";
let orientSettle = null;
function settleOrientation(nextYaw, nextPitch) {
  // Unwrap yaw so the short arc is taken (e.g. from -π to π via zero).
  let dy = nextYaw - yaw;
  while (dy > Math.PI) dy -= 2 * Math.PI;
  while (dy < -Math.PI) dy += 2 * Math.PI;
  const fromYaw = yaw, fromPitch = pitch;
  const started = performance.now();
  const duration = 280;
  if (orientSettle) cancelAnimationFrame(orientSettle);
  const step = (now) => {
    const t = Math.min(1, (now - started) / duration);
    const e = 1 - Math.pow(1 - t, 3);
    yaw = fromYaw + dy * e;
    pitch = fromPitch + (nextPitch - fromPitch) * e;
    updateCube();
    draw();
    if (t < 1) orientSettle = requestAnimationFrame(step);
    else { yaw = nextYaw; pitch = nextPitch; orientSettle = null; updateCube(); draw(); }
  };
  orientSettle = requestAnimationFrame(step);
}
function updateCube() {
  const cube = $("cube");
  if (!cube) return;
  // The cube shows the model's orientation, so it counter-rotates the camera.
  const rx = (pitch * 180 / Math.PI) - 90;
  const rz = -(yaw * 180 / Math.PI) - 90;
  cube.style.transform = `rotateX(${rx}deg) rotateZ(${rz}deg)`;
  document.querySelectorAll("#viewcube .face, #viewcube .home").forEach((el) => {
    el.classList.toggle("on", el.dataset.view === activeView);
  });
}
(function placeCubeFaces() {
  const half = 22;
  const faces = {
    front:  `rotateX(90deg) translateZ(${half}px)`,
    back:   `rotateX(90deg) rotateY(180deg) translateZ(${half}px)`,
    right:  `rotateX(90deg) rotateY(90deg) translateZ(${half}px)`,
    left:   `rotateX(90deg) rotateY(-90deg) translateZ(${half}px)`,
    top:    `translateZ(${half}px)`,
    bottom: `rotateX(180deg) translateZ(${half}px)`,
  };
  document.querySelectorAll("#viewcube .face").forEach((el) => {
    const t = faces[el.dataset.view];
    if (t) el.style.transform = t;
  });
})();
document.querySelectorAll("#viewcube [data-view]").forEach((el) => {
  el.addEventListener("click", (ev) => {
    ev.stopPropagation();
    setView(el.dataset.view);
  });
});
// ------------------------------------------------------------------- menus
// Every item delegates to the real control, so there is one implementation of
// each command and the menu cannot drift from the button it mirrors.
const MENU_ACTIONS = {
  "build-quote": () => window.open("https://physide.org/build-quote", "_blank", "noopener,noreferrer"),
  "tab-new": () => newTab(),
  "open": () => showPicker("document"),
  "delete": () => { if (selected) guard(async () => {
      await api("/remove", {instance_id: selected}); selected = null; await refresh();
    }); },
  "mode-move": () => setMode("move"),
  "mode-rotate": () => setMode("rotate"),
  "mode-measure": () => setMode("measure"),
  "mode-mate": () => setMode("mate"),
  "btnIsolate": () => toggleIsolateSelected(),
  "btnHide": () => toggleHideSelected(),
  "btnShowAll": () => clearVisibility(),
  "view-iso": () => setView("iso"),
  "view-front": () => setView("front"),
  "view-top": () => setView("top"),
  "sample": () => showPicker("sample"),
  "appearance": () => openSettings(),
  "text-larger": () => nudgeTextSize(1),
  "text-smaller": () => nudgeTextSize(-1),
  "appearance-reset": () => applyAppearance({ ...APPEARANCE_DEFAULTS }),
  "mode-ai": () => setStudioMode("ai"),
};
async function showPicker(kind) {
  const dialog = $("picker");
  const list = $("pickerList");
  $("pickerTitle").textContent = kind === "sample" ? "Load sample" : "Open design";
  list.innerHTML = `<p class="empty">Loading…</p>`;
  if (typeof dialog.showModal === "function") dialog.showModal();
  else dialog.setAttribute("open", "");
  try {
    if (kind === "sample") {
      const meta = await api("/meta");
      const samples = meta.samples || [];
      list.innerHTML = samples.length
        ? samples.map((name) =>
            `<button type="button" data-sample="${name}"><span>${name}</span></button>`
          ).join("")
        : `<p class="empty">No samples available.</p>`;
      list.querySelectorAll("[data-sample]").forEach((btn) => {
        btn.addEventListener("click", () => {
          dialog.close();
          guard(async () => {
            await api("/load-sample", {name: btn.dataset.sample});
            selected = null; await refresh(true);
            toast(`Loaded sample ${btn.dataset.sample}`, "ok");
          });
        });
      });
    } else {
      const listed = await api("/list-documents", {});
      const docs = listed.documents || [];
      list.innerHTML = docs.length
        ? docs.map((d) => {
            const id = d.document_id;
            const label = d.name || id;
            const meta = d.instance_count != null ? `${d.instance_count} parts` : "";
            return `<button type="button" data-doc="${id}">
              <span>${label}</span><span class="meta">${meta}</span></button>`;
          }).join("")
        : `<p class="empty">No saved designs in this workspace.</p>`;
      list.querySelectorAll("[data-doc]").forEach((btn) => {
        btn.addEventListener("click", () => {
          dialog.close();
          guard(async () => {
            const r = await api("/load", {document_id: btn.dataset.doc});
            selected = null;
            if (r.name) $("designName").value = r.name;
            await refresh(true);
            toast(`Opened ${r.name || btn.dataset.doc}`, "ok");
          });
        });
      });
    }
  } catch (e) {
    list.innerHTML = `<p class="empty">${e.message || e}</p>`;
  }
}
$("pickerClose").addEventListener("click", () => $("picker").close());

// ----------------------------------------------------------- appearance
// Chrome-only preferences. Engineering evidence and verifier defaults stay
// untouched; this only remaps CSS tokens for the local browser.
const APPEARANCE_KEY = "franklin.studio.appearance";
const APPEARANCE_DEFAULTS = { scale: "1", font: "plex", theme: "quiet", accent: "blue" };
const SCALE_STEPS = ["0.92", "1", "1.15", "1.3"];
function loadAppearance() {
  try {
    return { ...APPEARANCE_DEFAULTS, ...JSON.parse(localStorage.getItem(APPEARANCE_KEY) || "{}") };
  } catch (e) { return { ...APPEARANCE_DEFAULTS }; }
}
function syncSettingsForm(cfg) {
  const c = { ...APPEARANCE_DEFAULTS, ...cfg };
  document.querySelectorAll("#settingsDialog [data-setting]").forEach((group) => {
    const key = group.dataset.setting;
    group.querySelectorAll("button").forEach((btn) => {
      btn.classList.toggle("on", String(btn.dataset.value) === String(c[key]));
    });
  });
}
function applyAppearance(cfg) {
  const c = { ...APPEARANCE_DEFAULTS, ...cfg };
  const root = document.documentElement;
  root.style.setProperty("--ui-scale", String(c.scale));
  root.dataset.font = c.font;
  root.dataset.theme = c.theme;
  root.dataset.accent = c.accent;
  try { localStorage.setItem(APPEARANCE_KEY, JSON.stringify(c)); } catch (e) {}
  syncSettingsForm(c);
  return c;
}
function openSettings() {
  const dialog = $("settingsDialog");
  syncSettingsForm(loadAppearance());
  if (typeof dialog.showModal === "function") dialog.showModal();
  else dialog.setAttribute("open", "");
}
function nudgeTextSize(dir) {
  const c = loadAppearance();
  const cur = SCALE_STEPS.indexOf(String(c.scale));
  const idx = cur < 0
    ? (dir > 0 ? 2 : 0)
    : Math.max(0, Math.min(SCALE_STEPS.length - 1, cur + dir));
  applyAppearance({ ...c, scale: SCALE_STEPS[idx] });
}
applyAppearance(loadAppearance());
document.querySelectorAll("#settingsDialog [data-setting] button").forEach((btn) => {
  btn.addEventListener("click", () => {
    const group = btn.closest("[data-setting]");
    if (!group) return;
    const next = { ...loadAppearance(), [group.dataset.setting]: btn.dataset.value };
    applyAppearance(next);
  });
});
$("settingsClose").addEventListener("click", () => $("settingsDialog").close());
$("settingsDone").addEventListener("click", () => $("settingsDialog").close());
$("settingsReset").addEventListener("click", () => applyAppearance({ ...APPEARANCE_DEFAULTS }));

function closeMenus() {
  document.querySelectorAll(".menu.open").forEach((m) => m.classList.remove("open"));
}
document.querySelectorAll(".menu > button").forEach((button) => {
  const menu = button.parentElement;
  button.addEventListener("click", (ev) => {
    ev.stopPropagation();
    const wasOpen = menu.classList.contains("open");
    closeMenus();
    if (!wasOpen) menu.classList.add("open");
  });
  // Once a menu is open, hovering the bar moves between them, as menus do.
  button.addEventListener("mouseenter", () => {
    if (document.querySelector(".menu.open")) { closeMenus(); menu.classList.add("open"); }
  });
});
document.querySelectorAll(".menu .items button").forEach((item) => {
  item.addEventListener("click", (ev) => {
    ev.stopPropagation();
    closeMenus();
    const cmd = item.dataset.cmd;
    if (MENU_ACTIONS[cmd]) { MENU_ACTIONS[cmd](); return; }
    const target = $(cmd);
    if (target) target.click();
  });
});
document.addEventListener("click", closeMenus);
window.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
    e.preventDefault();
    if ($("commandBackdrop").hidden) openCommands();
    else closeCommands();
    return;
  }
  if (e.key === "Escape") {
    closeMenus();
    if (!$("commandBackdrop").hidden) { closeCommands(); return; }
    if (!$("codesignLab").hidden) { $("codesignLab").hidden = true; return; }
    if (!$("aerialLab").hidden) { $("aerialLab").hidden = true; return; }
    if ($("settingsDialog").open) { $("settingsDialog").close(); return; }
    if ($("picker").open) { $("picker").close(); return; }
    const welcome = $("welcome");
    if (welcome && !welcome.hidden) { dismissWelcome(); return; }
    if (mode === "measure" || mode === "mate") { setMode("move"); return; }
  }
  if (!$("commandBackdrop").hidden) {
    if (e.key === "Enter") {
      const first = $("commandResults").querySelector("button");
      if (first) { e.preventDefault(); runCommand(first.dataset.cmdId); }
    }
    return;
  }
});
// The visible toolbar duplicates three commands; they delegate too.
for (const [visible, real] of [["btnUndo2","btnUndo"], ["btnRedo2","btnRedo"],
                              ["btnSave2","btnSave"]]) {
  $(visible).addEventListener("click", () => $(real).click());
}

// -------------------------------------------------------------- document tabs
// One tab is one saved design, not a second live editor: the session holds a
// single assembly, so switching saves what is open and loads the other. That
// is a real workflow and it is what the strip's tooltip says it does — a tab
// bar over one session that pretended to be concurrent would be a lie.
const TABS_KEY = "franklin.studio.tabs";
let tabs = [], activeTab = 0;
function saveTabs() {
  try { localStorage.setItem(TABS_KEY, JSON.stringify({tabs, activeTab})); }
  catch (e) {}
}
function loadTabs() {
  try {
    const raw = JSON.parse(localStorage.getItem(TABS_KEY) || "null");
    if (raw && Array.isArray(raw.tabs) && raw.tabs.length) {
      tabs = raw.tabs; activeTab = Math.min(raw.activeTab || 0, tabs.length - 1);
      return;
    }
  } catch (e) {}
  tabs = [{document_id: null, name: $("designName").value || "Untitled design"}];
  activeTab = 0;
}
function renderTabs() {
  const strip = $("tabstrip");
  strip.innerHTML = tabs.map((t, i) => `
    <div class="tab${i === activeTab ? " active" : ""}" role="tab" data-i="${i}"
         aria-selected="${i === activeTab}" title="${t.document_id || "unsaved"}">
      <span>${t.name || "Untitled"}</span>
      ${t.document_id ? "" : '<span class="dirty" title="never saved">&bull;</span>'}
      ${tabs.length > 1 ? '<span class="x" data-close="' + i + '">&times;</span>' : ""}
    </div>`).join("") + `<button id="tabAdd" title="New design (Ctrl+N)">+</button>`;
  strip.querySelectorAll(".tab").forEach((el) => {
    el.addEventListener("click", (ev) => {
      if (ev.target.dataset.close !== undefined) return;
      switchTab(Number(el.dataset.i));
    });
  });
  strip.querySelectorAll("[data-close]").forEach((el) => {
    el.addEventListener("click", (ev) => {
      ev.stopPropagation(); closeTab(Number(el.dataset.close));
    });
  });
  $("tabAdd").addEventListener("click", () => newTab());
}
async function persistActive() {
  // Saving is what makes a switch lossless, so it happens before the load and
  // its failure aborts the switch rather than silently discarding the design.
  if (!scene || scene.empty) return true;
  const r = await api("/save", {name: $("designName").value});
  tabs[activeTab].document_id = r.document_id || tabs[activeTab].document_id;
  tabs[activeTab].name = $("designName").value;
  return true;
}
function switchTab(index) {
  if (index === activeTab || index < 0 || index >= tabs.length) return;
  guard(async () => {
    await persistActive();
    const target = tabs[index];
    if (target.document_id) {
      const r = await api("/load", {document_id: target.document_id});
      if (r.name) { $("designName").value = r.name; target.name = r.name; }
    } else {
      await api("/clear", {});
      $("designName").value = target.name || "Untitled design";
      await api("/rename", {name: $("designName").value});
    }
    activeTab = index; selected = null;
    saveTabs(); renderTabs();
    await refresh(true);
    await refreshDocumentPicker();
  });
}
function newTab() {
  guard(async () => {
    await persistActive();
    await api("/clear", {});
    const name = `Untitled ${tabs.length + 1}`;
    $("designName").value = name;
    await api("/rename", {name});
    tabs.push({document_id: null, name});
    activeTab = tabs.length - 1; selected = null;
    saveTabs(); renderTabs();
    await refresh(true);
  });
}
function closeTab(index) {
  if (tabs.length <= 1) return;
  guard(async () => {
    if (index === activeTab) await persistActive();
    tabs.splice(index, 1);
    if (activeTab >= tabs.length) activeTab = tabs.length - 1;
    else if (index < activeTab) activeTab -= 1;
    const target = tabs[activeTab];
    if (target.document_id) {
      const r = await api("/load", {document_id: target.document_id});
      if (r.name) $("designName").value = r.name;
    } else {
      await api("/clear", {});
      $("designName").value = target.name || "Untitled design";
    }
    selected = null; saveTabs(); renderTabs(); await refresh(true);
  });
}
loadTabs(); renderTabs();

// --------------------------------------------------------- parameter editor
// The palette can build a 300 mm extrusion; until now nothing could retype it
// to 250. Rebuilding in place keeps the instance id, the placement and the
// mates, so a shorter member drags whatever hangs off it rather than becoming
// a different part that has to be re-mated by hand.
function paramEditor(inst) {
  if (!inst.builder) {
    return `<h2>Parameters</h2><p class="empty">Imported geometry has no ` +
           `builder parameters. Its shape comes from the source file.</p>`;
  }
  const spec = specs.find((s) => s.builder === inst.builder);
  if (!spec || !spec.parameters.length) return "";
  const rows = spec.parameters.map((prm) => {
    const current = inst.parameters[prm.name];
    const id = `pp_${prm.name}`;
    if (prm.kind === "choice") {
      const opts = prm.choices.map((c) =>
        `<option value="${c}"${String(current) === c ? " selected" : ""}>${c}</option>`
      ).join("");
      return `<label>${prm.name}<select id="${id}" data-p="${prm.name}">${opts}</select></label>`;
    }
    if (prm.kind === "boolean") {
      return `<label>${prm.name}<input id="${id}" data-p="${prm.name}" ` +
             `type="checkbox"${current ? " checked" : ""}></label>`;
    }
    // Lengths are stored in metres and shown in millimetres, as everywhere else.
    const metric = prm.unit === "m";
    const shown = current === undefined || current === null
      ? "" : (metric ? Number(current) * 1000 : Number(current));
    return `<label>${prm.name}${metric ? " (mm)" : ""}<input id="${id}" ` +
           `data-p="${prm.name}" data-metric="${metric ? 1 : 0}" type="number" ` +
           `step="${metric ? 0.1 : (prm.step || 1)}" value="${shown}"></label>`;
  }).join("");
  return `<h2>Parameters</h2><div class="params" style="display:grid">${rows}</div>
    <button id="btnReparam" style="margin-top:.4rem">Rebuild part</button>`;
}
function wireParamEditor() {
  const button = $("btnReparam");
  if (!button) return;
  button.addEventListener("click", () => guard(async () => {
    const parameters = {};
    document.querySelectorAll("#inspector [data-p]").forEach((el) => {
      if (el.type === "checkbox") { parameters[el.dataset.p] = el.checked; return; }
      if (el.tagName === "SELECT") { parameters[el.dataset.p] = el.value; return; }
      if (el.value === "") return;
      const raw = Number(el.value);
      parameters[el.dataset.p] = el.dataset.metric === "1" ? raw / 1000 : raw;
    });
    await api("/reparam", {instance_id: selected, parameters});
    await refresh();
  }));
}

// ------------------------------------------------------------------ faults
// The fault vocabulary existed for a while with no way to see it from here,
// which meant the Studio could show a design it had no opinion about while the
// checkers had plenty. Each row is one typed fault: code, the instances it is
// about, and measured against required so "by how much" is on screen.
function renderFaults(payload) {
  const badge = $("faultCount");
  const box = $("faults");
  if (!payload) { box.innerHTML = `<p class="empty">Run Verify.</p>`; return; }
  const faults = payload.faults || [];
  badge.textContent = faults.length;
  const skipped = (payload.skipped || []).map((s) => s.check);
  const header = payload.passed
    ? `<p class="std"><span class="pill pass">PASS</span> no faults` +
      (payload.complete ? "" : ` · not complete: ${skipped.join(", ")} did not run`) +
      `</p>`
    : `<p class="std"><span class="pill fail">${faults.length} FAULT${
        faults.length === 1 ? "" : "S"}</span>` +
      (payload.complete ? "" : ` · ${skipped.join(", ")} did not run`) + `</p>`;
  if (!faults.length) { box.innerHTML = header; return; }
  box.innerHTML = header + faults.map((f) => {
    const num = (f.measured === null || f.measured === undefined) ? ""
      : `<span class="val">${Number(f.measured).toPrecision(3)}${
          f.required === null || f.required === undefined ? ""
          : ` ${f.comparator} ${Number(f.required).toPrecision(3)}`} ${f.unit||""}</span>`;
    const first = (f.instances || [])[0] || "";
    return `<div class="jointrow" data-select="${esc(first)}" title="${esc(f.detail||"")}">
      <span><span class="pill ${f.severity === "warning" ? "warn" : "fail"}">${esc(f.code)}</span>
        ${(f.instances||[]).map(esc).join(" / ")}</span>${num}</div>`;
  }).join("");
  box.querySelectorAll("[data-select]").forEach((el) => {
    el.addEventListener("click", () => {
      const id = el.dataset.select;
      if (id && sceneHasInstance(id)) select(id);
    });
  });
}
$("btnVerify").addEventListener("click", () => guard(async () => {
  renderFaults(await api("/verify", {include_motion: true, include_sizing: false}));
}));
$("btnProcedure").addEventListener("click", () => guard(async () => {
  const s = await api("/procedure", {});
  const rows = s.operations.map((o, i) =>
    `<div class="jointrow"><span>${i + 1}. <b>${o.kind}</b> ${o.subject}${
      o.target ? ` &rarr; ${o.target}` : ""}</span>` +
    `<span class="val">${o.feasible ? "ok" : o.faults[0].code}</span></div>`).join("");
  $("faults").innerHTML =
    `<p class="std">${s.operation_count} operations · ` +
    `${s.buildable ? "buildable" : "NOT buildable as ordered"} · tools: ` +
    `${(s.tools_required||[]).join(", ")}</p>${rows}`;
  $("faultCount").textContent = (s.faults || []).length;
}));

function mm3(m3) {
  if (m3 === null || m3 === undefined || Number.isNaN(Number(m3))) return "—";
  return (Number(m3) * 1e9).toFixed(1) + " mm³";
}
function renderPrintability(payload) {
  const instances = payload.instances || [];
  const failCount = instances.filter((item) => !item.printable_in_recommended).length;
  const header = instances.length
    ? `<p class="std"><span class="pill ${failCount ? "fail" : "pass"}">${
        failCount ? failCount + " need support / fail" : "printable"
      }</span> · ${instances.length} custom/printed · estimated · bridges missing</p>`
    : `<p class="std"><span class="pill warn">none</span> no custom/printed parts to analyse` +
      (payload.error ? ` · ${esc(payload.error)}` : "") + `</p>`;
  const rows = instances.map((item) => {
    const rec = item.recommended || {};
    const bed = rec.bed_normal || "—";
    const ok = item.printable_in_recommended;
    const failed = (item.orientations || [])
      .filter((o) => o.bed_normal === bed)
      .flatMap((o) => (o.checks || []).filter((c) => !c.passed && c.name !== "bridge_span"))
      .map((c) => c.name);
    const detail = failed.length ? failed.join(", ") : "ok in recommended orientation";
    return `<div class="jointrow" data-select="${esc(item.instance_id || "")}"
      title="${esc(item.note || detail)}">
      <span><span class="pill ${ok ? "pass" : "fail"}">${esc(bed)}</span>
        ${esc(item.instance_id || item.part_id || "?")}</span>
      <span class="val">${mm3(rec.support_volume_estimate_m3)} support ·
        ${Number(rec.measured_maximum_overhang_deg || 0).toFixed(1)}° overhang</span>
    </div>`;
  }).join("");
  $("faults").innerHTML = header + rows;
  $("faultCount").textContent = failCount || instances.length || "0";
  const panel = $("printabilityPanel");
  if (panel) {
    panel.innerHTML = header + (rows || `<p class="empty">No printed/custom instances.</p>`);
    panel.querySelectorAll("[data-select]").forEach((el) => {
      el.addEventListener("click", () => {
        const id = el.dataset.select;
        if (id && sceneHasInstance(id)) select(id);
      });
    });
  }
  $("faults").querySelectorAll("[data-select]").forEach((el) => {
    el.addEventListener("click", () => {
      const id = el.dataset.select;
      if (id && sceneHasInstance(id)) select(id);
    });
  });
  const sect = $("sectFaults");
  if (sect) sect.open = true;
}
$("btnAnalysePrint").addEventListener("click", () => guard(async () => {
  // Always sweep printed/custom instances in the live design. Selection does
  // not narrow the run — agents can pass instance_id over MCP when needed.
  const payload = await api("/analyse-printability", { stamp: true });
  renderPrintability(payload);
  setProjectDomain("build");
  const n = payload.instance_count || 0;
  const printable = (payload.instances || []).filter((i) => i.printable_in_recommended).length;
  toast(
    n
      ? `Printability: ${printable}/${n} printable in recommended bed orientation (estimated)`
      : (payload.error || "No custom/printed parts found"),
    n && printable === n ? "ok" : "warn"
  );
}));

// ------------------------------------------------------------ section plane
// Off by default. When off the offset is pushed past any real coordinate so
// the shader's test can never pass, which keeps one program rather than two.
let section = { on: false, axis: "x", offset: 0, flip: false };
const SECTION_NORMALS = { x: [1,0,0], y: [0,1,0], z: [0,0,1] };
function clipPlane() {
  if (!section.on) return [1, 0, 0, 1e9];
  const sign = section.flip ? -1 : 1;
  const n = SECTION_NORMALS[section.axis].map((v) => v * sign);
  return [n[0], n[1], n[2], section.offset * sign];
}
function sectionRange() {
  if (!scene || scene.empty) return [-0.5, 0.5];
  const i = { x: 0, y: 1, z: 2 }[section.axis];
  return [scene.bounds_m.minimum[i], scene.bounds_m.maximum[i]];
}
function syncSection() {
  const [lo, hi] = sectionRange();
  const slider = $("secOffset");
  slider.min = lo; slider.max = hi;
  slider.step = Math.max((hi - lo) / 400, 1e-5);
  if (section.offset < lo || section.offset > hi) {
    section.offset = (lo + hi) / 2;
  }
  slider.value = section.offset;
  slider.disabled = !section.on;
  $("secFlip").disabled = !section.on;
  $("secAxis").disabled = !section.on;
  $("secReadout").textContent = section.on
    ? `${section.axis.toUpperCase()} at ${(section.offset * 1000).toFixed(1)} mm`
    : "off";
  $("btnSection").classList.toggle("on", section.on);
  const tools = $("sectionTools");
  if (tools) tools.classList.toggle("on", section.on);
  document.querySelector("main").classList.toggle("sectioning", section.on);
}
$("btnSection").addEventListener("click", () => {
  section.on = !section.on;
  if (section.on) {
    const [lo, hi] = sectionRange();
    section.offset = (lo + hi) / 2;
  }
  syncSection(); draw();
});
$("secAxis").addEventListener("change", (e) => {
  section.axis = e.target.value;
  const [lo, hi] = sectionRange();
  section.offset = (lo + hi) / 2;
  syncSection(); draw();
});
$("secOffset").addEventListener("input", (e) => {
  section.offset = Number(e.target.value);
  syncSection(); draw();
});
$("secFlip").addEventListener("click", () => {
  section.flip = !section.flip;
  $("secFlip").classList.toggle("on", section.flip);
  draw();
});

window.addEventListener("focus", () => {
  if (studioMode === "ai" && aiNeedsSignIn) refreshAiLlmStatus();
});
loadLayout();
updateCube();
syncSection();
$("btnZoomSel").addEventListener("click", () => { frameSelected(); });
$("btnShot").addEventListener("click", () => guard(async () => {
  // Draw immediately before reading: WebGL clears its drawing buffer on
  // composite, so the capture has to happen in the same frame.
  draw();
  const r = await api("/snapshot", {data_url: canvas.toDataURL("image/png")});
  toast(`Snapshot saved to ${r.path}`, "ok");
}));
$("snapPick").addEventListener("change", (e) => { snap = Number(e.target.value); });
$("btnClear").addEventListener("click", () => guard(async () => {
  if (!confirm("Remove every part from this design?")) return;
  await api("/clear", {}); selected = null; await refresh(true);
}));
$("btnSave").addEventListener("click", () => guard(async () => {
  const r = await api("/save", {name: $("designName").value});
  toast(`Saved to ${r.path}`, "ok");
  await refreshDocumentPicker();
}));
$("btnGuide").addEventListener("click", () => window.open("/guide", "_blank"));
$("btnShopping").addEventListener("click", () => window.open("/shopping", "_blank"));
$("btnSim").addEventListener("click", () => {
  // Driven joints play in-viewport (sparse pose deltas). Welded free-fall
  // remains the separate /simulate report page.
  if (jointAxes.length) {
    runSimulation("drive");
    return;
  }
  if (confirm("No driven joints yet. Open welded free-fall Physics test?")) {
    window.open("/simulate", "_blank");
  }
});
$("btnPlay").addEventListener("click", () => setPlaying(!playing));
$("btnCloseSim").addEventListener("click", closeSim);
$("btnStepBack").addEventListener("click", () => {
  if (!sim) return;
  setPlaying(false);
  applyFrame(Math.max(0, playFrame - 1));
});
$("btnStepFwd").addEventListener("click", () => {
  if (!sim) return;
  setPlaying(false);
  applyFrame(Math.min(sim.frames.length - 1, playFrame + 1));
});
$("btnLoop").addEventListener("click", () => setPlayLoop(!playLoop));
$("scrub").addEventListener("input", (e) => {
  setPlaying(false); applyFrame(Number(e.target.value));
});
$("designName").addEventListener("change", () =>
  guard(() => api("/rename", {name: $("designName").value})));
$("samplePick").addEventListener("change", (e) => {
  if (!e.target.value) return;
  const name = e.target.value; e.target.value = "";
  guard(async () => {
    await api("/load-sample", {name}); selected = null; await refresh(true);
  });
});
$("documentPick").addEventListener("change", (e) => {
  if (!e.target.value) return;
  const document_id = e.target.value; e.target.value = "";
  guard(async () => {
    const r = await api("/load", {document_id});
    selected = null;
    if (r.name) $("designName").value = r.name;
    await refresh(true);
    toast(`Opened ${r.name || document_id}`, "ok");
  });
});

async function refreshDocumentPicker() {
  const listed = await api("/list-documents", {});
  const docs = listed.documents || [];
  $("documentPick").innerHTML = `<option value="">Open design…</option>` +
    docs.map((d) => {
      const label = d.name
        ? `${d.name} · ${d.instance_count} parts`
        : d.document_id;
      return `<option value="${d.document_id}">${label}</option>`;
    }).join("");
}

  const welcomeOpen = $("welcomeOpen");
  if (welcomeOpen) welcomeOpen.addEventListener("click", () => showPicker("document"));
  const welcomeSample = $("welcomeSample");
  if (welcomeSample) welcomeSample.addEventListener("click", () => showPicker("sample"));
  const welcomeAi = $("welcomeAi");
  if (welcomeAi) welcomeAi.addEventListener("click", () => setStudioMode("ai"));
  const welcomeDismiss = $("welcomeDismiss");
  if (welcomeDismiss) welcomeDismiss.addEventListener("click", dismissWelcome);
  const welcomePad = $("welcomePad");
  if (welcomePad) welcomePad.addEventListener("click", () => $("btnPadRect").click());

const shareButton = $("shareViewport");
let sharing = false, frameTimer, publishing = Promise.resolve();
const thumbnail = document.createElement("canvas");
async function liveRequest(body) {
  const response = await fetch("/api/live-view", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)});
  if (!response.ok) throw new Error("Could not share the viewport.");
  return response.json();
}
async function publishViewport() {
  draw();
  thumbnail.width = Math.min(800, canvas.width);
  thumbnail.height = Math.max(1, Math.round(canvas.height * thumbnail.width / canvas.width));
  thumbnail.getContext("2d").drawImage(canvas,0,0,thumbnail.width,thumbnail.height);
  return liveRequest({frame:thumbnail.toDataURL("image/jpeg",0.65).split(",")[1]});
}
function scheduleFrame() {
  frameTimer = setTimeout(async () => {
    if (!sharing) return;
    try { publishing = publishViewport(); await publishing; }
    catch { sharing=false; shareButton.textContent="Share live view"; return; }
    if (sharing) scheduleFrame();
  },1500);
}
shareButton.onclick = async () => {
  shareButton.disabled=true;
  try {
    if (sharing) {
      sharing=false; clearTimeout(frameTimer); await publishing; await liveRequest({stop:true});
      shareButton.textContent="Share live view";
    } else {
      const result=await publishViewport();
      const link=location.origin+"/static/watch.html#"+result.invite;
      sharing=true; shareButton.textContent="Stop sharing"; scheduleFrame();
      try { await navigator.clipboard.writeText(link); shareButton.textContent="Link copied · Stop sharing"; }
      catch { prompt("Copy this live-view invitation",link); }
    }
  } catch(error) { alert(error.message); }
  finally {shareButton.disabled=false;}
};

(async function start() {
  initGL();
  const meta = await api("/meta");
  if (meta.studio_profile === "demo") {
    const chip = $("demoChip");
    if (chip) chip.hidden = false;
    $("app").dataset.profile = "demo";
  }
  specs = meta.builders;
  $("paletteSearch").addEventListener("input", renderPalette);
  $("tabParts").addEventListener("click", () => setAsideTab("parts"));
  $("tabLibrary").addEventListener("click", () => setAsideTab("library"));
  renderLibrary(meta.library || []);

// ----------------------------------------------------------- custom sketcher
const skState = {
  tool: "point",
  points: [],
  lines: [],
  constraints: [],
  selected: [],
  nextPoint: 1,
  nextLine: 1,
  nextConstraint: 1,
};

function skResetRectangle() {
  const w = Number($("skW").value) / 1000;
  const h = Number($("skH").value) / 1000;
  skState.points = [
    {id:"p0", x_m:0, y_m:0, fixed:true},
    {id:"p1", x_m:w*0.7, y_m:0, fixed:false},
    {id:"p2", x_m:w*0.7, y_m:h*0.7, fixed:false},
    {id:"p3", x_m:0, y_m:h*0.7, fixed:false},
  ];
  skState.lines = [
    {id:"e0", a:"p0", b:"p1"},
    {id:"e1", a:"p1", b:"p2"},
    {id:"e2", a:"p2", b:"p3"},
    {id:"e3", a:"p3", b:"p0"},
  ];
  skState.constraints = [
    {id:"c_h0", kind:"horizontal", a:"e0"},
    {id:"c_h1", kind:"horizontal", a:"e2"},
    {id:"c_v0", kind:"vertical", a:"e1"},
    {id:"c_v1", kind:"vertical", a:"e3"},
    {id:"c_w", kind:"distance", a:"p0", b:"p1", value_m:w},
    {id:"c_h", kind:"distance", a:"p0", b:"p3", value_m:h},
  ];
  skState.selected = [];
  skState.nextPoint = 4;
  skState.nextLine = 4;
  skState.nextConstraint = 10;
  skDraw();
}

function skPoint(id) { return skState.points.find((p) => p.id === id); }

function skWorldFromEvent(e) {
  const canvas = $("skCanvas");
  const rect = canvas.getBoundingClientRect();
  const x = (e.clientX - rect.left) / rect.width;
  const y = (e.clientY - rect.top) / rect.height;
  // Map canvas to ±80 mm around origin.
  const span = 0.16;
  return {
    x_m: (x - 0.5) * span,
    y_m: (0.5 - y) * span,
  };
}

function skDraw() {
  const canvas = $("skCanvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  ctx.fillStyle = "#0b1117";
  ctx.fillRect(0, 0, w, h);
  const span = 0.16;
  const toPx = (xm, ym) => [
    (xm / span + 0.5) * w,
    (0.5 - ym / span) * h,
  ];
  // Grid every 10 mm.
  ctx.strokeStyle = "#1a2530";
  ctx.lineWidth = 1;
  for (let mm = -80; mm <= 80; mm += 10) {
    const [x] = toPx(mm/1000, 0);
    const [, y] = toPx(0, mm/1000);
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
  }
  ctx.strokeStyle = "#38506a";
  ctx.beginPath();
  const [ox] = toPx(0,0); const [, oy] = toPx(0,0);
  ctx.moveTo(0, oy); ctx.lineTo(w, oy);
  ctx.moveTo(ox, 0); ctx.lineTo(ox, h); ctx.stroke();

  for (const line of skState.lines) {
    const a = skPoint(line.a), b = skPoint(line.b);
    if (!a || !b) continue;
    const [x0,y0] = toPx(a.x_m, a.y_m);
    const [x1,y1] = toPx(b.x_m, b.y_m);
    ctx.strokeStyle = skState.selected.includes(line.id) ? "#79b8ff" : "#c9d4df";
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(x0,y0); ctx.lineTo(x1,y1); ctx.stroke();
  }
  for (const p of skState.points) {
    const [x,y] = toPx(p.x_m, p.y_m);
    ctx.fillStyle = p.fixed ? "#5fd39a"
      : (skState.selected.includes(p.id) ? "#79b8ff" : "#e6ecf2");
    ctx.beginPath(); ctx.arc(x, y, 4.5, 0, Math.PI*2); ctx.fill();
    ctx.fillStyle = "#8fa0b2";
    ctx.font = "11px sans-serif";
    ctx.fillText(p.id, x + 6, y - 6);
  }
}

function skPick(xm, ym) {
  const tol = 0.004;
  for (const p of skState.points) {
    const dx = p.x_m - xm, dy = p.y_m - ym;
    if (dx*dx + dy*dy < tol*tol) return {kind:"point", id:p.id};
  }
  for (const line of skState.lines) {
    const a = skPoint(line.a), b = skPoint(line.b);
    if (!a || !b) continue;
    // Distance from point to segment.
    const vx = b.x_m - a.x_m, vy = b.y_m - a.y_m;
    const len2 = vx*vx + vy*vy || 1e-18;
    let t = ((xm - a.x_m)*vx + (ym - a.y_m)*vy) / len2;
    t = Math.max(0, Math.min(1, t));
    const px = a.x_m + t*vx, py = a.y_m + t*vy;
    const dx = xm - px, dy = ym - py;
    if (dx*dx + dy*dy < tol*tol) return {kind:"line", id:line.id};
  }
  return null;
}

function skPayload() {
  return {
    id: "sketch",
    plane: "XY",
    points: skState.points,
    lines: skState.lines,
    arcs: [],
    constraints: skState.constraints,
    outer_loop: skState.lines.map((l) => l.id),
  };
}

$("btnPadRect").addEventListener("click", () => guard(async () => {
  const r = await api("/pad-rectangle", {
    part_id: "custom_pad",
    width_m: Number($("skW").value)/1000,
    height_m: Number($("skH").value)/1000,
    depth_m: Number($("skD").value)/1000,
  });
  $("sketchStatus").textContent =
    `solved ${r.solve?.status || "?"} · ${((r.volume_m3||0)*1e6).toFixed(2)} cm³`;
  await refresh(true);
  if (r.instance_id) select(r.instance_id);
}));

$("btnOpenSketcher").addEventListener("click", () => {
  skResetRectangle();
  $("sketcher").hidden = false;
  skDraw();
});
$("skClose").addEventListener("click", () => { $("sketcher").hidden = true; });
$("skToolPoint").addEventListener("click", () => {
  skState.tool = "point";
  $("skToolPoint").classList.add("on"); $("skToolLine").classList.remove("on");
});
$("skToolLine").addEventListener("click", () => {
  skState.tool = "line";
  $("skToolLine").classList.add("on"); $("skToolPoint").classList.remove("on");
});
$("skCanvas").addEventListener("pointerdown", (e) => {
  const {x_m, y_m} = skWorldFromEvent(e);
  const hit = skPick(x_m, y_m);
  if (skState.tool === "point" && !hit) {
    const id = `p${skState.nextPoint++}`;
    skState.points.push({id, x_m, y_m, fixed:false});
    skState.selected = [id];
  } else if (hit) {
    if (e.shiftKey) {
      if (!skState.selected.includes(hit.id)) skState.selected.push(hit.id);
    } else {
      skState.selected = [hit.id];
    }
    if (skState.tool === "line" && skState.selected.length >= 2) {
      const [a,b] = skState.selected.slice(-2);
      if (skPoint(a) && skPoint(b)) {
        skState.lines.push({id:`e${skState.nextLine++}`, a, b});
      }
    }
  }
  skDraw();
});
$("skHoriz").addEventListener("click", () => {
  const line = skState.selected.find((id) => skState.lines.some((l) => l.id===id));
  if (!line) { $("skHint").textContent = "Select a line for Horizontal."; return; }
  skState.constraints.push({
    id:`c${skState.nextConstraint++}`, kind:"horizontal", a:line
  });
});
$("skVert").addEventListener("click", () => {
  const line = skState.selected.find((id) => skState.lines.some((l) => l.id===id));
  if (!line) { $("skHint").textContent = "Select a line for Vertical."; return; }
  skState.constraints.push({
    id:`c${skState.nextConstraint++}`, kind:"vertical", a:line
  });
});
$("skDist").addEventListener("click", () => {
  const pts = skState.selected.filter((id) => skPoint(id));
  if (pts.length < 2) {
    $("skHint").textContent = "Select two points for Distance.";
    return;
  }
  const mm = Number(prompt("Distance (mm)", "100"));
  if (!Number.isFinite(mm) || mm <= 0) return;
  skState.constraints.push({
    id:`c${skState.nextConstraint++}`, kind:"distance",
    a:pts[0], b:pts[1], value_m: mm/1000,
  });
});
$("skSolve").addEventListener("click", () => guard(async () => {
  const r = await api("/solve-sketch", {sketch: skPayload()});
  skState.points = r.sketch.points;
  skState.lines = r.sketch.lines;
  skState.constraints = r.sketch.constraints;
  $("skReport").textContent = JSON.stringify(r.report, null, 2);
  skDraw();
}));
$("skBuild").addEventListener("click", () => guard(async () => {
  const depth = Number($("skD").value)/1000;
  const solved = await api("/solve-sketch", {sketch: skPayload()});
  if (!solved.ok && solved.report?.status === "failed") {
    $("skReport").textContent = JSON.stringify(solved.report, null, 2);
    return;
  }
  skState.points = solved.sketch.points;
  const r = await api("/model-custom-part", {
    part_id: "sketched_pad",
    name: "Sketched pad",
    constrained_sketches: [solved.sketch],
    features: [{id:"pad", kind:"pad", sketch:"sketch", depth_m: depth}],
    place: true,
  });
  $("skReport").textContent =
    `built · status ${solved.report?.status} · ` +
    `${((r.volume_m3||0)*1e6).toFixed(2)} cm³`;
  $("sketcher").hidden = true;
  await refresh(true);
  if (r.instance_id) select(r.instance_id);
}));
  $("samplePick").innerHTML += meta.samples
    .map((s) => `<option value="${s}">${s}</option>`).join("");
  const docs = meta.documents || [];
  $("documentPick").innerHTML += docs.map((d) => {
    const id = typeof d === "string" ? d : d.document_id;
    const label = typeof d === "string"
      ? d
      : `${d.name || id} · ${d.instance_count || 0} parts`;
    return `<option value="${id}">${label}</option>`;
  }).join("");
  renderPalette();
  await refresh(true);
  const viewParams = new URLSearchParams(location.search);
  if (viewParams.get("view") === "realistic") {
    setRenderStyle("realistic");
    setGrid(false);
  }
  const requestedSample = viewParams.get("sample");
  if (requestedSample === "indoor-hover-quadcopter" && meta.samples.includes(requestedSample) &&
      scene?.name !== "Indoor hover quadcopter reference" &&
      (!scene?.instances?.length || window.confirm("Replace the current assembly with the quadcopter sample?"))) {
    const pick = $("samplePick");
    pick.value = requestedSample;
    pick.dispatchEvent(new Event("change", {bubbles: true}));
  }

})();
</script></body></html>
"""

EDITOR_HTML = _TEMPLATE.replace(
    "__MATERIAL_APPEARANCE__",
    json.dumps(
        {name: list(value) for name, value in MATERIAL_APPEARANCE.items()},
        indent=2,
        sort_keys=True,
    ),
)

HOSTED_EDITOR_HTML = EDITOR_HTML.replace(
    "<!-- hosted-claude-sign-in -->",
    '''<div>
      <a class="ai-claude-link" href="/static/studio-install.zip">Download Studio for Claude Code</a>
      <p>Extract Studio and run <code>sh start-local.sh</code> in the extracted folder.
        <a href="/setup">Setup guide</a></p>
      <p><a href="http://127.0.0.1:8788/studio?mode=ai" target="_blank"
         rel="noopener noreferrer">Open running local Studio</a></p>
    </div>''',
)

__all__ = ["EDITOR_HTML", "HOSTED_EDITOR_HTML", "MATERIAL_APPEARANCE"]
