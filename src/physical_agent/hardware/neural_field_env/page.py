"""Studio page for the neural-field research environment.

Self-contained: no CDN. Pictures plot numbers the kernel returns.
"""

from __future__ import annotations

from physical_agent.hardware.science_pages import SHARED_STYLE as _STYLE

_EXTRA = r"""
.nf-grid {
  display:grid; grid-template-columns:minmax(0,1.15fr) minmax(18rem,0.85fr);
  gap:1rem; align-items:start;
}
@media (max-width:1080px) { .nf-grid { grid-template-columns:1fr; } }
canvas.arcframe {
  width:min(100%, 22rem); height:auto; image-rendering:pixelated;
  background:#000; border:1px solid var(--line); border-radius:8px;
  cursor:crosshair;
}
svg.manifold, svg.kernel {
  width:100%; height:16rem; background:#07090c;
  border:1px solid var(--line); border-radius:var(--radius);
}
.chiprow { display:flex; flex-wrap:wrap; gap:.35rem; margin:.4rem 0; }
.chip {
  font:0.68rem var(--mono); border:1px solid var(--line-strong);
  border-radius:999px; padding:.12rem .5rem; color:var(--dim);
}
.chip.on { border-color:var(--teal); color:var(--ok); }
pre.log {
  min-height:4.5rem; max-height:14rem; overflow:auto;
  background:var(--bg0); border:1px solid var(--line); border-radius:8px;
  padding:.5rem .6rem; color:var(--dim); font:0.72rem var(--mono);
}
.access {
  font:0.72rem var(--mono); color:var(--warn);
  border:1px solid var(--line); border-radius:8px; padding:.35rem .55rem;
}
.row { display:flex; flex-wrap:wrap; gap:.5rem; margin:.7rem 0 .4rem; }
.pde-edit { width:100%; min-height:3.2rem; font:0.75rem var(--mono); background:var(--bg0);
  color:var(--fg); border:1px solid var(--line); border-radius:8px; padding:.45rem .55rem; }
.pde-edit.system { min-height:9.5rem; }
label.block { display:block; margin:.45rem 0 .25rem; font:0.78rem var(--sans); color:var(--dim); }
button {
  background:var(--bg1); color:var(--text); border:1px solid var(--line-strong);
  border-radius:var(--radius); padding:.35rem .7rem; font:0.78rem var(--font);
  cursor:pointer;
}
button.primary { background:var(--select); border-color:transparent; color:#fff; }
button:hover { filter:brightness(1.08); }
"""

_BODY = r"""
<p class="lede">Cognition here is a field <code>u(x,t)</code> on a semantic
  chart, not a token sequence. FEL names the modes; dynamics carry the
  relations. This is the live AI research lab. On physide.org it is public.
  This is not <code>physical_validation</code>.</p>

<div class="controls">
  <label class="field">Backend
    <select id="backend">
      <option value="amari">Amari neural field</option>
      <option value="reaction_diffusion">Reaction–diffusion</option>
      <option value="oscillator">Oscillatory</option>
      <option value="heteroclinic">Heteroclinic / metastable</option>
      <option value="learned_vector_field">Learned vector field</option>
      <option value="physical_reservoir">Physical reservoir (missing)</option>
    </select>
  </label>
  <label class="field">World
    <select id="world">
      <option value="discrete_causal">Discrete causal (heat → expansion)</option>
      <option value="continuous_physics">Spring–mass</option>
      <option value="tool_use">Tool affordance</option>
      <option value="abstract_semantic">Abstract FEL</option>
      <option value="novel_rule">Novel-rule</option>
      <option value="arc_agi3">ARC-AGI-3 format (local nf01)</option>
      <option value="pr01">Probe: persist</option>
      <option value="tr01">Probe: translate</option>
      <option value="bl01">Probe: wall</option>
      <option value="cl01">Probe: click</option>
      <option value="rc01">Probe: recolor</option>
    </select>
  </label>
  <label class="field">Substrate
    <select id="substrate">
      <option value="cpu">CPU (estimated J)</option>
      <option value="gpu">GPU (estimated J)</option>
    </select>
  </label>
  <label class="field">Seed
    <input id="seed" type="number" value="0">
  </label>
  <button class="primary" type="button" id="btnReset">New episode</button>
</div>

<section>
  <h2>Ladder</h2>
  <p class="note">Level 7 stays incomplete. A pass is a software check on a toy
    world, not intelligence and not hardware.</p>
  <div class="row" id="ladder"></div>
  <p class="note" id="ladderMeta"></p>
</section>

<section>
  <h2>DMS PDE learning benchmark</h2>
  <p class="note">Type a <strong>system</strong> of PDEs in ASCII or LaTeX.
    The plant is a Cartesian <strong>interval / square / cube</strong> with a
    named <code>input</code> face and <code>output</code> face. Observations
    inject on the input face; the fixed readout samples the output face.
    In the RHS, <code>in_face</code> and <code>out_face</code> are 0/1 masks.
    Hebbian <code>matmul(m,u)</code> is 1-D only. Actions stay a
    <strong>fixed</strong> threshold. The PDE stays continuous: <code>L</code>
    and <code>Δr</code> are a lattice sample of Ω, not terms in the equations.
    A (10 cm)<sup>3</sup> field at 1 mm is ~101<sup>3</sup> ≈ 10<sup>6</sup>
    sites and is refused unless <code>allow_large</code>. <code>ΔI</code> is
    software-only, not intelligence and not <code>physical_validation</code>.</p>
  <label class="block">Preset
    <select id="pdePreset"></select>
  </label>
  <div class="row">
    <label class="block">Domain
      <select id="pdeDomain">
        <option value="interval">interval (1-D)</option>
        <option value="square">square (2-D)</option>
        <option value="cube" selected>cube (3-D)</option>
      </select>
    </label>
    <label class="block">n
      <input id="pdeN" type="number" min="4" max="64" value="8" style="width:4.5rem">
    </label>
    <label class="block">L (m)
      <input id="pdeL" type="number" min="0" step="any" placeholder="omit" style="width:5.5rem">
    </label>
    <label class="block">Δr (m)
      <input id="pdeDr" type="number" min="0" step="any" placeholder="omit" style="width:5.5rem">
    </label>
    <label class="block">Input face
      <select id="pdeInFace">
        <option value="xmin" selected>xmin</option>
        <option value="xmax">xmax</option>
        <option value="ymin">ymin</option>
        <option value="ymax">ymax</option>
        <option value="zmin">zmin</option>
        <option value="zmax">zmax</option>
      </select>
    </label>
    <label class="block">Output face
      <select id="pdeOutFace">
        <option value="xmin">xmin</option>
        <option value="xmax" selected>xmax</option>
        <option value="ymin">ymin</option>
        <option value="ymax">ymax</option>
        <option value="zmin">zmin</option>
        <option value="zmax">zmax</option>
      </select>
    </label>
  </div>
  <label class="block">System (LaTeX or arithmetic, one equation per line)</label>
  <textarea class="pde-edit system" id="pdeSystem" spellcheck="false"></textarea>
  <label class="block">params JSON</label>
  <textarea class="pde-edit" id="pdeParams" spellcheck="false">{}</textarea>
  <div class="row" id="dmsLadder"></div>
  <button type="button" id="btnDmsCompile">Compile PDE</button>
  <button type="button" id="btnDmsMilestone">Milestone A→B→C</button>
  <button type="button" id="btnDmsLadder">Full ladder 0–6</button>
  <p class="note" id="dmsMeta"></p>
  <pre class="log" id="dmsLog"></pre>
</section>

<div class="nf-grid">
  <section>
    <h2>Field activation</h2>
    <p class="note">Amari grid (or a padded view of another backend). Bright
      bands are working-memory bumps.</p>
    <canvas class="fieldmap" id="field" width="640" height="160"></canvas>
    <div class="chiprow" id="wm"></div>
  </section>
  <section>
    <h2>Decoded FEL</h2>
    <p class="note">D: M → FEL. Modes above threshold.</p>
    <div id="decoded" class="chiprow"></div>
    <div class="stats">
      <div class="stat"><span class="k">I</span><span class="v small" id="metricI">—</span></div>
      <div class="stat"><span class="k">I/J</span><span class="v small" id="metricIJ">—</span></div>
      <div class="stat"><span class="k">E tot</span><span class="v small" id="metricE">—</span></div>
      <div class="stat"><span class="k">fidelity</span><span class="v small">estimated</span></div>
    </div>
  </section>
</div>

<div class="nf-grid">
  <section>
    <h2>Semantic manifold</h2>
    <p class="note">Chart of M. Heat, metal, expansion should be identifiable
      modes. Distance is Euclidean on this chart.</p>
    <svg class="manifold" id="manifold" viewBox="0 0 400 260"></svg>
  </section>
  <section>
    <h2>Before → after kernel</h2>
    <p class="note">What learning changed geometrically (Amari Δw). Empty until
      a one-shot or Hebbian update.</p>
    <svg class="kernel" id="kernel" viewBox="0 0 200 200"></svg>
  </section>
</div>

<section>
  <h2>Problem</h2>
  <p class="note">P = (s0, G, A, C). The solver is not told the complete
    dynamics. Make state G true — the loop should identify missing knowledge,
    learn, generate subgoals, and act.</p>
  <div class="row">
    <button class="primary" type="button" id="btnSolve">Solve while learning</button>
    <button type="button" id="btnStep">Evolve field</button>
    <button type="button" id="btnAct">One experiment</button>
    <button type="button" id="btnOneshot">One-shot heat → expansion</button>
    <button type="button" id="btnInject">Inject WM: metal</button>
    <button type="button" id="btnFreeze">Freeze / consolidate</button>
  </div>
  <p class="note" id="worldLine"></p>
  <pre class="log" id="log"></pre>
</section>

<section>
  <h2>ARC-AGI-3 format (local)</h2>
  <p class="note">64×64, 16 colours, ACTION1–5 + UNDO + click-to-SELECT.
    Core-Knowledge probes and a three-level demo. This is
    <strong>not</strong> an official ARC Prize private-set RHAE — those
    games are <code>missing</code>.</p>
  <canvas class="arcframe" id="arcframe" width="64" height="64"></canvas>
  <p class="note" id="arcMeta">RHAE (local) —</p>
  <div class="row arc-actions">
    <button type="button" data-act="ACTION1">ACTION1 +x</button>
    <button type="button" data-act="ACTION2">ACTION2 +y</button>
    <button type="button" data-act="ACTION3">ACTION3 −x</button>
    <button type="button" data-act="ACTION4">ACTION4 −y</button>
    <button type="button" data-act="ACTION5">ACTION5</button>
    <button type="button" data-act="UNDO">UNDO</button>
  </div>
  <h3>Simpler probes</h3>
  <div class="row" id="arcProbes">
    <button type="button" data-probe="pr01">Persist</button>
    <button type="button" data-probe="tr01">Translate</button>
    <button type="button" data-probe="bl01">Wall</button>
    <button type="button" data-probe="cl01">Click</button>
    <button type="button" data-probe="rc01">Recolor</button>
    <button type="button" data-probe="cm01">Compose</button>
    <button type="button" id="btnArcSimple">Run simple tests</button>
    <button type="button" id="btnArcSuite">Local greedy suite</button>
  </div>
  <pre class="log" id="arcLog"></pre>
</section>
"""

_JS = r"""
const esc = (s) => String(s == null ? "" : s)
  .replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");

const logEl = () => document.getElementById("log");
function log(msg) {
  const el = logEl();
  el.textContent = String(msg) + (el.textContent ? "\\n" + el.textContent : "");
}

async function api(path, body) {
  const opts = body
    ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
    : { headers: { Accept: "application/json" } };
  const res = await fetch(path, opts);
  const data = await res.json();
  if (res.status === 401 && data && data.login) {
    window.location.href = data.login;
    throw new Error("authentication_required");
  }
  if (res.status === 403) {
    throw new Error((data && data.detail) || "operator_only");
  }
  return data;
}

function heat(ctx, u) {
  const w = ctx.canvas.width, h = ctx.canvas.height;
  ctx.fillStyle = "#07090c";
  ctx.fillRect(0, 0, w, h);
  if (!u || !u.length) return;
  const n = u.length;
  let m = 1e-6;
  for (const v of u) m = Math.max(m, Math.abs(v));
  for (let i = 0; i < n; i++) {
    const t = (u[i] / m + 1) / 2;
    const x = i * w / n;
    ctx.fillStyle = `rgb(${Math.round(20+200*t)},${Math.round(30+80*t)},${Math.round(40+40*(1-t))})`;
    ctx.fillRect(x, 0, Math.ceil(w / n) + 1, h);
  }
}

function chips(host, rows, key) {
  host.innerHTML = (rows || []).map((r) => {
    const label = typeof r === "string" ? r : (r.id + " " + (r.u != null ? r.u.toFixed(2) : ""));
    return '<span class="chip on">' + esc(label) + "</span>";
  }).join("") || '<span class="chip">none</span>';
}

function drawManifold(svg, snap) {
  svg.innerHTML = "";
  const decoded = new Set((snap.decoded || []).map((d) => d.id));
  const names = ["heat", "metal", "temperature", "expansion", "copper", "spring",
    "force", "goal_expanded", "stick", "door", "open_state", "hidden_rule"];
  names.forEach((name, i) => {
    const ang = (i / names.length) * Math.PI * 2 - Math.PI / 2;
    const cx = 200 + 85 * Math.cos(ang);
    const cy = 130 + 85 * Math.sin(ang);
    const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
    const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    c.setAttribute("cx", cx); c.setAttribute("cy", cy);
    c.setAttribute("r", decoded.has(name) ? 8 : 5);
    c.setAttribute("fill", decoded.has(name) ? "#2a9d8f" : "#3b82f6");
    const t = document.createElementNS("http://www.w3.org/2000/svg", "text");
    t.setAttribute("x", cx + 10); t.setAttribute("y", cy + 3);
    t.setAttribute("fill", "#9aa4b4"); t.setAttribute("font-size", "9");
    t.textContent = name;
    g.appendChild(c); g.appendChild(t); svg.appendChild(g);
  });
  const bar = snap.geometry && snap.geometry.barrier;
  if (bar && bar.barrier != null) {
    const t = document.createElementNS("http://www.w3.org/2000/svg", "text");
    t.setAttribute("x", 12); t.setAttribute("y", 18);
    t.setAttribute("fill", "#6e7788"); t.setAttribute("font-size", "10");
    t.textContent = "barrier heat↔expansion " + Number(bar.barrier).toFixed(3);
    svg.appendChild(t);
  }
}

function drawArc(canvas, grid, palette) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, w, h);
  if (!grid || !grid.length) return;
  const n = grid.length;
  const cw = w / n, ch = h / n;
  const pal = palette || [
    "#000000","#0074D9","#FF4136","#2ECC40","#FFDC00",
    "#AAAAAA","#F012BE","#FF851B","#7FDBFF","#870C25",
    "#85144b","#39CCCC","#01FF70","#B10DC9","#333333","#FFFFFF"
  ];
  for (let y = 0; y < n; y++) {
    const row = grid[y] || [];
    for (let x = 0; x < n; x++) {
      ctx.fillStyle = pal[(row[x] || 0) % pal.length];
      ctx.fillRect(x * cw, y * ch, cw + 0.2, ch + 0.2);
    }
  }
}

function drawKernel(svg, delta) {
  svg.innerHTML = "";
  if (!delta || !delta.grid) {
    const t = document.createElementNS("http://www.w3.org/2000/svg", "text");
    t.setAttribute("x", 16); t.setAttribute("y", 100);
    t.setAttribute("fill", "#6e7788"); t.setAttribute("font-size", "11");
    t.textContent = "no Δw yet";
    svg.appendChild(t);
    return;
  }
  const g = delta.grid;
  const n = g.length;
  const cell = 200 / n;
  let m = 1e-9;
  for (const row of g) for (const v of row) m = Math.max(m, Math.abs(v));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const v = g[i][j] / m;
      const r = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      r.setAttribute("x", j * cell); r.setAttribute("y", i * cell);
      r.setAttribute("width", cell + 0.2); r.setAttribute("height", cell + 0.2);
      const pos = v > 0;
      const a = Math.min(1, Math.abs(v));
      r.setAttribute("fill", pos
        ? `rgba(42,157,143,${a})`
        : `rgba(248,113,113,${a})`);
      svg.appendChild(r);
    }
  }
}

function render(snap) {
  if (!snap || snap.ok === false) {
    log((snap && (snap.detail || snap.error)) || "refused");
    return;
  }
  document.getElementById("version").textContent = (snap.schema || "v1");
  heat(document.getElementById("field").getContext("2d"), snap.u);
  chips(document.getElementById("decoded"), snap.decoded);
  chips(document.getElementById("wm"), snap.working_memory || []);
  const eff = (snap.learning && snap.learning.efficiency) || {};
  document.getElementById("metricI").textContent =
    eff.I == null ? "—" : Number(eff.I).toFixed(3);
  document.getElementById("metricIJ").textContent =
    eff.I_J == null ? "—" : Number(eff.I_J).toExponential(2);
  const e = snap.energy || {};
  document.getElementById("metricE").textContent =
    e.total_j == null ? "—" : Number(e.total_j).toExponential(2) + " J";
  drawManifold(document.getElementById("manifold"), snap);
  drawKernel(document.getElementById("kernel"), snap.learning && snap.learning.kernel_delta);
  const w = snap.world || {};
  document.getElementById("worldLine").textContent =
    (w.kind || "") + "  goal " + JSON.stringify(w.goal || {}) +
    "  satisfied=" + w.goal_satisfied +
    "  obs=" + w.observations + "  A=" + ((w.actions || []).map(a => a.id).join(", "));
  const arc = w.arc || {};
  drawArc(document.getElementById("arcframe"), arc.grid, arc.palette);
  const rhae = arc.rhae || {};
  document.getElementById("arcMeta").textContent =
    (w.kind === "arc_agi3"
      ? (arc.game_id || "") + " L" + (arc.level || "?") +
        "  local RHAE E=" + (rhae.E == null ? "—" : Number(rhae.E).toFixed(3)) +
        "  official=" + (arc.official ? "yes" : "no") +
        "  done=" + arc.done
      : "switch world to ARC-AGI-3 format / a probe to play");
}

async function refresh() {
  const snap = await api("/api/neural-field");
  render(snap);
}

function bodyBase() {
  return {
    backend: document.getElementById("backend").value,
    world: document.getElementById("world").value,
    substrate: document.getElementById("substrate").value,
    seed: Number(document.getElementById("seed").value || 0),
  };
}

document.getElementById("btnReset").onclick = async () => {
  render(await api("/api/neural-field/reset", bodyBase()));
  log("new episode " + JSON.stringify(bodyBase()));
};
document.getElementById("btnStep").onclick = async () => {
  const data = await api("/api/neural-field/step", { n_steps: 8 });
  if (data.snapshot) render(await api("/api/neural-field"));
  else render(data);
  log("evolve");
};
document.getElementById("btnAct").onclick = async () => {
  const data = await api("/api/neural-field/act", {});
  log(JSON.stringify(data.world || data, null, 0).slice(0, 400));
  render(await api("/api/neural-field"));
};
document.getElementById("btnOneshot").onclick = async () => {
  const data = await api("/api/neural-field/oneshot", {
    source: "heat", relation: "causes", target: "expansion",
  });
  log("oneshot " + JSON.stringify(data.inserted || data));
  render(await api("/api/neural-field"));
};
document.getElementById("btnInject").onclick = async () => {
  await api("/api/neural-field/inject", { concept: "metal" });
  render(await api("/api/neural-field"));
};
document.getElementById("btnFreeze").onclick = async () => {
  const data = await api("/api/neural-field/freeze", { frozen: true });
  log("frozen=" + data.frozen);
};
document.getElementById("btnSolve").onclick = async () => {
  const world = document.getElementById("world").value;
  const budget = world === "discrete_causal" || world === "novel_rule" ? 20 : 64;
  const data = await api("/api/neural-field/solve", { budget });
  log("solve goal=" + data.goal_satisfied + " I=" +
    ((data.efficiency && data.efficiency.I) || "—"));
  render(await api("/api/neural-field"));
};

function arcLog(msg) {
  const el = document.getElementById("arcLog");
  el.textContent = String(msg) + (el.textContent ? "\\n" + el.textContent : "");
}

document.querySelectorAll("[data-act]").forEach((b) => {
  b.onclick = async () => {
    const data = await api("/api/neural-field/act", { action: b.getAttribute("data-act") });
    arcLog(JSON.stringify((data.world && data.world.observed) || data).slice(0, 280));
    render(await api("/api/neural-field"));
  };
});
document.getElementById("arcframe").onclick = async (ev) => {
  const canvas = ev.currentTarget;
  const rect = canvas.getBoundingClientRect();
  const x = Math.min(63, Math.max(0, Math.floor((ev.clientX - rect.left) / rect.width * 64)));
  const y = Math.min(63, Math.max(0, Math.floor((ev.clientY - rect.top) / rect.height * 64)));
  const data = await api("/api/neural-field/act", { action: "SELECT", x, y });
  arcLog("SELECT " + x + "," + y + " " + JSON.stringify((data.world && data.world.observed) || data).slice(0, 200));
  render(await api("/api/neural-field"));
};
document.querySelectorAll("[data-probe]").forEach((b) => {
  b.onclick = async () => {
    const probe = b.getAttribute("data-probe");
    const data = await api("/api/neural-field/arc", { probe, seed: Number(document.getElementById("seed").value || 0) });
    arcLog(probe + " passed=" + data.passed + " steps=" + data.steps + " official=" + data.official_arc_agi3);
    document.getElementById("world").value = probe;
    render(await api("/api/neural-field/reset", bodyBase()));
  };
});
document.getElementById("btnArcSimple").onclick = async () => {
  const data = await api("/api/neural-field/arc", { simple: true });
  arcLog("simple " + data.passed + "/" + data.n + " official=" + data.official_arc_agi3);
};
document.getElementById("btnArcSuite").onclick = async () => {
  const data = await api("/api/neural-field/arc", { suite: true, seed: Number(document.getElementById("seed").value || 0) });
  arcLog("suite " + data.passed + "/" + data.n + " official=" + data.official_arc_agi3);
};

function ladder() {
  const host = document.getElementById("ladder");
  host.innerHTML = "";
  for (let level = 0; level <= 7; level++) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = "L" + level;
    b.onclick = async () => {
      const data = await api("/api/neural-field/benchmark", { level, seed: Number(document.getElementById("seed").value || 0) });
      document.getElementById("ladderMeta").textContent =
        "L" + level + " passed=" + data.passed + " — " + (data.detail || data.error || "");
      log(JSON.stringify(data));
    };
    host.appendChild(b);
  }
}

function dmsLog(msg) {
  const el = document.getElementById("dmsLog");
  el.textContent = String(msg) + (el.textContent ? "\\n" + el.textContent : "");
}

function pdeSpec() {
  const system = (document.getElementById("pdeSystem").value || "").trim();
  const preset = document.getElementById("pdePreset").value || "";
  const domain = document.getElementById("pdeDomain").value || "";
  let params = {};
  const raw = (document.getElementById("pdeParams").value || "").trim() || "{}";
  try { params = JSON.parse(raw); }
  catch (err) { throw new Error("params JSON: " + err.message); }
  if (!system && !preset && !domain) return null;
  const spec = { params };
  if (system) spec.system = system;
  if (preset) spec.preset = preset;
  if (domain) {
    spec.domain = domain;
    spec.input_face = document.getElementById("pdeInFace").value || "xmin";
    spec.output_face = document.getElementById("pdeOutFace").value || "xmax";
    spec.bc = "dirichlet";
    spec.thickness = domain === "interval" ? 3 : 2;
    const L = (document.getElementById("pdeL").value || "").trim();
    const dr = (document.getElementById("pdeDr").value || "").trim();
    if (L) spec.L = Number(L);
    if (dr) spec.delta_r = Number(dr);
    if (!(L && dr)) {
      spec.n = Number(document.getElementById("pdeN").value || (domain === "cube" ? 8 : 16));
    }
  }
  return spec;
}

function dmsPayload(extra) {
  const body = Object.assign({
    seed: Number(document.getElementById("seed").value || 0),
  }, extra || {});
  const spec = pdeSpec();
  if (spec) body.pde = spec;
  return body;
}

function applyPreset(p, key) {
  if (!p) return;
  document.getElementById("pdeSystem").value = p.system || p.latex || "";
  document.getElementById("pdeParams").value = JSON.stringify(p.params || {}, null, 0);
  if (key === "fast_slow_hebbian") {
    document.getElementById("pdeDomain").value = "interval";
    document.getElementById("pdeN").value = "32";
  } else {
    document.getElementById("pdeDomain").value = "cube";
    document.getElementById("pdeN").value = "8";
  }
  document.getElementById("pdeInFace").value = "xmin";
  document.getElementById("pdeOutFace").value = "xmax";
}

async function loadPdePresets() {
  const sel = document.getElementById("pdePreset");
  const data = await api("/api/neural-field/dms-pde?op=schema");
  const presets = (data.symbolic && data.symbolic.presets) || {};
  sel.innerHTML = "";
  const blank = document.createElement("option");
  blank.value = "";
  blank.textContent = "(custom)";
  sel.appendChild(blank);
  Object.keys(presets).forEach((key) => {
    const o = document.createElement("option");
    o.value = key;
    o.textContent = presets[key].label || key;
    sel.appendChild(o);
  });
  sel.onchange = () => applyPreset(presets[sel.value], sel.value);
  sel.value = "reaction_diffusion";
  applyPreset(presets.reaction_diffusion, "reaction_diffusion");
}

function dmsLadder() {
  const host = document.getElementById("dmsLadder");
  host.innerHTML = "";
  const names = ["stability", "memory", "assoc", "causal", "retain", "compose", "novel"];
  for (let t = 0; t <= 6; t++) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = "T" + t + " " + names[t];
    b.onclick = async () => {
      dmsLog("running T" + t + "…");
      try {
        const data = await api("/api/neural-field/dms-pde", dmsPayload({ test: t }));
        document.getElementById("dmsMeta").textContent =
          (data.name || ("T" + t)) + " passed=" + data.passed +
          "  ΔI=" + (((data.metrics || {}).delta_I != null) ? Number(data.metrics.delta_I).toFixed(3) : "—") +
          (data.error ? "  " + data.error + " " + (data.detail || "") : "");
        dmsLog(JSON.stringify(data).slice(0, 800));
      } catch (err) { dmsLog(String(err)); }
    };
    host.appendChild(b);
  }
}

document.getElementById("btnDmsCompile").onclick = async () => {
  try {
    const data = await api("/api/neural-field/dms-pde", dmsPayload({ compile: true }));
    document.getElementById("dmsMeta").textContent =
      data.ok
        ? "compiled fields=" + (((data.family && data.family.fields) || []).join(",") || (data.family && data.family.family) || "ok")
          + (data.domain ? "  " + data.domain.kind + " " + (data.domain.sections || []).map(s => s.role + ":" + s.face).join(" ") : "")
        : (data.detail || data.error);
    dmsLog(JSON.stringify(data).slice(0, 1200));
  } catch (err) { dmsLog(String(err)); }
};
document.getElementById("btnDmsMilestone").onclick = async () => {
  dmsLog("milestone…");
  const data = await api("/api/neural-field/dms-pde", dmsPayload({ milestone: true }));
  const m = data.metrics || {};
  document.getElementById("dmsMeta").textContent =
    "milestone passed=" + data.passed + "  ΔI=" +
    (m.delta_I == null ? "—" : Number(m.delta_I).toFixed(3)) +
    "  path=" + (((data.outcome || {}).chain || {}).path || "—") +
    (data.detail ? "  " + data.detail : "");
  dmsLog(JSON.stringify(data).slice(0, 800));
};
document.getElementById("btnDmsLadder").onclick = async () => {
  dmsLog("full ladder (slow)…");
  const data = await api("/api/neural-field/dms-pde", dmsPayload({ ladder: true }));
  document.getElementById("dmsMeta").textContent = "ladder passed=" + JSON.stringify(data.passed);
  dmsLog(JSON.stringify(data.passed) + " " + (data.missing && JSON.stringify(data.missing)));
};

ladder();
dmsLadder();
loadPdePresets().catch((err) => dmsLog(String(err)));
refresh().catch((err) => log(String(err)));
"""


def operator_refused_page() -> bytes:
    body = (
        "<section><h2>Operator-gated</h2>"
        "<p class=\"note\">The live neural-field environment is limited to the "
        "configured Google operator account on this workstation. The public "
        "demo profile serves it without that extra allowlist."
        "</p></section>"
    )
    html = (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
        "<title>Neural field · gated</title>"
        f"<style>{_STYLE}</style></head><body>"
        "<header class=\"top\"><h1>Neural field</h1>"
        "<span class=\"ver\">operator</span><span class=\"spacer\"></span>"
        "<a href=\"/\">Home</a><a href=\"/studio\">Studio</a></header>"
        f"<main>{body}</main></body></html>"
    )
    return html.encode()


def neural_field_page() -> bytes:
    html = (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
        "<title>Neural field · Franklin</title>"
        f"<style>{_STYLE}{_EXTRA}</style></head><body>"
        "<header class=\"top\">"
        "<h1>Neural field</h1>"
        "<span class=\"ver\" id=\"version\">…</span>"
        "<span class=\"ver\">not physical_validation</span>"
        "<span class=\"spacer\"></span>"
        "<a href=\"/\">Home</a>"
        "<a href=\"/studio\">Studio</a>"
        "<a href=\"/fel\">FEL</a>"
        "</header><main>"
        f"{_BODY}</main><script>{_JS}</script></body></html>"
    )
    return html.encode()


__all__ = ["neural_field_page", "operator_refused_page"]
