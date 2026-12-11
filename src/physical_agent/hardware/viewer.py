"""Offline solid viewer for assemblies.

Renders the tessellated assembly as shaded solids with a depth buffer, an orbit
camera, per-instance highlighting, and a parts panel. Self-contained: no CDN, no
fetch, no external asset. The mesh is embedded as JSON in the page.
"""

from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path
from typing import Any

from .assembly import Assembly


def _safe_json(value: Any) -> str:
    return (
        json.dumps(value, separators=(",", ":"), ensure_ascii=True, default=str)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


def _verdict_rows(analysis: dict[str, Any] | None) -> str:
    """Design-rule results, rendered as pass/fail rows."""

    if analysis is None:
        return (
            '<p class="note">Design rules not run for this render.</p>'
        )
    stability = analysis["stability"]
    deflection = analysis["deflection"]
    interference = analysis["interference"]
    worst = max(
        (item["deflection_m"] for item in deflection["findings"]), default=0.0
    )
    rows = [
        (
            "Interference",
            interference["passed"],
            f"{len([f for f in interference['findings'] if not f['passed']])}"
            f" of {interference['checked_pairs']} overlapping pairs fail",
        ),
        (
            "Standing stability",
            stability["passed"],
            f"{stability['margin_m'] * 1000:.0f} mm margin, tips at "
            f"{stability['tipping_angle_deg']:.0f}&deg;",
        ),
        (
            "Member deflection",
            deflection["passed"],
            f"{worst * 1000:.2f} mm worst under "
            f"{deflection['applied_load_kg']:.0f} kg, limit "
            f"{deflection['limit_ratio']}",
        ),
    ]
    return "\n".join(
        f'<tr><td class="{"ok" if passed else "bad"}">'
        f'{"PASS" if passed else "FAIL"}</td>'
        f"<td>{html.escape(name)}</td><td>{detail}</td></tr>"
        for name, passed, detail in rows
    )


def _document(assembly: Assembly, scene: dict[str, Any],
              manifest: dict[str, Any],
              analysis: dict[str, Any] | None = None) -> str:
    parts_rows = "\n".join(
        f"<tr><td>{item['quantity']}</td><td>{html.escape(item['name'])}</td>"
        f"<td>{html.escape(item['standard'])}</td></tr>"
        for item in manifest["parts"]
    )
    size = manifest["size_m"]
    verdict_rows = _verdict_rows(analysis)
    mass_line = (
        f"{analysis['stability']['mass_kg']:.2f} kg"
        if analysis is not None
        else f"{manifest['estimated_mass_kg']:.2f} kg estimated"
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(assembly.name)}</title>
<style>
:root {{ color-scheme: light dark; font-family: Inter, system-ui, sans-serif; }}
* {{ box-sizing: border-box; }}
body {{ margin:0; height:100vh; overflow:hidden; display:flex; flex-direction:column;
  background:#10151b; color:#e8edf2; }}
header {{ padding:.7rem 1rem; border-bottom:1px solid #263140; display:flex;
  flex-wrap:wrap; gap:.5rem 1.5rem; align-items:baseline; }}
h1 {{ margin:0; font-size:1.05rem; font-weight:650; }}
.meta {{ font-size:.8rem; color:#93a2b3; }}
main {{ flex:1; display:grid; grid-template-columns:minmax(0,1fr) 300px; min-height:0; }}
#stage {{ position:relative; min-width:0; }}
canvas {{ display:block; width:100%; height:100%; touch-action:none; }}
aside {{ border-left:1px solid #263140; overflow-y:auto; padding:1rem;
  font-size:.82rem; background:#141b23; }}
aside h2 {{ font-size:.72rem; text-transform:uppercase; letter-spacing:.08em;
  color:#8fa0b2; margin:1.2rem 0 .5rem; }}
aside h2:first-child {{ margin-top:0; }}
table {{ width:100%; border-collapse:collapse; }}
td {{ padding:.28rem .3rem; border-bottom:1px solid #202a36; vertical-align:top; }}
td:first-child {{ width:2.2rem; color:#7fd4a8; font-variant-numeric:tabular-nums; }}
td:last-child {{ color:#8fa0b2; font-size:.75rem; }}
.ok {{ color:#5fd39a !important; font-weight:650; }}
.bad {{ color:#ef7a6a !important; font-weight:650; }}
.controls {{ position:absolute; left:1rem; bottom:1rem; display:flex; gap:.4rem;
  flex-wrap:wrap; }}
button {{ font:inherit; font-size:.8rem; padding:.35rem .7rem; border-radius:.4rem;
  border:1px solid #2f3d4d; background:#1b242e; color:#e8edf2; cursor:pointer; }}
button:hover {{ background:#26323f; }}
#hint {{ position:absolute; right:1rem; bottom:1rem; font-size:.75rem;
  color:#7c8b9c; }}
.note {{ color:#c8a04a; font-size:.75rem; line-height:1.45; }}
@media (max-width:820px) {{ main {{ grid-template-columns:1fr; }}
  aside {{ display:none; }} }}
</style>
</head>
<body>
<header>
  <h1>{html.escape(assembly.name)}</h1>
  <span class="meta">{manifest['instance_count']} parts &middot;
    {size[0]:.3f} &times; {size[1]:.3f} &times; {size[2]:.3f} m &middot;
    {mass_line}</span>
</header>
<main>
  <div id="stage">
    <canvas id="view"></canvas>
    <div class="controls">
      <button id="fit">Fit</button>
      <button id="explode">Explode</button>
      <button id="spin">Spin</button>
    </div>
    <p id="hint">Drag to orbit &middot; wheel to zoom</p>
  </div>
  <aside>
    <h2>Parts</h2>
    <table>{parts_rows}</table>
    <h2>Design rules</h2>
    <table>{verdict_rows}</table>
    <h2>Status</h2>
    <p class="note">Mass and inertia are sampled estimates. Deflection is a
    simply-supported beam approximation, not FEA. Nothing here is sourced or
    built.</p>
  </aside>
</main>
<script id="sceneData" type="application/json">{_safe_json(scene)}</script>
<script>
"use strict";
const scene = JSON.parse(document.getElementById("sceneData").textContent);
const canvas = document.getElementById("view");
const gl = canvas.getContext("webgl",
  {{antialias:true, depth:true, stencil:true}});
const MATERIALS = {{
  "6063-T5 aluminium": [1.0, 0.38],
  "6061-T6 aluminium": [1.0, 0.34],
  "carbon steel":      [1.0, 0.28],
  "stainless A2":      [1.0, 0.20],
  "bearing steel":     [1.0, 0.12],
  "electrical steel":  [1.0, 0.46],
  "brass":             [1.0, 0.30],
  "PETG":              [0.0, 0.42],
  "PLA":               [0.0, 0.46],
  "ABS":               [0.0, 0.52],
  "nylon":             [0.0, 0.58],
  "TPU":               [0.0, 0.70],
  "NBR rubber":        [0.0, 0.88],
  "birch plywood":     [0.0, 0.72],
  "MDF":               [0.0, 0.80],
}};
const DEFAULT_MATERIAL = [0.0, 0.5];
const LIGHT_DIR = [0.38, -0.52, 0.76];
const bounds = scene.bounds_m;
const centre = [0,1,2].map(i => (bounds.minimum[i]+bounds.maximum[i])/2);
const span = Math.max(...[0,1,2].map(i => bounds.maximum[i]-bounds.minimum[i]), 1e-3);

let yaw=-0.9, pitch=0.42, dist=span*2.1, explode=0, spinning=false;
let dragging=false, lastX=0, lastY=0;

function hexToRgb(hex) {{
  return [1,3,5].map(i => parseInt(hex.substr(i,2),16)/255);
}}

// Flatten every solid into one interleaved buffer with per-vertex normals.
const positions=[], normals=[], colors=[], centroids=[], mrs=[];
for (const obj of scene.objects) {{
  const rgb = hexToRgb(obj.color_hex);
  let cx=0, cy=0, cz=0;
  for (const v of obj.vertices) {{ cx+=v[0]; cy+=v[1]; cz+=v[2]; }}
  const n = obj.vertices.length || 1;
  const oc = [cx/n, cy/n, cz/n];
  const mat = MATERIALS[obj.material] || DEFAULT_MATERIAL;
  const smooth = obj.normals && obj.normals.length === obj.vertices.length;
  for (const tri of obj.triangles) {{
    const a=obj.vertices[tri[0]], b=obj.vertices[tri[1]], c=obj.vertices[tri[2]];
    const u=[b[0]-a[0],b[1]-a[1],b[2]-a[2]], w=[c[0]-a[0],c[1]-a[1],c[2]-a[2]];
    let nx=u[1]*w[2]-u[2]*w[1], ny=u[2]*w[0]-u[0]*w[2], nz=u[0]*w[1]-u[1]*w[0];
    const len=Math.hypot(nx,ny,nz)||1; nx/=len; ny/=len; nz/=len;
    for (let k=0;k<3;k++) {{
      const v=[a,b,c][k];
      const n = smooth ? obj.normals[tri[k]] : [nx,ny,nz];
      positions.push(v[0],v[1],v[2]);
      normals.push(n[0],n[1],n[2]);
      colors.push(rgb[0],rgb[1],rgb[2]);
      centroids.push(oc[0],oc[1],oc[2]);
      mrs.push(mat[0], mat[1]);
    }}
  }}
}}
const vertexCount = positions.length/3;

const VS = `
attribute vec3 aPos, aNormal, aColor, aCentroid; attribute vec2 aMR;
uniform mat4 uProj, uView; uniform float uExplode, uShadow;
uniform vec3 uCentre, uLightDir;
varying vec3 vNormal, vColor, vWorld; varying vec2 vMR;
void main(){{
  vec3 p = aPos + (aCentroid - uCentre) * uExplode;
  if (uShadow > 0.5) {{
    float denom = max(uLightDir.z, 0.15);
    p = vec3(p.x - uLightDir.x*(p.z/denom), p.y - uLightDir.y*(p.z/denom), 0.0);
  }}
  vWorld = p; vNormal = aNormal; vColor = aColor; vMR = aMR;
  gl_Position = uProj*uView*vec4(p,1.0);
}}`;
const FS = `precision highp float;
varying vec3 vNormal, vColor, vWorld; varying vec2 vMR;
uniform vec3 uEye, uLightDir; uniform float uShadow;
vec3 environment(vec3 d) {{
  float up = clamp(d.z*0.5 + 0.5, 0.0, 1.0);
  vec3 sky = mix(vec3(0.20,0.25,0.33), vec3(0.62,0.72,0.88), pow(up, 0.65));
  return mix(vec3(0.10,0.095,0.088), sky, smoothstep(-0.18, 0.10, d.z));
}}
float ggx(float ndh, float a) {{
  float a2 = a*a; float d = ndh*ndh*(a2-1.0)+1.0;
  return a2/(3.14159265*d*d);
}}
float smithG(float ndv, float ndl, float a) {{
  float k = a*0.5;
  return (ndv/(ndv*(1.0-k)+k)) * (ndl/(ndl*(1.0-k)+k));
}}
vec3 aces(vec3 x) {{
  return clamp((x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14), 0.0, 1.0);
}}
void main(){{
  if (uShadow > 0.5) {{ gl_FragColor = vec4(0.0,0.0,0.0,0.32); return; }}
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uEye - vWorld);
  if (dot(N,V) < 0.0) N = -N;
  vec3 albedo = pow(vColor, vec3(2.2));
  float metallic = vMR.x;
  float rough = clamp(vMR.y, 0.045, 1.0);
  float a = rough*rough;
  vec3 F0 = mix(vec3(0.04), albedo, metallic);
  vec3 lit = vec3(0.0);
  for (int i = 0; i < 2; i++) {{
    vec3 L = i == 0 ? normalize(uLightDir) : normalize(vec3(-0.45,-0.6,0.35));
    vec3 radiance = i == 0 ? vec3(2.6,2.52,2.38) : vec3(0.30,0.34,0.42);
    vec3 H = normalize(V+L);
    float ndl = max(dot(N,L), 0.0);
    float ndv = max(dot(N,V), 1e-4);
    float ndh = max(dot(N,H), 0.0);
    float vdh = max(dot(V,H), 0.0);
    vec3 F = F0 + (1.0-F0)*pow(1.0-vdh, 5.0);
    vec3 spec = (ggx(ndh,a)*smithG(ndv,ndl,a)*F)/(4.0*ndv*ndl + 1e-4);
    lit += ((1.0-F)*(1.0-metallic)*albedo/3.14159265 + spec)*radiance*ndl;
  }}
  vec3 R = reflect(-V, N);
  float ndv = max(dot(N,V), 1e-4);
  vec3 Fr = F0 + (max(vec3(1.0-rough), F0)-F0)*pow(1.0-ndv, 5.0);
  vec3 ambient = environment(N)*albedo*(1.0-metallic)*0.85
               + mix(environment(R), environment(N), rough)*Fr;
  float contact = mix(0.62, 1.0, clamp(vWorld.z/0.05, 0.0, 1.0));
  gl_FragColor = vec4(pow(aces((lit + ambient)*contact), vec3(1.0/2.2)), 1.0);
}}`;

function shader(type, src) {{
  const s = gl.createShader(type);
  gl.shaderSource(s, src); gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS))
    throw new Error(gl.getShaderInfoLog(s));
  return s;
}}
const prog = gl.createProgram();
gl.attachShader(prog, shader(gl.VERTEX_SHADER, VS));
gl.attachShader(prog, shader(gl.FRAGMENT_SHADER, FS));
gl.linkProgram(prog);
gl.useProgram(prog);

function bind(name, data, size) {{
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(prog, name);
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0);
}}
bind("aPos", positions, 3);
bind("aNormal", normals, 3);
bind("aColor", colors, 3);
bind("aCentroid", centroids, 3);
bind("aMR", mrs, 2);

const uProj = gl.getUniformLocation(prog, "uProj");
const uView = gl.getUniformLocation(prog, "uView");
const uExplode = gl.getUniformLocation(prog, "uExplode");
const uCentre = gl.getUniformLocation(prog, "uCentre");
gl.enable(gl.DEPTH_TEST);
gl.enable(gl.CULL_FACE);
gl.cullFace(gl.BACK);

function perspective(fov, aspect, near, far) {{
  const f = 1/Math.tan(fov/2);
  return [f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)/(near-far),-1,
          0,0,2*far*near/(near-far),0];
}}
function lookAt(eye, target, up) {{
  const z = [eye[0]-target[0], eye[1]-target[1], eye[2]-target[2]];
  let l = Math.hypot(...z); z.forEach((v,i)=>z[i]=v/l);
  const x = [up[1]*z[2]-up[2]*z[1], up[2]*z[0]-up[0]*z[2], up[0]*z[1]-up[1]*z[0]];
  l = Math.hypot(...x)||1; x.forEach((v,i)=>x[i]=v/l);
  const y = [z[1]*x[2]-z[2]*x[1], z[2]*x[0]-z[0]*x[2], z[0]*x[1]-z[1]*x[0]];
  return [x[0],y[0],z[0],0, x[1],y[1],z[1],0, x[2],y[2],z[2],0,
    -(x[0]*eye[0]+x[1]*eye[1]+x[2]*eye[2]),
    -(y[0]*eye[0]+y[1]*eye[1]+y[2]*eye[2]),
    -(z[0]*eye[0]+z[1]*eye[1]+z[2]*eye[2]), 1];
}}

function draw() {{
  const w = Math.max(1, Math.floor(canvas.clientWidth*devicePixelRatio));
  const h = Math.max(1, Math.floor(canvas.clientHeight*devicePixelRatio));
  if (canvas.width!==w || canvas.height!==h) {{ canvas.width=w; canvas.height=h; }}
  gl.viewport(0,0,w,h);
  gl.clearColor(0.055,0.075,0.10,1);
  gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  const eye = [
    centre[0] + dist*Math.cos(pitch)*Math.cos(yaw),
    centre[1] + dist*Math.cos(pitch)*Math.sin(yaw),
    centre[2] + dist*Math.sin(pitch),
  ];
  gl.uniformMatrix4fv(uProj, false,
    perspective(0.85, Math.max(0.2, w/h), span*0.01, span*40));
  gl.uniformMatrix4fv(uView, false, lookAt(eye, centre, [0,0,1]));
  gl.uniform1f(uExplode, explode);
  gl.uniform3fv(uCentre, centre);
  gl.uniform3fv(gl.getUniformLocation(prog,"uEye"), new Float32Array(eye));
  gl.uniform3fv(gl.getUniformLocation(prog,"uLightDir"),
    new Float32Array(LIGHT_DIR));
  const shadowLoc = gl.getUniformLocation(prog,"uShadow");
  gl.enable(gl.STENCIL_TEST);
  gl.clear(gl.STENCIL_BUFFER_BIT);
  gl.stencilFunc(gl.NOTEQUAL, 1, 0xFF);
  gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  gl.disable(gl.CULL_FACE);
  gl.depthMask(false);
  gl.uniform1f(shadowLoc, 1.0);
  gl.drawArrays(gl.TRIANGLES, 0, vertexCount);
  gl.depthMask(true);
  gl.enable(gl.CULL_FACE);
  gl.disable(gl.BLEND);
  gl.disable(gl.STENCIL_TEST);
  gl.uniform1f(shadowLoc, 0.0);
  gl.drawArrays(gl.TRIANGLES, 0, vertexCount);
}}

canvas.addEventListener("pointerdown", e => {{
  dragging=true; lastX=e.clientX; lastY=e.clientY;
  canvas.setPointerCapture(e.pointerId);
}});
canvas.addEventListener("pointermove", e => {{
  if(!dragging) return;
  yaw += (e.clientX-lastX)*0.01;
  pitch = Math.max(-1.5, Math.min(1.5, pitch + (e.clientY-lastY)*0.01));
  lastX=e.clientX; lastY=e.clientY; draw();
}});
canvas.addEventListener("pointerup", ()=>{{dragging=false;}});
canvas.addEventListener("wheel", e => {{
  e.preventDefault();
  dist = Math.max(span*0.3, Math.min(span*8, dist + e.deltaY*span*0.002));
  draw();
}}, {{passive:false}});
document.getElementById("fit").onclick = () => {{
  yaw=-0.9; pitch=0.42; dist=span*2.1; explode=0; draw();
}};
document.getElementById("explode").onclick = () => {{
  explode = explode > 0 ? 0 : 0.45; draw();
}};
document.getElementById("spin").onclick = () => {{
  spinning = !spinning;
  if (spinning) requestAnimationFrame(function step() {{
    if (!spinning) return;
    yaw += 0.006; draw(); requestAnimationFrame(step);
  }});
}};
new ResizeObserver(draw).observe(canvas);
draw();
</script>
</body>
</html>
"""


def render_assembly(
    assembly: Assembly,
    output_dir: str | Path,
    *,
    analysis: dict[str, Any] | None = None,
    run_analysis: bool = True,
) -> dict[str, Any]:
    """Write a self-contained viewer plus a manifest for one assembly."""

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    scene = assembly.scene()
    manifest = assembly.manifest()

    if analysis is None and run_analysis:
        from .analysis import analyse

        analysis = analyse(assembly)

    page = root / f"{assembly.id}.html"
    page.write_text(
        _document(assembly, scene, manifest, analysis),
        encoding="utf-8",
        newline="\n",
    )
    manifest_path = root / f"{assembly.id}.manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    stl_path = root / f"{assembly.id}.stl"
    stl_path.write_bytes(assembly.mesh().to_stl_binary())

    if analysis is not None:
        (root / f"{assembly.id}.analysis.json").write_text(
            json.dumps(analysis, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    return {
        "assembly_id": assembly.id,
        "design_rules_passed": None if analysis is None else analysis["passed"],
        "viewer_path": str(page),
        "manifest_path": str(manifest_path),
        "stl_path": str(stl_path),
        "stl_sha256": hashlib.sha256(stl_path.read_bytes()).hexdigest(),
        "triangle_count": assembly.mesh().triangle_count,
        "offline": True,
    }


__all__ = ["render_assembly"]
