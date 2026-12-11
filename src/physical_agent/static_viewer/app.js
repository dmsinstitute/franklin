"use strict";

const scene = JSON.parse(document.getElementById("sceneData").textContent);
const trace = JSON.parse(document.getElementById("traceData").textContent);
const review = JSON.parse(document.getElementById("reviewData").textContent || "{}");
const canvas = document.getElementById("viewer");
const hud = document.getElementById("hudHint");
const gl = canvas.getContext("webgl", { antialias: true, alpha: false, depth: true });

function hexToRgb(hex) {
  const value = String(hex || "#888888").replace("#", "");
  return [
    parseInt(value.slice(0, 2), 16) / 255,
    parseInt(value.slice(2, 4), 16) / 255,
    parseInt(value.slice(4, 6), 16) / 255
  ];
}

function boundsOf(item) {
  const box = item.bounds;
  return [box.minimum_m.map(Number), box.maximum_m.map(Number)];
}

function centerOf(item) {
  const [a, b] = boundsOf(item);
  return [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])];
}

function sizeOf(item) {
  const [a, b] = boundsOf(item);
  return [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
}

function shortHash(value) {
  const text = String(value || "");
  return text.length <= 16 ? text : `${text.slice(0, 8)}…${text.slice(-6)}`;
}

const allPoints = scene.objects.flatMap((item) => boundsOf(item));
const mins = [0, 1, 2].map((i) => Math.min(...allPoints.map((p) => p[i])));
const maxs = [0, 1, 2].map((i) => Math.max(...allPoints.map((p) => p[i])));
const sceneCenter = mins.map((v, i) => (v + maxs[i]) / 2);
const sceneSpan = Math.max(...maxs.map((v, i) => v - mins[i]), 0.05);

const camera = scene.camera || {};
const eye0 = (camera.eye_m || [
  sceneCenter[0] + sceneSpan,
  sceneCenter[1] - sceneSpan,
  sceneCenter[2] + 0.6 * sceneSpan
]).map(Number);
const target0 = (camera.target_m || sceneCenter).map(Number);
const up0 = (camera.up || [0, 0, 1]).map(Number);

let yaw = Math.atan2(eye0[0] - target0[0], target0[1] - eye0[1]);
let pitch = Math.asin(
  Math.max(
    -0.89,
    Math.min(
      0.89,
      (eye0[2] - target0[2]) /
        Math.hypot(eye0[0] - target0[0], eye0[1] - target0[1], eye0[2] - target0[2])
    )
  )
);
let distance = Math.hypot(eye0[0] - target0[0], eye0[1] - target0[1], eye0[2] - target0[2]);
let stepIndex = 0;
let selected = "";
let explode = 0;
let dragging = false;
let lastX = 0;
let lastY = 0;
let pointerMoved = false;

function shader(type, source) {
  const value = gl.createShader(type);
  gl.shaderSource(value, source);
  gl.compileShader(value);
  if (!gl.getShaderParameter(value, gl.COMPILE_STATUS)) {
    throw new Error(gl.getShaderInfoLog(value));
  }
  return value;
}

let program = null;
const attribs = {};
const uniforms = {};
let meshBuffer = null;
let normalBuffer = null;

if (gl) {
  try {
    program = gl.createProgram();
    gl.attachShader(
      program,
      shader(
        gl.VERTEX_SHADER,
        `
      attribute vec3 aPosition;
      attribute vec3 aNormal;
      uniform mat4 uMVP;
      uniform mat4 uModel;
      uniform mat3 uNormalMatrix;
      varying vec3 vNormal;
      varying vec3 vWorld;
      void main() {
        vec4 world = uModel * vec4(aPosition, 1.0);
        vWorld = world.xyz;
        vNormal = normalize(uNormalMatrix * aNormal);
        gl_Position = uMVP * vec4(aPosition, 1.0);
      }
    `
      )
    );
    gl.attachShader(
      program,
      shader(
        gl.FRAGMENT_SHADER,
        `
      precision mediump float;
      varying vec3 vNormal;
      varying vec3 vWorld;
      uniform vec3 uColor;
      uniform vec3 uLightDir;
      uniform vec3 uFillDir;
      uniform vec3 uEye;
      uniform float uAmbient;
      uniform float uMetal;
      uniform float uHighlight;
      uniform float uOpacity;
      void main() {
        vec3 n = normalize(vNormal);
        float ndl = max(dot(n, normalize(uLightDir)), 0.0);
        float fill = max(dot(n, normalize(uFillDir)), 0.0) * 0.28;
        vec3 viewDir = normalize(uEye - vWorld);
        vec3 halfDir = normalize(normalize(uLightDir) + viewDir);
        float spec = pow(max(dot(n, halfDir), 0.0), mix(18.0, 48.0, uMetal)) * mix(0.12, 0.45, uMetal);
        float rim = pow(1.0 - max(dot(n, viewDir), 0.0), 2.0) * 0.12;
        vec3 base = uColor * (uAmbient + 0.72 * ndl + fill) + vec3(spec + rim);
        float grain = fract(sin(dot(vWorld.xy, vec2(12.9898, 78.233))) * 43758.5453);
        base *= 0.97 + 0.03 * grain;
        base = mix(base, vec3(1.0, 0.84, 0.28), uHighlight * 0.5);
        float ground = smoothstep(0.0, 0.04, vWorld.z);
        base *= 0.78 + 0.22 * ground;
        gl_FragColor = vec4(base, uOpacity);
      }
    `
      )
    );
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(program));
    }
    attribs.position = gl.getAttribLocation(program, "aPosition");
    attribs.normal = gl.getAttribLocation(program, "aNormal");
    [
      "uMVP",
      "uModel",
      "uNormalMatrix",
      "uColor",
      "uLightDir",
      "uFillDir",
      "uEye",
      "uAmbient",
      "uMetal",
      "uHighlight",
      "uOpacity"
    ].forEach((name) => {
      uniforms[name] = gl.getUniformLocation(program, name);
    });
    meshBuffer = gl.createBuffer();
    normalBuffer = gl.createBuffer();
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.CULL_FACE);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    hud.textContent = "Drag orbit · wheel zoom · click select · explode separates parts";
  } catch (error) {
    program = null;
    hud.textContent = `WebGL setup failed: ${error.message}`;
  }
} else {
  hud.textContent = "WebGL unavailable — use procedure and inspector panels.";
}

function mat4Identity() {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
}
function mat4Multiply(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] =
        a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    }
  }
  return out;
}
function mat4Perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2);
  const nf = 1 / (near - far);
  const out = new Float32Array(16);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = (far + near) * nf;
  out[11] = -1;
  out[14] = 2 * far * near * nf;
  return out;
}
function mat4LookAt(eye, target, up) {
  let zx = eye[0] - target[0];
  let zy = eye[1] - target[1];
  let zz = eye[2] - target[2];
  let zl = Math.hypot(zx, zy, zz) || 1;
  zx /= zl;
  zy /= zl;
  zz /= zl;
  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  let xl = Math.hypot(xx, xy, xz) || 1;
  xx /= xl;
  xy /= xl;
  xz /= xl;
  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;
  const out = mat4Identity();
  out[0] = xx;
  out[1] = yx;
  out[2] = zx;
  out[4] = xy;
  out[5] = yy;
  out[6] = zy;
  out[8] = xz;
  out[9] = yz;
  out[10] = zz;
  out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  return out;
}
function mat3FromMat4(m) {
  return new Float32Array([m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]]);
}

function pushBox(positions, normals, min, max) {
  const corners = [
    [min[0], min[1], min[2]],
    [max[0], min[1], min[2]],
    [max[0], max[1], min[2]],
    [min[0], max[1], min[2]],
    [min[0], min[1], max[2]],
    [max[0], min[1], max[2]],
    [max[0], max[1], max[2]],
    [min[0], max[1], max[2]]
  ];
  const faces = [
    [0, 1, 2, 0, 2, 3, [0, 0, -1]],
    [4, 6, 5, 4, 7, 6, [0, 0, 1]],
    [0, 4, 5, 0, 5, 1, [0, -1, 0]],
    [2, 6, 7, 2, 7, 3, [0, 1, 0]],
    [0, 3, 7, 0, 7, 4, [-1, 0, 0]],
    [1, 5, 6, 1, 6, 2, [1, 0, 0]]
  ];
  faces.forEach((face) => {
    const n = face[6];
    for (let i = 0; i < 6; i++) {
      positions.push(...corners[face[i]]);
      normals.push(...n);
    }
  });
}

function pushCylinder(positions, normals, center, axis, radius, length, segments) {
  const a = axis.slice();
  const al = Math.hypot(a[0], a[1], a[2]) || 1;
  a[0] /= al;
  a[1] /= al;
  a[2] /= al;
  const bx = Math.abs(a[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  let ux = bx[1] * a[2] - bx[2] * a[1];
  let uy = bx[2] * a[0] - bx[0] * a[2];
  let uz = bx[0] * a[1] - bx[1] * a[0];
  let ul = Math.hypot(ux, uy, uz) || 1;
  ux /= ul;
  uy /= ul;
  uz /= ul;
  const vx = a[1] * uz - a[2] * uy;
  const vy = a[2] * ux - a[0] * uz;
  const vz = a[0] * uy - a[1] * ux;
  const half = 0.5 * length;
  const ring = [];
  for (let i = 0; i < segments; i++) {
    const t = (i / segments) * Math.PI * 2;
    const c = Math.cos(t);
    const s = Math.sin(t);
    ring.push([
      center[0] + radius * (c * ux + s * vx),
      center[1] + radius * (c * uy + s * vy),
      center[2] + radius * (c * uz + s * vz),
      c * ux + s * vx,
      c * uy + s * vy,
      c * uz + s * vz
    ]);
  }
  for (let i = 0; i < segments; i++) {
    const j = (i + 1) % segments;
    const p0 = [ring[i][0] - a[0] * half, ring[i][1] - a[1] * half, ring[i][2] - a[2] * half];
    const p1 = [ring[j][0] - a[0] * half, ring[j][1] - a[1] * half, ring[j][2] - a[2] * half];
    const p2 = [ring[j][0] + a[0] * half, ring[j][1] + a[1] * half, ring[j][2] + a[2] * half];
    const p3 = [ring[i][0] + a[0] * half, ring[i][1] + a[1] * half, ring[i][2] + a[2] * half];
    const n0 = [ring[i][3], ring[i][4], ring[i][5]];
    const n1 = [ring[j][3], ring[j][4], ring[j][5]];
    positions.push(...p0, ...p1, ...p2, ...p0, ...p2, ...p3);
    normals.push(...n0, ...n1, ...n1, ...n0, ...n1, ...n0);
  }
  const top = [
    center[0] + a[0] * half,
    center[1] + a[1] * half,
    center[2] + a[2] * half
  ];
  const bottom = [
    center[0] - a[0] * half,
    center[1] - a[1] * half,
    center[2] - a[2] * half
  ];
  for (let i = 0; i < segments; i++) {
    const j = (i + 1) % segments;
    const t0 = [ring[i][0] + a[0] * half, ring[i][1] + a[1] * half, ring[i][2] + a[2] * half];
    const t1 = [ring[j][0] + a[0] * half, ring[j][1] + a[1] * half, ring[j][2] + a[2] * half];
    const b0 = [ring[i][0] - a[0] * half, ring[i][1] - a[1] * half, ring[i][2] - a[2] * half];
    const b1 = [ring[j][0] - a[0] * half, ring[j][1] - a[1] * half, ring[j][2] - a[2] * half];
    positions.push(...top, ...t0, ...t1);
    normals.push(...a, ...a, ...a);
    positions.push(...bottom, ...b1, ...b0);
    normals.push(-a[0], -a[1], -a[2], -a[0], -a[1], -a[2], -a[0], -a[1], -a[2]);
  }
}

function explodeOffset(item) {
  if (explode <= 0) return [0, 0, 0];
  const c = centerOf(item);
  const dir = [c[0] - sceneCenter[0], c[1] - sceneCenter[1], Math.max(0.02, c[2] - mins[2])];
  const len = Math.hypot(dir[0], dir[1], dir[2]) || 1;
  const scale = (explode / 100) * 0.12;
  return [dir[0] / len * scale, dir[1] / len * scale, dir[2] / len * scale + (explode / 100) * 0.04];
}

function metalnessFor(category) {
  const value = String(category || "");
  if (/rail|carriage|pulley|fastener|extrusion|shaft/.test(value)) return 0.85;
  if (/motor|controller|switch/.test(value)) return 0.35;
  if (/belt|cover|clamp|bracket/.test(value)) return 0.15;
  return 0.4;
}

function meshesForItem(item) {
  const offset = explodeOffset(item);
  const displays = Array.isArray(item.display) && item.display.length ? item.display : null;
  const meshes = [];
  if (displays) {
    displays.forEach((prim) => {
      const positions = [];
      const normals = [];
      if (prim.primitive === "cylinder") {
        const center = prim.center_m.map((v, i) => Number(v) + offset[i]);
        pushCylinder(
          positions,
          normals,
          center,
          prim.axis.map(Number),
          Number(prim.radius_m),
          Number(prim.length_m),
          28
        );
      } else {
        const center = prim.center_m.map((v, i) => Number(v) + offset[i]);
        const size = prim.size_m.map(Number);
        const min = center.map((v, i) => v - 0.5 * size[i]);
        const max = center.map((v, i) => v + 0.5 * size[i]);
        pushBox(positions, normals, min, max);
      }
      meshes.push({
        positions,
        normals,
        color: prim.color_hex || item.color_hex || "#6C91B2",
        metal: metalnessFor(item.category)
      });
    });
  } else {
    const positions = [];
    const normals = [];
    const [min0, max0] = boundsOf(item);
    const min = min0.map((v, i) => v + offset[i]);
    const max = max0.map((v, i) => v + offset[i]);
    pushBox(positions, normals, min, max);
    meshes.push({
      positions,
      normals,
      color: item.color_hex || "#6C91B2",
      metal: metalnessFor(item.category)
    });
  }
  return meshes;
}

function environmentMeshes() {
  const surface = scene.workspace_surface || {};
  const center = (surface.center_m || sceneCenter).map(Number);
  const size = (surface.size_m || [sceneSpan + 0.2, sceneSpan + 0.2]).map(Number);
  const thickness = Number(surface.thickness_m || 0.04);
  const z = Number(surface.z_m || 0);
  const meshes = [];

  const floor = { positions: [], normals: [] };
  pushBox(
    floor.positions,
    floor.normals,
    [center[0] - 1.2, center[1] - 1.0, z - thickness - 0.12],
    [center[0] + 1.2, center[1] + 1.0, z - thickness - 0.118]
  );
  meshes.push({ ...floor, color: "#2a3138", metal: 0.05, opacity: 1 });

  const top = { positions: [], normals: [] };
  pushBox(
    top.positions,
    top.normals,
    [center[0] - 0.5 * size[0], center[1] - 0.5 * size[1], z - thickness],
    [center[0] + 0.5 * size[0], center[1] + 0.5 * size[1], z]
  );
  meshes.push({ ...top, color: surface.color_hex || "#9A7B4F", metal: 0.08, opacity: 1 });

  const legInsetX = 0.5 * size[0] - 0.03;
  const legInsetY = 0.5 * size[1] - 0.03;
  [[-1, -1], [1, -1], [-1, 1], [1, 1]].forEach(([sx, sy]) => {
    const leg = { positions: [], normals: [] };
    const lx = center[0] + sx * legInsetX;
    const ly = center[1] + sy * legInsetY;
    pushBox(
      leg.positions,
      leg.normals,
      [lx - 0.018, ly - 0.018, z - thickness - 0.12],
      [lx + 0.018, ly + 0.018, z - thickness]
    );
    meshes.push({ ...leg, color: "#6d5538", metal: 0.05, opacity: 1 });
  });

  const wall = { positions: [], normals: [] };
  pushBox(
    wall.positions,
    wall.normals,
    [center[0] - 1.2, center[1] + 0.55, z - 0.05],
    [center[0] + 1.2, center[1] + 0.56, z + 0.55]
  );
  meshes.push({ ...wall, color: "#3a4550", metal: 0.02, opacity: 1 });

  return meshes;
}

function shadowMeshes() {
  const z = scene.workspace_surface ? Number(scene.workspace_surface.z_m || 0) + 0.0008 : 0.0008;
  const meshes = [];
  scene.objects.forEach((item) => {
    const [min, max] = boundsOf(item);
    const offset = explodeOffset(item);
    const pad = 0.005;
    const mesh = { positions: [], normals: [] };
    pushBox(
      mesh.positions,
      mesh.normals,
      [min[0] - pad + offset[0], min[1] - pad + offset[1], z],
      [max[0] + pad + offset[0], max[1] + pad + offset[1], z + 0.00025]
    );
    meshes.push({ ...mesh, color: "#1a140e", metal: 0.0, opacity: 0.35 });
  });
  return meshes;
}

function activeObjects() {
  if (selected) return new Set([selected]);
  return new Set((trace[stepIndex].objects || []).map(String));
}

function eyePosition() {
  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  return [
    target0[0] + distance * sy * cp,
    target0[1] - distance * cy * cp,
    target0[2] + distance * sp
  ];
}

function drawMesh(mesh, mvp, model, eye, highlight) {
  if (!mesh.positions.length) return;
  gl.bindBuffer(gl.ARRAY_BUFFER, meshBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(mesh.positions), gl.DYNAMIC_DRAW);
  gl.enableVertexAttribArray(attribs.position);
  gl.vertexAttribPointer(attribs.position, 3, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, normalBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(mesh.normals), gl.DYNAMIC_DRAW);
  gl.enableVertexAttribArray(attribs.normal);
  gl.vertexAttribPointer(attribs.normal, 3, gl.FLOAT, false, 0, 0);
  gl.uniformMatrix4fv(uniforms.uMVP, false, mvp);
  gl.uniformMatrix4fv(uniforms.uModel, false, model);
  gl.uniformMatrix3fv(uniforms.uNormalMatrix, false, mat3FromMat4(model));
  gl.uniform3fv(uniforms.uColor, hexToRgb(mesh.color));
  gl.uniform3fv(uniforms.uLightDir, new Float32Array([0.42, -0.28, 0.86]));
  gl.uniform3fv(uniforms.uFillDir, new Float32Array([-0.35, 0.55, 0.25]));
  gl.uniform3fv(uniforms.uEye, new Float32Array(eye));
  gl.uniform1f(uniforms.uAmbient, 0.2);
  gl.uniform1f(uniforms.uMetal, mesh.metal || 0.3);
  gl.uniform1f(uniforms.uHighlight, highlight);
  gl.uniform1f(uniforms.uOpacity, mesh.opacity == null ? 1 : mesh.opacity);
  gl.drawArrays(gl.TRIANGLES, 0, mesh.positions.length / 3);
}

function draw() {
  if (!gl || !program) return;
  const width = Math.max(1, Math.floor(canvas.clientWidth * devicePixelRatio));
  const height = Math.max(1, Math.floor(canvas.clientHeight * devicePixelRatio));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  gl.viewport(0, 0, width, height);
  gl.clearColor(0.08, 0.11, 0.14, 1);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.useProgram(program);

  const eye = eyePosition();
  const aspect = Math.max(0.2, width / Math.max(1, height));
  const proj = mat4Perspective(Math.PI / 4.4, aspect, 0.02, Math.max(8, distance * 4));
  const view = mat4LookAt(eye, target0, up0);
  const vp = mat4Multiply(proj, view);
  const model = mat4Identity();
  const mvp = mat4Multiply(vp, model);
  const active = activeObjects();

  environmentMeshes().forEach((mesh) => drawMesh(mesh, mvp, model, eye, 0));
  shadowMeshes().forEach((mesh) => drawMesh(mesh, mvp, model, eye, 0));
  scene.objects.forEach((item) => {
    const highlight = active.has(item.object_id) ? 1.0 : 0.0;
    meshesForItem(item).forEach((mesh) => drawMesh(mesh, mvp, model, eye, highlight));
  });
}

function raycast(clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  const x = ((clientX - rect.left) / rect.width) * 2 - 1;
  const y = -(((clientY - rect.top) / rect.height) * 2 - 1);
  const eye = eyePosition();
  const aspect = Math.max(0.2, canvas.clientWidth / Math.max(1, canvas.clientHeight));
  const proj = mat4Perspective(Math.PI / 4.4, aspect, 0.02, Math.max(8, distance * 4));
  const view = mat4LookAt(eye, target0, up0);
  const vp = mat4Multiply(proj, view);
  // Approximate inverse for direction via unproject near/far.
  function unproject(nx, ny, nz) {
    const m = vp;
    const a = m[0], b = m[4], c = m[8], d = m[12];
    const e = m[1], f = m[5], g = m[9], h = m[13];
    const i = m[2], j = m[6], k = m[10], l = m[14];
    const n = m[3], o = m[7], p = m[11], q = m[15];
    const inv = (function invert() {
      const out = new Float32Array(16);
      out[0] = f * k * q - f * l * p - j * g * q + j * h * p + n * g * l - n * h * k;
      // Fallback: analytic direction from camera toward screen point.
      return null;
    })();
    void inv;
    void a; void b; void c; void d; void e; void g; void h; void i; void j; void l; void n; void o; void p; void q;
    const forward = [
      target0[0] - eye[0],
      target0[1] - eye[1],
      target0[2] - eye[2]
    ];
    const fl = Math.hypot(...forward) || 1;
    forward[0] /= fl; forward[1] /= fl; forward[2] /= fl;
    let right = [
      up0[1] * forward[2] - up0[2] * forward[1],
      up0[2] * forward[0] - up0[0] * forward[2],
      up0[0] * forward[1] - up0[1] * forward[0]
    ];
    let rl = Math.hypot(...right) || 1;
    right = right.map((v) => v / rl);
    const up = [
      forward[1] * right[2] - forward[2] * right[1],
      forward[2] * right[0] - forward[0] * right[2],
      forward[0] * right[1] - forward[1] * right[0]
    ];
    const tan = Math.tan(Math.PI / 8.8);
    return [
      eye[0] + forward[0] + right[0] * nx * tan * aspect + up[0] * ny * tan,
      eye[1] + forward[1] + right[1] * nx * tan * aspect + up[1] * ny * tan,
      eye[2] + forward[2] + right[2] * nx * tan * aspect + up[2] * ny * tan
    ];
  }
  const farPoint = unproject(x, y, 1);
  const dir = [farPoint[0] - eye[0], farPoint[1] - eye[1], farPoint[2] - eye[2]];
  const dl = Math.hypot(...dir) || 1;
  dir[0] /= dl; dir[1] /= dl; dir[2] /= dl;

  let best = null;
  let bestT = Infinity;
  scene.objects.forEach((item) => {
    const [min0, max0] = boundsOf(item);
    const offset = explodeOffset(item);
    const min = min0.map((v, i) => v + offset[i]);
    const max = max0.map((v, i) => v + offset[i]);
    let tmin = 0;
    let tmax = Infinity;
    for (let i = 0; i < 3; i++) {
      if (Math.abs(dir[i]) < 1e-8) {
        if (eye[i] < min[i] || eye[i] > max[i]) return;
        continue;
      }
      let t1 = (min[i] - eye[i]) / dir[i];
      let t2 = (max[i] - eye[i]) / dir[i];
      if (t1 > t2) {
        const tmp = t1; t1 = t2; t2 = tmp;
      }
      tmin = Math.max(tmin, t1);
      tmax = Math.min(tmax, t2);
      if (tmin > tmax) return;
    }
    if (tmin >= 0 && tmin < bestT) {
      bestT = tmin;
      best = item.object_id;
    }
  });
  return best;
}

function setSelected(objectId) {
  selected = objectId || "";
  document.querySelectorAll(".comp-card").forEach((node) => {
    node.classList.toggle("active", node.dataset.id === selected);
  });
  updateInspector();
  draw();
}

function viewerText(tag, className, value) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  element.textContent = String(value);
  return element;
}

function viewerStatus(text, status) {
  const row = viewerText("div", "idx", "");
  const dot = viewerText("span", "status-dot", "");
  if (["pass", "fail", "warn", "unverified", "blocked"].includes(status)) {
    dot.classList.add(status);
  }
  row.append(dot, document.createTextNode(String(text)));
  return row;
}

function updateInspector() {
  const pane = document.getElementById("inspectPane");
  const item = scene.objects.find((entry) => entry.object_id === selected);
  if (!item) {
    pane.innerHTML = '<p class="empty">Select a part in the scene or component list.</p>';
    return;
  }
  const size = sizeOf(item);
  const center = centerOf(item);
  const support = item.support || {};
  const details = viewerText("dl", "kv", "");
  const fields = [
    ["ID", item.object_id],
    ["Label", item.label || item.object_id],
    ["Kind", item.category || "component"],
    ["Size (m)", size.map((v) => v.toFixed(4)).join(" × ")],
    ["Center (m)", center.map((v) => v.toFixed(4)).join(", ")],
    ["Support", (support.kind || "missing") + (support.object_id ? " → " + support.object_id : "")],
    ["Display", Array.isArray(item.display) ? item.display.length + " solids" : "AABB only"],
  ];
  for (const [label, value] of fields) {
    const detail = viewerText("dd", "", value);
    if (label === "ID") detail.title = String(value);
    details.append(viewerText("dt", "", label), detail);
  }
  pane.replaceChildren(details);
}

function renderSteps() {
  const host = document.getElementById("stepList");
  host.innerHTML = "";
  trace.forEach((record, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "step-card" + (index === stepIndex ? " active" : "");
    button.dataset.index = String(index);
    const status = record.status || "unverified";
    const checks = (record.checks || []).join("; ") || "No checks recorded";
    button.append(
      viewerStatus(`Step ${index + 1} · ${status}`, status),
      viewerText("div", "title", record.description || record.operation_id || "Operation"),
      viewerText("div", "detail", checks),
    );
    button.onclick = () => {
      stepIndex = index;
      selected = "";
      syncStepUi();
    };
    host.appendChild(button);
  });
}

function renderComponents(filter) {
  const host = document.getElementById("componentList");
  const query = String(filter || "").trim().toLowerCase();
  host.innerHTML = "";
  scene.objects.forEach((item) => {
    const hay = `${item.object_id} ${item.label || ""} ${item.category || ""}`.toLowerCase();
    if (query && !hay.includes(query)) return;
    const button = document.createElement("button");
    button.type = "button";
    button.className = "comp-card" + (item.object_id === selected ? " active" : "");
    button.dataset.id = item.object_id;
    button.append(
      viewerText("div", "kind", item.category || "component"),
      viewerText("div", "title", item.label || item.object_id),
      viewerText("div", "detail", item.object_id),
    );
    button.onclick = () => setSelected(item.object_id);
    host.appendChild(button);
  });
  if (!host.children.length) {
    host.innerHTML = '<p class="empty">No components match.</p>';
  }
}

function renderVerification() {
  const host = document.getElementById("verifyPane");
  const acceptance = review.acceptance || {};
  const results = acceptance.results || [];
  if (!results.length) {
    host.innerHTML = '<p class="empty">No acceptance results embedded for this run.</p>';
    return;
  }
  const summary = document.createElement("p");
  summary.className = "muted";
  summary.textContent = `${acceptance.passed_count || 0} passed · ${acceptance.failed_count || 0} failed`;
  host.appendChild(summary);
  results.forEach((item) => {
    const card = document.createElement("div");
    card.className = "check-card";
    const status = item.status || (item.passed ? "pass" : "fail");
    card.append(
      viewerStatus(item.criterion_id || "criterion", status),
      viewerText("div", "detail", item.detail || item.message || status),
    );
    host.appendChild(card);
  });
}

function syncStepUi() {
  document.getElementById("step").value = String(stepIndex);
  document.getElementById("previous").disabled = stepIndex === 0;
  document.getElementById("next").disabled = stepIndex === trace.length - 1;
  document.getElementById("stepStatus").textContent =
    `Step ${stepIndex + 1}/${trace.length}`;
  renderSteps();
  updateInspector();
  draw();
}

document.querySelectorAll(".tabs button").forEach((button) => {
  button.onclick = () => {
    document.querySelectorAll(".tabs button").forEach((node) => node.classList.remove("active"));
    document.querySelectorAll(".tab-pane").forEach((node) => node.classList.remove("active"));
    button.classList.add("active");
    document.getElementById(button.dataset.tab).classList.add("active");
  };
});

document.getElementById("previous").onclick = () => {
  stepIndex = Math.max(0, stepIndex - 1);
  selected = "";
  syncStepUi();
};
document.getElementById("next").onclick = () => {
  stepIndex = Math.min(trace.length - 1, stepIndex + 1);
  selected = "";
  syncStepUi();
};
document.getElementById("step").oninput = (event) => {
  stepIndex = Number(event.target.value);
  selected = "";
  syncStepUi();
};
document.getElementById("explode").oninput = (event) => {
  explode = Number(event.target.value);
  draw();
};
document.getElementById("reset").onclick = () => {
  yaw = Math.atan2(eye0[0] - target0[0], target0[1] - eye0[1]);
  pitch = Math.asin(
    Math.max(
      -0.89,
      Math.min(
        0.89,
        (eye0[2] - target0[2]) /
          Math.hypot(eye0[0] - target0[0], eye0[1] - target0[1], eye0[2] - target0[2])
      )
    )
  );
  distance = Math.hypot(eye0[0] - target0[0], eye0[1] - target0[1], eye0[2] - target0[2]);
  selected = "";
  explode = 0;
  document.getElementById("explode").value = 0;
  syncStepUi();
};
document.getElementById("componentSearch").oninput = (event) => {
  renderComponents(event.target.value);
};

canvas.addEventListener("pointerdown", (event) => {
  dragging = true;
  pointerMoved = false;
  lastX = event.clientX;
  lastY = event.clientY;
  canvas.setPointerCapture(event.pointerId);
});
canvas.addEventListener("pointermove", (event) => {
  if (!dragging) return;
  const dx = event.clientX - lastX;
  const dy = event.clientY - lastY;
  if (Math.hypot(dx, dy) > 3) pointerMoved = true;
  yaw += dx * 0.01;
  pitch = Math.max(-1.2, Math.min(1.35, pitch + dy * 0.01));
  lastX = event.clientX;
  lastY = event.clientY;
  draw();
});
canvas.addEventListener("pointerup", (event) => {
  dragging = false;
  if (!pointerMoved) {
    const hit = raycast(event.clientX, event.clientY);
    setSelected(hit || "");
  }
});
canvas.addEventListener(
  "wheel",
  (event) => {
    event.preventDefault();
    distance = Math.max(0.18, Math.min(3.5, distance + event.deltaY * 0.0015));
    draw();
  },
  { passive: false }
);

document.getElementById("sceneHash").textContent = shortHash(review.scene_hash || "");
document.getElementById("sceneHash").title = review.scene_hash || "";
document.getElementById("traceHash").textContent = shortHash(review.trace_hash || "");
document.getElementById("traceHash").title = review.trace_hash || "";
document.getElementById("runLabel").textContent = review.run_id || scene.scene_id || "local-scene";
document.getElementById("step").max = String(Math.max(0, trace.length - 1));

renderComponents("");
renderVerification();
syncStepUi();
new ResizeObserver(draw).observe(canvas);
