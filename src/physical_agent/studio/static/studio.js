"use strict";

const hud = document.getElementById("hud");
const statusText = document.getElementById("statusText");
const runText = document.getElementById("runText");
const healthPill = document.getElementById("healthPill");
const canvas = document.getElementById("viewer");
const gl = canvas.getContext("webgl", { antialias: true, alpha: false, depth: true });

let scene = null;
let trace = [];
let review = {};
let stepIndex = 0;
let explode = 0;
let selected = "";
let yaw = 0.9;
let pitch = 0.45;
let distance = 0.85;
const DIST_MIN = 0.18;
const DIST_MAX = 40;
let target0 = [0.12, 0.0, 0.08];
let dragging = false;
let lastX = 0;
let lastY = 0;
let pointerMoved = false;
let cadMeshes = [];
let cadLoadToken = 0;

function setStatus(text, run) {
  statusText.textContent = text;
  runText.textContent = run || "";
}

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
function normaliseScene(raw) {
  if (raw.objects) return raw;
  const objects = (raw.scene_objects || []).map((item) => {
    const center = item.pose.position_m.map(Number);
    const size = item.geometry.bounding_box_m.map(Number);
    const half = size.map((v) => 0.5 * v);
    return {
      object_id: item.id,
      category: item.kind || "component",
      label: item.label || item.id,
      color_hex: item.color_hex || "#6C91B2",
      bounds: {
        minimum_m: center.map((v, i) => v - half[i]),
        maximum_m: center.map((v, i) => v + half[i])
      },
      support: item.support,
      display: item.display
    };
  });
  return { ...raw, objects, adapter: "analytic_aabb" };
}

function shader(type, source) {
  const value = gl.createShader(type);
  gl.shaderSource(value, source);
  gl.compileShader(value);
  if (!gl.getShaderParameter(value, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(value));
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
    gl.attachShader(program, shader(gl.VERTEX_SHADER, `
      attribute vec3 aPosition; attribute vec3 aNormal;
      uniform mat4 uMVP; uniform mat4 uModel; uniform mat3 uNormalMatrix;
      varying vec3 vNormal; varying vec3 vWorld;
      void main() {
        vec4 world = uModel * vec4(aPosition, 1.0);
        vWorld = world.xyz; vNormal = normalize(uNormalMatrix * aNormal);
        gl_Position = uMVP * vec4(aPosition, 1.0);
      }`));
    gl.attachShader(program, shader(gl.FRAGMENT_SHADER, `
      precision mediump float;
      varying vec3 vNormal; varying vec3 vWorld;
      uniform vec3 uColor; uniform vec3 uLightDir; uniform vec3 uFillDir; uniform vec3 uEye;
      uniform float uAmbient; uniform float uMetal; uniform float uHighlight; uniform float uOpacity;
      // Terrain shading. Ground drawn with the machine's own shader reads as a
      // large grey object rather than as ground, which is the difference
      // between a screenshot and a demo. No textures: an artifact that fetches
      // an image is not self-contained, so the variation is generated.
      uniform float uTerrain;      // 0 = ordinary part, 1 = ground
      uniform vec3 uTerrainSteep;  // colour where the surface is near-vertical
      uniform float uRelief;       // metres of relief, for the height ramp
      uniform float uFloor;        // world z of the lowest ground

      float hash21(vec2 p) {
        return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
      }
      float vnoise(vec2 p) {
        vec2 i = floor(p), f = fract(p);
        f = f * f * (3.0 - 2.0 * f);
        return mix(mix(hash21(i), hash21(i + vec2(1.0, 0.0)), f.x),
                   mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), f.x), f.y);
      }

      void main() {
        vec3 n = normalize(vNormal);
        vec3 lightDir = normalize(uLightDir);
        vec3 fillDir = normalize(uFillDir);
        float key = max(dot(n, lightDir), 0.0);
        float fill = max(dot(n, fillDir), 0.0);
        float sky = 0.5 + 0.5 * n.z;
        vec3 viewDir = normalize(uEye - vWorld);
        vec3 halfDir = normalize(lightDir + viewDir);
        vec3 albedo = pow(uColor, vec3(2.2));
        float metal = uMetal;

        if (uTerrain > 0.5) {
          // Slope decides material. Rock shows where the ground is too steep
          // to hold loose material, which is the cue that makes a heightfield
          // read as terrain rather than as a grey sheet.
          float slope = 1.0 - clamp(n.z, 0.0, 1.0);
          float steep = smoothstep(0.18, 0.55, slope);
          // Two octaves of detail, at metre and decimetre scale, so the
          // surface has grain when the camera comes down to the machine.
          float grain = vnoise(vWorld.xy * 1.7) * 0.6 + vnoise(vWorld.xy * 11.0) * 0.4;
          float rise = clamp((vWorld.z - uFloor) / max(uRelief, 1e-3), 0.0, 1.0);
          vec3 rock = pow(uTerrainSteep, vec3(2.2));
          albedo = mix(albedo, rock, steep);
          // Exposed high ground bleaches slightly, hollows darken. Cheap, and
          // it is what stops a large flat field looking painted.
          albedo *= 0.86 + 0.28 * rise;
          albedo *= 0.82 + 0.36 * grain;
          // Crevice darkening: concave ground is self-shadowed, and a slope
          // term is a serviceable stand-in for the occlusion we do not compute.
          albedo *= mix(1.0, 0.74, steep * 0.8);
          metal = 0.03;
        }

        // Computed after the terrain branch, so ground gets its own roughness.
        // Left where it was, terrain took the metal specular of whatever part
        // colour it inherited and every hillside had a chrome highlight.
        float specPower = mix(20.0, 82.0, metal);
        float spec = pow(max(dot(n, halfDir), 0.0), specPower);
        vec3 specColor = mix(vec3(0.04), max(albedo, vec3(0.08)), metal);
        float fresnel = pow(1.0 - max(dot(n, viewDir), 0.0), 3.0);
        float grain = fract(sin(dot(vWorld.xy, vec2(127.1, 311.7))) * 43758.5453);
        vec3 base = albedo * (uAmbient + 0.63 * key + 0.19 * fill + 0.16 * sky);
        base += specColor * spec * mix(0.28, 0.72, metal);
        base += vec3(0.08, 0.09, 0.075) * fresnel;
        base *= 0.985 + 0.015 * grain;
        base = mix(base, vec3(0.82, 0.96, 0.28), uHighlight * 0.38);
        base = base / (base + vec3(0.72));
        base = pow(base, vec3(1.0 / 2.2));
        gl_FragColor = vec4(base, uOpacity);
      }`));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    attribs.position = gl.getAttribLocation(program, "aPosition");
    attribs.normal = gl.getAttribLocation(program, "aNormal");
    ["uMVP","uModel","uNormalMatrix","uColor","uLightDir","uFillDir","uEye","uAmbient","uMetal","uHighlight","uOpacity",
     "uTerrain","uTerrainSteep","uRelief","uFloor"]
      .forEach((name) => { uniforms[name] = gl.getUniformLocation(program, name); });
    meshBuffer = gl.createBuffer();
    normalBuffer = gl.createBuffer();
    gl.enable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  } catch (error) {
    program = null;
    hud.textContent = `WebGL failed: ${error.message}`;
  }
}

function mat4Identity() {
  return new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
}
function mat4Multiply(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    out[c*4+r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
  }
  return out;
}
function mat4Perspective(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
  const out = new Float32Array(16);
  out[0] = f / aspect; out[5] = f; out[10] = (far + near) * nf; out[11] = -1; out[14] = 2 * far * near * nf;
  return out;
}
function mat4LookAt(eye, target, up) {
  let zx = eye[0]-target[0], zy = eye[1]-target[1], zz = eye[2]-target[2];
  let zl = Math.hypot(zx, zy, zz) || 1; zx/=zl; zy/=zl; zz/=zl;
  let xx = up[1]*zz - up[2]*zy, xy = up[2]*zx - up[0]*zz, xz = up[0]*zy - up[1]*zx;
  let xl = Math.hypot(xx, xy, xz) || 1; xx/=xl; xy/=xl; xz/=xl;
  const yx = zy*xz - zz*xy, yy = zz*xx - zx*xz, yz = zx*xy - zy*xx;
  const out = mat4Identity();
  out[0]=xx; out[1]=yx; out[2]=zx; out[4]=xy; out[5]=yy; out[6]=zy; out[8]=xz; out[9]=yz; out[10]=zz;
  out[12]=-(xx*eye[0]+xy*eye[1]+xz*eye[2]);
  out[13]=-(yx*eye[0]+yy*eye[1]+yz*eye[2]);
  out[14]=-(zx*eye[0]+zy*eye[1]+zz*eye[2]);
  return out;
}
function mat3FromMat4(m) { return new Float32Array([m[0],m[1],m[2], m[4],m[5],m[6], m[8],m[9],m[10]]); }

function pushBox(positions, normals, min, max) {
  const corners = [
    [min[0],min[1],min[2]],[max[0],min[1],min[2]],[max[0],max[1],min[2]],[min[0],max[1],min[2]],
    [min[0],min[1],max[2]],[max[0],min[1],max[2]],[max[0],max[1],max[2]],[min[0],max[1],max[2]]
  ];
  const faces = [
    [0,1,2,0,2,3,[0,0,-1]],[4,6,5,4,7,6,[0,0,1]],[0,4,5,0,5,1,[0,-1,0]],
    [2,6,7,2,7,3,[0,1,0]],[0,3,7,0,7,4,[-1,0,0]],[1,5,6,1,6,2,[1,0,0]]
  ];
  faces.forEach((face) => {
    const n = face[6];
    for (let i = 0; i < 6; i++) { positions.push(...corners[face[i]]); normals.push(...n); }
  });
}
function pushCylinder(positions, normals, center, axis, radius, length, segments) {
  const a = axis.slice();
  const al = Math.hypot(a[0], a[1], a[2]) || 1; a[0]/=al; a[1]/=al; a[2]/=al;
  const bx = Math.abs(a[1]) < 0.9 ? [0,1,0] : [1,0,0];
  let ux = bx[1]*a[2]-bx[2]*a[1], uy = bx[2]*a[0]-bx[0]*a[2], uz = bx[0]*a[1]-bx[1]*a[0];
  let ul = Math.hypot(ux,uy,uz)||1; ux/=ul; uy/=ul; uz/=ul;
  const vx = a[1]*uz-a[2]*uy, vy = a[2]*ux-a[0]*uz, vz = a[0]*uy-a[1]*ux;
  const half = 0.5 * length;
  const ring = [];
  for (let i = 0; i < segments; i++) {
    const t = (i / segments) * Math.PI * 2, c = Math.cos(t), s = Math.sin(t);
    ring.push([
      center[0] + radius * (c*ux + s*vx),
      center[1] + radius * (c*uy + s*vy),
      center[2] + radius * (c*uz + s*vz),
      c*ux + s*vx, c*uy + s*vy, c*uz + s*vz
    ]);
  }
  for (let i = 0; i < segments; i++) {
    const j = (i + 1) % segments;
    const p0 = [ring[i][0]-a[0]*half, ring[i][1]-a[1]*half, ring[i][2]-a[2]*half];
    const p1 = [ring[j][0]-a[0]*half, ring[j][1]-a[1]*half, ring[j][2]-a[2]*half];
    const p2 = [ring[j][0]+a[0]*half, ring[j][1]+a[1]*half, ring[j][2]+a[2]*half];
    const p3 = [ring[i][0]+a[0]*half, ring[i][1]+a[1]*half, ring[i][2]+a[2]*half];
    const n0 = [ring[i][3], ring[i][4], ring[i][5]];
    const n1 = [ring[j][3], ring[j][4], ring[j][5]];
    positions.push(...p0, ...p1, ...p2, ...p0, ...p2, ...p3);
    normals.push(...n0, ...n1, ...n1, ...n0, ...n1, ...n0);
  }
  const top = [center[0]+a[0]*half, center[1]+a[1]*half, center[2]+a[2]*half];
  const bottom = [center[0]-a[0]*half, center[1]-a[1]*half, center[2]-a[2]*half];
  for (let i = 0; i < segments; i++) {
    const j = (i + 1) % segments;
    const t0 = [ring[i][0]+a[0]*half, ring[i][1]+a[1]*half, ring[i][2]+a[2]*half];
    const t1 = [ring[j][0]+a[0]*half, ring[j][1]+a[1]*half, ring[j][2]+a[2]*half];
    const b0 = [ring[i][0]-a[0]*half, ring[i][1]-a[1]*half, ring[i][2]-a[2]*half];
    const b1 = [ring[j][0]-a[0]*half, ring[j][1]-a[1]*half, ring[j][2]-a[2]*half];
    positions.push(...top, ...t0, ...t1, ...bottom, ...b1, ...b0);
    normals.push(...a, ...a, ...a, -a[0],-a[1],-a[2], -a[0],-a[1],-a[2], -a[0],-a[1],-a[2]);
  }
}
function unitVector(value) {
  const out = value.map(Number);
  const length = Math.hypot(...out) || 1;
  return out.map((component) => component / length);
}
function cross(a, b) {
  return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
}
function pushOrientedBox(positions, normals, center, axis, size) {
  const forward = unitVector(axis);
  const reference = Math.abs(forward[2]) < 0.92 ? [0,0,1] : [0,1,0];
  const side = unitVector(cross(reference, forward));
  const up = unitVector(cross(forward, side));
  const half = size.map((value) => Number(value) * 0.5);
  const corner = (sf, ss, su) => [0,1,2].map((i) => center[i] + sf*half[0]*forward[i] + ss*half[1]*side[i] + su*half[2]*up[i]);
  const corners = [corner(-1,-1,-1),corner(1,-1,-1),corner(1,1,-1),corner(-1,1,-1),corner(-1,-1,1),corner(1,-1,1),corner(1,1,1),corner(-1,1,1)];
  const neg = (v) => v.map((value) => -value);
  const faces = [
    [0,1,2,0,2,3,neg(up)],[4,6,5,4,7,6,up],[0,4,5,0,5,1,neg(side)],
    [2,6,7,2,7,3,side],[0,3,7,0,7,4,neg(forward)],[1,5,6,1,6,2,forward]
  ];
  faces.forEach((face) => {
    const normal = face[6];
    for (let i = 0; i < 6; i++) { positions.push(...corners[face[i]]); normals.push(...normal); }
  });
}
function pushTorus(positions, normals, center, axis, majorRadius, minorRadius, majorSegments=48, minorSegments=10) {
  const normalAxis = unitVector(axis);
  const reference = Math.abs(normalAxis[2]) < 0.92 ? [0,0,1] : [1,0,0];
  const u = unitVector(cross(normalAxis, reference));
  const v = unitVector(cross(normalAxis, u));
  const vertex = (i, j) => {
    const theta = (i / majorSegments) * Math.PI * 2;
    const phi = (j / minorSegments) * Math.PI * 2;
    const radial = [0,1,2].map((k) => Math.cos(theta)*u[k] + Math.sin(theta)*v[k]);
    const n = [0,1,2].map((k) => Math.cos(phi)*radial[k] + Math.sin(phi)*normalAxis[k]);
    const p = [0,1,2].map((k) => center[k] + (majorRadius + minorRadius*Math.cos(phi))*radial[k] + minorRadius*Math.sin(phi)*normalAxis[k]);
    return { p, n };
  };
  for (let i = 0; i < majorSegments; i++) for (let j = 0; j < minorSegments; j++) {
    const a = vertex(i,j), b = vertex(i+1,j), c = vertex(i+1,j+1), d = vertex(i,j+1);
    [a,b,c,a,c,d].forEach((point) => { positions.push(...point.p); normals.push(...point.n); });
  }
}

function sceneBounds() {
  const all = scene.objects.flatMap((item) => boundsOf(item));
  const mins = [0,1,2].map((i) => Math.min(...all.map((p) => p[i])));
  const maxs = [0,1,2].map((i) => Math.max(...all.map((p) => p[i])));
  return { mins, maxs, center: mins.map((v, i) => (v + maxs[i]) / 2) };
}
function explodeOffset(item) {
  if (!scene || explode <= 0) return [0,0,0];
  const { center, mins } = sceneBounds();
  const c = centerOf(item);
  const dir = [c[0]-center[0], c[1]-center[1], Math.max(0.02, c[2]-mins[2])];
  const len = Math.hypot(...dir) || 1;
  const scale = (explode / 100) * 0.12;
  return [dir[0]/len*scale, dir[1]/len*scale, dir[2]/len*scale + (explode/100)*0.04];
}
function meshRecord(color, metal=0.35, opacity=1) {
  return { positions: [], normals: [], color, metal, opacity };
}

function stlTriangles(buffer, spec) {
  const view = new DataView(buffer);
  const binaryCount = buffer.byteLength >= 84 ? view.getUint32(80, true) : 0;
  const binary = binaryCount > 0 && 84 + binaryCount * 50 === buffer.byteLength;
  const triangles = [];
  if (binary) {
    for (let i=0, offset=84;i<binaryCount;i++,offset+=50) {
      const normal=[view.getFloat32(offset,true),view.getFloat32(offset+4,true),view.getFloat32(offset+8,true)];
      const vertices=[];
      for (let v=0;v<3;v++) {
        const base=offset+12+v*12;
        vertices.push([view.getFloat32(base,true),view.getFloat32(base+4,true),view.getFloat32(base+8,true)]);
      }
      triangles.push({normal,vertices});
    }
  } else {
    const text = new TextDecoder("utf-8").decode(buffer);
    const normals=[...text.matchAll(/facet\s+normal\s+([-+\deE.]+)\s+([-+\deE.]+)\s+([-+\deE.]+)/g)];
    const vertices=[...text.matchAll(/vertex\s+([-+\deE.]+)\s+([-+\deE.]+)\s+([-+\deE.]+)/g)];
    for (let i=0;i<normals.length && i*3+2<vertices.length;i++) {
      triangles.push({
        normal: normals[i].slice(1).map(Number),
        vertices: vertices.slice(i*3,i*3+3).map((match)=>match.slice(1).map(Number))
      });
    }
  }
  const transform=spec.transform || {}, t=(transform.translation_m || [0,0,0]).map(Number);
  const angle=Number(transform.rotation_z_rad || 0), c=Math.cos(angle), s=Math.sin(angle);
  const mesh=meshRecord(spec.color_hex || "#89969A", .78, 1);
  triangles.forEach((triangle)=>{
    const n=triangle.normal, rn=[c*n[0]-s*n[1],s*n[0]+c*n[1],n[2]];
    triangle.vertices.forEach((v)=>{
      const x=Number(v[0])*.001, y=Number(v[1])*.001, z=Number(v[2])*.001;
      mesh.positions.push(c*x-s*y+t[0],s*x+c*y+t[1],z+t[2]);
      mesh.normals.push(...rn);
    });
  });
  return mesh;
}

async function loadCadMeshes(payload) {
  const token=++cadLoadToken;
  cadMeshes=[];
  const pack=payload.cad_package;
  if (!pack || pack.geometry?.status !== "generated" || !payload.cad_base_url) {
    document.getElementById("sceneLabel").textContent="ESTIMATED MECHANICAL VIEW";
    draw(); return;
  }
  const specs=new Map((pack.parts || []).map((part)=>[part.part_id,part]));
  try {
    const meshes=await Promise.all((pack.part_artifacts || []).map(async (record)=>{
      const response=await fetch(payload.cad_base_url + record.stl.path);
      if (!response.ok) throw new Error(`mesh ${response.status}`);
      return stlTriangles(await response.arrayBuffer(),specs.get(record.part_id) || {});
    }));
    if (token !== cadLoadToken) return;
    cadMeshes=meshes.filter((mesh)=>mesh.positions.length);
    document.getElementById("sceneLabel").textContent="GENERATED CAD VIEW";
    document.getElementById("sceneAdapter").textContent=`verified kinematics · ${cadMeshes.length}-part CadQuery ${pack.geometry.backend_version || ""} STEP/STL`;
    draw();
  } catch (error) {
    if (token !== cadLoadToken) return;
    cadMeshes=[];
    document.getElementById("sceneLabel").textContent="ESTIMATED MECHANICAL VIEW";
    document.getElementById("sceneAdapter").textContent=`generated mesh unavailable · analytic fallback`;
    draw();
  }
}
function addBoxMesh(meshes, center, size, color, metal=0.35, opacity=1) {
  const mesh = meshRecord(color, metal, opacity);
  pushBox(mesh.positions, mesh.normals, center.map((value,index)=>value-size[index]*0.5), center.map((value,index)=>value+size[index]*0.5));
  meshes.push(mesh);
}
function addCylinderMesh(meshes, center, axis, radius, length, color, metal=0.35, opacity=1, segments=40) {
  const mesh = meshRecord(color, metal, opacity);
  pushCylinder(mesh.positions, mesh.normals, center, axis, radius, length, segments);
  meshes.push(mesh);
}
function addBeamMesh(meshes, center, axis, size, color, metal=0.65, opacity=1) {
  const mesh = meshRecord(color, metal, opacity);
  pushOrientedBox(mesh.positions, mesh.normals, center, axis, size);
  meshes.push(mesh);
}
function shifted(values, offset) { return values.map((value,index)=>Number(value)+offset[index]); }
function meshesForItem(item) {
  const offset = explodeOffset(item);
  const displays = Array.isArray(item.display) ? item.display : [];
  const category = String(item.category || "");
  const meshes = [];
  const [min0, max0] = boundsOf(item);
  const min = shifted(min0, offset), max = shifted(max0, offset);
  const center = min.map((value,index)=>(value+max[index])*0.5);
  const size = min.map((value,index)=>max[index]-value);

  if (category === "structural_base") {
    const bottom = min[2];
    addBoxMesh(meshes, [center[0],center[1],bottom+0.004], [size[0],size[1],0.008], "#3E4548", .82);
    const motorSize = [size[0]*0.67,size[1]*0.67,Math.min(.038,size[2]-.01)];
    addBoxMesh(meshes, [center[0],center[1],bottom+0.026], motorSize, "#59646A", .42);
    for (let fin=0;fin<4;fin++) addBoxMesh(meshes,[center[0],center[1],bottom+.014+fin*.008],[motorSize[0]*1.035,motorSize[1]*1.035,.0013],"#7A858A",.58);
    addBoxMesh(meshes, [center[0],center[1],max[2]-0.004], [size[0]*0.78,size[1]*0.78,0.008], "#343A3D", .86);
    addBoxMesh(meshes,[center[0],center[1]-motorSize[1]*.56,bottom+.022],[.018,.008,.013],"#171B1D",.2);
    const boltInset = size[0]*0.37;
    [[-1,-1],[1,-1],[-1,1],[1,1]].forEach(([sx,sy]) => addCylinderMesh(meshes,[center[0]+sx*boltInset,center[1]+sy*boltInset,bottom+0.006],[0,0,1],.003,0.006,"#AEB4B3",.95));
    return meshes;
  }

  if (category === "arm_link") {
    const primitive = displays.find((entry)=>entry.primitive === "cylinder") || {};
    const axis = (primitive.axis || [size[0],size[1],0]).map(Number);
    const length = Number(primitive.length_m || Math.hypot(axis[0],axis[1],axis[2]));
    const beamCenter = shifted(primitive.center_m || center, offset);
    const linkNumber = item.object_id.endsWith("1") ? 1 : 2;
    const color = linkNumber === 1 ? "#879AA2" : "#A7B280";
    const width = Math.max(.014, Number(primitive.radius_m || .01)*1.75);
    const height = Math.max(.011, width*.68);
    addBeamMesh(meshes, beamCenter, axis, [Math.max(.02,length-.012),width,height], color, .76);
    addBeamMesh(meshes, [beamCenter[0],beamCenter[1],beamCenter[2]+height*.48], axis, [length*.72,width*.58,.0016], linkNumber === 1 ? "#98A5A9" : "#BAC29B", .68);
    addCylinderMesh(meshes,[beamCenter[0],beamCenter[1],beamCenter[2]+height*.72],axis,.0017,length*.82,"#202427",.18,1,18);
    return meshes;
  }

  if (category === "revolute_joint") {
    const primitive = displays.find((entry)=>entry.primitive === "cylinder") || {};
    const hubCenter = shifted(primitive.center_m || center, offset);
    const axis = (primitive.axis || [0,0,1]).map(Number);
    const radius = Math.max(.009, Number(primitive.radius_m || size[0]*.5));
    const length = Math.max(.016, Number(primitive.length_m || size[2]));
    addCylinderMesh(meshes,hubCenter,axis,radius*1.05,length,"#A99968",.88,1,52);
    addCylinderMesh(meshes,[hubCenter[0],hubCenter[1],hubCenter[2]+length*.42],axis,radius*.58,.004,"#252A2D",.92,1,40);
    addCylinderMesh(meshes,[hubCenter[0],hubCenter[1],hubCenter[2]+length*.55],axis,radius*.23,.006,"#C7CBCA",.98,1,32);
    return meshes;
  }

  if (category === "end_effector") {
    const link = scene.objects.find((candidate)=>candidate.object_id === "arm_link_2");
    const linkPrimitive = link && Array.isArray(link.display) ? link.display.find((entry)=>entry.axis) : null;
    const axis = unitVector(linkPrimitive?.axis || [1,0,0]);
    const side = unitVector(cross([0,0,1],axis));
    const wrist = center;
    addCylinderMesh(meshes,wrist,axis,.009,.023,"#252A2D",.88,1,44);
    const palmCenter = wrist.map((value,index)=>value+axis[index]*.017);
    addBeamMesh(meshes,palmCenter,axis,[.028,.032,.014],"#C45A3C",.54);
    [-1,1].forEach((direction)=>{
      const jawCenter = palmCenter.map((value,index)=>value+axis[index]*.025+side[index]*direction*.011);
      addBeamMesh(meshes,jawCenter,axis,[.030,.006,.010],"#34393B",.8);
      const tipCenter = jawCenter.map((value,index)=>value+axis[index]*.014);
      addBeamMesh(meshes,tipCenter,side,[.011,.006,.010],"#191D1F",.72);
    });
    return meshes;
  }

  if (category === "design_target") {
    const targetCenter = [center[0],center[1],Math.max(center[2],.004)];
    const ring = meshRecord("#D7F24A",.25,1);
    pushTorus(ring.positions,ring.normals,targetCenter,[0,0,1],.015,.0017,52,12);
    meshes.push(ring);
    addBeamMesh(meshes,targetCenter,[1,0,0],[.038,.0012,.0012],"#D7F24A",.18);
    addBeamMesh(meshes,targetCenter,[0,1,0],[.038,.0012,.0012],"#D7F24A",.18);
    addCylinderMesh(meshes,[targetCenter[0],targetCenter[1],targetCenter[2]-.02],[0,0,1],.002,.04,"#60665B",.65);
    return meshes;
  }

  if (displays.length) {
    displays.forEach((primitive)=>{
      const primitiveCenter = shifted(primitive.center_m || center,offset);
      if (primitive.primitive === "cylinder") addCylinderMesh(meshes,primitiveCenter,primitive.axis.map(Number),Number(primitive.radius_m),Number(primitive.length_m),primitive.color_hex || item.color_hex,.55);
      else addBoxMesh(meshes,primitiveCenter,primitive.size_m.map(Number),primitive.color_hex || item.color_hex,.45);
    });
  } else addBoxMesh(meshes,center,size,item.color_hex || "#6C7374",.45);
  return meshes;
}
/* ------------------------------------------------------------------ *
 * Generated test environment
 * ------------------------------------------------------------------ */

let terrain = null;          // last payload from /api/world
let terrainMeshCache = [];   // built once per payload, not per frame
let terrainVisible = false;
let terrainToken = 0;        // discards responses from superseded requests

/* Area-weighted vertex normals.
 *
 * The server sends positions and indices only — normals are three more floats
 * per vertex and derivable, so shipping them would be sending the same surface
 * twice. Weighting each face by its own cross-product magnitude (rather than
 * normalising first) makes large triangles count for more, which is what stops
 * a decimated hillside creasing along the diagonal of every quad. */
function terrainNormals(positions, indices) {
  const normals = new Float32Array(positions.length);
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i] * 3, b = indices[i+1] * 3, c = indices[i+2] * 3;
    const e1x = positions[b] - positions[a], e1y = positions[b+1] - positions[a+1], e1z = positions[b+2] - positions[a+2];
    const e2x = positions[c] - positions[a], e2y = positions[c+1] - positions[a+1], e2z = positions[c+2] - positions[a+2];
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    for (const base of [a, b, c]) {
      normals[base] += nx; normals[base+1] += ny; normals[base+2] += nz;
    }
  }
  for (let i = 0; i < normals.length; i += 3) {
    const len = Math.hypot(normals[i], normals[i+1], normals[i+2]) || 1;
    normals[i] /= len; normals[i+1] /= len; normals[i+2] /= len;
  }
  return normals;
}

/* Expand indexed triangles into the flat arrays the renderer draws.
 *
 * The pipeline here is non-indexed (drawArrays), so this is where the index
 * buffer is paid off. Done once when a world arrives, never per frame: the
 * same expansion inside draw() would rebuild 54k floats sixty times a second
 * for geometry that has not moved. */
function buildTerrainMeshes(payload) {
  if (!payload || !payload.surfaces) return [];
  const meshes = [];
  for (const surface of payload.surfaces) {
    const positions = Float64Array.from(surface.positions);
    const indices = surface.indices;
    if (!indices.length) continue;
    const normals = terrainNormals(positions, indices);
    const flatPositions = new Array(indices.length * 3);
    const flatNormals = new Array(indices.length * 3);
    for (let i = 0; i < indices.length; i++) {
      const src = indices[i] * 3, dst = i * 3;
      flatPositions[dst] = positions[src];
      flatPositions[dst+1] = positions[src+1];
      flatPositions[dst+2] = positions[src+2];
      flatNormals[dst] = normals[src];
      flatNormals[dst+1] = normals[src+1];
      flatNormals[dst+2] = normals[src+2];
    }
    const relief = Number(payload.display?.terrain?.relief_m ?? 0.2);
    const floor = Number(payload.display?.terrain?.floor_m ?? 0);
    meshes.push({
      positions: flatPositions, normals: flatNormals,
      color: surface.colour || "#4c4a44", metal: 0.03, opacity: 1,
      terrain: 1,
      // Ice and wet tile read as pale blue-grey where they are steep; gravel
      // and concrete as warm rock. The steep colour is what the slope blend in
      // the shader mixes towards.
      steep: (surface.friction != null && surface.friction < 0.3)
        ? "#8fa8b8" : "#6d6154",
      relief, floor,
    });
  }
  // A small marker where the generator says the machine should start. Without
  // it there is no way to tell, looking at a hillside, which part of it the
  // test actually begins on.
  if (payload.spawn_m && terrainShowSpawn()) {
    const [sx, sy] = payload.spawn_m.map(Number);
    const z = Number(payload.display?.terrain?.floor_m ?? 0);
    const post = meshRecord("#D9FF43", 0.1, 1);
    pushBox(post.positions, post.normals,
            [sx - 0.03, sy - 0.03, z], [sx + 0.03, sy + 0.03, z + 0.5]);
    meshes.push(post);
  }
  return meshes;
}

function terrainShowSpawn() {
  const box = document.getElementById("terrainShowSpawn");
  return !box || box.checked;
}

function terrainMeshes() {
  return terrainVisible ? terrainMeshCache : [];
}

function environmentMeshes() {
  // The studio bench is the wrong setting for a machine standing on generated
  // ground: it would be a workbench floating inside a hillside.
  if (terrainVisible) return [];
  if (!scene) return [];
  const surface = scene.workspace_surface || {};
  const { center: sceneCenter } = sceneBounds();
  const center = (surface.center_m || sceneCenter).map(Number);
  const size = (surface.size_m || [0.7,0.55]).map(Number);
  const thickness = Number(surface.thickness_m || 0.04);
  const z = Number(surface.z_m || 0);
  const meshes = [];
  addBoxMesh(meshes,[center[0],center[1],z-thickness-.126],[2.4,2.0,.012],"#939994",.04);
  addBoxMesh(meshes,[center[0],center[1],z-thickness*.5],[size[0],size[1],thickness],"#69706C",.18);
  addBoxMesh(meshes,[center[0],center[1]-size[1]*.5,z-thickness*.55],[size[0]+.012,.012,thickness+.012],"#3B4141",.74);
  [[-1,-1],[1,-1],[-1,1],[1,1]].forEach(([sx,sy])=>{
    const x=center[0]+sx*(size[0]*.5-.035), y=center[1]+sy*(size[1]*.5-.035);
    addBoxMesh(meshes,[x,y,z-thickness-.065],[.032,.032,.13],"#404746",.72);
  });
  const gridColor = "#818984";
  for (let x=-.3;x<=.3+.001;x+=.05) addBoxMesh(meshes,[center[0]+x,center[1],z+.00045],[.00065,size[1]-.02,.0007],gridColor,.08);
  for (let y=-.25;y<=.25+.001;y+=.05) addBoxMesh(meshes,[center[0],center[1]+y,z+.00045],[size[0]-.02,.00065,.0007],gridColor,.08);
  addBoxMesh(meshes,[center[0],center[1]+.61,z+.24],[2.2,.018,.72],"#B7BBB5",.02);
  return meshes;
}
function shadowMeshes() {
  // Blob shadows are drawn on the bench plane at a fixed z. Over terrain that
  // plane is somewhere inside a hill, so the shadows would float or vanish;
  // the ground's own shading carries the contact instead.
  if (terrainVisible) return [];
  if (!scene) return [];
  const z = Number(scene.workspace_surface?.z_m || 0)+.001;
  const meshes=[];
  scene.objects.filter((item)=>item.category !== "design_target").forEach((item)=>{
    const [min,max]=boundsOf(item), offset=explodeOffset(item), pad=.008;
    const center=[(min[0]+max[0])*.5+offset[0]+.008,(min[1]+max[1])*.5+offset[1]+.011,z];
    const size=[Math.max(.018,max[0]-min[0]+pad*2),Math.max(.018,max[1]-min[1]+pad*2),.0004];
    addBoxMesh(meshes,center,size,"#292D2A",0,.24);
  });
  return meshes;
}
function eyePosition() {
  const cp = Math.cos(pitch), sp = Math.sin(pitch), cy = Math.cos(yaw), sy = Math.sin(yaw);
  return [target0[0] + distance * sy * cp, target0[1] - distance * cy * cp, target0[2] + distance * sp];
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
  gl.uniform3fv(uniforms.uLightDir, new Float32Array([-0.36, -0.46, 0.92]));
  gl.uniform3fv(uniforms.uFillDir, new Float32Array([0.58, 0.22, 0.38]));
  gl.uniform3fv(uniforms.uEye, new Float32Array(eye));
  gl.uniform1f(uniforms.uAmbient, 0.20);
  gl.uniform1f(uniforms.uMetal, mesh.metal || 0.3);
  gl.uniform1f(uniforms.uHighlight, highlight);
  gl.uniform1f(uniforms.uOpacity, mesh.opacity == null ? 1 : mesh.opacity);
  gl.uniform1f(uniforms.uTerrain, mesh.terrain ? 1 : 0);
  gl.uniform3fv(uniforms.uTerrainSteep, hexToRgb(mesh.steep || "#6d6154"));
  gl.uniform1f(uniforms.uRelief, mesh.relief == null ? 0.2 : mesh.relief);
  gl.uniform1f(uniforms.uFloor, mesh.floor == null ? 0 : mesh.floor);
  gl.drawArrays(gl.TRIANGLES, 0, mesh.positions.length / 3);
}
function draw() {
  if (!gl || !program || !scene) return;
  const width = Math.max(1, Math.floor(canvas.clientWidth * devicePixelRatio));
  const height = Math.max(1, Math.floor(canvas.clientHeight * devicePixelRatio));
  if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
  gl.viewport(0, 0, width, height);
  gl.clearColor(0.66, 0.68, 0.65, 1);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.useProgram(program);
  const eye = eyePosition();
  const aspect = Math.max(0.2, width / Math.max(1, height));
  const proj = mat4Perspective(Math.PI / 4.4, aspect, 0.02, Math.max(8, distance * 4));
  const view = mat4LookAt(eye, target0, [0,0,1]);
  const mvp = mat4Multiply(proj, view);
  const model = mat4Identity();
  const active = selected ? new Set([selected]) : new Set();
  terrainMeshes().forEach((mesh) => drawMesh(mesh, mvp, model, eye, 0));
  environmentMeshes().forEach((mesh) => drawMesh(mesh, mvp, model, eye, 0));
  shadowMeshes().forEach((mesh) => drawMesh(mesh, mvp, model, eye, 0));
  if (cadMeshes.length) cadMeshes.forEach((mesh)=>drawMesh(mesh,mvp,model,eye,0));
  scene.objects.filter((item)=>!cadMeshes.length || item.category === "design_target").forEach((item) => {
    const highlight = active.has(item.object_id) ? 1 : 0;
    meshesForItem(item).forEach((mesh) => drawMesh(mesh, mvp, model, eye, highlight));
  });
}

function goalFromForm() {
  return {
    schema_version: "1.0",
    goal_id: document.getElementById("goalId").value || "planar_arm_custom",
    kind: "planar_2dof_arm",
    seed: 43001,
    description: "Interactive Franklin PIDE physical-program specification",
    target_m: [
      Number(document.getElementById("tx").value),
      Number(document.getElementById("ty").value),
      Number(document.getElementById("tz").value)
    ],
    base_m: [0.0, 0.0, 0.05],
    joint_limit_deg: Number(document.getElementById("jlim").value),
    max_link_length_m: Number(document.getElementById("lmax").value),
    min_link_length_m: 0.05,
    max_revisions: 6,
    initial_link_lengths_m: [
      Number(document.getElementById("l1").value),
      Number(document.getElementById("l2").value)
    ]
  };
}
function fillGoal(goal) {
  document.getElementById("goalId").value = goal.goal_id || "";
  document.getElementById("tx").value = goal.target_m[0];
  document.getElementById("ty").value = goal.target_m[1];
  document.getElementById("tz").value = goal.target_m[2];
  document.getElementById("l1").value = goal.initial_link_lengths_m[0];
  document.getElementById("l2").value = goal.initial_link_lengths_m[1];
  document.getElementById("lmax").value = goal.max_link_length_m;
  document.getElementById("jlim").value = goal.joint_limit_deg;
  updateRequirements();
}
function escapeHtml(value) {
  return String(value == null ? "" : value).replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#039;"
  }[char]));
}
function formatMm(value) { return `${(Number(value) * 1000).toFixed(0)} mm`; }
function updateRequirements() {
  const x = Number(document.getElementById("tx").value || 0);
  const y = Number(document.getElementById("ty").value || 0);
  const z = Number(document.getElementById("tz").value || 0);
  const baseZ = 0.05;
  const radial = Math.hypot(x, y, z - baseZ);
  document.getElementById("reachRequirement").textContent = `≥ ${(radial * 1000).toFixed(1)} mm radial reach`;
  document.getElementById("linkRequirement").textContent = `50–${(Number(document.getElementById("lmax").value) * 1000).toFixed(0)} mm per link`;
  document.getElementById("jointRequirement").textContent = `±${Number(document.getElementById("jlim").value).toFixed(0)}° per revolute joint`;
}
function renderRevisions(session) {
  const host = document.getElementById("revisionList");
  host.innerHTML = "";
  (session.revisions || []).forEach((rev, index) => {
    const card = document.createElement("button");
    card.type = "button";
    card.className = `revision-card ${rev.passed ? "pass" : "fail"}${index === stepIndex ? " active" : ""}`;
    const p = rev.proposal.parameters;
    const strategy = rev.strategy ? rev.strategy.replaceAll("_", " ") : "initial proposal";
    card.innerHTML = `<span class="revision-index">${String(rev.revision).padStart(2,"0")}</span><span class="revision-copy"><strong>${rev.passed ? "Compiled + tested" : "Test failure"}</strong><span>L1 ${formatMm(p.l1_m)} · L2 ${formatMm(p.l2_m)}</span><em>${escapeHtml(strategy)}</em></span>`;
    card.onclick = () => {
      stepIndex = index;
      renderRevisions(session);
      renderVerify(rev.findings || []);
      renderParams(p);
      updateEvidence(rev.findings || []);
      draw();
    };
    host.appendChild(card);
  });
  document.getElementById("timelineSummary").textContent = `${(session.revisions || []).length} revisions · ${(session.status || "open").toUpperCase()}`;
}
function renderVerify(findings) {
  const host = document.getElementById("verifyPane");
  host.innerHTML = "";
  const passes = (findings || []).filter((item) => item.status === "pass").length;
  const failed = (findings || []).length - passes;
  const banner = document.getElementById("verificationBanner");
  document.getElementById("verifyCount").textContent = findings && findings.length ? `${passes}/${findings.length}` : "—";
  if (!findings || !findings.length) {
    host.innerHTML = '<p class="empty">No findings.</p>';
    banner.className = "verification-banner";
    banner.innerHTML = "<i></i><div><strong>No findings</strong><span>No deterministic report is loaded.</span></div>";
    return;
  }
  banner.className = `verification-banner ${failed ? "fail" : "pass"}`;
  banner.innerHTML = `<i></i><div><strong>${failed ? `${failed} check${failed === 1 ? "" : "s"} failed` : "All checks passed"}</strong><span>${passes} passing · ${findings.length} evaluated</span></div>`;
  findings.forEach((item) => {
    const card = document.createElement("div");
    card.className = "finding";
    const evidence = item.evidence && Object.keys(item.evidence).length
      ? `<details><summary>inspect evidence</summary><pre>${escapeHtml(JSON.stringify(item.evidence, null, 2))}</pre></details>` : "";
    card.innerHTML = `<div class="finding-title"><span class="dot ${escapeHtml(item.status)}"></span><strong>${escapeHtml(item.code)}</strong><em>${escapeHtml(item.status)}</em></div><p>${escapeHtml(item.detail || "")}</p>${evidence}`;
    host.appendChild(card);
  });
}
function renderParams(params) {
  const host = document.getElementById("paramPane");
  if (!params) { host.innerHTML = '<p class="empty">—</p>'; return; }
  host.innerHTML = `<div class="parameter-grid">
    <div class="parameter"><span>Link 1</span><strong>${Number(params.l1_m).toFixed(3)}</strong><small>m</small></div>
    <div class="parameter"><span>Link 2</span><strong>${Number(params.l2_m).toFixed(3)}</strong><small>m</small></div>
    <div class="parameter"><span>Section</span><strong>${Number(params.link_section_m).toFixed(3)}</strong><small>m</small></div>
    <div class="parameter"><span>Joint limit</span><strong>${Number(params.joint_limit_deg).toFixed(0)}</strong><small>deg</small></div>
  </div>`;
}
function formatBytes(value) {
  const bytes=Number(value || 0);
  if (!bytes) return "XML";
  if (bytes >= 1e6) return `${(bytes/1e6).toFixed(2)} MB`;
  if (bytes >= 1e3) return `${Math.round(bytes/1e3)} KB`;
  return `${bytes} B`;
}
function renderArtifactPackage(payload) {
  const host=document.getElementById("artifactPackage");
  const status=document.getElementById("artifactPackageStatus");
  const pack=payload.cad_package;
  if (!pack) {
    status.textContent="NO PACKAGE";
    host.innerHTML='<p class="empty">Generate an assembly to expose CAD and robot-model artifacts.</p>';
    return;
  }
  const parts=pack.parts || [], roles={};
  parts.forEach((part)=>{ const role=String(part.role || "other"); roles[role]=(roles[role] || 0)+1; });
  const modelStatus=pack.robot_models?.dynamics_validation?.status || "missing";
  const generated=pack.geometry?.status === "generated";
  status.textContent=generated ? "HASHED · REVIEW" : "FALLBACK";
  document.getElementById("projectStatus").textContent=generated ? "COMPILED" : "UNCOMPILED";
  document.getElementById("projectStatus").className=`tag ${generated ? "generated" : "draft"}`;
  document.getElementById("projectModelName").textContent="Bench target transformation";
  document.getElementById("projectModelDetail").textContent=generated ? `current state → target state · ${parts.length} parts` : "specification awaiting physical compilation";
  const allowed={assembly_step:"STEP",assembly_stl:"STL",urdf:"URDF",mjcf:"MJCF"};
  const links=(pack.artifacts || []).filter((item)=>allowed[item.kind]).map((item)=>{
    const href=`${payload.cad_base_url || ""}${item.path}`;
    return `<a class="artifact-link" href="${escapeHtml(href)}" target="_blank" rel="noreferrer"><span>${allowed[item.kind]}</span><small>${formatBytes(item.size_bytes)}</small></a>`;
  }).join("");
  host.innerHTML=`<div class="artifact-summary">
    <div class="artifact-metric"><span>Parts</span><strong>${parts.length}</strong></div>
    <div class="artifact-metric"><span>Actuators</span><strong>${roles.actuator || 0}</strong></div>
    <div class="artifact-metric"><span>MJCF</span><strong>${escapeHtml(modelStatus.toUpperCase())}</strong></div>
  </div><div class="artifact-links">${links}</div>`;
}
function renderRuns(runs) {
  const host = document.getElementById("runList");
  host.innerHTML = "";
  if (!runs.length) { host.innerHTML = '<p class="empty">No design runs yet.</p>'; return; }
  runs.forEach((run) => {
    const card = document.createElement("button");
    card.type = "button";
    card.className = `run-card ${run.status === "verified" ? "verified" : ""}`;
    card.innerHTML = `<i></i><div><strong>${escapeHtml(run.run_id)}</strong><span>${escapeHtml(run.goal_id || "unnamed goal")} · ${run.revision_count} revisions</span></div><em>${escapeHtml(run.status || "unknown")}</em>`;
    card.onclick = async () => {
      const payload = await api(`/api/runs/${run.run_id}`);
      applyBundle(payload);
      closeRuns();
      showToast(`Loaded ${run.run_id}`);
    };
    host.appendChild(card);
  });
}
function applyBundle(payload) {
  cadMeshes = [];
  scene = normaliseScene(payload.scene);
  trace = payload.trace || [];
  const session = payload.session || {};
  stepIndex = Math.max(0, (session.revisions || []).length - 1);
  const cam = scene.camera || {};
  target0 = (cam.target_m || sceneBounds().center).map(Number);
  target0[0] += 0.025;
  const eye = (cam.eye_m || [0.45, -0.55, 0.35]).map(Number);
  yaw = Math.atan2(eye[0] - target0[0], target0[1] - eye[1]);
  distance = Math.hypot(eye[0]-target0[0], eye[1]-target0[1], eye[2]-target0[2]);
  pitch = Math.asin(Math.max(-0.89, Math.min(0.89, (eye[2]-target0[2]) / distance)));
  renderRevisions(session);
  const latest = (session.revisions || [])[stepIndex];
  renderVerify(latest ? latest.findings : []);
  renderParams(latest ? latest.proposal.parameters : payload.final_parameters);
  renderArtifactPackage(payload);
  updateEvidence(latest ? latest.findings : []);
  renderTrace(session, payload.trace || []);
  const runId = payload.run_id || "preview";
  const proposal = latest && latest.proposal ? latest.proposal : payload.proposal || {};
  document.getElementById("runId").textContent = runId;
  document.getElementById("hashValue").textContent = proposal.proposal_sha256 ? proposal.proposal_sha256.slice(0, 16) : "not committed";
  document.getElementById("seedValue").textContent = String(proposal.seed || session.goal?.seed || 43001);
  const visualFidelity = scene.visualization?.fidelity || "estimated";
  document.getElementById("sceneAdapter").textContent = `verified kinematics · ${visualFidelity} mechanical detail`;
  document.getElementById("projectName").textContent = "Planar reach transformation";
  hud.textContent = payload.run_id
    ? `${payload.run_id} · ${session.status || "loaded"}`
    : "Uncommitted proposal preview";
  setStatus(session.status === "verified" ? "Program compiled and tested" : "Program loaded", payload.run_id || "");
  draw();
  loadCadMeshes(payload);
}
function updateEvidence(findings) {
  const host = document.getElementById("evidenceGrid");
  host.innerHTML = "";
  (findings || []).forEach((item, index) => {
    const card = document.createElement("article");
    card.className = "evidence-card";
    card.innerHTML = `<header><span>FINDING ${String(index + 1).padStart(2,"0")}</span><span>${escapeHtml(item.status).toUpperCase()}</span></header><strong>${escapeHtml(item.code)}</strong><p>${escapeHtml(item.detail || "No detail supplied")}</p>`;
    host.appendChild(card);
  });
  if (!host.children.length) host.innerHTML = '<p class="empty">No evidence is loaded for this proposal.</p>';
}
function renderTrace(session, operationTrace) {
  const host = document.getElementById("largeTrace");
  const revisions = session.revisions || [];
  const rows = revisions.map((rev) => ({
    id: `revision_${rev.revision}`, status: rev.passed ? "pass" : "fail",
    text: `${rev.passed ? "Verified" : "Rejected"} proposal at L1=${formatMm(rev.proposal.parameters.l1_m)}, L2=${formatMm(rev.proposal.parameters.l2_m)}`
  }));
  if (!rows.length) (operationTrace || []).forEach((op, index) => rows.push({ id: op.operation_id || `op_${index}`, status: op.status || "pass", text: op.description || "Recorded operation" }));
  host.innerHTML = rows.map((row) => `<div class="trace-row ${row.status === "fail" ? "fail" : ""}"><code>${escapeHtml(row.id)}</code><i></i><span>${escapeHtml(row.text)}</span></div>`).join("") || '<p class="empty">No operation trace loaded.</p>';
}
async function api(path, options) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options
  });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.message || response.statusText);
  return payload;
}
let toastTimer = null;
function showToast(message) {
  const toast = document.getElementById("toast");
  toast.textContent = message;
  toast.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove("show"), 2200);
}
function openRuns() {
  document.getElementById("runsDrawer").classList.add("open");
  document.getElementById("runsDrawer").setAttribute("aria-hidden", "false");
  document.getElementById("drawerBackdrop").hidden = false;
}
function closeRuns() {
  document.getElementById("runsDrawer").classList.remove("open");
  document.getElementById("runsDrawer").setAttribute("aria-hidden", "true");
  document.getElementById("drawerBackdrop").hidden = true;
}
function openCommands() {
  document.getElementById("commandBackdrop").hidden = false;
  const input = document.getElementById("commandInput");
  input.value = "";
  document.querySelectorAll(".command-results button").forEach((button) => { button.hidden = false; });
  setTimeout(() => input.focus(), 0);
}
function closeCommands() { document.getElementById("commandBackdrop").hidden = true; }
function switchView(name) {
  document.querySelectorAll(".view-tabs button").forEach((button) => {
    const active = button.dataset.view === name;
    button.classList.toggle("active", active);
    button.setAttribute("aria-selected", String(active));
  });
  document.getElementById("modelView").hidden = name !== "model";
  document.getElementById("evidenceView").hidden = name !== "evidence";
  document.getElementById("traceView").hidden = name !== "trace";
  if (name === "model") requestAnimationFrame(draw);
}

document.getElementById("btnPreview").onclick = async () => {
  try {
    setStatus("Previewing…");
    const payload = await api("/api/preview", { method: "POST", body: JSON.stringify({ goal: goalFromForm() }) });
    applyBundle({
      scene: payload.scene,
      trace: [{ operation_id: "preview", description: "Preview", status: payload.passed ? "pass" : "fail", objects: [] }],
      session: {
        status: payload.passed ? "verified" : "open",
        revisions: [{
          revision: 0,
          passed: payload.passed,
          findings: payload.verification.findings,
          proposal: payload.proposal
        }]
      }
    });
  } catch (error) {
    setStatus(`Preview failed: ${error.message}`);
    hud.textContent = error.message;
  }
};
document.getElementById("btnDesign").onclick = async () => {
  const designButtons = [document.getElementById("btnDesign"), document.getElementById("btnDesignSecondary")];
  try {
    designButtons.forEach((button) => { button.disabled = true; });
    setStatus("Compiling (specify → model → test → debug)…");
    hud.textContent = "Compiling physical program…";
    const payload = await api("/api/design", { method: "POST", body: JSON.stringify({ goal: goalFromForm() }) });
    applyBundle(payload);
    const runs = await api("/api/runs");
    renderRuns(runs.runs || []);
    showToast(`Compiled and tested after ${payload.revision_count || payload.session?.revisions?.length || 0} revisions`);
  } catch (error) {
    setStatus(`Design failed: ${error.message}`);
    hud.textContent = error.message;
  } finally {
    designButtons.forEach((button) => { button.disabled = false; });
  }
};
document.getElementById("btnDesignSecondary").onclick = () => document.getElementById("btnDesign").click();
document.getElementById("explode").oninput = (event) => { explode = Number(event.target.value); draw(); };

function syncZoomSlider() {
  const el = document.getElementById("zoomSlider");
  if (!el) return;
  const t = Math.log(Math.max(DIST_MIN, distance) / DIST_MIN) / Math.log(DIST_MAX / DIST_MIN);
  el.value = String(Math.round(Math.max(0, Math.min(100, t * 100))));
}
function applyZoomSlider() {
  const el = document.getElementById("zoomSlider");
  if (!el) return;
  const t = Number(el.value) / 100;
  distance = DIST_MIN * Math.pow(DIST_MAX / DIST_MIN, t);
  draw();
}
const zoomSlider = document.getElementById("zoomSlider");
if (zoomSlider) {
  zoomSlider.addEventListener("input", applyZoomSlider);
  syncZoomSlider();
}
document.getElementById("btnReset").onclick = () => {
  if (!scene) return;
  const cam = scene.camera || {};
  target0 = (cam.target_m || sceneBounds().center).map(Number);
  target0[0] += 0.025;
  const eye = (cam.eye_m || [0.45, -0.55, 0.35]).map(Number);
  yaw = Math.atan2(eye[0] - target0[0], target0[1] - eye[1]);
  distance = Math.hypot(eye[0]-target0[0], eye[1]-target0[1], eye[2]-target0[2]);
  pitch = Math.asin(Math.max(-0.89, Math.min(0.89, (eye[2]-target0[2]) / distance)));
  explode = 0;
  document.getElementById("explode").value = 0;
  syncZoomSlider();
  draw();
};
document.getElementById("btnFit").onclick = () => {
  if (!scene) return;
  const bounds = sceneBounds();
  const span = Math.max(...bounds.maxs.map((value, index) => value - bounds.mins[index]));
  target0 = bounds.center;
  distance = Math.max(.36, span * 2.45);
  syncZoomSlider();
  draw();
};
/* ------------------------------------------------------------------ *
 * Environment panel
 * ------------------------------------------------------------------ */

const terrainPanel = document.getElementById("terrainPanel");
const terrainKind = document.getElementById("terrainKind");
const terrainSeed = document.getElementById("terrainSeed");
const terrainDifficulty = document.getElementById("terrainDifficulty");
const terrainNotes = document.getElementById("terrainNotes");
const terrainStats = document.getElementById("terrainStats");
let terrainKindsLoaded = false;

function terrainStat(label, value, warn) {
  return `<dt>${label}</dt><dd class="${warn ? "warn" : ""}">${value}</dd>`;
}

function renderTerrainStats(payload) {
  const display = payload.display || {};
  const field = display.terrain;
  const timing = payload.timing_ms || {};
  const rows = [
    terrainStat("collision geoms", display.collision_geoms ?? "—"),
    terrainStat("draw calls", display.draw_groups ?? "—"),
    terrainStat("triangles", (display.triangles ?? 0).toLocaleString()),
  ];
  if (field) {
    rows.push(terrainStat("grid", `${field.nrow}×${field.ncol}`));
    rows.push(terrainStat("pitch", `${Math.round(field.sample_pitch_m * 1000)} mm`));
    rows.push(terrainStat("relief", `${field.relief_m.toFixed(2)} m`));
    rows.push(terrainStat("max slope", `${field.max_slope_deg.toFixed(0)}°`,
                          field.max_slope_deg > 40));
  }
  rows.push(terrainStat("generate", `${(timing.generate ?? 0).toFixed(1)} ms`));
  rows.push(terrainStat("mesh", `${(timing.mesh ?? 0).toFixed(1)} ms`));
  // Say it out loud when the drawn surface is not the simulated one.
  const full = display.triangles_at_full_resolution ?? display.triangles ?? 0;
  if (full > (display.triangles ?? 0)) {
    rows.push(terrainStat("drawn at", `1/${Math.round(full / Math.max(display.triangles, 1))} — physics uses the full field`, true));
  }
  terrainStats.innerHTML = rows.join("");
}

async function refreshTerrain() {
  if (!terrainVisible) return;
  const token = ++terrainToken;
  const body = {
    kind: terrainKind.value || "rough",
    seed: Number(terrainSeed.value),
    difficulty: Number(terrainDifficulty.value) / 100,
  };
  try {
    const payload = await api("/api/world", {
      method: "POST", body: JSON.stringify(body) });
    // A slider produces requests faster than the server answers them; without
    // this an earlier, slower response can land last and leave the viewport
    // showing a world the controls no longer describe.
    if (token !== terrainToken) return;
    if (!terrainVisible) return;
    terrain = payload;
    terrainMeshCache = buildTerrainMeshes(payload);
    terrainNotes.textContent = payload.notes || "";
    renderTerrainStats(payload);
    hud.textContent = `${payload.world.kind}#${payload.world.seed} — ${payload.display.detail}`;
    draw();
  } catch (error) {
    if (token === terrainToken) terrainNotes.textContent = `Generation failed: ${error.message}`;
  }
}

async function ensureTerrainKinds() {
  if (terrainKindsLoaded) return;
  const payload = await api("/api/world/kinds");
  terrainKind.innerHTML = (payload.kinds || [])
    .map((row) => `<option value="${row.kind}"${row.kind === "rough" ? " selected" : ""}>`
                  + `${row.kind}${row.heightfield ? "" : " (primitives)"}</option>`)
    .join("");
  terrainKindsLoaded = true;
}

async function setTerrainVisible(visible) {
  terrainVisible = visible;
  terrainPanel.hidden = !visible;
  document.getElementById("btnTerrain").setAttribute("aria-pressed", String(visible));
  if (visible) {
    await ensureTerrainKinds();
    await refreshTerrain();
    // Pull the camera back: terrain is metres across and the default framing
    // is set for a machine tens of centimetres across, so the first sight of a
    // world would otherwise be the inside of a hill.
    distance = Math.max(distance, 9);
    target0 = [0, 0, 0];
    syncZoomSlider();
  } else {
    terrainToken += 1;
    terrainMeshCache = [];
    terrain = null;
  }
  draw();
}

function clearTerrain() {
  // Remove the ground without requiring the panel to stay in sync with a
  // stale in-flight generate. Close (×) hides the panel; Remove clears mesh.
  terrainToken += 1;
  terrainVisible = false;
  terrainMeshCache = [];
  terrain = null;
  document.getElementById("btnTerrain").setAttribute("aria-pressed", "false");
  if (terrainNotes) terrainNotes.textContent = "Removed — back on the default plane.";
  if (terrainStats) terrainStats.innerHTML = "";
  draw();
}

document.getElementById("btnTerrain").onclick = () => setTerrainVisible(!terrainVisible);
document.getElementById("btnTerrainClose").onclick = () => setTerrainVisible(false);
const btnTerrainClear = document.getElementById("btnTerrainClear");
if (btnTerrainClear) btnTerrainClear.onclick = () => clearTerrain();
terrainKind.onchange = refreshTerrain;
terrainSeed.oninput = () => {
  document.getElementById("terrainSeedValue").textContent = terrainSeed.value;
  refreshTerrain();
};
terrainDifficulty.oninput = () => {
  document.getElementById("terrainDifficultyValue").textContent =
    (Number(terrainDifficulty.value) / 100).toFixed(2);
  refreshTerrain();
};
document.getElementById("btnTerrainReroll").onclick = () => {
  terrainSeed.value = String((Number(terrainSeed.value) + 1) % 64);
  terrainSeed.dispatchEvent(new Event("input"));
};
document.getElementById("terrainShowSpawn").onchange = () => {
  if (terrain) { terrainMeshCache = buildTerrainMeshes(terrain); draw(); }
};

document.getElementById("btnRuns").onclick = openRuns;
document.getElementById("btnCloseRuns").onclick = closeRuns;
document.getElementById("drawerBackdrop").onclick = closeRuns;
document.getElementById("btnCommand").onclick = openCommands;
document.getElementById("commandBackdrop").addEventListener("pointerdown", (event) => { if (event.target.id === "commandBackdrop") closeCommands(); });
document.querySelectorAll(".view-tabs button").forEach((button) => { button.onclick = () => switchView(button.dataset.view); });
document.querySelectorAll(".section-heading").forEach((button) => {
  button.onclick = () => {
    const open = button.getAttribute("aria-expanded") === "true";
    button.setAttribute("aria-expanded", String(!open));
    const marker = button.querySelector("b");
    if (marker && !marker.id) marker.textContent = open ? "+" : "−";
  };
});
document.querySelectorAll(".rail-item").forEach((button) => {
  button.onclick = () => {
    document.querySelectorAll(".rail-item").forEach((item) => item.classList.remove("active"));
    button.classList.add("active");
    const workspace = button.dataset.workspace;
    if (workspace === "Specify") document.querySelector(".left-panel").scrollTo({ top: 0, behavior: "smooth" });
    else if (workspace === "Model") switchView("model");
    else if (workspace === "Compile" || workspace === "Debug") switchView("trace");
    else if (workspace === "Test") switchView("evidence");
    else if (workspace === "Artifacts") {
      document.getElementById("artifactSection").scrollIntoView({behavior:"smooth",block:"start"});
    }
    const implemented=["Specify","Model","Compile","Test","Debug","Artifacts"];
    showToast(`${workspace} workspace selected${implemented.includes(workspace) ? "" : " · adapter surface planned"}`);
  };
});
document.querySelectorAll("#tx,#ty,#tz,#lmax,#jlim").forEach((input) => input.addEventListener("input", updateRequirements));
document.getElementById("btnCopyRun").onclick = async () => {
  const value = document.getElementById("runId").textContent;
  try { await navigator.clipboard.writeText(value); showToast("Run ID copied"); }
  catch (_error) { showToast(value); }
};
document.getElementById("commandInput").oninput = (event) => {
  const query = event.target.value.trim().toLowerCase();
  document.querySelectorAll(".command-results button").forEach((button) => { button.hidden = !button.textContent.toLowerCase().includes(query); });
};
document.querySelectorAll(".command-results button").forEach((button) => {
  button.onclick = () => {
    const command = button.dataset.command;
    closeCommands();
    if (command === "design") document.getElementById("btnDesign").click();
    if (command === "preview") document.getElementById("btnPreview").click();
    if (command === "runs") openRuns();
    if (command === "reset") document.getElementById("btnReset").click();
  };
});
document.addEventListener("keydown", (event) => {
  if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") { event.preventDefault(); openCommands(); }
  if (event.key === "Escape") { closeCommands(); closeRuns(); }
  if (event.key === "Enter" && !document.getElementById("commandBackdrop").hidden) {
    const first = [...document.querySelectorAll(".command-results button")].find((button) => !button.hidden);
    if (first) first.click();
  }
});
canvas.addEventListener("pointerdown", (event) => {
  dragging = true; pointerMoved = false; lastX = event.clientX; lastY = event.clientY;
  canvas.setPointerCapture(event.pointerId);
});
canvas.addEventListener("pointermove", (event) => {
  if (!dragging) return;
  const dx = event.clientX - lastX, dy = event.clientY - lastY;
  if (Math.hypot(dx, dy) > 3) pointerMoved = true;
  yaw += dx * 0.01;
  pitch = Math.max(-1.2, Math.min(1.35, pitch + dy * 0.01));
  lastX = event.clientX; lastY = event.clientY; draw();
});
canvas.addEventListener("pointerup", () => { dragging = false; });
canvas.addEventListener("wheel", (event) => {
  event.preventDefault();
  distance = Math.max(DIST_MIN, Math.min(DIST_MAX, distance + event.deltaY * 0.0015));
  syncZoomSlider();
  draw();
}, { passive: false });
new ResizeObserver(draw).observe(canvas);

(async function boot() {
  try {
    const health = await api("/api/health");
    healthPill.querySelector("span").textContent = "PIDE online";
    healthPill.className = "health ok";
    try {
      const workspace = await api("/api/workspace");
      const generated=Number(workspace.active_generated_part_count || 0);
      document.getElementById("workspaceStats").textContent = `${generated} active CAD parts · ${workspace.component_count} library components · ${workspace.run_count} runs`;
      document.getElementById("fidelityList").innerHTML = (workspace.adapters || []).map((adapter) => `<div><span>${escapeHtml(adapter.capability)}</span><b class="${adapter.status === "implemented" ? "implemented" : adapter.status === "deferred" ? "deferred" : ""}">${escapeHtml(adapter.label)}</b></div>`).join("");
    } catch (_error) {
      document.getElementById("workspaceStats").textContent = "Local workspace · state available";
    }
    const goals = await api("/api/goals");
    const select = document.getElementById("goalSelect");
    select.innerHTML = "";
    (goals.goals || []).forEach((goal) => {
      const option = document.createElement("option");
      option.value = goal.path;
      option.textContent = goal.goal_id || goal.path;
      select.appendChild(option);
    });
    select.onchange = async () => {
      const goal = await api(`/api/goals/${select.value}`);
      fillGoal(goal);
    };
    if (goals.goals && goals.goals[0]) {
      select.value = goals.goals[0].path;
      fillGoal(await api(`/api/goals/${goals.goals[0].path}`));
    }
    const runs = await api("/api/runs");
    renderRuns(runs.runs || []);
    if (runs.runs && runs.runs[0]) {
      applyBundle(await api(`/api/runs/${runs.runs[0].run_id}`));
    } else {
      await document.getElementById("btnPreview").onclick();
    }
    setStatus("Ready", health.workspace);
  } catch (error) {
    healthPill.querySelector("span").textContent = "offline";
    healthPill.className = "health bad";
    setStatus(`Studio API failed: ${error.message}`);
  }
})();
