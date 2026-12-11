import {bounds, printMesh} from "./model.mjs?v=3";

const iso = [0.69, 0.57];

export class Viewport {
  constructor(canvas) {
    this.canvas = canvas;
    this.context = canvas.getContext("2d");
    this.camera = [...iso];
    this.zoom = 1;
    this.scene = null;
    const repaint = () => this.draw();
    new ResizeObserver(repaint).observe(canvas);
    canvas.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      canvas.setPointerCapture(event.pointerId);
      this.pointer = [event.clientX, event.clientY];
    });
    canvas.addEventListener("pointermove", (event) => {
      if (!this.pointer) return;
      this.orbit((event.clientX - this.pointer[0]) * 0.009, (event.clientY - this.pointer[1]) * 0.009);
      this.pointer = [event.clientX, event.clientY];
    });
    for (const name of ["pointerup", "pointercancel", "lostpointercapture"]) {
      canvas.addEventListener(name, () => { this.pointer = null; });
    }
    canvas.addEventListener("wheel", (event) => {
      if (!event.ctrlKey && document.activeElement !== canvas) return;
      event.preventDefault();
      this.magnify(Math.exp(-event.deltaY / 500));
    }, {passive: false});
    canvas.addEventListener("keydown", (event) => {
      const arrows = {ArrowLeft: [-0.12, 0], ArrowRight: [0.12, 0], ArrowUp: [0, 0.1], ArrowDown: [0, -0.1]};
      if (Object.hasOwn(arrows, event.key)) this.orbit(...arrows[event.key]);
      else if (event.key === "+" || event.key === "=") this.magnify(1.15);
      else if (event.key === "-") this.magnify(1 / 1.15);
      else return;
      event.preventDefault();
    });
  }

  orbit(yaw, pitch) {
    this.camera[0] += yaw;
    this.camera[1] = Math.max(-1.24, Math.min(1.55, this.camera[1] + pitch));
    this.draw();
  }

  magnify(scale) {
    this.zoom = Math.max(0.38, Math.min(4, this.zoom * scale));
    this.draw();
  }

  orient(name) {
    this.camera = name === "top" ? [0, Math.PI / 2] : name === "side" ? [0, 0] : [...iso];
    this.zoom = 1;
    this.draw();
  }

  setScene(model, project, partName) {
    const item = model.parts.find((entry) => entry.name === partName);
    const v = project.values;
    this.scene = item ? {
      geometry: [{...item, triangles: printMesh(item)}],
      rotors: [], battery: null, bed: [v.bedX, v.bedY],
    } : {geometry: model.parts, rotors: model.rotors, battery: model.battery, propRadius: v.prop * 12.7};
    const limits = bounds(this.scene.geometry.flatMap(({triangles}) => triangles));
    for (const [x, y] of this.scene.rotors) {
      const r = this.scene.propRadius;
      limits.min[0] = Math.min(limits.min[0], x - r);
      limits.max[0] = Math.max(limits.max[0], x + r);
      limits.min[1] = Math.min(limits.min[1], y - r);
      limits.max[1] = Math.max(limits.max[1], y + r);
    }
    if (item) {
      limits.max[0] = Math.max(limits.max[0], v.bedX);
      limits.max[1] = Math.max(limits.max[1], v.bedY);
    }
    this.limits = limits;
    this.draw();
  }

  drawGeometry(ctx, faces, width, height) {
    const rasterWidth = Math.ceil(width);
    const rasterHeight = Math.ceil(height);
    if (!this.raster || this.raster.width !== rasterWidth || this.raster.height !== rasterHeight) {
      this.raster = document.createElement("canvas");
      this.raster.width = rasterWidth;
      this.raster.height = rasterHeight;
      this.rasterContext = this.raster.getContext("2d");
      this.rasterImage = this.rasterContext.createImageData(rasterWidth, rasterHeight);
      this.depth = new Float32Array(rasterWidth * rasterHeight);
    }
    const colors = this.rasterImage.data;
    const depth = this.depth;
    colors.fill(0);
    depth.fill(-Infinity);
    for (const [[a, b, c], rgb] of faces) {
      const xMin = Math.max(0, Math.floor(Math.min(a[0], b[0], c[0])));
      const yMin = Math.max(0, Math.floor(Math.min(a[1], b[1], c[1])));
      const xMax = Math.min(rasterWidth - 1, Math.floor(Math.max(a[0], b[0], c[0])));
      const yMax = Math.min(rasterHeight - 1, Math.floor(Math.max(a[1], b[1], c[1])));
      const ux = b[0] - a[0], uy = b[1] - a[1];
      const vx = c[0] - a[0], vy = c[1] - a[1];
      const denominator = ux * vy - uy * vx;
      if (Math.abs(denominator) < 1e-8) continue;
      const zb = b[2] - a[2], zc = c[2] - a[2];
      for (let y = yMin; y <= yMax; y++) {
        const dy = y + 0.5 - a[1];
        for (let x = xMin; x <= xMax; x++) {
          const dx = x + 0.5 - a[0];
          const beta = (dx * vy - dy * vx) / denominator;
          const gamma = (ux * dy - uy * dx) / denominator;
          if (beta < -1e-7 || gamma < -1e-7 || beta + gamma > 1.0000001) continue;
          const z = a[2] + beta * zb + gamma * zc;
          const pixel = y * rasterWidth + x;
          if (z <= depth[pixel]) continue;
          depth[pixel] = z;
          const offset = pixel * 4;
          colors[offset] = rgb[0];
          colors[offset + 1] = rgb[1];
          colors[offset + 2] = rgb[2];
          colors[offset + 3] = 255;
        }
      }
    }
    this.rasterContext.putImageData(this.rasterImage, 0, 0);
    ctx.drawImage(this.raster, 0, 0);
  }

  draw() {
    if (!this.scene) return;
    const {canvas, context: ctx, scene, limits} = this;
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width || !height) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const px = Math.round(width * dpr), py = Math.round(height * dpr);
    if (canvas.width !== px || canvas.height !== py) {
      canvas.width = px;
      canvas.height = py;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const [yaw, pitch] = this.camera;
    const [cy, sy, cp, sp] = [Math.cos(yaw), Math.sin(yaw), Math.cos(pitch), Math.sin(pitch)];
    const center = limits.min.map((value, i) => (value + limits.max[i]) / 2);
    const size = limits.min.map((value, i) => limits.max[i] - value);
    const scale = Math.min(width * 0.79, height * 1.08) / Math.max(size[0], size[1], size[2]) * this.zoom;
    const project = ([x, y, z]) => {
      const u = x - center[0], v = y - center[1], w = z - center[2];
      const away = sy * u + cy * v;
      return [width / 2 + (cy * u - sy * v) * scale, height * 0.49 + (sp * away - cp * w) * scale,
        cp * away + sp * w];
    };
    const path = (points, close) => {
      ctx.beginPath();
      const [first, ...rest] = points;
      ctx.moveTo(first[0], first[1]);
      for (const [x, y] of rest) ctx.lineTo(x, y);
      if (close) ctx.closePath();
    };
    const line = (a, b) => { path([project(a), project(b)]); ctx.stroke(); };
    const zGrid = scene.bed ? 0 : limits.min[2] - 24;
    const step = Math.max(10, Math.round(Math.max(size[0], size[1]) / 180) * 10);
    const [x0, y0] = scene.bed ? [0, 0] : limits.min.slice(0, 2).map((v) => Math.floor(v / step - 3) * step);
    const [x1, y1] = scene.bed || limits.max.slice(0, 2).map((v) => Math.ceil(v / step + 3) * step);
    ctx.lineWidth = 1;
    ctx.strokeStyle = "#34353a";
    for (let x = x0; x <= x1; x += step) line([x, y0, zGrid], [x, y1, zGrid]);
    for (let y = y0; y <= y1; y += step) line([x0, y, zGrid], [x1, y, zGrid]);
    ctx.strokeStyle = scene.bed ? "#a2a7ad" : "#5e4944";
    path([[x0, y0, zGrid], [x1, y0, zGrid], [x1, y1, zGrid], [x0, y1, zGrid]].map(project), true);
    ctx.stroke();
    const faces = [];
    for (const {triangles, color} of scene.geometry) {
      for (const vertices of triangles) {
        const screen = vertices.map(project);
        const [a, b, c] = vertices;
        const u = b.map((v, i) => v - a[i]), v = c.map((v, i) => v - a[i]);
        const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        const length = Math.hypot(...n);
        const light = length ? (n[0] * -0.32 - n[1] * 0.43 + n[2] * 0.84) / length : 0;
        const illumination = 0.67 + 0.33 * light;
        const rgb = [1, 3, 5].map((i) => Math.round(parseInt(color.slice(i, i + 2), 16) * illumination));
        faces.push([screen, rgb]);
      }
    }
    this.drawGeometry(ctx, faces, width, height);
    ctx.lineWidth = 1.25;
    for (const [x, y, z] of scene.rotors) {
      const points = Array.from({length: 48}, (_, i) => {
        const theta = i * 2 * Math.PI / 48;
        return project([x + Math.cos(theta) * scene.propRadius, y + Math.sin(theta) * scene.propRadius, z]);
      });
      path(points, true);
      ctx.fillStyle = "#8abdb02a";
      ctx.strokeStyle = "#a4cdbb";
      ctx.fill();
      ctx.stroke();
      ctx.strokeStyle = "#81a99c";
      line([x - scene.propRadius * 0.84, y, z], [x + scene.propRadius * 0.84, y, z]);
    }
    if (scene.battery) {
      const p = project(scene.battery);
      ctx.strokeStyle = "#86ddd0";
      ctx.beginPath();
      ctx.arc(p[0], p[1], 4, 0, Math.PI * 2);
      ctx.stroke();
      ctx.font = "11px system-ui";
      ctx.fillStyle = "#aae5d6";
      ctx.fillText("Battery station", p[0] + 9, p[1] + 3);
    }
    ctx.font = "11px system-ui";
    ctx.fillStyle = "#a5a5ab";
    ctx.fillText(`Grid ${step} mm`, 15, height - 16);
  }
}
