// The 3D store: shelves, products with their pictures, and the walker.
// World: metres, z up; the floor is at z = 0.
import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";

const DEPTH = 0.4; // of a shelf and
const PRODUCT_DEPTH = 0.1; // of a product: neither is measured
export const CELL = [48, 72]; // px, a product's picture
const ATLAS = [1008, 2016]; // all of them
const CELLS = (ATLAS[0] / CELL[0]) * (ATLAS[1] / CELL[1]);
const BLUE = "#2f7bff";
const V3 = (x, y, z) => new THREE.Vector3(x, y, z);

export class StoreView {
  constructor(canvas) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(2, devicePixelRatio));
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color("#d9dadc");
    this.world = new THREE.Group();
    this.world.rotation.x = -Math.PI / 2; // three.js has y up
    this.scene.add(this.world);
    this.scene.add(new THREE.HemisphereLight("#ffffff", "#b9bdc5", 2.4));
    const sun = new THREE.DirectionalLight("#ffffff", 1.4);
    sun.position.set(-3, 8, 4);
    this.scene.add(sun);
    this.camera = new THREE.PerspectiveCamera(32, 1, 0.1, 200);
    this.camera.position.set(0, 5, 6);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enablePan = true;
    this.controls.maxPolarAngle = 1.5;
    this.follow = true;
    this.controls.addEventListener("start", () => {
      this.follow = false;
      this.onManual?.();
    });

    // A tap, not a turn of the view.
    let down = null;
    canvas.addEventListener("pointerdown", (e) => (down = [e.clientX, e.clientY, e.timeStamp]));
    canvas.addEventListener("pointerup", (e) => {
      if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 8 || e.timeStamp - down[2] > 500) return;
      const r = canvas.getBoundingClientRect(), ray = new THREE.Raycaster();
      ray.setFromCamera(new THREE.Vector2((2 * (e.clientX - r.left)) / r.width - 1, 1 - (2 * (e.clientY - r.top)) / r.height), this.camera);
      const hit = ray.intersectObjects(this.shelves.children)[0];
      if (hit) this.onTap?.(this.faces.indexOf(hit.object.parent.userData.face));
    });

    const lambert = (color, extra) => new THREE.MeshLambertMaterial({ color, ...extra });
    this.materials = {
      shelf: lambert("#fbfbf9"),
      ghost: new THREE.MeshBasicMaterial({ color: "#ffffff", transparent: true, opacity: 0.25, depthWrite: false }),
      person: lambert("#9a9ca0"),
      phone: lambert("#1c1d20"),
      ray: new THREE.LineBasicMaterial({ color: BLUE, transparent: true, opacity: 0.8 }),
      trail: new THREE.LineDashedMaterial({ color: "#6d7078", dashSize: 0.16, gapSize: 0.12 }),
    };
    this.unit = new THREE.BoxGeometry(1, 1, 1);
    const grid = new THREE.GridHelper(40, 40, "#c6c8cc", "#cfd1d4");
    grid.rotation.x = Math.PI / 2;
    this.world.add(grid);

    this.pictures = document.createElement("canvas");
    [this.pictures.width, this.pictures.height] = ATLAS;
    this.paint = this.pictures.getContext("2d", { willReadFrequently: true });
    this.texture = new THREE.CanvasTexture(this.pictures);
    this.texture.colorSpace = THREE.SRGBColorSpace;
    this.texture.generateMipmaps = false;
    this.texture.minFilter = THREE.LinearFilter;
    this.fronts = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({ map: this.texture }));
    this.fronts.frustumCulled = false;
    this.bodies = new THREE.InstancedMesh(this.unit, lambert("#ffffff"), CELLS);
    this.bodies.frustumCulled = false;
    this.shelves = new THREE.Group();
    this.rays = new THREE.LineSegments(new THREE.BufferGeometry(), this.materials.ray);
    this.rays.frustumCulled = false;
    this.trail = new THREE.Line(new THREE.BufferGeometry(), this.materials.trail);
    this.trail.frustumCulled = false;
    this.walker = new THREE.Group();
    this.world.add(this.fronts, this.bodies, this.shelves, this.rays, this.trail, this.walker);
    this.reset();
  }

  reset() {
    this.products = [];
    this.faces = [];
    this.path = [];
    this.walked = 0;
    this.free = Array.from({ length: CELLS }, (_, i) => CELLS - 1 - i);
    this.paint.fillStyle = "#b9b4a8";
    this.paint.fillRect(0, 0, ...ATLAS);
    this.texture.needsUpdate = true;
    this.azimuth = this.goal = null;
    this.heading = 0;
    this.shelves.clear();
    this.walker.visible = false;
    this.bodies.count = 0;
    this.trail.geometry.setFromPoints([]);
    this.rays.geometry.setFromPoints([]);
    this.fronts.geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(0), 3));
    this.fronts.geometry.setIndex([]);
  }

  /** `faces`: { origin: [x, y], along: [x, y], u: [min, max], top }.
   * `products`: { face, at: [x, y, z] (middle of its foot), along, w, h,
   * picture(context, x, y, w, h): draws it and returns its size in pixels, or
   * 0 if there is none }. A product near an earlier one is the same one. */
  setMap(faces, products) {
    const left = new Set(this.products);
    const near = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    this.products = products.map((p) => {
      let old = null, best = 0.5 * Math.min(p.w, p.h);
      for (const o of left) {
        const d = near(o.at, p.at);
        if (d < best) [old, best] = [o, d];
      }
      left.delete(old);
      const item = { ...p, cell: old?.cell ?? null, pixels: old?.pixels ?? 0, color: old?.color, born: old?.born ?? performance.now() };
      item.cell ??= this.free.pop() ?? null;
      return item;
    });
    for (const o of left) if (o.cell !== null) this.free.push(o.cell);
    let painted = false;
    for (const p of this.products) {
      if (p.cell === null) continue;
      const [x, y] = this.cellAt(p.cell);
      if (!p.pixels) {
        this.paint.fillStyle = "#b9b4a8";
        this.paint.fillRect(x, y, ...CELL);
        painted = true;
      }
      const pixels = p.picture(this.paint, x, y, CELL[0], CELL[1], p.pixels);
      if (pixels) {
        p.pixels = pixels;
        p.color = null;
        painted = true;
      }
    }
    if (painted) this.texture.needsUpdate = true;
    this.faces = faces;
    this.drawShelves();
    this.drawProducts();
  }

  cellAt(cell) {
    const columns = ATLAS[0] / CELL[0];
    return [(cell % columns) * CELL[0], Math.floor(cell / columns) * CELL[1]];
  }

  drawShelves() {
    this.shelves.clear();
    for (const f of this.faces) {
      const g = new THREE.Group();
      g.position.set(f.origin[0], f.origin[1], 0);
      g.rotation.z = Math.atan2(f.along[1], f.along[0]); // x along the face, y into the shelf
      const [u0, u1] = f.u, w = u1 - u0, middle = (u0 + u1) / 2, t = 0.025;
      const part = (sx, sy, sz, x, y, z) => {
        const m = new THREE.Mesh(this.unit, this.materials.shelf);
        m.scale.set(sx, sy, sz);
        m.position.set(x, y, z);
        g.add(m);
      };
      part(w, t, f.top, middle, DEPTH, f.top / 2);
      part(t, DEPTH, f.top, u0, DEPTH / 2, f.top / 2);
      part(t, DEPTH, f.top, u1, DEPTH / 2, f.top / 2);
      part(w, DEPTH, t, middle, DEPTH / 2, f.top);
      part(w, DEPTH, 0.08, middle, DEPTH / 2, 0.04);
      for (const z of f.boards) part(w, DEPTH, t, middle, DEPTH / 2, z - t / 2);
      g.userData.face = f;
      this.shelves.add(g);
    }
  }

  /** Puts every shelf's number over it. */
  number() {
    this.shelves.children.forEach((g, k) => {
      const c = document.createElement("canvas"), f = g.userData.face;
      c.width = c.height = 96;
      const p = c.getContext("2d");
      p.fillStyle = BLUE;
      p.beginPath();
      p.arc(48, 48, 46, 0, 7);
      p.fill();
      p.fillStyle = "#fff";
      p.font = "600 60px system-ui, sans-serif";
      p.textAlign = "center";
      p.textBaseline = "middle";
      p.fillText(k + 1, 48, 52);
      const map = new THREE.CanvasTexture(c);
      map.colorSpace = THREE.SRGBColorSpace;
      const label = new THREE.Sprite(new THREE.SpriteMaterial({ map, depthTest: false }));
      label.position.set((f.u[0] + f.u[1]) / 2, DEPTH / 2, f.top + 0.4);
      label.scale.set(0.6, 0.6, 1);
      label.renderOrder = 1;
      g.add(label);
    });
  }

  drawProducts() {
    const items = this.products.filter((p) => p.cell !== null);
    const position = new Float32Array(12 * items.length), uv = new Float32Array(8 * items.length), index = [];
    const matrix = new THREE.Matrix4(), turn = new THREE.Quaternion(), up = new THREE.Vector3(0, 0, 1);
    this.bodies.count = Math.min(items.length, CELLS);
    items.forEach((p, i) => {
      const [ax, ay] = p.along, [x, y, z] = p.at;
      const corner = [[-1, 0], [1, 0], [1, 1], [-1, 1]];
      const [cx, cy] = this.cellAt(p.cell);
      corner.forEach(([side, high], k) => {
        // A hair in front of the body, on the aisle's side.
        position.set([x + (ax * side * p.w) / 2 + ay * 0.004, y + (ay * side * p.w) / 2 - ax * 0.004, z + high * p.h], 12 * i + 3 * k);
        uv.set([(cx + 0.5 + (side > 0 ? CELL[0] - 1 : 0)) / ATLAS[0], 1 - (cy + 0.5 + (high ? 0 : CELL[1] - 1)) / ATLAS[1]], 8 * i + 2 * k);
      });
      index.push(4 * i, 4 * i + 1, 4 * i + 2, 4 * i, 4 * i + 2, 4 * i + 3);
      if (!p.color) {
        const [r, g, b] = this.paint.getImageData(cx + CELL[0] / 2, cy + CELL[1] / 2, 1, 1).data;
        p.color = new THREE.Color().setRGB((0.75 * r) / 255, (0.75 * g) / 255, (0.75 * b) / 255, THREE.SRGBColorSpace);
      }
      turn.setFromAxisAngle(up, Math.atan2(ay, ax));
      matrix.compose(new THREE.Vector3(x - (ay * PRODUCT_DEPTH) / 2, y + (ax * PRODUCT_DEPTH) / 2, z + p.h / 2), turn, new THREE.Vector3(p.w, PRODUCT_DEPTH, p.h));
      this.bodies.setMatrixAt(i, matrix);
      this.bodies.setColorAt(i, p.color);
    });
    this.bodies.instanceMatrix.needsUpdate = true;
    if (this.bodies.instanceColor) this.bodies.instanceColor.needsUpdate = true;
    const g = this.fronts.geometry;
    g.dispose();
    g.setAttribute("position", new THREE.BufferAttribute(position, 3));
    g.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
    g.setIndex(index);
  }

  /** The phone at `p`, looking along `forward`, with rays to `seen` points. */
  setPhone(p, forward, seen) {
    const flat = Math.hypot(forward[0], forward[1]);
    if (flat > 0.2) this.heading = Math.atan2(forward[1], forward[0]);
    const c = Math.cos(this.heading), s = Math.sin(this.heading);
    const feet = [p[0] - 0.38 * c, p[1] - 0.38 * s];
    const last = this.path.at(-1);
    if (!last || Math.hypot(feet[0] - last.x, feet[1] - last.y) > 0.06) {
      if (last) this.walked += Math.hypot(feet[0] - last.x, feet[1] - last.y);
      this.path.push(new THREE.Vector3(feet[0], feet[1], 0.012));
      this.trail.geometry.dispose();
      this.trail.geometry = new THREE.BufferGeometry().setFromPoints(this.path);
      this.trail.computeLineDistances();
      this.drawWalker(p[2], -Math.asin(Math.max(-1, Math.min(1, forward[2]))));
    }
    this.walker.position.set(feet[0], feet[1], 0);
    this.walker.rotation.z = this.heading;
    this.walker.visible = true;
    this.rays.geometry.dispose();
    this.rays.geometry = new THREE.BufferGeometry().setFromPoints(seen.flatMap((q) => [new THREE.Vector3(...p), new THREE.Vector3(...q)]));
  }

  drawWalker(height, pitch) {
    const { person, phone } = this.materials;
    for (const m of this.walker.children) m.geometry.dispose();
    this.walker.clear();
    const V = (x, y, z) => new THREE.Vector3(x, y, z), up = V(0, 1, 0);
    const limb = (a, b, r) => {
      const d = b.clone().sub(a);
      const m = new THREE.Mesh(new THREE.CapsuleGeometry(r, d.length(), 4, 10), person);
      m.position.copy(a).addScaledVector(d, 0.5);
      m.quaternion.setFromUnitVectors(up, d.normalize());
      this.walker.add(m);
    };
    const phase = (this.walked / 0.68) * Math.PI, s = Math.sin(phase);
    for (const k of [1, -1]) {
      const lift = Math.max(0, Math.cos(phase) * k) * 0.08, side = 0.09 * k;
      const foot = V(0.25 * s * k, side, 0.07 + lift), knee = V(0.125 * s * k + 0.05 + lift, side, 0.49 + lift / 2);
      limb(V(0, side, 0.88), knee, 0.075);
      limb(knee, foot, 0.055);
      limb(foot, foot.clone().add(V(0.13, 0, -0.02)), 0.045);
    }
    limb(V(0, 0, 0.95), V(0, 0, 1.32), 0.15);
    limb(V(0, -0.14, 1.38), V(0, 0.14, 1.38), 0.075);
    const head = new THREE.Mesh(new THREE.SphereGeometry(0.13, 20, 14), person);
    head.position.set(0.02, 0, 1.64);
    const slab = new THREE.Mesh(new THREE.BoxGeometry(0.012, 0.075, 0.155), phone);
    slab.position.set(0.38, 0, height);
    slab.rotation.y = pitch;
    this.walker.add(head, slab);
    limb(V(0.02, -0.2, 1.37), V(0.14, -0.25, 1.13), 0.045);
    limb(V(0.14, -0.25, 1.13), slab.position.clone(), 0.036);
    limb(V(0.02, 0.2, 1.37), V(0.05, 0.25, 1.1), 0.045);
    limb(V(0.05, 0.25, 1.1), V(0.08 - 0.12 * s, 0.23, 0.86), 0.036);
  }

  /** From behind the walker, wide enough for the map; turned by `orbit`. */
  followCamera(dt, orbit) {
    const at = this.path.at(-1);
    if (!at) return;
    const points = [];
    for (const [dx, dy] of [[-1.4, -1.4], [-1.4, 1.4], [1.4, -1.4], [1.4, 1.4]]) points.push(V3(at.x + dx, at.y + dy, 0));
    points.push(V3(at.x, at.y, 1.8));
    for (const f of this.faces) {
      for (const u of f.u) for (const z of [0, f.top]) points.push(V3(f.origin[0] + f.along[0] * u, f.origin[1] + f.along[1] * u, z));
    }
    const wanted = this.heading + Math.PI + 0.45;
    const blend = 1 - Math.exp(-dt / 1.3);
    this.azimuth ??= wanted;
    if (orbit) this.azimuth += orbit * dt;
    else this.azimuth += blend * Math.atan2(Math.sin(wanted - this.azimuth), Math.cos(wanted - this.azimuth));
    const box = new THREE.Box3().setFromPoints(points), target = box.getCenter(new THREE.Vector3());
    const e = 0.75, a = this.azimuth;
    const back = V3(Math.cos(e) * Math.cos(a), Math.cos(e) * Math.sin(a), Math.sin(e));
    const side = V3(-Math.sin(a), Math.cos(a), 0), up = back.clone().cross(side);
    const tan = Math.tan((this.camera.fov * Math.PI) / 360) * 0.88;
    let distance = 3;
    for (const p of points) {
      const d = p.sub(target);
      distance = Math.max(distance, Math.abs(d.dot(side)) / (tan * this.camera.aspect) + d.dot(back), Math.abs(d.dot(up)) / tan + d.dot(back));
    }
    this.goal ??= { target: target.clone(), distance };
    const g = this.goal;
    g.target.lerp(target, blend);
    g.distance += blend * (distance - g.distance);
    const eye = g.target.clone().addScaledVector(back, g.distance);
    this.controls.target.set(g.target.x, g.target.z, -g.target.y);
    this.camera.position.set(eye.x, eye.z, -eye.y);
  }

  render(dt, orbit = 0) {
    const canvas = this.renderer.domElement, w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    if (this.size !== `${w}x${h}`) {
      this.size = `${w}x${h}`;
      this.renderer.setSize(w, h, false);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
    }
    if (this.follow) this.followCamera(dt, orbit);
    this.controls.update();
    // A shelf seen from behind lets what is beyond it show through.
    const eye = V3(this.camera.position.x, -this.camera.position.z, this.camera.position.y);
    for (const g of this.shelves.children) {
      const { origin, along } = g.userData.face;
      const front = (eye.x - origin[0]) * along[1] - (eye.y - origin[1]) * along[0] > 0;
      for (const m of g.children) if (m.isMesh) m.material = front ? this.materials.shelf : this.materials.ghost;
    }
    this.renderer.render(this.scene, this.camera);
  }
}
