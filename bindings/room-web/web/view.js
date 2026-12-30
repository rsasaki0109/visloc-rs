// The room in 3D: things as their pictures, furniture as see-through boxes,
// and the way that was walked. World: metres, z up; the floor is at z = 0.
import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";

const V3 = (x, y, z) => new THREE.Vector3(x, y, z);

/** The height of a table's top: where the things on it stand. */
function tableTop(table, things) {
  const feet = things
    .filter((o) => !o.furniture && Math.hypot(o.at[0] - table.at[0], o.at[1] - table.at[1]) < Math.max(0.4, 0.5 * table.w))
    .map((o) => o.at[2] - o.h / 2)
    .filter((z) => z > 0.25 && z < 1.3)
    .sort((a, b) => a - b);
  return feet.length ? feet[feet.length >> 1] : Math.min(1.1, Math.max(0.35, table.at[2] + 0.1));
}

export class RoomView {
  constructor(canvas) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(2, devicePixelRatio));
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color("#e4e5e2");
    this.world = new THREE.Group();
    this.world.rotation.x = -Math.PI / 2; // three.js has y up
    this.scene.add(this.world, new THREE.HemisphereLight("#ffffff", "#b9bdc5", 2.6));
    this.camera = new THREE.PerspectiveCamera(32, 1, 0.1, 200);
    this.camera.position.set(0, 5, 6);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.maxPolarAngle = 1.5;
    this.follow = true;
    this.controls.addEventListener("start", () => {
      this.follow = false;
      this.onManual?.();
    });
    let down = null; // a tap, not a turn of the view
    canvas.addEventListener("pointerdown", (e) => (down = [e.clientX, e.clientY, e.timeStamp]));
    canvas.addEventListener("pointerup", (e) => {
      if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 8 || e.timeStamp - down[2] > 500) return;
      const r = canvas.getBoundingClientRect(), ray = new THREE.Raycaster();
      ray.setFromCamera(new THREE.Vector2((2 * (e.clientX - r.left)) / r.width - 1, 1 - (2 * (e.clientY - r.top)) / r.height), this.camera);
      const hits = ray.intersectObjects(this.items.children).filter((h) => h.object.userData.thing);
      const hit = hits.find((h) => !h.object.userData.thing.furniture) ?? hits[0];
      this.onTap?.(hit?.object.userData.thing ?? null);
    });
    const grid = new THREE.GridHelper(20, 40, "#cfd1cc", "#d7d9d4");
    grid.rotation.x = Math.PI / 2;
    this.unit = new THREE.BoxGeometry(1, 1, 1);
    this.edges = new THREE.EdgesGeometry(this.unit);
    this.items = new THREE.Group();
    this.trail = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: "#1f66e5", transparent: true, opacity: 0.55 }));
    this.trail.frustumCulled = false;
    this.phone = new THREE.Mesh(new THREE.ConeGeometry(0.09, 0.24, 4), new THREE.MeshLambertMaterial({ color: "#1f66e5" }));
    this.world.add(grid, this.items, this.trail, this.phone);
    this.textures = new Map(); // canvas or text -> texture
    this.reset();
  }

  reset() {
    this.things = [];
    this.path = [];
    this.shown = null;
    this.phone.visible = false;
    this.trail.geometry.setFromPoints([]);
    this.azimuth = -0.6;
    this.goal = null;
    this.draw();
  }

  texture(key, make) {
    let kept = this.textures.get(key);
    if (!kept) {
      kept = new THREE.CanvasTexture(make());
      kept.colorSpace = THREE.SRGBColorSpace;
      kept.generateMipmaps = false;
      kept.minFilter = THREE.LinearFilter;
      this.textures.set(key, kept);
    }
    kept.used = this.round;
    return kept;
  }

  /** `things`: { at: [x, y, z] (the middle), w, h, yaw (of its width),
   * furniture, table, color, label, picture: a canvas or null, kind }. */
  setThings(things) {
    this.things = things;
    this.draw();
  }

  /** Brings out the things `test` is true for; null: all are alike. */
  show(test) {
    this.shown = test;
    this.draw();
  }

  draw() {
    this.round = (this.round ?? 0) + 1;
    for (const m of this.items.children) m.material.dispose();
    this.items.clear();
    for (const o of this.things) {
      const picked = this.shown?.(o) ?? false, dim = this.shown && !picked;
      const add = (m) => {
        m.userData.thing = o;
        this.items.add(m);
        return m;
      };
      if (o.furniture) {
        const top = o.table ? tableTop(o, this.things) : o.at[2] + o.h / 2;
        const bottom = o.table ? top - 0.04 : Math.max(0, o.at[2] - o.h / 2);
        const size = [o.w, Math.min(o.w, o.table ? 0.75 : 0.5), Math.max(0.03, top - bottom)];
        const solid = add(new THREE.Mesh(this.unit, new THREE.MeshLambertMaterial({ color: o.color, transparent: true, opacity: dim ? 0.08 : picked ? 0.6 : o.table ? 0.5 : 0.25, depthWrite: false })));
        const lines = new THREE.LineSegments(this.edges, new THREE.LineBasicMaterial({ color: o.color, transparent: true, opacity: dim ? 0.25 : 1 }));
        this.items.add(lines);
        for (const m of [solid, lines]) {
          m.position.set(o.at[0], o.at[1], (top + bottom) / 2);
          m.rotation.z = o.yaw;
          m.scale.set(...size);
        }
        if (!dim) this.label(o, top + 0.1, picked);
        continue;
      }
      // The picture, facing whoever looks, in a frame of its kind's colour.
      const material = o.picture
        ? new THREE.SpriteMaterial({ map: this.texture(o.picture, () => o.picture), transparent: true, opacity: dim ? 0.2 : 1 })
        : new THREE.SpriteMaterial({ color: o.color, transparent: true, opacity: dim ? 0.2 : 0.9 });
      const grow = Math.max(1, 0.1 / Math.max(o.w, o.h)) * (picked ? 1.5 : 1);
      const back = new THREE.Sprite(new THREE.SpriteMaterial({ color: o.color, transparent: true, opacity: dim ? 0.2 : 1 }));
      const front = add(new THREE.Sprite(material));
      back.scale.set(o.w * grow + 0.025, o.h * grow + 0.025, 1);
      front.scale.set(o.w * grow, o.h * grow, 1);
      for (const m of [back, front]) m.position.set(...o.at);
      back.renderOrder = picked ? 3 : 1;
      front.renderOrder = picked ? 4 : 2;
      if (picked) for (const m of [back, front]) m.material.depthTest = false;
      this.items.add(back);
      if (picked) this.label(o, o.at[2] + (o.h * grow) / 2 + 0.08, true);
    }
    for (const [key, t] of this.textures) {
      if (t.used === this.round) continue;
      t.dispose();
      this.textures.delete(key);
    }
  }

  label(o, z, picked) {
    const map = this.texture(o.label, () => {
      const c = document.createElement("canvas"), p = c.getContext("2d"), font = "600 40px system-ui, sans-serif";
      p.font = font;
      [c.width, c.height] = [Math.ceil(p.measureText(o.label).width) + 32, 60];
      p.fillStyle = "rgba(32, 34, 38, 0.82)";
      p.beginPath();
      p.roundRect(0, 0, c.width, c.height, 14);
      p.fill();
      p.font = font;
      p.fillStyle = "#fff";
      p.textBaseline = "middle";
      p.fillText(o.label, 16, 32);
      return c;
    });
    const s = new THREE.Sprite(new THREE.SpriteMaterial({ map, depthTest: false, sizeAttenuation: false }));
    const high = picked ? 0.028 : 0.02;
    s.scale.set((high * map.image.width) / map.image.height, high, 1);
    s.position.set(o.at[0], o.at[1], z);
    s.center.set(0.5, 0);
    s.renderOrder = 5;
    s.userData.label = high * (map.image.width / map.image.height);
    this.items.add(s);
  }

  /** Leaves out labels that would lie on others. */
  sortLabels() {
    const taken = [], high = 0.03 / Math.tan((this.camera.fov * Math.PI) / 360) / 2;
    for (const s of this.items.children.filter((m) => m.userData.label)) {
      const p = s.getWorldPosition(new THREE.Vector3()).project(this.camera);
      const wide = (s.userData.label / Math.tan((this.camera.fov * Math.PI) / 360) / 2) / this.camera.aspect;
      s.visible = p.z < 1 && !taken.some((q) => Math.abs(q.x - p.x) < wide + q.wide && Math.abs(q.y - p.y) < 2 * high);
      if (s.visible) taken.push({ x: p.x, y: p.y, wide });
    }
  }

  /** The phone at `p`, looking along `forward`. */
  setPhone(p, forward) {
    const last = this.path.at(-1);
    if (!last || Math.hypot(p[0] - last.x, p[1] - last.y, p[2] - last.z) > 0.05) {
      this.path.push(V3(...p));
      this.trail.geometry.dispose();
      this.trail.geometry = new THREE.BufferGeometry().setFromPoints(this.path);
    }
    this.phone.position.set(...p);
    this.phone.quaternion.setFromUnitVectors(V3(0, -1, 0), V3(...forward).normalize());
    this.phone.visible = true;
  }

  hidePhone() {
    this.phone.visible = false;
  }

  /** From above, wide enough for what is shown. */
  followCamera(dt, orbit) {
    const wanted = this.shown ? this.things.filter(this.shown) : this.things;
    const points = wanted.map((o) => V3(...o.at));
    const at = this.path.at(-1);
    if (at && (!points.length || !orbit)) points.push(at.clone());
    if (!points.length) return;
    this.azimuth += orbit * dt;
    const target = new THREE.Box3().setFromPoints(points).getCenter(new THREE.Vector3());
    const e = 0.72, a = this.azimuth, back = V3(Math.cos(e) * Math.cos(a), Math.cos(e) * Math.sin(a), Math.sin(e));
    const side = V3(-Math.sin(a), Math.cos(a), 0), up = back.clone().cross(side), tan = Math.tan((this.camera.fov * Math.PI) / 360) * 0.86;
    let distance = 2.2;
    for (const p of points) {
      const d = p.clone().sub(target), toward = d.dot(back);
      distance = Math.max(distance, (Math.abs(d.dot(side)) + 0.3) / (tan * this.camera.aspect) + toward, (Math.abs(d.dot(up)) + 0.3) / tan + toward);
    }
    const blend = 1 - Math.exp(-dt / 0.6);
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
    this.sortLabels();
    this.renderer.render(this.scene, this.camera);
  }
}
