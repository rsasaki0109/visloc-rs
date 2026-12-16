// The simulator's environments: geometry (textured quads), lights, the
// camera paths that fit each one, and the routes people walk.
//
// World frame: +z up, metres. A path is pose(s) -> { p, yaw, pitch, roll }
// with s the path parameter (seconds at speed 1); every path starts where
// the camera can see texture and keeps clear of the geometry.

/** Collects the quads of a scene, one batch per material. */
export class Builder {
  constructor(materials) {
    this.materials = materials;
    this.batches = new Map(); // material index -> number[] (pos3 uv2 normal3)
    this.outlines = []; // boxes for the map view: [x0, y0, z0, x1, y1, z1]
  }

  /** A quad from its corners as seen from its front: top-left, top-right,
   * bottom-right, bottom-left. `tile`: metres per texture repeat (u, v),
   * or null to stretch the texture over the quad. */
  quad(tl, tr, br, bl, mat, tile = null) {
    const m = this.materials.get(mat);
    if (!this.batches.has(m)) this.batches.set(m, []);
    const u = tr.map((v, i) => v - tl[i]), v = bl.map((x, i) => x - tl[i]);
    const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    const ln = Math.hypot(...n) || 1;
    for (let i = 0; i < 3; i++) n[i] /= ln;
    let uv;
    if (tile) {
      const [tu, tv] = Array.isArray(tile) ? tile : [tile, tile];
      const lu = Math.hypot(...u) / tu, lv = Math.hypot(...v) / tv;
      // Offset by position so neighbouring quads do not repeat in step.
      const ou = ((tl[0] * 0.37 + tl[1] * 0.71 + tl[2] * 0.13) % 1 + 1) % 1;
      const ov = ((tl[2] * 0.53 + tl[0] * 0.19 + tl[1] * 0.29) % 1 + 1) % 1;
      uv = [[ou, ov], [ou + lu, ov], [ou + lu, ov + lv], [ou, ov + lv]];
    } else {
      uv = [[0, 0], [1, 0], [1, 1], [0, 1]];
    }
    const p = [tl, tr, br, bl];
    const b = this.batches.get(m);
    for (const i of [0, 1, 2, 0, 2, 3]) b.push(...p[i], ...uv[i], ...n);
  }

  /** A vertical rectangle facing direction `facing` (the way a viewer in
   * front of it looks: e.g. [0, 1] for a picture on a wall at +y), centred
   * at `c` ([x, y, z]), `w` wide and `h` high, standing `off` out from its
   * wall. */
  panel(facing, c, w, h, mat, tile = null, off = 0.005) {
    const [fx, fy] = facing;
    const right = [fy, -fx, 0]; // facing x up
    const o = [c[0] - fx * off, c[1] - fy * off, c[2]];
    const at = (a, b) => [o[0] + right[0] * a, o[1] + right[1] * a, o[2] + b];
    this.quad(at(-w / 2, h / 2), at(w / 2, h / 2), at(w / 2, -h / 2), at(-w / 2, -h / 2), mat, tile);
  }

  /** A horizontal rectangle (floor, ceiling, table top) at height z. */
  flat(x0, y0, x1, y1, z, mat, tile = null) {
    this.quad([x0, y1, z], [x1, y1, z], [x1, y0, z], [x0, y0, z], mat, tile);
  }

  /** An axis-aligned box. `mats`: a material name, or { side, top, xp, xn,
   * yp, yn } (faces by outward normal; missing ones fall back to `side`). */
  box(x0, y0, z0, x1, y1, z1, mats, tile = 1, { outline = true, bottom = false } = {}) {
    const m = typeof mats === "string" ? { side: mats } : mats;
    const side = (k) => m[k] ?? m.side;
    const t = (k) => (this.materials.isTile(side(k)) ? tile : null);
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, cz = (z0 + z1) / 2, h = z1 - z0;
    this.panel([0, 1], [cx, y0, cz], x1 - x0, h, side("yn"), t("yn"), 0);
    this.panel([0, -1], [cx, y1, cz], x1 - x0, h, side("yp"), t("yp"), 0);
    this.panel([1, 0], [x0, cy, cz], y1 - y0, h, side("xn"), t("xn"), 0);
    this.panel([-1, 0], [x1, cy, cz], y1 - y0, h, side("xp"), t("xp"), 0);
    const top = m.top ?? m.side;
    this.flat(x0, y0, x1, y1, z1, top, this.materials.isTile(top) ? tile : null);
    if (bottom) this.flat(x0, y0, x1, y1, z0, m.side, tile);
    if (outline) this.outlines.push([x0, y0, z0, x1, y1, z1]);
  }

  /** The inside of a room: floor, ceiling and four walls (with a
   * baseboard). */
  room(x0, y0, x1, y1, h, { floor, ceiling, walls, floorTile = 2, wallTile = 2.5, ceilingTile = 1.2 }) {
    this.flat(x0, y0, x1, y1, 0, floor, floorTile);
    if (ceiling) this.quad([x0, y0, h], [x1, y0, h], [x1, y1, h], [x0, y1, h], ceiling, ceilingTile);
    const w = Array.isArray(walls) ? walls : [walls, walls, walls, walls];
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    // Facing out from the middle: -y, +x, +y, -x walls.
    this.panel([0, -1], [cx, y0, h / 2], x1 - x0, h, w[0], wallTile, 0);
    this.panel([1, 0], [x1, cy, h / 2], y1 - y0, h, w[1], wallTile, 0);
    this.panel([0, 1], [cx, y1, h / 2], x1 - x0, h, w[2], wallTile, 0);
    this.panel([-1, 0], [x0, cy, h / 2], y1 - y0, h, w[3], wallTile, 0);
    this.panel([0, -1], [cx, y0, 0.05], x1 - x0, 0.1, "baseboard", 0.5, 0.004);
    this.panel([1, 0], [x1, cy, 0.05], y1 - y0, 0.1, "baseboard", 0.5, 0.004);
    this.panel([0, 1], [cx, y1, 0.05], x1 - x0, 0.1, "baseboard", 0.5, 0.004);
    this.panel([-1, 0], [x0, cy, 0.05], y1 - y0, 0.1, "baseboard", 0.5, 0.004);
    this.outlines.push([x0, y0, 0, x1, y1, h]);
  }

  /** A ceiling lamp: a glowing panel (the light itself is in the scene's
   * light list). */
  lamp(x, y, z, w = 0.6, d = 0.6) {
    this.quad([x - w / 2, y - d / 2, z - 0.01], [x + w / 2, y - d / 2, z - 0.01], [x + w / 2, y + d / 2, z - 0.01], [x - w / 2, y + d / 2, z - 0.01], "lamp");
  }
}

const smooth = (u) => (u <= 0 ? 0 : u >= 1 ? 1 : u * u * (3 - 2 * u));

/** A walk back and forth between x = a and x = b along a line, turning
 * round (slowing down) at each end: position along, heading, speed. */
function shuttle(s, a, b, speed) {
  const half = (b - a) / 2, w = speed / half;
  const x = a + half * (1 - Math.cos(w * s));
  const v = Math.sin(w * s); // direction of travel and its sign
  return { x, heading: (Math.PI / 2) * (1 - Math.tanh(3 * v)), v };
}

/** A stadium loop (two straights and two half circles), by arc length. */
function stadium(s, x0, x1, y0, y1) {
  const r = (y1 - y0) / 2, cy = (y0 + y1) / 2, L = x1 - x0, arc = Math.PI * r;
  const total = 2 * L + 2 * arc;
  let d = ((s % total) + total) % total;
  if (d < L) return { p: [x0 + d, y0], heading: 0 };
  d -= L;
  if (d < arc) { const a = -Math.PI / 2 + d / r; return { p: [x1 + r * Math.cos(a), cy + r * Math.sin(a)], heading: a + Math.PI / 2 }; }
  d -= arc;
  if (d < L) return { p: [x1 - d, y1], heading: Math.PI };
  d -= L;
  const a = Math.PI / 2 + d / r;
  return { p: [x0 + r * Math.cos(a), cy + r * Math.sin(a)], heading: a + Math.PI / 2 };
}

// ------------------------------------------------------------------ scenes

const ROOM_PATHS = {
  orbit: {
    label: "Orbit around the table",
    pose(s) {
      const a = 0.42 * s;
      return {
        p: [2.2 * Math.cos(a), 2.2 * Math.sin(a), 1.4 + 0.15 * Math.sin(1.3 * a)],
        yaw: a + Math.PI / 2 - 0.55,
        pitch: -0.05 + 0.12 * Math.sin(0.9 * s),
        roll: 0.05 * Math.sin(0.7 * s),
      };
    },
  },
  figure8: {
    label: "Figure eight, looking to the side",
    pose(s) {
      const w = 0.24;
      const dx = 3 * w * Math.cos(w * s), dy = 1.6 * 2 * w * Math.cos(2 * w * s);
      return {
        p: [3 * Math.sin(w * s), 1.6 * Math.sin(2 * w * s), 1.5 + 0.2 * Math.sin(0.5 * s)],
        // Looking 50° off the direction of travel: straight ahead, a single
        // camera sees little parallax near the centre of the image.
        yaw: Math.atan2(dy, dx) + 0.9,
        pitch: -0.08 + 0.08 * Math.sin(0.6 * s),
        roll: 0.06 * Math.sin(0.8 * s),
      };
    },
  },
  walk: {
    label: "Hand-held walk (steps and sway)",
    pose(s) {
      const step = 2 * Math.PI * 0.95 * s;
      return {
        p: [2.8 * Math.sin(0.3 * s) + 0.02 * Math.sin(step / 2), 2.0 * Math.sin(0.47 * s + 0.6) - 0.5, 1.45 + 0.025 * Math.cos(step)],
        // Looking around while turning slowly (the path's own heading
        // whips round at its corners).
        yaw: 0.6 + 0.22 * s + 0.5 * Math.sin(0.33 * s),
        pitch: -0.12 + 0.05 * Math.sin(0.7 * s) + 0.01 * Math.sin(step + 1),
        roll: 0.03 * Math.sin(step / 2),
      };
    },
  },
  rotate: {
    label: "Pan in place (almost no translation)",
    pose(s) {
      return {
        p: [0.03 * Math.sin(0.5 * s), -1.5 + 0.02 * Math.sin(0.37 * s), 1.4],
        yaw: -Math.PI / 2 + 1.3 * Math.sin(0.3 * s),
        pitch: 0.15 * Math.sin(0.23 * s),
        roll: 0,
      };
    },
  },
};

function livingRoom(B) {
  const X = 5, Y = 4, H = 3;
  B.room(-X, -Y, X, Y, H, { floor: "woodFloor", ceiling: "ceiling", walls: ["paint", "paintBlue", "wallpaper", "wallpaper"], floorTile: 1.6 });
  // Wood wainscot to 0.9 m on the painted walls.
  B.panel([0, -1], [0, -Y, 0.45], 2 * X, 0.9, "wood", 0.8, 0.002);
  B.panel([1, 0], [X, 0, 0.45], 2 * Y, 0.9, "wood", 0.8, 0.002);
  // Wall at y = -4 (seen facing -y): bookshelves and pictures.
  B.box(-2.4, -Y, 0, 0.2, -Y + 0.35, 2.1, { side: "wood", yp: "books" }, 0.8);
  B.panel([0, -1], [1.6, -Y, 1.6], 0.9, 1.2, "poster#1");
  B.panel([0, -1], [3.2, -Y, 1.75], 0.7, 0.9, "frame#1");
  B.panel([0, -1], [2.5, -Y, 1.2], 0.4, 0.5, "frame#4");
  B.panel([0, -1], [-3.6, -Y, 1.9], 0.6, 0.8, "poster#2");
  B.panel([0, -1], [-3.6, -Y, 1.1], 0.5, 0.4, "frame#5");
  // Wall at x = +5: whiteboard, sofa, pictures.
  B.panel([1, 0], [X, 0.3, 1.6], 2.4, 1.2, "whiteboard");
  B.panel([1, 0], [X, -2.2, 1.7], 0.6, 0.8, "frame#2");
  B.panel([1, 0], [X, -2.2, 1.0], 0.5, 0.35, "noticeBoard#3");
  B.panel([1, 0], [X, 2.4, 1.6], 0.8, 0.6, "poster#6");
  B.box(X - 0.9, -1.6, 0, X, 1.6, 0.45, "fabric", 0.6);
  B.box(X - 0.25, -1.6, 0.45, X, 1.6, 0.95, "fabric", 0.6, { outline: false });
  for (const y of [-1.2, 0.2]) B.box(X - 0.75, y, 0.45, X - 0.3, y + 0.6, 0.6, "carpet", 0.4, { outline: false });
  // Wall at y = +4: two windows with curtains, a notice board, a cabinet.
  for (const x of [-1.8, 1.4]) {
    B.panel([0, 1], [x, Y, 1.6], 1.6, 1.4, `window#${x}`);
    for (const d of [-1.05, 1.05]) B.panel([0, 1], [x + d, Y, 1.4], 0.45, 2.6, "curtain", 0.6, 0.03);
  }
  B.panel([0, 1], [-3.6, Y, 1.5], 0.8, 0.8, "noticeBoard");
  B.box(-0.3, Y - 0.45, 0, 0.5, Y, 0.8, { side: "wood", top: "wood", yn: "books" }, 0.6);
  // Wall at x = -5: door, pictures.
  B.panel([-1, 0], [-X, 0.8, 1.05], 0.9, 2.1, "door");
  B.panel([-1, 0], [-X, -1.4, 1.6], 0.7, 0.9, "poster#3");
  B.panel([-1, 0], [-X, -2.6, 1.5], 0.5, 0.6, "frame#3");
  B.panel([-1, 0], [-X, 2.0, 1.6], 0.9, 0.7, "frame#6");
  // Furniture (the first version's boxes, now things).
  B.box(3.3, 2.4, 0, 4.5, 3.4, 2.2, { side: "wood", xn: "books", yn: "books" }, 0.8);
  B.box(-4.4, -3.5, 0, -3.4, -2.3, 1.1, { side: "wood", top: "wood" }, 0.8);
  B.box(3.7, -3.2, 0, 4.5, -2.4, 0.75, { side: "cardboard", top: "cardboard" }, 0.5);
  B.box(-4.5, 2.4, 0, -3.9, 3.0, H, "concreteWall", 1.0);
  // Plants in pots.
  for (const [x, y] of [[-3.0, 3.4], [2.6, 3.4], [-1.0, -3.4]]) {
    B.box(x - 0.2, y - 0.2, 0, x + 0.2, y + 0.2, 0.4, "concreteWall", 0.5, { outline: false });
    B.box(x - 0.35, y - 0.35, 0.4, x + 0.35, y + 0.35, 1.3, "leaves", 0.7);
  }
  // Coffee table on a rug.
  B.flat(-1.6, -1.2, 1.6, 1.2, 0.004, "rug");
  B.box(-0.45, -0.45, 0.68, 0.45, 0.45, 0.75, { side: "wood", top: "wood" }, 0.9);
  for (const [x, y] of [[-0.4, -0.4], [0.35, -0.4], [-0.4, 0.35], [0.35, 0.35]]) B.box(x, y, 0, x + 0.05, y + 0.05, 0.68, "metal", 0.5, { outline: false });
  B.box(-0.2, -0.1, 0.75, 0.1, 0.15, 0.8, "books", 0.3, { outline: false });
  for (const [x, y] of [[-2.5, -2], [2.5, -2], [-2.5, 2], [2.5, 2]]) B.lamp(x, y, H);
}

function testRoom(B) {
  B.room(-5, -4, 5, 4, 3, { floor: "test#4", ceiling: "test#5", walls: ["test#0", "test#1", "test#2", "test#3"], floorTile: 2.5, ceilingTile: 2.5 });
  for (const [cx, cy, sx, sy, h, k] of [[3.9, 2.9, 1.2, 1.0, 2.2, 6], [-3.9, -2.9, 1.0, 1.2, 1.4, 7], [4.1, -2.8, 0.8, 0.8, 1.0, 6], [-4.2, 2.7, 0.6, 0.6, 3.0, 7], [0, 0, 0.9, 0.9, 0.75, 6]])
    B.box(cx - sx / 2, cy - sy / 2, 0, cx + sx / 2, cy + sy / 2, h, `test#${k}`, 1);
}

function corridor(B) {
  const X = 20, Y = 1.2, H = 2.8;
  B.room(-X, -Y, X, Y, H, { floor: "tiles", ceiling: "ceiling", walls: ["concreteWall", "paint", "brick", "paint"], floorTile: 1.2, wallTile: 1.6 });
  // Wood dado up to a rail at 1 m, on both long walls.
  for (const side of [-1, 1]) {
    B.panel([0, side], [0, side * Y, 0.5], 2 * X, 1.0, "wood", 0.8, 0.002);
    B.panel([0, side], [0, side * Y, 1.02], 2 * X, 0.05, "metal", 0.5, 0.004);
  }
  for (let x = -18; x <= 18; x += 4) {
    const side = Math.round(x / 4) % 2 === 0 ? 1 : -1;
    B.panel([0, side], [x, side * Y, 1.05], 0.95, 2.1, `door#${x}`, null, 0.008);
    B.panel([0, side], [x + 0.8, side * Y, 1.75], 0.22, 0.12, "noticeBoard#1", null, 0.008);
    B.panel([0, side], [x - 0.7, side * Y, 1.2], 0.08, 0.12, "metal", null, 0.008);
    B.panel([0, -side], [x + 1.4, -side * Y, 1.6], 0.9, 0.6 + (x % 3 === 0 ? 0.3 : 0), x % 8 === 0 ? `noticeBoard#${x}` : `poster#${x + 40}`);
    B.panel([0, side], [x + 2.2, side * Y, 1.65], 0.6, 0.8, `frame#${x + 60}`);
    B.panel([0, -side], [x - 0.6, -side * Y, 1.55], 0.5, 0.7, `poster#${x + 80}`);
    if (x % 12 === 2) B.panel([0, side], [x + 2, side * Y, 0.6], 0.35, 0.6, "extinguisher", null, 0.008);
    B.lamp(x + 2, 0, H, 1.2, 0.3);
  }
  B.panel([1, 0], [X, 0, 1.2], 2.0, 2.4, "window#9");
  B.panel([-1, 0], [-X, 0, 1.05], 1.6, 2.1, "door#99");
  B.panel([-1, 0], [-X, 0, 2.4], 0.4, 0.2, "sign");
  B.box(-X, -Y, 0, -X + 0.5, -Y + 0.5, 0.9, "cardboard", 0.5);
  B.box(X - 0.6, Y - 0.45, 0, X, Y, 1.2, { side: "metal", top: "metal" }, 0.6);
}

function warehouse(B) {
  const X = 15, Y = 10, H = 8;
  B.room(-X, -Y, X, Y, H, { floor: "concrete", ceiling: "metal", walls: ["concreteWall", "brick", "concreteWall", "brick"], floorTile: 3, wallTile: 3, ceilingTile: 2 });
  // Racks in rows along x; aisles at y = 0 and y = +-4.
  for (const y of [-6.6, -2.6, 1.4, 5.4]) {
    B.box(-10, y, 0, 10, y + 1.2, 4.5, { side: "rackFront", top: "cardboard", xp: "metal", xn: "metal" }, 4.5);
  }
  for (const y of [-0.05, 3.95, -4.05]) B.flat(-12, y - 0.05, 12, y + 0.05, 0.003, "floorLine", 1);
  for (let x = -12; x <= 12; x += 6) B.panel([0, 1], [x, Y, 5.5], 2.4, 1.2, `window#${x + 20}`);
  B.panel([-1, 0], [-X, -3, 2.0], 4, 4, "metal");
  B.panel([1, 0], [X, 6, 1.5], 1.2, 1.6, "noticeBoard#7");
  B.box(12, -8.5, 0, 13.2, -7.3, 1.2, "cardboard", 0.6);
  B.box(12.3, -8.2, 1.2, 13.0, -7.5, 1.9, "cardboard", 0.6, { outline: false });
  B.box(-13.5, 7, 0, -12.3, 8.6, 1.0, "cardboard", 0.6);
  for (let x = -10; x <= 10; x += 5) for (const y of [-6, 0, 6]) B.lamp(x, y, H, 1.4, 0.4);
}

function street(B) {
  const X = 60;
  B.flat(-X, -4, X, 4, 0, "asphalt", 4);
  B.flat(-X, -7, X, -4, 0.12, "sidewalk", 2);
  B.flat(-X, 4, X, 7, 0.12, "sidewalk", 2);
  B.panel([0, 1], [0, -4, 0.06], 2 * X, 0.12, "concreteWall", 1, 0);
  B.panel([0, -1], [0, 4, 0.06], 2 * X, 0.12, "concreteWall", 1, 0);
  for (let x = -X + 3; x < X; x += 6) B.flat(x, -0.08, x + 3, 0.08, 0.004, "marking", 1);
  // Buildings: facades at y = -/+7, varied widths and heights.
  let k = 0;
  for (const side of [-1, 1]) {
    let x = -X;
    while (x < X) {
      const w = 8 + ((k * 7) % 5) * 2, h = 9 + ((k * 13) % 7) * 2.5;
      const look = ["facadeA", "facadeB", "facadeC"][k % 3];
      const y0 = side < 0 ? -17 : 7, y1 = side < 0 ? -7 : 17;
      B.box(x, y0, 0, Math.min(X, x + w - 0.6), y1, h, { side: `${look}#${k}` }, 8);
      if (k % 2 === 0) B.panel([0, side], [x + w / 2, side * 7, 1.8], Math.min(5, w - 2), 3.4, `shopfront#${k}`, null, 0.02);
      x += w;
      k++;
    }
  }
  // Parked cars, trees, lamp posts.
  for (const [x, y] of [[-35, -3.1], [-12, -3.1], [-5, 3.1], [9, -3.1], [22, 3.1], [38, -3.1], [45, 3.1]]) {
    B.box(x - 2.1, y - 0.85, 0.15, x + 2.1, y + 0.85, 1.45, { side: `carSide#${x}`, xp: "carEnd", xn: "carEnd", top: "metal" }, 1);
  }
  for (let x = -50; x <= 50; x += 12.5) {
    for (const y of [-4.5, 4.5]) {
      const xx = x + (y > 0 ? 6 : 0);
      B.box(xx - 0.15, y - 0.15, 0.12, xx + 0.15, y + 0.15, 2.6, "bark", 0.5, { outline: false });
      B.box(xx - 1.3, y - 1.1, 2.6, xx + 1.3, y + 1.1, 4.8, "leaves", 1.2, { bottom: true });
    }
    B.box(x + 3 - 0.06, -4.36, 0.12, x + 3 + 0.06, -4.24, 5.5, "metal", 1, { outline: false });
  }
  // Benches, bins, bollards, signs.
  for (let x = -54; x <= 54; x += 9) {
    for (const y of [-1, 1]) {
      const yy = y * 6.6, xx = x + (y > 0 ? 4 : 0);
      if ((x / 9) % 2 === 0) B.box(xx - 0.9, yy - 0.2, 0.12, xx + 0.9, yy + 0.2, 0.55, { side: "wood", top: "wood" }, 0.6, { outline: false });
      else B.box(xx - 0.25, yy - 0.25, 0.12, xx + 0.25, yy + 0.25, 1.0, { side: "metal", top: "metal" }, 0.5, { outline: false });
      B.box(xx + 2.4 - 0.08, y * 4.25 - 0.08, 0.12, xx + 2.4 + 0.08, y * 4.25 + 0.08, 0.9, "marking", 0.3, { outline: false });
      B.panel([0, y], [xx + 3.2, y * 7, 2.4], 0.8, 1.1, `poster#${x + 200 + y}`, null, 0.02);
    }
  }
  // Sky: a box far away.
  const S = 250;
  for (const [f, c] of [[[0, 1], [0, S, 60]], [[0, -1], [0, -S, 60]], [[1, 0], [S, 0, 60]], [[-1, 0], [-S, 0, 60]]]) B.panel(f, c, 2 * S, 180, "sky", null, 0);
  B.quad([-S, -S, 150], [S, -S, 150], [S, S, 150], [-S, S, 150], "sky#2");
  B.flat(-S, -S, S, S, -0.01, "concrete", 6);
}

export const SCENES = {
  room: {
    label: "Living room (10 × 8 m)",
    build: livingRoom,
    ambient: 0.32,
    lights: [[-2.5, -2, 2.85], [2.5, -2, 2.85], [-2.5, 2, 2.85], [2.5, 2, 2.85]].map((p) => ({ p, i: 0.55, r: 3.2 })),
    sun: null,
    aoBox: [-5, -4, 0, 5, 4, 3],
    bounds: [-5, -4, 0, 5, 4, 3],
    paths: ROOM_PATHS,
    manual: { p: [0, -2.4, 1.4], yaw: Math.PI / 2, min: [-4.4, -3.4, 0.9], max: [4.4, 3.4, 2.6] },
    people: [
      { a: [-4, 3.2], b: [3, 3.2], speed: 1.1, phase: 0 },
      { a: [-3.2, -3.0], b: [3.2, -3.0], speed: 0.9, phase: 4 },
      { a: [3.6, -2], b: [3.6, 2], speed: 0.8, phase: 1 },
    ],
    view: { pos: [-2, -10.5, 9], target: [0, 0, 0.8] },
  },
  corridor: {
    label: "Office corridor (40 × 2.4 m)",
    build: corridor,
    ambient: 0.3,
    lights: [-15, -9, -3, 3, 9, 15].map((x) => ({ p: [x, 0, 2.75], i: 0.7, r: 3.0 })),
    sun: null,
    aoBox: [-20, -1.2, 0, 20, 1.2, 2.8],
    bounds: [-20, -1.2, 0, 20, 1.2, 2.8],
    paths: {
      side: {
        label: "Walk the corridor, looking at the walls",
        pose(s) {
          const q = shuttle(s, -15, 15, 0.9);
          const step = 2 * Math.PI * 0.95 * s;
          return {
            p: [q.x, -0.4 * Math.tanh(3 * q.v) + 0.15 * Math.sin(0.3 * s), 1.5 + 0.02 * Math.cos(step)],
            // Looking at the wall on one side going out, the other coming back.
            yaw: (Math.PI / 2 - 0.4) * Math.tanh(3 * q.v) + 0.25 * Math.sin(0.3 * s),
            pitch: -0.05 + 0.04 * Math.sin(0.5 * s),
            roll: 0.02 * Math.sin(step / 2),
          };
        },
      },
      forward: {
        label: "Walk down the corridor and back (facing forward)",
        pose(s) {
          const q = shuttle(s, -15, 15, 1.0);
          const step = 2 * Math.PI * 0.95 * s;
          return {
            p: [q.x, 0.2 * Math.sin(0.27 * s), 1.5 + 0.025 * Math.cos(step)],
            yaw: q.heading + 0.25 * Math.sin(0.4 * s),
            pitch: -0.06 + 0.04 * Math.sin(0.5 * s),
            roll: 0.02 * Math.sin(step / 2),
          };
        },
      },
    },
    manual: { p: [-15, 0, 1.5], yaw: 0, min: [-19.4, -0.8, 0.9], max: [19.4, 0.8, 2.4] },
    people: [
      { a: [-18, 0.5], b: [18, 0.5], speed: 1.2, phase: 6 },
      { a: [-12, -0.6], b: [16, -0.6], speed: 1.0, phase: 20 },
      { a: [-5, 0.2], b: [10, 0.2], speed: 0.8, phase: 3 },
      { a: [-18, -0.2], b: [0, -0.2], speed: 1.4, phase: 9 },
    ],
    view: { pos: [-22, -12, 10], target: [-4, 0, 1] },
  },
  warehouse: {
    label: "Warehouse (30 × 20 × 8 m)",
    build: warehouse,
    ambient: 0.28,
    lights: [[-10, -2, 7.5], [0, -2, 7.5], [10, -2, 7.5], [-10, 4, 7.5], [0, 4, 7.5], [10, 4, 7.5]].map((p) => ({ p, i: 1.0, r: 7 })),
    sun: null,
    aoBox: [-15, -10, 0, 15, 10, 8],
    bounds: [-15, -10, 0, 15, 10, 8],
    paths: {
      aisles: {
        label: "Loop through two aisles (cart, 1.2 m/s)",
        pose(s) {
          const q = stadium(1.2 * s, -9, 9, 0, 4);
          return {
            p: [q.p[0], q.p[1], 1.6 + 0.01 * Math.sin(7 * s)],
            yaw: q.heading + 0.75 + 0.3 * Math.sin(0.35 * s),
            pitch: 0.05 + 0.08 * Math.sin(0.3 * s),
            roll: 0.01 * Math.sin(5 * s),
          };
        },
      },
      high: {
        label: "Fly along the racks (drone, 4 m up)",
        pose(s) {
          const q = shuttle(s, -9, 9, 1.4);
          return {
            p: [q.x, 0.2 * Math.sin(0.4 * s), 3.2 + 0.8 * Math.sin(0.21 * s)],
            yaw: -Math.PI / 2 + 0.9 * Math.sin(0.25 * s),
            pitch: -0.25 + 0.15 * Math.sin(0.33 * s),
            roll: 0.08 * Math.sin(0.9 * s),
          };
        },
      },
    },
    manual: { p: [-12, 0, 1.6], yaw: 0, min: [-14.3, -9.3, 0.9], max: [14.3, 9.3, 7.3] },
    people: [
      { a: [-12, 0.6], b: [12, 0.6], speed: 1.2, phase: 2 },
      { a: [-12, 3.4], b: [12, 3.4], speed: 1.0, phase: 12 },
      { a: [12.5, -8], b: [12.5, 8], speed: 1.1, phase: 5 },
      { a: [-12, -4], b: [12, -4], speed: 1.3, phase: 0 },
    ],
    view: { pos: [-6, -24, 20], target: [0, 0, 1] },
  },
  street: {
    label: "City street (outdoors)",
    build: street,
    ambient: 0.5,
    lights: [],
    sun: { dir: [-0.4, 0.5, -0.75], i: 0.75 },
    aoBox: null,
    bounds: [-60, -17, 0, 60, 17, 20],
    paths: {
      sidewalk: {
        label: "Walk along the sidewalk",
        pose(s) {
          const q = shuttle(s, -40, 40, 1.4);
          const step = 2 * Math.PI * 0.95 * s;
          return {
            p: [q.x, -5.9 + 0.2 * Math.sin(0.2 * s) + 0.03 * Math.sin(step / 2), 1.6 + 0.03 * Math.cos(step)],
            yaw: q.heading + Math.sign(q.v || 1) * (0.7 + 0.3 * Math.sin(0.3 * s)) * Math.tanh(3 * Math.abs(q.v)),
            pitch: 0.02 + 0.05 * Math.sin(0.4 * s),
            roll: 0.02 * Math.sin(step / 2),
          };
        },
      },
      drive: {
        label: "Drive down the street (car, 6 m/s, facing forward)",
        pose(s) {
          const q = shuttle(s, -45, 45, 6);
          return {
            p: [q.x, -1.8 * Math.tanh(3 * q.v), 1.3],
            yaw: q.heading + 0.05 * Math.sin(0.3 * s),
            pitch: 0.01 * Math.sin(2.1 * s),
            roll: 0.01 * Math.sin(1.7 * s),
          };
        },
      },
    },
    manual: { p: [-30, -5.5, 1.6], yaw: 0.6, min: [-58, -6.5, 0.9], max: [58, 6.5, 15] },
    people: [
      { a: [-50, -6.2], b: [50, -6.2], speed: 1.3, phase: 30 },
      { a: [-50, 5.6], b: [50, 5.6], speed: 1.2, phase: 0 },
      { a: [-30, -5.2], b: [40, -5.2], speed: 1.5, phase: 60 },
      { a: [-40, 6.3], b: [30, 6.3], speed: 1.0, phase: 50 },
      { a: [-20, -6.5], b: [20, -6.5], speed: 0.9, phase: 10 },
      { a: [-45, 5.3], b: [45, 5.3], speed: 1.4, phase: 80 },
    ],
    view: { pos: [-40, -40, 30], target: [-15, 0, 2] },
  },
  test: {
    label: "Test room (random shapes, the first version)",
    build: testRoom,
    ambient: 1,
    lights: [],
    sun: null,
    aoBox: null,
    flat: true,
    bounds: [-5, -4, 0, 5, 4, 3],
    paths: ROOM_PATHS,
    manual: { p: [0, -2.4, 1.4], yaw: Math.PI / 2, min: [-4.5, -3.5, 0.9], max: [4.5, 3.5, 2.6] },
    people: [
      { a: [-4, 3.2], b: [3, 3.2], speed: 1.1, phase: 0 },
      { a: [-3.2, -3.0], b: [3.2, -3.0], speed: 0.9, phase: 4 },
      { a: [3.6, -2], b: [3.6, 2], speed: 0.8, phase: 1 },
    ],
    view: { pos: [-2, -10.5, 9], target: [0, 0, 0.8] },
  },
};

/** Where person `k` of a scene is at time t: position (feet), heading,
 * and the phase of their gait. */
export function personAt(route, t) {
  const [ax, ay] = route.a, [bx, by] = route.b;
  const L = Math.hypot(bx - ax, by - ay);
  const d = (((route.phase + route.speed * t) % (2 * L)) + 2 * L) % (2 * L);
  const back = d > L;
  const u = back ? 2 * L - d : d;
  // Ease the turn at each end over half a metre.
  const f = u / L;
  const heading = Math.atan2(by - ay, bx - ax) + (back ? Math.PI : 0);
  return {
    p: [ax + (bx - ax) * f, ay + (by - ay) * f, 0],
    heading,
    gait: (route.phase + route.speed * t) * 2.2,
    turn: smooth(Math.min(u, L - u) / 0.5),
  };
}
