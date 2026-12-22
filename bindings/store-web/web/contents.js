// What stands on the shelves, from the map and the products' pictures: which
// products are the same, the rows, the gaps, names and shares. No drawing.
export const EYE = [0.85, 1.5]; // m over the floor: where shoppers look and reach first
const SAME = 0.72; // likeness of two pictures of the same product
const SAME_BESIDE = 0.6; // and of two side by side
const FLAT = 5; // mean edge of a picture of nothing (0..255 a pixel)

// ---------------------------------------------------------------- same products

const linear = (v) => ((v /= 255) > 0.04045 ? ((v + 0.055) / 1.055) ** 2.4 : v / 12.92);
const cube = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
function unit(v) {
  const n = Math.hypot(...v) || 1;
  return Float32Array.from(v, (x) => x / n);
}

/** A picture of 48 x 72 pixels (RGBA) as two unit vectors: colours in 12 x 18
 * cells, and the edges' directions in 6 x 9. */
export function describe(data) {
  const W = 48, H = 72, w = 12, h = 18;
  const colour = new Float32Array(3 * w * h);
  let light = 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const sum = [0, 0, 0];
    for (let j = 0; j < 4; j++) for (let i = 0; i < 4; i++) {
      const k = 4 * ((4 * y + j) * W + 4 * x + i);
      for (let c = 0; c < 3; c++) sum[c] += data[k + c] / 16;
    }
    const [r, g, b] = sum.map(linear);
    const X = cube((0.4125 * r + 0.3576 * g + 0.1804 * b) / 0.9505), Y = cube(0.2127 * r + 0.7152 * g + 0.0722 * b), Z = cube((0.0193 * r + 0.1192 * g + 0.9502 * b) / 1.0888);
    const o = 3 * (y * w + x);
    colour[o] = 0.7 * 2.55 * (116 * Y - 16);
    colour[o + 1] = 500 * (X - Y);
    colour[o + 2] = 200 * (Y - Z);
    light += colour[o] / (w * h);
  }
  for (let o = 0; o < colour.length; o += 3) colour[o] -= light;

  const grey = new Float32Array(W * H);
  for (let i = 0; i < grey.length; i++) grey[i] = 0.299 * data[4 * i] + 0.587 * data[4 * i + 1] + 0.114 * data[4 * i + 2];
  const edges = new Float32Array(8 * 6 * 9);
  for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
    const g = (i, j) => grey[(y + j) * W + x + i];
    const dx = g(1, -1) + 2 * g(1, 0) + g(1, 1) - g(-1, -1) - 2 * g(-1, 0) - g(-1, 1);
    const dy = g(-1, 1) + 2 * g(0, 1) + g(1, 1) - g(-1, -1) - 2 * g(0, -1) - g(1, -1);
    const bin = Math.floor((((Math.atan2(dy, dx) + Math.PI) % Math.PI) / Math.PI) * 8) % 8, m = Math.hypot(dx, dy) / 64;
    // Shared between the four nearest cells, so that a shift matters little.
    const u = (x + 0.5) / 8 - 0.5, v = (y + 0.5) / 8 - 0.5, i0 = Math.floor(u), j0 = Math.floor(v);
    for (const [i, a] of [[i0, 1 - u + i0], [i0 + 1, u - i0]]) for (const [j, b] of [[j0, 1 - v + j0], [j0 + 1, v - j0]]) {
      if (i >= 0 && i < 6 && j >= 0 && j < 9) edges[8 * (j * 6 + i) + bin] += m * a * b;
    }
  }
  for (let o = 0; o < edges.length; o += 8) {
    const n = Math.hypot(...edges.subarray(o, o + 8)) + 10;
    for (let k = 0; k < 8; k++) edges[o + k] /= n;
  }
  for (let k = 0; k < 8; k++) {
    let mean = 0;
    for (let o = k; o < edges.length; o += 8) mean += edges[o] / 54;
    for (let o = k; o < edges.length; o += 8) edges[o] -= mean;
  }
  return [unit(colour), unit(edges)];
}

const dot = (a, b) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
};

/** Whether a picture (as for `describe`) shows bare shelf, not a product. */
export function empty(data) {
  let sum = 0;
  for (let y = 14; y < 58; y++) for (let x = 9; x < 39; x++) {
    const k = 4 * (y * 48 + x) + 1;
    sum += Math.abs(data[k + 4] - data[k]) + Math.abs(data[k + 192] - data[k]);
  }
  return sum / (44 * 30 * 2) < FLAT / 2;
}

/** The group of every picture (null: none, a group of its own). `beside`: per
 * picture, the one on its left, or -1; in order from the left. */
export function group(descriptions, beside) {
  const groups = [], of = descriptions.map(() => -1), depth = (i) => (beside[i] < 0 ? 0 : 1 + depth(beside[i]));
  for (const i of descriptions.map((_, i) => i).sort((a, b) => depth(a) - depth(b))) {
    const d = descriptions[i];
    let best = null, most = SAME;
    const left = groups[of[beside[i]]];
    for (const g of d ? groups : []) {
      if (!g.sum) continue;
      const likeness = (dot(d[0], g.sum[0]) + dot(d[1], g.sum[1])) / 2 / g.members;
      if (likeness > most) [best, most] = [g, likeness];
    }
    if (!best && d && left?.sum && (dot(d[0], left.sum[0]) + dot(d[1], left.sum[1])) / 2 / left.members > SAME_BESIDE) best = left;
    if (!best) groups.push((best = { index: groups.length, members: 0, sum: d && d.map((v) => new Float32Array(v.length)) }));
    if (d) best.sum.forEach((s, k) => d[k].forEach((v, j) => (s[j] += v)));
    best.members++;
    of[i] = best.index;
  }
  return of;
}

// ---------------------------------------------------------------- rows and gaps

/** Sets every product's `row` (0: the top one), and returns, per face, the
 * rows' heights and the gaps in them: { row, from, to, z }. */
export function layOut(faces, products) {
  return faces.map((f, k) => {
    const own = products.filter((p) => p.face === k), boards = [...f.boards].sort((a, b) => b - a);
    if (!boards.length) boards.push(0);
    for (const p of own) p.row = boards.reduce((best, z, i) => (Math.abs(z - p.v[0]) < Math.abs(boards[best] - p.v[0]) ? i : best), 0);
    const gaps = [];
    boards.forEach((z, row) => {
      const line = own.filter((p) => p.row === row).sort((a, b) => a.u[0] - b.u[0]);
      if (line.length < 4) return;
      const widths = line.map((p) => p.w).sort((a, b) => a - b), usual = widths[widths.length >> 1];
      let end = line[0].u[1];
      for (const p of line.slice(1)) {
        if (p.u[0] - end > Math.max(0.06, 0.75 * usual)) gaps.push({ row, from: end, to: p.u[0], z });
        end = Math.max(end, p.u[1]);
      }
    });
    return { rows: boards, gaps };
  });
}

// ---------------------------------------------------------------- names

export const plain = (s) => s.normalize("NFKD").toUpperCase().replace(/Ł/g, "L").replace(/[^\p{L}\p{N}]/gu, "");
export function alike(a, b) {
  if (a === b) return true;
  const long = Math.max(a.length, b.length);
  const most = Math.floor(long / (long > 5 && /^[\p{Script=Latin}\p{N}]+$/u.test(a) ? 3 : 4));
  if (Math.abs(a.length - b.length) > most) return false;
  let row = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    const next = [i];
    for (let j = 1; j <= b.length; j++) next.push(Math.min(row[j] + 1, next[j - 1] + 1, row[j - 1] + (a[i - 1] !== b[j - 1])));
    row = next;
  }
  return row[b.length] <= most;
}

/** The words of every group from what was read on its pictures (`reads`: per
 * group, [{ text, score, size }]), largest first. A word misread on one
 * package takes the spelling that most others have. */
export function words(reads) {
  const seen = new Map(), parts = reads.map((lines) => (lines ?? []).flatMap(({ text, score, size }) => {
    if (score < 0.8) return [];
    return text.split(/\s+/).map((part) => ({ part, key: plain(part), score, size })).filter(({ key }) => {
      const wide = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]/u.test(key);
      return key.length >= (wide ? 2 : 4) && (key.match(/\p{N}/gu)?.length ?? 0) <= key.length / 2;
    });
  }));
  for (const { part, key, score } of parts.flat()) {
    const w = seen.get(key) ?? { weight: 0, part };
    w.weight += score;
    seen.set(key, w);
  }
  const known = [], word = new Map(); // key -> the usual spelling
  for (const [key, { part }] of [...seen].sort((a, b) => b[1].weight - a[1].weight)) {
    const usual = known.find((k) => alike(k.key, key));
    if (!usual) known.push({ key, part });
    word.set(key, usual?.part ?? part);
  }
  return parts.map((mine) => {
    const sizes = new Map();
    for (const { key, size } of mine) sizes.set(word.get(key), Math.max(sizes.get(word.get(key)) ?? 0, size));
    return [...sizes].sort((a, b) => b[1] - a[1]).slice(0, 4).map(([w]) => w);
  });
}

/** Of all the shelves' product width, the part of the packages with a word on
 * them: [{ word, share, count }]. */
export function shares(products, wordsOf) {
  const all = products.reduce((s, p) => s + p.w, 0), sums = new Map();
  for (const p of products) for (const word of new Set(wordsOf[p.group] ?? [])) {
    const s = sums.get(word) ?? { word, share: 0, count: 0 };
    s.share += p.w / all;
    s.count++;
    sums.set(word, s);
  }
  return [...sums.values()].filter((s) => s.count > 2).sort((a, b) => b.share - a.share);
}

/** A table for a spreadsheet, one product a line. */
export function table(products, layout, nameOf) {
  const cell = (v) => {
    let s = String(v);
    if (/^[=+\-@\t\r]/.test(s) && typeof v !== "number") s = `'${s}`; // no formulas from what packages say
    return /[",\n\r]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s;
  };
  const counts = new Map();
  for (const p of products) counts.set(p.group, (counts.get(p.group) ?? 0) + 1);
  const lines = [["shelf", "row_from_top", "from_left_m", "height_over_floor_m", "width_m", "height_m", "product", "name", "facings_in_store"]];
  const sorted = [...products].sort((a, b) => a.face - b.face || a.row - b.row || a.u[0] - b.u[0]);
  for (const p of sorted) {
    const left = Math.min(...products.filter((q) => q.face === p.face).map((q) => q.u[0]));
    lines.push([p.face + 1, p.row + 1, +(p.u[0] - left).toFixed(2), +p.v[0].toFixed(2), +p.w.toFixed(3), +p.h.toFixed(3), p.group + 1, nameOf(p.group), counts.get(p.group)]);
  }
  layout.forEach(({ gaps }, face) => {
    const left = Math.min(...products.filter((q) => q.face === face).map((q) => q.u[0]));
    for (const g of gaps) lines.push([face + 1, g.row + 1, +(g.from - left).toFixed(2), +g.z.toFixed(2), +(g.to - g.from).toFixed(3), "", "", "(gap)", ""]);
  });
  return `\ufeff${lines.map((l) => l.map(cell).join(",")).join("\r\n")}\r\n`;
}
