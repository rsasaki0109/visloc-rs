// Procedural materials for the simulator's scenes: every texture is drawn
// here on a canvas, from a seeded random number generator, so the page
// needs no image files. Materials that tile (floors, walls, ground) wrap
// seamlessly; the others (posters, doors, windows) are stretched over one
// quad.

import { rng } from "./world.js";

/** Value noise in [0, 1] on an `size` x `size` grid that wraps, summed
 * over octaves from `cells` cells across. */
function noise(size, cells, rand, octaves = 4) {
  const out = new Float32Array(size * size);
  let amp = 1, total = 0;
  for (let o = 0; o < octaves; o++, cells *= 2, amp *= 0.5) {
    const g = Float32Array.from({ length: cells * cells }, rand);
    const s = cells / size;
    for (let y = 0; y < size; y++) {
      const fy = y * s, y0 = Math.floor(fy), ty = fy - y0, y1 = (y0 + 1) % cells;
      const wy = ty * ty * (3 - 2 * ty);
      for (let x = 0; x < size; x++) {
        const fx = x * s, x0 = Math.floor(fx), tx = fx - x0, x1 = (x0 + 1) % cells;
        const wx = tx * tx * (3 - 2 * tx);
        const a = g[y0 * cells + x0], b = g[y0 * cells + x1], c = g[y1 * cells + x0], d = g[y1 * cells + x1];
        out[y * size + x] += amp * (a + (b - a) * wx + (c - a) * wy + (a - b - c + d) * wx * wy);
      }
    }
    total += amp;
  }
  for (let i = 0; i < out.length; i++) out[i] /= total;
  return out;
}

/** Multiplies the canvas by (1 + k (noise - 0.5)): mottling, grime. */
function mottle(g, size, rand, k, cells = 4, octaves = 5) {
  const n = noise(size, cells, rand, octaves);
  const img = g.getImageData(0, 0, size, size), d = img.data;
  for (let i = 0, j = 0; i < n.length; i++, j += 4) {
    const m = 1 + k * (n[i] - 0.5) * 2;
    d[j] *= m; d[j + 1] *= m; d[j + 2] *= m;
  }
  g.putImageData(img, 0, 0);
}

/** Per-pixel grain (sensor-independent surface speckle). */
function speckle(g, size, rand, k) {
  const img = g.getImageData(0, 0, size, size), d = img.data;
  for (let j = 0; j < d.length; j += 4) {
    const m = 1 + k * (rand() - 0.5) * 2;
    d[j] *= m; d[j + 1] *= m; d[j + 2] *= m;
  }
  g.putImageData(img, 0, 0);
}

const rgb = (r, g, b) => `rgb(${r | 0},${g | 0},${b | 0})`;
const jitter = (rand, [r, g, b], k) => {
  const m = 1 + (rand() - 0.5) * 2 * k;
  return rgb(r * m, g * m, b * m);
};
const pick = (rand, list) => list[Math.floor(rand() * list.length)];

/** Lines of fake text: dark bars of word lengths. */
function textLines(g, rand, x, y, w, lineH, lines, color = "#222") {
  g.fillStyle = color;
  for (let l = 0; l < lines; l++) {
    let cx = x;
    const end = x + w * (l === lines - 1 ? 0.4 + rand() * 0.5 : 0.9 + rand() * 0.1);
    while (cx < end) {
      const ww = lineH * (1 + rand() * 4);
      g.fillRect(cx, y + l * lineH * 1.6, Math.min(ww, end - cx), lineH * 0.7);
      cx += ww + lineH * 0.6;
    }
  }
}

function landscape(g, rand, x, y, w, h) {
  const sky = g.createLinearGradient(0, y, 0, y + h);
  sky.addColorStop(0, pick(rand, ["#5d8fd0", "#e8a06a", "#7aa7c7"]));
  sky.addColorStop(1, "#f2e6cf");
  g.fillStyle = sky;
  g.fillRect(x, y, w, h);
  g.fillStyle = "#fff6d8";
  g.beginPath();
  g.arc(x + w * (0.2 + rand() * 0.6), y + h * 0.3, h * 0.08, 0, Math.PI * 2);
  g.fill();
  for (let layer = 0; layer < 3; layer++) {
    g.fillStyle = ["#6b7f8f", "#4f6b4c", "#2f4a30"][layer];
    g.beginPath();
    g.moveTo(x, y + h);
    for (let i = 0; i <= 12; i++) g.lineTo(x + (w * i) / 12, y + h * (0.45 + layer * 0.15 + rand() * 0.15));
    g.lineTo(x + w, y + h);
    g.fill();
  }
}

function abstractArt(g, rand, x, y, w, h) {
  g.fillStyle = pick(rand, ["#f1ede4", "#1d2433", "#e9d7b5", "#d94f3d"]);
  g.fillRect(x, y, w, h);
  for (let i = 0; i < 14; i++) {
    g.fillStyle = pick(rand, ["#d94f3d", "#f2b632", "#2a6f97", "#1d2433", "#f1ede4", "#6a994e"]);
    const s = (0.08 + rand() * 0.35) * Math.min(w, h);
    const cx = x + rand() * w, cy = y + rand() * h;
    g.beginPath();
    if (rand() < 0.5) g.arc(cx, cy, s / 2, 0, Math.PI * 2);
    else g.rect(cx - s / 2, cy - s / 3, s, s * (0.3 + rand()));
    g.fill();
  }
}

/** The materials: draw(g, size, rand) and the canvas size. Tiling
 * materials are marked `tile`. */
const MATERIALS = {
  paint: { size: 512, tile: true, draw(g, s, r) {
    g.fillStyle = "#e4ded2"; g.fillRect(0, 0, s, s);
    mottle(g, s, r, 0.05, 3); speckle(g, s, r, 0.025);
  } },
  paintBlue: { size: 512, tile: true, draw(g, s, r) {
    g.fillStyle = "#9fb4c4"; g.fillRect(0, 0, s, s);
    mottle(g, s, r, 0.06, 3); speckle(g, s, r, 0.03);
  } },
  wallpaper: { size: 512, tile: true, draw(g, s, r) {
    g.fillStyle = "#d8cbb0"; g.fillRect(0, 0, s, s);
    const n = 8, c = s / n;
    g.strokeStyle = "#b39f7a"; g.lineWidth = 3;
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++) {
        const x = i * c + c / 2 + (j % 2) * c / 2, y = j * c + c / 2;
        for (const dx of [0, -s]) {
          g.beginPath();
          g.ellipse(x + dx, y, c * 0.18, c * 0.32, 0, 0, Math.PI * 2);
          g.stroke();
          g.beginPath(); g.arc(x + dx, y, c * 0.06, 0, Math.PI * 2); g.fillStyle = "#a08a63"; g.fill();
        }
      }
    mottle(g, s, r, 0.08, 4); speckle(g, s, r, 0.03);
  } },
  woodFloor: { size: 1024, tile: true, draw(g, s, r) {
    const rows = 8, h = s / rows;
    for (let row = 0; row < rows; row++) {
      let x = -r() * s * 0.5;
      while (x < s) {
        const len = s * (0.3 + r() * 0.5);
        const base = [150 + r() * 40, 100 + r() * 25, 60 + r() * 20];
        g.fillStyle = rgb(...base);
        for (const dx of [0, s]) g.fillRect(x - dx, row * h, len, h);
        // Grain.
        for (let k = 0; k < 18; k++) {
          g.strokeStyle = `rgba(70,40,20,${0.08 + r() * 0.12})`;
          g.lineWidth = 1 + r() * 2;
          const yy = row * h + r() * h;
          g.beginPath();
          for (let t = 0; t <= len; t += 16) {
            const px = x + t, py = yy + Math.sin(t / (40 + r() * 10) + k) * 2;
            if (t === 0) g.moveTo(px, py); else g.lineTo(px, py);
          }
          g.stroke();
        }
        g.fillStyle = "rgba(40,25,15,0.8)";
        for (const dx of [0, s]) g.fillRect(x - dx, row * h, 3, h);
        x += len;
      }
      g.fillStyle = "rgba(40,25,15,0.8)";
      g.fillRect(0, row * h, s, 3);
    }
    mottle(g, s, r, 0.12, 4); speckle(g, s, r, 0.04);
  } },
  tiles: { size: 512, tile: true, draw(g, s, r) {
    const n = 4, c = s / n;
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++) {
        g.fillStyle = jitter(r, (i + j) % 2 ? [205, 200, 190] : [120, 128, 132], 0.05);
        g.fillRect(i * c, j * c, c, c);
      }
    g.fillStyle = "#6d6a63";
    for (let i = 0; i < n; i++) { g.fillRect(i * c, 0, 3, s); g.fillRect(0, i * c, s, 3); }
    mottle(g, s, r, 0.1, 4); speckle(g, s, r, 0.08);
  } },
  ceiling: { size: 512, tile: true, draw(g, s, r) {
    g.fillStyle = "#e9e7e1"; g.fillRect(0, 0, s, s);
    g.fillStyle = "rgba(90,90,90,0.35)";
    for (let i = 0; i < 900; i++) g.fillRect(r() * s, r() * s, 1 + r() * 2, 1 + r() * 2);
    g.fillStyle = "#b9b6ae";
    g.fillRect(0, 0, s, 5); g.fillRect(0, 0, 5, s);
    mottle(g, s, r, 0.04, 2);
  } },
  carpet: { size: 512, tile: true, draw(g, s, r) {
    g.fillStyle = "#5a6470"; g.fillRect(0, 0, s, s);
    mottle(g, s, r, 0.15, 8); speckle(g, s, r, 0.2);
  } },
  rug: { size: 1024, tile: false, draw(g, s, r) {
    g.fillStyle = "#7a2f2a"; g.fillRect(0, 0, s, s);
    g.strokeStyle = "#d9b77a"; g.lineWidth = 28; g.strokeRect(50, 50, s - 100, s - 100);
    g.strokeStyle = "#2c3e5c"; g.lineWidth = 14; g.strokeRect(110, 110, s - 220, s - 220);
    g.fillStyle = "#d9b77a";
    g.beginPath(); g.ellipse(s / 2, s / 2, s * 0.25, s * 0.18, 0, 0, Math.PI * 2); g.fill();
    g.fillStyle = "#2c3e5c";
    g.beginPath(); g.ellipse(s / 2, s / 2, s * 0.15, s * 0.1, 0, 0, Math.PI * 2); g.fill();
    for (let i = 0; i < 40; i++) {
      g.fillStyle = pick(r, ["#d9b77a", "#2c3e5c", "#a5542e"]);
      const a = (i / 40) * Math.PI * 2;
      g.beginPath(); g.arc(s / 2 + Math.cos(a) * s * 0.33, s / 2 + Math.sin(a) * s * 0.33, 12, 0, Math.PI * 2); g.fill();
    }
    speckle(g, s, r, 0.25);
  } },
  baseboard: { size: 256, tile: true, draw(g, s, r) {
    g.fillStyle = "#f1efe9"; g.fillRect(0, 0, s, s);
    g.fillStyle = "#c9c5bb"; g.fillRect(0, 0, s, s * 0.15);
    speckle(g, s, r, 0.03);
  } },
  books: { size: 1024, tile: false, draw(g, s, r) {
    g.fillStyle = "#6e4a2c"; g.fillRect(0, 0, s, s);
    const shelves = 5, h = s / shelves;
    for (let k = 0; k < shelves; k++) {
      let x = 20;
      const y1 = (k + 1) * h - 22;
      g.fillStyle = "#2a1c10"; g.fillRect(14, k * h + 10, s - 28, h - 32);
      while (x < s - 30) {
        const w = 14 + r() * 30, bh = h * (0.55 + r() * 0.33);
        if (r() < 0.06) { x += w * 2; continue; }
        const col = pick(r, [[160, 40, 40], [40, 70, 120], [210, 190, 150], [40, 100, 70], [30, 30, 35], [190, 130, 50], [120, 60, 110]]);
        g.fillStyle = jitter(r, col, 0.2);
        g.fillRect(x, y1 - bh, w - 2, bh);
        g.fillStyle = "rgba(255,240,200,0.6)";
        g.fillRect(x + 2, y1 - bh * 0.8, w - 6, 3);
        g.fillRect(x + 2, y1 - bh * 0.25, w - 6, 2);
        x += w;
      }
      g.fillStyle = "#8a6038"; g.fillRect(0, (k + 1) * h - 22, s, 22);
    }
    g.fillStyle = "#8a6038"; g.fillRect(0, 0, 14, s); g.fillRect(s - 14, 0, 14, s); g.fillRect(0, 0, s, 10);
  } },
  wood: { size: 512, tile: true, draw(g, s, r) {
    g.fillStyle = "#9a6a3e"; g.fillRect(0, 0, s, s);
    for (let k = 0; k < 60; k++) {
      g.strokeStyle = `rgba(60,35,15,${0.1 + r() * 0.15})`;
      g.lineWidth = 1 + r() * 3;
      const y = r() * s;
      g.beginPath();
      for (let x = 0; x <= s; x += 8) g.lineTo(x, y + 6 * Math.sin((x / s) * Math.PI * 2 * 2 + k));
      g.stroke();
    }
    mottle(g, s, r, 0.12, 4);
  } },
  door: { size: 512, tile: false, draw(g, s, r) {
    g.fillStyle = "#8d5b34"; g.fillRect(0, 0, s, s);
    for (let k = 0; k < 50; k++) {
      g.strokeStyle = `rgba(50,30,10,${0.1 + r() * 0.1})`;
      const x = r() * s;
      g.beginPath(); g.moveTo(x, 0); g.lineTo(x + 8 * Math.sin(k), s); g.stroke();
    }
    g.strokeStyle = "#5c3a1f"; g.lineWidth = 8;
    g.strokeRect(s * 0.15, s * 0.08, s * 0.7, s * 0.36);
    g.strokeRect(s * 0.15, s * 0.52, s * 0.7, s * 0.4);
    g.fillStyle = "#d9c27a"; g.beginPath(); g.arc(s * 0.82, s * 0.5, 12, 0, Math.PI * 2); g.fill();
    g.fillStyle = "#f4f1ea"; g.fillRect(0, 0, s, 10); g.fillRect(0, 0, 10, s); g.fillRect(s - 10, 0, 10, s);
  } },
  window: { size: 512, tile: false, emissive: 1.0, draw(g, s, r) {
    landscape(g, r, 0, 0, s, s);
    g.fillStyle = "#f4f2ec";
    g.fillRect(0, 0, s, 18); g.fillRect(0, s - 18, s, 18); g.fillRect(0, 0, 18, s); g.fillRect(s - 18, 0, 18, s);
    g.fillRect(s / 2 - 8, 0, 16, s); g.fillRect(0, s / 2 - 8, s, 16);
  } },
  whiteboard: { size: 1024, tile: false, draw(g, s, r) {
    g.fillStyle = "#f6f7f5"; g.fillRect(0, 0, s, s * 0.6);
    g.fillStyle = "#9aa0a6"; g.fillRect(0, s * 0.6, s, s * 0.4);
    g.clearRect(0, s * 0.6, s, s * 0.4);
    g.fillStyle = "#f6f7f5"; g.fillRect(0, 0, s, s);
    for (let k = 0; k < 9; k++) {
      g.strokeStyle = pick(r, ["#1f4fa8", "#222", "#b52a2a", "#21803d"]);
      g.lineWidth = 4;
      g.beginPath();
      let x = 60 + r() * s * 0.6, y = 60 + r() * s * 0.8;
      g.moveTo(x, y);
      for (let i = 0; i < 20; i++) { x += 12 + r() * 14; y += (r() - 0.5) * 26; g.lineTo(x, y); }
      g.stroke();
    }
    g.strokeStyle = "#222"; g.lineWidth = 5;
    g.strokeRect(s * 0.55, s * 0.55, s * 0.3, s * 0.25);
    g.beginPath(); g.arc(s * 0.3, s * 0.7, 90, 0, Math.PI * 1.6); g.stroke();
    textLines(g, r, 80, 80, s * 0.5, 16, 5, "#1f4fa8");
    g.strokeStyle = "#8b9096"; g.lineWidth = 16; g.strokeRect(0, 0, s, s);
  } },
  noticeBoard: { size: 512, tile: false, draw(g, s, r) {
    g.fillStyle = "#b98d5a"; g.fillRect(0, 0, s, s);
    speckle(g, s, r, 0.3);
    for (let i = 0; i < 9; i++) {
      const w = 80 + r() * 80, h = 100 + r() * 70, x = 15 + r() * (s - w - 30), y = 15 + r() * (s - h - 30);
      g.save(); g.translate(x + w / 2, y + h / 2); g.rotate((r() - 0.5) * 0.2);
      g.fillStyle = pick(r, ["#ffffff", "#fff3a8", "#cfe8ff", "#ffd6d6"]);
      g.fillRect(-w / 2, -h / 2, w, h);
      textLines(g, r, -w / 2 + 8, -h / 2 + 10, w - 16, 6, Math.floor(h / 12));
      g.fillStyle = "#c22"; g.beginPath(); g.arc(0, -h / 2 + 6, 5, 0, Math.PI * 2); g.fill();
      g.restore();
    }
    g.strokeStyle = "#6b4a2b"; g.lineWidth = 18; g.strokeRect(0, 0, s, s);
  } },
  curtain: { size: 512, tile: true, draw(g, s, r) {
    g.fillStyle = "#c9b48e"; g.fillRect(0, 0, s, s);
    for (let x = 0; x < s; x += 32) {
      const gr = g.createLinearGradient(x, 0, x + 32, 0);
      gr.addColorStop(0, "rgba(0,0,0,0.18)"); gr.addColorStop(0.5, "rgba(255,255,255,0.12)"); gr.addColorStop(1, "rgba(0,0,0,0.18)");
      g.fillStyle = gr; g.fillRect(x, 0, 32, s);
    }
    g.fillStyle = "rgba(120,80,50,0.35)";
    for (let y = 16; y < s; y += 64) for (let x = 0; x < s; x += 64) { g.beginPath(); g.arc(x + (y % 128 ? 32 : 0), y, 9, 0, Math.PI * 2); g.fill(); }
    speckle(g, s, r, 0.05);
  } },
  fabric: { size: 256, tile: true, draw(g, s, r) {
    g.fillStyle = "#6d7f78"; g.fillRect(0, 0, s, s);
    for (let y = 0; y < s; y += 4) { g.fillStyle = "rgba(0,0,0,0.08)"; g.fillRect(0, y, s, 2); }
    for (let x = 0; x < s; x += 4) { g.fillStyle = "rgba(255,255,255,0.05)"; g.fillRect(x, 0, 2, s); }
    mottle(g, s, r, 0.12, 4); speckle(g, s, r, 0.1);
  } },
  concrete: { size: 1024, tile: true, draw(g, s, r) {
    g.fillStyle = "#9c9a94"; g.fillRect(0, 0, s, s);
    mottle(g, s, r, 0.22, 4, 6); speckle(g, s, r, 0.12);
    g.fillStyle = "rgba(45,45,45,0.6)"; g.fillRect(0, 0, s, 3); g.fillRect(0, 0, 3, s);
    for (let k = 0; k < 10; k++) {
      g.strokeStyle = "rgba(30,30,30,0.18)"; g.lineWidth = 10 + r() * 8;
      g.beginPath(); const y = r() * s; g.moveTo(0, y); g.bezierCurveTo(s / 3, y + (r() - 0.5) * 300, (2 * s) / 3, y + (r() - 0.5) * 300, s, y); g.stroke();
    }
    for (let k = 0; k < 5; k++) {
      g.strokeStyle = "rgba(50,50,50,0.5)"; g.lineWidth = 1.5;
      g.beginPath();
      let x = r() * s, y = r() * s;
      g.moveTo(x, y);
      for (let i = 0; i < 14; i++) { x += (r() - 0.5) * 50; y += (r() - 0.3) * 40; g.lineTo(x, y); }
      g.stroke();
    }
    for (let k = 0; k < 6; k++) {
      g.fillStyle = `rgba(60,55,45,${0.05 + r() * 0.08})`;
      g.beginPath(); g.ellipse(r() * s, r() * s, 30 + r() * 90, 20 + r() * 50, r() * 3, 0, Math.PI * 2); g.fill();
    }
  } },
  concreteWall: { size: 512, tile: true, draw(g, s, r) {
    g.fillStyle = "#b8b4ab"; g.fillRect(0, 0, s, s);
    mottle(g, s, r, 0.12, 3, 5); speckle(g, s, r, 0.06);
    g.fillStyle = "rgba(70,70,70,0.4)";
    g.fillRect(0, 0, s, 2); g.fillRect(0, 0, 2, s);
    g.fillStyle = "rgba(60,60,60,0.5)";
    for (const [x, y] of [[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]]) { g.beginPath(); g.arc(x * s, y * s, 5, 0, Math.PI * 2); g.fill(); }
  } },
  brick: { size: 512, tile: true, draw(g, s, r) {
    g.fillStyle = "#8f8a80"; g.fillRect(0, 0, s, s);
    const rows = 16, h = s / rows, w = s / 4;
    for (let j = 0; j < rows; j++)
      for (let i = -1; i < 4; i++) {
        g.fillStyle = jitter(r, [150, 70, 50], 0.18);
        g.fillRect(i * w + (j % 2) * w / 2 + 3, j * h + 3, w - 6, h - 6);
      }
    mottle(g, s, r, 0.15, 4); speckle(g, s, r, 0.1);
  } },
  asphalt: { size: 1024, tile: true, draw(g, s, r) {
    g.fillStyle = "#4a4b4d"; g.fillRect(0, 0, s, s);
    mottle(g, s, r, 0.18, 4, 6); speckle(g, s, r, 0.35);
    for (let k = 0; k < 4; k++) {
      g.fillStyle = "rgba(20,20,20,0.25)";
      g.beginPath(); g.ellipse(r() * s, r() * s, 40 + r() * 120, 20 + r() * 40, r() * 3, 0, Math.PI * 2); g.fill();
    }
  } },
  sidewalk: { size: 512, tile: true, draw(g, s, r) {
    const n = 4, c = s / n;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { g.fillStyle = jitter(r, [175, 170, 160], 0.06); g.fillRect(i * c, j * c, c, c); }
    g.fillStyle = "#77746d";
    for (let i = 0; i < n; i++) { g.fillRect(i * c, 0, 3, s); g.fillRect(0, i * c, s, 3); }
    mottle(g, s, r, 0.15, 4); speckle(g, s, r, 0.15);
  } },
  marking: { size: 64, tile: true, draw(g, s, r) {
    g.fillStyle = "#e8e6dc"; g.fillRect(0, 0, s, s); speckle(g, s, r, 0.15);
  } },
  facadeA: { size: 1024, tile: true, draw(g, s, r) { facade(g, s, r, [196, 178, 150], "plaster"); } },
  facadeB: { size: 1024, tile: true, draw(g, s, r) { facade(g, s, r, [150, 75, 55], "brick"); } },
  facadeC: { size: 1024, tile: true, draw(g, s, r) { facade(g, s, r, [120, 130, 140], "glass"); } },
  shopfront: { size: 1024, tile: false, draw(g, s, r) {
    g.fillStyle = "#30343a"; g.fillRect(0, 0, s, s);
    g.fillStyle = pick(r, ["#b8322a", "#1f5a8a", "#2d7a4b", "#c9902a"]);
    g.fillRect(0, 0, s, s * 0.22);
    textLines(g, r, s * 0.1, s * 0.07, s * 0.8, 40, 1, "#f5f0e0");
    const glass = g.createLinearGradient(0, s * 0.25, s, s);
    glass.addColorStop(0, "#5f7381"); glass.addColorStop(1, "#22303a");
    g.fillStyle = glass; g.fillRect(s * 0.05, s * 0.28, s * 0.55, s * 0.68);
    g.fillStyle = "#1a1d21"; g.fillRect(s * 0.66, s * 0.3, s * 0.28, s * 0.7);
    for (let i = 0; i < 6; i++) { g.fillStyle = pick(r, ["#d8c9a0", "#a33", "#e8e8e8", "#557"]); g.fillRect(s * (0.08 + i * 0.08), s * (0.65 + r() * 0.1), s * 0.06, s * 0.2); }
    g.strokeStyle = "#ccc"; g.lineWidth = 8; g.strokeRect(s * 0.05, s * 0.28, s * 0.55, s * 0.68);
  } },
  sky: { size: 1024, tile: false, emissive: 1.0, draw(g, s, r) {
    const grad = g.createLinearGradient(0, 0, 0, s);
    grad.addColorStop(0, "#3f73b8"); grad.addColorStop(0.7, "#9cc0e4"); grad.addColorStop(1, "#dfe9f2");
    g.fillStyle = grad; g.fillRect(0, 0, s, s);
    for (let k = 0; k < 40; k++) {
      g.fillStyle = `rgba(255,255,255,${0.2 + r() * 0.4})`;
      const x = r() * s, y = r() * s * 0.7;
      for (let j = 0; j < 6; j++) { g.beginPath(); g.ellipse(x + (r() - 0.5) * 80, y + (r() - 0.5) * 20, 30 + r() * 50, 12 + r() * 16, 0, 0, Math.PI * 2); g.fill(); }
    }
  } },
  leaves: { size: 512, tile: true, draw(g, s, r) {
    g.fillStyle = "#2f5a2a"; g.fillRect(0, 0, s, s);
    for (let i = 0; i < 2500; i++) {
      g.fillStyle = jitter(r, [70, 120, 50], 0.45);
      const x = r() * s, y = r() * s, rad = 3 + r() * 9;
      g.beginPath(); g.ellipse(x, y, rad, rad * 0.6, r() * 3, 0, Math.PI * 2); g.fill();
    }
  } },
  bark: { size: 256, tile: true, draw(g, s, r) {
    g.fillStyle = "#5a4433"; g.fillRect(0, 0, s, s);
    for (let i = 0; i < 80; i++) { g.fillStyle = `rgba(30,20,10,${0.2 + r() * 0.3})`; g.fillRect(r() * s, 0, 2 + r() * 4, s); }
    speckle(g, s, r, 0.2);
  } },
  metal: { size: 256, tile: true, draw(g, s, r) {
    g.fillStyle = "#8f959b"; g.fillRect(0, 0, s, s);
    for (let y = 0; y < s; y++) { g.fillStyle = `rgba(255,255,255,${r() * 0.08})`; g.fillRect(0, y, s, 1); }
    speckle(g, s, r, 0.05);
  } },
  rackFront: { size: 1024, tile: true, draw(g, s, r) {
    // One bay, four levels: pallets of boxes, crates and wrapped loads on
    // orange beams with location labels; blue uprights at the sides.
    g.fillStyle = "#1c1d1f"; g.fillRect(0, 0, s, s);
    const levels = 4, h = s / levels, beam = 26;
    for (let k = 0; k < levels; k++) {
      const floor = (k + 1) * h - beam;
      let x = 30;
      while (x < s - 60) {
        const pw = 150 + r() * 120; // a pallet
        if (r() < 0.1) { x += pw; continue; }
        g.fillStyle = "#a4825a"; g.fillRect(x, floor - 14, pw - 8, 14);
        g.fillStyle = "#3a2c1c"; for (let i = 0; i < 4; i++) g.fillRect(x + 10 + i * (pw - 30) / 3, floor - 11, 12, 11);
        const kind = r();
        let y = floor - 14;
        const top = floor - h + 40 + r() * 40;
        while (y > top + 30) {
          let bx = x;
          const bh = 32 + r() * 50;
          if (y - bh < top) break;
          while (bx < x + pw - 30) {
            const bw = Math.min(x + pw - 8 - bx, 36 + r() * 70);
            const col = kind < 0.6 ? [176, 132, 82] : kind < 0.8 ? [60, 100, 170] : [205, 205, 200];
            g.fillStyle = jitter(r, col, 0.15);
            g.fillRect(bx + 1, y - bh, bw - 2, bh - 2);
            if (kind < 0.6) {
              g.fillStyle = "rgba(225,205,165,0.85)"; g.fillRect(bx + 1, y - bh * 0.55, bw - 2, 5);
              if (r() < 0.7) { g.fillStyle = "#f3f1ea"; g.fillRect(bx + 4, y - bh + 6, Math.min(30, bw - 8), 16); g.fillStyle = "#111"; for (let b = 0; b < 8; b++) g.fillRect(bx + 6 + b * 3, y - bh + 13, 1 + (b % 2), 8); }
              if (r() < 0.4) { g.fillStyle = pick(r, ["#c33", "#246", "#283"]); g.beginPath(); g.arc(bx + bw * 0.7, y - bh * 0.3, Math.min(bw, bh) * 0.15, 0, Math.PI * 2); g.fill(); }
            } else if (kind < 0.8) {
              g.fillStyle = "rgba(0,0,0,0.35)";
              for (let i = 4; i < bw - 8; i += 10) for (let j = 6; j < bh - 8; j += 12) g.fillRect(bx + i, y - bh + j, 5, 6);
            } else {
              g.strokeStyle = "rgba(255,255,255,0.35)"; g.lineWidth = 2;
              for (let i = 0; i < 4; i++) { g.beginPath(); g.moveTo(bx, y - bh + r() * bh); g.lineTo(bx + bw, y - bh + r() * bh); g.stroke(); }
            }
            bx += bw;
          }
          y -= bh;
        }
        x += pw;
      }
      g.fillStyle = "#e07b20"; g.fillRect(0, floor, s, beam);
      for (let lx = 40; lx < s - 40; lx += 128) {
        g.fillStyle = "#f6f2e4"; g.fillRect(lx, floor + 4, 56, 18);
        g.fillStyle = "#111"; for (let b = 0; b < 10; b++) g.fillRect(lx + 30 + b * 2.4, floor + 6, 1 + (b % 2), 14);
        textLines(g, r, lx + 3, floor + 8, 24, 4, 2);
      }
    }
    g.fillStyle = "#2f5fa0"; g.fillRect(0, 0, 26, s); g.fillRect(s - 26, 0, 26, s);
    g.fillStyle = "#1c1d1f"; for (let y = 10; y < s; y += 40) { g.fillRect(8, y, 10, 14); g.fillRect(s - 18, y, 10, 14); }
    mottle(g, s, r, 0.08, 4);
  } },
  cardboard: { size: 256, tile: true, draw(g, s, r) {
    g.fillStyle = "#b08452"; g.fillRect(0, 0, s, s);
    g.fillStyle = "rgba(220,200,160,0.7)"; g.fillRect(0, s * 0.45, s, 20);
    speckle(g, s, r, 0.1); mottle(g, s, r, 0.1, 3);
  } },
  floorLine: { size: 64, tile: true, draw(g, s, r) { g.fillStyle = "#e3c02c"; g.fillRect(0, 0, s, s); speckle(g, s, r, 0.2); } },
  carSide: { size: 1024, tile: false, draw(g, s, r) {
    const col = pick(r, [[180, 30, 30], [30, 60, 120], [220, 220, 215], [40, 40, 45], [140, 140, 145]]);
    g.fillStyle = "#000"; g.fillRect(0, 0, s, s);
    g.clearRect(0, 0, s, s);
    g.fillStyle = "#444"; g.fillRect(0, 0, s, s);
    g.fillStyle = rgb(...col);
    g.beginPath();
    g.moveTo(0, s * 0.55); g.lineTo(s * 0.2, s * 0.5); g.lineTo(s * 0.32, s * 0.12); g.lineTo(s * 0.75, s * 0.12);
    g.lineTo(s * 0.88, s * 0.45); g.lineTo(s, s * 0.5); g.lineTo(s, s * 0.85); g.lineTo(0, s * 0.85); g.fill();
    g.fillStyle = "#26323c";
    g.beginPath(); g.moveTo(s * 0.35, s * 0.18); g.lineTo(s * 0.52, s * 0.18); g.lineTo(s * 0.52, s * 0.45); g.lineTo(s * 0.26, s * 0.45); g.fill();
    g.beginPath(); g.moveTo(s * 0.56, s * 0.18); g.lineTo(s * 0.72, s * 0.18); g.lineTo(s * 0.82, s * 0.45); g.lineTo(s * 0.56, s * 0.45); g.fill();
    g.fillStyle = "#111";
    for (const x of [0.2, 0.8]) { g.beginPath(); g.arc(x * s, s * 0.85, s * 0.12, 0, Math.PI * 2); g.fill(); g.fillStyle = "#999"; g.beginPath(); g.arc(x * s, s * 0.85, s * 0.05, 0, Math.PI * 2); g.fill(); g.fillStyle = "#111"; }
    g.fillStyle = "rgba(0,0,0,0.3)"; g.fillRect(s * 0.53, s * 0.5, 4, s * 0.3);
  } },
  carEnd: { size: 256, tile: false, draw(g, s, r) {
    g.fillStyle = "#555"; g.fillRect(0, 0, s, s);
    g.fillStyle = "#26323c"; g.fillRect(s * 0.15, s * 0.12, s * 0.7, s * 0.3);
    g.fillStyle = "#d33"; g.fillRect(s * 0.05, s * 0.55, s * 0.18, s * 0.08); g.fillRect(s * 0.77, s * 0.55, s * 0.18, s * 0.08);
    g.fillStyle = "#eee"; g.fillRect(s * 0.38, s * 0.62, s * 0.24, s * 0.1);
    g.fillStyle = "#111"; g.fillRect(0, s * 0.85, s, s * 0.15);
  } },
  shirt: { size: 256, tile: true, draw(g, s, r) {
    g.fillStyle = pick(r, ["#2f5f9e", "#a33a33", "#3d7a4f", "#d9c38a", "#444"]); g.fillRect(0, 0, s, s);
    if (r() < 0.5) { g.fillStyle = "rgba(255,255,255,0.35)"; for (let y = 0; y < s; y += 32) g.fillRect(0, y, s, 10); }
    speckle(g, s, r, 0.08);
  } },
  pants: { size: 256, tile: true, draw(g, s, r) { g.fillStyle = pick(r, ["#2a3346", "#3b3b3b", "#6b5a45"]); g.fillRect(0, 0, s, s); speckle(g, s, r, 0.1); } },
  skin: { size: 128, tile: false, draw(g, s, r) {
    g.fillStyle = pick(r, ["#e0b08c", "#a8744f", "#6e4a33"]); g.fillRect(0, 0, s, s);
    g.fillStyle = "#2a1d14"; g.fillRect(0, 0, s, s * 0.3);
    g.fillStyle = "#222"; g.fillRect(s * 0.3, s * 0.45, 8, 8); g.fillRect(s * 0.62, s * 0.45, 8, 8);
  } },
  lamp: { size: 64, tile: false, emissive: 1.6, draw(g, s) { g.fillStyle = "#fffaf0"; g.fillRect(0, 0, s, s); } },
  extinguisher: { size: 256, tile: false, draw(g, s, r) {
    g.fillStyle = "#e4ded2"; g.fillRect(0, 0, s, s);
    g.fillStyle = "#c21f1f"; g.fillRect(s * 0.3, s * 0.2, s * 0.4, s * 0.75);
    g.fillStyle = "#111"; g.fillRect(s * 0.35, s * 0.08, s * 0.3, s * 0.14);
    g.fillStyle = "#fff"; g.fillRect(s * 0.35, s * 0.45, s * 0.3, s * 0.2);
    textLines(g, r, s * 0.37, s * 0.48, s * 0.26, 5, 3);
  } },
  sign: { size: 256, tile: false, emissive: 1.2, draw(g, s, r) {
    g.fillStyle = "#1e8a3c"; g.fillRect(0, 0, s, s);
    g.fillStyle = "#fff"; g.fillRect(s * 0.15, s * 0.3, s * 0.2, s * 0.4);
    g.beginPath(); g.moveTo(s * 0.45, s * 0.3); g.lineTo(s * 0.85, s * 0.5); g.lineTo(s * 0.45, s * 0.7); g.fill();
  } },
  test: { size: 1024, tile: true, draw(g, s, r) {
    // The first version's random shapes, for a texture-rich baseline.
    const base = 90 + r() * 80;
    const grey = (v) => rgb(v, v, v);
    g.fillStyle = grey(base); g.fillRect(0, 0, s, s);
    for (let i = 0; i < 450; i++) {
      const z = Math.exp(Math.log(6) + r() * (Math.log(160) - Math.log(6)));
      const x = r() * s, y = r() * s;
      g.fillStyle = g.strokeStyle = grey(r() * 255);
      const t = r();
      for (const dx of [-s, 0, s]) for (const dy of [-s, 0, s]) {
        g.beginPath();
        if (t < 0.4) g.rect(x + dx, y + dy, z, z * 0.8);
        else if (t < 0.7) g.arc(x + dx, y + dy, z / 2, 0, Math.PI * 2);
        else { g.lineWidth = 1 + z / 12; g.moveTo(x + dx, y + dy); g.lineTo(x + dx + z, y + dy + z * 0.6); g.stroke(); continue; }
        g.fill();
      }
    }
  } },
};

function facade(g, s, r, base, kind) {
  g.fillStyle = rgb(...base); g.fillRect(0, 0, s, s);
  if (kind === "brick") MATERIALS.brick.draw(g, s, r);
  mottle(g, s, r, 0.12, 4);
  // One texture spans 8 m x 8 m: three floors of windows.
  const floors = 3, cols = 4, fh = s / floors, cw = s / cols;
  for (let f = 0; f < floors; f++)
    for (let c = 0; c < cols; c++) {
      const x = c * cw + cw * 0.2, y = f * fh + fh * 0.22, w = cw * 0.6, h = fh * 0.55;
      if (kind === "glass") {
        const gr = g.createLinearGradient(x, y, x + w, y + h);
        gr.addColorStop(0, "#8fb0c8"); gr.addColorStop(1, "#2b3d4d");
        g.fillStyle = gr; g.fillRect(c * cw + 6, f * fh + 6, cw - 12, fh - 12);
        continue;
      }
      g.fillStyle = "#e9e4d8"; g.fillRect(x - 8, y - 8, w + 16, h + 22);
      const gr = g.createLinearGradient(x, y, x, y + h);
      gr.addColorStop(0, r() < 0.3 ? "#c9b48a" : "#4d6170"); gr.addColorStop(1, "#1c252d");
      g.fillStyle = gr; g.fillRect(x, y, w, h);
      g.fillStyle = "#e9e4d8"; g.fillRect(x + w / 2 - 4, y, 8, h); g.fillRect(x, y + h * 0.35, w, 6);
      if (r() < 0.4) { g.fillStyle = jitter(r, [200, 190, 170], 0.2); g.fillRect(x + 4, y + 4, w * 0.3, h - 8); }
    }
}

/** A texture set: canvases by material name, drawn on first use. Several
 * looks of a material are `name#k`. */
export class Materials {
  constructor(seed = 1) {
    this.seed = seed;
    this.list = []; // { name, canvas, emissive, tile }
    this.index = new Map();
  }
  isTile(name) {
    return !!MATERIALS[name.split("#")[0]]?.tile;
  }
  get(name) {
    if (this.index.has(name)) return this.index.get(name);
    const [base, variant = "0"] = name.split("#");
    const m = MATERIALS[base];
    if (!m) throw new Error(`no material ${base}`);
    const c = document.createElement("canvas");
    c.width = c.height = m.size;
    const g = c.getContext("2d", { willReadFrequently: true });
    let h = 0;
    for (const ch of name) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
    m.draw(g, m.size, rng(this.seed * 7919 + h + +variant));
    const i = this.list.length;
    this.list.push({ name, canvas: c, emissive: m.emissive ?? 0, tile: !!m.tile });
    this.index.set(name, i);
    return i;
  }
}

export const POSTERS = {
  poster(g, s, r) {
    if (r() < 0.5) landscape(g, r, 0, 0, s, s);
    else abstractArt(g, r, 0, 0, s, s);
    if (r() < 0.6) {
      g.fillStyle = "rgba(255,255,255,0.85)"; g.fillRect(0, s * 0.78, s, s * 0.22);
      textLines(g, r, s * 0.06, s * 0.82, s * 0.85, 14, 3);
    }
  },
};
MATERIALS.poster = { size: 512, tile: false, draw(g, s, r) { POSTERS.poster(g, s, r); } };
MATERIALS.frame = { size: 512, tile: false, draw(g, s, r) {
  g.fillStyle = "#2a2118"; g.fillRect(0, 0, s, s);
  g.fillStyle = "#f3efe6"; g.fillRect(28, 28, s - 56, s - 56);
  if (r() < 0.5) landscape(g, r, 70, 70, s - 140, s - 140); else abstractArt(g, r, 70, 70, s - 140, s - 140);
} };
