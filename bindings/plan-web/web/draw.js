// Draws a floor plan as an estate agent would: rooms, wall lengths, areas and
// doors, with the way walked.
const INK = "#22262b", MISSING = "#f08a00", REAL = "#17803d", FLOORS = ["#f6ead3", "#e3edf3", "#e8efdc", "#f3e3e1", "#ebe5f2"];

/** The widest upright box around a point inside the outline: for the label. */
function middle(outline) {
  const xs = outline.map((p) => p[0]), ys = outline.map((p) => p[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  let best = [(x0 + x1) / 2, (y0 + y1) / 2], room = -1;
  const away = ([x, y]) => {
    let inside = false, d = Infinity;
    outline.forEach((a, i) => {
      const b = outline[(i + 1) % outline.length];
      if (a[1] > y !== b[1] > y && x < a[0] + ((y - a[1]) * (b[0] - a[0])) / (b[1] - a[1])) inside = !inside;
      const u = Math.max(0, Math.min(1, ((x - a[0]) * (b[0] - a[0]) + (y - a[1]) * (b[1] - a[1])) / ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2)));
      d = Math.min(d, Math.hypot(x - a[0] - u * (b[0] - a[0]), y - a[1] - u * (b[1] - a[1])));
    });
    return inside ? d : -1;
  };
  for (let i = 1; i < 20; i++) for (let j = 1; j < 20; j++) {
    const p = [x0 + ((x1 - x0) * i) / 20, y0 + ((y1 - y0) * j) / 20], d = away(p);
    if (d > room + 0.05) [best, room] = [p, d];
  }
  return best;
}

/**
 * Fits the plan into w x h (CSS px) of the 2D context `c`. `plan` is
 * plan-worker.js's message; `path` ([x, y]) and `phone` ({ at, facing }) are
 * in its axes, or null. `plan.real`, an outline, is drawn as a thin line. `areaText(m2)` labels rooms; `margins` (px) stay
 * free: top, right, bottom, left. `mark(room, wall)` tells how to write a wall's
 * length: "tap" (it can be tapped), "asked" (its wall in
 * the same colour), "measured", or nothing. `pending(room)` gives a text
 * for a room without sizes yet, or null. Returns the walls on
 * the paper, for finding the one tapped: [{ room, wall, a, b }].
 */
export function drawPlan(c, w, h, plan, { path = null, phone = null, areaText, margins = [30, 40, 30, 40], mark = null, pending = null }) {
  const walls = [];
  c.fillStyle = "#fff";
  c.fillRect(0, 0, w, h);
  const all = [...(plan?.rooms ?? []).flatMap((r) => r.outline), ...(plan?.real ?? []), ...(path ?? []), ...(phone ? [phone.at] : [])];
  if (!all.length) return walls;
  const xs = all.map((p) => p[0]), ys = all.map((p) => p[1]);
  let [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const [top, right, bottom, left] = margins, free = [w - left - right, h - top - bottom];
  // The plan's long side goes along the paper's.
  const turned = x1 - x0 > y1 - y0 !== free[0] > free[1] && Math.abs(x1 - x0 - (y1 - y0)) > 1;
  const spin = ([x, y]) => (turned ? [y, -x] : [x, y]);
  if (turned) [x0, x1, y0, y1] = [y0, y1, -x1, -x0];
  const k = Math.min(free[0] / Math.max(x1 - x0, 3), free[1] / Math.max(y1 - y0, 3));
  const ox = left + (free[0] - k * (x1 - x0)) / 2, oy = top + (free[1] - k * (y1 - y0)) / 2;
  const at = (p) => {
    const [x, y] = spin(p);
    return [ox + k * (x - x0), oy + k * (y1 - y)];
  };
  const trace = (points, close) => {
    c.beginPath();
    points.forEach((p, i) => c[i ? "lineTo" : "moveTo"](...at(p)));
    if (close) c.closePath();
  };
  const wall = Math.max(3, 0.1 * k), font = (px, weight = 400) => (c.font = `${weight} ${px}px system-ui, sans-serif`);
  const rooms = plan?.rooms ?? [];
  c.lineJoin = "miter";
  rooms.forEach((r, i) => {
    trace(r.outline, true);
    c.fillStyle = FLOORS[i % FLOORS.length];
    c.fill();
  });
  c.strokeStyle = INK;
  c.lineWidth = wall;
  for (const r of rooms) {
    trace(r.outline, true);
    c.stroke();
  }
  // Walls that no picture showed yet.
  c.setLineDash([1.6 * wall, wall]);
  for (const [ax, ay, bx, by] of rooms.flatMap((r) => r.unseen ?? [])) {
    trace([[ax, ay], [bx, by]], false);
    c.strokeStyle = "#fff";
    c.lineWidth = 1.2 * wall;
    c.stroke();
    c.strokeStyle = MISSING;
    c.lineWidth = wall;
    c.stroke();
  }
  c.setLineDash([]);
  for (const [ax, ay, bx, by] of plan?.doors ?? []) {
    // The gap, the leaf and its swing.
    const [a, b] = [at([ax, ay]), at([bx, by])], l = Math.hypot(b[0] - a[0], b[1] - a[1]);
    c.strokeStyle = "#fff";
    c.lineWidth = 1.4 * wall;
    c.beginPath();
    c.moveTo(...a);
    c.lineTo(...b);
    c.stroke();
    const angle = Math.atan2(b[1] - a[1], b[0] - a[0]);
    c.strokeStyle = INK;
    c.lineWidth = 1.2;
    c.beginPath();
    c.moveTo(...a);
    c.lineTo(a[0] + l * Math.cos(angle + Math.PI / 2), a[1] + l * Math.sin(angle + Math.PI / 2));
    c.arc(...a, l, angle + Math.PI / 2, angle, true);
    c.stroke();
  }
  if (plan?.real) {
    trace(plan.real, true);
    c.strokeStyle = "#fff";
    c.lineWidth = 4.5;
    c.stroke();
    c.strokeStyle = REAL;
    c.lineWidth = 2.5;
    c.stroke();
  }
  if (path?.length > 1) {
    trace(path, false);
    c.strokeStyle = "rgba(31, 102, 229, 0.45)";
    c.lineWidth = 1.5;
    c.setLineDash([5, 5]);
    c.stroke();
    c.setLineDash([]);
  }
  c.textAlign = "center";
  c.textBaseline = "middle";
  const write = (text, x, y) => {
    if (plan.real) c.strokeText(text, x, y);
    c.fillText(text, x, y);
  };
  for (const [n, r] of rooms.entries()) {
    const wait = pending?.(r);
    c.strokeStyle = FLOORS[n % FLOORS.length];
    c.lineWidth = 5;
    c.lineJoin = "round";
    // Lengths, just inside the walls (the outline is counter-clockwise).
    r.outline.forEach((p, i) => {
      const q = r.outline[(i + 1) % r.outline.length], length = Math.hypot(q[0] - p[0], q[1] - p[1]);
      const [a, b] = [at(p), at(q)], how = mark?.(n, i);
      walls.push({ room: n, wall: i, a, b });
      if (how === "asked") {
        c.save();
        trace([p, q], false);
        c.strokeStyle = "#1f66e5";
        c.lineWidth = 1.4 * wall;
        c.stroke();
        c.restore();
      }
      if (wait || length * k < 34) return;
      const angle = Math.atan2(b[1] - a[1], b[0] - a[0]);
      c.save();
      c.translate((a[0] + b[0]) / 2 + (wall / 2 + 9) * Math.sin(angle), (a[1] + b[1]) / 2 - (wall / 2 + 9) * Math.cos(angle));
      c.rotate(Math.abs(angle) > Math.PI / 2 + 0.01 ? angle + Math.PI : angle);
      font(how ? 13 : 11, how ? 600 : 400);
      c.fillStyle = how === "measured" ? REAL : how ? "#1f66e5" : "#565b63";
      write(`${how === "measured" ? "✓ " : ""}${length.toFixed(2)} m`, 0, 0);
      c.restore();
    });
    const [x, y] = at(middle(r.outline)), lines = wait ? [wait] : areaText(r.area);
    lines.forEach((line, i) => {
      font(i ? 13 : 17, i ? 400 : 600);
      c.fillStyle = INK;
      write(line, x, y + 20 * (i - (lines.length - 1) / 2));
    });
  }
  if (phone) {
    const [x, y] = at(phone.at), [fx, fy] = spin(phone.facing), angle = Math.atan2(-fy, fx);
    c.fillStyle = "rgba(31, 102, 229, 0.18)";
    c.beginPath();
    c.moveTo(x, y);
    c.arc(x, y, 34, angle - 0.36, angle + 0.36);
    c.fill();
    c.fillStyle = "#1f66e5";
    c.strokeStyle = "#fff";
    c.lineWidth = 2;
    c.beginPath();
    c.arc(x, y, 7, 0, 7);
    c.fill();
    c.stroke();
  }
  return walls;
}
