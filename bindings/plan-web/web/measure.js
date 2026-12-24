// Corrects a plan's sizes by walls somebody measured. Walls stand at right
// angles, along the plan's axes: one measured wall scales the whole plan, a
// second one across it scales the two directions apart. The ceiling's height
// stays: its error is another one, and in tests it got worse with the walls'
// scale (docs/floor_plan.md).

/** Shorter walls say too little: a few centimetres are a lot of them. */
export const SHORTEST = 1.5;
/** Beyond this the plan itself, or the wall chosen, is probably wrong. */
export const DOUBTFUL = 0.15;

const long = ([a, b], [x, y]) => Math.hypot(x - a, y - b);

/** The wall `wall` of room `room`: its length and its axis (0 or 1). */
export function wallOf(plan, room, wall) {
  const { outline } = plan.rooms[room], a = outline[wall], b = outline[(wall + 1) % outline.length];
  return { room, wall, length: long(a, b), axis: Math.abs(b[0] - a[0]) >= Math.abs(b[1] - a[1]) ? 0 : 1 };
}

/** Whether a wall can be measured to correct the plan: long enough (or the
 * longest there is), and not a guess. */
export function measurable(plan, room, wall) {
  const { outline, unseen = [] } = plan.rooms[room], { length } = wallOf(plan, room, wall);
  const a = outline[wall], b = outline[(wall + 1) % outline.length];
  const on = (p) => Math.abs(long(a, p) + long(p, b) - length) < 0.02;
  const guessed = unseen.reduce((sum, [x0, y0, x1, y1]) => sum + (on([x0, y0]) && on([x1, y1]) ? long([x0, y0], [x1, y1]) : 0), 0);
  if (guessed > 0.3 * length) return false;
  const longest = Math.max(...plan.rooms.flatMap((r, i) => r.outline.map((_, k) => wallOf(plan, i, k).length)));
  return length >= Math.min(SHORTEST, longest - 1e-6);
}

/** Metres from what somebody typed: "4.52", "4,52", "４．５２", 452 (cm) or
 * 4520 (mm), whichever is near `length`; null if none is. */
export function metres(text, length) {
  const typed = text.normalize("NFKC").trim().replace(",", ".").replace(/\s*(mm|cm|m)$/i, "");
  const value = /^\d+(\.\d+)?$/.test(typed) ? Number(typed) : NaN;
  return [value, value / 100, value / 1000].find((v) => v > length / 2 && v < length * 2) ?? null;
}

/** `measured`: [{ room, wall, axis, length, was }], at most one for each axis. */
export function scales(measured) {
  const of = (axis) => measured.find((m) => m.axis === axis), k = (m) => m.length / m.was;
  const [x, y] = [of(0), of(1)];
  return [x ?? y, y ?? x].map((m) => (m ? k(m) : 1));
}

/** The plan with its walls scaled about its middle. */
export function corrected(plan, measured) {
  const [kx, ky] = scales(measured), all = plan.rooms.flatMap((r) => r.outline);
  if (!all.length || (kx === 1 && ky === 1)) return plan;
  const middle = [0, 1].map((k) => (Math.min(...all.map((p) => p[k])) + Math.max(...all.map((p) => p[k]))) / 2);
  const at = ([x, y]) => [middle[0] + kx * (x - middle[0]), middle[1] + ky * (y - middle[1])];
  const both = ([a, b, x, y]) => [...at([a, b]), ...at([x, y])];
  return {
    ...plan,
    rooms: plan.rooms.map((r) => ({ ...r, area: r.area * kx * ky, outline: r.outline.map(at), unseen: (r.unseen ?? []).map(both) })),
    doors: plan.doors.map(both),
  };
}
