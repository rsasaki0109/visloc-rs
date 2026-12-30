// What the list says about the things of a map: names, numbers, places.
// A thing: { key, name (given by hand, or ""), at: [x, y, z] (its middle, z = 0
// the floor), w, h, yaw, eye: [x, y] it was best seen from, picture }.
// Classes are things.json's.

const COLORS = ["#1f66e5", "#c2571a", "#17803d", "#8a3ab9", "#b3261e", "#0f7c86", "#a07800", "#c22f78", "#4c5bd4", "#5f7a1c"];
export const colorOf = (classes, key) => COLORS[Math.max(0, classes.findIndex((c) => c.key === key)) % COLORS.length];

/** Mapped kinds, the largest groups first, furniture last: [{ key, things }]. */
export function kinds(things, classes) {
  const groups = new Map();
  for (const o of things) groups.set(o.key, [...(groups.get(o.key) ?? []), o]);
  const furniture = (key) => (classes.find((c) => c.key === key)?.furniture ? 1 : 0);
  return [...groups].map(([key, things]) => ({ key, things }))
    .sort((a, b) => furniture(a.key) - furniture(b.key) || b.things.length - a.things.length || (a.key < b.key ? -1 : 1));
}

/** Map thing -> its name; several of a kind get numbers, in the order of the list. */
export function names(things, classes, lang) {
  const out = new Map();
  for (const { key, things: own } of kinds(things, classes)) {
    const word = classes.find((c) => c.key === key)?.[lang] ?? key;
    own.forEach((o, i) => out.set(o, o.name || (own.length > 1 ? `${word} ${i + 1}` : word)));
  }
  return out;
}

const across = (a, b) => Math.hypot(a.at[0] - b.at[0], a.at[1] - b.at[1]);

/** Where a thing is, from the furniture around it: { how: "on" | "by" |
 * "floor", at } or null. */
export function place(o, things, classes) {
  const is = (key) => classes.find((c) => c.key === key);
  if (is(o.key)?.furniture) return null;
  const foot = o.at[2] - o.h / 2;
  const nearest = (list) => list.sort((a, b) => across(a, o) - across(b, o))[0];
  // A table is often seen in part, so what is as high as a table's top and near
  // one counts too.
  const top = foot > 0.5 && foot < 1;
  const table = nearest(things.filter((f) => f.key === "desk" && across(f, o) < Math.max(top ? 1.2 : 0.4, 0.6 * f.w)));
  if (table && foot > 0.35 && foot < 1.6) return { how: "on", at: table };
  if (foot < 0.2) return { how: "floor" };
  const by = nearest(things.filter((f) => is(f.key)?.furniture && across(f, o) < 1.2));
  return by ? { how: "by", at: by } : null;
}

/** The list as a table for spreadsheets. A name that would start a formula
 * there gets an apostrophe. */
export function csv(things, classes, lang, placeText) {
  const word = names(things, classes, lang);
  const cell = (v) => {
    let s = String(v);
    if (typeof v === "string" && /^[=+\-@\t\r]/.test(s)) s = `'${s}`;
    return /[",\n\r]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s;
  };
  const rows = [["name", "kind", "place", "x_m", "y_m", "z_m", "width_m", "height_m"]];
  for (const { key, things: own } of kinds(things, classes)) {
    for (const o of own) rows.push([word.get(o), classes.find((c) => c.key === key)?.[lang] ?? key, placeText(o), ...[...o.at, o.w, o.h].map((v) => Math.round(v * 100) / 100)]);
  }
  return `\ufeff${rows.map((r) => r.map(cell).join(",")).join("\r\n")}\r\n`;
}
