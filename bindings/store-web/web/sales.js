// The store's own sales next to the shelves: reads a CSV of sales by product
// and compares every product's share of sales with its share of the shelves.
// No drawing, and nothing leaves the device.
import { EYE, alike, plain } from "./contents.js";

export const MORE = 1.5, LESS = 0.67; // share of sales over share of shelf
const NUMBER = "product_no_on_map", FACINGS = "facings";

export function decode(buffer) {
  const b = new Uint8Array(buffer);
  if (b[0] === 0xff && b[1] === 0xfe) return new TextDecoder("utf-16le").decode(b);
  if (b[0] === 0xfe && b[1] === 0xff) return new TextDecoder("utf-16be").decode(b);
  try {
    return new TextDecoder("utf-8", { fatal: true }).decode(b);
  } catch {
    return new TextDecoder("shift_jis").decode(b); // what Excel saves in Japan
  }
}

function cells(text) {
  const first = text.replace(/"[^"]*"/g, "").split(/\r?\n/).slice(0, 10).join("\n");
  const delimiter = [",", ";", "\t"].map((d) => [first.split(d).length, d]).sort((a, b) => b[0] - a[0])[0][1];
  const rows = [[]];
  let cell = "", quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c !== '"') cell += c;
      else if (text[i + 1] === '"') cell += text[++i];
      else quoted = false;
    } else if (c === '"' && !cell) quoted = true;
    else if (c === delimiter || c === "\n") {
      rows.at(-1).push(cell.trim());
      cell = "";
      if (c === "\n") rows.push([]);
    } else if (c !== "\r") cell += c;
  }
  rows.at(-1).push(cell.trim());
  return { rows, delimiter };
}

/** "¥1,234", "１２３４円", "▲50", "(50)": a number; anything else: null. */
export function amount(text, delimiter = ",") {
  let s = (text ?? "").normalize("NFKC").replace(/[\s¥\\$€£円個点]|zł|JPY|PLN/gi, "");
  const minus = /^[-−▲△]|^\(.*\)$/.test(s);
  s = s.replace(/^[-−▲△(]|\)$/g, "");
  if (delimiter !== "," && /,\d{1,2}$/.test(s)) s = s.replaceAll(".", "").replace(",", ".");
  s = s.replaceAll(",", "");
  return /^\d*\.?\d+$/.test(s) ? (minus ? -1 : 1) * Number(s) : null;
}

const NOT = /率|比|%|rate|ratio|share|前年|昨年|前月|予算|last|previous|budget|コード|code|単価|price/i;
const KINDS = [
  ["profit", /粗利|利益|profit|margin/i],
  ["units", /数量|点数|個数|販売数|売上数|quantity|qty|units/i],
  ["sales", /売上|販売金額|販売額|金額|sales|revenue|amount|turnover/i],
];

/** { rows: [{ name, number, facings, sales, profit, units }], measures }, or
 * null if no line at the top names the columns. */
export function parse(text) {
  const { rows, delimiter } = cells(text.replace(/^\ufeff/, ""));
  for (let top = 0; top < Math.min(rows.length, 10); top++) {
    const head = rows[top].map((h) => h.normalize("NFKC")), at = {};
    head.forEach((h, i) => {
      if (h === NUMBER) at.number = i;
      else if (h === FACINGS) at.facings = i;
      else if (!NOT.test(h)) {
        const kind = KINDS.find(([, words]) => words.test(h));
        if (kind) at[kind[0]] ??= i;
      }
    });
    const names = [/商品名|品名|product.?name|item.?name/i, /^(名称|商品|name|product|item|description)$/i];
    at.name = names.map((n) => head.findIndex((h) => n.test(h))).find((i) => i >= 0);
    const measures = ["sales", "profit", "units"].filter((k) => at[k] !== undefined);
    if (at.name === undefined || !measures.length) continue;
    const read = rows.slice(top + 1).map((r) => ({
      name: r[at.name] ?? "",
      number: at.number === undefined ? null : amount(r[at.number]),
      facings: at.facings === undefined ? null : amount(r[at.facings]),
      ...Object.fromEntries(measures.map((k) => [k, amount(r[at[k]], delimiter)])),
    })).filter((r) => (r.name || r.number) && !/^(合計|総計|小計|総合計|(sub|grand )?total)$/i.test(r.name.replace(/[\s:：]/g, "")));
    return { rows: read, measures: measures.filter((k) => read.some((r) => r[k] !== null)) };
  }
  return null;
}

/** A sheet to write the sales into: one line per product on the shelves, with
 * the place of its first package (`left`: where each shelf begins). */
export function form(groups, left, nameOf, valueOf = () => ["", ""]) {
  const quote = (v) => {
    let s = String(v);
    if (typeof v !== "number" && /^[=+\-@\t\r]/.test(s)) s = `'${s}`;
    return /[",\n\r]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s;
  };
  const lines = groups.map((own, g) => {
    const p = own[0];
    return [g + 1, nameOf(g), p.face + 1, p.row + 1, +(p.u[0] - left[p.face]).toFixed(2), own.length, +own.reduce((s, q) => s + q.w, 0).toFixed(3), ...valueOf(g, own)];
  });
  return `\ufeff${[[NUMBER, "name", "shelf", "row_from_top", "from_left_m", FACINGS, "width_m", "sales", "profit"], ...lines].map((l) => l.map(quote).join(",")).join("\r\n")}\r\n`;
}

/** Sales against shelves, by the column `measure`. Shares are among what could
 * be matched on both sides. A line belongs to a product by its number on this
 * map, or by the same name; to a word if its name has the word. */
export function compare(rows, measure, groups, nameOf, wordsOf) {
  const lines = rows.filter((r) => r[measure] !== null), sum = (list, f) => list.reduce((s, x) => s + f(x), 0);
  const all = sum(lines, (r) => r[measure]), width = (own) => sum(own, (p) => p.w), whole = sum(groups, width);
  const byName = new Map(), items = [], itemOf = new Map();
  groups.forEach((_, g) => {
    const key = plain(nameOf(g));
    if (key) byName.set(key, [...(byName.get(key) ?? []), g]);
  });
  const add = (gs, value) => {
    let item = itemOf.get(gs[0]);
    if (!item) {
      const own = gs.flatMap((g) => groups[g]);
      items.push((item = { group: gs[0], own, count: own.length, width: width(own), value: 0 }));
      gs.forEach((g) => itemOf.set(g, item));
    }
    item.value += value;
  };
  let wrong = 0;
  for (const r of lines) {
    if (r.number !== null) {
      const g = r.number - 1;
      // A sheet of another walk has other numbers.
      if (groups[g] && (r.facings === null || r.facings === groups[g].length)) add([g], r[measure]);
      else wrong++;
    } else if (byName.has(plain(r.name))) add(byName.get(plain(r.name)), r[measure]);
  }
  const value = sum(items, (i) => i.value), wide = sum(items, (i) => i.width);
  const eye = (p) => (p.v[0] + p.v[1]) / 2 > EYE[0] && (p.v[0] + p.v[1]) / 2 < EYE[1];
  let eyeWidth = 0, eyeValue = 0;
  for (const i of items) {
    i.sales = value > 0 ? i.value / value : 0;
    i.shelf = i.width / wide;
    i.index = i.sales / i.shelf;
    const part = width(i.own.filter(eye));
    i.eye = part > i.width / 2;
    eyeWidth += part / wide;
    eyeValue += value > 0 ? (i.sales * part) / i.width : 0;
  }

  const known = new Map(); // key -> { word, width, count, value }
  let named = 0, sold = 0;
  groups.forEach((own, g) => {
    const mine = new Map(wordsOf(g).map((w) => [plain(w), w]).filter(([k]) => k.length > 1));
    if (mine.size) named += width(own);
    for (const [key, word] of mine) {
      const w = known.get(key) ?? { word, width: 0, count: 0, value: 0 };
      w.width += width(own);
      w.count += own.length;
      known.set(key, w);
    }
  });
  for (const r of lines) {
    const line = plain(r.name), parts = r.name.split(/[\s\u3000・/,()（）]+/).map(plain);
    const has = [...known].filter(([key]) => line.includes(key) || parts.some((p) => alike(p, key)));
    if (has.length) sold += r[measure];
    for (const [, w] of has) w.value += r[measure];
  }
  const words = [...known.values()].filter((w) => w.count > 2 && w.value > 0).map((w) => ({ ...w, shelf: w.width / named, sales: w.value / sold }));
  return {
    items, wrong, eye: { shelf: eyeWidth, sales: eyeValue },
    matched: all > 0 ? value / all : 0, covered: wide / whole,
    more: items.filter((i) => i.index >= MORE).sort((a, b) => b.sales - b.shelf - (a.sales - a.shelf)),
    less: items.filter((i) => i.index <= LESS && i.count > 1).sort((a, b) => b.shelf - b.sales - (a.shelf - a.sales)),
    words: words.sort((a, b) => b.shelf - a.shelf),
  };
}

/** Made-up sales, to try the comparison on the demo. */
export function sample(groups, left, nameOf) {
  let seed = 7;
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  return form(groups, left, nameOf, (_, own) => {
    const sales = Math.round((own.length ** 0.5 * 9000 * Math.exp(1.6 * (random() - 0.5) * 2)) / 10) * 10;
    return [sales, Math.round(sales * (0.15 + 0.25 * random()))];
  });
}
