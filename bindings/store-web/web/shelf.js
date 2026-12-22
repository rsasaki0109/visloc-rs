// The screen "what is on the shelves": the store at a glance, and every shelf
// from the front with its products (contents.js), named by what their packages
// say (names-worker.js) or by hand.
import { EYE, describe, empty, group, layOut, shares, table, words } from "./contents.js";

const HUB = "https://huggingface.co/PaddlePaddle/";
const DET = `${HUB}PP-OCRv5_mobile_det_onnx/resolve/e6f4fa85f00e168c862bc462aebca69eef9b3d3d/`;
const REC = `${HUB}PP-OCRv5_mobile_rec_onnx/resolve/ed152b8b495f84de93cda5709d768548a9127622/`;
const FILES = [
  [`${DET}inference.onnx`, "a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d"],
  [`${REC}inference.onnx`, "da72dc72ca4dc220df0dfde68c1dedc31c58d3e76a25871122e5056227d50092"],
  [`${REC}inference.yml`, "5dfeb2777f6d0db8177d8128a8acfcf6e6276dc4ac73ea3bf0dc06d6a5e85d8e"],
];
const READ = 3; // pictures of a product, at most
const SCALE = 230; // px per metre, of the shelf's front

const TEXT = {
  en: {
    all: "Store", shelf: "Shelf", close: "Close", save: "Save as CSV", read: "Read names off the packages (21 MB)", loading: "Loading…", reading: "Reading", again: "Names were read off the packages: about half the products, with mistakes. Tap a name to correct it.",
    terms: "PP-OCRv5 by PaddleOCR (Apache-2.0) from Hugging Face; reads on the phone.", kinds: "kinds", products: "products", gaps: "possible gaps", places: "in several places",
    gapsTitle: "Possible gaps on the shelves", gapsNote: "Empty spots in the middle of a row: sold out, or a product the detector missed. Red in the shelf's picture.", noGaps: "None found.",
    row: (n) => `row ${n}`, from: (m) => `${m.toFixed(1)} m from the left`, wide: (m) => `${Math.round(100 * m)} cm wide`,
    shareTitle: "Share of shelf, by words on the packages", shareNote: "Of the width of all products. Only products whose word could be read count: real shares are higher, and logos that are easy to read come out ahead. Correct the names before comparing brands.", shareNone: "Read the names first.",
    eyeTitle: "At eye and hand level", eyeNote: `${EYE[0] * 100} to ${EYE[1] * 100} cm over the floor, if the phone was held at 1.45 m. Usually the best-selling spot: is it given to what you want to sell?`,
    mostTitle: "Most facings", unnamed: "unnamed", at: "shelves", next: "This shows where things stand, not what they earn. Join the CSV with sales by product to see sales per facing, and which products deserve more room or less.",
    name: "product name", eye: "eye level",
  },
  ja: {
    all: "全体", shelf: "棚", close: "閉じる", save: "CSVで保存", read: "パッケージから商品名を読み取る（21 MB）", loading: "読み込み中…", reading: "読み取り中", again: "商品名はパッケージの文字から自動で読んだものです。読めるのは半分ほどで、間違いもあります。名前をタップすると直せます。",
    terms: "PaddleOCRのPP-OCRv5（Apache-2.0）をHugging Faceから取得します。読み取りはスマホの中で行います。", kinds: "種類", products: "商品", gaps: "欠品の候補", places: "複数の場所",
    gapsTitle: "欠品の候補", gapsNote: "段の途中にある空きです。売り切れか、検出もれの可能性があります。棚の図では赤で示します。", noGaps: "見つかりませんでした。",
    row: (n) => `上から${n}段目`, from: (m) => `左から${m.toFixed(1)} m`, wide: (m) => `幅${Math.round(100 * m)} cm`,
    shareTitle: "棚シェア（パッケージの言葉ごと）", shareNote: "全商品の幅に占める割合です。文字を読めた商品だけを数えるので、実際はこれより多く、読みやすいロゴほど高く出ます。ブランドを比べる前に、商品名を直してください。", shareNone: "先に商品名を読み取ってください。",
    eyeTitle: "目線・手の届きやすい高さの商品", eyeNote: `床から${EYE[0] * 100}〜${EYE[1] * 100} cm（スマホを1.45 mの高さで持ったと仮定）。一般に売れやすい場所です。売りたい商品が置けているか確かめてください。`,
    mostTitle: "陳列数の多い商品", unnamed: "名前なし", at: "棚", next: "ここで分かるのは「どこに何があるか」までで、売上や利益は分かりません。CSVを商品別の売上とつなげると、陳列1つあたりの売上や、場所を増減すべき商品が見えてきます。",
    name: "商品名", eye: "目線の高さ",
  },
};
const T = TEXT[navigator.language?.startsWith("ja") ? "ja" : "en"];

function el(tag, props = {}, ...children) {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...children.filter((c) => c !== null));
  return e;
}

export class Contents {
  constructor(root, onError) {
    this.root = root;
    this.onError = onError;
    this.worker = null;
    this.clear();
  }

  clear() {
    this.root.hidden = true;
    this.map = this.key = null;
    this.run = (this.run ?? 0) + 1; // answers for an earlier map are dropped
    this.typed = new Map(); // group -> name given by hand
    this.words = [];
    this.progress = null;
  }

  /** `map`: { faces, products }; `crops`: every product's picture (a canvas or
   * null); `kept`: { groups (-1: no
   * product), words } if they are known. */
  set(map, crops, kept) {
    this.key = map; // the map as it was given
    const small = el("canvas", { width: 48, height: 72 }), c = small.getContext("2d", { willReadFrequently: true });
    c.imageSmoothingQuality = "high";
    const pixels = crops.map((picture) => {
      if (!picture) return null;
      c.drawImage(picture, 0, 0, 48, 72);
      return c.getImageData(0, 0, 48, 72).data;
    });
    // Bare shelf that the detector took for a product is left out.
    const own = map.products.map((_, i) => i).filter((i) => (kept ? kept.groups[i] >= 0 : !pixels[i] || !empty(pixels[i])));
    map = this.map = { faces: map.faces, products: own.map((i) => ({ ...map.products[i], id: i, crop: crops[i] })) };
    this.layout = layOut(map.faces, map.products);
    const beside = map.products.map((p) => {
      let left = -1;
      map.products.forEach((q, j) => {
        if (q.face === p.face && q.row === p.row && q.u[0] < p.u[0] && (left < 0 || q.u[0] > map.products[left].u[0])) left = j;
      });
      return left;
    });
    const groups = kept ? own.map((i) => kept.groups[i]) : group(own.map((i) => pixels[i] && describe(pixels[i])), beside);
    map.products.forEach((p, i) => (p.group = groups[i]));
    this.groups = [];
    for (const p of map.products) (this.groups[p.group] ??= []).push(p);
    this.words = kept?.words ?? [];
    this.left = map.faces.map((_, k) => Math.min(...map.products.filter((p) => p.face === k).map((p) => p.u[0])));
  }

  open(tab = -1) {
    this.root.hidden = false;
    this.tab = tab;
    this.draw();
  }

  name(g) {
    return this.typed.get(g) ?? (this.words[g] ?? []).join(" ");
  }

  // --- drawing

  draw() {
    const tab = (k, text) => el("button", { textContent: text, className: k === this.tab ? "main" : "", onclick: () => this.open(k) });
    const tabs = el("nav", {}, tab(-1, T.all), ...this.map.faces.map((_, k) => tab(k, `${T.shelf} ${k + 1}`)));
    const body = el("div", { className: "body" }, ...(this.tab < 0 ? this.store() : this.shelf(this.tab)));
    const foot = el("footer", {}, el("button", { textContent: T.save, onclick: () => this.save() }), el("button", { textContent: T.close, onclick: () => (this.root.hidden = true) }));
    this.root.replaceChildren(tabs, body, foot);
    tabs.querySelector(".main")?.scrollIntoView({ inline: "center", block: "nearest" });
  }

  card(title, note, ...rows) {
    return el("section", { className: "card" }, el("b", { textContent: title }), note && el("small", { textContent: note }), ...rows);
  }

  reader() {
    if (this.progress) return el("p", { id: "reading", className: "muted", textContent: this.progress });
    if (this.words.some((w) => w?.length)) return el("small", { id: "read-done", textContent: T.again });
    return el("section", { className: "card" }, el("button", { id: "b-read", className: "main", textContent: T.read, onclick: () => this.readNames() }), el("small", { textContent: T.terms }));
  }

  picture(g) {
    const best = this.groups[g].reduce((a, b) => ((b.crop?.height ?? 0) > (a.crop?.height ?? 0) ? b : a));
    const c = el("canvas", { width: 80, height: 108, className: "thumb" });
    if (best.crop) {
      const k = Math.min(80 / best.crop.width, 108 / best.crop.height), [w, h] = [best.crop.width * k, best.crop.height * k];
      c.getContext("2d").drawImage(best.crop, (80 - w) / 2, (108 - h) / 2, w, h);
    }
    return c;
  }

  item(g, count, detail) {
    const name = el("input", { value: this.name(g), placeholder: T.name, onchange: () => this.typed.set(g, name.value.trim()) });
    name.setAttribute("aria-label", T.name);
    return el("div", { className: "item" }, this.picture(g), el("div", {}, name, el("small", { textContent: detail })), el("b", { textContent: `×${count}` }));
  }

  /** Products as [group, count], most first. */
  count(products) {
    const n = new Map();
    for (const p of products) n.set(p.group, (n.get(p.group) ?? 0) + 1);
    return [...n].sort((a, b) => b[1] - a[1]);
  }

  store() {
    const { products } = this.map;
    const where = (g) => [...new Set(this.groups[g].map((p) => p.face + 1))].sort((a, b) => a - b);
    const gaps = this.layout.flatMap((l, face) => l.gaps.map((g) => ({ ...g, face })));
    const spread = this.groups.filter((own) => new Set(own.map((p) => p.face)).size > 1).length;
    const figure = (n, text) => el("div", {}, el("b", { textContent: n }), el("small", { textContent: text }));
    const parts = shares(products, this.groups.map((_, g) => (this.typed.has(g) ? this.typed.get(g).split(/\s+/).filter(Boolean) : this.words[g] ?? [])));
    const eye = products.filter((p) => (p.v[0] + p.v[1]) / 2 > EYE[0] && (p.v[0] + p.v[1]) / 2 < EYE[1]);
    const items = (list) => list.slice(0, 6).map(([g, n]) => this.item(g, n, `${T.at} ${where(g).join(", ")}`));
    return [
      el("div", { className: "figures" }, figure(products.length, T.products), figure(this.groups.length, T.kinds), figure(gaps.length, T.gaps), figure(spread, T.places)),
      this.reader(),
      this.card(T.gapsTitle, T.gapsNote, ...(gaps.length ? gaps.map((g) => el("button", { className: "link", textContent: `${T.shelf} ${g.face + 1} · ${T.row(g.row + 1)} · ${T.from(g.from - this.left[g.face])} · ${T.wide(g.to - g.from)}`, onclick: () => this.open(g.face) })) : [el("p", { textContent: T.noGaps })])),
      this.card(T.shareTitle, parts.length ? T.shareNote : T.shareNone, ...parts.slice(0, 10).map((s) => {
        const bar = el("i");
        bar.style.width = `${(100 * s.share) / parts[0].share}%`;
        return el("div", { className: "share" }, el("span", { textContent: s.word }), el("span", { className: "bar" }, bar), el("b", { textContent: `${(100 * s.share).toFixed(0)}%` }));
      })),
      this.card(`${T.eyeTitle} (${eye.length})`, T.eyeNote, ...items(this.count(eye))),
      this.card(T.mostTitle, null, ...items(this.count(products))),
      el("p", { className: "muted", textContent: T.next }),
    ];
  }

  shelf(face) {
    const own = this.map.products.filter((p) => p.face === face), { rows, gaps } = this.layout[face], f = this.map.faces[face];
    const [u0, u1] = [this.left[face] - 0.03, Math.max(...own.map((p) => p.u[1])) + 0.03], top = Math.max(f.top, ...own.map((p) => p.v[1])) + 0.03;
    const front = el("canvas", { width: Math.round((u1 - u0) * SCALE * 2), height: Math.round(top * SCALE * 2) });
    front.style.width = `${front.width / 2}px`;
    const c = front.getContext("2d");
    const box = (a, b, low, high) => [(a - u0) * SCALE * 2, (top - high) * SCALE * 2, (b - a) * SCALE * 2, (high - low) * SCALE * 2];
    c.fillStyle = "#e9e9e6";
    c.fillRect(0, 0, front.width, front.height);
    c.fillStyle = "#b9bbbe";
    for (const z of rows) c.fillRect(...box(u0, u1, z - 0.025, z));
    for (const p of own) {
      if (p.crop) c.drawImage(p.crop, ...box(...p.u, ...p.v));
      else {
        c.fillStyle = "#cfcabd";
        c.fillRect(...box(...p.u, ...p.v));
      }
    }
    const tall = own.map((p) => p.h).sort((a, b) => a - b)[own.length >> 1] ?? 0.2;
    c.fillStyle = "rgba(214, 40, 30, 0.3)";
    c.strokeStyle = "#d6281e";
    c.lineWidth = 5;
    for (const g of gaps) {
      const [x, y, w, h] = box(g.from, g.to, g.z, g.z + tall);
      c.fillRect(x, y, w, h);
      c.strokeRect(x + 3, y + 3, w - 6, h - 6);
    }
    const lines = rows.map((z, row) => {
      const line = own.filter((p) => p.row === row);
      if (!line.length) return null;
      const seen = z + tall / 2 > EYE[0] && z + tall / 2 < EYE[1] ? ` · ${T.eye}` : "", holes = gaps.filter((g) => g.row === row).length;
      const first = (g) => Math.min(...line.filter((p) => p.group === g).map((p) => p.u[0]));
      const kinds = this.count(line).sort((a, b) => first(a[0]) - first(b[0]));
      return this.card(`${T.row(row + 1)}${seen}`, `${line.length} ${T.products} · ${kinds.length} ${T.kinds}${holes ? ` · ${T.gaps} ${holes}` : ""}`,
        ...kinds.map(([g, n]) => this.item(g, n, T.from(first(g) - this.left[face]))));
    });
    return [
      el("p", { textContent: `${(f.u[1] - f.u[0]).toFixed(1)} m · ${own.length} ${T.products} · ${this.count(own).length} ${T.kinds} · ${T.gaps} ${gaps.length}` }),
      el("div", { className: "front" }, front),
      this.reader(),
      ...lines,
    ];
  }

  save() {
    const link = el("a", { href: URL.createObjectURL(new Blob([table(this.map.products, this.layout, (g) => this.name(g))], { type: "text/csv" })), download: "store_shelves.csv" });
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 10000);
  }

  // --- names

  async files() {
    const cache = await caches.open("visloc-store");
    return Promise.all(FILES.map(async ([url, sha256]) => {
      const hit = await cache.match(url).catch(() => null);
      if (hit) return hit.arrayBuffer();
      const response = await fetch(url, { referrerPolicy: "no-referrer", credentials: "omit" });
      if (!response.ok) throw new Error(`Hugging Face: ${response.status}`);
      const buffer = await response.arrayBuffer();
      const hash = [...new Uint8Array(await crypto.subtle.digest("SHA-256", buffer))].map((b) => b.toString(16).padStart(2, "0")).join("");
      if (hash !== sha256) throw new Error("the model file is not the expected one");
      await cache.put(url, new Response(buffer.slice(0))).catch(() => {});
      return buffer;
    }));
  }

  ask(message, transfer) {
    return new Promise((resolve, reject) => {
      const done = ({ data: m }) => {
        if (m.id !== message.id) return;
        this.worker.removeEventListener("message", done);
        if (m.type === "error") reject(new Error(m.message));
        else resolve(m);
      };
      this.worker.addEventListener("message", done);
      this.worker.postMessage(message, transfer);
    });
  }

  say(text) {
    this.progress = text;
    const line = document.getElementById("reading");
    if (line && text) line.textContent = text;
    else if (!this.root.hidden) this.draw();
  }

  async readNames() {
    if (this.progress) return;
    const run = this.run;
    this.say(T.loading);
    try {
      if (!this.worker) {
        const [det, rec, yml] = await this.files();
        this.worker = new Worker(new URL("./names-worker.js", import.meta.url), { type: "module" });
        const failed = new Promise((_, reject) => (this.worker.onerror = (e) => reject(new Error(e.message || "the reader did not start"))));
        await Promise.race([failed, this.ask({ type: "load", det, rec, characters: new TextDecoder().decode(yml) }, [det, rec])]);
      }
      const reads = [];
      for (let g = 0; g < this.groups.length; g++) {
        if (run !== this.run) return;
        this.say(`${T.reading} ${g + 1} / ${this.groups.length}`);
        reads[g] = [];
        const own = this.groups[g].filter((p) => p.crop).sort((a, b) => b.crop.height - a.crop.height).slice(0, READ);
        for (const p of own) {
          const image = await createImageBitmap(p.crop);
          reads[g].push(...(await this.ask({ type: "read", id: `${run}/${g}`, image }, [image])).lines);
        }
      }
      if (run !== this.run) return;
      this.words = words(reads);
    } catch (err) {
      this.worker?.terminate();
      this.worker = null;
      if (run === this.run) this.onError(`names: ${err.message ?? err}`);
    }
    if (run === this.run) this.say(null);
  }
}
