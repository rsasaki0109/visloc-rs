// The result card: one picture of a finished splat, the device it was made on
// and how much it took, to paste into a post or a chat. Used by this page and,
// copied by its build.sh, by ../../sfm-web's.

const WIDTH = 1600, HEIGHT = 900;
const FONT = 'Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Hiragino Sans", "Noto Sans JP", sans-serif';
const NAME_KEY = "visloc-result-device";

/** A GPU's name out of WebGL's renderer string, e.g. "NVIDIA GeForce RTX 4070"
 * from "ANGLE (NVIDIA, NVIDIA GeForce RTX 4070 (0x2786) Direct3D11 vs_5_0 ps_5_0, D3D11)". */
export function gpuName(renderer) {
  let name = /^ANGLE \((.*)\)$/.exec(renderer)?.[1] ?? renderer;
  if (name !== renderer) name = name.replace(/^[^,]*, /, "").replace(/, [^,]*$/, "");
  return name
    .replace(/^ANGLE Metal Renderer: /, "")
    .replace(/^Vulkan [\d.]+ \((.*)\)$/, "$1")
    .replace(/ Direct3D.*$/, "")
    .replace(/ \(0x[0-9a-f]+\)/gi, "")
    .replace(/\/PCIe.*$/, "")
    .replace(/, or similar$/, "")
    .replace(/\((R|TM)\)/gi, "")
    .replace(/\s+/g, " ")
    .trim();
}

function webglRenderer() {
  try {
    const gl = document.createElement("canvas").getContext("webgl", { powerPreference: "high-performance" });
    const ext = gl.getExtension("WEBGL_debug_renderer_info");
    const name = gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER);
    gl.getExtension("WEBGL_lose_context")?.loseContext();
    return name || "";
  } catch {
    return "";
  }
}

/** What the browser tells about this device. `name` is a guess to correct. */
export async function describeDevice(name) {
  const ua = navigator.userAgent;
  const ios = /iPhone|iPad|iPod/.test(ua) || (/Macintosh/.test(ua) && navigator.maxTouchPoints > 1);
  const system = ios ? "iOS" : /Android/.test(ua) ? "Android" : /Windows/.test(ua) ? "Windows" : /Macintosh/.test(ua) ? "macOS" : /CrOS/.test(ua) ? "ChromeOS" : /Linux/.test(ua) ? "Linux" : "";
  const [, browser, version] = /(Edg|Firefox|FxiOS|CriOS|Chrome)\w*\/(\d+)/.exec(/Edg\w*\/\d+/.exec(ua)?.[0] ?? ua) ?? (/Version\/[\d.]+.*Safari/.test(ua) ? [, "Safari", /Version\/(\d+)/.exec(ua)[1]] : [, "", ""]);
  const label = { Edg: "Edge", FxiOS: "Firefox", CriOS: "Chrome" }[browser] ?? browser;
  // The splat trains on WebGPU's adapter; WebGL has the fuller name, but may
  // run on a laptop's other GPU.
  let gpu = gpuName(webglRenderer());
  try {
    const info = (await navigator.gpu.requestAdapter({ powerPreference: "high-performance" })).info;
    if (info.vendor && !gpu.toLowerCase().includes(info.vendor.toLowerCase())) gpu = info.description || [info.vendor, info.architecture].filter(Boolean).join(" ");
  } catch {
    // WebGL's name has to do.
  }
  const memory = navigator.deviceMemory;
  return {
    name: name || (ios ? (/iPad|Macintosh/.test(ua) ? "iPad" : "iPhone") : system ? `${system} ${system === "Android" ? "phone" : "PC"}` : "This device"),
    gpu,
    // iOS reports neither; browsers cap the memory they tell.
    cpu: ios ? "" : [navigator.hardwareConcurrency && `${navigator.hardwareConcurrency} CPU threads`, memory && `${memory} GB RAM${memory >= 8 ? " or more" : ""}`].filter(Boolean).join(" · "),
    browser: [label && `${label} ${version}`, system].filter(Boolean).join(" · "),
  };
}

/** Seconds as "31 s" or "2 min 5 s". */
export function duration(ms) {
  const s = Math.round(ms / 1000);
  return s < 100 ? `${s} s` : `${Math.floor(s / 60)} min ${s % 60} s`;
}

function fit(g, text, x, y, width, size, weight, colour) {
  g.fillStyle = colour;
  do g.font = `${weight} ${size}px ${FONT}`;
  while (g.measureText(text).width > width && --size > 16);
  g.fillText(text, x, y, width);
}

/** Draws the card. `picture` is the splat (an ImageData or null), `rows` are
 * `[label, value]`. */
export function drawCard(canvas, { picture, device, headline, rows, url }) {
  canvas.width = WIDTH;
  canvas.height = HEIGHT;
  const g = canvas.getContext("2d");
  g.fillStyle = "#0e1012";
  g.fillRect(0, 0, WIDTH, HEIGHT);
  let left = 0;
  if (picture) {
    left = picture.width > picture.height ? 860 : 640;
    const whole = document.createElement("canvas");
    whole.width = picture.width;
    whole.height = picture.height;
    whole.getContext("2d").putImageData(picture, 0, 0);
    // object-fit: cover
    const s = Math.max(left / picture.width, HEIGHT / picture.height);
    const [w, h] = [left / s, HEIGHT / s];
    g.imageSmoothingQuality = "high";
    g.drawImage(whole, (picture.width - w) / 2, (picture.height - h) / 2, w, h, 0, 0, left, HEIGHT);
  }
  const x = left + 56, width = WIDTH - x - 56;
  fit(g, "3D Gaussian Splatting in the browser", x, 92, width, 30, 500, "#9aa3ac");
  fit(g, headline, x, 172, width, 66, 700, "#e8eae6");
  fit(g, device.name, x, 270, width, 46, 700, "#e0835c");
  let y = 270;
  for (const line of [device.gpu, device.cpu, device.browser]) {
    if (line && line !== device.name) fit(g, line, x, (y += 44), width, 30, 400, "#e8eae6");
  }
  y += 36;
  const step = Math.min(92, (HEIGHT - 90 - y) / rows.length);
  for (const [label, value] of rows) {
    g.fillStyle = "#343a41";
    g.fillRect(x, y, width, 2);
    fit(g, label, x, y + 0.4 * step, width, 24, 500, "#9aa3ac");
    fit(g, value, x, y + 0.82 * step, width, 34, 600, "#e8eae6");
    y += step;
  }
  fit(g, url, x, HEIGHT - 40, width, 27, 500, "#e0835c");
}

const STYLE = `
.result-card { box-sizing:border-box; width:min(94vw, 900px); max-width:none; max-height:94dvh; padding:14px; border:1px solid #343a41; border-radius:14px;
  background:#181b1f; color:#e8eae6; font:15px ${FONT}; }
.result-card::backdrop { background:rgba(0,0,0,.7); }
.result-card img { display:block; width:100%; aspect-ratio:${WIDTH}/${HEIGHT}; border-radius:8px; -webkit-touch-callout:default; -webkit-user-select:auto; user-select:auto; }
.result-card label { display:grid; gap:5px; margin-top:12px; font-size:13px; color:#9aa3ac; }
.result-card input { box-sizing:border-box; width:100%; padding:10px; border:1px solid #343a41; border-radius:8px; background:#0e1012; color:#e8eae6; font:16px ${FONT}; }
.result-card div { display:flex; gap:8px; margin-top:12px; }
.result-card button { flex:1; padding:12px 4px; border:1px solid #343a41; border-radius:10px; background:#23272c; color:#e8eae6; font:600 14px ${FONT}; cursor:pointer; }
.result-card button[hidden] { display:none; }`;

/** Shows the card with a field for the device's name and buttons to share,
 * copy and save it. `card` is as `drawCard`'s. */
export function showCard(card) {
  document.querySelector(".result-card")?.remove();
  const dialog = document.createElement("dialog");
  dialog.className = "result-card";
  dialog.innerHTML = `<style>${STYLE}</style><img alt="The result card">
    <label>Device (the browser does not tell it exactly: correct it here)<input maxlength="60" autocomplete="off"></label>
    <div><button data-do="share" hidden>Share</button><button data-do="copy" hidden>Copy picture</button><button data-do="save">Save picture</button><button data-do="close">Close</button></div>`;
  const [img, input] = [dialog.querySelector("img"), dialog.querySelector("input")];
  const button = (name) => dialog.querySelector(`[data-do=${name}]`);
  const canvas = document.createElement("canvas");
  let remembered = null;
  try {
    remembered = localStorage.getItem(NAME_KEY);
  } catch {
    // Private browsing: the name is not kept.
  }
  const guess = card.device.name;
  input.value = remembered || guess;
  let file = null, drawing = 0;
  const draw = async () => {
    const mine = ++drawing;
    drawCard(canvas, { ...card, device: { ...card.device, name: input.value.trim() || guess } });
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
    if (mine !== drawing) return;
    // Ready before a tap: sharing and copying must start right in it.
    file = new File([blob], "splat-result.png", { type: "image/png" });
    URL.revokeObjectURL(img.src);
    img.src = URL.createObjectURL(blob);
    button("share").hidden = !navigator.canShare?.({ files: [file] });
    button("copy").hidden = !(navigator.clipboard?.write && self.ClipboardItem);
  };
  input.oninput = () => {
    try {
      const name = input.value.trim();
      if (name && name !== guess) localStorage.setItem(NAME_KEY, name);
      else localStorage.removeItem(NAME_KEY);
    } catch {
      // as above
    }
    draw();
  };
  button("share").onclick = () => navigator.share({ files: [file] }).catch(() => {}); // or dismissed
  button("copy").onclick = async () => {
    const b = button("copy");
    try {
      await navigator.clipboard.write([new ClipboardItem({ "image/png": file })]);
      b.textContent = "Copied";
    } catch {
      b.textContent = "Not allowed: save it";
    }
    setTimeout(() => (b.textContent = "Copy picture"), 2000);
  };
  button("save").onclick = () => {
    const a = document.createElement("a");
    a.href = img.src;
    a.download = file.name;
    a.click();
  };
  button("close").onclick = () => dialog.close();
  dialog.onclose = () => {
    URL.revokeObjectURL(img.src);
    dialog.remove();
  };
  document.body.append(dialog);
  dialog.showModal();
  input.blur(); // no keyboard over the card on a phone
  return draw();
}
