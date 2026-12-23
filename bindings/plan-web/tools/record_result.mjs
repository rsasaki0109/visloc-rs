// Plays a demo (room or home) to its end in headless Chromium and keeps its
// result for the page's "Show only its result" (web/demo/*/result.json).
//
// python3 ../wasm/serve.py --root web --port 8787 &
// NODE_PATH=$(npm root -g) node tools/record_result.mjs room [http://127.0.0.1:8787/]
import { writeFileSync } from "node:fs";
import { createRequire } from "node:module";

const { chromium } = createRequire(import.meta.url)("playwright");
const browser = await chromium.launch({ args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
const page = await browser.newPage({ viewport: { width: 412, height: 840 } });
page.on("pageerror", (e) => console.error(e.message));
const name = process.argv[2] === "home" ? "home" : "room";
await page.goto(`${process.argv[3] ?? "http://127.0.0.1:8787/"}?demo=${name}`);
await page.waitForFunction(() => crossOriginIsolated && window.demoResult);
await page.click("#b-demo");
await page.waitForFunction(() => window.demoResult(), null, { timeout: 600000, polling: 1000 });
await page.waitForTimeout(1500);
const kept = await page.evaluate(() => window.demoResult());
await browser.close();
const round = (key, v) => (typeof v === "number" ? Math.round(v * 1e4) / 1e4 : v);
writeFileSync(new URL(`../web/demo/${name}/result.json`, import.meta.url), JSON.stringify(kept, round) + "\n");
console.log(`${kept.rooms.length} rooms, ${kept.rooms.reduce((sum, r) => sum + r.area, 0).toFixed(1)} m2`);
