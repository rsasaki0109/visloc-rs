// Plays the demo to its end in headless Chromium and keeps its result for the
// page's "Show only its result" (web/demo/result.*).
//
// python3 ../wasm/serve.py --root web --port 8787 &
// NODE_PATH=$(npm root -g) node tools/record_result.mjs [http://127.0.0.1:8787/]
import { writeFileSync } from "node:fs";
import { createRequire } from "node:module";

const { chromium } = createRequire(import.meta.url)("playwright");
const browser = await chromium.launch({ args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
const page = await browser.newPage({ viewport: { width: 412, height: 840 } });
page.on("pageerror", (e) => console.error(e.message));
await page.goto(process.argv[2] ?? "http://127.0.0.1:8787/");
await page.waitForFunction(() => crossOriginIsolated && window.demoResult);
await page.click("#b-demo");
await page.waitForSelector("#b-contents", { timeout: 300000 });
await page.waitForTimeout(1500);
await page.click("#b-contents");
await page.click("#b-read"); // downloads the reader's models
await page.waitForFunction(() => window.demoResult(), null, { timeout: 600000, polling: 1000 });
const kept = await page.evaluate(() => window.demoResult());
await browser.close();
const round = (key, v) => (typeof v === "number" ? Math.round(v * 1e4) / 1e4 : v);
const out = (name) => new URL(`../web/demo/${name}`, import.meta.url);
writeFileSync(out("result.json"), JSON.stringify(kept.result, round) + "\n");
writeFileSync(out("result.jpg"), Buffer.from(kept.sheet.split(",")[1], "base64"));
console.log(`${kept.result.pictured.length} products, ${kept.result.words.filter((w) => w.length).length} of ${kept.result.words.length} kinds named`);
