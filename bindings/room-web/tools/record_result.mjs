// Plays the page's example to its end and keeps the last screen for "See the
// result": web/demo/result.json. Needs Playwright.
//
//   node tools/record_result.mjs http://localhost:8000/
import fs from "node:fs";
import { createRequire } from "node:module";

const { chromium } = createRequire(import.meta.url)("playwright");
const [url = "http://localhost:8000/", out = new URL("../web/demo/result.json", import.meta.url).pathname] = process.argv.slice(2);
const browser = await chromium.launch({ args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
page.on("pageerror", (e) => console.error(e.message));
// At half the speed no frame is left out.
await page.goto(`${url}?speed=${process.env.SPEED ?? 0.5}`);
await page.waitForTimeout(3000);
await page.click("#b-demo");
const result = await (await page.waitForFunction(() => window.demoResult(), null, { timeout: 600000, polling: 1000 })).jsonValue();
fs.writeFileSync(out, JSON.stringify(result));
console.log(`${result.things.length} things, ${(fs.statSync(out).size / 1e6).toFixed(2)} MB`);
await browser.close();
