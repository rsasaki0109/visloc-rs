"""Draws frames of a page in headless Chromium (Node with Playwright)."""
import functools
import http.server
import json
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor

DRIVER = """
const { chromium } = require(process.env.PLAYWRIGHT || 'playwright');
(async () => {
  const [url, w, h, frames] = JSON.parse(process.argv[1]);
  const browser = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const page = await browser.newPage({ viewport: { width: w, height: h } });
  page.on('pageerror', (e) => { console.error(String(e)); process.exit(1); });
  await page.goto(url);
  await page.waitForFunction(() => window.ready, null, { timeout: 60000 });
  for (const i of frames) {
    const png = await page.evaluate(async (i) => {
      drawFrame(i);
      return document.querySelector('canvas').toDataURL('image/png').split(',')[1];
    }, i);
    const data = Buffer.from(png, 'base64'), head = Buffer.alloc(8);
    head.writeUInt32LE(i, 0); head.writeUInt32LE(data.length, 4);
    if (!process.stdout.write(Buffer.concat([head, data]))) await new Promise((r) => process.stdout.once('drain', r));
  }
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


def render(page, work, three, size, frames, save, workers=4):
    """Serve `work` (its scene.json and pictures) with `page` and three.js, and
    call `save(i, png)` with the picture of every frame i in `frames`."""
    shutil.copy(page, work / "index.html")
    for name in ("three.module.js", "three.core.js"):
        shutil.copy(three.with_name(name), work / name)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(work)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/index.html"
    frames = list(frames)

    def run(part):
        process = subprocess.Popen(["node", "-e", DRIVER, json.dumps([url, *size, part])], stdout=subprocess.PIPE)
        for _ in part:
            head = process.stdout.read(8)
            if len(head) < 8:
                raise RuntimeError("the browser stopped early")
            save(int.from_bytes(head[:4], "little"), process.stdout.read(int.from_bytes(head[4:], "little")))
        process.wait()

    workers = max(1, min(workers, len(frames)))
    size_ = -(-len(frames) // workers)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(run, [frames[k:k + size_] for k in range(0, len(frames), size_)]))
    server.shutdown()
