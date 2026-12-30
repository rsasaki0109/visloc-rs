// The recorded example: a real room's video (demo/README.md) with the poses,
// feature tracks and boxes that belong to it. The map is made here, by the
// same mapper and as late as on a phone; tracking and finding things were done
// before.
const LOOK_EVERY = 13; // frames, at least, as a phone's detector would

export class Replay {
  /** `callbacks`: onFrame(id, pose, trackIds, trackXY) for every tracked
   * frame, onLook(id, boxes) with the video still on that frame, onEnd(). */
  constructor(video, callbacks) {
    this.video = video;
    this.callbacks = callbacks;
    this.speed = 1.5;
  }

  async load() {
    if (this.data) return;
    const get = async (file) => {
      const r = await fetch(`demo/${file}`);
      if (!r.ok) throw new Error(`${file}: ${r.status}`);
      return r;
    };
    const [data, tracks] = await Promise.all([get("office.json").then((r) => r.json()), get("office.bin").then((r) => r.arrayBuffer())]);
    // For each frame with tracks: how many, their numbers, x and y in 1/64 px.
    const all = new Uint16Array(tracks);
    this.tracks = [];
    for (let i = 0; i < all.length; ) {
      const n = all[i++];
      this.tracks.push([Uint32Array.from(all.subarray(i, i + n)), Float32Array.from(all.subarray(i + n, i + 3 * n), (v) => v / 64)]);
      i += 3 * n;
    }
    this.data = data;
  }

  get rig() {
    return this.data?.rig;
  }

  async start() {
    await this.load();
    const { video } = this;
    this.next = 0;
    this.frame = -1;
    this.look = -Infinity;
    this.running = true;
    video.srcObject = null;
    video.src = "demo/office.mp4";
    video.onended = () => this.running && this.callbacks.onEnd();
    video.load();
    await new Promise((resolve, reject) => {
      video.onloadeddata = resolve;
      video.onerror = () => reject(new Error("the example's video did not load"));
      if (video.readyState >= 2) resolve();
    });
    video.onerror = null;
    if (!this.running) return;
    this.watch();
    await video.play();
    video.playbackRate = this.speed;
  }

  stop() {
    this.running = false;
    this.video.onended = this.video.onloadeddata = this.video.onerror = null;
    this.video.pause();
    this.video.removeAttribute("src");
  }

  watch() {
    if (!this.running) return;
    const { video } = this, seen = (time) => {
      if (!this.running) return;
      this.advance(Math.min(this.data.poses.length / 7 - 1, Math.round(time * this.data.fps)));
      this.watch();
    };
    if (video.requestVideoFrameCallback) video.requestVideoFrameCallback((_, meta) => seen(meta.mediaTime));
    else requestAnimationFrame(() => seen(video.currentTime));
  }

  /** Hands over everything up to `frame`, which is on screen. */
  advance(frame) {
    if (frame <= this.frame) return;
    this.frame = frame;
    const { every } = this.data;
    for (; this.next * every <= frame && this.next < this.tracks.length; this.next++) {
      this.callbacks.onFrame(this.next * every, this.pose(this.next * every), ...this.tracks[this.next]);
    }
    // Boxes were found in the tracked frames; a frame or two late is no harm.
    const at = frame - (frame % every);
    if (frame - at > 2 || at < this.look + LOOK_EVERY || !this.data.boxes[at]) return;
    this.look = at;
    this.callbacks.onLook(at, this.data.boxes[at]);
  }

  pose(frame) {
    return Float64Array.from(this.data.poses.slice(7 * frame, 7 * frame + 7));
  }

  cameraNow() {
    if (!this.data || this.frame < 0) return null;
    const p = this.pose(this.frame);
    return { q: Array.from(p.subarray(0, 4)), p: Array.from(p.subarray(4)) };
  }
}
