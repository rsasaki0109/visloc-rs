//! Watch a splat train from a browser.
//!
//! [`LiveView::start`] opens a small HTTP server (standard library only) on
//! its own threads. The page it serves has an orbit camera. Each time the
//! camera moves, the page asks for a frame. Between two training steps,
//! [`LiveView::poll`] renders the latest request with the trainer's own
//! renderer and sends it back as a JPEG. One request is in flight at a
//! time, and at most one frame is rendered per `min_interval`, so the
//! viewer costs training a bounded share of the GPU, and nothing while no
//! page is open.
//!
//! The renderer has a fixed size, so frames are rendered at the training
//! resolution and downscaled to `preview_width` on the CPU.
//!
//! Routes: `/` (the page), `/status` (JSON: stage, step, loss, gaussians),
//! `/history` (JSON: the loss and gaussian count by step, for the page's
//! charts; [`HISTORY_LEN`] points at most, thinned evenly as a run grows;
//! and the held-out PSNRs given to [`LiveView::add_eval`]),
//! `/cameras` (JSON: the training cameras, to start from and step
//! through), and `/frame?r=r00,..,r22&t=tx,ty,tz&zoom=z` (a JPEG of the
//! world-to-camera pose `x_cam = R x + t`, COLMAP's convention).
//!
//! A program can also take commands from the page
//! ([`LiveView::enable_commands`]): `POST /api/<name>` with a JSON body
//! becomes a [`Command`] that the program takes with
//! [`LiveView::take_command`] and answers with [`LiveView::reply`]. The
//! request must carry the header `X-Visloc-Studio: 1`, which a page from
//! another origin cannot send without a CORS preflight this server never
//! grants, and its `Host` must name the loopback address when the server
//! is bound there, so another website cannot drive it through the browser.
//!
//! The server listens where it is told, 127.0.0.1 by default in the
//! examples. Over SSH, forward the port (`ssh -L 8090:127.0.0.1:8090 host`).
//! It only renders and reports progress: it reads no files and starts
//! nothing.

use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use nalgebra::{Matrix3, Vector3};
use visloc_gsplat_core::camera::{CameraView, PinholeCamera};
use visloc_gsplat_core::Image;

const PAGE: &str = include_str!("live_view.html");
/// How long a `/frame` request waits for the trainer before giving up.
const FRAME_TIMEOUT: Duration = Duration::from_secs(20);
/// Largest request head accepted.
const MAX_HEAD: usize = 16 * 1024;
/// Largest command body accepted.
const MAX_BODY: usize = 64 * 1024;
/// How long a command waits for the program's reply.
const COMMAND_TIMEOUT: Duration = Duration::from_secs(300);
/// Most points `/history` keeps.
pub const HISTORY_LEN: usize = 512;

/// The loss and gaussian count by step, thinned to [`HISTORY_LEN`] points.
#[derive(Debug, Default)]
struct History {
    /// (step, loss, gaussians), steps increasing.
    points: Vec<(usize, f32, usize)>,
    /// New points at least this many steps apart (grows as the history
    /// is thinned).
    stride: usize,
    /// (step, held-out PSNR), steps increasing; the oldest dropped past
    /// [`HISTORY_LEN`].
    evals: Vec<(usize, f32)>,
}

impl History {
    fn record(&mut self, s: &LiveStatus) {
        let Some(loss) = s.loss.filter(|l| l.is_finite()) else {
            return;
        };
        match self.points.last() {
            // A new run: start over.
            Some(&(last, ..)) if s.step < last => {
                self.points.clear();
                self.stride = 0;
                self.evals.retain(|e| e.0 <= s.step);
            }
            // The same step, or a loss the program has not updated since
            // (it reports one per window, the step more often).
            Some(&(last, l, _)) if s.step == last || l.to_bits() == loss.to_bits() => return,
            _ => {}
        }
        let stride = self.stride.max(1);
        if let Some(&(last, ..)) = self.points.last() {
            if s.step - last < stride {
                return;
            }
        }
        self.points.push((s.step, loss, s.gaussians));
        if self.points.len() >= HISTORY_LEN {
            // Every other point.
            let mut i = 0;
            self.points.retain(|_| {
                i += 1;
                i % 2 == 1
            });
            // New points no closer than the kept ones.
            self.stride = self
                .points
                .windows(2)
                .map(|w| w[1].0 - w[0].0)
                .min()
                .unwrap_or(1);
        }
    }

    fn record_eval(&mut self, step: usize, psnr: f32) {
        if !psnr.is_finite() {
            return;
        }
        // A new run, or the same step again: drop what it replaces.
        self.evals.retain(|e| e.0 < step);
        self.evals.push((step, psnr));
        if self.evals.len() > HISTORY_LEN {
            self.evals.remove(0);
        }
    }

    fn json(&self) -> String {
        let col = |f: &dyn Fn(&(usize, f32, usize)) -> String| {
            self.points.iter().map(f).collect::<Vec<_>>().join(",")
        };
        let evals = |f: &dyn Fn(&(usize, f32)) -> String| {
            self.evals.iter().map(f).collect::<Vec<_>>().join(",")
        };
        format!(
            "{{\"step\":[{}],\"loss\":[{}],\"gaussians\":[{}],\"eval_step\":[{}],\"eval_psnr\":[{}]}}",
            col(&|p| p.0.to_string()),
            col(&|p| p.1.to_string()),
            col(&|p| p.2.to_string()),
            evals(&|e| e.0.to_string()),
            evals(&|e| e.1.to_string())
        )
    }
}

/// Options for [`LiveView::start`].
#[derive(Debug, Clone)]
pub struct LiveViewConfig {
    /// Frames wider than this are box-downscaled before encoding.
    pub preview_width: u32,
    /// At most one frame per this interval of training time.
    pub min_interval: Duration,
    /// JPEG quality, 1..=100.
    pub jpeg_quality: u8,
}

impl Default for LiveViewConfig {
    fn default() -> Self {
        Self {
            preview_width: 960,
            min_interval: Duration::from_millis(100),
            jpeg_quality: 85,
        }
    }
}

/// What the page shows about the run.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LiveStatus {
    /// What the program is doing, e.g. `sfm`, `training`, `meshing`, `done`.
    pub stage: String,
    pub step: usize,
    pub total_steps: usize,
    /// Mean training loss over the last reported window.
    pub loss: Option<f32>,
    pub gaussians: usize,
    /// Seconds since training started.
    pub elapsed_s: f64,
    /// Whether the page should offer its editing panel.
    pub editable: bool,
}

/// A command from the page: `POST /api/<name>` with a JSON `body`.
#[derive(Debug, Clone, PartialEq)]
pub struct Command {
    pub id: u64,
    pub name: String,
    pub body: String,
}

#[derive(Debug, Clone, Copy)]
struct Request {
    id: u64,
    rotation: Matrix3<f32>,
    translation: Vector3<f32>,
    zoom: f32,
}

#[derive(Default)]
struct State {
    status: LiveStatus,
    history: History,
    /// Whether the trainer can render (frames wait otherwise).
    rendering: bool,
    cameras_json: String,
    next_id: u64,
    request: Option<Request>,
    /// The latest frame: the request id it answers and the JPEG.
    frame: Option<(u64, Arc<Vec<u8>>)>,
    commands_enabled: bool,
    commands: std::collections::VecDeque<Command>,
    /// Replies by command id: HTTP status code and JSON body.
    replies: std::collections::HashMap<u64, (u16, String)>,
}

struct Shared {
    state: Mutex<State>,
    cond: Condvar,
    /// Set when a request is waiting, so `poll` skips the lock otherwise.
    wanted: AtomicBool,
}

impl Shared {
    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The training side of the viewer. See the module docs.
pub struct LiveView {
    shared: Arc<Shared>,
    addr: SocketAddr,
    cfg: LiveViewConfig,
    camera: Option<PinholeCamera>,
    last_render: Option<Instant>,
}

impl LiveView {
    /// Bind `addr` (e.g. `127.0.0.1:8090`) and start serving.
    pub fn start(addr: &str, cfg: LiveViewConfig) -> io::Result<Self> {
        let listener = TcpListener::bind(addr)?;
        let addr = listener.local_addr()?;
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                cameras_json: "{\"cameras\":[]}".into(),
                ..State::default()
            }),
            cond: Condvar::new(),
            wanted: AtomicBool::new(false),
        });
        let s = Arc::clone(&shared);
        std::thread::Builder::new()
            .name("live-view".into())
            .spawn(move || {
                for stream in listener.incoming().flatten() {
                    let s = Arc::clone(&s);
                    let _ = std::thread::Builder::new()
                        .name("live-view-conn".into())
                        .spawn(move || {
                            let _ = handle(stream, &s);
                        });
                }
            })?;
        Ok(Self {
            shared,
            addr,
            cfg,
            camera: None,
            last_render: None,
        })
    }

    /// The address actually bound (useful with port 0).
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Give the page the training cameras. The first one's intrinsics are
    /// used for every frame (the renderer's size). Rendering is enabled from
    /// here on, until [`LiveView::stop_rendering`].
    pub fn set_cameras<'a>(&mut self, views: impl IntoIterator<Item = (&'a str, &'a CameraView)>) {
        let mut json = String::from("{\"cameras\":[");
        let mut first = None;
        for (i, (name, v)) in views.into_iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            first.get_or_insert(v.camera);
            let r = &v.rotation;
            json.push_str(&format!(
                "{{\"name\":{},\"r\":[{},{},{},{},{},{},{},{},{}],\"t\":[{},{},{}]}}",
                json_string(name),
                r[(0, 0)],
                r[(0, 1)],
                r[(0, 2)],
                r[(1, 0)],
                r[(1, 1)],
                r[(1, 2)],
                r[(2, 0)],
                r[(2, 1)],
                r[(2, 2)],
                v.translation.x,
                v.translation.y,
                v.translation.z
            ));
        }
        json.push(']');
        if let Some(c) = first {
            json.push_str(&format!(
                ",\"width\":{},\"height\":{},\"fx\":{},\"fy\":{},\"cx\":{},\"cy\":{}",
                c.width, c.height, c.fx, c.fy, c.cx, c.cy
            ));
        }
        json.push('}');
        self.camera = first;
        let mut st = self.shared.lock();
        st.cameras_json = json;
        st.rendering = first.is_some();
    }

    /// Stop answering frames (e.g. the trainer is about to be dropped). The
    /// last frame stays on the page and waiting requests are released.
    pub fn stop_rendering(&mut self) {
        let mut st = self.shared.lock();
        st.rendering = false;
        st.request = None;
        self.shared.wanted.store(false, Ordering::Release);
        self.shared.cond.notify_all();
    }

    /// Update what the page shows.
    pub fn set_status(&self, status: LiveStatus) {
        let mut st = self.shared.lock();
        st.history.record(&status);
        st.status = status;
    }

    /// Add a held-out PSNR (dB) at `step` to the page's charts. A step at or
    /// before an earlier one replaces the PSNRs from there on (a new run).
    pub fn add_eval(&self, step: usize, psnr: f64) {
        self.shared.lock().history.record_eval(step, psnr as f32);
    }

    /// Change only the stage.
    pub fn set_stage(&self, stage: &str) {
        self.shared.lock().status.stage = stage.to_string();
    }

    /// Accept `POST /api/<name>` commands from the page (see the module
    /// docs).
    pub fn enable_commands(&self) {
        self.shared.lock().commands_enabled = true;
    }

    /// The oldest command waiting, if any. Answer it with [`LiveView::reply`].
    pub fn take_command(&self) -> Option<Command> {
        self.shared.lock().commands.pop_front()
    }

    /// Answer a command with an HTTP status (200, 400, ...) and a JSON body.
    pub fn reply(&self, id: u64, status: u16, json: String) {
        let mut st = self.shared.lock();
        st.replies.insert(id, (status, json));
        self.shared.cond.notify_all();
    }

    /// Whether a page is waiting for a frame.
    pub fn wanted(&self) -> bool {
        self.shared.wanted.load(Ordering::Acquire)
    }

    /// Call between training steps. If a frame is wanted and the interval
    /// has passed, render it with `render` and hand it to the page. Returns
    /// whether a frame was rendered.
    pub fn poll(&mut self, render: impl FnOnce(&CameraView) -> Image) -> bool {
        if !self.wanted() {
            return false;
        }
        if self
            .last_render
            .is_some_and(|t| t.elapsed() < self.cfg.min_interval)
        {
            return false;
        }
        let Some(cam) = self.camera else {
            return false;
        };
        let req = {
            let mut st = self.shared.lock();
            self.shared.wanted.store(false, Ordering::Release);
            match st.request.take() {
                Some(r) if st.rendering => r,
                _ => return false,
            }
        };
        let mut camera = cam;
        camera.fx *= req.zoom;
        camera.fy *= req.zoom;
        let view = CameraView::new(req.rotation, req.translation, camera);
        let img = render(&view);
        let jpeg = encode_jpeg(&img, self.cfg.preview_width, self.cfg.jpeg_quality);
        self.last_render = Some(Instant::now());
        let mut st = self.shared.lock();
        st.frame = Some((req.id, Arc::new(jpeg)));
        self.shared.cond.notify_all();
        true
    }
}

impl Drop for LiveView {
    fn drop(&mut self) {
        self.stop_rendering();
    }
}

/// A `--viewer` argument as a bind address: a bare port means
/// `127.0.0.1:PORT`, anything else is used as given (`0.0.0.0:8090`).
pub fn viewer_addr(arg: &str) -> String {
    if arg.parse::<u16>().is_ok() {
        format!("127.0.0.1:{arg}")
    } else {
        arg.to_string()
    }
}

/// Box-downscale by the smallest integer factor that fits `max_width`, then
/// encode as JPEG. An empty image gives an empty vector.
pub fn encode_jpeg(img: &Image, max_width: u32, quality: u8) -> Vec<u8> {
    let (w, h) = (img.width as usize, img.height as usize);
    if w == 0 || h == 0 || img.rgb.len() != w * h {
        return Vec::new();
    }
    let k = (w as u32).div_ceil(max_width.max(1)).max(1) as usize;
    let (ow, oh) = ((w / k).max(1), (h / k).max(1));
    let mut out = vec![0u8; ow * oh * 3];
    for y in 0..oh {
        for x in 0..ow {
            let mut acc = [0.0f32; 3];
            let mut n = 0.0f32;
            for yy in y * k..((y + 1) * k).min(h) {
                for xx in x * k..((x + 1) * k).min(w) {
                    let p = img.rgb[yy * w + xx];
                    for c in 0..3 {
                        acc[c] += p[c];
                    }
                    n += 1.0;
                }
            }
            for c in 0..3 {
                let v = acc[c] / n.max(1.0);
                out[(y * ow + x) * 3 + c] = (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        }
    }
    let mut bytes = Vec::new();
    let enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, quality.clamp(1, 100));
    if image::ImageEncoder::write_image(
        enc,
        &out,
        ow as u32,
        oh as u32,
        image::ExtendedColorType::Rgb8,
    )
    .is_err()
    {
        return Vec::new();
    }
    bytes
}

fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_number(v: f64) -> String {
    if v.is_finite() {
        format!("{v}")
    } else {
        "null".into()
    }
}

fn status_json(st: &State) -> String {
    let s = &st.status;
    format!(
        "{{\"stage\":{},\"step\":{},\"total_steps\":{},\"loss\":{},\"gaussians\":{},\"elapsed_s\":{},\"rendering\":{},\"editable\":{},\"commands\":{}}}",
        json_string(&s.stage),
        s.step,
        s.total_steps,
        s.loss
            .filter(|l| l.is_finite())
            .map_or("null".into(), |l| l.to_string()),
        s.gaussians,
        json_number(s.elapsed_s),
        st.rendering,
        s.editable && st.commands_enabled,
        st.commands_enabled
    )
}

/// Parse `r=9 floats&t=3 floats[&zoom=z]` into a request (without an id).
fn parse_pose(query: &str) -> Option<(Matrix3<f32>, Vector3<f32>, f32)> {
    let mut r = None;
    let mut t = None;
    let mut zoom = 1.0f32;
    for pair in query.split('&') {
        let (k, v) = pair.split_once('=')?;
        let nums = || -> Option<Vec<f32>> {
            v.split(',')
                .map(|x| x.parse::<f32>().ok().filter(|x| x.is_finite()))
                .collect()
        };
        match k {
            "r" => r = nums().filter(|n| n.len() == 9),
            "t" => t = nums().filter(|n| n.len() == 3),
            "zoom" => zoom = v.parse().ok().filter(|z: &f32| z.is_finite() && *z > 0.0)?,
            _ => {}
        }
    }
    let r = r?;
    let t = t?;
    let m = Matrix3::from_row_slice(&r);
    // A rotation: orthonormal rows, determinant +1 (loosely; the page sends
    // float text).
    let err = (m * m.transpose() - Matrix3::identity()).norm();
    if err > 1e-3 || m.determinant() < 0.0 {
        return None;
    }
    Some((m, Vector3::new(t[0], t[1], t[2]), zoom.clamp(0.05, 50.0)))
}

fn handle(mut stream: TcpStream, shared: &Shared) -> io::Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    let mut head = Vec::new();
    let mut buf = [0u8; 2048];
    while !head.windows(4).any(|w| w == b"\r\n\r\n") {
        let n = stream.read(&mut buf)?;
        if n == 0 {
            return Ok(());
        }
        head.extend_from_slice(&buf[..n]);
        if head.len() > MAX_HEAD {
            return respond(
                &mut stream,
                "431 Request Header Fields Too Large",
                "text/plain",
                b"",
            );
        }
    }
    let line = String::from_utf8_lossy(&head);
    let mut parts = line.lines().next().unwrap_or("").split_whitespace();
    let (method, target) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
    if method == "POST" {
        let (path, _) = target.split_once('?').unwrap_or((target, ""));
        return handle_command(&mut stream, shared, &head, path);
    }
    if method != "GET" {
        return respond(
            &mut stream,
            "405 Method Not Allowed",
            "text/plain",
            b"GET only",
        );
    }
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    match path {
        "/" | "/index.html" => respond(
            &mut stream,
            "200 OK",
            "text/html; charset=utf-8",
            PAGE.as_bytes(),
        ),
        "/status" => {
            let body = status_json(&shared.lock());
            respond(&mut stream, "200 OK", "application/json", body.as_bytes())
        }
        "/history" => {
            let body = shared.lock().history.json();
            respond(&mut stream, "200 OK", "application/json", body.as_bytes())
        }
        "/cameras" => {
            let body = shared.lock().cameras_json.clone();
            respond(&mut stream, "200 OK", "application/json", body.as_bytes())
        }
        "/frame" => {
            let Some((rotation, translation, zoom)) = parse_pose(query) else {
                return respond(
                    &mut stream,
                    "400 Bad Request",
                    "text/plain",
                    b"r=9 floats (a rotation)&t=3 floats[&zoom=z]",
                );
            };
            let jpeg = wait_frame(shared, rotation, translation, zoom);
            match jpeg {
                Some(j) if !j.is_empty() => respond(&mut stream, "200 OK", "image/jpeg", &j),
                _ => respond(
                    &mut stream,
                    "503 Service Unavailable",
                    "text/plain",
                    b"not rendering now",
                ),
            }
        }
        _ => respond(&mut stream, "404 Not Found", "text/plain", b"not found"),
    }
}

/// The value of a header (case-insensitive name) in a request head.
fn header<'a>(head: &'a str, name: &str) -> Option<&'a str> {
    head.split("\r\n").skip(1).find_map(|l| {
        let (k, v) = l.split_once(':')?;
        k.trim().eq_ignore_ascii_case(name).then(|| v.trim())
    })
}

/// `POST /api/<name>`: queue a command and wait for the program's reply.
fn handle_command(
    stream: &mut TcpStream,
    shared: &Shared,
    raw: &[u8],
    path: &str,
) -> io::Result<()> {
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map_or(raw.len(), |p| p + 4);
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let Some(name) = path
        .strip_prefix("/api/")
        .filter(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'))
    else {
        return respond(stream, "404 Not Found", "text/plain", b"not found");
    };
    if !shared.lock().commands_enabled {
        return respond(stream, "404 Not Found", "text/plain", b"no commands here");
    }
    if header(&head, "x-visloc-studio") != Some("1") {
        return respond(
            stream,
            "403 Forbidden",
            "text/plain",
            b"X-Visloc-Studio: 1 required",
        );
    }
    // Against DNS rebinding: a loopback server answers loopback names only.
    if let Ok(local) = stream.local_addr() {
        if local.ip().is_loopback() {
            let host = header(&head, "host").unwrap_or("");
            let hostname = host.rsplit_once(':').map_or(host, |(h, _)| h);
            if !matches!(hostname, "127.0.0.1" | "localhost" | "[::1]") {
                return respond(stream, "403 Forbidden", "text/plain", b"bad Host");
            }
        }
    }
    let len: usize = header(&head, "content-length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    if len > MAX_BODY {
        return respond(stream, "413 Payload Too Large", "text/plain", b"");
    }
    let mut body = raw[split..].to_vec();
    let mut buf = [0u8; 4096];
    while body.len() < len {
        let n = stream.read(&mut buf)?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&buf[..n]);
    }
    body.truncate(len);
    let Ok(body) = String::from_utf8(body) else {
        return respond(
            stream,
            "400 Bad Request",
            "text/plain",
            b"body is not UTF-8",
        );
    };
    let mut st = shared.lock();
    st.next_id += 1;
    let id = st.next_id;
    st.commands.push_back(Command {
        id,
        name: name.to_string(),
        body,
    });
    let deadline = Instant::now() + COMMAND_TIMEOUT;
    loop {
        if let Some((code, json)) = st.replies.remove(&id) {
            drop(st);
            let status = match code {
                200 => "200 OK",
                400 => "400 Bad Request",
                404 => "404 Not Found",
                _ => "500 Internal Server Error",
            };
            return respond(stream, status, "application/json", json.as_bytes());
        }
        let now = Instant::now();
        if now >= deadline {
            st.commands.retain(|c| c.id != id);
            drop(st);
            return respond(stream, "504 Gateway Timeout", "text/plain", b"no reply");
        }
        st = shared
            .cond
            .wait_timeout(st, deadline - now)
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
}

/// Queue a request (replacing any older one) and wait for a frame that
/// answers it or a newer one.
fn wait_frame(
    shared: &Shared,
    rotation: Matrix3<f32>,
    translation: Vector3<f32>,
    zoom: f32,
) -> Option<Arc<Vec<u8>>> {
    let mut st = shared.lock();
    if !st.rendering {
        return None;
    }
    st.next_id += 1;
    let id = st.next_id;
    st.request = Some(Request {
        id,
        rotation,
        translation,
        zoom,
    });
    shared.wanted.store(true, Ordering::Release);
    let deadline = Instant::now() + FRAME_TIMEOUT;
    loop {
        if let Some((fid, jpeg)) = &st.frame {
            if *fid >= id {
                return Some(Arc::clone(jpeg));
            }
        }
        if !st.rendering {
            return None;
        }
        let now = Instant::now();
        if now >= deadline {
            return None;
        }
        st = shared
            .cond
            .wait_timeout(st, deadline - now)
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
}

fn respond(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
) -> io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    )?;
    stream.write_all(body)?;
    stream.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::BufRead;

    fn get(addr: SocketAddr, path: &str) -> (String, Vec<u8>) {
        let mut s = TcpStream::connect(addr).unwrap();
        write!(s, "GET {path} HTTP/1.1\r\nHost: x\r\n\r\n").unwrap();
        let mut r = io::BufReader::new(s);
        let mut status = String::new();
        r.read_line(&mut status).unwrap();
        let mut len = 0usize;
        loop {
            let mut l = String::new();
            r.read_line(&mut l).unwrap();
            if l == "\r\n" {
                break;
            }
            if let Some(v) = l.to_ascii_lowercase().strip_prefix("content-length:") {
                len = v.trim().parse().unwrap();
            }
        }
        let mut body = vec![0u8; len];
        r.read_exact(&mut body).unwrap();
        (status.trim().to_string(), body)
    }

    fn view() -> CameraView {
        CameraView::new(
            Matrix3::identity(),
            Vector3::new(0.0, 0.0, 2.0),
            PinholeCamera::new(64, 48, 50.0, 50.0, 32.0, 24.0),
        )
    }

    fn at(step: usize, loss: Option<f32>) -> LiveStatus {
        LiveStatus {
            stage: "training".into(),
            step,
            total_steps: 30_000,
            loss,
            gaussians: step * 10,
            ..Default::default()
        }
    }

    #[test]
    fn history_thins_evenly_and_restarts() {
        let mut h = History::default();
        h.record(&at(0, None)); // no loss yet: nothing
        for step in (1..=30_000).step_by(10) {
            h.record(&at(step, Some(1.0 / step as f32)));
            h.record(&at(step, Some(0.0))); // the same step twice: kept once
            h.record(&at(step + 5, Some(1.0 / step as f32))); // loss not updated: skipped
        }
        let n = h.points.len();
        assert!(n < HISTORY_LEN && n > HISTORY_LEN / 4, "{n}");
        assert_eq!(h.points[0], (1, 1.0, 10));
        assert!(h.points.windows(2).all(|w| w[0].0 < w[1].0));
        // Spacing stays even: no gap more than twice the smallest.
        let gaps: Vec<usize> = h.points.windows(2).map(|w| w[1].0 - w[0].0).collect();
        let (lo, hi) = (gaps.iter().min().unwrap(), gaps.iter().max().unwrap());
        assert!(hi <= &(2 * lo), "{lo} {hi}");
        // Infinite losses are skipped; going back in steps starts over.
        h.record(&at(40_000, Some(f32::NAN)));
        h.record(&at(5, Some(0.5)));
        assert_eq!(h.points, vec![(5, 0.5, 50)]);
        h.record_eval(1000, 21.5);
        h.record_eval(2000, f64::NAN as f32); // skipped
        h.record_eval(2000, 23.25);
        h.record_eval(2000, 23.5); // the same step: replaced
        assert_eq!(h.evals, vec![(1000, 21.5), (2000, 23.5)]);
        assert_eq!(
            h.json(),
            "{\"step\":[5],\"loss\":[0.5],\"gaussians\":[50],\"eval_step\":[1000,2000],\"eval_psnr\":[21.5,23.5]}"
        );
        // A run restarting before them drops them.
        h.record(&at(100, Some(0.4)));
        h.record(&at(3, Some(0.6)));
        assert!(h.evals.is_empty());
    }

    #[test]
    fn serves_history() {
        let lv = LiveView::start("127.0.0.1:0", LiveViewConfig::default()).unwrap();
        let (status, body) = get(lv.addr(), "/history");
        assert!(status.contains("200"), "{status}");
        assert_eq!(
            body,
            b"{\"step\":[],\"loss\":[],\"gaussians\":[],\"eval_step\":[],\"eval_psnr\":[]}"
        );
        lv.set_status(at(100, Some(0.25)));
        lv.set_status(at(200, Some(0.125)));
        lv.add_eval(200, 20.5);
        let (_, body) = get(lv.addr(), "/history");
        assert!(String::from_utf8(body)
            .unwrap()
            .ends_with("\"eval_step\":[200],\"eval_psnr\":[20.5]}"));
        lv.add_eval(200, f64::INFINITY); // not a number to chart: ignored
        let (_, body) = get(lv.addr(), "/history");
        assert_eq!(
            String::from_utf8(body).unwrap(),
            "{\"step\":[100,200],\"loss\":[0.25,0.125],\"gaussians\":[1000,2000],\"eval_step\":[200],\"eval_psnr\":[20.5]}"
        );
    }

    #[test]
    fn serves_page_status_cameras_and_frames() {
        let mut lv = LiveView::start("127.0.0.1:0", LiveViewConfig::default()).unwrap();
        let addr = lv.addr();
        let (s, body) = get(addr, "/");
        assert!(s.contains("200"), "{s}");
        assert!(String::from_utf8_lossy(&body).contains("<canvas") || !body.is_empty());

        // Before cameras are set, frames are refused at once.
        let (s, _) = get(addr, "/frame?r=1,0,0,0,1,0,0,0,1&t=0,0,1");
        assert!(s.contains("503"), "{s}");

        let v = view();
        lv.set_cameras([("img \"1\".jpg", &v)]);
        lv.set_status(LiveStatus {
            stage: "training".into(),
            step: 10,
            total_steps: 100,
            loss: Some(0.25),
            gaussians: 5,
            elapsed_s: 1.5,
            editable: false,
        });
        let (_, body) = get(addr, "/status");
        let text = String::from_utf8(body).unwrap();
        assert!(
            text.contains("\"step\":10") && text.contains("\"loss\":0.25"),
            "{text}"
        );
        let (_, body) = get(addr, "/cameras");
        let text = String::from_utf8(body).unwrap();
        assert!(
            text.contains(r#""name":"img \"1\".jpg""#) && text.contains("\"width\":64"),
            "{text}"
        );

        // A frame request is answered by the training loop's poll.
        let client =
            std::thread::spawn(move || get(addr, "/frame?r=1,0,0,0,1,0,0,0,1&t=0,0,3&zoom=2"));
        let mut seen = None;
        let t0 = Instant::now();
        while seen.is_none() && t0.elapsed() < Duration::from_secs(5) {
            lv.poll(|v| {
                seen = Some((v.translation.z, v.camera.fx));
                Image {
                    width: v.camera.width,
                    height: v.camera.height,
                    rgb: vec![[1.0, 0.5, 0.0]; (v.camera.width * v.camera.height) as usize],
                }
            });
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(seen, Some((3.0, 100.0)));
        let (s, body) = client.join().unwrap();
        assert!(s.contains("200"), "{s}");
        assert_eq!(&body[..2], &[0xFF, 0xD8], "a JPEG");

        // Not a rotation, and unknown routes.
        let (s, _) = get(addr, "/frame?r=2,0,0,0,1,0,0,0,1&t=0,0,1");
        assert!(s.contains("400"), "{s}");
        let (s, _) = get(addr, "/../etc/passwd");
        assert!(s.contains("404"), "{s}");

        // After stop_rendering, frames are refused again.
        lv.stop_rendering();
        let (s, _) = get(addr, "/frame?r=1,0,0,0,1,0,0,0,1&t=0,0,1");
        assert!(s.contains("503"), "{s}");
    }

    fn post(addr: SocketAddr, path: &str, headers: &str, body: &str) -> (String, Vec<u8>) {
        let mut s = TcpStream::connect(addr).unwrap();
        write!(
            s,
            "POST {path} HTTP/1.1\r\n{headers}Content-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        read_response(s)
    }

    fn read_response(s: TcpStream) -> (String, Vec<u8>) {
        let mut r = io::BufReader::new(s);
        let mut status = String::new();
        r.read_line(&mut status).unwrap();
        let mut len = 0usize;
        loop {
            let mut l = String::new();
            r.read_line(&mut l).unwrap();
            if l == "\r\n" {
                break;
            }
            if let Some(v) = l.to_ascii_lowercase().strip_prefix("content-length:") {
                len = v.trim().parse().unwrap();
            }
        }
        let mut body = vec![0u8; len];
        r.read_exact(&mut body).unwrap();
        (status.trim().to_string(), body)
    }

    #[test]
    fn commands_need_the_header_and_a_loopback_host() {
        let lv = LiveView::start("127.0.0.1:0", LiveViewConfig::default()).unwrap();
        let addr = lv.addr();
        let ok = "Host: 127.0.0.1\r\nX-Visloc-Studio: 1\r\n";
        // Off until enabled.
        assert!(post(addr, "/api/edit", ok, "{}").0.contains("404"));
        lv.enable_commands();
        assert!(post(addr, "/api/edit", "Host: 127.0.0.1\r\n", "{}")
            .0
            .contains("403"));
        assert!(post(
            addr,
            "/api/edit",
            "Host: evil.example:80\r\nX-Visloc-Studio: 1\r\n",
            "{}"
        )
        .0
        .contains("403"));
        assert!(post(addr, "/api/../x", ok, "{}").0.contains("404"));
        let client = std::thread::spawn(move || post(addr, "/api/echo", ok, "{\"a\":1}"));
        let t0 = Instant::now();
        let cmd = loop {
            if let Some(c) = lv.take_command() {
                break c;
            }
            assert!(t0.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(2));
        };
        assert_eq!(
            (cmd.name.as_str(), cmd.body.as_str()),
            ("echo", "{\"a\":1}")
        );
        lv.reply(cmd.id, 200, "{\"ok\":true}".into());
        let (s, body) = client.join().unwrap();
        assert!(s.contains("200"), "{s}");
        assert_eq!(body, b"{\"ok\":true}");
    }

    #[test]
    fn viewer_addr_defaults_to_loopback() {
        assert_eq!(viewer_addr("8090"), "127.0.0.1:8090");
        assert_eq!(viewer_addr("0.0.0.0:9000"), "0.0.0.0:9000");
    }

    #[test]
    fn jpeg_downscales_to_the_preview_width() {
        let img = Image {
            width: 1000,
            height: 500,
            rgb: vec![[0.2, 0.4, 0.6]; 500_000],
        };
        let jpeg = encode_jpeg(&img, 300, 80);
        let decoded = image::load_from_memory(&jpeg).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (250, 125));
    }
}
