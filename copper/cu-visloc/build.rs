// Copper's structured logging and `#[copper_runtime]` read the log string
// index location (`LOG_INDEX_DIR`) at compile time; `cu29_build` sets it.
fn main() {
    cu29_build::setup();
}
