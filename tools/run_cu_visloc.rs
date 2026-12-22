//! Forward the repository's default run to the standalone Copper workspace.
use std::process::{Command, ExitCode};

fn main() -> std::io::Result<ExitCode> {
    // The root Cargo runs under the benchmark pin. Select Copper's compiler
    // explicitly so the child does not inherit that toolchain.
    let mut cargo = Command::new("rustup");
    cargo
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/copper/cu-visloc"))
        .args([
            "run",
            "1.98.0",
            "cargo",
            "run",
            "--release",
            "--locked",
            "--features",
            "demo",
            "--",
        ])
        .args(std::env::args_os().skip(1));

    // Replace the launcher so terminal signals reach the demo directly.
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        Err(cargo.exec())
    }
    #[cfg(not(unix))]
    {
        Ok(if cargo.status()?.success() {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        })
    }
}
