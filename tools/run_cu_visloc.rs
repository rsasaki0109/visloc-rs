//! Forward the repository's default run to the standalone Copper workspace.
use std::process::{Command, ExitCode};

fn main() -> std::io::Result<ExitCode> {
    let mut cargo = Command::new(env!("CARGO"));
    cargo
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/copper/cu-visloc"))
        .args(["run", "--release", "--locked", "--"])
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
