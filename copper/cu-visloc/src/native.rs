//! In-process Rerun viewer. The window owns the main thread and the
//! Copper worker sends Arrow messages directly to the viewer's channel.
use rerun::external::{eframe::egui, re_build_info, re_log_channel, re_viewer};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc,
};

pub fn run(builder: rerun::RecordingStreamBuilder) -> Result<(), Box<dyn std::error::Error>> {
    let (sender, receiver) = re_log_channel::log_channel(re_log_channel::LogSource::Sdk);
    let sink = rerun::sink::CallbackSink::new(move |messages| {
        for message in messages {
            if sender.send(message.clone().into()).is_err() {
                break;
            }
        }
    });
    let sinks: Vec<Box<dyn rerun::sink::LogSink>> = vec![Box::new(sink)];
    let rec = builder.set_sinks(sinks)?;
    let main_thread = rerun::MainThreadToken::i_promise_i_am_on_the_main_thread();
    let runtime = tokio::runtime::Runtime::new()?;
    let handle = re_viewer::AsyncRuntimeHandle::new_native(runtime.handle().clone());
    let (ready, window) = mpsc::channel::<egui::Context>();
    let stop = AtomicBool::new(false);

    std::thread::scope(|scope| {
        // Start the clock only after graphics initialization. If startup
        // fails, dropping the sender also releases this worker.
        let stopping = &stop;
        let worker = scope.spawn(move || {
            let Ok(ctx) = window.recv() else {
                return Ok(());
            };
            super::replay(rec, stopping, true).map_err(|error| {
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                error.to_string()
            })
        });
        let result = re_viewer::run_native_app(
            main_thread,
            Box::new(move |cc| {
                let options = re_viewer::StartupOptions {
                    persist_state: false,
                    hide_welcome_screen: true,
                    check_for_updates_on_startup: Some(false),
                    ..Default::default()
                };
                let mut app = re_viewer::App::new(
                    main_thread,
                    re_build_info::cargo_build_info!(),
                    re_viewer::AppEnvironment::Custom("Copper ADVIO".into()),
                    options,
                    cc,
                    None,
                    handle,
                );
                app.add_log_receiver(receiver);
                ready.send(cc.egui_ctx.clone())?;
                Ok(Box::new(app))
            }),
            None,
        );
        stop.store(true, Ordering::Relaxed);
        worker.join().map_err(|_| "Copper worker panicked")??;
        result?;
        Ok(())
    })
}
