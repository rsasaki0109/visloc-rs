//! A slow step (SIFT and PnP, a neural detector) on its own thread, so that
//! it does not hold up the Copper graph's cycle: [`LatestWorker`].

use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::Mutex;
use std::thread::JoinHandle;

/// Runs one job at a time on its own thread. A job offered while the
/// worker is busy waits, and a newer offer replaces it (the waiting job is
/// *superseded*): the worker always takes the newest job, and the results
/// come back in the order the jobs were taken.
pub struct LatestWorker<J, R> {
    tx: Option<SyncSender<J>>,
    /// In a `Mutex` only to make the owner `Sync` (cu29's `reflect` feature
    /// needs it); reached through `get_mut`, never locked.
    rx: Mutex<Receiver<R>>,
    handle: Option<JoinHandle<()>>,
    waiting: Option<J>,
    superseded: u64,
}

impl<J: Send + 'static, R: Send + 'static> LatestWorker<J, R> {
    /// Starts the thread, which runs `work` on each job taken.
    pub fn spawn(
        name: &str,
        mut work: impl FnMut(J) -> R + Send + 'static,
    ) -> std::io::Result<Self> {
        // A rendezvous channel: a job is handed over only while the worker
        // waits for one, so at most one job is in flight.
        let (tx, jobs) = mpsc::sync_channel::<J>(0);
        let (result_tx, rx) = mpsc::channel();
        let handle = std::thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                for job in jobs {
                    if result_tx.send(work(job)).is_err() {
                        return;
                    }
                }
            })?;
        Ok(Self {
            tx: Some(tx),
            rx: Mutex::new(rx),
            handle: Some(handle),
            waiting: None,
            superseded: 0,
        })
    }

    /// Offers a job: handed over now if the worker is idle, else it waits
    /// in place of any job already waiting.
    pub fn offer(&mut self, job: J) {
        // The waiting job first, if the worker has become idle since.
        self.hand_over();
        if self.waiting.replace(job).is_some() {
            self.superseded += 1;
        }
        self.hand_over();
    }

    /// The results finished so far; hands the waiting job over if the
    /// worker has become idle.
    pub fn poll(&mut self) -> Vec<R> {
        let results = self.collect();
        self.hand_over();
        results
    }

    /// Runs the waiting job too, then stops the thread and returns every
    /// result not yet polled (end of a recording; tests).
    pub fn finish(&mut self) -> Vec<R> {
        if let (Some(job), Some(tx)) = (self.waiting.take(), self.tx.as_ref()) {
            let _ = tx.send(job);
        }
        self.stop();
        self.collect()
    }

    /// Jobs replaced while waiting.
    pub const fn superseded(&self) -> u64 {
        self.superseded
    }

    /// Whether a job waits for the worker.
    pub const fn has_waiting(&self) -> bool {
        self.waiting.is_some()
    }

    fn hand_over(&mut self) {
        let (Some(job), Some(tx)) = (self.waiting.take(), self.tx.as_ref()) else {
            return;
        };
        match tx.try_send(job) {
            Ok(()) => {}
            // Busy: keep waiting.
            Err(TrySendError::Full(job)) => self.waiting = Some(job),
            // The worker is gone (it panicked): the job is dropped.
            Err(TrySendError::Disconnected(_)) => {}
        }
    }
}

impl<J, R> LatestWorker<J, R> {
    fn collect(&mut self) -> Vec<R> {
        let rx = self.rx.get_mut().unwrap_or_else(|e| e.into_inner());
        rx.try_iter().collect()
    }

    fn stop(&mut self) {
        self.tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl<J, R> Drop for LatestWorker<J, R> {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};

    #[test]
    fn takes_the_newest_job_while_busy_and_keeps_the_order() {
        let gate = Arc::new(Barrier::new(2));
        let worker_gate = Arc::clone(&gate);
        let mut worker = LatestWorker::spawn("test", move |job: u32| {
            if job == 0 {
                // Hold the first job until the test has offered the others.
                worker_gate.wait();
            }
            job * 10
        })
        .unwrap();
        worker.offer(0);
        // Wait until the worker has job 0 (the rendezvous handed it over).
        while worker.has_waiting() {
            worker.poll();
        }
        worker.offer(1);
        worker.offer(2);
        worker.offer(3);
        assert_eq!(worker.superseded(), 2);
        gate.wait();
        assert_eq!(worker.finish(), [0, 30]);
    }
}
