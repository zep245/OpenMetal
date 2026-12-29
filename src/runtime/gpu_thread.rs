//! The "GPU": one thread per device that runs committed command buffers in the order they arrive,
//! while the CPU goes on. A command buffer that has to wait for an event is set aside, so the
//! thread is free for other work, and comes back to the end of the line when the value arrives.

use std::sync::{mpsc, Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, ThreadId};

type Job = Box<dyn FnOnce() + Send>;

struct Worker {
    sender: mpsc::Sender<Job>,
    thread: ThreadId,
}

#[derive(Default)]
pub(super) struct GpuThread {
    /// started with the first job; it ends when the device and everything made by it are gone
    worker: OnceLock<Mutex<Worker>>,
    /// jobs sent and not yet finished
    pending: Arc<(Mutex<usize>, Condvar)>,
}

impl GpuThread {
    pub(super) fn submit(&self, job: impl FnOnce() + Send + 'static) {
        let worker = self.worker.get_or_init(|| {
            let (sender, jobs) = mpsc::channel::<Job>();
            let pending = self.pending.clone();
            let handle = thread::Builder::new()
                .name("openmetal-gpu".into())
                .spawn(move || {
                    for job in jobs {
                        // a panic must not end the thread and leave the CPU waiting for ever
                        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
                        *pending.0.lock().unwrap() -= 1;
                        pending.1.notify_all();
                    }
                })
                .expect("the GPU thread starts");
            Mutex::new(Worker { sender, thread: handle.thread().id() })
        });
        *self.pending.0.lock().unwrap() += 1;
        worker.lock().unwrap().sender.send(Box::new(job)).expect("the GPU thread is running");
    }

    /// Block until there is nothing left that can run. Returns at once on the GPU thread itself,
    /// which would otherwise wait for itself.
    pub(super) fn wait_until_idle(&self) {
        if self.worker.get().is_some_and(|w| w.lock().unwrap().thread == thread::current().id()) {
            return;
        }
        let mut pending = self.pending.0.lock().unwrap();
        while *pending != 0 {
            pending = self.pending.1.wait(pending).unwrap();
        }
    }
}
