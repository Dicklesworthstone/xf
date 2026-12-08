//! Deadline handling for optional quality refinement.

use anyhow::{Context, Result};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{Duration, Instant};

/// Whether quality results are necessary or may yield to usable fast results.
#[derive(Debug, Clone, Copy)]
pub enum QualityPolicy {
    /// Wait for quality without an optional deadline or initial callback.
    Required,
    /// Keep usable fast results when the budget or permitted inference fails.
    Optional {
        timeout: Duration,
        fallback_on_error: bool,
    },
}

/// Result of attempting quality refinement. Only the caller publishes results.
#[derive(Debug, PartialEq, Eq)]
pub enum QualityOutcome<T> {
    /// Quality completed within its allowed wait.
    Ready(T),
    /// A zero optional budget skipped work.
    Disabled,
    /// The optional budget expired; unfinished work cannot publish later.
    TimedOut,
    /// A previous worker still owns this caller's quality permit.
    Busy,
    /// Inference failed and the caller permitted fast-result fallback.
    Unavailable(String),
}

/// One controller per caller or session bounds unfinished quality inference.
///
/// A timed-out or abandoned worker retains its permit until computation ends.
/// Later requests cannot accumulate more workers behind a blocked model.
#[derive(Debug, Default)]
pub struct QualityRefiner {
    slot: Arc<QualitySlot>,
}

#[derive(Debug, Default)]
struct QualitySlot {
    active: Mutex<bool>,
    available: Condvar,
}

struct QualityPermit(Arc<QualitySlot>);

impl Drop for QualityPermit {
    fn drop(&mut self) {
        *self.0.active.lock().unwrap_or_else(|e| e.into_inner()) = false;
        self.0.available.notify_one();
    }
}

impl QualityRefiner {
    /// Wait for any outstanding refinement and run required work on the caller.
    /// The closure may borrow the caller's archive and vector index.
    ///
    /// # Errors
    ///
    /// Returns the error from the required computation.
    pub fn run_required<T>(&self, compute: impl FnOnce() -> Result<T>) -> Result<T> {
        let mut active = self.slot.active.lock().unwrap_or_else(|e| e.into_inner());
        if *active {
            tracing::debug!("Waiting for earlier quality refinement before required inference");
            active = self
                .slot
                .available
                .wait_while(active, |active| *active)
                .unwrap_or_else(|e| e.into_inner());
        }
        *active = true;
        drop(active);
        let _permit = QualityPermit(Arc::clone(&self.slot));
        compute()
    }

    /// Compute quality results, publishing an initial snapshot before waiting
    /// only when optional work actually starts.
    ///
    /// The initial callback runs on the calling thread. Its duration consumes
    /// the optional budget. It is never called for required, disabled, or busy
    /// requests. Timeout and callback failure never join a blocking worker.
    ///
    /// # Errors
    ///
    /// Required queries wait for an earlier worker to release the model and
    /// then run their own inference. Returns an error if the worker cannot be
    /// created, the initial callback fails, or inference fails without fallback.
    pub fn refine<T: Send + 'static>(
        &self,
        policy: QualityPolicy,
        compute: impl FnOnce() -> Result<T> + Send + 'static,
        on_initial: impl FnOnce() -> Result<()>,
    ) -> Result<QualityOutcome<T>> {
        let QualityPolicy::Optional {
            timeout,
            fallback_on_error,
        } = policy
        else {
            return self.run_required(compute).map(QualityOutcome::Ready);
        };
        if timeout.is_zero() {
            return Ok(QualityOutcome::Disabled);
        }

        let mut active = self.slot.active.lock().unwrap_or_else(|e| e.into_inner());
        if *active {
            return Ok(QualityOutcome::Busy);
        }
        *active = true;
        drop(active);
        let permit = QualityPermit(Arc::clone(&self.slot));

        let start = Instant::now();
        let (sender, receiver) = mpsc::sync_channel(1);
        let worker = std::thread::Builder::new()
            .name("xf-quality-query".to_string())
            .spawn(move || {
                // Keep the permit local so unwinding releases it before the
                // response channel closes. A failed spawn drops the captured
                // permit without ever setting this worker in motion.
                let guard = permit;
                let result = compute();
                drop(guard);
                let _ = sender.send(result);
            })
            .context("Start quality refinement worker")?;
        drop(worker);

        on_initial()?;
        let remaining = timeout.saturating_sub(start.elapsed());
        if remaining.is_zero() {
            return Ok(QualityOutcome::TimedOut);
        }
        let result = match receiver.recv_timeout(remaining) {
            Ok(result) => result,
            Err(mpsc::RecvTimeoutError::Timeout) => return Ok(QualityOutcome::TimedOut),
            Err(mpsc::RecvTimeoutError::Disconnected) => Err(anyhow::anyhow!(
                "Quality refinement worker stopped before returning a result"
            )),
        };
        match result {
            Ok(value) => Ok(QualityOutcome::Ready(value)),
            Err(error) if fallback_on_error => {
                Ok(QualityOutcome::Unavailable(format!("{error:#}")))
            }
            Err(error) => Err(error),
        }
    }
}

#[cfg(test)]
mod quality_deadline_tests {
    use super::{QualityOutcome, QualityPolicy, QualityRefiner};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    const TEST_WAIT: Duration = Duration::from_secs(5);

    fn optional(timeout: Duration) -> QualityPolicy {
        QualityPolicy::Optional {
            timeout,
            fallback_on_error: true,
        }
    }

    #[derive(Debug)]
    struct DroppedResult(mpsc::Sender<()>);

    impl Drop for DroppedResult {
        fn drop(&mut self) {
            let _ = self.0.send(());
        }
    }

    #[test]
    fn zero_budget_starts_neither_work_nor_initial_output() -> anyhow::Result<()> {
        let refiner = QualityRefiner::default();
        assert_eq!(
            refiner.refine::<()>(
                optional(Duration::ZERO),
                || panic!("disabled quality must not run"),
                || panic!("disabled quality must not publish a preview"),
            )?,
            QualityOutcome::Disabled,
        );
        assert_eq!(
            refiner.refine(
                QualityPolicy::Required,
                || Ok(7),
                || panic!("required preview")
            )?,
            QualityOutcome::Ready(7),
        );
        Ok(())
    }

    #[test]
    fn initial_output_runs_on_caller_before_waiting_for_quality() -> anyhow::Result<()> {
        let refiner = QualityRefiner::default();
        let caller = std::thread::current().id();
        let (started, start) = mpsc::channel();
        let (initial, shown) = mpsc::channel();
        let result = refiner.refine(
            optional(TEST_WAIT),
            move || {
                started.send(())?;
                shown.recv_timeout(TEST_WAIT)?;
                Ok(7)
            },
            || {
                assert_eq!(std::thread::current().id(), caller);
                start.recv_timeout(TEST_WAIT)?;
                initial.send(())?;
                Ok(())
            },
        )?;
        assert_eq!(result, QualityOutcome::Ready(7));
        // A completed response makes the controller immediately reusable.
        assert_eq!(
            refiner.refine(
                QualityPolicy::Required,
                || Ok(8),
                || panic!("required preview")
            )?,
            QualityOutcome::Ready(8),
        );
        Ok(())
    }

    #[test]
    fn timeout_does_not_join_or_allow_another_unfinished_worker() -> anyhow::Result<()> {
        let refiner = QualityRefiner::default();
        let (started, start) = mpsc::channel();
        let (release, wait) = mpsc::channel();
        let (dropped, discarded) = mpsc::channel();
        let previews = Arc::new(AtomicUsize::new(0));
        let result = refiner.refine(
            optional(Duration::from_millis(20)),
            move || {
                started.send(())?;
                wait.recv_timeout(TEST_WAIT)?;
                Ok(DroppedResult(dropped))
            },
            || {
                start.recv_timeout(TEST_WAIT)?;
                previews.fetch_add(1, Ordering::Relaxed);
                Ok(())
            },
        )?;
        assert!(matches!(result, QualityOutcome::TimedOut));
        assert!(matches!(
            refiner.refine::<()>(
                optional(TEST_WAIT),
                || panic!("busy quality must not run"),
                || panic!("busy quality must not publish a preview"),
            )?,
            QualityOutcome::Busy,
        ));
        assert_eq!(
            refiner.refine::<()>(
                optional(Duration::ZERO),
                || panic!("disabled quality must not run"),
                || panic!("disabled quality must not publish a preview"),
            )?,
            QualityOutcome::Disabled,
        );
        // A quality-only request issued immediately after a timeout must run
        // its own query after the abandoned worker releases its model.
        std::thread::scope(|scope| -> anyhow::Result<()> {
            let (waiting, arrived) = mpsc::channel();
            let (finished, answer) = mpsc::channel();
            let refiner = &refiner;
            scope.spawn(move || {
                waiting.send(()).unwrap();
                let outcome = refiner.refine(
                    QualityPolicy::Required,
                    || Ok(17),
                    || panic!("required preview"),
                );
                finished.send(outcome).unwrap();
            });
            arrived.recv_timeout(TEST_WAIT)?;
            assert!(matches!(
                answer.recv_timeout(Duration::from_millis(20)),
                Err(mpsc::RecvTimeoutError::Timeout)
            ));
            release.send(())?;
            discarded.recv_timeout(TEST_WAIT)?;
            assert_eq!(answer.recv_timeout(TEST_WAIT)??, QualityOutcome::Ready(17));
            Ok(())
        })?;
        assert_eq!(previews.load(Ordering::Relaxed), 1);
        assert_eq!(
            refiner.refine(
                QualityPolicy::Required,
                || Ok(9),
                || panic!("required preview")
            )?,
            QualityOutcome::Ready(9),
        );
        Ok(())
    }

    #[test]
    fn callback_failure_keeps_the_running_worker_permit() -> anyhow::Result<()> {
        let refiner = QualityRefiner::default();
        let (started, start) = mpsc::channel();
        let (release, wait) = mpsc::channel();
        let (dropped, discarded) = mpsc::channel();
        let error = refiner
            .refine(
                optional(TEST_WAIT),
                move || {
                    started.send(())?;
                    wait.recv_timeout(TEST_WAIT)?;
                    Ok(DroppedResult(dropped))
                },
                || {
                    start.recv_timeout(TEST_WAIT)?;
                    anyhow::bail!("initial output failed")
                },
            )
            .unwrap_err();
        assert!(error.to_string().contains("initial output failed"));
        assert!(matches!(
            refiner.refine::<()>(
                optional(TEST_WAIT),
                || panic!("abandoned worker still owns its permit"),
                || panic!("busy preview"),
            )?,
            QualityOutcome::Busy,
        ));
        release.send(())?;
        discarded.recv_timeout(TEST_WAIT)?;
        assert_eq!(
            refiner.refine(
                QualityPolicy::Required,
                || Ok(7),
                || panic!("required preview")
            )?,
            QualityOutcome::Ready(7),
        );
        Ok(())
    }

    #[test]
    fn initial_callback_time_consumes_the_optional_deadline() -> anyhow::Result<()> {
        let refiner = QualityRefiner::default();
        let (_hold, delay) = mpsc::channel::<()>();
        let (release, wait) = mpsc::channel();
        let result = refiner.refine(
            optional(Duration::from_millis(5)),
            move || {
                wait.recv_timeout(TEST_WAIT)?;
                Ok(7)
            },
            || {
                // Hold the callback beyond the budget, then make quality ready.
                // Restarting the deadline after this callback would accept it.
                assert_eq!(
                    delay.recv_timeout(Duration::from_millis(20)),
                    Err(mpsc::RecvTimeoutError::Timeout),
                );
                release.send(())?;
                Ok(())
            },
        )?;
        assert_eq!(result, QualityOutcome::TimedOut);
        Ok(())
    }

    #[test]
    fn error_policy_and_required_calls_preserve_their_contracts() -> anyhow::Result<()> {
        let refiner = QualityRefiner::default();
        for fallback_on_error in [true, false] {
            let outcome = refiner.refine::<()>(
                QualityPolicy::Optional {
                    timeout: TEST_WAIT,
                    fallback_on_error,
                },
                || anyhow::bail!("model inference failed"),
                || Ok(()),
            );
            if fallback_on_error {
                assert!(matches!(
                    outcome?,
                    QualityOutcome::Unavailable(reason) if reason.contains("model inference failed")
                ));
            } else {
                assert!(
                    outcome
                        .unwrap_err()
                        .to_string()
                        .contains("model inference failed")
                );
            }
        }
        let error = refiner
            .refine::<()>(
                QualityPolicy::Required,
                || anyhow::bail!("required model unavailable"),
                || panic!("required calls must not publish initial output"),
            )
            .unwrap_err();
        assert!(error.to_string().contains("required model unavailable"));
        assert_eq!(
            refiner.refine(
                QualityPolicy::Required,
                || Ok(7),
                || panic!("required preview")
            )?,
            QualityOutcome::Ready(7),
        );
        Ok(())
    }

    #[test]
    fn panics_release_the_permit_in_required_and_optional_workers() -> anyhow::Result<()> {
        let refiner = QualityRefiner::default();
        let panic = std::panic::catch_unwind(|| {
            let _ = refiner.refine::<()>(
                QualityPolicy::Required,
                || panic!("required fixture panic"),
                || panic!("required preview"),
            );
        });
        assert!(panic.is_err());
        let outcome = refiner.refine::<()>(
            optional(TEST_WAIT),
            || panic!("optional fixture panic"),
            || Ok(()),
        )?;
        assert!(matches!(
            outcome,
            QualityOutcome::Unavailable(reason) if reason.contains("worker stopped")
        ));
        assert_eq!(
            refiner.refine(
                QualityPolicy::Required,
                || Ok(7),
                || panic!("required preview")
            )?,
            QualityOutcome::Ready(7),
        );
        Ok(())
    }
}
