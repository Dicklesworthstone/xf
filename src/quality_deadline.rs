//! Deadline handling for optional quality refinement.

use anyhow::{Context, Result};
use std::time::{Duration, Instant};

/// Bound the wait for optional refinement, including synchronous model work.
///
/// The owned worker is deliberately not joined on timeout. In particular, an
/// async runtime or scoped thread must not wait for unfinished blocking inference
/// when the caller has already chosen its fast results.
pub(crate) fn optional_quality<T: Send + 'static>(
    timeout: Duration,
    compute: impl FnOnce() -> Result<T> + Send + 'static,
) -> Result<Option<T>> {
    if timeout.is_zero() {
        return Ok(None);
    }
    let start = Instant::now();
    let (sender, receiver) = std::sync::mpsc::sync_channel(1);
    let worker = std::thread::Builder::new()
        .name("xf-quality-query".to_string())
        .spawn(move || {
            let _ = sender.send(compute());
        })
        .context("Start quality refinement worker")?;
    drop(worker);
    match receiver.recv_timeout(timeout.saturating_sub(start.elapsed())) {
        Ok(result) => result.map(Some),
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => Ok(None),
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
            anyhow::bail!("Quality refinement worker stopped before returning a result")
        }
    }
}

#[cfg(test)]
mod quality_deadline_tests {
    use super::optional_quality;
    use std::sync::mpsc;
    use std::time::Duration;

    #[test]
    fn zero_quality_budget_does_not_start_work() -> anyhow::Result<()> {
        assert_eq!(
            optional_quality::<()>(Duration::ZERO, || panic!("quality work must be skipped"))?,
            None
        );
        Ok(())
    }

    #[test]
    fn quality_deadline_does_not_join_blocking_inference() -> anyhow::Result<()> {
        let (release, wait) = mpsc::channel();
        let (finished, completion) = mpsc::channel();
        let result = optional_quality(Duration::from_millis(20), move || {
            // Simulates blocking model loading or inference. It cannot finish
            // until after the caller has returned from its deadline.
            let _ = wait.recv_timeout(Duration::from_secs(2));
            let _ = finished.send(());
            Ok(7)
        });
        // Release even if the result is an error, so this test leaves no worker.
        let _ = release.send(());
        assert_eq!(result?, None);
        completion.recv_timeout(Duration::from_secs(5))?;
        Ok(())
    }

    #[test]
    fn quality_deadline_returns_completed_results_and_errors() -> anyhow::Result<()> {
        assert_eq!(optional_quality(Duration::from_secs(5), || Ok(7))?, Some(7));
        let error = optional_quality::<()>(Duration::from_secs(5), || {
            anyhow::bail!("model inference failed")
        })
        .unwrap_err();
        assert!(error.to_string().contains("model inference failed"));
        Ok(())
    }
}
