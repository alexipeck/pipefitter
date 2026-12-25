//! What a node does when `process` returns an error (cargo feature
//! `error-policy`).
//!
//! By default the first error stops the pipeline. With
//! [`NodeSpec::on_error`](crate::NodeSpec::on_error) a node can instead skip
//! the failed item and carry on, optionally reporting each error on
//! [`Pipefitter::errors`](crate::Pipefitter::errors) and stopping after a limit.
//!
//! Only errors returned by `process` are covered. A panic, or an error from
//! `init`, `cleanup` or a merge, still stops the pipeline: the node's state
//! may be broken. Ordered nodes and epoch joins refuse a policy, because
//! their items are applied after `process` has returned.

use super::*;

/// A node's policy for errors returned by `process`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnError {
    /// Stop the pipeline (the default).
    Stop,
    /// Drop the item, count the error, carry on.
    Skip,
    /// Like `Skip`, and send the error to [`Pipefitter::errors`](crate::Pipefitter::errors).
    Report,
}

/// An error a node skipped, as reported on [`ErrorReceiver`].
#[derive(Debug)]
pub struct NodeError<E> {
    /// The node's name.
    pub node: String,
    /// The worker that failed (`node/pipe-worker-N`).
    pub worker: String,
    /// The epoch of the failed item, in epoch mode.
    pub epoch: Option<u64>,
    /// The node's own error.
    pub error: E,
}

/// Reported errors. Up to [`REPORT_QUEUE`] wait here; further reports while
/// it is full are counted in [`Pipefitter::error_counts`](crate::Pipefitter::error_counts)
/// but not queued, so a pipeline nobody reads errors from keeps its memory.
pub struct ErrorReceiver<E> {
    pub(crate) receiver: channel::Receiver<NodeError<E>>,
}

/// How many reported errors wait unread before more are only counted.
pub const REPORT_QUEUE: usize = 1024;

impl<E> ErrorReceiver<E> {
    /// Waits for the next reported error. `None` once the pipeline has
    /// finished and every report was read.
    pub fn recv(&self) -> Option<NodeError<E>> {
        self.receiver.recv().ok()
    }

    /// Waits up to `timeout` for the next reported error. `None` both when
    /// none arrived in time and when the pipeline has finished and every
    /// report was read: the two cannot be told apart here. Use
    /// [`recv`](Self::recv) to wait for the end.
    pub fn recv_timeout(&self, timeout: Duration) -> Option<NodeError<E>> {
        self.receiver.recv_timeout(timeout).ok()
    }

    /// Takes a reported error if one is waiting, without blocking. `None`
    /// both when nothing is waiting now and when no more will come.
    pub fn try_recv(&self) -> Option<NodeError<E>> {
        self.receiver.try_recv().ok()
    }
}

impl<E> Clone for ErrorReceiver<E> {
    fn clone(&self) -> Self {
        Self {
            receiver: self.receiver.clone(),
        }
    }
}

/// Errors skipped by one node, from [`Pipefitter::error_counts`](crate::Pipefitter::error_counts).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ErrorCount {
    /// The node's name.
    pub node: String,
    /// Errors skipped (reported or not).
    pub skipped: u64,
    /// Reports not queued because the report queue was full.
    pub unreported: u64,
}

/// What one node has skipped. The pipeline's handle keeps it, apart from the
/// sink: the sink holds an end of the report queue, which has to close when
/// the workers are gone.
pub(crate) struct ErrorTally {
    node: String,
    skipped: AtomicU64,
    unreported: AtomicU64,
}

impl ErrorTally {
    pub(crate) fn count(&self) -> ErrorCount {
        ErrorCount {
            node: self.node.clone(),
            skipped: self.skipped.load(Ordering::Relaxed),
            unreported: self.unreported.load(Ordering::Relaxed),
        }
    }
}

/// One node's policy at run time, shared by its workers.
pub(crate) struct ErrorSink<E> {
    tally: Arc<ErrorTally>,
    policy: OnError,
    limit: Option<u64>,
    reports: Option<channel::Sender<NodeError<E>>>,
}

impl<E> ErrorSink<E>
where
    E: Debug + Display + Send + 'static,
{
    pub(crate) fn new(
        node: String,
        policy: OnError,
        limit: Option<u64>,
        reports: Option<channel::Sender<NodeError<E>>>,
    ) -> Self {
        Self {
            tally: Arc::new(ErrorTally {
                node,
                skipped: AtomicU64::new(0),
                unreported: AtomicU64::new(0),
            }),
            policy,
            limit,
            reports,
        }
    }

    /// Takes a failure the policy covers and returns the epoch of the item
    /// it skipped; hands back any other failure, and the one past the limit.
    pub(crate) fn absorb(
        &self,
        failure: NodeFailure<E>,
        worker: &str,
    ) -> std::result::Result<Option<u64>, NodeFailure<E>> {
        let NodeFailure::Process(error, epoch) = failure else {
            return Err(failure);
        };
        if self.policy == OnError::Stop {
            return Err(NodeFailure::Process(error, epoch));
        }
        let count = self.tally.skipped.fetch_add(1, Ordering::Relaxed) + 1;
        if self.limit.is_some_and(|limit| count > limit) {
            return Err(NodeFailure::Process(error, epoch));
        }
        if self.policy == OnError::Report
            && let Some(reports) = &self.reports
        {
            let report = NodeError {
                node: self.tally.node.clone(),
                worker: format!("{}/{worker}", self.tally.node),
                epoch,
                error,
            };
            if reports
                .send_deadline(report, Instant::now())
                .is_err()
            {
                self.tally.unreported.fetch_add(1, Ordering::Relaxed);
            }
        }
        Ok(epoch)
    }

    pub(crate) fn tally(&self) -> Arc<ErrorTally> {
        Arc::clone(&self.tally)
    }
}
