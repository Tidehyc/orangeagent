use std::time::Duration;

use crate::{PoolStats, ShutdownReport, SpineError, SpineScheduler, TurnHandle, TurnRequest};

/// Zero-copy in-process transport adapter over [`SpineScheduler`].
///
/// Used by direct `orangeagent` TUI and `orangeagent run` invocations when no
/// background daemon is involved.
#[derive(Clone)]
pub struct InProcessTransport {
    scheduler: SpineScheduler,
}

impl InProcessTransport {
    pub fn new(scheduler: SpineScheduler) -> Self {
        Self { scheduler }
    }

    pub fn submit(&self, req: TurnRequest) -> Result<TurnHandle, SpineError> {
        self.scheduler.submit(req)
    }

    pub fn is_sealed(&self) -> bool {
        self.scheduler.is_sealed()
    }

    pub fn pool_stats(&self) -> PoolStats {
        self.scheduler.pool_stats()
    }

    pub async fn shutdown(&self, grace_override: Option<Duration>) -> ShutdownReport {
        self.scheduler.shutdown(grace_override).await
    }

    pub fn scheduler(&self) -> &SpineScheduler {
        &self.scheduler
    }
}
