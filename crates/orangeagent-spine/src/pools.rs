use std::sync::Arc;

use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tokio_util::sync::CancellationToken;

use crate::{Origin, SpineError};

/// Concurrency limits for the foreground user pool, background system pool,
/// and optional elastic shared spillover pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolConfig {
    pub user_concurrency: usize,
    pub system_concurrency: usize,
    /// Optional shared spillover slots usable by either origin once its reserved pool is full.
    /// Defaults to `0` (strict physical hard isolation).
    pub shared_concurrency: usize,
}

impl PoolConfig {
    /// Construct a strictly hard-isolated configuration with zero cross-pool borrowing.
    pub const fn hard_isolated(user_concurrency: usize, system_concurrency: usize) -> Self {
        Self {
            user_concurrency,
            system_concurrency,
            shared_concurrency: 0,
        }
    }

    /// Construct a reserved-floor + elastic-shared configuration (e.g. `6 + 2 + 2`).
    pub const fn elastic(
        user_concurrency: usize,
        system_concurrency: usize,
        shared_concurrency: usize,
    ) -> Self {
        Self {
            user_concurrency,
            system_concurrency,
            shared_concurrency,
        }
    }

    /// Construct the recommended elastic server/daemon default (`6 + 2 + 2`).
    ///
    /// Preserves 6 guaranteed foreground user slots while allowing background
    /// `Cron`/`Subagent` bursts to spill into 2 elastic shared slots.
    pub const fn server_default() -> Self {
        Self::elastic(6, 2, 2)
    }
}

impl Default for PoolConfig {
    fn default() -> Self {
        Self {
            user_concurrency: 4,
            system_concurrency: 4,
            shared_concurrency: 0,
        }
    }
}

/// Point-in-time slot utilization snapshot across reserved and elastic shared pools.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolStats {
    pub user_capacity: usize,
    pub user_available: usize,
    pub user_in_flight: usize,
    pub system_capacity: usize,
    pub system_available: usize,
    pub system_in_flight: usize,
    pub shared_capacity: usize,
    pub shared_available: usize,
    pub shared_in_flight: usize,
}

/// Concurrency pools (`UserPool` + `SystemPool` + optional `SharedPool` spillover).
///
/// Invariant: [`Origin::User`] and [`Origin::Cron`]/[`Origin::Subagent`] each own
/// guaranteed reserved permits that **never** get borrowed by the other origin.
/// When `shared_concurrency > 0`, either origin may burst into the shared pool
/// once its own reserved pool is saturated.
#[derive(Debug, Clone)]
pub struct OriginPools {
    user_sem: Arc<Semaphore>,
    user_capacity: usize,
    system_sem: Arc<Semaphore>,
    system_capacity: usize,
    shared_sem: Option<Arc<Semaphore>>,
    shared_capacity: usize,
}

impl OriginPools {
    pub fn new(config: PoolConfig) -> Self {
        let user_capacity = config.user_concurrency.max(1);
        let system_capacity = config.system_concurrency.max(1);
        let shared_capacity = config.shared_concurrency;
        let shared_sem = (shared_capacity > 0).then(|| Arc::new(Semaphore::new(shared_capacity)));
        Self {
            user_sem: Arc::new(Semaphore::new(user_capacity)),
            user_capacity,
            system_sem: Arc::new(Semaphore::new(system_capacity)),
            system_capacity,
            shared_sem,
            shared_capacity,
        }
    }

    /// Acquire an execution slot for `origin`, preferring its reserved pool before
    /// spilling over to the elastic shared pool, and aborting cleanly if `cancel` fires.
    pub async fn acquire(
        &self,
        origin: Origin,
        cancel: &CancellationToken,
    ) -> Result<OwnedSemaphorePermit, SpineError> {
        if cancel.is_cancelled() {
            return Err(SpineError::Cancelled);
        }
        if let Some(permit) = self.try_acquire(origin) {
            return Ok(permit);
        }

        let reserved = self.semaphore_for(origin).clone();
        match &self.shared_sem {
            None => tokio::select! {
                biased;
                () = cancel.cancelled() => Err(SpineError::Cancelled),
                res = reserved.acquire_owned() => res.map_err(|_| SpineError::LaneClosed),
            },
            Some(shared) => {
                let shared = Arc::clone(shared);
                tokio::select! {
                    biased;
                    () = cancel.cancelled() => Err(SpineError::Cancelled),
                    res = reserved.acquire_owned() => res.map_err(|_| SpineError::LaneClosed),
                    res = shared.acquire_owned() => res.map_err(|_| SpineError::LaneClosed),
                }
            }
        }
    }

    /// Non-blocking attempt to acquire a slot for `origin` (reserved first, then shared).
    pub fn try_acquire(&self, origin: Origin) -> Option<OwnedSemaphorePermit> {
        if let Ok(permit) = self.semaphore_for(origin).clone().try_acquire_owned() {
            return Some(permit);
        }
        self.shared_sem
            .as_ref()
            .and_then(|shared| Arc::clone(shared).try_acquire_owned().ok())
    }

    /// Inspect capacity and in-flight counts for reserved and elastic shared pools.
    pub fn stats(&self) -> PoolStats {
        let user_available = self.user_sem.available_permits();
        let system_available = self.system_sem.available_permits();
        let shared_available = self
            .shared_sem
            .as_ref()
            .map_or(0, |sem| sem.available_permits());
        PoolStats {
            user_capacity: self.user_capacity,
            user_available,
            user_in_flight: self.user_capacity.saturating_sub(user_available),
            system_capacity: self.system_capacity,
            system_available,
            system_in_flight: self.system_capacity.saturating_sub(system_available),
            shared_capacity: self.shared_capacity,
            shared_available,
            shared_in_flight: self.shared_capacity.saturating_sub(shared_available),
        }
    }

    fn semaphore_for(&self, origin: Origin) -> &Arc<Semaphore> {
        match origin {
            Origin::User => &self.user_sem,
            Origin::Cron | Origin::Subagent => &self.system_sem,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[tokio::test]
    async fn origin_pools_isolate_user_and_system_slots_without_borrowing() {
        let pools = OriginPools::new(PoolConfig::hard_isolated(1, 2));

        let sys_p1 = pools
            .try_acquire(Origin::Cron)
            .expect("first system slot available");
        let sys_p2 = pools
            .try_acquire(Origin::Subagent)
            .expect("second system slot available");
        assert!(
            pools.try_acquire(Origin::Cron).is_none(),
            "system pool should be saturated without borrowing from user pool"
        );

        let user_p = pools
            .acquire(Origin::User, &CancellationToken::new())
            .await
            .expect("user pool remains available while system pool is full");

        let stats = pools.stats();
        assert_eq!(stats.user_capacity, 1);
        assert_eq!(stats.user_available, 0);
        assert_eq!(stats.user_in_flight, 1);
        assert_eq!(stats.system_capacity, 2);
        assert_eq!(stats.system_available, 0);
        assert_eq!(stats.system_in_flight, 2);
        assert_eq!(stats.shared_capacity, 0);
        assert_eq!(stats.shared_available, 0);
        assert_eq!(stats.shared_in_flight, 0);

        drop((sys_p1, sys_p2, user_p));
        let after = pools.stats();
        assert_eq!(after.user_in_flight, 0);
        assert_eq!(after.system_in_flight, 0);
    }

    #[tokio::test]
    async fn origin_pools_elastic_shared_slots_absorb_burst_while_preserving_reserved_guarantees() {
        let pools = OriginPools::new(PoolConfig::elastic(2, 1, 2));

        // Background takes 1 reserved + 2 elastic shared = 3 slots total.
        let bg1 = pools.try_acquire(Origin::Cron).expect("bg reserved");
        let bg2 = pools.try_acquire(Origin::Subagent).expect("bg shared 1");
        let bg3 = pools.try_acquire(Origin::Cron).expect("bg shared 2");
        assert!(
            pools.try_acquire(Origin::Cron).is_none(),
            "4th bg request must block rather than touching user's 2 reserved slots"
        );

        // Foreground user still retains its 2 guaranteed reserved slots immediately.
        let u1 = pools
            .acquire(Origin::User, &CancellationToken::new())
            .await
            .expect("user reserved 1");
        let u2 = pools
            .acquire(Origin::User, &CancellationToken::new())
            .await
            .expect("user reserved 2");

        let stats = pools.stats();
        assert_eq!(stats.user_in_flight, 2);
        assert_eq!(stats.system_in_flight, 1);
        assert_eq!(stats.shared_in_flight, 2);
        assert_eq!(stats.shared_available, 0);

        // Awaiting background request wakes as soon as a shared permit is released.
        let pools_clone = pools.clone();
        let waiter = tokio::spawn(async move {
            pools_clone
                .acquire(Origin::Cron, &CancellationToken::new())
                .await
        });
        tokio::time::sleep(Duration::from_millis(15)).await;
        drop(bg2);
        let bg4 = tokio::time::timeout(Duration::from_secs(1), waiter)
            .await
            .expect("waiter woke promptly")
            .expect("join")
            .expect("acquired shared permit");

        drop((bg1, bg3, bg4, u1, u2));
        let after = pools.stats();
        assert_eq!(after.user_in_flight, 0);
        assert_eq!(after.system_in_flight, 0);
        assert_eq!(after.shared_in_flight, 0);
    }

    #[test]
    fn server_default_uses_elastic_6_2_2_layout() {
        let cfg = PoolConfig::server_default();
        assert_eq!(cfg, PoolConfig::elastic(6, 2, 2));
        assert_ne!(cfg, PoolConfig::default());
    }
}
