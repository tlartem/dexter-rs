//! Opt-in stage timing (`DEXTER_PROFILE=1`). Each mark forces GPU completion
//! with `eval`, so profiled runs lose some CPU/GPU overlap and are slightly
//! slower than normal ones. Without the variable every call is a no-op.

use mlx_rs::Array;
use std::{cell::RefCell, collections::BTreeMap, sync::OnceLock, time::Instant};

struct State {
    last: Instant,
    totals: BTreeMap<&'static str, (f64, u32)>,
}

thread_local! {
    static STATE: RefCell<Option<State>> = const { RefCell::new(None) };
}

fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("DEXTER_PROFILE").is_some_and(|v| v == "1"))
}

pub(crate) fn start() {
    if enabled() {
        STATE.with(|s| {
            *s.borrow_mut() = Some(State {
                last: Instant::now(),
                totals: BTreeMap::new(),
            })
        });
    }
}

/// Waits for `array` and charges the time since the previous mark to `name`.
pub(crate) fn mark(name: &'static str, array: &Array) -> Result<(), mlx_rs::error::Exception> {
    if !enabled() {
        return Ok(());
    }
    array.eval()?;
    lap(name);
    Ok(())
}

/// Charges the time since the previous mark to `name` (work already synchronous).
pub(crate) fn lap(name: &'static str) {
    STATE.with(|s| {
        if let Some(state) = s.borrow_mut().as_mut() {
            let now = Instant::now();
            let entry = state.totals.entry(name).or_default();
            entry.0 += (now - state.last).as_secs_f64() * 1000.0;
            entry.1 += 1;
            state.last = now;
        }
    });
}

/// Returns `{stage: {"ms": total, "calls": n}}` and stops recording.
pub(crate) fn finish() -> Option<serde_json::Value> {
    STATE.with(|s| {
        s.borrow_mut().take().map(|state| {
            state
                .totals
                .into_iter()
                .map(|(k, (ms, calls))| (k.to_string(), serde_json::json!({"ms": ms, "calls": calls})))
                .collect::<serde_json::Map<_, _>>()
                .into()
        })
    })
}
