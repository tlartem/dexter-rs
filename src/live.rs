//! Bounded Rust live controller around the native capture/event bridge.
//! No Python, network listener, downloads or hand-picked coordinates.
use crate::{capture, observation::Runner, require};
use mlx_rs::Dtype;
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Project root holding `.native/` and `.reference/`. `DEXTER_HOME` overrides
/// the build-time checkout path (for installs outside the source tree).
pub fn root() -> PathBuf {
    std::env::var_os("DEXTER_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")))
}

pub fn default_snapshot() -> PathBuf {
    std::env::var_os("DEXTER_SNAPSHOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            root().join("models").join(format!(
                "Dexter-1-0.8B-{}",
                crate::config::MODEL_REVISION
            ))
        })
}

struct Native {
    child: Child,
    input: ChildStdin,
    output: mpsc::Receiver<std::result::Result<Value, String>>,
}
impl Native {
    fn start(root: &Path, log: File, clicks: bool, keyboard: bool) -> Result<Self> {
        let mut command = Command::new(root.join(".native/live-desktop"));
        command.arg(if clicks {
            "--confirm-live-left-clicks"
        } else {
            "--confirm-live-moves-only"
        });
        if keyboard {
            command.arg("--allow-keyboard");
        }
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::from(log))
            .spawn()?;
        let input = child.stdin.take().ok_or("native stdin unavailable")?;
        let stdout = child.stdout.take().ok_or("native stdout unavailable")?;
        let (sender, output) = mpsc::channel();
        thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let result = line.map_err(|e| e.to_string()).and_then(|line| {
                    if line.len() > 1024 * 1024 {
                        return Err("native response exceeds budget".into());
                    }
                    serde_json::from_str(&line).map_err(|e| e.to_string())
                });
                if sender.send(result).is_err() {
                    break;
                }
            }
        });
        Ok(Self {
            child,
            input,
            output,
        })
    }
    fn receive(&self, seconds: u64) -> Result<Value> {
        self.output
            .recv_timeout(Duration::from_secs(seconds))
            .map_err(|e| format!("native bridge stopped/timed out: {e}; inspect capture.log"))?
            .map_err(|e| format!("native bridge error: {e}; inspect capture.log").into())
    }
    fn request(&mut self, value: Value) -> Result<Value> {
        writeln!(self.input, "{value}")?;
        self.input.flush()?;
        let response = self.receive(10)?;
        if let Some(error) = response["error"].as_str() {
            return Err(error.into());
        }
        Ok(response)
    }
}
impl Drop for Native {
    fn drop(&mut self) {
        let _ = writeln!(self.input, "{{\"command\":\"stop\"}}");
        let _ = self.input.flush();
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            if self.child.try_wait().ok().flatten().is_some() {
                break;
            }
            if Instant::now() >= deadline {
                let _ = self.child.kill();
                let _ = self.child.wait();
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
    }
}

/// The capture/event bridge, started lazily and kept warm between tasks so
/// the 30 Hz history is already populated. Any bridge error drops it; the
/// next task restarts it.
pub struct Desktop {
    root: PathBuf,
    clicks: bool,
    keyboard: bool,
    native: Option<(Native, [u32; 2])>,
    last_used: Instant,
}

impl Desktop {
    /// Launch-level opt-ins. Model tasks must additionally request clicks.
    pub fn new(clicks: bool, keyboard: bool) -> Self {
        Self {
            root: root(),
            clicks,
            keyboard,
            native: None,
            last_used: Instant::now(),
        }
    }

    pub fn clicks_enabled(&self) -> bool {
        self.clicks
    }

    pub fn keyboard_enabled(&self) -> bool {
        self.keyboard
    }

    /// Agent-directed input (`click`, `scroll`, `type`, `key`) forwarded to the
    /// bridge, which validates arguments and launch-level permissions.
    pub fn input(&mut self, log_directory: &Path, request: Value) -> Result<Value> {
        let command = request["command"].as_str().unwrap_or_default();
        require(
            matches!(command, "click" | "scroll" | "type" | "key"),
            "unsupported input command",
        )?;
        require(
            command != "click" || self.clicks,
            "clicks are disabled for this server; restart it with --allow-clicks",
        )?;
        require(
            !matches!(command, "type" | "key") || self.keyboard,
            "keyboard input is disabled for this server; restart it with --allow-keyboard",
        )?;
        self.with(log_directory, |native, _| native.request(request))
    }

    /// Read-only bridge queries: `frame` (newest frame as JPEG, optional crop
    /// and marker), `settle` (wait for the screen to stop changing) and
    /// `elements` (Accessibility elements of the focused window).
    pub fn query(&mut self, log_directory: &Path, request: Value) -> Result<Value> {
        require(
            matches!(request["command"].as_str(), Some("frame" | "settle" | "elements")),
            "unsupported query command",
        )?;
        self.with(log_directory, |native, _| native.request(request))
    }

    /// Screen size in screenshot pixels; starts the bridge if needed.
    pub fn size(&mut self, log_directory: &Path) -> Result<[u32; 2]> {
        self.with(log_directory, |_, size| Ok(size))
    }

    pub fn is_running(&self) -> bool {
        self.native.is_some()
    }

    /// Stops the capture stream after `idle` without tasks (saves CPU/energy).
    pub fn stop_if_idle(&mut self, idle: Duration) {
        if self.native.is_some() && self.last_used.elapsed() >= idle {
            self.native = None;
        }
    }

    fn ensure(&mut self, log_directory: &Path) -> Result<(&mut Native, [u32; 2])> {
        self.last_used = Instant::now();
        if self.native.is_none() {
            fs::create_dir_all(log_directory)?;
            let log = File::options()
                .create(true)
                .append(true)
                .open(log_directory.join("capture.log"))?;
            let native = Native::start(&self.root, log, self.clicks, self.keyboard)?;
            let ready = native.receive(15).map_err(|error| {
                // The bridge explains startup failures (missing permissions) on stderr.
                let log = fs::read_to_string(log_directory.join("capture.log")).unwrap_or_default();
                match log.lines().last() {
                    Some(reason) => format!("native bridge failed to start: {reason}"),
                    None => error.to_string(),
                }
            })?;
            require(ready["ready"] == true, "native capture failed to start")?;
            let size: [u32; 2] = serde_json::from_value(ready["size"].clone())?;
            // Collect genuine cold-start samples while the stream runs.
            thread::sleep(Duration::from_millis(500));
            self.native = Some((native, size));
        }
        let (native, size) = self.native.as_mut().expect("started above");
        Ok((native, *size))
    }

    /// Runs `f` with the bridge; drops the bridge if `f` fails.
    fn with<T>(
        &mut self,
        log_directory: &Path,
        f: impl FnOnce(&mut Native, [u32; 2]) -> Result<T>,
    ) -> Result<T> {
        let result = self.ensure(log_directory).and_then(|(n, s)| f(n, s));
        if result.is_err() {
            self.native = None;
        }
        self.last_used = Instant::now();
        result
    }

}

/// Snapshot -> two decoded frames plus history, ready for the model.
fn observe(
    native: &mut Native,
    size: [u32; 2],
    observation: &Path,
    after: &Value,
) -> Result<(PathBuf, capture::Window)> {
    let captured =
        native.request(json!({"command":"snapshot","directory":observation,"after_t":after}))?;
    require(captured["size"] == json!(size), "display dimensions changed")?;
    Ok(capture::export(observation, |pairs| {
        let decoded = native
            .request(json!({"command": "decode", "pairs": pairs}))
            .map_err(|e| crate::Error::Invalid(format!("native RGB decoder: {e}")))?;
        require(
            decoded["decoded"] == json!(pairs.len()),
            "native RGB decoder failed",
        )?;
        Ok(())
    })?)
}

/// One model pass on the current screen without moving the pointer: where the
/// model would act for `instruction`, in screenshot pixels.
pub fn locate(
    runner: &mut Runner,
    desktop: &mut Desktop,
    instruction: &str,
    directory: &Path,
) -> Result<Value> {
    crate::config::validate_request(instruction, 1, 1)?;
    fs::create_dir_all(directory)?;
    desktop.with(directory, |native, size| {
        let (prepared, _) = observe(native, size, &directory.join("observation"), &Value::Null)?;
        let prediction = runner.predict_observation(&prepared, instruction, None)?;
        let p = &prediction["prediction"];
        let status: [f32; 3] = serde_json::from_value(p["task_status"].clone())?;
        Ok(json!({"pointer_px": pointer_px(&p["pointer_xy"], size), "gesture": p["chunk"]["gesture"],
            "complete": status[1], "impossible": status[2], "size": size,
            "inference_seconds": prediction["inference_seconds"]}))
    })
}

fn newest_jpeg(directory: &Path, snapshot: &Value) -> Result<PathBuf> {
    let name = snapshot["samples"]
        .as_array()
        .and_then(|s| s.iter().rev().find_map(|row| row["jpeg"].as_str()))
        .ok_or("snapshot contains no frame")?;
    require(
        !name.contains('/') && name.ends_with(".jpg"),
        "invalid frame name",
    )?;
    Ok(directory.join(name))
}

pub struct ActOptions<'a> {
    pub instruction: &'a str,
    /// Per-task opt-in; also requires `Desktop::new(true)`.
    pub allow_clicks: bool,
    pub max_steps: usize,
    pub time_budget: Duration,
}

pub const MAX_STEPS: usize = 30;

/// One closed-loop task: snapshot -> model -> four action rows, repeated until
/// the model reports COMPLETE/IMPOSSIBLE, the first click is released, a
/// gesture is not permitted, the step/time budget ends, or `cancel` is set.
/// `progress` receives one JSON event per executed step.
pub fn act(
    runner: &mut Runner,
    desktop: &mut Desktop,
    options: &ActOptions<'_>,
    directory: &Path,
    cancel: &AtomicBool,
    mut progress: impl FnMut(&Value),
) -> Result<Value> {
    crate::config::validate_request(options.instruction, 1, 1)?;
    require(
        (1..=MAX_STEPS).contains(&options.max_steps),
        format!("max_steps must be 1..={MAX_STEPS}"),
    )?;
    require(
        !options.allow_clicks || desktop.clicks,
        "clicks are disabled for this server; restart it with --allow-clicks",
    )?;
    let clicks = options.allow_clicks;
    fs::create_dir_all(directory)?;
    let mut report = json!({"backend":"rust-mlx","instruction":options.instruction,
        "allow_clicks":clicks,"run_directory":directory,"button_events":0,"steps":[]});
    let started = Instant::now();
    let result = desktop.with(directory, |native, size| {
        report["size"] = json!(size);
        native.request(json!({"command":"arm"}))?;
        let outcome = act_steps(runner, native, size, options, directory, cancel, &mut report, &mut progress, started);
        let disarm = native.request(json!({"command":"disarm"}));
        outcome?;
        disarm?;
        let final_directory = directory.join("final-observation");
        let snapshot = native.request(
            json!({"command":"snapshot","directory":final_directory,"after_t":report["last_moved_t"]}),
        )?;
        report["final_screenshot"] = json!(newest_jpeg(&final_directory, &snapshot)?);
        Ok(())
    });
    report["seconds"] = json!(started.elapsed().as_secs_f64());
    if let Err(error) = &result {
        report["error"] = json!(error.to_string());
    }
    fs::write(
        directory.join("report.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    result?;
    Ok(report)
}

#[allow(clippy::too_many_arguments)]
fn act_steps(
    runner: &mut Runner,
    native: &mut Native,
    size: [u32; 2],
    options: &ActOptions<'_>,
    directory: &Path,
    cancel: &AtomicBool,
    report: &mut Value,
    progress: &mut impl FnMut(&Value),
    started: Instant,
) -> Result<()> {
    let clicks = options.allow_clicks;
    let mut after = Value::Null;
    for step in 1..=options.max_steps {
        if cancel.load(Ordering::SeqCst) {
            report["stop_reason"] = json!("cancelled");
            return Ok(());
        }
        if started.elapsed() > options.time_budget {
            report["stop_reason"] = json!("time budget");
            return Ok(());
        }
        let observation = directory.join(format!("observation-{step:02}"));
        let cycle = Instant::now();
        let (prepared, window) = observe(native, size, &observation, &after)?;
        let observe_seconds = cycle.elapsed().as_secs_f64();
        let prediction = runner.predict_observation(&prepared, options.instruction, None)?;
        fs::write(
            observation.join("prediction.json"),
            serde_json::to_vec_pretty(&prediction)?,
        )?;
        let rows: [[f32; 5]; 4] =
            serde_json::from_value(prediction["prediction"]["chunk"]["actions"].clone())?;
        let status: [f32; 3] =
            serde_json::from_value(prediction["prediction"]["task_status"].clone())?;
        let mut entry = json!({"step":step,"observation":observation,"window":window,
            "pointer_xy":prediction["prediction"]["pointer_xy"],
            "pointer_px":pointer_px(&prediction["prediction"]["pointer_xy"], size),
            "gesture":prediction["prediction"]["chunk"]["gesture"],
            "task_status":status,"inference_seconds":prediction["inference_seconds"],
            "observe_seconds":observe_seconds});
        let stop = if !capture::permitted_actions(&rows, clicks) {
            Some(if clicks {
                "unsupported gesture"
            } else {
                "model wants to click; call again with allow_clicks"
            })
        } else if status[1] >= 0.9 {
            Some("model reports COMPLETE")
        } else if status[2] >= 0.9 {
            Some("model reports IMPOSSIBLE")
        } else {
            None
        };
        if let Some(reason) = stop {
            progress(&entry);
            report["steps"].as_array_mut().ok_or("bad report")?.push(entry);
            report["stop_reason"] = json!(reason);
            return Ok(());
        }
        let movement = native.request(json!({"command":"move",
            "confirmation":if clicks {"authorized-left-clicks"} else {"authorized-moves-only"},
            "actions":rows}))?;
        let events = movement["button_events"]
            .as_u64()
            .ok_or("missing button count")?;
        report["button_events"] = json!(report["button_events"].as_u64().unwrap_or(0) + events);
        after = movement["moved_t"].clone();
        report["last_moved_t"] = after.clone();
        entry["button_events"] = json!(events);
        entry["snapshot_to_action_seconds"] = json!(cycle.elapsed().as_secs_f64());
        progress(&entry);
        report["steps"].as_array_mut().ok_or("bad report")?.push(entry);
        if events > 0 {
            report["stop_reason"] = json!("clicked; verify the screen before the next instruction");
            return Ok(());
        }
    }
    report["stop_reason"] = json!("step limit");
    Ok(())
}

/// Normalized pointer to screen points (= screenshot pixels).
fn pointer_px(xy: &Value, size: [u32; 2]) -> Value {
    match (xy[0].as_f64(), xy[1].as_f64()) {
        (Some(x), Some(y)) => json!([(x * size[0] as f64).round(), (y * size[1] as f64).round()]),
        _ => Value::Null,
    }
}

/// New run directory under `.reference/<prefix>-<micros>`.
pub fn run_directory(prefix: &str) -> Result<PathBuf> {
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_micros();
    Ok(root()
        .join(".reference")
        .join(format!("{prefix}-{stamp}")))
}

/// The supplied model drives all coordinates. Default is moves only; callers
/// must explicitly opt in to left clicks. Each instruction ends at first release.
pub fn run(snapshot: &Path, instruction: &str, clicks: bool) -> Result<Value> {
    crate::config::validate_request(instruction, 1, 1)?;
    mlx_rs::with_device(mlx_rs::Device::gpu(), || {
        let directory = run_directory("rust-live")?;
        let load = Instant::now();
        let mut runner = Runner::load(snapshot, Dtype::Bfloat16)?;
        let load_seconds = load.elapsed().as_secs_f64();
        println!(
            "{}",
            json!({"model_loaded_once":true,"backend":"rust-mlx","run_directory":directory})
        );
        let mut desktop = Desktop::new(clicks, false);
        let mut report = act(
            &mut runner,
            &mut desktop,
            &ActOptions {
                instruction,
                allow_clicks: clicks,
                max_steps: 8,
                time_budget: Duration::from_secs(80),
            },
            &directory,
            &AtomicBool::new(false),
            |entry| println!("{entry}"),
        )?;
        report["load_seconds"] = json!(load_seconds);
        Ok(report)
    })
}
