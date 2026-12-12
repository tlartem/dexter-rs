//! Native capture snapshots to bounded offline observations. No model or OS events.
use crate::{Result, require};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Debug, Deserialize)]
pub struct Sample {
    pub id: u64,
    pub t: f64,
    pub state: [f32; 5],
    pub jpeg: Option<String>,
}
#[derive(Debug, Deserialize)]
pub struct Snapshot {
    pub size: [u32; 2],
    pub samples: Vec<Sample>,
}
#[derive(Debug, Serialize)]
pub struct Window {
    pub rows: Vec<[f32; 5]>,
    pub times: Vec<f64>,
    pub input_frame_ids: [u64; 2],
    pub history_frame_ids: Vec<u64>,
}
impl Snapshot {
    pub fn window(&self) -> Result<(Window, [&str; 2])> {
        crate::config::validate_request("capture", self.size[0], self.size[1])?;
        require(
            !self.samples.is_empty() && self.samples.len() <= 360,
            "invalid capture sample count",
        )?;
        require(
            self.samples
                .windows(2)
                .all(|s| s[1].id == s[0].id + 1 && s[1].t >= s[0].t),
            "capture history gap/order",
        )?;
        for sample in &self.samples {
            require(
                sample.t.is_finite()
                    && sample.t >= 0.0
                    && sample.state.iter().all(|v| v.is_finite()),
                "nonfinite capture state/time",
            )?;
            require(
                sample.state[..2].iter().all(|v| (0.0..=1.0).contains(v)),
                "cursor outside display",
            )?;
            // Live diagnostic ends on the first release. Click-placement resampling
            // for held/previous clicks is not approximated by this adapter.
            require(
                sample.state[2..].iter().all(|v| *v == 0.0),
                "nonzero button/scroll history requires upstream click-placement resampling",
            )?;
        }
        let end = self.samples.len() - 1;
        let indices: Vec<_> = (0..60).map(|row| (end + row).saturating_sub(59)).collect();
        let newest = &self.samples[end];
        let threshold = newest.t - 0.2 + 0.001;
        let earlier = indices
            .iter()
            .copied()
            .rev()
            .find(|&i| self.samples[i].t <= threshold)
            .unwrap_or(end);
        let images = [earlier, end].map(|i| self.samples[i].jpeg.as_deref());
        let [Some(earlier_image), Some(newest_image)] = images else {
            return Err(crate::Error::Invalid(
                "selected capture image missing".into(),
            ));
        };
        for path in [earlier_image, newest_image] {
            require(
                Path::new(path).components().count() == 1
                    && !path.starts_with('.')
                    && path.ends_with(".jpg"),
                "unsafe capture image path",
            )?;
        }
        Ok((
            Window {
                rows: indices.iter().map(|&i| self.samples[i].state).collect(),
                times: indices.iter().map(|&i| self.samples[i].t).collect(),
                input_frame_ids: [self.samples[earlier].id, newest.id],
                history_frame_ids: indices.iter().map(|&i| self.samples[i].id).collect(),
            },
            [earlier_image, newest_image],
        ))
    }
}

/// Decode both selected JPEGs with the explicit native RGB bridge. The same PPM
/// files can be replayed through Python to compare identical decoded pixels.
/// Writes `observation/{earlier,newest}.ppm` and `history.json` for a snapshot.
/// `decode` receives `[jpeg, ppm]` path pairs and must create each PPM.
pub fn export(
    directory: &Path,
    decode: impl FnOnce(&[[PathBuf; 2]]) -> Result<()>,
) -> Result<(PathBuf, Window)> {
    let bytes = fs::read(directory.join("snapshot.json"))?;
    require(
        bytes.len() <= 256 * 1024,
        "snapshot metadata exceeds budget",
    )?;
    let snapshot: Snapshot = serde_json::from_slice(&bytes)?;
    let (window, images) = snapshot.window()?;
    let output = directory.join("observation");
    fs::create_dir(&output)?;
    let pairs: Vec<[PathBuf; 2]> = ["earlier", "newest"]
        .into_iter()
        .zip(images)
        .map(|(name, image)| [directory.join(image), output.join(format!("{name}.ppm"))])
        .collect();
    decode(&pairs)?;
    for [_, ppm] in &pairs {
        require(ppm.is_file(), "native RGB decoder did not write its output")?;
    }
    fs::write(output.join("history.json"), serde_json::to_vec(&window)?)?;
    Ok((output, window))
}

/// Validate the whole chunk before posting any event. Clicks require explicit
/// authorization; held drags/right clicks/scroll are not supported by this bridge.
pub fn permitted_actions(rows: &[[f32; 5]; 4], left_clicks: bool) -> bool {
    if !rows.iter().all(|r| {
        r.iter().all(|v| v.is_finite())
            && (0.0..1.0).contains(&r[0])
            && (0.0..1.0).contains(&r[1])
            && (r[2] == 0.0 || (left_clicks && r[2] == 1.0))
            && r[3] == 0.0
            && r[4] == 0.0
    }) {
        return false;
    }
    !rows.iter().any(|r| r[2] != 0.0)
        || (rows[3][2] == 0.0 && rows.iter().all(|r| r[..2] == rows[0][..2]))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn snapshot(n: usize) -> Snapshot {
        Snapshot {
            size: [1470, 956],
            samples: (0..n)
                .map(|i| Sample {
                    id: i as u64,
                    t: i as f64 / 30.0,
                    state: [0.5, 0.5, 0.0, 0.0, 0.0],
                    jpeg: Some(format!("frame-{i}.jpg")),
                })
                .collect(),
        }
    }
    #[test]
    fn rolling_window_keeps_real_rows_and_two_frames_200ms_apart() {
        let s = snapshot(100);
        let (w, _) = s.window().unwrap();
        assert_eq!(w.history_frame_ids, (40..100).collect::<Vec<_>>());
        assert_eq!(w.input_frame_ids, [93, 99]);
        assert_eq!(w.times.len(), 60);
    }
    #[test]
    fn cold_start_pads_oldest_without_fabricating_times() {
        let s = snapshot(8);
        let (w, _) = s.window().unwrap();
        assert_eq!(&w.history_frame_ids[..53], &[0; 53]);
        assert_eq!(w.input_frame_ids, [1, 7]);
        assert_eq!(w.times[0], 0.0);
    }
    #[test]
    fn action_gate_requires_opt_in_and_blocks_holds_drags_and_bad_coordinates() {
        let mut rows = [[0.5, 0.5, 0.0, 0.0, 0.0]; 4];
        assert!(permitted_actions(&rows, false));
        rows[0][2] = 1.0;
        assert!(!permitted_actions(&rows, false));
        assert!(permitted_actions(&rows, true));
        rows[2][2] = 1.0;
        assert!(permitted_actions(&rows, true));
        rows[3][2] = 1.0;
        assert!(!permitted_actions(&rows, true));
        rows[3][2] = 0.0;
        rows[1][0] = 0.6;
        assert!(!permitted_actions(&rows, true));
        rows[1][0] = 0.5;
        rows[0][0] = f32::NAN;
        assert!(!permitted_actions(&rows, true));
    }
    #[test]
    fn malformed_history_and_paths_fail_closed() {
        let mut s = snapshot(10);
        s.samples[5].id = 20;
        assert!(s.window().is_err());
        let mut s = snapshot(10);
        s.samples[9].jpeg = Some("../secret.jpg".into());
        assert!(s.window().is_err());
        let mut s = snapshot(10);
        s.samples[0].state[2] = 1.0;
        assert!(s.window().is_err());
    }
}
