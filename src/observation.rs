//! Offline one-shot desktop observation inference: temporal image pair, sampled
//! mouse history, fovea and linked prefix positions. No desktop event posting.
//! The single-image command explicitly constructs a padded cold-start history.

use crate::{
    backbone::{PatchImage, PreparedPrefix, Slot, Source},
    config::{DexterConfig, validate_request},
    heads::{HeadLayout, ImagePatch},
    image::{RgbImage, native_size},
    model::{LoadReport, Model, configure_memory},
    require,
    tokenizer::Tokenizer,
    vision::Grid,
};
use mlx_rs::{Array, Dtype};
use serde::Deserialize;
use std::{fs::File, io::Read, path::Path, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct Layout {
    token_ids: Vec<i32>,
    slots: Vec<Slot>,
    positions: Vec<[i32; 3]>,
    image_indices: Vec<i32>,
    patches: Vec<ImagePatch>,
    position: i32,
}

impl Layout {
    fn new() -> Self {
        Self {
            token_ids: Vec::new(),
            slots: Vec::new(),
            positions: Vec::new(),
            image_indices: Vec::new(),
            patches: Vec::new(),
            position: 0,
        }
    }

    fn text(&mut self, ids: &[i32]) {
        for &id in ids {
            self.slots.push(Slot {
                source: Source::Text,
                index: self.token_ids.len(),
            });
            self.positions.push([self.position; 3]);
            self.position += 1;
            self.token_ids.push(id);
        }
    }

    fn image(
        &mut self,
        source: Source,
        grid: [usize; 2],
        bbox: [f32; 4],
        vision_ids: [i32; 2],
        inside: Option<(i32, [usize; 2])>,
    ) -> i32 {
        self.text(&vision_ids[..1]);
        let start = self.position;
        let size = [bbox[2] / grid[1] as f32, bbox[3] / grid[0] as f32];
        for row in 0..grid[0] {
            for col in 0..grid[1] {
                let xy = [
                    bbox[0] + (col as f32 + 0.5) * size[0],
                    bbox[1] + (row as f32 + 0.5) * size[1],
                ];
                self.image_indices.push(self.slots.len() as i32);
                self.patches.push(ImagePatch {
                    position: xy,
                    size,
                    is_crop: source == Source::Crop,
                });
                self.slots.push(Slot {
                    source,
                    index: row * grid[1] + col,
                });
                self.positions
                    .push(if let Some((frame_start, frame_grid)) = inside {
                        patch_position(xy, frame_start, frame_grid)
                    } else {
                        [start, start + row as i32, start + col as i32]
                    });
            }
        }
        self.position += grid[0].max(grid[1]) as i32;
        self.text(&vision_ids[1..]);
        start
    }
}

fn patch_position(xy: [f32; 2], start: i32, grid: [usize; 2]) -> [i32; 3] {
    let col = ((xy[0].clamp(0.0, 1.0) * grid[1] as f32).floor() as usize).min(grid[1] - 1);
    let row = ((xy[1].clamp(0.0, 1.0) * grid[0] as f32).floor() as usize).min(grid[0] - 1);
    [start, start + row as i32, start + col as i32]
}

#[derive(Deserialize)]
struct History {
    rows: Vec<[f32; 5]>,
    times: Vec<f64>,
}

impl History {
    fn validate(&self) -> crate::Result<()> {
        require(
            self.rows.len() == 60 && self.times.len() == 60,
            "expected 60 history rows/times",
        )?;
        require(
            self.times.iter().all(|t| t.is_finite() && *t >= 0.0)
                && self.times.windows(2).all(|pair| pair[0] <= pair[1])
                && self.times[59] - self.times[0] <= 10.0,
            "invalid history times",
        )?;
        require(
            self.rows.iter().all(|r| {
                r.iter().all(|v| v.is_finite())
                    && r[..4].iter().all(|v| (0.0..=1.0).contains(v))
                    && (-1.0..=1.0).contains(&r[4])
            }),
            "invalid history cursor/buttons/scroll",
        )
    }
}

/// Upstream layout 2: actual timestamps and cursor positions linked to frame patches.
fn layout(
    tokenizer: &Tokenizer,
    prompt_ids: &[i32],
    frame_grid: [usize; 2],
    bbox: [f32; 4],
    history: &History,
) -> crate::Result<Layout> {
    history.validate()?;
    let mut layout = Layout::new();
    layout.text(prompt_ids);
    let frame_start = layout.image(
        Source::Frame,
        frame_grid,
        [0.0, 0.0, 1.0, 1.0],
        tokenizer.vision_ids(),
        None,
    );
    layout.image(
        Source::Crop,
        [21, 21],
        bbox,
        tokenizer.vision_ids(),
        Some((frame_start, frame_grid)),
    );
    for row in 0..60 {
        let rows_before_newest = 59 - row as i32;
        if rows_before_newest != 0 && (rows_before_newest - 2).rem_euclid(4) == 0 {
            let time = (history.times[row] - history.times[0]) as f32;
            layout.text(&tokenizer.encode(&format!("<{time:.2} seconds>"))?);
        }
        layout.slots.push(Slot {
            source: Source::State,
            index: row,
        });
        let state = history.rows[row];
        layout.positions.push(patch_position(
            [state[0], state[1]],
            frame_start,
            frame_grid,
        ));
    }
    for index in 0..4 {
        layout.slots.push(Slot {
            source: Source::Head,
            index,
        });
        layout.positions.push([layout.position; 3]);
        layout.position += 1;
    }
    require(
        layout.slots.len() <= crate::config::MAX_PREFIX_TOKENS,
        "prefix exceeds budget",
    )?;
    require(layout.token_ids.len() <= 512, "prefix text exceeds budget")?;
    Ok(layout)
}

pub fn predict_image(
    snapshot: &Path,
    image: &Path,
    instruction: &str,
    cursor: [f32; 2],
) -> Result<serde_json::Value> {
    require(
        cursor
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
        "invalid normalized cursor",
    )?;
    let image = RgbImage::read_ppm(image)?;
    let history = History {
        rows: vec![[cursor[0], cursor[1], 0.0, 0.0, 0.0]; 60],
        times: vec![0.0; 60],
    };
    predict(
        snapshot,
        [&image, &image],
        instruction,
        &history,
        Dtype::Bfloat16,
        None,
    )
}

pub fn predict_observation(
    snapshot: &Path,
    directory: &Path,
    instruction: &str,
    dtype: Dtype,
) -> Result<serde_json::Value> {
    predict_observation_with_dump(snapshot, directory, instruction, dtype, None)
}

/// Explicit developer diagnostics; writes prepared tensors only when requested.
pub fn predict_observation_with_dump(
    snapshot: &Path,
    directory: &Path,
    instruction: &str,
    dtype: Dtype,
    dump: Option<&Path>,
) -> Result<serde_json::Value> {
    let mut bytes = Vec::new();
    File::open(directory.join("history.json"))?
        .take(65_537)
        .read_to_end(&mut bytes)?;
    require(bytes.len() <= 65_536, "history file exceeds budget")?;
    let history: History = serde_json::from_slice(&bytes)?;
    let earlier = RgbImage::read_ppm(&directory.join("earlier.ppm"))?;
    let newest = RgbImage::read_ppm(&directory.join("newest.ppm"))?;
    predict(
        snapshot,
        [&earlier, &newest],
        instruction,
        &history,
        dtype,
        dump,
    )
}

fn task_prompt(width: usize, height: usize, instruction: &str) -> String {
    // Match the server's whitespace handling and LeRobot's trailing newline.
    let instruction = instruction.trim();
    let instruction = instruction
        .strip_prefix("Device: ")
        .and_then(|rest| rest.split_once(". "))
        .filter(|(device, _)| !device.is_empty() && !device.chars().any(char::is_whitespace))
        .map_or(instruction, |(_, task)| task);
    format!("Device: pc. Screen: {width}x{height}. Task: {instruction}\n")
}

fn predict(
    snapshot: &Path,
    frames: [&RgbImage; 2],
    instruction: &str,
    history: &History,
    dtype: Dtype,
    dump: Option<&Path>,
) -> Result<serde_json::Value> {
    history.validate()?;
    require(
        (frames[0].width, frames[0].height) == (frames[1].width, frames[1].height),
        "screen size changed between frames",
    )?;
    validate_request(instruction, frames[1].width as u32, frames[1].height as u32)?;
    crate::tokenizer::text_pieces(&task_prompt(frames[1].width, frames[1].height, instruction))?;
    mlx_rs::with_device(mlx_rs::Device::gpu(), || {
        Runner::load(snapshot, dtype)?.predict(frames, instruction, history, dump)
    })
}

/// Resident offline inference. Loading and SHA-256 verification happen once;
/// each observation still resets the decoder's per-prefix recurrent state.
pub struct Runner {
    model: Model,
    tokenizer: Tokenizer,
    config: DexterConfig,
    pub loaded: LoadReport,
    dtype: Dtype,
}

impl Runner {
    pub fn load(snapshot: &Path, dtype: Dtype) -> Result<Self> {
        configure_memory()?;
        let tokenizer = Tokenizer::load(&snapshot.join("processor/tokenizer.json"))?;
        let config = DexterConfig::from_json(include_bytes!("../fixtures/model-config.json"))?;
        let (model, loaded) =
            Model::load(&snapshot.join("pretrained_model/model.safetensors"), dtype)?;
        Ok(Self {
            model,
            tokenizer,
            config,
            loaded,
            dtype,
        })
    }

    pub fn predict_observation(
        &mut self,
        directory: &Path,
        instruction: &str,
        dump: Option<&Path>,
    ) -> Result<serde_json::Value> {
        let started = Instant::now();
        let mut bytes = Vec::new();
        File::open(directory.join("history.json"))?
            .take(65_537)
            .read_to_end(&mut bytes)?;
        require(bytes.len() <= 65_536, "history file exceeds budget")?;
        let history: History = serde_json::from_slice(&bytes)?;
        let earlier = RgbImage::read_ppm(&directory.join("earlier.ppm"))?;
        let newest = RgbImage::read_ppm(&directory.join("newest.ppm"))?;
        let read_seconds = started.elapsed().as_secs_f64();
        let mut result = self.predict([&earlier, &newest], instruction, &history, dump)?;
        result["read_seconds"] = serde_json::json!(read_seconds);
        result["request_seconds"] = serde_json::json!(started.elapsed().as_secs_f64());
        Ok(result)
    }

    fn predict(
        &mut self,
        frames: [&RgbImage; 2],
        instruction: &str,
        history: &History,
        dump: Option<&Path>,
    ) -> Result<serde_json::Value> {
        let preprocessing = Instant::now();
        let [earlier, image] = frames;
        history.validate()?;
        require(
            (earlier.width, earlier.height) == (image.width, image.height),
            "screen size changed between frames",
        )?;
        let last = history.rows[59];
        let cursor = [last[0], last[1]];
        validate_request(instruction, image.width as u32, image.height as u32)?;
        let tokenizer = &self.tokenizer;
        let prompt = task_prompt(image.width, image.height, instruction);
        let prompt_ids = tokenizer.encode(&prompt)?;
        // Upstream explicitly disables truncation; 48 is a padding length, not a cut.
        require(
            !prompt_ids.is_empty() && prompt_ids.len() <= 512,
            "invalid prompt length",
        )?;
        let (width, height) = native_size(image.width, image.height);
        let frame = image.resize(width, height);
        let (crop, bbox) = image.fovea(cursor);
        let frame_grid = [height / 32, width / 32];
        let layout = layout(tokenizer, &prompt_ids, frame_grid, bbox, history)?;
        let config = &self.config;
        let state: Vec<_> = history
            .rows
            .iter()
            .flat_map(|row| {
                [
                    (row[0] * image.width as f32 - config.pixel_mean_xy[0]) / config.pixel_scale_px,
                    (row[1] * image.height as f32 - config.pixel_mean_xy[1])
                        / config.pixel_scale_px,
                    2.0 * row[2] - 1.0,
                    2.0 * row[3] - 1.0,
                    2.0 * row[4] - 1.0,
                ]
            })
            .collect();
        let frame_patches = frame.temporal_patches(&earlier.resize(width, height))?;
        let crop_patches = crop.patches()?;
        if let Some(directory) = dump {
            std::fs::create_dir(directory)?; // No-clobber: never overwrite prior diagnostics.
            Array::from_slice(&state, &[1, 60, 5])
                .save_numpy(directory.join("projection_state.npy"))?;
            Array::from_slice(&frame_patches, &[(width * height / 256) as i32, 1536])
                .save_numpy(directory.join("frame_patches.npy"))?;
            Array::from_slice(&crop_patches, &[42 * 42, 1536])
                .save_numpy(directory.join("crop_patches.npy"))?;
            std::fs::write(
                directory.join("layout.json"),
                serde_json::to_vec(&serde_json::json!({
                    "token_ids": layout.token_ids, "slots": layout.slots, "positions": layout.positions,
                    "bbox": bbox, "prompt": prompt, "prompt_tokens": prompt_ids.len(),
                }))?,
            )?;
        }
        eprintln!(
            "Prepared {}x{} screenshot -> {}x{} frame, 672x672 fovea, {} prefix tokens",
            image.width,
            image.height,
            width,
            height,
            layout.slots.len()
        );
        let preprocess_seconds = preprocessing.elapsed().as_secs_f64();
        let state = Array::from_slice(&state, &[1, 60, 5]);
        let frame = Array::from_slice(&frame_patches, &[(width * height / 256) as i32, 1536]);
        let crop = Array::from_slice(&crop_patches, &[42 * 42, 1536]);
        let started = Instant::now();
        crate::profile::start();
        let prompt_indices: Vec<_> = (0..prompt_ids.len() as i32).collect();
        let prediction = self.model.predict(
            PreparedPrefix {
                token_ids: &layout.token_ids,
                projection_state: &state,
                frame: PatchImage {
                    patches: &frame,
                    grid: Grid {
                        height: height / 16,
                        width: width / 16,
                    },
                },
                crop: Some(PatchImage {
                    patches: &crop,
                    grid: Grid {
                        height: 42,
                        width: 42,
                    },
                }),
                slots: &layout.slots,
                positions: &layout.positions,
            },
            HeadLayout {
                image_indices: &layout.image_indices,
                prompt_indices: &prompt_indices,
                patches: &layout.patches,
            },
            last[2] > 0.5,
        )?;
        Ok(
            serde_json::json!({"load": self.loaded, "prediction": prediction,
            "forward_seconds": started.elapsed().as_secs_f64(),
            "profile_ms": crate::profile::finish(),
            "preprocess_seconds": preprocess_seconds,
            "inference_seconds": preprocessing.elapsed().as_secs_f64(),
            "mlx_peak_bytes": mlx_rs::memory::peak_memory()?,
            "source_size": [image.width, image.height], "rendered_size": [width, height],
            "prefix_tokens": layout.slots.len(), "prompt": prompt, "prompt_token_ids": prompt_ids,
            "text_token_ids": layout.token_ids,
            "cursor_normalized": cursor, "dtype": format!("{:?}", self.dtype),
            "history_seconds": history.times[59] - history.times[0],
            "pointer_source_pixels": [prediction.pointer_xy[0] * image.width as f32, prediction.pointer_xy[1] * image.height as f32],
            "note": "Experimental temporal screenshot prediction; no OS events, no full-checkpoint parity claim"}),
        )
    }
}

/// Local JSON-lines inference worker. No network, Python or desktop events.
pub fn worker(snapshot: &Path) -> Result<()> {
    use std::io::{BufRead, Write};
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Request {
        directory: std::path::PathBuf,
        instruction: String,
        dump: Option<std::path::PathBuf>,
    }
    mlx_rs::with_device(mlx_rs::Device::gpu(), || {
        let mut runner = Runner::load(snapshot, Dtype::Bfloat16)?;
        let mut output = std::io::stdout().lock();
        writeln!(
            output,
            "{}",
            serde_json::json!({"ready": true, "load": runner.loaded})
        )?;
        output.flush()?;
        for line in std::io::stdin().lock().lines() {
            let line = line?;
            require(line.len() <= 65_536, "worker request exceeds 64 KiB")?;
            let request: serde_json::Value = serde_json::from_str(&line)?;
            if request.get("command").and_then(|v| v.as_str()) == Some("stop") {
                break;
            }
            let request: Request = serde_json::from_value(request)?;
            let result = runner.predict_observation(
                &request.directory,
                &request.instruction,
                request.dump.as_deref(),
            )?;
            writeln!(output, "{}", result)?;
            output.flush()?;
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_matches_session_formatting_and_smolvla_newline() {
        // Upstream session.prompt -> format_task_prompt -> SmolVLANewLineProcessor.
        assert_eq!(
            task_prompt(1470, 956, "Click Profile"),
            "Device: pc. Screen: 1470x956. Task: Click Profile\n"
        );
        assert_eq!(
            task_prompt(1470, 956, "  Click Profile\n "),
            "Device: pc. Screen: 1470x956. Task: Click Profile\n"
        );
        assert_eq!(
            task_prompt(1470, 956, "Device: mac. Click Profile"),
            "Device: pc. Screen: 1470x956. Task: Click Profile\n"
        );
    }

    #[test]
    fn malformed_history_is_rejected_before_projection_and_native_allocation() {
        let mut history = History {
            rows: vec![[0.5, 0.5, 0.0, 0.0, 0.0]; 60],
            times: (0..60).map(|i| i as f64 / 30.0).collect(),
        };
        assert!(history.validate().is_ok());
        history.times[3] = 100.0;
        assert!(history.validate().is_err());
        history.times[3] = 0.1;
        history.rows[59][0] = f32::NAN;
        assert!(history.validate().is_err());
        history.rows.pop();
        assert!(history.validate().is_err());
    }

    #[test]
    fn geometry_is_row_major_and_crop_positions_link_to_frame() {
        let mut layout = Layout::new();
        layout.text(&[99, 98]);
        let start = layout.image(Source::Frame, [2, 3], [0.0, 0.0, 1.0, 1.0], [10, 11], None);
        assert_eq!(start, 3);
        assert_eq!(layout.positions[3], [3, 3, 3]);
        assert_eq!(layout.positions[8], [3, 4, 5]);
        assert_eq!(layout.positions[9], [6; 3]);
        assert_eq!(layout.patches[0].position, [1.0 / 6.0, 0.25]);
        layout.image(
            Source::Crop,
            [2, 2],
            [0.5, 0.5, 0.5, 0.5],
            [10, 11],
            Some((start, [2, 3])),
        );
        assert_eq!(layout.positions[11], [3, 4, 4]);
        assert_eq!(layout.positions[14], [3, 4, 5]);
        assert_eq!(patch_position([1.0; 2], start, [2, 3]), [3, 4, 5]);
    }
}
