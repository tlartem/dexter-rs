//! Bounded RGB8 input, antialiased bilinear rendering and Qwen patch order.
//! ImageIO decoding is an explicit native developer helper, not model code.
use crate::{Result, require};
use std::{fs::File, io::Read, path::Path};

pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>,
}

impl RgbImage {
    /// Narrow P6 contract emitted by the native bridge: no comments, 8-bit RGB.
    pub fn read_ppm(path: &Path) -> Result<Self> {
        let mut bytes = Vec::new();
        File::open(path)?
            .take(3 * crate::config::MAX_IMAGE_PIXELS + 129)
            .read_to_end(&mut bytes)?;
        let mut cursor = 0;
        let mut fields = Vec::new();
        for _ in 0..4 {
            let start = cursor;
            while cursor < bytes.len() && !bytes[cursor].is_ascii_whitespace() {
                cursor += 1;
            }
            require(cursor > start && cursor < 128, "invalid RGB header")?;
            fields.push(
                std::str::from_utf8(&bytes[start..cursor])
                    .map_err(|_| crate::Error::Invalid("non-ASCII RGB header".into()))?,
            );
            require(cursor < bytes.len(), "truncated RGB header")?;
            cursor += 1;
        }
        require(fields[0] == "P6" && fields[3] == "255", "expected RGB8 P6")?;
        let width: u32 = fields[1]
            .parse()
            .map_err(|_| crate::Error::Invalid("invalid width".into()))?;
        let height: u32 = fields[2]
            .parse()
            .map_err(|_| crate::Error::Invalid("invalid height".into()))?;
        crate::config::validate_request("RGB", width, height)?;
        require(
            bytes.len() - cursor == width as usize * height as usize * 3,
            "RGB payload length mismatch",
        )?;
        Ok(Self {
            width: width as usize,
            height: height as usize,
            pixels: bytes[cursor..].to_vec(),
        })
    }

    pub fn resize(&self, width: usize, height: usize) -> Self {
        if (width, height) == (self.width, self.height) {
            return Self {
                width,
                height,
                pixels: self.pixels.clone(),
            };
        }
        let horizontal = weights(self.width, width);
        let vertical = weights(self.height, height);
        let mut intermediate = vec![0.0f32; self.height * width * 3];
        for y in 0..self.height {
            for (x, taps) in horizontal.iter().enumerate() {
                for c in 0..3 {
                    intermediate[(y * width + x) * 3 + c] = taps
                        .iter()
                        .map(|&(i, w)| self.pixels[(y * self.width + i) * 3 + c] as f32 * w)
                        .sum();
                }
            }
        }
        let mut pixels = vec![0; width * height * 3];
        for (y, taps) in vertical.iter().enumerate() {
            for x in 0..width {
                for c in 0..3 {
                    let value: f32 = taps
                        .iter()
                        .map(|&(i, w)| intermediate[(i * width + x) * 3 + c] * w)
                        .sum();
                    pixels[(y * width + x) * 3 + c] =
                        value.round_ties_even().clamp(0.0, 255.0) as u8;
                }
            }
        }
        Self {
            width,
            height,
            pixels,
        }
    }

    pub fn fovea(&self, cursor: [f32; 2]) -> (Self, [f32; 4]) {
        let window = 224usize;
        let origin = [self.width, self.height].map(|size| size as i32 - window as i32);
        let xy: [i32; 2] = std::array::from_fn(|i| {
            let size = [self.width, self.height][i] as f32;
            ((cursor[i] * size).round_ties_even() as i32 - window as i32 / 2)
                .clamp(origin[i].min(0), origin[i].max(0))
        });
        let mut pixels = vec![0; window * window * 3];
        for y in 0..window {
            for x in 0..window {
                let sx = xy[0] + x as i32;
                let sy = xy[1] + y as i32;
                if sx >= 0 && sy >= 0 && sx < self.width as i32 && sy < self.height as i32 {
                    let source = (sy as usize * self.width + sx as usize) * 3;
                    let target = (y * window + x) * 3;
                    pixels[target..target + 3].copy_from_slice(&self.pixels[source..source + 3]);
                }
            }
        }
        (
            Self {
                width: window,
                height: window,
                pixels,
            }
            .resize(672, 672),
            [
                xy[0] as f32 / self.width as f32,
                xy[1] as f32 / self.height as f32,
                window as f32 / self.width as f32,
                window as f32 / self.height as f32,
            ],
        )
    }

    /// One observed frame repeated twice at cold start. Flatten order is
    /// [merged-row,merged-col,inner-row,inner-col,channel,time,patch-y,patch-x].
    pub fn patches(&self) -> Result<Vec<f32>> {
        self.temporal_patches(self)
    }

    pub fn temporal_patches(&self, earlier: &Self) -> Result<Vec<f32>> {
        require((self.width, self.height) == (earlier.width, earlier.height), "temporal frame size mismatch")?;
        require(
            self.width.is_multiple_of(32) && self.height.is_multiple_of(32),
            "image is not on the merged patch grid",
        )?;
        let mut flat = Vec::with_capacity(self.width * self.height * 3 * 2);
        for br in 0..self.height / 32 {
            for bc in 0..self.width / 32 {
                for ir in 0..2 {
                    for ic in 0..2 {
                        for c in 0..3 {
                            for frame in [earlier, self] {
                                for py in 0..16 {
                                    for px in 0..16 {
                                        let y = br * 32 + ir * 16 + py;
                                        let x = bc * 32 + ic * 16 + px;
                                        flat.push(
                                            (frame.pixels[(y * self.width + x) * 3 + c] as f32
                                                / 255.0
                                                - 0.5)
                                                / 0.5,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(flat)
    }
}

fn weights(input: usize, output: usize) -> Vec<Vec<(usize, f32)>> {
    let scale = input as f64 / output as f64;
    let support = scale.max(1.0);
    (0..output)
        .map(|i| {
            let center = (i as f64 + 0.5) * scale;
            let start = ((center - support + 0.5) as isize).max(0) as usize;
            let end = ((center + support + 0.5) as usize).min(input);
            let mut taps: Vec<_> = (start..end)
                .map(|j| {
                    (
                        j,
                        (1.0 - ((j as f64 + 0.5 - center) / support).abs()).max(0.0) as f32,
                    )
                })
                .collect();
            let sum: f32 = taps.iter().map(|(_, w)| w).sum();
            for (_, weight) in &mut taps {
                *weight /= sum;
            }
            taps
        })
        .collect()
}

/// Qwen smart_resize, factor 32, min 65,536, max 518,400 pixels.
pub fn native_size(width: usize, height: usize) -> (usize, usize) {
    let factor = 32.0;
    let mut w = (width as f64 / factor).round_ties_even().max(1.0) as usize * 32;
    let mut h = (height as f64 / factor).round_ties_even().max(1.0) as usize * 32;
    if w * h > 518_400 {
        let beta = ((width * height) as f64 / 518_400.0).sqrt();
        w = (width as f64 / beta / factor).floor().max(1.0) as usize * 32;
        h = (height as f64 / beta / factor).floor().max(1.0) as usize * 32;
    } else if w * h < 65_536 {
        let beta = (65_536.0 / (width * height) as f64).sqrt();
        w = (width as f64 * beta / factor).ceil() as usize * 32;
        h = (height as f64 * beta / factor).ceil() as usize * 32;
    }
    (w, h)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patch_order_preserves_channels_time_and_merge_groups() {
        let image = RgbImage {
            width: 64,
            height: 32,
            pixels: (0..32)
                .flat_map(|y| (0..64).flat_map(move |x| [x as u8, y as u8, 255]))
                .collect(),
        };
        let flat = image.patches().unwrap();
        let norm = |v: u8| (v as f32 / 255.0 - 0.5) / 0.5;
        assert_eq!(flat.len(), 8 * 1536);
        assert_eq!(flat[0], norm(0));
        assert_eq!(flat[16], norm(0));
        assert_eq!(flat[256], norm(0)); // repeated temporal plane
        assert_eq!(flat[1024], 1.0); // blue channel
        assert_eq!(flat[1536], norm(16));
        assert_eq!(flat[4 * 1536], norm(32));
    }

    #[test]
    fn temporal_planes_are_earlier_then_newest_not_duplicates() {
        let earlier = RgbImage { width: 32, height: 32, pixels: vec![0; 32 * 32 * 3] };
        let newest = RgbImage { width: 32, height: 32, pixels: vec![255; 32 * 32 * 3] };
        let flat = newest.temporal_patches(&earlier).unwrap();
        assert_eq!(&flat[..256], &[-1.0; 256]);
        assert_eq!(&flat[256..512], &[1.0; 256]);
        assert_eq!(&flat[512..768], &[-1.0; 256]);
    }

    #[test]
    fn resize_preserves_constants_and_fovea_is_clamped() {
        let image = RgbImage {
            width: 400,
            height: 300,
            pixels: vec![123; 400 * 300 * 3],
        };
        assert!(image.resize(192, 128).pixels.iter().all(|v| *v == 123));
        let (crop, bbox) = image.fovea([0.0, 0.0]);
        assert_eq!((crop.width, crop.height), (672, 672));
        assert_eq!(&bbox[..2], &[0.0, 0.0]);
        assert_eq!(native_size(2000, 1300), (864, 576));
    }
}
