//! Glyphs and other sprites that only have a coverage and are drawn in one color.

use std::ops::Range;

use crate::DamageRegion;
use gpui::{
    Bounds, ContentMask, GlyphCorrection, Hsla, MonochromeSprite, ScaledPixels, SubpixelSprite,
    TransformationMatrix,
};

use crate::{
    Canvas,
    atlas::Tiles,
    blend::{self, Channels, Color},
    cache::Cache,
    renderer::covered,
    sample::{BLOCK, Columns, Position, Scaler, Texel, Tile},
};

/// Draws glyphs, and remembers how to correct them for the latest colors.
pub(crate) struct Glyphs {
    correction: GlyphCorrection,
    inks: Cache<Ink, 5, 64>,
    /// Memory for sprites that don't show their tile as it is.
    coverage: Vec<u8>,
    subpixel_coverage: Vec<u32>,
}

/// A text color with the weight that every coverage gives it, for each channel of a pixel.
struct Ink {
    channels: [Channels; 4],
    /// One table for all channels. Subpixel glyphs have three, one for each subpixel, whose weights
    /// are only in the channel of that subpixel, so that joining them gives the weights of a pixel.
    weights: Vec<[Channels; 256]>,
}

impl Default for Glyphs {
    fn default() -> Self {
        Self {
            correction: GlyphCorrection::from_env(),
            inks: Cache::default(),
            coverage: Vec::new(),
            subpixel_coverage: Vec::new(),
        }
    }
}

impl Glyphs {
    pub(crate) fn draw_monochrome(
        &mut self,
        sprite: &MonochromeSprite,
        tiles: Tiles<'_>,
        canvas: &mut Canvas<'_>,
        region: DamageRegion,
    ) {
        if !reaches(&sprite.bounds, &sprite.transformation, region) {
            return;
        }
        let Some(tile) = tiles.monochrome(&sprite.tile) else {
            return;
        };
        let mut buffer = std::mem::take(&mut self.coverage);
        if let Some((area, tile)) = place(
            tile,
            &sprite.bounds,
            &sprite.content_mask,
            &sprite.transformation,
            region,
            &mut buffer,
        ) {
            let ink = ink(&mut self.inks, sprite.color, false, &self.correction);
            let stride = canvas.stride();
            let pixels = canvas.pixels_from(area.left, area.top);
            with_whole_blocks(pixels, stride, &tile, |pixels| {
                ink.blend_monochrome(pixels, stride, tile);
            });
        }
        self.coverage = buffer;
    }

    pub(crate) fn draw_subpixel(
        &mut self,
        sprite: &SubpixelSprite,
        is_bgr: bool,
        tiles: Tiles<'_>,
        canvas: &mut Canvas<'_>,
        region: DamageRegion,
    ) {
        if !reaches(&sprite.bounds, &sprite.transformation, region) {
            return;
        }
        let Some(tile) = tiles.subpixel(&sprite.tile) else {
            return;
        };
        let mut buffer = std::mem::take(&mut self.subpixel_coverage);
        if let Some((area, tile)) = place(
            tile,
            &sprite.bounds,
            &sprite.content_mask,
            &sprite.transformation,
            region,
            &mut buffer,
        ) {
            let ink = ink(&mut self.inks, sprite.color, true, &self.correction);
            let stride = canvas.stride();
            let pixels = canvas.pixels_from(area.left, area.top);
            with_whole_blocks(pixels, stride, &tile, |pixels| {
                ink.blend_subpixel(pixels, stride, tile, is_bgr);
            });
        }
        self.subpixel_coverage = buffer;
    }
}

fn ink<'a>(
    inks: &'a mut Cache<Ink, 5, 64>,
    color: Hsla,
    is_subpixel: bool,
    correction: &GlyphCorrection,
) -> &'a Ink {
    let Hsla { h, s, l, a } = color;
    let [h, s, l, a] = [h, s, l, a].map(f32::to_bits);
    inks.get([u32::from(is_subpixel), h, s, l, a], || {
        Ink::new(blend::color(color), is_subpixel, correction)
    })
}

impl Ink {
    /// Follows `apply_contrast_and_gamma_correction` in the shaders of `gpui_renderer_wgpu`.
    fn new(color: Color, is_subpixel: bool, correction: &GlyphCorrection) -> Self {
        let [b, g, r, alpha] = color;
        let brightness = 0.30 * r + 0.59 * g + 0.11 * b;
        let contrast = if is_subpixel {
            correction.subpixel_enhanced_contrast
        } else {
            correction.grayscale_enhanced_contrast
        } * (4.0 * (0.75 - brightness)).clamp(0.0, 1.0);
        let weights = |brightness: f32, channels: Range<usize>| {
            let [x, y, z, w] = correction.gamma_ratios;
            std::array::from_fn(|coverage| {
                let coverage = coverage as f32 / 255.0;
                let contrasted = coverage * (contrast + 1.0) / (coverage * contrast + 1.0);
                let gamma = (x * brightness + y) * contrasted + (z * brightness + w);
                let corrected = contrasted + contrasted * (1.0 - contrasted) * gamma;
                let mut weights = [0; 4];
                weights[channels.clone()].fill(blend::weight(corrected.clamp(0.0, 1.0) * alpha));
                weights
            })
        };
        Self {
            channels: [blend::channels(color); 4],
            weights: if is_subpixel {
                // The window stays as transparent as it is.
                vec![weights(b, 0..1), weights(g, 1..2), weights(r, 2..3)]
            } else {
                vec![weights(brightness, 0..4)]
            },
        }
    }

    #[inline(never)]
    fn blend_monochrome(&self, pixels: &mut [u32], stride: usize, tile: Tile<'_, u8>) {
        let [weights] = self.weights.as_slice() else {
            return;
        };
        for_each_block(pixels, stride, tile, |pixels, coverage| {
            if *coverage != [0; BLOCK] {
                let weights = coverage.map(|coverage| weights[usize::from(coverage)]);
                blend::blend_looked_up(pixels, &self.channels, &weights);
            }
        });
    }

    #[inline(never)]
    fn blend_subpixel(&self, pixels: &mut [u32], stride: usize, tile: Tile<'_, u32>, is_bgr: bool) {
        let [blue, green, red] = self.weights.as_slice() else {
            return;
        };
        let [first, last] = if is_bgr { [red, blue] } else { [blue, red] };
        for_each_block(pixels, stride, tile, |pixels, coverage| {
            let [a, b, c, d] = *coverage;
            if (a | b | c | d) & 0x00ff_ffff == 0 {
                return;
            }
            // Joined as a whole, the weights of a pixel take three loads instead of three loads
            // and three moves into their places.
            let weights = coverage.map(|coverage| {
                let [one, two, three, _] = coverage.to_le_bytes().map(usize::from);
                let [one, two, three] = [first[one], green[two], last[three]];
                std::array::from_fn(|channel| one[channel] | two[channel] | three[channel])
            });
            blend::blend_looked_up(pixels, &self.channels, &weights);
        });
    }
}

/// Calls `blend` for every block of a tile and the pixels under it. The tile starts at the first
/// of `pixels`, whose rows are `stride` apart.
#[inline(always)]
fn for_each_block<T: Texel>(
    mut pixels: &mut [u32],
    stride: usize,
    tile: Tile<'_, T>,
    blend: impl Fn(&mut [u32; BLOCK], &[T; BLOCK]),
) {
    debug_assert!(tile.is_padded);
    let width = tile.width.next_multiple_of(BLOCK);
    let mut texels = tile.texels;
    for _ in 0..tile.height {
        let blocks = texels[..width].as_chunks().0;
        for (pixels, texels) in pixels[..width].as_chunks_mut().0.iter_mut().zip(blocks) {
            blend(pixels, texels);
        }
        texels = texels.get(tile.stride..).unwrap_or_default();
        pixels = pixels.get_mut(stride..).unwrap_or_default();
    }
}

/// Calls `blend` with pixels that go on long enough for a tile in whole blocks. In the bottom
/// right corner of the canvas, that takes a copy.
fn with_whole_blocks<T>(
    pixels: &mut [u32],
    stride: usize,
    tile: &Tile<'_, T>,
    blend: impl FnOnce(&mut [u32]),
) {
    let length = (tile.height - 1) * stride + tile.width.next_multiple_of(BLOCK);
    if length <= pixels.len() {
        return blend(pixels);
    }
    let mut copy = pixels.to_vec();
    copy.resize(length, 0);
    blend(&mut copy);
    pixels.copy_from_slice(&copy[..pixels.len()]);
}

/// Whether a sprite can cover a pixel of `region`. Of a frame that changed in a few places, most
/// can't, so this comes before anything that takes longer.
fn reaches(
    bounds: &Bounds<ScaledPixels>,
    transformation: &TransformationMatrix,
    region: DamageRegion,
) -> bool {
    let Bounds { origin, size } = transformed_bounds(transformation, *bounds);
    let [left, top] = [origin.x.as_f32(), origin.y.as_f32()];
    left <= region.right as f32
        && top <= region.bottom as f32
        && left + size.width.as_f32() >= region.left as f32
        && top + size.height.as_f32() >= region.top as f32
}

trait GlyphTexel: Texel {
    const FAST_UNIFORM_COLUMNS: bool;
}

impl GlyphTexel for u8 {
    const FAST_UNIFORM_COLUMNS: bool = true;
}

impl GlyphTexel for u32 {
    // Packed subpixel masks already mix consecutive columns efficiently.
    const FAST_UNIFORM_COLUMNS: bool = false;
}

/// Finds out which pixels a sprite covers, and makes a tile with their coverage.
fn place<'a, T: GlyphTexel>(
    tile: Tile<'a, T>,
    bounds: &Bounds<ScaledPixels>,
    mask: &ContentMask<ScaledPixels>,
    transformation: &TransformationMatrix,
    region: DamageRegion,
    buffer: &'a mut Vec<T>,
) -> Option<(DamageRegion, Tile<'a, T>)> {
    let transformed = transformed_bounds(transformation, *bounds);
    let area = covered(&transformed, mask, region);
    if area.is_empty() {
        return None;
    }
    let [[xx, xy], [yx, yy]] = transformation.rotation_scale;
    if xy != 0.0 || yx != 0.0 {
        let tile = rotate(tile, bounds, transformation, area, buffer)?;
        return Some((area, tile));
    }
    let origin = transformed.origin.map(|position| position.as_f32());
    let size = transformed.size.map(|length| length.as_f32());
    let columns = area.left..area.right;
    let rows = area.top..area.bottom;
    let is_whole = |position: f32| position as i32 as f32 == position;
    let shrinks_by = |factor: usize| {
        xx > 0.0
            && yy > 0.0
            && is_whole(origin.x)
            && is_whole(origin.y)
            && size.width * factor as f32 == tile.width as f32
            && size.height * factor as f32 == tile.height as f32
    };
    let from = |start: f32, range: &Range<i32>| {
        (range.start - start as i32) as usize..(range.end - start as i32) as usize
    };
    if shrinks_by(1) {
        let part = tile.part(from(origin.x, &columns), from(origin.y, &rows), buffer);
        return Some((area, part));
    }
    // GPUI rasterizes icons at twice their size.
    if shrinks_by(2) {
        let (columns, rows) = (from(origin.x, &columns), from(origin.y, &rows));
        let part = Tile::build(buffer, columns.len(), rows.len(), |y, row| {
            tile.halve_row(columns.clone(), rows.start + y, row);
        });
        return Some((area, part));
    }
    // A mirrored sprite starts at its right or bottom edge.
    let along = |scale: f32, start: f32, length: f32| {
        if scale < 0.0 {
            (start + length, -length)
        } else {
            (start, length)
        }
    };
    let (left, width) = along(xx, origin.x, size.width);
    let (top, height) = along(yy, origin.y, size.height);
    let (across, down) = (columns.len(), rows.len());
    if let Some(start) = consecutive_texels(columns.clone(), left, width, tile.width) {
        let scaled = Tile::build(buffer, across, down, |offset, row| {
            let pixel = area.top + offset as i32;
            let y = Position::new((pixel as f32 + 0.5 - top) / height, tile.height);
            let part = |index: u32| &tile.row(index as usize)[start..start + across];
            T::mix_rows(row, part(y.first), part(y.second), y.weight);
        });
        return Some((area, scaled));
    }
    if let Some(start) = consecutive_texels(rows.clone(), top, height, tile.height) {
        if T::FAST_UNIFORM_COLUMNS
            && let Some(columns) = UniformColumns::new(columns.clone(), left, width, tile.width)
        {
            let scaled = Tile::build(buffer, across, down, |y, row| {
                columns.mix_row(row, tile.row(start + y));
            });
            return Some((area, scaled));
        }
        let columns = Columns::new(
            Position::along(columns, left, width, tile.width),
            tile.width,
        );
        let scaled = Tile::build(buffer, across, down, |y, row| {
            T::mix_columns(row, tile.row(start + y), &columns);
        });
        return Some((area, scaled));
    }
    let columns = Position::along(columns, left, width, tile.width);
    let mut scaler = Scaler::new(columns, tile.width);
    let rows = Position::along(rows, top, height, tile.height).collect::<Vec<_>>();
    let scaled = Tile::build(buffer, across, down, |y, row| {
        scaler.sample_row(&tile, rows[y], row);
    });
    Some((area, scaled))
}

/// A horizontally shifted glyph with uniform sampling weights except at the edges.
struct UniformColumns {
    first: Position,
    middle: Position,
    last: Position,
}

impl UniformColumns {
    fn new(pixels: Range<i32>, origin: f32, length: f32, texels: usize) -> Option<Self> {
        let count = pixels.len();
        if count < 3 || length != texels as f32 {
            return None;
        }
        let mut positions = Position::along(pixels, origin, length, texels);
        let first = positions.next()?;
        let middle = positions.next()?;
        if middle.second != middle.first + 1 {
            return None;
        }
        let mut previous = middle;
        for position in positions.by_ref().take(count - 3) {
            if position.first != previous.first + 1
                || position.second != position.first + 1
                || position.weight != middle.weight
            {
                return None;
            }
            previous = position;
        }
        let last = positions.next()?;
        Some(Self {
            first,
            middle,
            last,
        })
    }

    fn mix_row<T: Texel>(&self, row: &mut [T], texels: &[T]) {
        let mix = |position: Position| {
            texels[position.first as usize].mix(texels[position.second as usize], position.weight)
        };
        let last = row.len() - 1;
        row[0] = mix(self.first);
        row[last] = mix(self.last);
        let start = self.middle.first as usize;
        T::mix_rows(
            &mut row[1..last],
            &texels[start..],
            &texels[start + 1..],
            self.middle.weight,
        );
    }
}

fn consecutive_texels(
    pixels: Range<i32>,
    origin: f32,
    length: f32,
    texels: usize,
) -> Option<usize> {
    if length != texels as f32 || origin.fract() != 0.0 {
        return None;
    }
    let start = usize::try_from(pixels.start.checked_sub(origin as i32)?).ok()?;
    Position::along(pixels, origin, length, texels)
        .enumerate()
        .all(|(i, p)| p.weight == 0 && p.first as usize == start + i)
        .then_some(start)
}

fn rotate<'a, T: Texel>(
    tile: Tile<'_, T>,
    bounds: &Bounds<ScaledPixels>,
    transformation: &TransformationMatrix,
    area: DamageRegion,
    buffer: &'a mut Vec<T>,
) -> Option<Tile<'a, T>> {
    let [[xx, xy], [yx, yy]] = transformation.rotation_scale;
    let [translate_x, translate_y] = transformation.translation;
    let determinant = xx * yy - xy * yx;
    if determinant == 0.0 || !determinant.is_finite() {
        return None;
    }
    let [left, top] = [bounds.origin.x, bounds.origin.y].map(|position| position.as_f32());
    let [width, height] = [bounds.size.width, bounds.size.height].map(|length| length.as_f32());
    let corners = [
        (left, top),
        (left + width, top),
        (left + width, top + height),
        (left, top + height),
    ]
    .map(|(x, y)| {
        // Graphics hardware also rounds corners to 1/256 of a pixel.
        [xx * x + xy * y + translate_x, yx * x + yy * y + translate_y]
            .map(|position| (position * 256.0).round() as i64)
    });
    let columns = (area.right - area.left) as usize;
    let rows = (area.bottom - area.top) as usize;
    Some(Tile::build(buffer, columns, rows, |row, texels| {
        let y = area.top + row as i32;
        let columns = columns_inside(&corners, y);
        let from_top = y as f32 + 0.5 - translate_y;
        for x in columns.start.max(area.left)..columns.end.min(area.right) {
            let from_left = x as f32 + 0.5 - translate_x;
            let across = (yy * from_left - xy * from_top) / determinant;
            let down = (xx * from_top - yx * from_left) / determinant;
            texels[(x - area.left) as usize] = tile.sample(
                Position::new((across - left) / width, tile.width),
                Position::new((down - top) / height, tile.height),
            );
        }
    }))
}

/// The pixels of row `y` whose centers are inside a convex shape. Its corners are given in 1/256
/// of a pixel. A center on the left or upper edge is inside, one on the others isn't.
fn columns_inside(corners: &[[i64; 2]; 4], y: i32) -> Range<i32> {
    let center = i64::from(y) * 256 + 128;
    let (mut start, mut end) = (i32::MAX, i32::MIN);
    for (index, from) in corners.iter().enumerate() {
        let to = corners[(index + 1) % corners.len()];
        let (upper, lower) = if from[1] < to[1] {
            (*from, to)
        } else {
            (to, *from)
        };
        if !(upper[1]..lower[1]).contains(&center) {
            continue;
        }
        // The first pixel whose center isn't to the left of where the edge crosses the row.
        let height = lower[1] - upper[1];
        let crossing = upper[0] * height + (lower[0] - upper[0]) * (center - upper[1]);
        let column = -(128 * height - crossing).div_euclid(256 * height);
        let column = column.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        start = start.min(column);
        end = end.max(column);
    }
    start..end
}

/// Whether a sprite with this transformation is drawn where its bounds are.
#[inline(always)]
pub(crate) fn is_unit(matrix: &TransformationMatrix) -> bool {
    let [[xx, xy], [yx, yy]] = matrix.rotation_scale;
    let [tx, ty] = matrix.translation;
    // As integers, all six numbers are compared at once.
    [xx, xy, yx, yy, tx, ty].map(f32::to_bits) == [1.0, 0.0, 0.0, 1.0, 0.0, 0.0].map(f32::to_bits)
}

pub(crate) fn transformed_bounds(
    matrix: &TransformationMatrix,
    bounds: Bounds<ScaledPixels>,
) -> Bounds<ScaledPixels> {
    if is_unit(matrix) {
        return bounds;
    }
    let [[xx, xy], [yx, yy]] = matrix.rotation_scale;
    let [tx, ty] = matrix.translation;
    let [first, rest @ ..] = [
        bounds.origin,
        bounds.top_right(),
        bounds.bottom_left(),
        bounds.bottom_right(),
    ]
    .map(|p| {
        gpui::point(
            ScaledPixels(xx * p.x.0 + xy * p.y.0 + tx),
            ScaledPixels(yx * p.x.0 + yy * p.y.0 + ty),
        )
    });
    Bounds::from_corners(
        rest.iter().fold(first, |min, p| min.min(p)),
        rest.iter().fold(first, |max, p| max.max(p)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{point, size};

    #[test]
    fn horizontally_shifted_columns_match_independent_samples() {
        let mut compared = 0;
        for width in (1usize..=128).chain([255, 256, 257, 511, 512, 1920, 3840]) {
            let mono: Vec<u8> = (0..width).map(|x| ((x * 37 + x / 7) % 256) as u8).collect();
            let subpixel: Vec<u32> = (0..width)
                .map(|x| (x as u32).wrapping_mul(0x2916_fa83))
                .collect();
            for offset in [
                -1.25f32, -0.5, -0.125, 0.0, 0.125, 0.33, 0.5, 0.875, 1.75, 65536.25,
            ] {
                let origin = offset.floor() as i32;
                let length = width as f32;
                for clip in [0, width / 3, width.saturating_sub(3)] {
                    for end_clip in [0, width / 4] {
                        let range = origin + clip as i32..origin + (width - end_clip) as i32;
                        let Some(columns) =
                            UniformColumns::new(range.clone(), offset, length, width)
                        else {
                            continue;
                        };
                        compared += range.len();
                        let positions = Position::along(range.clone(), offset, length, width);
                        let expected_mono: Vec<_> = positions
                            .map(|p| mono[p.first as usize].mix(mono[p.second as usize], p.weight))
                            .collect();
                        let positions = Position::along(range.clone(), offset, length, width);
                        let expected_subpixel: Vec<_> = positions
                            .map(|p| {
                                subpixel[p.first as usize]
                                    .mix(subpixel[p.second as usize], p.weight)
                            })
                            .collect();
                        let mut output_mono = vec![0; range.len()];
                        let mut output_subpixel = vec![0; range.len()];
                        columns.mix_row(&mut output_mono, &mono);
                        columns.mix_row(&mut output_subpixel, &subpixel);
                        assert_eq!(output_mono, expected_mono, "{width}, {offset}, {range:?}");
                        assert_eq!(
                            output_subpixel, expected_subpixel,
                            "{width}, {offset}, {range:?}"
                        );
                    }
                }
            }
        }
        assert!(compared > 100_000);
        assert!(UniformColumns::new(0..10, 0.25, 10.0, 10).is_some());
        assert!(UniformColumns::new(0..10, 0.25, 12.5, 10).is_none());
        assert!(UniformColumns::new(0..10, 10.25, -10.0, 10).is_none());
        assert!(UniformColumns::new(0..2, 0.25, 10.0, 10).is_none());
        assert!(UniformColumns::new(33_554_432..33_554_440, 33_554_432.0, 8.0, 8).is_none());
    }

    #[test]
    fn scrolling_clipped_glyphs_matches_sampling_both_axes() {
        assert_eq!(consecutive_texels(4..9, 2., 8., 8), Some(2));
        assert_eq!(consecutive_texels(0..11, 0., 11., 11), None);
        for side in [8, 11, 24] {
            let mut source = Vec::new();
            let tile = Tile::build(&mut source, side, side, |y, row| {
                for (x, pixel) in row.iter_mut().enumerate() {
                    *pixel = ((x * 53 + y * 137) % 256) as u8;
                }
            });
            let length = side as f32;
            for (left, top, width, height) in [
                (-1., 0.25, length, length),
                (0.25, -1., length, length),
                (0., -0.75, length, length * 1.5),
                (-0.75, 0., length * 1.5, length),
            ] {
                let bounds = Bounds {
                    origin: point(ScaledPixels(left), ScaledPixels(top)),
                    size: size(ScaledPixels(width), ScaledPixels(height)),
                };
                let region = DamageRegion {
                    left: 1,
                    top: 1,
                    right: side as i32 - 1,
                    bottom: side as i32 - 1,
                };
                let mut buffer = Vec::new();
                let (area, result) = place(
                    tile,
                    &bounds,
                    &ContentMask { bounds },
                    &TransformationMatrix::unit(),
                    region,
                    &mut buffer,
                )
                .expect("glyph intersects the clip");
                assert_eq!(area, region);
                let rows = Position::along(area.top..area.bottom, top, height, side);
                for (i, y) in rows.enumerate() {
                    let columns = Position::along(area.left..area.right, left, width, side);
                    for (j, x) in columns.enumerate() {
                        assert_eq!(result.row(i)[j], tile.sample(x, y));
                    }
                }
            }
        }
    }

    const COLORS: [Color; 4] = [
        [0.0, 0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0, 1.0],
        [0.13, 0.47, 0.89, 1.0],
        [0.9, 0.3, 0.2, 0.55],
    ];

    /// One weight for each coverage, for all channels or for those of a pixel.
    fn weights(ink: &Ink, channel: usize) -> [u16; 256] {
        let table = &ink.weights[channel % ink.weights.len()];
        table.map(|weights| weights[channel])
    }

    #[test]
    fn a_table_of_a_subpixel_only_has_weights_in_its_channel() {
        for color in COLORS {
            let ink = Ink::new(color, true, &GlyphCorrection::from_env());
            assert_eq!(ink.weights.len(), 3);
            for (subpixel, table) in ink.weights.iter().enumerate() {
                assert!(table[1..].iter().all(|weights| weights[subpixel] > 0));
                for channel in (0..4).filter(|channel| *channel != subpixel) {
                    assert!(table.iter().all(|weights| weights[channel] == 0));
                }
            }
        }
    }

    #[test]
    fn a_glyph_blends_each_channel_by_its_own_coverage() {
        let noise = |index: usize| (index as u32 + 1).wrapping_mul(0x9e37_79b9);
        let (stride, height) = (16, 5);
        let below = std::array::from_fn::<_, 80, _>(|index| noise(index).rotate_left(11));
        for (color, width) in COLORS.into_iter().zip([1, 4, 7, 13]) {
            let channels = blend::channels(color);
            for is_bgr in [false, true] {
                let ink = Ink::new(color, true, &GlyphCorrection::from_env());
                let mut texels = Vec::new();
                let tile = Tile::build(&mut texels, width, height, |y, row| {
                    for (x, texel) in row.iter_mut().enumerate() {
                        // Some blocks are empty, and the upper byte says nothing.
                        *texel = if y == 2 { 0 } else { noise(y * width + x) };
                    }
                });
                let mut pixels = below;
                ink.blend_subpixel(&mut pixels, stride, tile, is_bgr);
                for (index, (after, before)) in pixels.into_iter().zip(below).enumerate() {
                    let (x, y) = (index % stride, index / stride);
                    let coverage = if x < width { tile.row(y)[x] } else { 0 };
                    let mut expected = before.to_le_bytes();
                    let coverage = coverage.to_le_bytes();
                    for channel in 0..3 {
                        let subpixel = if is_bgr { 2 - channel } else { channel };
                        let weight = weights(&ink, channel)[usize::from(coverage[subpixel])];
                        let byte = &mut expected[channel];
                        *byte = blend::mix(channels[channel], weight, *byte);
                    }
                    let bytes = after.to_le_bytes();
                    assert_eq!(bytes[..3], expected[..3], "pixel {x}, {y} of {width}");
                    assert_eq!(bytes[3], before.to_le_bytes()[3], "pixel {x}, {y}");
                }
            }
        }
    }
}
