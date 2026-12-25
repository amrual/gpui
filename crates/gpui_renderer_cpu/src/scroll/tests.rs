use super::*;
use crate::{Canvas, CpuRenderer};
use anyhow::{Context as _, Result};
use gpui::{
    AtlasKey, Background, DevicePixels, FontId, GlyphId, ImageId, PathBuilder, Pixels,
    PlatformAtlas as _, Point, Primitive, RenderGlyphParams, RenderImageParams, RenderSvgParams,
    checkerboard, linear_color_stop, linear_gradient, pattern_slash, point, px, size,
};

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 16
    }

    fn below(&mut self, end: u64) -> u64 {
        self.next() % end
    }

    fn one_in(&mut self, times: u64) -> bool {
        self.below(times) == 0
    }

    fn pick<T: Copy>(&mut self, all: &[T]) -> T {
        all[self.below(all.len() as u64) as usize]
    }

    fn color(&mut self) -> Hsla {
        let alpha = self.pick(&[1.0, 1.0, 0.5, 0.07]);
        gpui::hsla(self.below(100) as f32 / 100.0, 0.7, 0.4, alpha)
    }
}

fn bounds(x: f32, y: f32, width: f32, height: f32) -> Bounds<ScaledPixels> {
    Bounds {
        origin: point(x.into(), y.into()),
        size: size(width.into(), height.into()),
    }
}

fn mask(bounds: Bounds<ScaledPixels>) -> ContentMask<ScaledPixels> {
    ContentMask { bounds }
}

fn box_of(
    bounds: Bounds<ScaledPixels>,
    clip: ContentMask<ScaledPixels>,
    background: impl Into<Background>,
) -> Quad {
    Quad {
        bounds,
        content_mask: clip,
        background: background.into(),
        ..Quad::default()
    }
}

struct Tiles {
    letters: Vec<AtlasTile>,
    subpixel_letters: Vec<AtlasTile>,
    images: Vec<AtlasTile>,
}

const LETTER: [i32; 2] = [7, 10];
const IMAGE: [i32; 2] = [60, 40];

/// `version` tells apart the images that take each other's place in the atlas.
fn insert_image(renderer: &CpuRenderer, id: usize, version: usize) -> Result<AtlasTile> {
    let [width, height] = IMAGE;
    let is_opaque = id.is_multiple_of(2);
    let bytes = (0..width * height)
        .flat_map(|at| {
            let (x, y) = (at % width, at / width);
            let alpha = if is_opaque || (x + y) % 5 > 1 {
                255
            } else {
                x * 4
            };
            [x * 4, y * 6, (x ^ y) + 50 * version as i32, alpha].map(|channel| channel as u8)
        })
        .collect::<Vec<_>>();
    let key = image_key(id, version);
    let extent = size(DevicePixels(width), DevicePixels(height));
    renderer
        .sprite_atlas()
        .get_or_insert_with(key, &mut || Ok(Some((extent, bytes.clone().into()))))?
        .context("the atlas has no tile")
}

fn image_key(id: usize, version: usize) -> AtlasKey {
    AtlasKey::Image(RenderImageParams {
        image_id: ImageId(id + 100 * version),
        frame_index: 0,
    })
}

fn tiles(renderer: &CpuRenderer) -> Result<Tiles> {
    let extent = size(DevicePixels(LETTER[0]), DevicePixels(LETTER[1]));
    let letter = |id: u32, subpixel: bool| {
        let texels = 0..(LETTER[0] * LETTER[1]) as u32;
        let key = if subpixel {
            AtlasKey::Glyph(RenderGlyphParams {
                font_id: FontId(0),
                glyph_id: GlyphId(id),
                font_size: Pixels::from(16.0),
                subpixel_variant: Point::default(),
                scale_factor: 1.0,
                is_emoji: false,
                subpixel_rendering: true,
                dilation: 0,
            })
        } else {
            AtlasKey::Svg(RenderSvgParams {
                path: format!("{id}.svg").into(),
                size: extent,
            })
        };
        let bytes = texels
            .flat_map(|at| {
                let texel = (at * (id + 3)).wrapping_mul(0x0101_4b31).to_le_bytes();
                texel.into_iter().take(if subpixel { 4 } else { 1 })
            })
            .collect::<Vec<_>>();
        renderer
            .sprite_atlas()
            .get_or_insert_with(key, &mut || Ok(Some((extent, bytes.clone().into()))))?
            .context("the atlas has no tile")
    };
    Ok(Tiles {
        letters: (0..20).map(|id| letter(id, false)).collect::<Result<_>>()?,
        subpixel_letters: (0..20).map(|id| letter(id, true)).collect::<Result<_>>()?,
        images: (0..4)
            .map(|id| insert_image(renderer, id, 0))
            .collect::<Result<_>>()?,
    })
}

/// A list of messages.
struct List {
    /// Its columns and rows.
    area: [f32; 4],
    top: f32,
    seeds: Vec<u64>,
}

/// A window whose contents change like those of an app, but wilder.
struct App {
    random: Random,
    size: [usize; 2],
    lists: Vec<List>,
    clip: f32,
    background: u64,
    overlays: Vec<u64>,
    is_subpixel: bool,
    /// Positions that aren't exact and things that can't be moved are rare.
    is_calm: bool,
}

impl App {
    fn new(seed: u64) -> Self {
        let mut random = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
        for _ in 0..8 {
            random.next();
        }
        let is_subpixel = random.one_in(2);
        let is_calm = !random.one_in(4);
        let mut app = Self {
            random,
            size: [0; 2],
            lists: Vec::new(),
            clip: 0.0,
            background: 0,
            overlays: Vec::new(),
            is_subpixel,
            is_calm,
        };
        app.resize();
        app
    }

    fn resize(&mut self) {
        let random = &mut self.random;
        self.size = [
            400 + random.below(200) as usize,
            400 + random.below(260) as usize,
        ];
        let [width, height] = self.size.map(|length| length as f32);
        let split = random.pick(&[0.0, 90.0, 131.5]);
        let mut areas = vec![[split, random.pick(&[0.0, 20.0, 33.25]), width, height]];
        if split > 0.0 {
            areas.push([0.0, 0.0, split, height]);
        }
        self.lists = areas
            .into_iter()
            .map(|area| List {
                area,
                top: -(random.below(400) as f32),
                seeds: (0..40).map(|_| random.next()).collect(),
            })
            .collect();
    }

    /// Returns the image to replace in the atlas, if any.
    fn change(&mut self) -> Option<usize> {
        let steps = [1.0, 3.0, 17.0, 40.0, 120.0, 0.25, 7.5, 0.1, 1.0 / 3.0];
        let steps = &steps[..if self.is_calm { 7 } else { 9 }];
        for _ in 0..1 + self.random.below(2) {
            let random = &mut self.random;
            match random.below(24) {
                0..=13 => {
                    let which = usize::from(self.lists.len() > 1 && random.one_in(4));
                    let up = random.pick(&[1.0, -1.0]);
                    let step = random.pick(steps) * up;
                    self.lists[which].top = (self.lists[which].top + step).clamp(-1500.0, 100.0);
                }
                14 | 15 => {
                    let step = random.pick(&steps[..5]);
                    for list in &mut self.lists {
                        list.top -= step;
                    }
                }
                16 | 17 => {
                    let at = random.below(40) as usize;
                    self.lists[0].seeds[at] = random.next();
                }
                18 => self.clip = random.pick(&[0.0, 0.0, 12.0, 30.5]),
                19 => self.background = random.below(8),
                20 => self.overlays.push(random.next()),
                21 => self.overlays.clear(),
                22 => return Some(random.below(4) as usize),
                _ => {
                    if random.one_in(4) {
                        self.resize();
                    }
                }
            }
        }
        None
    }

    fn scene(&self, tiles: &Tiles) -> Scene {
        let mut scene = Scene::default();
        let [width, height] = self.size.map(|length| length as f32);
        let everything = bounds(0.0, 0.0, width, height);
        let clip = mask(everything);
        let gradient = |angle| {
            linear_gradient(
                angle,
                linear_color_stop(gpui::red(), 0.0),
                linear_color_stop(gpui::blue(), 1.0),
            )
        };
        match self.background {
            0 => {}
            1 => scene.insert_primitive(box_of(everything, clip, gradient(90.0))),
            2 => scene.insert_primitive(box_of(everything, clip, gradient(180.0))),
            3 => {
                scene.insert_primitive(box_of(everything, clip, gpui::white()));
                scene.insert_primitive(box_of(everything, clip, gpui::red().opacity(0.3)));
            }
            _ => scene.insert_primitive(box_of(everything, clip, gpui::white())),
        }
        for list in &self.lists {
            self.insert_list(&mut scene, tiles, list);
        }
        for &seed in &self.overlays {
            let mut random = Random(seed | 1);
            random.next();
            let area = bounds(
                random.below(300) as f32 + random.pick(&[0.0, 0.5]),
                random.below(400) as f32 + random.pick(&[0.0, 0.3]),
                20.0 + random.below(200) as f32,
                4.0 + random.below(120) as f32,
            );
            let overlay = box_of(area, clip, random.color());
            scene.insert_primitive(match random.below(4) {
                0 => overlay,
                1 => box_of(area, clip, gradient(random.pick(&[90.0, 180.0, 35.0]))),
                2 => box_of(area, clip, pattern_slash(random.color(), 3.0, 4.0)),
                _ => Quad {
                    corner_radii: Corners::all(9.0.into()),
                    border_widths: Edges::all(1.5.into()),
                    border_color: gpui::black(),
                    ..overlay
                },
            });
        }
        scene.finish();
        scene
    }

    fn insert_list(&self, scene: &mut Scene, tiles: &Tiles, list: &List) {
        let [left, top, right, bottom] = list.area;
        let clip = mask(bounds(
            left,
            top + self.clip,
            right - left,
            bottom - top - self.clip,
        ));
        let mut y = list.top;
        for &seed in &list.seeds {
            let mut random = Random(seed | 1);
            random.next();
            let heights = [24.0, 37.0, 58.0, 90.5, 41.25, 33.3];
            let height = random.pick(&heights[..if self.is_calm { 5 } else { 6 }]);
            if y < bottom && y + height > top {
                insert_message(
                    scene,
                    tiles,
                    &mut random,
                    [left + 8.0, y, right - left - 16.0, height],
                    clip,
                    self,
                );
            }
            y += height;
        }
    }
}

fn insert_message(
    scene: &mut Scene,
    tiles: &Tiles,
    random: &mut Random,
    [x, y, width, height]: [f32; 4],
    clip: ContentMask<ScaledPixels>,
    app: &App,
) {
    let rarely = if app.is_calm { 12 } else { 1 };
    let kind = random.below(24 * rarely);
    let bubble = bounds(x, y + 2.0, width, height - 4.0);
    let radii = Corners::all(random.pick(&[0.0, 5.0, 11.3]).into());
    let curve = random.pick(&[Default::default(), gpui::CornerCurve::Continuous]);
    if random.one_in(4) {
        let blur = random.pick(&[0.0, 2.0, 5.3, 12.0]);
        let is_inset = random.one_in(4);
        let reach = if is_inset { 0.0 } else { 3.0 * blur };
        let edges = bounds(
            x - reach,
            y + 2.0 - reach,
            width + 2.0 * reach,
            height - 4.0 + 2.0 * reach,
        );
        scene.insert_primitive(Shadow {
            order: 0,
            blur_radius: blur.into(),
            bounds: edges,
            corner_radii: radii,
            content_mask: clip,
            color: gpui::black().opacity(0.4),
            shape_bounds: bubble,
            shape_corner_radii: radii,
            inset: is_inset.into(),
            corner_curve: curve,
            pad: 0,
        });
    }
    let background: Background = match kind {
        0 => checkerboard(gpui::red(), 6.0),
        1 => pattern_slash(gpui::blue(), 2.0, 5.0),
        2 => linear_gradient(
            90.0,
            linear_color_stop(gpui::red(), 0.0),
            linear_color_stop(gpui::green(), 1.0),
        ),
        _ => random.color().into(),
    };
    let border = random.pick(&[0.0, 0.0, 1.0, 1.25]);
    scene.insert_primitive(Quad {
        corner_radii: radii,
        corner_curve: curve,
        border_widths: Edges::all(border.into()),
        border_color: random.color(),
        border_style: if random.one_in(8 * rarely) {
            BorderStyle::Dashed
        } else {
            BorderStyle::Solid
        },
        ..box_of(bubble, clip, background)
    });
    if kind == 3 {
        let mut path = PathBuilder::stroke(px(2.0));
        path.move_to(point(px(x + 5.0), px(y + 5.0)));
        path.line_to(point(px(x + 60.0), px(y + height - 5.0)));
        let clip = ContentMask {
            bounds: clip.bounds.map(|length| px(length.as_f32())),
        };
        let path = path.build().expect("a line has a path");
        scene.insert_primitive(PaintedPath::new(path, 1.0, clip, random.color().into()));
    }
    if (4..7).contains(&kind) {
        let scale = random.pick(&[1.0, 0.5, 1.3]);
        let id = random.below(4) as usize;
        scene.insert_primitive(PolychromeSprite {
            order: 0,
            corner_curve: curve,
            pad: 0,
            tile: tiles.images[id],
            grayscale: random.one_in(4).into(),
            opacity: random.pick(&[1.0, 1.0, 0.6]),
            bounds: bounds(
                x + 10.0,
                (y + 4.0).floor() + random.pick(&[0.0, 0.5]),
                IMAGE[0] as f32 * scale,
                IMAGE[1] as f32 * scale,
            ),
            content_mask: clip,
            corner_radii: radii,
        });
    }
    let color = random.color();
    let line = 13.0;
    let mut baseline = (y + 5.0).floor();
    while baseline + line < y + height {
        let mut left = x + 12.0;
        let end = x + width * (30 + random.below(65)) as f32 / 100.0;
        if random.one_in(12 * rarely) {
            scene.insert_primitive(Underline {
                order: 0,
                wave_thickness: 1.0.into(),
                bounds: bounds(left, baseline + 9.0, 40.0, 4.0),
                content_mask: clip,
                color,
                thickness: 1.0.into(),
                wavy: random.one_in(2).into(),
            });
        }
        while left + 8.0 < end {
            let id = random.below(20) as usize;
            let scale = if random.one_in(60) { 1.5 } else { 1.0 };
            let place = bounds(
                left,
                baseline + random.pick(&[0.0, 0.0, 0.0, 0.25]),
                LETTER[0] as f32 * scale,
                LETTER[1] as f32 * scale,
            );
            let mirrored = TransformationMatrix {
                rotation_scale: [[1.0, 0.0], [0.0, -1.0]],
                translation: [0.0, 2.0 * (baseline + 5.0)],
            };
            let transformation = if random.one_in(200 * rarely) {
                mirrored
            } else {
                TransformationMatrix::unit()
            };
            scene.insert_primitive(if app.is_subpixel {
                Primitive::from(SubpixelSprite {
                    order: 0,
                    pad: 0,
                    tile: tiles.subpixel_letters[id],
                    bounds: place,
                    content_mask: clip,
                    color,
                    transformation,
                })
            } else {
                Primitive::from(MonochromeSprite {
                    order: 0,
                    animation: Default::default(),
                    tile: tiles.letters[id],
                    bounds: place,
                    content_mask: clip,
                    color,
                    transformation,
                })
            });
            left += random.pick(&[8.0, 8.25, 12.0]);
        }
        baseline += line;
    }
}

/// Draws `frames` of an app with and without moving pixels. Returns how often some were moved.
fn compare(seed: u64, frames: usize) -> Result<usize> {
    let mut app = App::new(seed);
    let mut renderers = [CpuRenderer::default(), CpuRenderer::default()];
    let mut tiles = tiles(&renderers[0])?;
    self::tiles(&renderers[1])?;
    let mut versions = [0; 4];
    let mut last_size = [0; 2];
    let mut pixels = [Vec::new(), Vec::new()];
    let mut moved = 0;
    for frame in 0..frames {
        if let Some(id) = app.change() {
            for renderer in &renderers {
                let atlas = renderer.sprite_atlas();
                atlas.remove(&image_key(id, versions[id]));
                tiles.images[id] = insert_image(renderer, id, versions[id] + 1)?;
            }
            versions[id] += 1;
        }
        let scene = app.scene(&tiles);
        let [width, height] = app.size;
        if last_size != app.size {
            last_size = app.size;
            for (renderer, pixels) in renderers.iter_mut().zip(&mut pixels) {
                renderer.forget();
                *pixels = vec![0; width * height];
            }
        }
        let [with, without] = &mut renderers;
        let [shown, expected] = &mut pixels;
        let count = with.scrolled_frames;
        let canvas = Canvas::new(shown, width, height).with_last_frame();
        let regions = with.draw(&scene, canvas, 1);
        moved += with.scrolled_frames - count;
        let changed = without.draw(&scene, Canvas::new(expected, width, height), 1);
        assert_eq!(regions, changed);
        if let Some(at) = (0..shown.len()).find(|at| shown[*at] != expected[*at]) {
            let (x, y) = (at % width, at / width);
            panic!("seed {seed}, frame {frame}: the pixel at ({x}, {y}) differs");
        }
    }
    Ok(moved)
}

#[test]
fn moving_pixels_looks_the_same_as_drawing_them() -> Result<()> {
    let mut moved = 0;
    for seed in 0..40 {
        moved += compare(seed, 40)?;
    }
    assert!(moved > 200, "pixels were moved in {moved} frames");
    Ok(())
}
