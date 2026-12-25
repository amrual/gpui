use super::*;
use crate::{Canvas, CpuRenderer, frame::Plan};
use anyhow::{Context as _, Result};
use gpui::{
    AtlasKey, Background, DevicePixels, FontId, GlyphId, ImageId, PathBuilder, Pixels,
    PlatformAtlas as _, Point, Primitive, RenderGlyphParams, RenderImageParams, RenderSvgParams,
    TransformationMatrix, checkerboard, linear_color_stop, linear_gradient, pattern_slash, point,
    px, size,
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
            300 + random.below(240) as usize,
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
    for renderer in &mut renderers {
        renderer.update_transparency(seed.is_multiple_of(3));
        renderer.set_subpixel_layout(seed.is_multiple_of(5));
    }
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
        if seed.is_multiple_of(2) {
            with.search = Search::default();
        }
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
    for seed in 0..60 {
        moved += compare(seed, 40)?;
    }
    assert!(moved > 200, "pixels were moved in {moved} frames");
    Ok(())
}

/// A white window full of lines of letters, `top` pixels further down than at first.
fn insert_page(
    scene: &mut Scene,
    tiles: &Tiles,
    [width, height]: [usize; 2],
    columns: usize,
    top: f32,
) {
    let everything = bounds(0.0, 0.0, width as f32, height as f32);
    scene.insert_primitive(box_of(everything, mask(everything), gpui::white()));
    for at in 0..(height / 13 + 3) * columns {
        let (row, column) = (at / columns, at % columns);
        let tile = tiles.letters[(row * row + column * 3) % 20];
        let (x, y) = ((column * width / columns) as f32, (row * 13) as f32);
        scene.insert_primitive(letter(tile, x, top + y));
    }
}

fn letter(tile: AtlasTile, x: f32, y: f32) -> MonochromeSprite {
    MonochromeSprite {
        order: 0,
        animation: Default::default(),
        tile,
        bounds: bounds(x, y, LETTER[0] as f32, LETTER[1] as f32),
        content_mask: mask(bounds(0.0, 0.0, 900.0, 900.0)),
        color: gpui::black(),
        transformation: TransformationMatrix::unit(),
    }
}

fn image(tile: AtlasTile, y: f32) -> PolychromeSprite {
    PolychromeSprite {
        order: 0,
        corner_curve: Default::default(),
        pad: 0,
        tile,
        grayscale: false.into(),
        opacity: 1.0,
        bounds: bounds(100.0, y, IMAGE[0] as f32, IMAGE[1] as f32),
        content_mask: mask(bounds(0.0, 0.0, 900.0, 900.0)),
        corner_radii: Corners::all(8.0.into()),
    }
}

fn card(y: f32) -> Quad {
    let clip = mask(bounds(0.0, 0.0, 900.0, 900.0));
    Quad {
        corner_radii: Corners::all(8.0.into()),
        border_widths: Edges::all(2.0.into()),
        border_color: gpui::black(),
        ..box_of(bounds(100.0, y, 150.0, 60.0), clip, gpui::green())
    }
}

fn shadow(y: f32) -> Shadow {
    Shadow {
        order: 0,
        blur_radius: 4.0.into(),
        bounds: bounds(88.0, y - 12.0, 174.0, 84.0),
        corner_radii: Corners::all(8.0.into()),
        content_mask: mask(bounds(0.0, 0.0, 900.0, 900.0)),
        color: gpui::black(),
        shape_bounds: bounds(100.0, y, 150.0, 60.0),
        shape_corner_radii: Corners::all(8.0.into()),
        inset: false.into(),
        corner_curve: Default::default(),
        pad: 0,
    }
}

/// Something in a list before and after it changes while the list scrolls by 20 pixels.
type Change = (&'static str, fn(&Tiles, bool, f32) -> Primitive);

#[test]
fn what_changes_while_scrolling_is_drawn_again() -> Result<()> {
    let changes: [Change; 26] = [
        ("letter", |tiles, new, y| {
            letter(tiles.letters[usize::from(new)], 111.0, y).into()
        }),
        ("letter color", |tiles, new, y| {
            let color = if new { gpui::red() } else { gpui::black() };
            let letter = letter(tiles.letters[1], 111.0, y);
            MonochromeSprite { color, ..letter }.into()
        }),
        ("letter transformation", |tiles, new, y| {
            let mut letter = letter(tiles.letters[1], 111.0, y);
            if new {
                letter.transformation = TransformationMatrix {
                    rotation_scale: [[1.0, 0.0], [0.0, -1.0]],
                    translation: [0.0, 2.0 * y + 40.0],
                };
            }
            letter.into()
        }),
        ("letter that stays", |tiles, new, y| {
            letter(tiles.letters[1], 111.0, y + if new { 20.0 } else { 0.0 }).into()
        }),
        ("image", |tiles, new, y| {
            image(tiles.images[usize::from(new)], y).into()
        }),
        ("image opacity", |tiles, new, y| {
            let opacity = if new { 0.5 } else { 1.0 };
            let image = image(tiles.images[0], y);
            PolychromeSprite { opacity, ..image }.into()
        }),
        ("image corners", |tiles, new, y| {
            let corner_radii = Corners::all(if new { 15.0 } else { 8.0 }.into());
            let image = image(tiles.images[0], y);
            let image = PolychromeSprite {
                corner_radii,
                ..image
            };
            image.into()
        }),
        ("image grayscale", |tiles, new, y| {
            let grayscale = new.into();
            let image = image(tiles.images[0], y);
            PolychromeSprite { grayscale, ..image }.into()
        }),
        ("box color", |_, new, y| {
            let color = if new { gpui::red() } else { gpui::green() };
            let background = color.into();
            Quad {
                background,
                ..card(y)
            }
            .into()
        }),
        ("box gradient", |_, new, y| {
            let mut card = card(y);
            if new {
                card.background = linear_gradient(
                    180.0,
                    linear_color_stop(gpui::red(), 0.0),
                    linear_color_stop(gpui::blue(), 1.0),
                );
            }
            card.into()
        }),
        ("box pattern", |_, new, y| {
            let color = if new { gpui::red() } else { gpui::blue() };
            let background = pattern_slash(color, 3.0, 4.0);
            Quad {
                background,
                ..card(y)
            }
            .into()
        }),
        ("box pattern at the edge", |_, new, y| {
            let color = if new { gpui::red() } else { gpui::blue() };
            let background = pattern_slash(color, 3.0, 4.0);
            Quad {
                background,
                ..card(y + 220.0)
            }
            .into()
        }),
        ("box corners", |_, new, y| {
            let corner_radii = Corners::all(if new { 15.0 } else { 8.0 }.into());
            Quad {
                corner_radii,
                ..card(y)
            }
            .into()
        }),
        ("border color", |_, new, y| {
            let border_color = if new { gpui::red() } else { gpui::black() };
            Quad {
                border_color,
                ..card(y)
            }
            .into()
        }),
        ("border width", |_, new, y| {
            let border_widths = Edges::all(if new { 5.0 } else { 2.0 }.into());
            Quad {
                border_widths,
                ..card(y)
            }
            .into()
        }),
        ("border style", |_, new, y| {
            let border_style = if new {
                BorderStyle::Dashed
            } else {
                BorderStyle::Solid
            };
            Quad {
                border_style,
                ..card(y)
            }
            .into()
        }),
        ("box that stays", |_, new, y| {
            let area = bounds(100.0, y + if new { 20.5 } else { 0.5 }, 150.0, 60.0);
            box_of(area, card(y).content_mask, gpui::red()).into()
        }),
        ("frame around the window", |_, new, y| {
            let top = y - if new { 130.0 } else { 150.0 };
            Quad {
                bounds: bounds(0.0, top, 400.0, 400.0),
                background: gpui::red().opacity(0.1).into(),
                ..card(y)
            }
            .into()
        }),
        ("shadow color", |_, new, y| {
            let color = if new { gpui::red() } else { gpui::black() };
            Shadow { color, ..shadow(y) }.into()
        }),
        ("shadow blur", |_, new, y| {
            let blur_radius = if new { 2.0 } else { 4.0 }.into();
            Shadow {
                blur_radius,
                ..shadow(y)
            }
            .into()
        }),
        ("shadow inset", |_, new, y| {
            let inset = new.into();
            Shadow { inset, ..shadow(y) }.into()
        }),
        ("shadow corners", |_, new, y| {
            let shape_corner_radii = Corners::all(if new { 20.0 } else { 8.0 }.into());
            Shadow {
                shape_corner_radii,
                ..shadow(y)
            }
            .into()
        }),
        ("shadow shape", |_, new, y| {
            let height = if new { 40.0 } else { 60.0 };
            Shadow {
                shape_bounds: bounds(100.0, y, 150.0, height),
                ..shadow(y)
            }
            .into()
        }),
        ("shadow with other rounding errors", |_, _, y| {
            Shadow {
                blur_radius: 2.5844154.into(),
                bounds: bounds(92.0, y + 12.0, 166.0, 115.5),
                shape_bounds: bounds(100.0, y + 20.0, 150.0, 99.5),
                shape_corner_radii: Corners::all(2.7166667.into()),
                ..shadow(y)
            }
            .into()
        }),
        ("underline", |_, new, y| {
            Underline {
                order: 0,
                wave_thickness: 1.0.into(),
                bounds: bounds(100.0, y, 90.0, 4.0),
                content_mask: card(y).content_mask,
                color: if new { gpui::red() } else { gpui::black() },
                thickness: 1.0.into(),
                wavy: true.into(),
            }
            .into()
        }),
        ("path", |_, new, y| {
            let mut path = PathBuilder::stroke(px(2.0));
            path.move_to(point(px(100.0), px(y)));
            path.line_to(point(px(200.0), px(y + 40.0)));
            let everything = Bounds {
                origin: Point::default(),
                size: size(px(900.0), px(900.0)),
            };
            let color = if new { gpui::red() } else { gpui::black() };
            let path = path.build().expect("a line has a path");
            let clip = ContentMask { bounds: everything };
            PaintedPath::new(path, 1.0, clip, color.into()).into()
        }),
    ];
    let side = 400;
    for (name, change) in changes {
        let mut renderer = CpuRenderer::default();
        let tiles = tiles(&renderer)?;
        let scene = |new, top| {
            let mut scene = Scene::default();
            insert_page(&mut scene, &tiles, [side; 2], 20, top);
            scene.insert_primitive(change(&tiles, new, 150.0 + top));
            scene.finish();
            scene
        };
        let fresh = |scene: &Scene| -> Result<Vec<u32>> {
            let mut renderer = CpuRenderer::default();
            self::tiles(&renderer)?;
            let mut pixels = vec![0; side * side];
            renderer.draw(scene, Canvas::new(&mut pixels, side, side), 1);
            Ok(pixels)
        };
        let mut other = CpuRenderer::default();
        self::tiles(&other)?;
        let [mut pixels, mut expected] = [vec![0; side * side], vec![0; side * side]];
        for (new, top) in [(false, 0.0), (true, -20.0)] {
            let canvas = Canvas::new(&mut pixels, side, side).with_last_frame();
            renderer.draw(&scene(new, top), canvas, 1);
            other.draw(&scene(new, top), Canvas::new(&mut expected, side, side), 1);
        }
        assert!(pixels == expected, "{name}: pixels differ");
        assert!(
            name.starts_with("shadow with") || pixels != fresh(&scene(false, -20.0))?,
            "{name}: nothing changes"
        );
        let moves = name != "frame around the window";
        assert_eq!(renderer.scrolled_frames, usize::from(moves), "{name}");
    }
    Ok(())
}

#[test]
fn a_tile_replaced_while_scrolling_is_drawn_again() -> Result<()> {
    let side = 400;
    // From eight writes on, the renderer finds the tiles they changed in another way.
    let few: &[usize] = &[3];
    for replaced_images in [&[], few, &[0, 2, 1, 3, 0, 2, 1, 3]] {
        let mut renderers = [CpuRenderer::default(), CpuRenderer::default()];
        let mut frames = [vec![0; side * side], vec![0; side * side]];
        for (at, (renderer, pixels)) in renderers.iter_mut().zip(&mut frames).enumerate() {
            let tiles = tiles(renderer)?;
            for top in [0.0, -20.0] {
                if top != 0.0 {
                    let mut versions = [0; 4];
                    for &id in replaced_images {
                        let atlas = renderer.sprite_atlas();
                        atlas.remove(&image_key(id, versions[id]));
                        versions[id] += 1;
                        let tile = insert_image(renderer, id, versions[id])?;
                        assert_eq!(tile, tiles.images[id]);
                    }
                    let extent = size(DevicePixels(LETTER[0]), DevicePixels(LETTER[1]));
                    let key = |name: &'static str| {
                        AtlasKey::Svg(RenderSvgParams {
                            path: name.into(),
                            size: extent,
                        })
                    };
                    let atlas = renderer.sprite_atlas();
                    atlas.remove(&key("7.svg"));
                    let bytes = vec![255; (LETTER[0] * LETTER[1]) as usize];
                    let tile = atlas.get_or_insert_with(key("new.svg"), &mut || {
                        Ok(Some((extent, bytes.clone().into())))
                    })?;
                    assert_eq!(tile, Some(tiles.letters[7]));
                }
                let mut scene = Scene::default();
                insert_page(&mut scene, &tiles, [side; 2], 20, top);
                scene.insert_primitive(image(tiles.images[3], 150.0 + top));
                scene.finish();
                let mut canvas = Canvas::new(pixels, side, side);
                if at == 0 {
                    canvas = canvas.with_last_frame();
                }
                renderer.draw(&scene, canvas, 1);
            }
        }
        assert!(frames[0] == frames[1]);
        assert_eq!(renderers[0].scrolled_frames, 1);
    }
    Ok(())
}

#[test]
fn frames_drawn_on_several_threads_move_no_pixels() -> Result<()> {
    for (width, height) in [(500, 500), (900, 900)] {
        let mut renderer = CpuRenderer::default();
        let tiles = tiles(&renderer)?;
        let mut pixels = vec![0; width * height];
        let mut plan = None;
        for top in [0.0, -20.0] {
            let mut scene = Scene::default();
            insert_page(&mut scene, &tiles, [width, height], 20, top);
            scene.finish();
            let canvas = Canvas::new(&mut pixels, width, height).with_last_frame();
            plan = Some(Plan::new(&renderer.draw(&scene, canvas, 1)));
        }
        let threads = plan.context("nothing was drawn")?.threads;
        assert_eq!(renderer.scrolled_frames, usize::from(threads == 1));
        assert!(threads == 1 || width == 900);
    }
    Ok(())
}

#[test]
fn dense_letters_are_drawn_again() -> Result<()> {
    let side = 500;
    // About 300, 140, 120 and 90 pixels for each letter.
    for (columns, moves) in [(20, 1), (43, 1), (50, 0), (70, 0)] {
        let mut renderer = CpuRenderer::default();
        let tiles = tiles(&renderer)?;
        let mut pixels = vec![0; side * side];
        for top in [0.0, -20.0] {
            let mut scene = Scene::default();
            insert_page(&mut scene, &tiles, [side; 2], columns, top);
            scene.finish();
            let canvas = Canvas::new(&mut pixels, side, side).with_last_frame();
            renderer.draw(&scene, canvas, 1);
        }
        assert_eq!(renderer.scrolled_frames, moves, "{columns} columns");
    }
    Ok(())
}

#[test]
fn boxes_between_pixels_are_drawn_again_without_comparing_everything() -> Result<()> {
    let side = 400;
    for (step, moves) in [(20.0, 1), (20.5, 0)] {
        let mut renderer = CpuRenderer::default();
        let tiles = tiles(&renderer)?;
        let mut pixels = vec![0; side * side];
        let mut frames = Vec::new();
        for top in [0.0, -step] {
            let mut scene = Scene::default();
            insert_page(&mut scene, &tiles, [side; 2], 20, f32::floor(top));
            for row in 0..10 {
                let small = bounds(5.0, top + row as f32 * 60.0, 12.0, 12.0);
                let clip = mask(bounds(0.0, 0.0, 400.0, 400.0));
                scene.insert_primitive(box_of(small, clip, gpui::red()));
            }
            scene.finish();
            let canvas = Canvas::new(&mut pixels, side, side).with_last_frame();
            renderer.draw(&scene, canvas, 1);
            frames.push(scene);
        }
        assert_eq!(renderer.scrolled_frames, moves, "{step} pixels");
        let [last, scene] = [&frames[0], &frames[1]].map(Primitives::of_scene);
        let region = DamageRegion {
            left: 0,
            top: 0,
            right: side as i32,
            bottom: side as i32,
        };
        let by = motion(&last, &scene, region).context("the letters have moved")?;
        let (between, moved) =
            moving_boxes(last.quads, scene.quads, region, by, |quad| &quad.bounds);
        assert_eq!(between > moved + FEW, moves == 0, "{between} and {moved}");
    }
    Ok(())
}

#[test]
fn the_search_pauses_longer_while_it_fails() -> Result<()> {
    let side = 400;
    let mut renderer = CpuRenderer::default();
    let tiles = tiles(&renderer)?;
    let mut pixels = vec![0; side * side];
    let mut draw = |renderer: &mut CpuRenderer, top, hue| {
        let mut scene = Scene::default();
        insert_page(&mut scene, &tiles, [side; 2], 20, top);
        let everything = bounds(0.0, 0.0, side as f32, side as f32);
        let color = gpui::hsla(hue, 1.0, 0.5, 0.1);
        scene.insert_primitive(box_of(everything, mask(everything), color));
        scene.finish();
        let canvas = Canvas::new(&mut pixels, side, side).with_last_frame();
        renderer.draw(&scene, canvas, 1);
        renderer.search.pause
    };
    draw(&mut renderer, 0.0, 0.0);
    let mut searches = Vec::new();
    let mut pause = 0;
    for frame in 1..=200 {
        let is_paused = pause > 0;
        // The page stays in place while its color changes, so there is nothing to move.
        pause = draw(&mut renderer, 0.0, frame as f32 / 256.0);
        if !is_paused {
            searches.push(frame);
        }
    }
    assert_eq!(searches, [1, 2, 5, 12, 27, 58, 89, 120, 151, 182]);
    assert_eq!(renderer.scrolled_frames, 0);

    // Searches that find something shorten the next pause.
    renderer.search.pause = 1;
    let hue = 200.0 / 256.0;
    for (top, moves) in [(-20.0, 0), (-40.0, 1), (-60.0, 2)] {
        draw(&mut renderer, top, hue);
        assert_eq!(renderer.scrolled_frames, moves);
    }
    assert_eq!(renderer.search.next_pause, 7);
    Ok(())
}

#[test]
fn moves_that_leave_much_to_draw_pause_the_search() -> Result<()> {
    let side = 400;
    // How much of the page a box with a new color covers in each frame.
    for (height, next_pause) in [(20.0, 0), (160.0, 2)] {
        let mut renderer = CpuRenderer::default();
        let tiles = tiles(&renderer)?;
        let mut pixels = vec![0; side * side];
        for (top, hue) in [(0.0, 0.0), (-20.0, 0.5)] {
            let mut scene = Scene::default();
            insert_page(&mut scene, &tiles, [side; 2], 20, top);
            let place = bounds(0.0, 100.0, side as f32, height);
            let color = gpui::hsla(hue, 1.0, 0.5, 1.0);
            scene.insert_primitive(box_of(place, mask(place), color));
            scene.finish();
            let canvas = Canvas::new(&mut pixels, side, side).with_last_frame();
            renderer.draw(&scene, canvas, 1);
        }
        assert_eq!(renderer.scrolled_frames, 1);
        assert_eq!(renderer.search.next_pause, next_pause, "{height} rows");
    }
    Ok(())
}

#[test]
fn a_grid_of_images_moves_by_almost_two_rows() -> Result<()> {
    let side = 400;
    let mut renderer = CpuRenderer::default();
    let tiles = tiles(&renderer)?;
    let mut fresh = CpuRenderer::default();
    self::tiles(&fresh)?;
    let mut pixels = vec![0; side * side];
    for (frame, top) in [0.0, -30.0, -60.0].into_iter().enumerate() {
        let mut scene = Scene::default();
        insert_page(&mut scene, &tiles, [side; 2], 20, top);
        for at in 0..29 * 21 {
            let tile = match (frame, at) {
                // One image disappears, another one appears, and two change places.
                (2, 210) | (0..2, 300) => continue,
                (2, 250) => tiles.images[1],
                (2, 251) => tiles.images[0],
                _ => tiles.images[at % 2],
            };
            let (row, column) = ((at / 21) as f32, (at % 21) as f32);
            let mut image = image(tile, 0.0);
            image.bounds = bounds(column * 19.0, top + row * 16.0, 12.0, 12.0);
            image.content_mask = mask(bounds(0.0, 0.0, side as f32, side as f32));
            scene.insert_primitive(image);
        }
        scene.finish();
        let canvas = Canvas::new(&mut pixels, side, side).with_last_frame();
        renderer.draw(&scene, canvas, 1);
        let mut expected = vec![0; side * side];
        fresh.forget();
        fresh.draw(&scene, Canvas::new(&mut expected, side, side), 1);
        assert!(pixels == expected, "frame {frame}");
        assert_eq!(renderer.scrolled_frames, frame);
    }
    Ok(())
}
