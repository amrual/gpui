use std::rc::Rc;

#[cfg(not(gpui_frame_damage))]
use crate::damage::FrameDamage;
#[cfg(gpui_frame_damage)]
use crate::scroll;
use crate::{DamageRegion, MAX_DAMAGE_REGIONS};
use gpui::{Bounds, ContentMask, ScaledPixels, Scene};
#[cfg(gpui_frame_damage)]
use gpui::{FrameDamage, FrameTarget, PaintedFrame};
use smallvec::SmallVec;

#[cfg(test)]
use crate::frame::Painter;
use crate::{
    Canvas, CpuAtlas,
    frame::{Batches, Frame, Plan, Workers},
};

/// Draws scenes on the processor.
///
/// The caller owns the memory of its window and passes it to
/// [`draw`](Self::draw). On platforms without GPUI frame damage tracking, mixed
/// scenes are drawn in full and only single-buffered quad scenes update incrementally.
#[derive(Default)]
pub struct CpuRenderer {
    atlas: Rc<CpuAtlas>,
    damage: FrameDamage,
    #[cfg(gpui_frame_damage)]
    shown: Option<PaintedFrame>,
    #[cfg(gpui_frame_damage)]
    pub(crate) search: scroll::Search,
    is_bgr: bool,
    /// Keeps the caller's painter and reusable helper threads for large frames.
    workers: Workers,
    /// The pixels under the scene.
    pub(crate) background: u32,
    #[cfg(gpui_custom_passes)]
    skipped_custom_passes: bool,
    /// How many frames moved pixels.
    #[cfg(all(test, gpui_frame_damage))]
    pub(crate) scrolled_frames: usize,
}

impl CpuRenderer {
    /// The glyphs and images that scenes refer to.
    pub fn sprite_atlas(&self) -> &Rc<CpuAtlas> {
        &self.atlas
    }

    /// Sets the order of the display's subpixels.
    pub fn set_subpixel_layout(&mut self, is_bgr: bool) {
        self.is_bgr = is_bgr;
        self.forget();
    }

    /// Sets whether the window lets what is behind it through where a scene draws nothing.
    pub fn update_transparency(&mut self, transparent: bool) {
        self.background = if transparent { 0 } else { 0xff00_0000 };
        self.forget();
    }

    /// Makes the next frames draw everything, because the contents of the caller's memory are
    /// unknown.
    pub fn forget(&mut self) {
        #[cfg(gpui_frame_damage)]
        {
            self.damage.reset();
            self.shown = None;
            self.search = Default::default();
        }
        #[cfg(not(gpui_frame_damage))]
        {
            self.damage = FrameDamage::default();
        }
    }

    /// Whether the last frame looks like `scene`, so that drawing it would change nothing.
    pub fn shows(&self, scene: &Scene) -> bool {
        #[cfg(not(gpui_frame_damage))]
        {
            self.damage.matches(scene)
        }
        #[cfg(gpui_frame_damage)]
        {
            !self.atlas.changed_since_frame()
                && self
                    .shown
                    .as_ref()
                    .is_some_and(|shown| shown.matches(scene))
        }
    }

    /// Draws what `canvas` doesn't show yet and returns the regions that changed in it.
    ///
    /// `age` is how many frames ago `canvas` was last drawn: 1 for a single canvas, 2 for two
    /// that take turns. It has to stay the same until [`forget`](Self::forget).
    ///
    /// Up to four threads draw a large frame. They are done when this returns.
    pub fn draw(
        &mut self,
        scene: &Scene,
        #[cfg_attr(not(gpui_frame_damage), expect(unused_mut))] mut canvas: Canvas<'_>,
        age: usize,
    ) -> SmallVec<[DamageRegion; MAX_DAMAGE_REGIONS]> {
        let size = canvas.size();
        #[cfg(not(gpui_frame_damage))]
        let regions = self.damage.advance(
            scene,
            DamageRegion {
                left: 0,
                top: 0,
                right: size.width.0,
                bottom: size.height.0,
            },
            age,
        );
        #[cfg(gpui_frame_damage)]
        let regions = {
            let target = FrameTarget {
                width: size.width.0 as u32,
                height: size.height.0 as u32,
                clear_color: [0.0; 4],
            };
            let changes = self.atlas.take_changes();
            let damage = self.damage.advance(scene, &changes, target, age);
            let regions = damage.separate_regions();
            let plan = Plan::new(&regions);
            if canvas.shows_last_frame
                && plan.threads == 1
                && let Some(last) = &self.shown
                && let Some(scroll) = self.search.find(last, scene, &changes, &regions)
            {
                #[cfg(test)]
                {
                    self.scrolled_frames += 1;
                }
                canvas.scroll(scroll.to, scroll.by);
                let others = regions.iter().filter(|region| **region != scroll.region);
                let parts = others.copied().chain(scroll.rest).collect::<Vec<_>>();
                self.draw_parts(scene, canvas, &parts, scroll.region, Plan::new(&parts));
            } else {
                self.draw_regions(scene, canvas, &regions, plan);
            }
            regions
        };
        #[cfg(not(gpui_frame_damage))]
        self.draw_regions(scene, canvas, &regions, Plan::new(&regions));
        #[cfg(gpui_frame_damage)]
        {
            let mut shown = self.shown.take().unwrap_or_default();
            if shown.record(scene) {
                self.shown = Some(shown);
            }
        }
        regions
    }

    pub(crate) fn draw_regions(
        &mut self,
        scene: &Scene,
        canvas: Canvas<'_>,
        regions: &[DamageRegion],
        plan: Plan,
    ) {
        self.draw_parts(scene, canvas, regions, DamageRegion::default(), plan);
    }

    /// Draws `regions`, some of which are parts of `scrolled`.
    fn draw_parts(
        &mut self,
        scene: &Scene,
        canvas: Canvas<'_>,
        regions: &[DamageRegion],
        scrolled: DamageRegion,
        plan: Plan,
    ) {
        if regions.is_empty() {
            return;
        }
        #[cfg(gpui_custom_passes)]
        if !scene.customs.is_empty() && !std::mem::replace(&mut self.skipped_custom_passes, true) {
            log::warn!("custom passes need a GPU, so they are not drawn");
        }
        self.atlas.with_tiles(|tiles| {
            let frame = Frame {
                batches: Batches::new(scene),
                regions,
                scrolled,
                tiles,
                background: self.background,
                is_bgr: self.is_bgr,
            };
            frame.draw(&mut self.workers, plan.threads, canvas, plan.rows);
        });
    }
}

/// The pixels of `region` whose centers are inside `bounds` and `mask`.
///
/// Like graphics hardware, this rounds edges to 1/256 of a pixel. So two edges that are at the
/// same place but for a rounding error leave no gap.
pub(crate) fn covered(
    bounds: &Bounds<ScaledPixels>,
    mask: &ContentMask<ScaledPixels>,
    region: DamageRegion,
) -> DamageRegion {
    let edges = |bounds: &Bounds<ScaledPixels>| {
        let Bounds { origin, size } = bounds;
        let [left, top] = [origin.x.as_f32(), origin.y.as_f32()];
        [
            left,
            top,
            left + size.width.as_f32(),
            top + size.height.as_f32(),
        ]
    };
    let ([left, top, right, bottom], mask) = (edges(bounds), edges(&mask.bounds));
    let [left, top, right, bottom] = [
        left.max(mask[0]),
        top.max(mask[1]),
        right.min(mask[2]),
        bottom.min(mask[3]),
    ]
    .map(first_center);
    DamageRegion {
        left: left.max(region.left),
        top: top.max(region.top),
        right: right.min(region.right),
        bottom: bottom.min(region.bottom),
    }
}

/// The first pixel whose center isn't before `position`.
pub(crate) fn first_center(position: f32) -> i32 {
    // Between 2^15 and 2^16, the last bit of an `f32` is 1/256, so an addition rounds without a
    // call into the math library. No canvas is larger than the range that is left.
    const OFFSET: f32 = 33792.0;
    let position = position.clamp(-1000.0, 30000.0) + OFFSET;
    let fixed = position.to_bits() as i32 - OFFSET.to_bits() as i32;
    (fixed + 127) >> 8
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{gradient::COMPUTED_RAMPS, shadow::HIDDEN_PIXELS};
    use anyhow::{Context as _, Result};
    use gpui::{
        AtlasKey, AtlasTile, Background, ColorSpace, DevicePixels, FontId, GlyphId, Hsla, ImageId,
        Pixels, PlatformAtlas as _, Point, PolychromeSprite, Primitive, Quad, RenderGlyphParams,
        RenderImageParams, Shadow, SubpixelSprite, TransformationMatrix, linear_color_stop,
        linear_gradient, point, size,
    };

    #[cfg(gpui_changing_scene)]
    use gpui::ChangingScene;
    #[cfg(gpui_custom_passes)]
    use gpui::{MonochromeSprite, PaintCustom, RenderSvgParams, test_effects};

    const SIDE: usize = 128;

    fn square(x: f32, y: f32, side: f32) -> Bounds<ScaledPixels> {
        Bounds {
            origin: point(x.into(), y.into()),
            size: size(side.into(), side.into()),
        }
    }

    fn quad(bounds: Bounds<ScaledPixels>, color: Hsla) -> Primitive {
        Primitive::from(Quad {
            bounds,
            content_mask: ContentMask { bounds },
            background: color.into(),
            ..Quad::default()
        })
    }

    fn scene(primitives: impl IntoIterator<Item = Primitive>) -> Scene {
        let mut scene = Scene::default();
        for primitive in primitives {
            scene.insert_primitive(primitive);
        }
        scene.finish();
        scene
    }

    fn image_key(id: usize) -> AtlasKey {
        AtlasKey::Image(RenderImageParams {
            image_id: ImageId(id),
            frame_index: 0,
        })
    }

    /// Adds a tile of 4 × 4 pixels that all have the same `texel`.
    fn insert(renderer: &CpuRenderer, key: AtlasKey, texel: &[u8]) -> Result<AtlasTile> {
        let extent = size(DevicePixels(4), DevicePixels(4));
        renderer
            .sprite_atlas()
            .get_or_insert_with(key, &mut || Ok(Some((extent, texel.repeat(16).into()))))?
            .context("the atlas has no tile")
    }

    fn image(tile: AtlasTile, bounds: Bounds<ScaledPixels>) -> Primitive {
        Primitive::from(PolychromeSprite {
            order: 0,
            #[cfg(gpui_corner_curve)]
            corner_curve: Default::default(),
            pad: 0,
            tile,
            grayscale: false.into(),
            opacity: 1.0,
            bounds,
            content_mask: ContentMask { bounds },
            corner_radii: Default::default(),
        })
    }

    /// Draws a scene over `background` and returns the pixel in the top left corner.
    fn corner_over(background: u32, renderer: &mut CpuRenderer, scene: &Scene) -> u32 {
        let mut pixels = vec![0; SIDE * SIDE];
        renderer.background = background;
        renderer.forget();
        renderer.draw(scene, Canvas::new(&mut pixels, SIDE, SIDE), 1);
        pixels[0]
    }

    #[test]
    fn redrawing_changes_matches_redrawing_everything() -> Result<()> {
        // A window has one buffer, or some that take turns.
        for buffers in 1..=3 {
            let mut renderer = CpuRenderer::default();
            let tile = insert(&renderer, image_key(1), &[40, 90, 200, 255])?;
            #[cfg(gpui_changing_scene)]
            let mut scenes = ChangingScene::new(0x5eed, tile);
            let mut shown = vec![vec![0x1234_5678; SIDE * SIDE]; buffers];
            let mut expected = vec![0; SIDE * SIDE];
            let everything = DamageRegion {
                left: 0,
                top: 0,
                right: SIDE as i32,
                bottom: SIDE as i32,
            };
            for frame in 0..200 {
                #[cfg(gpui_changing_scene)]
                let scene = scenes.next_frame();
                #[cfg(not(gpui_changing_scene))]
                let scene = {
                    let x = ((frame * 17) % SIDE) as f32;
                    let mut primitives = vec![quad(square(x, 4.5, 12.0), gpui::red())];
                    if frame % 5 == 0 {
                        primitives.push(image(tile, square(0.0, x, 20.0)));
                    }
                    scene(primitives)
                };
                let shown = &mut shown[frame % buffers];
                renderer.draw(&scene, Canvas::new(shown, SIDE, SIDE), buffers);
                let canvas = Canvas::new(&mut expected, SIDE, SIDE);
                let plan = Plan {
                    threads: 1 + frame % 4,
                    rows: 16,
                };
                renderer.draw_regions(&scene, canvas, &[everything], plan);
                assert!(
                    *shown == expected,
                    "frame {frame} differs in one of {buffers} buffers"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn large_frames_have_a_painter_for_each_thread() {
        let mut renderer = CpuRenderer::default();
        for (width, height) in [(64, 64), (1024, 1024)] {
            let mut pixels = vec![0; width * height];
            let scene = scene([quad(square(0.0, 0.0, width as f32), gpui::blue())]);
            renderer.forget();
            let regions = renderer.draw(&scene, Canvas::new(&mut pixels, width, height), 1);
            assert_eq!(renderer.workers.len(), Plan::new(&regions).threads);
            assert!(pixels.iter().all(|pixel| *pixel == 0xff00_00ff));
        }
    }

    #[test]
    fn gradients_only_hide_what_they_cover_completely() {
        let everything = square(0.0, 0.0, SIDE as f32);
        // The first two cover half of the pixels at their left or upper edge.
        for (left, top, end, x, y) in [
            (2.5, 0.0, gpui::blue(), 3.0, 50.0),
            (0.0, 2.5, gpui::blue(), 50.0, 3.0),
            (0.0, 0.0, gpui::blue().opacity(0.5), 50.0, 50.0),
        ] {
            let start = gpui::linear_color_stop(gpui::blue(), 0.0);
            let gradient = Primitive::from(Quad {
                bounds: square(left, top, SIDE as f32),
                content_mask: ContentMask { bounds: everything },
                background: gpui::linear_gradient(0.0, start, gpui::linear_color_stop(end, 1.0)),
                ..Quad::default()
            });
            let layers = [quad(everything, gpui::white()), gradient];
            // What is drawn again around the dot starts with the pixels at the edge.
            let [first, second] = [gpui::red(), gpui::green()].map(|color| {
                let dot = quad(square(x, y, 4.0), color);
                scene(layers.iter().cloned().chain([dot]))
            });
            let mut renderer = CpuRenderer::default();
            let mut changed = vec![0; SIDE * SIDE];
            renderer.draw(&first, Canvas::new(&mut changed, SIDE, SIDE), 1);
            renderer.draw(&second, Canvas::new(&mut changed, SIDE, SIDE), 1);

            let mut fresh = vec![0; SIDE * SIDE];
            renderer.forget();
            renderer.draw(&second, Canvas::new(&mut fresh, SIDE, SIDE), 1);
            assert!(changed == fresh, "around the dot at ({x}, {y})");
        }
    }

    #[test]
    fn a_box_with_negative_radii_hides_nothing_around_it() {
        const SIDE: usize = 256;
        let everything = square(0.0, 0.0, SIDE as f32);
        let gradient = gpui::linear_gradient(
            45.0,
            gpui::linear_color_stop(gpui::red(), 0.0),
            gpui::linear_color_stop(gpui::blue(), 1.0),
        );
        let mask = ContentMask { bounds: everything };
        let scene = scene([
            Primitive::from(Quad {
                bounds: everything,
                content_mask: mask,
                background: gradient,
                ..Quad::default()
            }),
            Primitive::from(Quad {
                bounds: square(60.3, 60.3, 100.0),
                content_mask: mask,
                background: gpui::white().into(),
                border_widths: gpui::Edges::all(2.0.into()),
                border_color: gpui::white(),
                corner_radii: gpui::Corners::all((-8.0).into()),
                ..Quad::default()
            }),
        ]);
        let mut pixels = vec![0; SIDE * SIDE];
        CpuRenderer::default().draw(&scene, Canvas::new(&mut pixels, SIDE, SIDE), 1);
        assert!(pixels.iter().all(|pixel| pixel >> 24 == 0xff));
    }

    #[test]
    fn stripes_look_the_same_in_bands_and_after_scrolling() {
        let everything = DamageRegion {
            left: 0,
            top: 0,
            right: SIDE as i32,
            bottom: SIDE as i32,
        };
        // Seen from another row, the edges of these stripes would be rounded the other way.
        let bounds = square(0.54, 0.3, 120.0);
        let stripes = scene([Primitive::from(Quad {
            bounds,
            content_mask: ContentMask { bounds },
            background: gpui::pattern_slash(gpui::white(), 3.0, 4.0),
            ..Quad::default()
        })]);
        let mut renderer = CpuRenderer::default();
        let [whole, bands] = [usize::MAX, 16].map(|rows| {
            let mut pixels = vec![0; SIDE * SIDE];
            let canvas = Canvas::new(&mut pixels, SIDE, SIDE);
            renderer.draw_regions(&stripes, canvas, &[everything], Plan { threads: 1, rows });
            pixels
        });
        assert!(whole == bands);
        let mut parts = vec![0; SIDE * SIDE];
        let plan = Plan {
            threads: 1,
            rows: usize::MAX,
        };
        for top in (0..everything.bottom).step_by(16) {
            let bottom = everything.bottom.min(top + 16);
            let part = DamageRegion {
                top,
                bottom,
                ..everything
            };
            let canvas = Canvas::new(&mut parts, SIDE, SIDE);
            renderer.draw_parts(&stripes, canvas, &[part], everything, plan);
        }
        assert!(whole == parts);
    }

    #[test]
    fn only_what_changed_is_drawn_again() {
        let mut renderer = CpuRenderer::default();
        let mut pixels = vec![0; SIDE * SIDE];
        let background = quad(square(0.0, 0.0, SIDE as f32), gpui::white());
        let dot = |x| quad(square(x, 2.0, 2.0), gpui::black());
        let first = scene([background.clone(), dot(2.0)]);
        assert!(!renderer.shows(&first));
        renderer.draw(&first, Canvas::new(&mut pixels, SIDE, SIDE), 1);
        assert!(renderer.shows(&first));

        // Drawing this pixel again would erase the mark.
        let mark = 0x1234_5678;
        pixels[SIDE * SIDE - 1] = mark;
        let second = scene([background, dot(3.0)]);
        assert!(!renderer.shows(&second));
        let changed = renderer.draw(&second, Canvas::new(&mut pixels, SIDE, SIDE), 1);
        assert_eq!(changed.len(), 1);
        assert_eq!(
            pixels[2 * SIDE + 2..][..3],
            [0xffff_ffff, 0xff00_0000, 0xff00_0000]
        );
        assert_eq!(pixels[SIDE * SIDE - 1], mark);

        renderer.forget();
        assert!(!renderer.shows(&second));
        renderer.draw(&second, Canvas::new(&mut pixels, SIDE, SIDE), 1);
        assert_eq!(pixels[SIDE * SIDE - 1], 0xffff_ffff);
    }

    #[test]
    fn cached_pictures_match_the_first_frame_and_skip_crops() -> Result<()> {
        let mut renderer = CpuRenderer::default();
        let tile = renderer
            .sprite_atlas()
            .get_or_insert_with(image_key(1), &mut || {
                let extent = size(DevicePixels(100), DevicePixels(90));
                let pixels: Vec<u8> = (0..9000)
                    .flat_map(|i| [i as u8, (i / 100) as u8, 0, 255])
                    .collect();
                Ok(Some((extent, pixels.into())))
            })?
            .context("the atlas has no tile")?;
        let atlas = renderer.sprite_atlas().clone();
        let original = atlas.texture_bytes(tile.texture_id);
        let mut draw = |tile: AtlasTile, x| {
            let picture = scene([image(tile, square(x, -5., 43.))]);
            let mut pixels = vec![0; SIDE * SIDE];
            renderer.forget();
            renderer.draw(&picture, Canvas::new(&mut pixels, SIDE, SIDE), 1);
            pixels
        };
        let fractional = draw(tile, 1.25);
        let first = draw(tile, 1.);
        assert_ne!(fractional, first);
        assert_eq!(draw(tile, 1.), first);
        assert_eq!(draw(tile, 1.25), fractional);
        let bytes = original + 43 * 43 * 4;
        assert_eq!(atlas.texture_bytes(tile.texture_id), bytes);
        let mut other = tile;
        other.bounds.size.width = DevicePixels(80);
        other.bounds.origin.x += DevicePixels(17);
        let second = draw(other, 1.);
        assert_ne!(first, second);
        assert_eq!(atlas.texture_bytes(tile.texture_id), bytes, "cropping");
        assert_eq!(draw(other, 1.), second);
        assert_eq!(atlas.texture_bytes(tile.texture_id), bytes);
        Ok(())
    }

    #[test]
    fn scrolling_reuses_the_small_picture_only_while_the_tile_is_live() -> Result<()> {
        let mut renderer = CpuRenderer::default();
        let atlas = renderer.sprite_atlas().clone();
        let upload = |id, color: [u8; 4]| {
            let extent = size(DevicePixels(100), DevicePixels(100));
            atlas
                .get_or_insert_with(image_key(id), &mut || {
                    Ok(Some((extent, color.repeat(100 * 100).into())))
                })?
                .context("the atlas has no tile")
        };
        let photo = upload(1, [0, 0, 255, 255])?;
        let original = atlas.texture_bytes(photo.texture_id);
        let mut pixels = vec![0; SIDE * SIDE];
        let whole = DamageRegion {
            left: 0,
            top: 0,
            right: SIDE as i32,
            bottom: SIDE as i32,
        };
        for edge in [40., 42., 44., 46.] {
            let frame = scene([image(photo, square(0., 0., edge))]);
            let canvas = Canvas::new(&mut pixels, SIDE, SIDE);
            let plan = Plan {
                threads: 2,
                rows: 16,
            };
            renderer.draw_regions(&frame, canvas, &[whole], plan);
            assert_eq!(atlas.texture_bytes(photo.texture_id), original, "zooming");
        }
        for y in 0..3 {
            let frame = scene([image(photo, square(0., y as f32, 50.))]);
            renderer.draw(&frame, Canvas::new(&mut pixels, SIDE, SIDE), 1);
            assert_eq!(pixels[y * SIDE], 0xffff_0000);
        }
        let bytes = atlas.texture_bytes(photo.texture_id);
        assert_eq!(bytes, original + 50 * 50 * 4);

        atlas.remove(&image_key(1));
        assert_eq!(atlas.texture_bytes(photo.texture_id), 0);
        let next = upload(2, [255, 0, 0, 255])?;
        assert_eq!(photo.bounds, next.bounds);
        for y in 3..6 {
            let frame = scene([image(next, square(0., y as f32, 50.))]);
            renderer.draw(&frame, Canvas::new(&mut pixels, SIDE, SIDE), 1);
            assert_eq!(pixels[y * SIDE], 0xff00_00ff);
        }
        Ok(())
    }

    #[test]
    fn sprites_are_redrawn_when_their_atlas_tile_is_replaced() -> Result<()> {
        let mut renderer = CpuRenderer::default();
        let mut pixels = vec![0; SIDE * SIDE];
        let red = insert(&renderer, image_key(1), &[0, 0, 255, 255])?;
        let sprite = scene([image(red, square(0.0, 0.0, 4.0))]);
        renderer.draw(&sprite, Canvas::new(&mut pixels, SIDE, SIDE), 1);
        assert_eq!(pixels[0], 0xffff_0000);

        renderer.sprite_atlas().remove(&image_key(1));
        let blue = insert(&renderer, image_key(2), &[255, 0, 0, 255])?;
        assert_eq!(red.bounds, blue.bounds, "the atlas should reuse the tile");
        assert!(!renderer.shows(&sprite));
        renderer.draw(&sprite, Canvas::new(&mut pixels, SIDE, SIDE), 1);
        assert_eq!(pixels[0], 0xff00_00ff);
        Ok(())
    }

    /// Every frame of an animated image is an image of its own.
    #[cfg(gpui_frame_damage)]
    #[test]
    fn dozens_of_animated_images_leave_the_rest_of_the_window_alone() -> Result<()> {
        const IMAGES: usize = 48;
        let mut renderer = CpuRenderer::default();
        let mut pixels = vec![0; SIDE * SIDE];
        let mut next_frame = |renderer: &mut CpuRenderer, frame: usize| -> Result<_> {
            let mut tiles = Vec::new();
            for index in 0..IMAGES {
                let texel = [frame as u8, index as u8, 0, 255];
                tiles.push(insert(renderer, image_key(frame * IMAGES + index), &texel)?);
                if frame > 0 {
                    let last = image_key((frame - 1) * IMAGES + index);
                    renderer.sprite_atlas().remove(&last);
                }
            }
            let scene = scene(tiles.into_iter().enumerate().map(|(index, tile)| {
                let (column, row) = (index % 12, index / 12);
                image(tile, square(column as f32 * 10.0, row as f32 * 10.0, 4.0))
            }));
            renderer.draw(&scene, Canvas::new(&mut pixels, SIDE, SIDE), 1);
            // Drawing this pixel again would erase the mark.
            let mark = std::mem::replace(&mut pixels[SIDE * SIDE - 1], 0x1234_5678);
            let shown = (0..IMAGES).map(|index| pixels[(index / 12 * SIDE + index % 12) * 10]);
            Ok((mark, shown.collect::<Vec<_>>()))
        };
        next_frame(&mut renderer, 0)?;
        for frame in 1..4 {
            let (mark, shown) = next_frame(&mut renderer, frame)?;
            assert_eq!(mark, 0x1234_5678, "frame {frame} drew the whole window");
            for (index, pixel) in shown.into_iter().enumerate() {
                let expected = 0xff00_0000 | (index as u32) << 8 | frame as u32;
                assert_eq!(pixel, expected, "image {index} of frame {frame}");
            }
        }
        Ok(())
    }

    #[test]
    fn the_parts_of_diagonal_gradients_share_their_colors() {
        let whole = square(0.0, 0.0, SIDE as f32);
        let gradients = [
            (gpui::red(), gpui::blue(), ColorSpace::Srgb),
            (gpui::red(), gpui::blue().opacity(0.3), ColorSpace::Srgb),
            (gpui::red(), gpui::blue(), ColorSpace::Oklab),
        ]
        .map(|(from, to, color_space)| {
            let stops = [(from, 0.0), (to, 1.0)].map(|(color, at)| linear_color_stop(color, at));
            linear_gradient(30.0, stops[0], stops[1]).color_space(color_space)
        });
        let part = |background: Background, mask: Bounds<ScaledPixels>| {
            Primitive::from(Quad {
                bounds: whole,
                content_mask: ContentMask { bounds: mask },
                background,
                ..Quad::default()
            })
        };
        let draw = |renderer: &mut CpuRenderer, scene: &Scene| {
            let mut pixels = vec![0; SIDE * SIDE];
            renderer.forget();
            renderer.draw(scene, Canvas::new(&mut pixels, SIDE, SIDE), 1);
            pixels
        };
        let expected = gradients.map(|background| {
            let scene = scene([part(background, whole)]);
            draw(&mut CpuRenderer::default(), &scene)
        });

        let rows = scene((0..SIDE).map(|row| {
            let mut mask = whole;
            mask.origin.y = (row as f32).into();
            mask.size.height = 1.0.into();
            part(gradients[row % gradients.len()], mask)
        }));
        let mut renderer = CpuRenderer::default();
        COMPUTED_RAMPS.set(0);
        for _ in 0..2 {
            let pixels = draw(&mut renderer, &rows);
            for (row, pixels) in pixels.chunks(SIDE).enumerate() {
                let expected = &expected[row % gradients.len()][row * SIDE..][..SIDE];
                assert!(pixels == expected, "row {row} differs");
            }
        }

        // A large frame is drawn in bands.
        let everything = DamageRegion {
            left: 0,
            top: 0,
            right: SIDE as i32,
            bottom: SIDE as i32,
        };
        for (background, expected) in gradients.into_iter().zip(&expected) {
            let mut pixels = vec![0; SIDE * SIDE];
            let canvas = Canvas::new(&mut pixels, SIDE, SIDE);
            let plan = Plan {
                threads: 1,
                rows: 16,
            };
            let scene = scene([part(background, whole)]);
            renderer.draw_regions(&scene, canvas, &[everything], plan);
            assert!(pixels == *expected);
        }
        assert_eq!(COMPUTED_RAMPS.get(), gradients.len());
    }

    #[test]
    fn sprites_of_a_layer_keep_their_order() -> Result<()> {
        let mut renderer = CpuRenderer::default();
        let red = insert(&renderer, image_key(1), &[0, 0, 255, 255])?;
        let blue = insert(&renderer, image_key(2), &[255, 0, 0, 255])?;
        let bounds = square(0.0, 0.0, 4.0);
        for (tiles, top) in [
            ([red, blue, red], 0xffff_0000),
            ([blue, red, blue], 0xff00_00ff),
        ] {
            let mut scene = Scene::default();
            scene.push_layer();
            for tile in tiles {
                scene.insert_primitive(image(tile, bounds));
            }
            scene.pop_layer();
            scene.finish();
            assert_eq!(corner_over(0, &mut renderer, &scene), top);
        }
        Ok(())
    }

    #[test]
    fn transparent_windows_get_premultiplied_pixels() -> Result<()> {
        let mut renderer = CpuRenderer::default();
        let bounds = square(0.0, 0.0, 4.0);
        let half_red = quad(bounds, gpui::red().opacity(0.5));
        let photo = insert(&renderer, image_key(1), &[255, 0, 0, 51])?;
        for (primitive, over_nothing, over_half_white) in [
            (half_red, 0x8080_0000, 0xc0c0_4040),
            (image(photo, bounds), 0x3300_0033, 0x9966_6699),
        ] {
            let scene = scene([primitive]);
            for (background, expected) in [(0, over_nothing), (0x8080_8080, over_half_white)] {
                let pixel = corner_over(background, &mut renderer, &scene);
                assert_eq!(pixel, expected, "{pixel:#x} instead of {expected:#x}");
            }
        }
        Ok(())
    }

    #[test]
    fn a_premultiplied_picture_adds_the_light_above_its_alpha() -> Result<()> {
        let mut renderer = CpuRenderer::default();
        let bounds = square(0.0, 0.0, 4.0);
        let glow = insert(&renderer, image_key(1), &[51, 102, 153, 51])?;
        let Primitive::PolychromeSprite(sprite) = image(glow, bounds) else {
            unreachable!("an image is a polychrome sprite");
        };
        let scene = scene([Primitive::from(sprite.with_premultiplied_alpha())]);
        for (background, expected) in [
            (0xff00_0000, 0xff99_6633),
            (0xff80_8080, 0xffff_cc99),
            // The sum stops at white.
            (0xffff_ffff, 0xffff_ffff),
        ] {
            let pixel = corner_over(background, &mut renderer, &scene);
            assert_eq!(pixel, expected, "{pixel:#x} instead of {expected:#x}");
        }
        Ok(())
    }

    #[test]
    fn glyphs_follow_the_order_of_the_subpixels() -> Result<()> {
        let mut renderer = CpuRenderer::default();
        let params = RenderGlyphParams {
            font_id: FontId(0),
            glyph_id: GlyphId(1),
            font_size: Pixels::from(16.0),
            subpixel_variant: Point::default(),
            scale_factor: 1.0,
            is_emoji: false,
            subpixel_rendering: true,
            dilation: 0,
        };
        let bounds = square(0.0, 0.0, 4.0);
        // Covers the blue subpixel and nothing else.
        let glyph = scene([Primitive::from(SubpixelSprite {
            order: 0,
            pad: 0,
            tile: insert(&renderer, AtlasKey::Glyph(params), &[255, 0, 0, 0])?,
            bounds,
            content_mask: ContentMask { bounds },
            color: gpui::white(),
            transformation: TransformationMatrix::unit(),
        })]);
        for (is_bgr, expected) in [(false, 0xff00_00ff), (true, 0xffff_0000)] {
            renderer.set_subpixel_layout(is_bgr);
            assert_eq!(corner_over(0xff00_0000, &mut renderer, &glyph), expected);
        }
        Ok(())
    }

    #[test]
    #[cfg(gpui_custom_passes)]
    fn what_needs_a_gpu_is_left_out() -> Result<()> {
        let mut renderer = CpuRenderer::default();
        let bounds = square(0.0, 0.0, 16.0);
        let mask = ContentMask { bounds };
        let effect = test_effects::inversion([0.0, 0.0, 16.0, 16.0], [SIDE as u32; 2]);
        let svg = AtlasKey::Svg(RenderSvgParams {
            path: "icon.svg".into(),
            size: size(DevicePixels(4), DevicePixels(4)),
        });
        let icon = MonochromeSprite {
            order: 0,
            animation: Default::default(),
            tile: insert(&renderer, svg, &[255])?,
            bounds: square(0.0, 0.0, 4.0),
            content_mask: mask,
            color: gpui::blue(),
            transformation: TransformationMatrix::unit(),
        };
        let custom = PaintCustom {
            order: 0,
            bounds,
            content_mask: mask,
            reads_target: false,
            data: Rc::new(()),
        };
        let scene = scene([
            quad(bounds, gpui::red()),
            PaintCustom::backdrop_effect(Rc::new(effect), mask).into(),
            custom.into(),
            icon.into(),
        ]);
        let mut pixels = vec![0; SIDE * SIDE];
        renderer.draw(&scene, Canvas::new(&mut pixels, SIDE, SIDE), 1);
        assert_eq!(pixels[0], 0xff00_00ff);
        assert_eq!(pixels[5], 0xffff_0000);
        Ok(())
    }

    /// An app that zooms in on a circle can make it much larger than the window.
    #[test]
    fn a_huge_circle_does_not_hold_up_the_frame() {
        let (send, frame) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            // The edge of the circle runs through the window from corner to corner.
            let (radius, middle) = (100_000.0, SIDE as f32 / 2.0);
            let origin = middle - radius * (1.0 - std::f32::consts::FRAC_1_SQRT_2);
            let bounds = square(origin, origin, 2.0 * radius);
            let circle = scene([Primitive::from(Quad {
                bounds,
                content_mask: ContentMask { bounds },
                background: gpui::white().into(),
                corner_radii: gpui::Corners::all(radius.into()),
                ..Quad::default()
            })]);
            let mut pixels = vec![0; SIDE * SIDE];
            CpuRenderer::default().draw(&circle, Canvas::new(&mut pixels, SIDE, SIDE), 1);
            send.send(pixels)
        });
        let time = std::time::Duration::from_secs(30);
        let pixels = frame.recv_timeout(time).expect("the frame takes too long");
        assert_eq!(pixels[0], 0);
        assert_eq!(pixels[SIDE * SIDE - 1], 0xffff_ffff);
        let inside = pixels.iter().filter(|pixel| **pixel != 0).count();
        assert!(inside.abs_diff(SIDE * SIDE / 2) < 3 * SIDE, "{inside}");
    }

    /// The shadow of a circle that an app zooms in on is as large as the circle.
    #[test]
    fn a_huge_blurred_shadow_does_not_hold_up_the_frame() {
        let (send, frame) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            // The edge of the circle runs through the window from corner to corner.
            let (radius, middle) = (30_000.0, SIDE as f32 / 2.0);
            let origin = middle - radius * (1.0 - std::f32::consts::FRAC_1_SQRT_2);
            let bounds = square(origin, origin, 2.0 * radius);
            let window = square(0.0, 0.0, SIDE as f32);
            let shadow = scene([Primitive::from(Shadow {
                order: 0,
                blur_radius: 8.0.into(),
                bounds: window,
                corner_radii: Default::default(),
                content_mask: ContentMask { bounds: window },
                color: gpui::white(),
                shape_bounds: bounds,
                shape_corner_radii: gpui::Corners::all(radius.into()),
                inset: false.into(),
                #[cfg(gpui_corner_curve)]
                corner_curve: Default::default(),
                pad: 0,
            })]);
            let mut pixels = vec![0; SIDE * SIDE];
            CpuRenderer::default().draw(&shadow, Canvas::new(&mut pixels, SIDE, SIDE), 1);
            send.send(pixels)
        });
        let time = std::time::Duration::from_secs(30);
        let pixels = frame.recv_timeout(time).expect("the frame takes too long");
        assert_eq!(pixels[0], 0);
        assert_eq!(pixels[SIDE * SIDE - 1], 0xffff_ffff);
        let strength = pixels[(SIDE + 1) * SIDE / 2] >> 24;
        assert!(strength.abs_diff(128) < 16, "{strength} on the edge");
    }

    #[test]
    fn shadows_are_not_drawn_where_a_box_hides_them() {
        let whole = square(0.0, 0.0, SIDE as f32);
        let region = DamageRegion {
            left: 0,
            top: 0,
            right: SIDE as i32,
            bottom: SIDE as i32,
        };
        let shape_bounds = square(14.0, 14.0, 100.0);
        let corner_radii = gpui::Corners::all(8.0.into());
        let shadow = Shadow {
            order: 0,
            blur_radius: 6.0.into(),
            bounds: shape_bounds.dilate(14.0.into()),
            corner_radii: Default::default(),
            content_mask: ContentMask { bounds: whole },
            color: gpui::black().opacity(0.4),
            shape_bounds,
            shape_corner_radii: corner_radii,
            inset: false.into(),
            #[cfg(gpui_corner_curve)]
            corner_curve: Default::default(),
            pad: 0,
        };
        let gradient = |alpha| {
            let [from, to] = [gpui::red(), gpui::blue().opacity(alpha)];
            let (from, to) = (linear_color_stop(from, 0.0), linear_color_stop(to, 1.0));
            linear_gradient(30.0, from, to)
        };
        let card = square(14.0, 12.0, 100.0);
        for (bounds, background, is_hidden) in [
            (card, gpui::white().into(), true),
            (card, gradient(1.0), true),
            (card, gpui::white().opacity(0.9).into(), false),
            (card, gradient(0.9), false),
            // These are beside the middle of the shadow.
            (square(-72.0, 12.0, 100.0), gradient(1.0), false),
            (square(100.0, 12.0, 100.0), gpui::white().into(), false),
        ] {
            let cover = Quad {
                bounds,
                content_mask: ContentMask { bounds: whole },
                background,
                corner_radii,
                ..Quad::default()
            };
            // The box doesn't hide the shadow of the next one, which is in front of it.
            let scene = scene([
                quad(whole, gpui::green()),
                shadow.into(),
                cover.into(),
                shadow.into(),
            ]);
            // The small bands don't look for what the box hides.
            let [(shown, left_out), (expected, none)] = [SIDE, 15].map(|rows| {
                let mut pixels = vec![0; SIDE * SIDE];
                let canvas = Canvas::new(&mut pixels, SIDE, SIDE);
                let plan = Plan { threads: 1, rows };
                HIDDEN_PIXELS.set(0);
                CpuRenderer::default().draw_regions(&scene, canvas, &[region], plan);
                (pixels, HIDDEN_PIXELS.get())
            });
            assert!(shown == expected, "{bounds:?} with {background:?}");
            // The card has 10,000 pixels.
            assert_eq!(left_out > 7000, is_hidden, "{left_out} pixels left out");
            assert_eq!(none, 0);
        }
    }

    #[test]
    fn a_bottom_border_leaves_the_top_corners_clear() {
        let bounds = square(0.0, 0.0, 12.0);
        let mut border_widths = gpui::Edges::default();
        border_widths.bottom = 2.0.into();
        let scene = scene([Primitive::from(Quad {
            bounds,
            content_mask: ContentMask { bounds },
            border_color: gpui::white(),
            border_widths,
            corner_radii: gpui::Corners::all(4.0.into()),
            ..Quad::default()
        })]);
        let mut pixels = vec![0; SIDE * SIDE];
        CpuRenderer::default().draw(&scene, Canvas::new(&mut pixels, SIDE, SIDE), 1);
        assert!(pixels[..3 * SIDE].iter().all(|pixel| *pixel == 0));
        assert_eq!(pixels[11 * SIDE + 6], 0xffff_ffff);
    }

    #[test]
    fn edges_at_the_same_place_leave_no_gap() {
        let whole = DamageRegion {
            left: 0,
            top: 0,
            right: SIDE as i32,
            bottom: SIDE as i32,
        };
        for step in 0..1024 {
            let position = step as f32 / 256.0;
            // Computed in another way, the same edge is a little off.
            let nearly = f32::from_bits((position + 1.0).to_bits() + 3) - 1.0;
            let mask = ContentMask {
                bounds: square(0.0, 0.0, SIDE as f32),
            };
            let before = covered(&square(position - 8.0, 0.0, 8.0), &mask, whole);
            let after = covered(&square(nearly, 0.0, 8.0), &mask, whole);
            assert_eq!(before.right.max(0), after.left, "at {position}");
        }
    }

    #[test]
    fn opaque_occluders_skip_covered_layers_and_match_full_redraw() {
        let full = square(0.0, 0.0, SIDE as f32);
        let panel = square(16.0, 16.0, 96.0);
        let inner = square(32.0, 32.0, 32.0);

        let make = |inner_color| {
            let dot = |index| {
                let [column, row] = [index % 5, index / 5].map(|cell| 34.0 + 6.0 * cell as f32);
                quad(square(column, row, 4.0), gpui::black())
            };
            let layers = [
                quad(full, gpui::red()),
                quad(panel, gpui::blue()),
                quad(inner, inner_color),
            ];
            scene(layers.into_iter().chain((0..20).map(dot)))
        };

        let first = make(gpui::green());
        let second = make(gpui::white());
        let mut renderer = CpuRenderer::default();
        let mut incremental = vec![0xdead_beef; SIDE * SIDE];
        renderer.draw(&first, Canvas::new(&mut incremental, SIDE, SIDE), 1);
        renderer.draw(&second, Canvas::new(&mut incremental, SIDE, SIDE), 1);

        let mut fresh = vec![0; SIDE * SIDE];
        let mut fresh_renderer = CpuRenderer::default();
        fresh_renderer.draw(&second, Canvas::new(&mut fresh, SIDE, SIDE), 1);
        assert_eq!(incremental, fresh);

        let region = DamageRegion {
            left: 32,
            top: 32,
            right: 64,
            bottom: 64,
        };
        assert_eq!(
            Batches::new(&second).last_opaque_cover(region),
            Some((0, 2))
        );
    }

    #[test]
    fn dimming_behind_a_panel_matches_narrow_bands() {
        const SIDE: usize = 400;
        let full = square(0.0, 0.0, SIDE as f32);
        let whole = DamageRegion {
            left: 0,
            top: 0,
            right: SIDE as i32,
            bottom: SIDE as i32,
        };
        let mut renderer = CpuRenderer::default();
        for opacity in [1.0, 0.75] {
            let mut panel = quad(square(40.25, 30.75, 320.0), gpui::blue().opacity(opacity));
            if let Primitive::Quad(panel) = &mut panel {
                panel.corner_radii = gpui::Corners::all(16.0.into());
                panel.content_mask.bounds = square(50.0, 15.0, 300.0);
            }
            let scene = scene([
                quad(full, gpui::red()),
                quad(full, gpui::black().opacity(0.45)),
                panel,
                quad(square(90.0, 80.0, 250.0), gpui::green().opacity(0.25)),
            ]);
            let mut shown = vec![0; SIDE * SIDE];
            let mut expected = vec![0; SIDE * SIDE];
            for (pixels, rows) in [(&mut shown, SIDE), (&mut expected, 16)] {
                renderer.draw_regions(
                    &scene,
                    Canvas::new(pixels, SIDE, SIDE),
                    &[whole],
                    Plan { threads: 1, rows },
                );
            }
            assert!(shown == expected, "opacity {opacity}");
        }
    }

    #[test]
    fn what_a_new_frame_of_a_video_hides_is_not_drawn() -> Result<()> {
        const SIDE: usize = 400;
        let whole = DamageRegion {
            left: 0,
            top: 0,
            right: SIDE as i32,
            bottom: SIDE as i32,
        };
        // The part of the video between its corners, which are this high.
        let without_corners = |height: i32| DamageRegion {
            left: 40,
            top: 30 + height,
            right: 360,
            bottom: 350 - height,
        };
        for (left, alpha, opacity, radius, is_grayscale, hidden) in [
            (40.0, 255, 1.0, 0.0, false, Some(without_corners(0))),
            (40.25, 255, 1.0, 0.0, false, Some(without_corners(0))),
            (40.0, 255, 1.0, 12.0, false, Some(without_corners(13))),
            (40.0, 255, 1.0, 0.0, true, Some(without_corners(1))),
            // The left and the right edge are soft.
            (40.25, 255, 1.0, 12.0, false, None),
            (40.25, 255, 1.0, 0.0, true, None),
            (40.0, 255, 0.5, 0.0, false, None),
            (40.0, 254, 1.0, 0.0, false, None),
        ] {
            let mut renderer = CpuRenderer::default();
            let mut shown = vec![0; SIDE * SIDE];
            for frame in 0..3 {
                let texel = [90, 60, frame as u8 * 50, alpha];
                let tile = insert(&renderer, image_key(frame), &texel)?;
                let mut video = image(tile, square(left, 30.0, 320.0));
                if let Primitive::PolychromeSprite(video) = &mut video {
                    video.grayscale = is_grayscale.into();
                    video.opacity = opacity;
                    video.corner_radii = gpui::Corners::all(radius.into());
                }
                let scene = scene([
                    quad(square(0.0, 0.0, 400.0), gpui::white()),
                    quad(square(20.0, 20.0, 340.0), gpui::red()),
                    video,
                    quad(square(100.0, 100.0, 20.0), gpui::blue().opacity(0.5)),
                ]);
                let changed = renderer.draw(&scene, Canvas::new(&mut shown, SIDE, SIDE), 1);
                for part in changed {
                    let found = renderer.atlas.with_tiles(|tiles| {
                        let frame = Frame {
                            batches: Batches::new(&scene),
                            regions: &[],
                            scrolled: DamageRegion::default(),
                            tiles,
                            background: 0,
                            is_bgr: false,
                        };
                        Painter::default().opaque_image(&frame, part)
                    });
                    let found = found.map(|(_, hidden)| hidden);
                    assert_eq!(found, hidden, "alpha {alpha}, radius {radius}");
                }
                // These bands are too small to look for what the image hides.
                let bands = Plan {
                    threads: 1,
                    rows: 16,
                };
                let mut expected = vec![0; SIDE * SIDE];
                let canvas = Canvas::new(&mut expected, SIDE, SIDE);
                renderer.draw_regions(&scene, canvas, &[whole], bands);
                assert!(shown == expected, "alpha {alpha}, radius {radius}");
            }
        }
        Ok(())
    }
}
