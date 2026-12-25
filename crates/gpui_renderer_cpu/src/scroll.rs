//! Finds out that most of a changed region only moved up or down, so that its pixels can be moved
//! instead of drawn again.

use gpui::{
    AtlasChanges, AtlasTextureId, AtlasTile, BorderStyle, Bounds, ContentMask, Corners, Edges,
    Hsla, MonochromeSprite, PaintedFrame, PaintedPath, PolychromeSprite, PrimitiveBatch, Quad,
    ScaledPixels, Scene, Shadow, SubpixelSprite, TileId, TransformationMatrix, Underline,
};

use crate::{
    DamageRegion,
    frame::around,
    glyph::{is_unit, transformed_bounds},
    renderer::covered,
    shadow,
};

/// With fewer pixels to draw, looking for a scroll takes longer than it can save.
const LARGE: i64 = 1 << 17;

/// With fewer pixels for each primitive of the scene, such as in small and dense text, comparing
/// the primitives takes about as long as drawing them. Counted in instructions, both are equal at
/// about 95.
const SPARSE: i64 = 128;

/// How many sprites tell whether something scrolls, and how many of them are searched for in the
/// last frame before giving up.
const SAMPLES: usize = 24;
const SEARCHES: usize = 3;

/// How many places further a sprite is looked for in the list of the last frame.
const FURTHEST: usize = 1024;

/// How many places further a box or an image is looked for, because there are fewer of them.
const NEAR: usize = 32;

/// How many more of the sampled boxes and images may be between pixels than have moved along.
const FEW: usize = 4;

/// How many items are looked at before all of them are sorted to find one.
const NEXT: usize = 32;

/// How many parts are drawn again at most.
const MOST_PARTS: usize = 12;

/// How many frames are drawn without looking for a scroll at most, after it often failed.
const LONGEST_PAUSE: u32 = 30;

/// Looks for scrolls, and less and less often while that saves little. So whatever makes the search
/// fail, a long animation loses little time to it.
#[derive(Default)]
pub(crate) struct Search {
    /// How many more frames to draw without a search.
    pause: u32,
    /// How long the next pause will be if the next search saves little as well.
    next_pause: u32,
}

impl Search {
    /// Looks for the largest part of `regions` that shows what `last` had in other rows.
    pub(crate) fn find(
        &mut self,
        last: &PaintedFrame,
        scene: &Scene,
        changes: &AtlasChanges,
        regions: &[DamageRegion],
    ) -> Option<Scroll> {
        let region = *regions.iter().max_by_key(|region| pixels(**region))?;
        if pixels(region) < LARGE.max(SPARSE * scene.len() as i64)
            || matches!(changes, AtlasChanges::Everything)
            || has_wallpaper(scene, region)
        {
            return None;
        }
        if self.pause > 0 {
            self.pause -= 1;
            return None;
        }
        let scroll = find(last, scene, changes, region);
        let saves_most = scroll.as_ref().is_some_and(|scroll| {
            scroll.rest.iter().copied().map(pixels).sum::<i64>() * 4 <= pixels(region)
        });
        if saves_most {
            // Poor searches can alternate with good ones.
            self.next_pause /= 2;
        } else {
            self.pause = self.next_pause;
            self.next_pause = (self.next_pause * 2 + 2).min(LONGEST_PAUSE);
        }
        scroll
    }
}

/// Pixels to move and what to draw after that.
pub(crate) struct Scroll {
    /// What changed. All of the following is in here.
    pub(crate) region: DamageRegion,
    /// The pixels that get the ones `by` rows above them, or below them if that is negative.
    pub(crate) to: DamageRegion,
    pub(crate) by: i32,
    /// What moving the pixels doesn't get right. These parts don't overlap.
    pub(crate) rest: Vec<DamageRegion>,
}

fn pixels(region: DamageRegion) -> i64 {
    if region.is_empty() {
        return 0;
    }
    i64::from(region.right - region.left) * i64::from(region.bottom - region.top)
}

fn moved(region: DamageRegion, by: i32) -> DamageRegion {
    DamageRegion {
        top: region.top + by,
        bottom: region.bottom + by,
        ..region
    }
}

/// Whether most of `region` shows a gradient, a pattern or an image, in front of which nothing can
/// be moved.
fn has_wallpaper(scene: &Scene, region: DamageRegion) -> bool {
    let half = pixels(region) / 2;
    let fills = |bounds: &Bounds<ScaledPixels>, mask: &ContentMask<ScaledPixels>| {
        bounds.size.width.as_f32() * bounds.size.height.as_f32() >= half as f32
            && pixels(covered(bounds, mask, region)) >= half
    };
    let mut quads = scene.quads.iter();
    let mut images = scene.polychrome_sprites.iter();
    quads
        .any(|quad| fills(&quad.bounds, &quad.content_mask) && quad.background.as_solid().is_none())
        || images.any(|image| fills(&image.bounds, &image.content_mask))
}

/// What a frame draws. Whatever needs a GPU is missing, because it changes no pixels.
struct Primitives<'a> {
    shadows: &'a [Shadow],
    quads: &'a [Quad],
    paths: &'a [PaintedPath],
    underlines: &'a [Underline],
    monochrome_sprites: &'a [MonochromeSprite],
    subpixel_sprites: &'a [SubpixelSprite],
    polychrome_sprites: &'a [PolychromeSprite],
}

impl<'a> Primitives<'a> {
    fn of_frame(frame: &'a PaintedFrame) -> Self {
        Self {
            shadows: frame.shadows(),
            quads: frame.quads(),
            paths: frame.paths(),
            underlines: frame.underlines(),
            monochrome_sprites: frame.monochrome_sprites(),
            subpixel_sprites: frame.subpixel_sprites(),
            polychrome_sprites: frame.polychrome_sprites(),
        }
    }

    fn of_scene(scene: &'a Scene) -> Self {
        Self {
            shadows: &scene.shadows,
            quads: &scene.quads,
            paths: &scene.paths,
            underlines: &scene.underlines,
            monochrome_sprites: &scene.monochrome_sprites,
            subpixel_sprites: &scene.subpixel_sprites,
            polychrome_sprites: &scene.polychrome_sprites,
        }
    }
}

/// Looks for the largest part of `region` that shows what `last` had in other rows.
fn find(
    last: &PaintedFrame,
    scene: &Scene,
    changes: &AtlasChanges,
    region: DamageRegion,
) -> Option<Scroll> {
    let (before, after) = (Primitives::of_frame(last), Primitives::of_scene(scene));
    let by = motion(&before, &after, region)?;
    let boxes = moving_boxes(before.quads, after.quads, region, by, |quad| &quad.bounds);
    let [images_before, images_after] = [before.polychrome_sprites, after.polychrome_sprites];
    let images = moving_boxes(images_before, images_after, region, by, |image| {
        &image.bounds
    });
    if boxes.0 + images.0 > boxes.1 + images.1 + FEW {
        return None;
    }
    // Regions have a pixel to spare on each side, which often shows something that stays.
    let inside = DamageRegion {
        left: region.left + 1,
        top: region.top + 1,
        right: region.right - 1,
        bottom: region.bottom - 1,
    };
    let to = inside.intersect(moved(inside, by));
    if pixels(to) * 2 < pixels(region) {
        return None;
    }
    let filter = changes.tile_filter(scene.len());
    let is_new = |tile: &AtlasTile| match &filter {
        Some(touches) => touches(tile),
        None => changes.touches(tile),
    };
    let before = items(&before, last.batches(), |_| false, moved(to, -by), by);
    let after = items(&after, scene.batches(), is_new, to, 0);
    let mut rest = differences(&before, &after, pixels(region) / 2)?;
    rest.extend(
        around(region, to)
            .into_iter()
            .filter(|part| !part.is_empty()),
    );
    Some(Scroll {
        region,
        to,
        by,
        rest,
    })
}

/// Stands for a sprite when looking for it in the last frame.
#[derive(Clone, Copy, PartialEq)]
struct Mark {
    tile: TileId,
    left: f32,
    top: f32,
}

impl Mark {
    #[inline(always)]
    fn new(tile: &AtlasTile, bounds: &Bounds<ScaledPixels>) -> Self {
        Self {
            tile: tile.tile_id,
            left: bounds.origin.x.as_f32(),
            top: bounds.origin.y.as_f32(),
        }
    }

    /// How far below this one `other` is, if it is the same sprite in the same columns.
    #[inline(always)]
    fn motion(self, other: Self) -> Option<f32> {
        (self.tile == other.tile && self.left == other.left).then_some(other.top - self.top)
    }
}

/// How far down most of what is in `region` has moved. This looks at a few sprites of the kind
/// that `after` has most of.
fn motion(before: &Primitives, after: &Primitives, region: DamageRegion) -> Option<i32> {
    let [monochrome, subpixel, polychrome] = [
        after.monochrome_sprites.len(),
        after.subpixel_sprites.len(),
        after.polychrome_sprites.len(),
    ];
    if subpixel >= monochrome.max(polychrome) {
        let mark = |sprite: &SubpixelSprite| Mark::new(&sprite.tile, &sprite.bounds);
        common_motion(
            before.subpixel_sprites,
            after.subpixel_sprites,
            region,
            mark,
        )
    } else if monochrome >= polychrome {
        let mark = |sprite: &MonochromeSprite| Mark::new(&sprite.tile, &sprite.bounds);
        common_motion(
            before.monochrome_sprites,
            after.monochrome_sprites,
            region,
            mark,
        )
    } else {
        let mark = |sprite: &PolychromeSprite| Mark::new(&sprite.tile, &sprite.bounds);
        common_motion(
            before.polychrome_sprites,
            after.polychrome_sprites,
            region,
            mark,
        )
    }
}

fn common_motion<T>(
    before: &[T],
    after: &[T],
    region: DamageRegion,
    mark: impl Fn(&T) -> Mark,
) -> Option<i32> {
    let mut others = Vec::with_capacity(SAMPLES);
    let mut seen = 0;
    let step = after.len().div_ceil(SAMPLES).max(1);
    for index in (0..after.len()).step_by(step) {
        let sample = mark(&after[index]);
        if !(region.left as f32..region.right as f32).contains(&sample.left)
            || !(region.top as f32..region.bottom as f32).contains(&sample.top)
        {
            continue;
        }
        seen += 1;
        // If something was inserted or removed, the sprites after it have other places.
        let from_end = (index + before.len()).checked_sub(after.len());
        let stays = |index| before.get(index).is_some_and(|last| mark(last) == sample);
        if !stays(index) && !from_end.is_some_and(stays) {
            others.push((index, sample));
        }
    }
    if others.len() * 2 < seen {
        return None;
    }
    let mut votes: Vec<(f32, usize)> = Vec::new();
    let step = others.len().div_ceil(SEARCHES).max(1);
    for &(index, sample) in others.iter().step_by(step) {
        let next = after.get(index + 1).map(&mark);
        let near = index.saturating_sub(FURTHEST)..before.len().min(index + FURTHEST);
        for index in near {
            let last = &before[index];
            let Some(by) = mark(last).motion(sample) else {
                continue;
            };
            // Many lines begin with the same letter, but not with the same two.
            let goes_on = match (before.get(index + 1), next) {
                (Some(last), Some(next)) => mark(last).motion(next) == Some(by),
                _ => true,
            };
            if by == 0.0 || by.fract() != 0.0 || !goes_on {
                continue;
            }
            match votes.iter_mut().find(|vote| vote.0 == by) {
                Some(vote) => vote.1 += 1,
                None => votes.push((by, 1)),
            }
        }
    }
    let (by, _) = votes.into_iter().max_by(|one, other| {
        let closer = other.0.abs().total_cmp(&one.0.abs());
        one.1.cmp(&other.1).then(closer)
    })?;
    Some(by as i32)
}

/// Counts how many of a few boxes in `region` moved down by nearly `by` and how many by exactly
/// that. After scrolling by a part of a pixel, letters are at whole pixels again, but boxes are not.
fn moving_boxes<T>(
    before: &[T],
    after: &[T],
    region: DamageRegion,
    by: i32,
    bounds: impl Fn(&T) -> &Bounds<ScaledPixels>,
) -> (usize, usize) {
    let (mut between, mut moved) = (0, 0);
    let step = after.len().div_ceil(SAMPLES).max(1);
    for index in (0..after.len()).step_by(step) {
        let sample = bounds(&after[index]);
        let [left, top] = [sample.origin.x.as_f32(), sample.origin.y.as_f32()];
        if !(region.left as f32..region.right as f32).contains(&left)
            || !(region.top as f32..region.bottom as f32).contains(&top)
        {
            continue;
        }
        let near = index.saturating_sub(NEAR)..before.len().min(index + NEAR);
        let mut near = before.get(near).unwrap_or_default().iter().map(&bounds);
        let distance = near.find_map(|last| {
            let is_same = last.origin.x == sample.origin.x && last.size == sample.size;
            let distance = top - last.origin.y.as_f32() - by as f32;
            (is_same && distance.abs() < 1.0).then_some(distance)
        });
        match distance {
            Some(0.0) => moved += 1,
            Some(_) => between += 1,
            None => {}
        }
    }
    (between, moved)
}

/// A primitive after it was moved with the pixels.
struct Item {
    /// Stands for everything that its pixels in `area` depend on. `None` if it has to be drawn
    /// again.
    look: Option<u64>,
    area: DamageRegion,
}

/// Whether `bounds` still have the same height and the same distance to the grid of pixels after
/// moving them by whole pixels, whatever is computed with them.
fn is_exact(bounds: &Bounds<ScaledPixels>) -> bool {
    [bounds.origin.y, bounds.size.height].iter().all(|length| {
        let length = length.as_f32();
        length.abs() < 16384.0 && (length * 64.0) as i32 as f32 == length * 64.0
    })
}

/// Lists what the pixels of `clip` show, in the order it is drawn and moved down by `by`.
fn items(
    primitives: &Primitives,
    batches: impl Iterator<Item = PrimitiveBatch>,
    is_new: impl Fn(&AtlasTile) -> bool,
    clip: DamageRegion,
    by: i32,
) -> Vec<Item> {
    let sprites = primitives.monochrome_sprites.len() + primitives.subpixel_sprites.len();
    let mut items = Vec::with_capacity(sprites + primitives.quads.len());
    let mut push = |area: DamageRegion, look: Option<Look>| {
        let look = look.map(|look| look.0);
        let area = moved(area, by);
        items.push(Item { look, area });
    };
    let edges = [clip.left, clip.top, clip.right, clip.bottom].map(|edge| edge as f32);
    let area_of = |bounds: &Bounds<ScaledPixels>, mask: &_| {
        let [left, top] = [bounds.origin.x.as_f32(), bounds.origin.y.as_f32()];
        // Most of what is elsewhere can be left out before anything is rounded.
        if left > edges[2]
            || top > edges[3]
            || left + bounds.size.width.as_f32() < edges[0]
            || top + bounds.size.height.as_f32() < edges[1]
        {
            return None;
        }
        let area = covered(bounds, mask, clip);
        (!area.is_empty()).then_some(area)
    };
    let new = |kind, bounds: &Bounds<ScaledPixels>| {
        is_exact(bounds).then(|| Look::new(kind).bounds(bounds, by))
    };
    let glyph = |kind,
                 tile: &AtlasTile,
                 bounds: &Bounds<ScaledPixels>,
                 mask: &ContentMask<ScaledPixels>,
                 color: &Hsla,
                 matrix: &TransformationMatrix| {
        if !is_unit(matrix) {
            let bounds = transformed_bounds(matrix, *bounds);
            return Some((area_of(&bounds, mask)?, None));
        }
        let area = area_of(bounds, mask)?;
        let look = if is_new(tile) {
            None
        } else {
            new(kind, bounds)
        };
        Some((area, look.map(|look| look.tile(tile).color(color))))
    };
    for batch in batches {
        match batch {
            PrimitiveBatch::Shadows(range) => {
                for shadow in &primitives.shadows[range] {
                    if let Some(area) = area_of(&shadow.bounds, &shadow.content_mask) {
                        push(area, shadow_look(shadow, by));
                    }
                }
            }
            PrimitiveBatch::Quads(range) => {
                for quad in &primitives.quads[range] {
                    if let Some(area) = area_of(&quad.bounds, &quad.content_mask) {
                        push(area, quad_look(quad, area == clip, by));
                    }
                }
            }
            PrimitiveBatch::MonochromeSprites { range, .. } => {
                for sprite in &primitives.monochrome_sprites[range] {
                    let MonochromeSprite {
                        order: _,
                        animation: _,
                        tile,
                        bounds,
                        content_mask,
                        color,
                        transformation,
                    } = sprite;
                    let glyph = glyph(2, tile, bounds, content_mask, color, transformation);
                    if let Some((area, look)) = glyph {
                        push(area, look);
                    }
                }
            }
            PrimitiveBatch::SubpixelSprites { range, .. } => {
                for sprite in &primitives.subpixel_sprites[range] {
                    let SubpixelSprite {
                        order: _,
                        pad: _,
                        tile,
                        bounds,
                        content_mask,
                        color,
                        transformation,
                    } = sprite;
                    let glyph = glyph(3, tile, bounds, content_mask, color, transformation);
                    if let Some((area, look)) = glyph {
                        push(area, look);
                    }
                }
            }
            PrimitiveBatch::PolychromeSprites { range, .. } => {
                for sprite in &primitives.polychrome_sprites[range] {
                    let PolychromeSprite {
                        order: _,
                        corner_curve,
                        pad,
                        tile,
                        grayscale,
                        opacity,
                        bounds,
                        content_mask,
                        corner_radii,
                    } = sprite;
                    if let Some(area) = area_of(bounds, content_mask) {
                        let moves = tile.padding == 0 && !is_new(tile);
                        let look = if moves { new(4, bounds) } else { None };
                        push(
                            area,
                            look.map(|look| {
                                look.tile(tile).radii(corner_radii).fields([
                                    opacity.to_bits(),
                                    u32::from(grayscale.as_bool()),
                                    u32::from(*pad),
                                    *corner_curve as u32,
                                ])
                            }),
                        );
                    }
                }
            }
            PrimitiveBatch::Underlines(range) => {
                for underline in &primitives.underlines[range] {
                    if let Some(area) = area_of(&underline.bounds, &underline.content_mask) {
                        push(area, None);
                    }
                }
            }
            PrimitiveBatch::Paths(range) => {
                for path in &primitives.paths[range] {
                    if let Some(area) = area_of(&path.bounds(), path.content_mask()) {
                        push(area, None);
                    }
                }
            }
            // Without a GPU, these are not drawn.
            PrimitiveBatch::Customs(_)
            | PrimitiveBatch::Surfaces(_)
            | PrimitiveBatch::NativeViews(_) => {}
        }
    }
    items
}

fn shadow_look(shadow: &Shadow, by: i32) -> Option<Look> {
    let Shadow {
        order: _,
        blur_radius,
        bounds,
        corner_radii,
        content_mask: _,
        color,
        shape_bounds,
        shape_corner_radii,
        inset,
        corner_curve,
        pad: _,
    } = shadow;
    if !is_exact(bounds) || !is_exact(shape_bounds) {
        return None;
    }
    let mut look = Look::new(0)
        .bounds(bounds, by)
        .bounds(shape_bounds, by)
        .radii(corner_radii)
        .radii(shape_corner_radii)
        .color(color)
        .fields([
            blur_radius.as_f32().to_bits(),
            u32::from(inset.as_bool()),
            *corner_curve as u32,
            0,
        ]);
    if blur_radius.as_f32() != 0.0 {
        look = look.floats(shadow::bends(shadow));
    }
    Some(look)
}

/// The look of a quad. `is_everywhere` says that it covers all pixels.
fn quad_look(quad: &Quad, is_everywhere: bool, by: i32) -> Option<Look> {
    let Quad {
        order: _,
        border_style,
        corner_curve,
        bounds,
        content_mask: _,
        background,
        border_color,
        corner_radii,
        border_widths,
    } = quad;
    let color = background.as_solid()?;
    let has_border = *border_widths != Edges::default();
    let is_plain = !has_border && *corner_radii == Corners::default();
    let look = Look::new(1).color(&color);
    if is_plain && is_everywhere {
        return Some(look);
    }
    if !is_exact(bounds) || has_border && *border_style != BorderStyle::Solid {
        return None;
    }
    let look = look.bounds(bounds, by);
    if is_plain {
        return Some(look);
    }
    let Edges {
        top,
        right,
        bottom,
        left,
    } = border_widths;
    Some(
        look.radii(corner_radii)
            .color(border_color)
            .floats([top, right, bottom, left].map(|width| width.as_f32()))
            .fields([*corner_curve as u32, 0, 0, 0]),
    )
}

/// A hash of four fields at a time, like the keys in the frame damage of GPUI.
struct Look(u64);

impl Look {
    fn new(kind: u64) -> Self {
        Self(0xe703_7ed1_a0b4_28db ^ kind)
    }

    #[inline(always)]
    fn fields(self, [a, b, c, d]: [u32; 4]) -> Self {
        let first = u64::from(a) | u64::from(b) << 32;
        let second = u64::from(c) | u64::from(d) << 32;
        let product = u128::from(first ^ self.0) * u128::from(second ^ 0xa076_1d64_78bd_642f);
        Self(product as u64 ^ (product >> 64) as u64)
    }

    #[inline(always)]
    fn floats(self, floats: [f32; 4]) -> Self {
        self.fields(floats.map(f32::to_bits))
    }

    /// Adds `bounds` after moving them down by `by`.
    #[inline(always)]
    fn bounds(self, bounds: &Bounds<ScaledPixels>, by: i32) -> Self {
        let Bounds { origin, size } = bounds;
        self.floats([
            origin.x.as_f32(),
            origin.y.as_f32() + by as f32,
            size.width.as_f32(),
            size.height.as_f32(),
        ])
    }

    #[inline(always)]
    fn color(self, color: &Hsla) -> Self {
        let Hsla { h, s, l, a } = *color;
        self.floats([h, s, l, a])
    }

    fn radii(self, radii: &Corners<ScaledPixels>) -> Self {
        let Corners {
            top_left,
            top_right,
            bottom_right,
            bottom_left,
        } = radii;
        self.floats([top_left, top_right, bottom_right, bottom_left].map(|r| r.as_f32()))
    }

    /// Adds the place of `tile`, which doesn't change while its pixels stay the same.
    #[inline(always)]
    fn tile(self, tile: &AtlasTile) -> Self {
        let AtlasTile {
            texture_id,
            tile_id,
            padding,
            bounds: Bounds { origin, size },
        } = tile;
        // Each kind of sprite has its own kind of texture.
        let AtlasTextureId { index, kind: _ } = texture_id;
        self.fields([tile_id.0, origin.x.0 as u32, origin.y.0 as u32, *index])
            .fields([size.width.0 as u32, size.height.0 as u32, *padding, 0])
    }
}

/// Finds where `before` and `after` can look different. Everywhere else, both have the same items
/// in the same order. `None` if that takes more than `most` pixels.
fn differences(before: &[Item], after: &[Item], most: i64) -> Option<Vec<DamageRegion>> {
    let mut parts = Parts {
        parts: Vec::new(),
        most,
    };
    let mut places = None;
    let mut next = 0;
    for item in after {
        let place = item.look.and_then(|look| {
            let near = before[next..].iter().take(NEXT);
            let near = near.enumerate().find(|(_, last)| last.look == Some(look));
            near.map(|(skipped, _)| next + skipped).or_else(|| {
                let places = places.get_or_insert_with(|| {
                    let places = before.iter().enumerate();
                    let mut places = places
                        .filter_map(|(place, item)| Some((item.look?, place)))
                        .collect::<Vec<_>>();
                    places.sort_unstable();
                    places
                });
                let place = places.partition_point(|other| *other < (look, next));
                places
                    .get(place)
                    .filter(|other| other.0 == look)
                    .map(|other| other.1)
            })
        });
        let Some(place) = place else {
            parts.add(item.area)?;
            continue;
        };
        for gone in &before[next..place] {
            parts.add(gone.area)?;
        }
        next = place + 1;
        let last = before[place].area;
        if last != item.area {
            let both = last.intersect(item.area);
            for area in [last, item.area] {
                if both.is_empty() {
                    parts.add(area)?;
                } else {
                    for part in around(area, both) {
                        parts.add(part)?;
                    }
                }
            }
        }
    }
    for gone in &before[next..] {
        parts.add(gone.area)?;
    }
    Some(parts.parts)
}

/// Up to [`MOST_PARTS`] parts of a frame that don't overlap.
struct Parts {
    parts: Vec<DamageRegion>,
    /// How many pixels they may have.
    most: i64,
}

impl Parts {
    /// Joins `part` with all others that overlap it or are close to it.
    fn add(&mut self, mut part: DamageRegion) -> Option<()> {
        if part.is_empty() {
            return Some(());
        }
        let join = |one: DamageRegion, other: DamageRegion| DamageRegion {
            left: one.left.min(other.left),
            top: one.top.min(other.top),
            right: one.right.max(other.right),
            bottom: one.bottom.max(other.bottom),
        };
        loop {
            while let Some(at) = self.parts.iter().position(|other| {
                let few = (pixels(part) + pixels(*other)) * 3 / 2 + 256;
                !part.intersect(*other).is_empty() || pixels(join(part, *other)) <= few
            }) {
                part = join(part, self.parts.swap_remove(at));
            }
            if self.parts.len() < MOST_PARTS {
                break;
            }
            let more = |other: DamageRegion| pixels(join(part, other)) - pixels(other);
            let closest = (0..self.parts.len()).min_by_key(|at| more(self.parts[*at]))?;
            part = join(part, self.parts.swap_remove(closest));
        }
        self.parts.push(part);
        (self.parts.iter().copied().map(pixels).sum::<i64>() <= self.most).then_some(())
    }
}

#[cfg(test)]
mod tests;
