//! Finds out that most of a changed region only moved up or down, so that its pixels can be moved
//! instead of drawn again.

use gpui::{
    AtlasChanges, AtlasTile, BorderStyle, Bounds, ContentMask, Corners, Edges, Hsla,
    MonochromeSprite, PaintedFrame, PaintedPath, PolychromeSprite, PrimitiveBatch, Quad,
    ScaledPixels, Scene, Shadow, SubpixelSprite, TileId, TransformationMatrix, Underline,
};

use crate::{DamageRegion, frame::around, glyph::transformed_bounds, renderer::covered, shadow};

/// With fewer pixels to draw, looking for a scroll takes longer than it can save.
const LARGE: i64 = 1 << 17;

/// How many sprites tell whether something scrolls, and how many of them are searched for in the
/// last frame before giving up.
const SAMPLES: usize = 24;
const SEARCHES: usize = 3;

/// How many parts are drawn again at most.
const MOST_PARTS: usize = 12;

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

macro_rules! primitives {
    ($frame:expr) => {
        Primitives {
            shadows: &$frame.shadows,
            quads: &$frame.quads,
            paths: &$frame.paths,
            underlines: &$frame.underlines,
            monochrome_sprites: &$frame.monochrome_sprites,
            subpixel_sprites: &$frame.subpixel_sprites,
            polychrome_sprites: &$frame.polychrome_sprites,
        }
    };
}

/// Looks for the largest part of `regions` that shows what `last` had in other rows.
pub(crate) fn find(
    last: &PaintedFrame,
    scene: &Scene,
    changes: &AtlasChanges,
    regions: &[DamageRegion],
) -> Option<Scroll> {
    let region = *regions.iter().max_by_key(|region| pixels(**region))?;
    if pixels(region) < LARGE
        || matches!(changes, AtlasChanges::Everything)
        || has_wallpaper(scene, region)
    {
        return None;
    }
    let (before, after) = (primitives!(last), primitives!(scene));
    let by = motion(&before, &after, region)?;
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
        for (index, last) in before.iter().enumerate() {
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
    let mut items = Vec::new();
    let mut push = |area: DamageRegion, look: Option<Look>| {
        let look = look.map(|look| look.0);
        let area = moved(area, by);
        items.push(Item { look, area });
    };
    let area_of = |bounds: &_, mask: &_| {
        let area = covered(bounds, mask, clip);
        (!area.is_empty()).then_some(area)
    };
    let new = |kind, bounds: &Bounds<ScaledPixels>| {
        is_exact(bounds).then(|| Look::new(kind).bounds(bounds, by))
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
                    let bounds = transformed_bounds(&sprite.transformation, sprite.bounds);
                    if let Some(area) = area_of(&bounds, &sprite.content_mask) {
                        let moves = sprite.transformation == TransformationMatrix::unit()
                            && !is_new(&sprite.tile);
                        let look = if moves { new(2, &bounds) } else { None };
                        push(
                            area,
                            look.map(|look| look.tile(&sprite.tile).color(&sprite.color)),
                        );
                    }
                }
            }
            PrimitiveBatch::SubpixelSprites { range, .. } => {
                for sprite in &primitives.subpixel_sprites[range] {
                    let bounds = transformed_bounds(&sprite.transformation, sprite.bounds);
                    if let Some(area) = area_of(&bounds, &sprite.content_mask) {
                        let moves = sprite.transformation == TransformationMatrix::unit()
                            && !is_new(&sprite.tile);
                        let look = if moves { new(3, &bounds) } else { None };
                        push(
                            area,
                            look.map(|look| look.tile(&sprite.tile).color(&sprite.color)),
                        );
                    }
                }
            }
            PrimitiveBatch::PolychromeSprites { range, .. } => {
                for sprite in &primitives.polychrome_sprites[range] {
                    if let Some(area) = area_of(&sprite.bounds, &sprite.content_mask) {
                        let moves = sprite.tile.padding == 0 && !is_new(&sprite.tile);
                        let look = if moves { new(4, &sprite.bounds) } else { None };
                        push(
                            area,
                            look.map(|look| {
                                look.tile(&sprite.tile).radii(&sprite.corner_radii).fields([
                                    sprite.opacity.to_bits(),
                                    u32::from(sprite.grayscale.as_bool()),
                                    u32::from(sprite.pad),
                                    crate::corner::curve!(sprite) as u32,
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
            _ => {}
        }
    }
    items
}

fn shadow_look(shadow: &Shadow, by: i32) -> Option<Look> {
    if !is_exact(&shadow.bounds) || !is_exact(&shadow.shape_bounds) {
        return None;
    }
    let mut look = Look::new(0)
        .bounds(&shadow.bounds, by)
        .bounds(&shadow.shape_bounds, by)
        .radii(&shadow.corner_radii)
        .radii(&shadow.shape_corner_radii)
        .color(&shadow.color)
        .fields([
            shadow.blur_radius.as_f32().to_bits(),
            u32::from(shadow.inset.as_bool()),
            crate::corner::curve!(shadow) as u32,
            0,
        ]);
    if shadow.blur_radius.as_f32() != 0.0 {
        let [a, b, c, d] = shadow::bends(shadow);
        look = look.fields([a[0], a[1], b[0], b[1]]);
        look = look.fields([c[0], c[1], d[0], d[1]]);
    }
    Some(look)
}

/// The look of a quad. `is_everywhere` says that it covers all pixels.
fn quad_look(quad: &Quad, is_everywhere: bool, by: i32) -> Option<Look> {
    let color = quad.background.as_solid()?;
    let has_border = quad.border_widths != Edges::default();
    let is_plain = !has_border && quad.corner_radii == Corners::default();
    let look = Look::new(1).color(&color);
    if is_plain && is_everywhere {
        return Some(look);
    }
    if !is_exact(&quad.bounds) || has_border && quad.border_style != BorderStyle::Solid {
        return None;
    }
    let look = look.bounds(&quad.bounds, by);
    if is_plain {
        return Some(look);
    }
    let widths = &quad.border_widths;
    Some(
        look.radii(&quad.corner_radii)
            .color(&quad.border_color)
            .floats([widths.top, widths.right, widths.bottom, widths.left].map(|w| w.as_f32()))
            .fields([crate::corner::curve!(quad) as u32, 0, 0, 0]),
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
        self.floats([color.h, color.s, color.l, color.a])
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
        let Bounds { origin, size } = tile.bounds;
        self.fields([
            tile.tile_id.0,
            origin.x.0 as u32,
            origin.y.0 as u32,
            tile.texture_id.index,
        ])
        .fields([size.width.0 as u32, size.height.0 as u32, tile.padding, 0])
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
        let is_next = item.look.is_some() && before.get(next).is_some_and(|b| b.look == item.look);
        let place = if is_next {
            Some(next)
        } else {
            item.look.and_then(|look| {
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
        };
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

#[cfg(all(test, gpui_corner_curve))]
mod tests;
