use super::{
    GlyphIndexOrder, GlyphPositionOrder, LineLayout, ShapedGlyph, ShapedGlyphs, ShapedRun,
    WrapBoundary, WrapPlan, WritingDirection, direction_in_paint_order,
};
use crate::{FontId, Pixels};
use smallvec::SmallVec;
use std::ops::Range;

/// Neighboring glyphs with one font and one writing direction, each a cluster of its own.
#[derive(Clone, Copy)]
struct Span<'a> {
    /// In paint order.
    glyphs: &'a [ShapedGlyph],
    font_id: FontId,
    direction: WritingDirection,
    /// Where the last glyph ends.
    right: Pixels,
    /// How many glyphs of the line come before these in the text.
    text_start: usize,
}

impl<'a> Span<'a> {
    fn text_end(&self) -> usize {
        self.text_start + self.glyphs.len()
    }

    fn first_index(&self) -> usize {
        self.glyph_in_text(0).index
    }

    fn last_index(&self) -> usize {
        self.glyph_in_text(self.glyphs.len() - 1).index
    }

    /// The place in paint order of the glyph at `offset` in the order of the text, or the reverse.
    fn flip(&self, offset: usize) -> usize {
        match self.direction {
            WritingDirection::LeftToRight => offset,
            WritingDirection::RightToLeft => self.glyphs.len() - 1 - offset,
        }
    }

    fn glyph_in_text(&self, offset: usize) -> &'a ShapedGlyph {
        &self.glyphs[self.flip(offset)]
    }

    fn advance_in_text(&self, offset: usize) -> Pixels {
        let ix = self.flip(offset);
        let right = self.glyphs.get(ix + 1).map(|next| next.position.x);
        right.unwrap_or(self.right) - self.glyphs[ix].position.x
    }

    /// The part of the span within a range of the line's glyphs in the order of the text.
    fn part(&self, range: &Range<usize>) -> Self {
        let start = range.start.max(self.text_start);
        let end = range.end.min(self.text_end());
        let (first, last) = (start - self.text_start, end - self.text_start);
        let glyphs = match self.direction {
            WritingDirection::LeftToRight => first..last,
            WritingDirection::RightToLeft => self.glyphs.len() - last..self.glyphs.len() - first,
        };
        let next = self.glyphs.get(glyphs.end);
        Self {
            glyphs: &self.glyphs[glyphs],
            right: next.map_or(self.right, |next| next.position.x),
            text_start: start,
            ..*self
        }
    }
}

/// A line with parts in both directions whose glyphs are clusters of their own, which is what
/// letters without separate marks are shaped to.
pub(super) struct MixedLine<'a> {
    layout: &'a LineLayout,
    /// In paint order.
    spans: SmallVec<[Span<'a>; 4]>,
    /// Places in `spans`, in the order of the text.
    text_order: SmallVec<[usize; 4]>,
}

impl<'a> MixedLine<'a> {
    /// Returns `None` if several glyphs share a cluster.
    pub(super) fn new(layout: &'a LineLayout) -> Option<Self> {
        let mut spans: SmallVec<[Span<'a>; 4]> = SmallVec::new();
        let mut paint_ix = 0;
        let mut previous = None;
        for (run_ix, run) in layout.runs.iter().enumerate() {
            let glyphs = &run.glyphs[..];
            let next_run = || {
                let mut rest = layout.runs[run_ix + 1..].iter();
                rest.find_map(|run| run.glyphs.first())
            };
            let mut start = 0;
            let mut span_direction = None;
            for (ix, glyph) in glyphs.iter().enumerate() {
                let next = match glyphs.get(ix + 1) {
                    Some(next) => Some(next.index),
                    None => next_run().map(|next| next.index),
                };
                if next == Some(glyph.index) {
                    return None;
                }
                let direction =
                    direction_in_paint_order(run.glyphs.order, paint_ix, glyph.index, |ix| {
                        if ix < paint_ix { previous } else { next }
                    });
                let continues = previous.is_some_and(|previous| {
                    span_direction == Some(direction)
                        && (previous < glyph.index) == (direction == WritingDirection::LeftToRight)
                });
                if !continues {
                    if let Some(direction) = span_direction.replace(direction) {
                        spans.push(Span {
                            glyphs: &glyphs[start..ix],
                            font_id: run.font_id,
                            direction,
                            right: glyph.position.x,
                            text_start: 0,
                        });
                    }
                    start = ix;
                }
                previous = Some(glyph.index);
                paint_ix += 1;
            }
            if let Some(direction) = span_direction {
                spans.push(Span {
                    glyphs: &glyphs[start..],
                    font_id: run.font_id,
                    direction,
                    right: next_run().map_or(layout.width, |next| next.position.x),
                    text_start: 0,
                });
            }
        }

        let mut text_order: SmallVec<[usize; 4]> = (0..spans.len()).collect();
        text_order.sort_unstable_by_key(|&ix| spans[ix].first_index());
        let mut count = 0;
        let mut last_index = None;
        for &ix in &text_order {
            let span = &mut spans[ix];
            if last_index.is_some_and(|last| last >= span.first_index()) {
                return None;
            }
            last_index = Some(span.last_index());
            span.text_start = count;
            count += span.glyphs.len();
        }
        Some(Self {
            layout,
            spans,
            text_order,
        })
    }

    pub(super) fn glyph_count(&self) -> usize {
        self.spans.iter().map(|span| span.glyphs.len()).sum()
    }

    /// The byte index of each glyph in the order of the text.
    pub(super) fn text_indices(&self) -> impl Iterator<Item = usize> {
        self.spans_in_text()
            .flat_map(|span| (0..span.glyphs.len()).map(|ix| span.glyph_in_text(ix).index))
    }

    fn spans_in_text(&self) -> impl Iterator<Item = &Span<'a>> {
        self.text_order.iter().map(|&ix| &self.spans[ix])
    }

    /// Where the rows after the first start, counted in glyphs in the order of the text.
    pub(super) fn row_starts(
        &self,
        plan: &WrapPlan,
        width: Pixels,
        max_lines: Option<usize>,
    ) -> SmallVec<[usize; 8]> {
        let advances = self
            .spans_in_text()
            .flat_map(|span| (0..span.glyphs.len()).map(|ix| span.advance_in_text(ix)));
        plan.row_starts(advances, width, max_lines)
    }

    /// The same line as [`LineLayout::in_rows`] makes.
    pub(super) fn in_rows(
        &self,
        text: &str,
        row_starts: &[usize],
    ) -> (LineLayout, SmallVec<[WrapBoundary; 1]>) {
        let from_the_right = self.layout.starts_from_the_right();
        let count = self.glyph_count();
        let mut line = RowPainter {
            runs: Vec::with_capacity(self.spans.len() + row_starts.len()),
            width: Pixels::ZERO,
            starts_row: true,
        };
        let mut boundaries = SmallVec::new();
        let mut row: SmallVec<[usize; 8]> = SmallVec::new();
        let mut first_span = 0;
        let ends = row_starts.iter().copied().chain([count]);
        let mut start = 0;
        for (row_ix, end) in ends.enumerate() {
            if row_ix > 0 {
                boundaries.push(WrapBoundary {
                    run_ix: line.runs.len(),
                    glyph_ix: 0,
                });
            }
            line.starts_row = true;

            // The spans of the row, in the order of the text.
            while self.spans[self.text_order[first_span]].text_end() <= start {
                first_span += 1;
            }
            row.clear();
            row.extend(
                self.text_order[first_span..]
                    .iter()
                    .copied()
                    .take_while(|&ix| self.spans[ix].text_start < end),
            );

            // Spaces at the end of a row follow the paragraph.
            let mut trailing: SmallVec<[Span<'a>; 4]> = SmallVec::new();
            let mut text_end = end;
            if row_ix < row_starts.len() {
                'trailing: for &ix in row.iter().rev() {
                    let span = &self.spans[ix];
                    for at in (start.max(span.text_start)..text_end).rev() {
                        let index = span.glyph_in_text(at - span.text_start).index;
                        if text.as_bytes().get(index) != Some(&b' ') {
                            break 'trailing;
                        }
                        text_end = at;
                        trailing.push(Span {
                            direction: if from_the_right {
                                WritingDirection::RightToLeft
                            } else {
                                WritingDirection::LeftToRight
                            },
                            ..span.part(&(at..at + 1))
                        });
                    }
                }
            }
            if from_the_right {
                for space in &trailing {
                    line.paint(space);
                }
            }
            row.sort_unstable();
            for &ix in &row {
                let span = &self.spans[ix];
                if span.text_start < text_end {
                    line.paint(&span.part(&(start..text_end)));
                }
            }
            if !from_the_right {
                for space in trailing.iter().rev() {
                    line.paint(space);
                }
            }
            start = end;
        }

        let RowPainter {
            mut runs, width, ..
        } = line;
        for run in &mut runs {
            run.glyphs.find_space(text);
        }
        let layout = LineLayout {
            font_size: self.layout.font_size,
            width,
            ascent: self.layout.ascent,
            descent: self.layout.descent,
            runs,
            len: self.layout.len,
        };
        (layout, boundaries)
    }
}

struct RowPainter {
    runs: Vec<ShapedRun>,
    width: Pixels,
    starts_row: bool,
}

impl RowPainter {
    fn paint(&mut self, span: &Span) {
        let order = match span.direction {
            WritingDirection::LeftToRight => GlyphIndexOrder::Ascending,
            WritingDirection::RightToLeft => GlyphIndexOrder::Descending,
        };
        let continues = !std::mem::take(&mut self.starts_row)
            && self.runs.last().is_some_and(|last| {
                last.font_id == span.font_id
                    && last.glyphs.order == order
                    && last.glyphs.last().is_some_and(|glyph| {
                        GlyphIndexOrder::between(glyph.index, span.glyphs[0].index) == order
                    })
            });
        if !continues {
            let mut glyphs = ShapedGlyphs::with_capacity(span.glyphs.len());
            glyphs.order = order;
            self.runs.push(ShapedRun {
                font_id: span.font_id,
                glyphs,
            });
        }
        let Some(run) = self.runs.last_mut() else {
            return;
        };
        let glyphs = &mut run.glyphs;
        let mut last_x = glyphs.last().map_or(f32::NEG_INFINITY, |last| last.position.x.0);
        let mut is_ordered = true;
        let rights = span.glyphs[1..].iter().map(|next| next.position.x);
        glyphs.glyphs.extend(span.glyphs.iter().zip(rights.chain([span.right])).map(
            |(glyph, right)| {
                let left = glyph.position.x;
                let mut glyph = glyph.clone();
                glyph.position.x -= left;
                glyph.position.x += self.width;
                let x = glyph.position.x.0;
                is_ordered &= x.is_finite() && last_x <= x;
                last_x = x;
                self.width += right - left;
                glyph
            },
        ));
        if !is_ordered {
            glyphs.position_order = GlyphPositionOrder::Unordered;
        }
    }
}
