use std::{
    borrow::Cow,
    mem,
    os::{fd::AsFd as _, unix::net::UnixStream},
    rc::Rc,
};

use anyhow::Context as _;
use gpui::{Bounds, DevicePixels, Scene, Size, point, size};
use gpui_renderer_cpu::{Canvas, CpuRenderer};
use gpui_renderer_cpu::{DamageRegion, MAX_DAMAGE_REGIONS};
use gpui_util::ResultExt as _;
use raw_window_handle::HasWindowHandle;
use smallvec::SmallVec;
use x11rb::{
    connection::{Connection as _, RequestConnection as _},
    errors::ParseError,
    image::{BitsPerPixel, ColorComponent, Image, ImageOrder, PixelLayout, ScanlinePad},
    protocol::{
        shm,
        xproto::{self, GcontextWrapper, ImageFormat, Setup},
    },
    wrapper::ConnectionExt as _,
    xcb_ffi::XCBConnection,
};

use super::{check_reply, get_reply, handle_connection_error};
use crate::linux::{CpuSurface, Renderer, SharedMemory};

/// Copies frames that were drawn on the processor to an X11 window.
///
/// There is one frame, which is drawn into again and again. The X server copies the parts that
/// changed from memory that it shares with this process, or gets them over the connection.
pub(crate) struct X11CpuSurface {
    window: Target,
    size: Size<DevicePixels>,
    shares_memory: bool,
    frame: Option<Frame>,
    /// Whether the frame has the size of the window.
    frame_fits: bool,
    /// The part of the window whose contents the server lost since the last frame.
    exposed: Bounds<DevicePixels>,
}

struct Target {
    xcb: Rc<XCBConnection>,
    id: xproto::Window,
    depth: u8,
    layout: PixelLayout,
    context: GcontextWrapper<Rc<XCBConnection>>,
}

enum Frame {
    Shared(SharedFrame),
    Private(Vec<u32>),
}

struct SharedFrame {
    memory: SharedMemory,
    segment: shm::SegWrapper<Rc<XCBConnection>>,
    /// The last request to copy from the memory, unless the server has reported its completion.
    /// Events identify a request by the lower half of its sequence number.
    pending_copy: Option<u16>,
}

impl X11CpuSurface {
    pub(super) fn new(
        xcb: &Rc<XCBConnection>,
        window: xproto::Window,
        visual: xproto::Visualid,
    ) -> anyhow::Result<Self> {
        let (depth, visual) = xcb
            .setup()
            .roots
            .iter()
            .flat_map(|screen| &screen.allowed_depths)
            .find_map(|depth| {
                let visual = depth.visuals.iter().find(|it| it.visual_id == visual)?;
                Some((depth.depth, visual))
            })
            .context("the X server doesn't list the window's visual")?;
        let layout = PixelLayout::from_visual_type(*visual)
            .ok()
            .filter(|layout| *layout == canvas_layout() || layout.depth() == depth)
            .with_context(|| format!("can't draw on the processor for {visual:?}"))?;
        let shares_memory = layout == canvas_layout()
            && is_native(xcb.setup(), depth)?
            && can_share_memory(xcb).log_err().unwrap_or(false);
        let context = GcontextWrapper::create_gc(xcb.clone(), window, &Default::default())?;
        Ok(Self {
            window: Target {
                xcb: xcb.clone(),
                id: window,
                depth,
                layout,
                context,
            },
            size: Size::default(),
            shares_memory,
            frame: None,
            frame_fits: false,
            exposed: Bounds::default(),
        })
    }

    /// Makes the next frame restore a part of the window that lost its contents.
    pub(super) fn expose(&mut self, event: &xproto::ExposeEvent) {
        let window = Bounds {
            origin: Default::default(),
            size: self.size,
        };
        let area = Bounds {
            origin: point(i32::from(event.x), i32::from(event.y)),
            size: size(i32::from(event.width), i32::from(event.height)),
        };
        let area = area.map(DevicePixels).intersect(&window);
        self.exposed = self.exposed.join(&area);
    }

    /// Gives the memory back. The next frame allocates it again.
    fn release_memory(&mut self) {
        self.frame = None;
        self.frame_fits = false;
    }

    #[cfg(test)]
    pub(super) fn segment(&self) -> Option<shm::Seg> {
        match self.frame.as_ref()? {
            Frame::Shared(frame) => Some(frame.segment.seg()),
            Frame::Private(_) => None,
        }
    }

    /// Notes that the server has copied from shared memory, so that drawing doesn't have to ask.
    pub(super) fn copy_completed(&mut self, event: shm::CompletionEvent) {
        if let Some(Frame::Shared(frame)) = &mut self.frame {
            frame.pending_copy.take_if(|copy| *copy == event.sequence);
        }
    }

    /// Gives the next frame the size of the window, in the memory of the last one if it can.
    fn fit_frame(&mut self) -> anyhow::Result<()> {
        let pixels = usize::from(self.size.width)
            .checked_mul(self.size.height.into())
            .context("the X11 window is too large to draw")?;
        let reused = match &mut self.frame {
            Some(Frame::Shared(frame)) => frame.resize(&self.window.xcb, pixels)?,
            Some(Frame::Private(_)) | None => false,
        };
        if !reused {
            self.frame = Some(self.new_frame(pixels));
        }
        Ok(())
    }

    fn new_frame(&mut self, pixels: usize) -> Frame {
        if self.shares_memory {
            match SharedFrame::new(&self.window.xcb, pixels) {
                Ok(frame) => return Frame::Shared(frame),
                Err(error) => {
                    log::warn!("Can't share memory with the X server: {error:#}");
                    self.shares_memory = false;
                }
            }
        }
        Frame::Private(vec![0; pixels])
    }
}

impl CpuSurface for X11CpuSurface {
    // Whether a window can be transparent is up to its visual.
    fn configure(&mut self, size: Size<DevicePixels>, _transparent: bool) {
        self.size = size;
        self.frame_fits = false;
        self.exposed = Bounds::default();
    }

    fn draw(&mut self, renderer: &mut CpuRenderer, scene: &Scene) -> anyhow::Result<bool> {
        if !self.frame_fits {
            renderer.forget();
            self.fit_frame()?;
            self.frame_fits = true;
        }
        let frame = self.frame.as_mut().context("the window has no frame")?;
        let pixels = match frame {
            Frame::Shared(frame) => frame.pixels(&self.window.xcb)?,
            Frame::Private(pixels) => pixels,
        };
        let canvas =
            Canvas::new(pixels, self.size.width.into(), self.size.height.into()).with_last_frame();
        let changed = renderer.draw(scene, canvas, 1);
        let parts = parts_to_copy(&changed, mem::take(&mut self.exposed));
        match frame {
            Frame::Shared(frame) => frame.copy_to(&self.window, self.size, &parts)?,
            Frame::Private(pixels) => {
                for &part in &parts {
                    self.window.send(part, rows(pixels, self.size, part))?;
                }
            }
        }
        self.window.xcb.flush().map_err(handle_connection_error)?;
        Ok(true)
    }

    fn is_intact(&self) -> bool {
        self.frame_fits && self.exposed.is_empty()
    }
}

impl Renderer<X11CpuSurface> {
    /// Gives back the memory that shows the window until [`Self::draw_restored`] needs it.
    pub(super) fn release_buffers(&mut self) {
        if let Self::Wgpu(renderer) = self {
            renderer.unconfigure_surface();
        } else if let Some(surface) = self.cpu_surface() {
            surface.release_memory();
        }
    }

    /// Draws a frame, also after [`Self::release_buffers`]. Returns whether it was presented.
    pub(super) fn draw_restored<W: HasWindowHandle>(&mut self, window: &W, scene: &Scene) -> bool {
        if let Self::Wgpu(renderer) = self
            && !renderer.restore_surface(window)
        {
            return false;
        }
        self.draw(scene)
    }
}

impl SharedFrame {
    fn new(xcb: &Rc<XCBConnection>, pixels: usize) -> anyhow::Result<Self> {
        let (memory, descriptor) = SharedMemory::new(pixels)?;
        let segment = xcb.generate_id()?;
        check_reply(
            || "X11 ShmAttachFd failed.",
            shm::attach_fd(&**xcb, segment, descriptor, true),
        )?;
        Ok(Self {
            memory,
            segment: shm::SegWrapper::for_seg(xcb.clone(), segment),
            pending_copy: None,
        })
    }

    /// The pixels to draw. Blocks until the server has copied the ones of the last frame, which
    /// it usually has reported long before.
    fn pixels(&mut self, xcb: &XCBConnection) -> anyhow::Result<&mut [u32]> {
        self.wait_for_copy(xcb)?;
        Ok(self.memory.pixels())
    }

    /// Changes the number of pixels. Returns `false` if that needs new memory.
    fn resize(&mut self, xcb: &XCBConnection, pixels: usize) -> anyhow::Result<bool> {
        self.wait_for_copy(xcb)?;
        Ok(self.memory.resize(pixels))
    }

    fn wait_for_copy(&mut self, xcb: &XCBConnection) -> anyhow::Result<()> {
        if self.pending_copy.is_some() {
            xcb.sync().context("X11 sync failed")?;
            self.pending_copy = None;
        }
        Ok(())
    }

    fn copy_to(
        &mut self,
        window: &Target,
        size: Size<DevicePixels>,
        parts: &[Bounds<DevicePixels>],
    ) -> anyhow::Result<()> {
        for (index, part) in parts.iter().enumerate() {
            // The server copies in order, so completion of the last part stands for all.
            let is_last = index + 1 == parts.len();
            let request = shm::put_image(
                &*window.xcb,
                window.id,
                window.context.gcontext(),
                size.width.0 as u16,
                size.height.0 as u16,
                part.origin.x.0 as u16,
                part.origin.y.0 as u16,
                part.size.width.0 as u16,
                part.size.height.0 as u16,
                part.origin.x.0 as i16,
                part.origin.y.0 as i16,
                window.depth,
                ImageFormat::Z_PIXMAP.into(),
                is_last,
                self.segment.seg(),
                0,
            )
            .map_err(handle_connection_error)?;
            if is_last {
                self.pending_copy = Some(request.sequence_number() as u16);
            }
        }
        Ok(())
    }
}

impl Target {
    /// Sends the pixels of `part` to the server, in as many requests as it takes. Converts them
    /// if the window's visual has other bits for each color than a [`Canvas`].
    fn send(&self, part: Bounds<DevicePixels>, rows: Vec<u8>) -> anyhow::Result<()> {
        image(part.size, self.depth, rows.into())?
            .reencode(canvas_layout(), self.layout, self.xcb.setup())?
            .put(
                &*self.xcb,
                self.id,
                self.context.gcontext(),
                part.origin.x.0 as i16,
                part.origin.y.0 as i16,
            )
            .map_err(handle_connection_error)?;
        Ok(())
    }
}

/// Where a [`Canvas`] has its colors.
fn canvas_layout() -> PixelLayout {
    let [red, green, blue] =
        [16, 8, 0].map(|shift| ColorComponent::new(8, shift).expect("a valid layout"));
    PixelLayout::new(red, green, blue)
}

/// Wraps rows of a [`Canvas`].
fn image(
    size: Size<DevicePixels>,
    depth: u8,
    rows: Cow<'_, [u8]>,
) -> Result<Image<'_>, ParseError> {
    Image::new(
        size.width.0 as u16,
        size.height.0 as u16,
        ScanlinePad::Pad32,
        depth,
        BitsPerPixel::B32,
        cfg_select! {
            target_endian = "little" => ImageOrder::LsbFirst,
            _ => ImageOrder::MsbFirst,
        },
        rows,
    )
}

/// Whether the server lays out pixels as a [`Canvas`] does. Otherwise [`Image::put`] converts
/// them.
fn is_native(setup: &Setup, depth: u8) -> Result<bool, ParseError> {
    let pixel = image(size(1.into(), 1.into()), depth, (&[0; 4]).into())?;
    Ok(matches!(pixel.native(setup)?, Cow::Borrowed(_)))
}

fn can_share_memory(xcb: &XCBConnection) -> anyhow::Result<bool> {
    // Only a Unix socket can pass the descriptor of the memory to the server.
    let socket = UnixStream::from(xcb.as_fd().try_clone_to_owned()?);
    if socket.local_addr().is_err()
        || xcb
            .extension_information(shm::X11_EXTENSION_NAME)?
            .is_none()
    {
        return Ok(false);
    }
    let version = get_reply(|| "X11 ShmQueryVersion failed.", shm::query_version(xcb))?;
    Ok((version.major_version, version.minor_version) >= (1, 2))
}

/// What a window doesn't show of a frame: the regions that changed and the part it lost.
fn parts_to_copy(
    changed: &[DamageRegion],
    exposed: Bounds<DevicePixels>,
) -> SmallVec<[Bounds<DevicePixels>; MAX_DAMAGE_REGIONS]> {
    let mut parts: SmallVec<_> = changed.iter().copied().map(Bounds::from).collect();
    if !exposed.is_empty() && !parts.iter().any(|part| exposed.is_contained_within(part)) {
        parts.push(exposed);
    }
    parts
}

/// The bytes of `part` without the pixels next to it.
fn rows(frame: &[u32], size: Size<DevicePixels>, part: Bounds<DevicePixels>) -> Vec<u8> {
    let columns = usize::from(part.left())..usize::from(part.right());
    let lines = frame
        .chunks_exact(size.width.into())
        .skip(part.top().into())
        .take(part.size.height.into());
    let mut rows = Vec::with_capacity(columns.len() * lines.len() * size_of::<u32>());
    for line in lines {
        rows.extend_from_slice(bytemuck::cast_slice(&line[columns.clone()]));
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linux::GIVES_MEMORY_BACK;
    use gpui::{
        AtlasKey, ContentMask, ImageId, PlatformAtlas as _, PolychromeSprite, Quad,
        RenderImageParams,
    };
    use rand::{Rng as _, SeedableRng as _, rngs::StdRng};
    use x11rb::protocol::{
        Event,
        xproto::{ConfigureWindowAux, ConnectionExt as _, CreateWindowAux, WindowClass},
    };

    fn bounds(x: i32, y: i32, width: i32, height: i32) -> Bounds<DevicePixels> {
        Bounds {
            origin: point(x.into(), y.into()),
            size: size(width.into(), height.into()),
        }
    }

    #[test]
    fn an_exposed_part_is_copied_once() {
        let changed = [DamageRegion {
            left: 10,
            top: 10,
            right: 30,
            bottom: 30,
        }];
        let drawn = bounds(10, 10, 20, 20);
        for (exposed, expected) in [
            (Bounds::default(), &[drawn][..]),
            (bounds(12, 12, 5, 5), &[drawn]),
            (bounds(0, 12, 15, 5), &[drawn, bounds(0, 12, 15, 5)]),
        ] {
            assert_eq!(parts_to_copy(&changed, exposed).as_slice(), expected);
        }
        let exposed = bounds(0, 0, 5, 5);
        assert_eq!(parts_to_copy(&[], exposed).as_slice(), [exposed]);
    }

    #[test]
    fn rows_leave_out_the_pixels_beside_them() {
        let frame = (0..12).collect::<Vec<u32>>();
        let rows = rows(&frame, size(4.into(), 3.into()), bounds(1, 1, 2, 2));
        assert_eq!(
            bytemuck::pod_collect_to_vec::<u8, u32>(&rows),
            [5, 6, 9, 10]
        );
    }

    /// Only run by linux-window-tests.sh on a private Xvfb.
    #[test]
    #[ignore = "requires a private X server"]
    fn isolated_display_shows_frames_from_the_processor() {
        let (xcb, screen) = XCBConnection::connect(None).unwrap();
        let xcb = Rc::new(xcb);
        for depth in [24, 32] {
            for shares_memory in [true, false] {
                let mut window = TestWindow::new(&xcb, screen, depth, shares_memory);
                window.check_contents();
                if shares_memory {
                    window.check_that_drawing_waits();
                }
                xcb.destroy_window(window.surface.window.id).unwrap();
            }
        }
    }

    /// Only run by linux-window-tests.sh on a private Xvfb.
    #[test]
    #[ignore = "requires a private X server"]
    fn isolated_display_shows_all_sizes_from_the_same_memory() {
        let (xcb, screen) = XCBConnection::connect(None).unwrap();
        let xcb = Rc::new(xcb);
        let mut windows = [24, 32].map(|depth| TestWindow::new(&xcb, screen, depth, true));
        // The server keeps no contents of covered windows.
        let beside = ConfigureWindowAux::new().x(500);
        xcb.configure_window(windows[1].surface.window.id, &beside)
            .unwrap();
        for window in &mut windows {
            window.resize(200, 150);
        }
        let segments = windows
            .each_mut()
            .map(|window| window.shared_frame().segment.seg());
        let mut random = StdRng::seed_from_u64(1);
        for _ in 0..200 {
            let window = &mut windows[random.random_range(0..2)];
            window.resize(random.random_range(16..220), random.random_range(16..200));
        }
        for (window, segment) in windows.iter_mut().zip(segments) {
            if GIVES_MEMORY_BACK {
                assert_eq!(window.shared_frame().segment.seg(), segment);
            }
            // Doesn't fit.
            window.resize(400, 200);
            assert_ne!(window.shared_frame().segment.seg(), segment);
            window.surface.shares_memory = false;
            window.resize(400, 300);
            window.resize(30, 20);
            xcb.destroy_window(window.surface.window.id).unwrap();
        }
    }

    /// Only run by linux-window-tests.sh on a private Xvfb.
    #[test]
    #[ignore = "requires a private X server"]
    fn isolated_display_moves_the_pixels_of_a_scrolled_list() {
        const SIDE: i32 = 400;
        let (xcb, screen) = XCBConnection::connect(None).unwrap();
        let xcb = Rc::new(xcb);
        for shares_memory in [true, false] {
            let mut window = TestWindow::new(&xcb, screen, 24, shares_memory);
            window
                .surface
                .configure(bounds(0, 0, SIDE, SIDE).size, false);
            xcb.configure_window(
                window.surface.window.id,
                &ConfigureWindowAux::new().width(400).height(400),
            )
            .unwrap();
            let key = AtlasKey::Image(RenderImageParams {
                image_id: ImageId(1),
                frame_index: 0,
            });
            let texels = [[0u8, 0, 0, 255], [0, 0, 255, 255]].concat().repeat(8);
            let mut fresh = CpuRenderer::default();
            let [tile, same_tile] = [&window.renderer, &fresh].map(|renderer| {
                let mut picture = || Ok(Some((bounds(0, 0, 4, 4).size, texels.clone().into())));
                let atlas = renderer.sprite_atlas();
                atlas
                    .get_or_insert_with(key.clone(), &mut picture)
                    .unwrap()
                    .unwrap()
            });
            assert_eq!(tile, same_tile);
            let list = |top: i32| {
                let place = |area: Bounds<DevicePixels>| area.map(|side| (side.0 as f32).into());
                let everything = place(bounds(0, 0, SIDE, SIDE));
                let content_mask = ContentMask { bounds: everything };
                let mut scene = Scene::default();
                scene.insert_primitive(Quad {
                    bounds: everything,
                    content_mask,
                    background: gpui::white().into(),
                    ..Default::default()
                });
                for row in 0..40 {
                    let inside = (1..20).map(|column| column * 20 + (row * row + column * 3) % 13);
                    for x in inside.chain([0, SIDE - 4]) {
                        scene.insert_primitive(PolychromeSprite {
                            order: 0,
                            corner_curve: Default::default(),
                            pad: 0,
                            tile,
                            grayscale: false.into(),
                            opacity: 1.0,
                            bounds: place(bounds(x, top + row * 16, 4, 4)),
                            content_mask,
                            corner_radii: Default::default(),
                        });
                    }
                }
                scene.finish();
                scene
            };
            let mark = 0xff12_3456;
            let at = |y: i32| (y * SIDE + SIDE / 2) as usize;
            let mut marked = 200;
            for (frame, step) in [0, -5, 3, -30, 16, -1].into_iter().enumerate() {
                if frame == 1 {
                    // Drawing this pixel again would erase the mark.
                    window.pixels()[at(marked)] = mark;
                }
                if frame == 3 {
                    // The server clears a part that the window has to restore while it scrolls.
                    let id = window.surface.window.id;
                    xcb.clear_area(false, id, 50, 60, 200, 300).unwrap();
                    window.surface.expose(&xproto::ExposeEvent {
                        response_type: xproto::EXPOSE_EVENT,
                        sequence: 0,
                        window: id,
                        x: 50,
                        y: 60,
                        width: 200,
                        height: 300,
                        count: 0,
                    });
                }
                marked += step;
                let top = marked - 240;
                assert!(
                    window
                        .surface
                        .draw(&mut window.renderer, &list(top))
                        .unwrap()
                );
                let mut expected = vec![0; (SIDE * SIDE) as usize];
                fresh.forget();
                let canvas = Canvas::new(&mut expected, SIDE as usize, SIDE as usize);
                fresh.draw(&list(top), canvas, 1);
                if frame > 0 {
                    expected[at(marked)] = mark;
                }
                assert!(
                    window
                        .shown()
                        .iter()
                        .map(|pixel| pixel | 0xff00_0000)
                        .eq(expected),
                    "frame {frame}"
                );
            }
            xcb.destroy_window(window.surface.window.id).unwrap();
        }
    }

    struct TestWindow {
        surface: X11CpuSurface,
        renderer: CpuRenderer,
    }

    impl TestWindow {
        fn new(xcb: &Rc<XCBConnection>, screen: usize, depth: u8, shares_memory: bool) -> Self {
            let screen = &xcb.setup().roots[screen];
            let visuals = screen.allowed_depths.iter().find(|it| it.depth == depth);
            let visual = visuals.unwrap().visuals[0].visual_id;
            let colormap = xcb.generate_id().unwrap();
            xcb.create_colormap(xproto::ColormapAlloc::NONE, colormap, screen.root, visual)
                .unwrap();
            let window = xcb.generate_id().unwrap();
            let class = WindowClass::INPUT_OUTPUT;
            let attributes = CreateWindowAux::new()
                .background_pixel(0)
                .border_pixel(0)
                .colormap(colormap)
                .override_redirect(1);
            let (width, height) = (64, 48);
            xcb.create_window(
                depth,
                window,
                screen.root,
                0,
                0,
                width,
                height,
                0,
                class,
                visual,
                &attributes,
            )
            .unwrap();
            xcb.map_window(window).unwrap();
            let mut surface = X11CpuSurface::new(xcb, window, visual).unwrap();
            assert!(surface.shares_memory, "Xvfb can map memory of its clients");
            surface.shares_memory = shares_memory;
            surface.configure(bounds(0, 0, width.into(), height.into()).size, false);
            Self {
                surface,
                renderer: CpuRenderer::default(),
            }
        }

        fn check_contents(&mut self) {
            self.draw(bounds(5, 5, 10, 10));
            self.compare(bounds(5, 5, 10, 10));
            let square = bounds(30, 20, 10, 10);
            self.draw(square);
            self.compare(square);

            let Target { xcb, id, .. } = &self.surface.window;
            xcb.clear_area(false, *id, 25, 15, 20, 20).unwrap();
            self.surface.expose(&xproto::ExposeEvent {
                x: 25,
                y: 15,
                width: 20,
                height: 20,
                ..Default::default()
            });
            assert!(!self.surface.is_intact());
            self.draw(square);
            assert!(self.surface.is_intact());
            self.compare(square);

            self.surface.release_memory();
            assert!(self.surface.frame.is_none());
            assert!(!self.surface.is_intact());
            self.draw(square);
            self.compare(square);

            self.resize(80, 60);
        }

        fn resize(&mut self, width: u16, height: u16) {
            let Target { xcb, id, .. } = &self.surface.window;
            let size = ConfigureWindowAux::new()
                .width(u32::from(width))
                .height(u32::from(height));
            xcb.configure_window(*id, &size).unwrap();
            let window = bounds(0, 0, width.into(), height.into());
            self.surface.configure(window.size, false);
            let square = bounds(i32::from(width) / 2, i32::from(height) / 2, 8, 6);
            self.draw(square);
            self.compare(square);
        }

        fn check_that_drawing_waits(&mut self) {
            self.draw(bounds(5, 5, 10, 10));
            self.surface.window.xcb.sync().unwrap();
            let completions = self.completions();
            let (last, earlier) = completions.split_last().unwrap();
            for completion in earlier {
                self.surface.copy_completed(*completion);
                assert!(self.shared_frame().pending_copy.is_some());
            }
            self.surface.copy_completed(*last);
            assert!(self.shared_frame().pending_copy.is_none());

            self.check_waiting(bounds(30, 20, 10, 10), |frame, xcb| {
                frame.pixels(xcb).unwrap();
            });
            self.check_waiting(bounds(5, 5, 10, 10), |frame, xcb| {
                let pixels = frame.memory.pixels().len();
                assert!(frame.resize(xcb, pixels).unwrap());
            });
        }

        /// Changes a part of the window and checks that `wait` returns after the server copied it.
        fn check_waiting(
            &mut self,
            square: Bounds<DevicePixels>,
            wait: impl FnOnce(&mut SharedFrame, &XCBConnection),
        ) {
            // The server doesn't look at other requests until the end of the grab.
            let (other, _) = XCBConnection::connect(None).unwrap();
            other.grab_server().unwrap().check().unwrap();
            self.draw(square);
            let (send, waiting) = std::sync::mpsc::channel();
            let ungrab = std::thread::spawn(move || {
                waiting.recv().unwrap();
                other.ungrab_server().unwrap().check().unwrap();
            });
            send.send(()).unwrap();
            let xcb = self.surface.window.xcb.clone();
            wait(self.shared_frame(), &xcb);
            assert_eq!(self.completions().len(), 1, "the memory was still in use");
            assert!(self.shared_frame().pending_copy.is_none());
            ungrab.join().unwrap();
        }

        fn shared_frame(&mut self) -> &mut SharedFrame {
            match self.surface.frame.as_mut().unwrap() {
                Frame::Shared(frame) => frame,
                Frame::Private(_) => panic!("the server can't map the frame"),
            }
        }

        /// The events that already arrived.
        fn completions(&self) -> Vec<shm::CompletionEvent> {
            std::iter::from_fn(|| self.surface.window.xcb.poll_for_event().unwrap())
                .filter_map(|event| match event {
                    Event::ShmCompletion(event) => Some(event),
                    _ => None,
                })
                .collect()
        }

        /// Draws a red square on white.
        fn draw(&mut self, square: Bounds<DevicePixels>) {
            let window = Bounds {
                origin: Default::default(),
                size: self.surface.size,
            };
            let mut scene = Scene::default();
            for (bounds, color) in [(window, gpui::white()), (square, gpui::red())] {
                let bounds = bounds.map(|side| (side.0 as f32).into());
                scene.insert_primitive(Quad {
                    bounds,
                    content_mask: ContentMask { bounds },
                    background: color.into(),
                    ..Default::default()
                });
            }
            scene.finish();
            assert!(self.surface.draw(&mut self.renderer, &scene).unwrap());
        }

        fn pixels(&mut self) -> &mut [u32] {
            let xcb = self.surface.window.xcb.clone();
            match self.surface.frame.as_mut().unwrap() {
                Frame::Shared(frame) => frame.pixels(&xcb).unwrap(),
                Frame::Private(pixels) => pixels,
            }
        }

        /// What the server shows.
        fn shown(&self) -> Vec<u32> {
            let Target { xcb, id, .. } = &self.surface.window;
            let (width, height) = (self.surface.size.width.0, self.surface.size.height.0);
            let format = ImageFormat::Z_PIXMAP;
            let image = xcb
                .get_image(format, *id, 0, 0, width as u16, height as u16, !0)
                .unwrap()
                .reply()
                .unwrap();
            bytemuck::pod_collect_to_vec::<u8, u32>(&image.data)
        }

        fn compare(&self, square: Bounds<DevicePixels>) {
            let depth = self.surface.window.depth;
            let width = self.surface.size.width.0;
            let used_bits = u32::MAX >> (32 - depth);
            for (index, pixel) in self.shown().into_iter().enumerate() {
                let position = point(index as i32 % width, index as i32 / width);
                let expected = if square.contains(&position.map(DevicePixels)) {
                    0xffff_0000
                } else {
                    0xffff_ffff
                };
                assert_eq!(
                    pixel & used_bits,
                    expected & used_bits,
                    "{position:?} with depth {depth}, shared memory: {}",
                    self.surface.shares_memory
                );
            }
        }
    }
}
