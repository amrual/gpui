/*
 * Copyright 2022 - 2025 Zed Industries, Inc.
 * License: Apache-2.0
 * See LICENSE-APACHE for complete license terms
 *
 * Adapted from the x11 submodule of the arboard project https://github.com/1Password/arboard
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 *
 * Copyright 2022 The Arboard contributors
 *
 * The project to which this file belongs is licensed under either of
 * the Apache 2.0 or the MIT license at the licensee's choice. The terms
 * and conditions of the chosen license apply to this file.
 */

// More info about using the clipboard on X11:
// https://tronche.com/gui/x/icccm/sec-2.html#s-2.6
// https://freedesktop.org/wiki/ClipboardManager/

use std::{
    cell::RefCell,
    collections::hash_map::Entry,
    os::fd::{AsRawFd, RawFd},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
    thread::JoinHandle,
    thread_local,
    time::{Duration, Instant},
};

use parking_lot::{Condvar, Mutex, RwLock};
use x11rb::{
    COPY_DEPTH_FROM_PARENT, COPY_FROM_PARENT, NONE,
    connection::{Connection, RequestConnection},
    errors::{ConnectionError, ReplyError},
    protocol::{
        Event, xfixes,
        xproto::{
            Atom, AtomEnum, ChangeWindowAttributesAux, ConnectionExt as _, CreateWindowAux,
            EventMask, GetPropertyReply, PropMode, Property, PropertyNotifyEvent,
            SELECTION_NOTIFY_EVENT, SelectionNotifyEvent, SelectionRequestEvent, Time, Timestamp,
            Window, WindowClass,
        },
    },
    rust_connection::RustConnection,
    wrapper::ConnectionExt as _,
};

use crate::linux::platform::{clipboard_files, clipboard_image, is_utf8_plain_text};
use gpui::{ClipboardImagePreferences, ClipboardItem, ClipboardKind, Image, ImageFormat};
use gpui_util::collections::{FxHashMap, FxHashSet};

type Result<T, E = Error> = std::result::Result<T, E>;

const INCR_RESERVE_HINT_MAX: usize = 16 * 1024 * 1024;

fn incr_reserve_hint(reply: &GetPropertyReply) -> usize {
    if reply.format != 32 {
        return 0;
    }
    reply
        .value32()
        .and_then(|mut values| values.next())
        .map(|value| (value as usize).min(INCR_RESERVE_HINT_MAX))
        .unwrap_or(0)
}

x11rb::atom_manager! {
    pub Atoms: AtomCookies {
        CLIPBOARD,
        PRIMARY,
        SECONDARY,

        CLIPBOARD_MANAGER,
        SAVE_TARGETS,
        TARGETS,
        TIMESTAMP,
        MULTIPLE,
        ATOM,
        INCR,

        UTF8_STRING,
        UTF8_MIME_0: b"text/plain;charset=utf-8",
        UTF8_MIME_1: b"text/plain;charset=UTF-8",
        // Text in ISO Latin-1 encoding
        // See: https://tronche.com/gui/x/icccm/sec-2.html#s-2.6.2
        STRING,
        // Text in unknown encoding
        // See: https://tronche.com/gui/x/icccm/sec-2.html#s-2.6.2
        TEXT,
        TEXT_MIME_UNKNOWN: b"text/plain",

        // HTML: b"text/html",
        URI_LIST: b"text/uri-list",

        // This is just some random name for the property on our window, into which
        // the clipboard owner writes the data we requested.
        ARBOARD_CLIPBOARD,
    }
}

thread_local! {
    static ATOM_NAME_CACHE: RefCell<FxHashMap<Atom, &'static str>> = Default::default();
}

// Some clipboard items, like images, may take a very long time to produce a
// `SelectionNotify`. Multiple seconds long.
const LONG_TIMEOUT_DUR: Duration = Duration::from_millis(4000);
/// How long one paste can take, however steadily the data arrives. The caller waits for it.
const TRANSFER_TIME_LIMIT: Duration = Duration::from_secs(30);
/// The most bytes that a pasted item can have. A longer one is refused, not cut.
const CLIPBOARD_MAX_BYTES: usize = 256 * 1024 * 1024;
const MAX_UNKNOWN_TARGET_NAMES: usize = 256;
const MAX_INCR_TRANSFERS: usize = 32;
const CHANGE_PROPERTY_HEADER_BYTES: usize = 24;

#[derive(Debug, PartialEq, Eq)]
enum ManagerHandoverState {
    Idle,
    InProgress,
    Finished,
}

struct XContext {
    conn: RustConnection,
    win_id: u32,
    /// The owner of the selection that was asked last.
    owner: AtomicU32,
    /// When a paste that reads through this connection is given up.
    paste_ends: Instant,
    paste_max_bytes: usize,
}

struct Inner {
    /// The X display every clipboard connection uses.
    display: String,
    /// The context for the thread which serves clipboard read
    /// requests coming to us.
    server: XContext,
    atoms: Atoms,

    clipboard: Selection,
    primary: Selection,

    handover_state: Mutex<ManagerHandoverState>,
    handover_cv: Condvar,

    serve_stopped: AtomicBool,
}

mod copied_files;

impl XContext {
    fn new(display: &str) -> Result<Self> {
        // create a new connection to an X11 server
        let (conn, screen_num): (RustConnection, _) = RustConnection::connect(Some(display))
            .map_err(|_| {
                Error::unknown("X11 server connection timed out because it was unreachable")
            })?;
        let screen = conn
            .setup()
            .roots
            .get(screen_num)
            .ok_or(Error::unknown("no screen found"))?;
        let win_id = conn.generate_id().map_err(into_unknown)?;

        let event_mask =
            // Just in case that some program reports SelectionNotify events
            // with XCB_EVENT_MASK_PROPERTY_CHANGE mask.
            EventMask::PROPERTY_CHANGE |
            // To receive DestroyNotify event and stop the message loop.
            EventMask::STRUCTURE_NOTIFY;
        // create the window
        conn.create_window(
            // copy as much as possible from the parent, because no other specific input is needed
            COPY_DEPTH_FROM_PARENT,
            win_id,
            screen.root,
            0,
            0,
            1,
            1,
            0,
            WindowClass::COPY_FROM_PARENT,
            COPY_FROM_PARENT,
            // don't subscribe to any special events because we are requesting everything we need ourselves
            &CreateWindowAux::new().event_mask(event_mask),
        )
        .map_err(into_unknown)?;
        conn.flush().map_err(into_unknown)?;

        Ok(Self {
            conn,
            win_id,
            owner: AtomicU32::new(NONE),
            paste_ends: Instant::now() + TRANSFER_TIME_LIMIT,
            paste_max_bytes: CLIPBOARD_MAX_BYTES,
        })
    }

    fn check_paste_size(&self, size: usize) -> Result<()> {
        if size > self.paste_max_bytes {
            return Err(Error::unknown("the clipboard owner sent too many bytes"));
        }
        Ok(())
    }

    /// Asks for a `DestroyNotify` when the owner of the selection goes away.
    fn watch_owner(&self, selection: Atom) -> Result<()> {
        let owner = self.conn.get_selection_owner(selection);
        let owner = owner.map_err(into_unknown)?.reply();
        let owner = owner.map_err(into_unknown)?.owner;
        if owner != NONE {
            let events = x11rb::protocol::xproto::ChangeWindowAttributesAux::new()
                .event_mask(EventMask::STRUCTURE_NOTIFY);
            self.conn
                .change_window_attributes(owner, &events)
                .map_err(into_unknown)?
                .ignore_error();
        }
        self.owner.store(owner, Ordering::Relaxed);
        Ok(())
    }
}

#[derive(Default)]
struct Selection {
    data: RwLock<Option<Vec<Arc<ClipboardData>>>>,
    /// X server time of the last ownership change. Also guards the condition variable.
    acquired_at: Mutex<Option<Timestamp>>,
    /// A condvar that is notified when the contents of this clipboard are changed.
    ///
    /// This is associated with `Self::acquired_at`.
    data_changed: Condvar,
}

mod owned;

#[derive(Debug, Clone)]
struct ClipboardData {
    bytes: Vec<u8>,

    /// The atom representing the format in which the data is encoded.
    format: Atom,
}

impl ClipboardData {
    /// UTF-8 text as ISO Latin-1, unless it has other characters.
    fn to_latin1(&self) -> Option<Vec<u8>> {
        let text = std::str::from_utf8(&self.bytes).ok()?;
        text.chars().map(|c| u8::try_from(c).ok()).collect()
    }
}

struct IncrTransfer {
    // The selection can change between chunks. All readers share the original bytes.
    data: Arc<ClipboardData>,
    kind: Atom,
    offset: usize,
    deadline: Instant,
}

#[derive(Default)]
struct IncrTransfers {
    // MULTIPLE can start several transfers to different properties of one window.
    pending: FxHashMap<(Window, Atom), IncrTransfer>,
}

impl IncrTransfers {
    fn has_requestor(&self, requestor: Window) -> bool {
        self.pending.keys().any(|&(window, _)| window == requestor)
    }

    fn start(
        &mut self,
        owner: &Inner,
        request: SelectionRequestEvent,
        data: Arc<ClipboardData>,
        kind: Atom,
    ) -> Result<bool> {
        let window = request.requestor;
        let key = (window, request.property);
        // Bound the number of old selections stalled readers can keep alive.
        if self.pending.len() >= MAX_INCR_TRANSFERS
            || window == owner.server.win_id
            || request.property == NONE
        {
            return Ok(false);
        }

        let conn = &owner.server.conn;
        let mask = EventMask::PROPERTY_CHANGE | EventMask::STRUCTURE_NOTIFY;
        conn.change_window_attributes(window, &ChangeWindowAttributesAux::new().event_mask(mask))
            .map_err(into_unknown)?
            .ignore_error();
        // ICCCM 2.7.2. The header gives a lower bound in bytes. Subscribe before
        // writing it so we cannot miss the requestor deleting it to start the transfer.
        let size = u32::try_from(data.bytes.len()).unwrap_or(u32::MAX);
        let header = conn
            .change_property32(
                PropMode::REPLACE,
                window,
                request.property,
                owner.atoms.INCR,
                &[size],
            )
            .map_err(into_unknown)?;
        match header.check() {
            Ok(()) => {}
            Err(ReplyError::X11Error(_)) => {
                self.finish(conn, key)?;
                return Ok(false);
            }
            Err(error) => return Err(into_unknown(error)),
        }
        self.pending.insert(
            key,
            IncrTransfer {
                data,
                kind,
                offset: 0,
                deadline: Instant::now() + LONG_TIMEOUT_DUR,
            },
        );
        Ok(true)
    }

    fn send_chunk(&mut self, conn: &RustConnection, event: PropertyNotifyEvent) -> Result<bool> {
        let key = (event.window, event.atom);
        let Some(transfer) = self.pending.get_mut(&key) else {
            return Ok(false);
        };
        // Keep chunks within the core X11 request limit, even with BIG-REQUESTS.
        let limit = (usize::from(conn.setup().maximum_request_length) * 4)
            .saturating_sub(CHANGE_PROPERTY_HEADER_BYTES);
        let remaining = &transfer.data.bytes[transfer.offset..];
        let chunk = &remaining[..remaining.len().min(limit)];
        let write = conn
            .change_property8(
                PropMode::APPEND,
                event.window,
                event.atom,
                transfer.kind,
                chunk,
            )
            .map_err(into_unknown)?;
        match write.check() {
            Ok(()) if !chunk.is_empty() => {
                transfer.offset += chunk.len();
                transfer.deadline = Instant::now() + LONG_TIMEOUT_DUR;
                Ok(true)
            }
            // An empty chunk terminates the transfer. A vanished window only affects this paste.
            Ok(()) | Err(ReplyError::X11Error(_)) => {
                self.finish(conn, key)?;
                Ok(false)
            }
            Err(error) => Err(into_unknown(error)),
        }
    }

    fn finish(&mut self, conn: &RustConnection, key: (Window, Atom)) -> Result<()> {
        self.pending.remove(&key);
        if !self.has_requestor(key.0) {
            conn.change_window_attributes(
                key.0,
                &ChangeWindowAttributesAux::new().event_mask(EventMask::NO_EVENT),
            )
            .map_err(into_unknown)?
            .ignore_error();
            conn.flush().map_err(into_unknown)?;
        }
        Ok(())
    }

    fn next_event(&mut self, conn: &RustConnection) -> Result<Event> {
        while let Some((&key, transfer)) = self.pending.iter().min_by_key(|(_, t)| t.deadline) {
            let now = Instant::now();
            if now >= transfer.deadline {
                self.finish(conn, key)?;
                continue;
            }
            if let Some(event) = conn.poll_for_event().map_err(into_unknown)? {
                return Ok(event);
            }
            // A concurrent ownership query can move events from the shared socket
            // into x11rb's queue. Recheck that queue while a reader is waiting.
            let until = transfer.deadline.min(now + Duration::from_millis(50));
            wait_for_readable(conn.stream().as_raw_fd(), until).map_err(into_unknown)?;
        }
        conn.wait_for_event().map_err(into_unknown)
    }
}

impl ClipboardData {
    /// Decodes the text and turns its Windows line endings into Unix ones, as other backends do.
    fn into_text(self, latin1: Atom) -> Result<String> {
        let text: String = if self.format == latin1 {
            // ISO Latin-1
            // See: https://stackoverflow.com/questions/28169745/what-are-the-options-to-convert-iso-8859-1-latin-1-to-a-string-utf-8
            self.bytes.into_iter().map(|c| c as char).collect()
        } else {
            String::from_utf8(self.bytes).map_err(|_| Error::ConversionFailure)?
        };
        Ok(text.replace("\r\n", "\n"))
    }
}

enum ReadData {
    Files(ClipboardItem),
    Image(Image),
    Text(ClipboardData),
}

enum ReadSelNotifyResult {
    GotData(ClipboardData),
    IncrStarted,
    EventNotRecognized,
}

fn is_selection_reply(
    event: &SelectionNotifyEvent,
    requestor: u32,
    selection: Atom,
    target: Atom,
) -> bool {
    event.requestor == requestor && event.selection == selection && event.target == target
}

fn wait_for_readable(fd: RawFd, deadline: Instant) -> std::io::Result<bool> {
    let mut pollfd = libc::pollfd {
        fd,
        events: libc::POLLIN,
        revents: 0,
    };
    while let Some(remaining) = deadline.checked_duration_since(Instant::now()) {
        if remaining.is_zero() {
            break;
        }
        let timeout = remaining
            .as_nanos()
            .div_ceil(1_000_000)
            .min(i32::MAX as u128) as libc::c_int;
        // SAFETY: pollfd is writable and lives for the entire call, which polls one descriptor.
        let result = unsafe { libc::poll(&mut pollfd, 1, timeout) };
        if result >= 0 {
            return Ok(result > 0);
        }
        let error = std::io::Error::last_os_error();
        if error.kind() != std::io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
    Ok(false)
}

impl Inner {
    fn new(display: &str) -> Result<Self> {
        let server = XContext::new(display)?;
        let atoms = Atoms::new(&server.conn).map_err(into_unknown)?;
        let timestamps = match xfixes::query_version(&server.conn, 1, 0) {
            Ok(version) => version.reply().map_err(into_unknown)?.major_version >= 1,
            Err(ConnectionError::UnsupportedExtension) => false,
            Err(error) => return Err(into_unknown(error)),
        };
        let atoms = atoms.reply().map_err(into_unknown)?;
        // XFixes reports the exact time assigned to SetSelectionOwner(CurrentTime)
        // before any requests for that selection, without a round trip on each copy.
        if timestamps {
            for selection in [atoms.CLIPBOARD, atoms.PRIMARY] {
                xfixes::select_selection_input(
                    &server.conn,
                    server.win_id,
                    selection,
                    xfixes::SelectionEventMask::SET_SELECTION_OWNER,
                )
                .map_err(into_unknown)?;
            }
        }

        Ok(Self {
            display: display.to_owned(),
            server,
            atoms,
            clipboard: Selection::default(),
            primary: Selection::default(),
            handover_state: Mutex::new(ManagerHandoverState::Idle),
            handover_cv: Condvar::new(),
            serve_stopped: AtomicBool::new(false),
        })
    }

    fn write(
        &self,
        data: Vec<Arc<ClipboardData>>,
        selection: ClipboardKind,
        wait: WaitConfig,
    ) -> Result<()> {
        if self.serve_stopped.load(Ordering::Acquire) {
            return Err(Error::unknown(
                "The clipboard handler thread seems to have stopped. Logging messages may reveal the cause. (See the `log` crate.)",
            ));
        }

        let server_win = self.server.win_id;
        let atom = self.atom_of(selection);
        let selection = self.selection_of(selection);
        // A clipboard manager can ask for the data as soon as the owner changes. Its request has
        // to wait for the new data.
        let mut data_guard = selection.data.write();

        // ICCCM version 2, section 2.6.1.3 states that we should re-assert ownership whenever data
        // changes.
        self.server
            .conn
            .set_selection_owner(server_win, atom, Time::CURRENT_TIME)
            .map_err(|_| Error::ClipboardOccupied)?;

        self.server.conn.flush().map_err(into_unknown)?;

        // Just setting the data, and the `serve_requests` will take care of the rest.
        *data_guard = Some(data);

        // Lock the mutex to both ensure that no wakers of `data_changed` can wake us between
        // dropping the `data_guard` and calling `wait[_for]` and that we don't we wake other
        // threads in that position.
        let mut guard = selection.acquired_at.lock();

        // Notify any existing waiting threads that we have changed the data in the selection.
        // It is important that the mutex is locked to prevent this notification getting lost.
        selection.data_changed.notify_all();

        match wait {
            WaitConfig::None => {}
            WaitConfig::Forever => {
                drop(data_guard);
                selection.data_changed.wait(&mut guard);
            }
            WaitConfig::Until(deadline) => {
                drop(data_guard);
                selection.data_changed.wait_until(&mut guard, deadline);
            }
        }

        Ok(())
    }

    fn read(
        &self,
        selection: ClipboardKind,
        preferences: &ClipboardImagePreferences,
        text_formats: &TextFormats<'_>,
    ) -> Result<ReadData> {
        if self.is_owner(selection)? {
            let data = self.selection_of(selection).data.read();
            if let Some(files) = data.as_deref().and_then(|data| self.own_copied_files(data)) {
                return Ok(ReadData::Files(files));
            }
            let ClipboardData { bytes, format } = data
                .as_ref()
                .and_then(|entries| entries.first())
                .map(Arc::as_ref)
                .cloned()
                .ok_or(Error::ContentNotAvailable)?;
            if text_formats.contains(&format) {
                return Ok(ReadData::Text(ClipboardData { bytes, format }));
            }
            if bytes.is_empty() {
                return Err(Error::ContentNotAvailable);
            }
            let format = ImageFormat::from_mime_type(&self.query_atom_name(format)?)
                .ok_or(Error::ConversionFailure)?;
            return Ok(ReadData::Image(Image::from_bytes(format, bytes)));
        }
        let reader = XContext::new(&self.display)?;

        let deadline = Instant::now() + LONG_TIMEOUT_DUR;
        let targets = match self.read_single(&reader, selection, self.atoms.TARGETS, deadline) {
            Ok(ClipboardData { bytes, format }) if format == self.atoms.ATOM => {
                Some(Self::parse_formats(&bytes))
            }
            Err(_) if Instant::now() >= deadline => return Err(Error::ContentNotAvailable),
            Ok(_) | Err(_) => None,
        };

        if let Some(targets) = &targets
            && let Some(files) = self.read_copied_files(&reader, selection, targets)?
        {
            return Ok(ReadData::Files(files));
        }

        let canonical = preferences
            .formats()
            .iter()
            .map(|format| (format.mime_type(), format.clone()));
        let aliases = [
            "image/jpg",
            "image/tif",
            "image/x-icon",
            "image/vnd.microsoft.icon",
        ];
        let aliases = aliases
            .into_iter()
            .filter(|_| targets.is_some())
            .filter_map(|name| Some((name, ImageFormat::from_mime_type(name)?)));
        let requests = canonical
            .chain(aliases)
            .filter_map(|(name, format)| {
                let cookie = reader.conn.intern_atom(true, name.as_bytes()).ok()?;
                Some((cookie, format))
            })
            .collect::<Vec<_>>();
        let images = requests
            .into_iter()
            .filter_map(|(cookie, format)| {
                let atom = cookie.reply().ok()?.atom;
                (atom != NONE).then_some((atom, format))
            })
            .collect::<Vec<_>>();
        let (images, utf8_aliases) = match &targets {
            Some(targets) => advertised_formats(
                targets,
                images.into_iter().collect(),
                text_formats,
                &[
                    NONE,
                    self.atoms.CLIPBOARD,
                    self.atoms.PRIMARY,
                    self.atoms.SECONDARY,
                    self.atoms.CLIPBOARD_MANAGER,
                    self.atoms.SAVE_TARGETS,
                    self.atoms.TARGETS,
                    self.atoms.MULTIPLE,
                    self.atoms.ATOM,
                    self.atoms.INCR,
                    self.atoms.ARBOARD_CLIPBOARD,
                ],
                preferences,
                |atom| {
                    let cookie = reader.conn.get_atom_name(atom).ok()?;
                    Some(move || Some(cookie.reply().ok()?.name))
                },
            ),
            None => {
                log::trace!("Falling back on attempting to convert clipboard to each format.");
                (images, Vec::new())
            }
        };

        read_representations(
            &images,
            text_formats,
            &utf8_aliases,
            targets.as_deref(),
            Instant::now() + LONG_TIMEOUT_DUR,
            |atom, deadline| self.read_single(&reader, selection, atom, deadline),
        )
    }

    fn parse_formats(bytes: &[u8]) -> Vec<Atom> {
        bytes
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect()
    }

    fn read_single(
        &self,
        reader: &XContext,
        selection: ClipboardKind,
        target: Atom,
        deadline: Instant,
    ) -> Result<ClipboardData> {
        let data = self.convert_selection(reader, selection, target, deadline)?;
        // The reply can have a different type from the requested target.
        // Reject bad UTF-8 while the caller can still try STRING.
        let utf8 = [
            self.atoms.UTF8_STRING,
            self.atoms.UTF8_MIME_0,
            self.atoms.UTF8_MIME_1,
        ];
        if utf8.contains(&data.format) && std::str::from_utf8(&data.bytes).is_err() {
            return Err(Error::ContentNotAvailable);
        }
        Ok(data)
    }

    fn convert_selection(
        &self,
        reader: &XContext,
        selection: ClipboardKind,
        target_format: Atom,
        mut deadline: Instant,
    ) -> Result<ClipboardData> {
        let selection = self.atom_of(selection);
        // A clipboard manager may have taken over from the owner that answered before.
        reader.watch_owner(selection)?;
        // Запоздалый TARGETS не должен перезаписать данные следующего запроса в том же окне.
        let property = if target_format == self.atoms.TARGETS {
            self.atoms.TARGETS
        } else {
            self.atoms.ARBOARD_CLIPBOARD
        };
        // Delete the property so that we can detect (using property notify)
        // when the selection owner receives our request.
        reader
            .conn
            .delete_property(reader.win_id, property)
            .map_err(into_unknown)?;

        // request to convert the clipboard selection to our data type(s)
        reader
            .conn
            .convert_selection(
                reader.win_id,
                selection,
                target_format,
                property,
                Time::CURRENT_TIME,
            )
            .map_err(into_unknown)?;
        reader.conn.flush().map_err(into_unknown)?;

        log::trace!("Finished `convert_selection`");

        let mut incr_data: Vec<u8> = Vec::new();
        let mut incr_type = NONE;
        let mut using_incr = false;

        while Instant::now() < deadline {
            let event = reader.conn.poll_for_event().map_err(into_unknown)?;
            let event = match event {
                Some(e) => e,
                None => {
                    if !wait_for_readable(reader.conn.stream().as_raw_fd(), deadline)
                        .map_err(into_unknown)?
                    {
                        break;
                    }
                    continue;
                }
            };
            match event {
                // The first response after requesting a selection.
                Event::SelectionNotify(event)
                    if is_selection_reply(&event, reader.win_id, selection, target_format) =>
                {
                    log::trace!("Read SelectionNotify");
                    let result = self.handle_read_selection_notify(
                        reader,
                        &mut using_incr,
                        &mut incr_data,
                        event,
                    )?;
                    match result {
                        ReadSelNotifyResult::GotData(data) => return Ok(data),
                        ReadSelNotifyResult::IncrStarted
                        | ReadSelNotifyResult::EventNotRecognized => (),
                    }
                }
                // If the previous SelectionNotify event specified that the data
                // will be sent in INCR segments, each segment is transferred in
                // a PropertyNotify event.
                Event::PropertyNotify(event)
                    if event.window == reader.win_id && event.atom == property =>
                {
                    let result = Self::handle_read_property_notify(
                        reader,
                        using_incr,
                        &mut incr_data,
                        &mut incr_type,
                        event,
                    )?;
                    if result {
                        return Ok(ClipboardData {
                            bytes: incr_data,
                            format: incr_type,
                        });
                    }
                }
                // The program that was asked quit, so no answer will come. The request for the
                // next format goes to whoever owns the selection by then.
                Event::DestroyNotify(event)
                    if event.window == reader.owner.load(Ordering::Relaxed) =>
                {
                    return Err(Error::ContentNotAvailable);
                }
                _ => log::trace!(
                    "An unexpected event arrived while reading the clipboard: {:?}",
                    event
                ),
            }
            if using_incr {
                deadline = reader.paste_ends.min(Instant::now() + LONG_TIMEOUT_DUR);
            }
        }
        if using_incr && Instant::now() >= reader.paste_ends {
            return Err(Error::unknown("the clipboard owner did not finish in time"));
        }
        log::info!("Time-out hit while reading the clipboard.");
        Err(Error::ContentNotAvailable)
    }

    fn atom_of(&self, selection: ClipboardKind) -> Atom {
        match selection {
            ClipboardKind::Standard => self.atoms.CLIPBOARD,
            ClipboardKind::Primary => self.atoms.PRIMARY,
        }
    }

    fn selection_of(&self, selection: ClipboardKind) -> &Selection {
        match selection {
            ClipboardKind::Standard => &self.clipboard,
            ClipboardKind::Primary => &self.primary,
        }
    }

    fn kind_of(&self, atom: Atom) -> Option<ClipboardKind> {
        match atom {
            a if a == self.atoms.CLIPBOARD => Some(ClipboardKind::Standard),
            a if a == self.atoms.PRIMARY => Some(ClipboardKind::Primary),
            _ => None,
        }
    }

    fn is_owner(&self, selection: ClipboardKind) -> Result<bool> {
        let current = self
            .server
            .conn
            .get_selection_owner(self.atom_of(selection))
            .map_err(into_unknown)?
            .reply()
            .map_err(into_unknown)?
            .owner;

        Ok(current == self.server.win_id)
    }

    fn query_atom_name(&self, atom: x11rb::protocol::xproto::Atom) -> Result<String> {
        String::from_utf8(
            self.server
                .conn
                .get_atom_name(atom)
                .map_err(into_unknown)?
                .reply()
                .map_err(into_unknown)?
                .name,
        )
        .map_err(into_unknown)
    }

    fn atom_name(&self, atom: x11rb::protocol::xproto::Atom) -> &'static str {
        ATOM_NAME_CACHE.with(|cache| {
            let mut cache = cache.borrow_mut();
            match cache.entry(atom) {
                Entry::Occupied(entry) => *entry.get(),
                Entry::Vacant(entry) => {
                    let s = self
                        .query_atom_name(atom)
                        .map(|s| Box::leak(s.into_boxed_str()) as &str)
                        .unwrap_or("FAILED-TO-GET-THE-ATOM-NAME");
                    entry.insert(s);
                    s
                }
            }
        })
    }

    fn handle_read_selection_notify(
        &self,
        reader: &XContext,
        using_incr: &mut bool,
        incr_data: &mut Vec<u8>,
        event: SelectionNotifyEvent,
    ) -> Result<ReadSelNotifyResult> {
        if event.property == NONE {
            return Err(Error::ContentNotAvailable);
        }
        if self.kind_of(event.selection).is_none() {
            log::info!(
                "Received a SelectionNotify for a selection other than CLIPBOARD or PRIMARY. This is unexpected."
            );
            return Ok(ReadSelNotifyResult::EventNotRecognized);
        }
        if *using_incr {
            log::warn!("Received a SelectionNotify while already expecting INCR segments.");
            return Ok(ReadSelNotifyResult::EventNotRecognized);
        }
        // Accept any property type. The property type will typically match the format type except
        // when it is `TARGETS` in which case it is `ATOM`. `ANY` is provided to handle the case
        // where the clipboard is not convertible to the requested format. In this case
        // `reply.type_` will have format information, but `bytes` will only be non-empty if `ANY`
        // is provided.
        let property_type = AtomEnum::ANY;
        // request the selection
        let reply = reader
            .conn
            .get_property(
                true,
                event.requestor,
                event.property,
                property_type,
                0,
                u32::MAX / 4,
            )
            .map_err(into_unknown)?
            .reply()
            .map_err(into_unknown)?;

        // we found something
        if reply.type_ == self.atoms.INCR {
            log::trace!("Receiving INCR segments");
            *using_incr = true;
            let reserve_hint = incr_reserve_hint(&reply);
            if reserve_hint > 0 {
                let _ = incr_data.try_reserve(reserve_hint);
            }
            Ok(ReadSelNotifyResult::IncrStarted)
        } else {
            reader.check_paste_size(reply.value.len())?;
            Ok(ReadSelNotifyResult::GotData(ClipboardData {
                bytes: reply.value,
                format: reply.type_,
            }))
        }
    }

    /// Returns Ok(true) when the incr_data is ready
    fn handle_read_property_notify(
        reader: &XContext,
        using_incr: bool,
        incr_data: &mut Vec<u8>,
        incr_type: &mut Atom,
        event: PropertyNotifyEvent,
    ) -> Result<bool> {
        if event.state != Property::NEW_VALUE {
            return Ok(false);
        }
        if !using_incr {
            // This must mean the selection owner received our request, and is
            // now preparing the data
            return Ok(false);
        }
        let reply = reader
            .conn
            .get_property(
                true,
                event.window,
                event.atom,
                // The owner can answer with another type, such as `UTF8_STRING` for `text/plain`.
                AtomEnum::ANY,
                0,
                u32::MAX / 4,
            )
            .map_err(into_unknown)?
            .reply()
            .map_err(into_unknown)?;

        // log::trace!("Received segment. value_len {}", reply.value_len,);
        if *incr_type == NONE {
            *incr_type = reply.type_;
        }
        if reply.value_len == 0 {
            // This indicates that all the data has been sent.
            return Ok(true);
        }
        reader.check_paste_size(incr_data.len().saturating_add(reply.value.len()))?;
        incr_data.extend(reply.value);

        // Not yet complete
        Ok(false)
    }

    /// Writes the requested target to the requested property. Returns whether the selection has
    /// this target.
    fn convert(
        &self,
        selection: ClipboardKind,
        event: SelectionRequestEvent,
        transfers: &mut IncrTransfers,
    ) -> Result<bool> {
        if transfers
            .pending
            .contains_key(&(event.requestor, event.property))
        {
            return Ok(false);
        }
        let text_aliases = [
            self.atoms.UTF8_MIME_0,
            self.atoms.UTF8_MIME_1,
            self.atoms.TEXT_MIME_UNKNOWN,
        ];
        // we are asked for a list of supported conversion targets
        if event.target == self.atoms.TARGETS {
            log::trace!(
                "Handling TARGETS, dst property is {}",
                self.atom_name(event.property)
            );
            let mut targets = Vec::with_capacity(10);
            targets.push(self.atoms.TARGETS);
            targets.push(self.atoms.MULTIPLE);
            targets.push(self.atoms.SAVE_TARGETS);
            if self.selection_of(selection).acquired_at.lock().is_some() {
                targets.push(self.atoms.TIMESTAMP);
            }
            let data = self.selection_of(selection).data.read();
            if let Some(data_list) = &*data {
                for data in data_list {
                    targets.push(data.format);
                    if data.format == self.atoms.UTF8_STRING {
                        targets.extend(text_aliases);
                        targets.push(self.atoms.TEXT);
                        if data.to_latin1().is_some() {
                            targets.push(self.atoms.STRING);
                        }
                    }
                }
            }
            self.server
                .conn
                .change_property32(
                    PropMode::REPLACE,
                    event.requestor,
                    event.property,
                    // TODO: change to `AtomEnum::ATOM`
                    self.atoms.ATOM,
                    &targets,
                )
                .map_err(into_unknown)?;
            self.server.conn.flush().map_err(into_unknown)?;
            return Ok(true);
        } else if event.target == self.atoms.TIMESTAMP {
            let Some(time) = *self.selection_of(selection).acquired_at.lock() else {
                return Ok(false);
            };
            self.server
                .conn
                .change_property32(
                    PropMode::REPLACE,
                    event.requestor,
                    event.property,
                    AtomEnum::INTEGER,
                    &[time],
                )
                .map_err(into_unknown)?;
            return Ok(true);
        }

        let [text, latin1] = [self.atoms.TEXT, self.atoms.STRING];
        let is_text =
            text_aliases.contains(&event.target) || [text, latin1].contains(&event.target);
        let format = if is_text {
            self.atoms.UTF8_STRING
        } else {
            event.target
        };
        let Some(mut data) = self
            .selection_of(selection)
            .data
            .read()
            .as_ref()
            .and_then(|entries| entries.iter().find(|data| data.format == format))
            .cloned()
        else {
            return Ok(false);
        };
        if event.target == latin1 {
            let Some(bytes) = data.to_latin1() else {
                return Ok(false);
            };
            let format = latin1;
            data = Arc::new(ClipboardData { bytes, format });
        }
        // ICCCM 2.6.2. The owner chooses the encoding of `TEXT` and names it in the reply.
        let kind = if event.target == text {
            format
        } else {
            event.target
        };
        let conn = &self.server.conn;
        // A BIG-REQUESTS ChangeProperty needs an extra four-byte length field.
        // x11rb also computes the data length in bits as a u32.
        let direct_limit = conn
            .maximum_request_bytes()
            .saturating_sub(CHANGE_PROPERTY_HEADER_BYTES + 4)
            .min((u32::MAX / 8) as usize);
        if data.bytes.len() > direct_limit {
            return transfers.start(self, event, data, kind);
        }
        conn.change_property8(
            PropMode::REPLACE,
            event.requestor,
            event.property,
            kind,
            &data.bytes,
        )
        .map_err(into_unknown)?;
        Ok(true)
    }

    /// Converts the selection to several targets. The requested property lists each of them with
    /// the property to write it to. Clipboard managers save the data of an application this way.
    fn convert_multiple(
        &self,
        selection: ClipboardKind,
        event: SelectionRequestEvent,
        transfers: &mut IncrTransfers,
    ) -> Result<bool> {
        let conn = &self.server.conn;
        let any = AtomEnum::ANY;
        let list = conn
            .get_property(false, event.requestor, event.property, any, 0, u32::MAX / 4)
            .map_err(into_unknown)?;
        let list = match list.reply() {
            Ok(list) => list,
            // The requestor is gone or named a bad property. The connection stays usable.
            Err(ReplyError::X11Error(_)) => return Ok(false),
            Err(error) => return Err(into_unknown(error)),
        };
        let Some(atoms) = list.value32() else {
            return Ok(false);
        };
        let mut atoms = atoms.collect::<Vec<_>>();
        for pair in atoms.chunks_exact_mut(2) {
            let request = SelectionRequestEvent {
                target: pair[0],
                property: pair[1],
                ..event
            };
            if !self.convert(selection, request, transfers)? {
                // This is how the requestor learns which targets are missing.
                pair[0] = NONE;
            }
        }
        conn.change_property32(
            PropMode::REPLACE,
            event.requestor,
            event.property,
            list.type_,
            &atoms,
        )
        .map_err(into_unknown)?;
        Ok(true)
    }

    fn handle_selection_request(
        &self,
        mut event: SelectionRequestEvent,
        transfers: &mut IncrTransfers,
    ) -> Result<()> {
        let selection = match self.kind_of(event.selection) {
            Some(kind) => kind,
            None => {
                log::warn!(
                    "Received a selection request to a selection other than CLIPBOARD or PRIMARY. This is unexpected."
                );
                return Ok(());
            }
        };

        let success = if event.target == self.atoms.MULTIPLE {
            event.property != NONE && self.convert_multiple(selection, event, transfers)?
        } else {
            // ICCCM 2.2 lets older clients use the target as the reply property.
            if event.property == NONE {
                event.property = event.target;
            }
            self.convert(selection, event, transfers)?
        };
        // on failure we notify the requester of it
        let property = if success {
            event.property
        } else {
            AtomEnum::NONE.into()
        };
        // tell the requestor that we finished sending data
        self.server
            .conn
            .send_event(
                false,
                event.requestor,
                EventMask::NO_EVENT,
                SelectionNotifyEvent {
                    response_type: SELECTION_NOTIFY_EVENT,
                    sequence: event.sequence,
                    time: event.time,
                    requestor: event.requestor,
                    selection: event.selection,
                    target: event.target,
                    property,
                },
            )
            .map_err(into_unknown)?;

        self.server.conn.flush().map_err(into_unknown)
    }

    fn ask_clipboard_manager_to_request_our_data(&self) -> Result<()> {
        if self.server.win_id == 0 {
            // This shouldn't really ever happen but let's just check.
            log::error!("The server's window id was 0. This is unexpected");
            return Ok(());
        }

        if !self.is_owner(ClipboardKind::Standard)? {
            // We are not owning the clipboard, nothing to do.
            return Ok(());
        }
        if self
            .selection_of(ClipboardKind::Standard)
            .data
            .read()
            .is_none()
        {
            // If we don't have any data, there's nothing to do.
            return Ok(());
        }

        // It's important that we lock the state before sending the request
        // because we don't want the request server thread to lock the state
        // after the request but before we can lock it here.
        let mut handover_state = self.handover_state.lock();

        log::trace!("Sending the data to the clipboard manager");
        self.server
            .conn
            .convert_selection(
                self.server.win_id,
                self.atoms.CLIPBOARD_MANAGER,
                self.atoms.SAVE_TARGETS,
                self.atoms.ARBOARD_CLIPBOARD,
                Time::CURRENT_TIME,
            )
            .map_err(into_unknown)?;
        self.server.conn.flush().map_err(into_unknown)?;

        *handover_state = ManagerHandoverState::InProgress;
        // Each INCR chunk renews the short wait for a responsive manager.
        // Keep an overall deadline so a slow reader cannot hold up exit indefinitely.
        let deadline = Instant::now() + LONG_TIMEOUT_DUR;
        while *handover_state == ManagerHandoverState::InProgress {
            let until = deadline.min(Instant::now() + Duration::from_millis(100));
            if self
                .handover_cv
                .wait_until(&mut handover_state, until)
                .timed_out()
            {
                log::warn!("Timed out handing the clipboard contents to the clipboard manager.");
                break;
            }
        }
        Ok(())
    }
}

struct TextFormats<'a> {
    utf8: &'a [Atom],
    fallback: &'a [Atom],
}

impl TextFormats<'_> {
    fn contains(&self, atom: &Atom) -> bool {
        self.utf8.contains(atom) || self.fallback.contains(atom)
    }
}

fn advertised_formats<F: FnOnce() -> Option<Vec<u8>>>(
    targets: &[Atom],
    mut images: FxHashMap<Atom, ImageFormat>,
    text_formats: &TextFormats<'_>,
    control_targets: &[Atom],
    preferences: &ClipboardImagePreferences,
    mut request_name: impl FnMut(Atom) -> Option<F>,
) -> (Vec<(Atom, ImageFormat)>, Vec<Atom>) {
    let mut utf8_aliases = Vec::new();
    let mut seen = FxHashSet::default();
    let names = targets
        .iter()
        .copied()
        .filter(|atom| {
            !images.contains_key(atom)
                && !text_formats.contains(atom)
                && !control_targets.contains(atom)
                && seen.insert(*atom)
        })
        .take(MAX_UNKNOWN_TARGET_NAMES)
        .filter_map(|atom| Some((atom, request_name(atom)?)))
        .collect::<Vec<_>>();
    for (atom, name) in names {
        let Some(name) = name() else { continue };
        let Ok(name) = std::str::from_utf8(&name) else {
            continue;
        };
        if is_utf8_plain_text(name) {
            utf8_aliases.push(atom);
        } else if let Some(format) = ImageFormat::from_mime_type(name) {
            images.insert(atom, format);
        }
    }

    let mut candidates = targets
        .iter()
        .filter_map(|atom| Some((*atom, images.remove(atom)?)))
        .collect::<Vec<_>>();
    candidates.sort_by_key(|(_, format)| preferences.rank(format));
    (candidates, utf8_aliases)
}

fn read_representations(
    images: &[(Atom, ImageFormat)],
    text_formats: &TextFormats<'_>,
    utf8_aliases: &[Atom],
    advertised: Option<&[Atom]>,
    deadline: Instant,
    mut convert: impl FnMut(Atom, Instant) -> Result<ClipboardData>,
) -> Result<ReadData> {
    let offered = |atom: &&Atom| advertised.is_none_or(|targets| targets.contains(atom));
    let text = text_formats
        .utf8
        .iter()
        .filter(offered)
        .chain(utf8_aliases)
        .chain(text_formats.fallback.iter().filter(offered));
    let candidates = images
        .iter()
        .map(|(atom, format)| (*atom, Some(format)))
        .chain(text.map(|atom| (*atom, None)));
    // An application that copies text can offer an image of it as well, as spreadsheets do.
    let mut candidates = candidates.collect::<Vec<_>>();
    candidates.rotate_left(images.len());
    let mut deferred_text = None;
    let mut damaged_text = None;
    for (target, image) in candidates {
        if Instant::now() >= deadline {
            break;
        }
        let ClipboardData { bytes, format } = match convert(target, deadline) {
            Ok(data) => data,
            Err(Error::ContentNotAvailable) => continue,
            Err(error) => return Err(error),
        };
        if bytes.is_empty() && (image.is_some() || format == NONE) {
            continue;
        }
        // Непригодный ответ на новый вариант MIME не должен мешать вставке через STRING.
        let requested_alias = image.is_none() && !text_formats.contains(&target);
        let is_utf8 = text_formats.utf8.contains(&format) || utf8_aliases.contains(&format);
        if (requested_alias && format != Atom::from(AtomEnum::STRING) || image.is_none() && is_utf8)
            && std::str::from_utf8(&bytes).is_err()
        {
            if is_utf8 {
                // A terminal can copy bytes of another encoding. They don't spoil the rest.
                let bytes = String::from_utf8_lossy(&bytes).into_owned().into_bytes();
                damaged_text.get_or_insert(ClipboardData { bytes, format });
            }
            continue;
        }
        if text_formats.contains(&format) || utf8_aliases.contains(&format) {
            let data = ClipboardData { bytes, format };
            if image.is_none() && (images.is_empty() || !data.bytes.is_empty()) {
                return Ok(ReadData::Text(data));
            }
            deferred_text.get_or_insert(data);
            continue;
        }
        if image.is_none() && advertised.is_some() && !images.is_empty() {
            log::trace!("Conversion to atom {target} responded with atom {format}, not text");
            continue;
        }

        let image = if format == target {
            image
        } else if advertised.is_none() {
            images
                .iter()
                .find_map(|(atom, image)| (*atom == format).then_some(image))
        } else {
            None
        };
        match image {
            Some(image) if !bytes.is_empty() => {
                return Ok(ReadData::Image(Image::from_bytes(image.clone(), bytes)));
            }
            Some(_) => continue,
            None if advertised.is_none() || requested_alias => {
                log::trace!("Conversion to atom {target} responded with unsupported atom {format}");
            }
            None => return Err(Error::ConversionFailure),
        }
    }
    deferred_text
        .or(damaged_text)
        .map(ReadData::Text)
        .ok_or(Error::ContentNotAvailable)
}

fn serve_requests(context: Arc<Inner>) -> Result<(), Box<dyn std::error::Error>> {
    log::trace!("Started serve requests thread.");

    let _guard = gpui_util::defer(|| {
        context.serve_stopped.store(true, Ordering::Release);
    });

    let mut handover_requestor = None;
    let mut notified = false;
    let mut transfers = IncrTransfers::default();

    loop {
        match transfers.next_event(&context.server.conn)? {
            Event::DestroyNotify(event) if event.window == context.server.win_id => {
                // This window is being destroyed.
                log::trace!("Clipboard server window is being destroyed x_x");
                return Ok(());
            }
            Event::DestroyNotify(event) => {
                transfers
                    .pending
                    .retain(|&(window, _), _| window != event.window);
            }
            Event::PropertyNotify(event) if event.state == Property::DELETE => {
                if transfers.send_chunk(&context.server.conn, event)?
                    && handover_requestor == Some(event.window)
                {
                    context.handover_cv.notify_one();
                }
            }
            Event::XfixesSelectionNotify(event) => {
                if event.owner == context.server.win_id
                    && let Some(kind) = context.kind_of(event.selection)
                {
                    *context.selection_of(kind).acquired_at.lock() =
                        Some(event.selection_timestamp);
                }
            }
            Event::SelectionClear(event) => {
                // TODO: check if this works
                // Someone else has new content in the clipboard, so it is
                // notifying us that we should delete our data now.
                log::trace!("Somebody else owns the clipboard now");

                if let Some(kind) = context.kind_of(event.selection) {
                    let selection = context.selection_of(kind);
                    let mut data_guard = selection.data.write();
                    // A newer write can reclaim ownership before an earlier SelectionClear is read.
                    if context.is_owner(kind)? {
                        continue;
                    }
                    *data_guard = None;

                    // It is important that this mutex is locked at the time of calling
                    // `notify_all` to prevent notifications getting lost in case the sleeping
                    // thread has unlocked its `data_guard` and is just about to sleep.
                    // It is also important that the RwLock is kept write-locked for the same
                    // reason.
                    let mut acquired_at = selection.acquired_at.lock();
                    *acquired_at = None;
                    selection.data_changed.notify_all();
                }
            }
            Event::SelectionRequest(event) => {
                log::trace!(
                    "SelectionRequest - selection is: {}, target is {}",
                    context.atom_name(event.selection),
                    context.atom_name(event.target),
                );
                // Someone is requesting the clipboard content from us.
                context
                    .handle_selection_request(event, &mut transfers)
                    .map_err(into_unknown)?;

                if event.selection == context.atoms.CLIPBOARD
                    && event.target != context.atoms.TARGETS
                    && event.target != context.atoms.TIMESTAMP
                    && *context.handover_state.lock() == ManagerHandoverState::InProgress
                {
                    handover_requestor = Some(event.requestor);
                }
            }
            Event::SelectionNotify(event) => {
                // We've requested the clipboard content and this is the answer.
                // Considering that this thread is not responsible for reading
                // clipboard contents, this must come from the clipboard manager
                // signaling that the data was handed over successfully.
                if event.selection != context.atoms.CLIPBOARD_MANAGER {
                    log::error!(
                        "Received a `SelectionNotify` from a selection other than the CLIPBOARD_MANAGER. This is unexpected in this thread."
                    );
                    continue;
                }
                let handover_state = context.handover_state.lock();
                if *handover_state == ManagerHandoverState::InProgress {
                    // KDE can reply with property None before requesting the data.
                    notified = true;
                }
            }
            _event => {
                // May be useful for debugging but nothing else really.
                //log::trace!("Received unwanted event: {:?}", event);
            }
        }
        // Some managers acknowledge SAVE_TARGETS before requesting the data.
        // Keep serving them until the last INCR terminator has been written.
        if notified
            && let Some(requestor) = handover_requestor
            && !transfers.has_requestor(requestor)
        {
            *context.handover_state.lock() = ManagerHandoverState::Finished;
            context.handover_cv.notify_all();
            handover_requestor = None;
        }
    }
}

pub(crate) struct Clipboard {
    inner: Arc<Inner>,
    server_handle: Option<JoinHandle<()>>,
}

impl Clipboard {
    /// Connects a new clipboard to the given X display.
    pub(crate) fn new(display: &str) -> Result<Self> {
        reap_finished_handovers();
        let ctx = Arc::new(Inner::new(display)?);
        let join_handle = std::thread::Builder::new()
            .name("Clipboard".to_owned())
            .spawn({
                let ctx = Arc::clone(&ctx);
                move || {
                    if let Err(error) = serve_requests(ctx) {
                        log::error!("Worker thread errored with: {}", error);
                    }
                }
            })
            .unwrap();
        Ok(Self {
            inner: ctx,
            server_handle: Some(join_handle),
        })
    }

    pub(crate) fn set(
        &self,
        item: &ClipboardItem,
        selection: ClipboardKind,
        wait: WaitConfig,
    ) -> Result<()> {
        let mut data = Vec::new();
        let format = |mime_type: &str| -> Result<Atom> {
            let conn = &self.inner.server.conn;
            let atom = conn.intern_atom(false, mime_type.as_bytes());
            let atom = atom.map_err(into_unknown)?.reply();
            Ok(atom.map_err(into_unknown)?.atom)
        };
        if let ClipboardKind::Standard = selection
            && let Some(image) = clipboard_image(item)
        {
            data.push(Arc::new(ClipboardData {
                bytes: image.bytes.clone(),
                format: format(image.format.mime_type())?,
            }));
        }
        let text = item.text();
        if text.is_some() || data.is_empty() {
            data.push(Arc::new(ClipboardData {
                bytes: text.unwrap_or_default().into_bytes(),
                format: self.inner.atoms.UTF8_STRING,
            }));
        }
        if let ClipboardKind::Standard = selection {
            for (mime_type, files) in clipboard_files(item).into_iter().flatten() {
                data.push(Arc::new(ClipboardData {
                    bytes: files.into_bytes(),
                    format: format(mime_type)?,
                }));
            }
        }
        self.inner.write(data, selection, wait)
    }

    pub(crate) fn get_any(
        &self,
        selection: ClipboardKind,
        preferences: &ClipboardImagePreferences,
    ) -> Result<ClipboardItem> {
        let atoms = &self.inner.atoms;
        let text_formats = TextFormats {
            utf8: &[atoms.UTF8_STRING, atoms.UTF8_MIME_0, atoms.UTF8_MIME_1],
            fallback: &[atoms.STRING, atoms.TEXT, atoms.TEXT_MIME_UNKNOWN],
        };

        let result = match self.inner.read(selection, preferences, &text_formats)? {
            ReadData::Image(image) => return Ok(image.into()),
            ReadData::Files(files) => return Ok(files),
            ReadData::Text(data) => data,
        };

        let text = result.into_text(self.inner.atoms.STRING)?;
        Ok(ClipboardItem::new_string(text))
    }

    pub(crate) fn is_owner(&self, selection: ClipboardKind) -> bool {
        self.inner.is_owner(selection).unwrap_or(false)
    }

    pub(crate) fn owns_selection(&self, selection: Atom) -> bool {
        let kind = self.inner.kind_of(selection);
        kind.is_some_and(|kind| self.is_owner(kind))
    }
}

impl Drop for Clipboard {
    fn drop(&mut self) {
        reap_finished_handovers();
        let server_handle = self.server_handle.take().unwrap();
        if server_handle.is_finished() {
            return join_server_thread(server_handle);
        }
        // Waiting for the clipboard manager must not block the UI during a display switch.
        let inner = Arc::clone(&self.inner);
        match std::thread::Builder::new()
            .name("Clipboard handover".to_owned())
            .spawn(move || shut_down(inner, server_handle))
        {
            Ok(handover) => HANDOVERS.lock().push(handover),
            Err(error) => log::error!("Failed to start clipboard handover: {error}"),
        }
    }
}

/// Threads handing a dropped clipboard's data to the clipboard manager.
static HANDOVERS: Mutex<Vec<JoinHandle<()>>> = Mutex::new(Vec::new());

/// Waits for dropped clipboards to finish handing their data to the clipboard manager.
///
/// Called before the process exits, which would otherwise lose data still being handed over.
pub(crate) fn wait_for_clipboard_handovers() {
    // Headless platform tests also drain this list on exit.
    #[cfg(test)]
    let _guard = tests::CLIPBOARD_TEST.lock();
    let handovers = std::mem::take(&mut *HANDOVERS.lock());
    join_handovers(handovers);
}

fn reap_finished_handovers() {
    let finished = HANDOVERS
        .lock()
        .extract_if(.., |h| h.is_finished())
        .collect();
    join_handovers(finished);
}

fn join_handovers(handovers: Vec<JoinHandle<()>>) {
    for handover in handovers {
        if handover.join().is_err() {
            log::error!("The clipboard handover thread panicked.");
        }
    }
}

/// Hands the clipboard's data to the clipboard manager, then stops serving it.
fn shut_down(inner: Arc<Inner>, server_handle: JoinHandle<()>) {
    if inner.serve_stopped.load(Ordering::Acquire) {
        return join_server_thread(server_handle);
    }
    if let Err(e) = inner.ask_clipboard_manager_to_request_our_data() {
        log::error!("Could not hand the clipboard data over to the clipboard manager: {e}");
    }
    if let Err(e) = inner.server.conn.destroy_window(inner.server.win_id) {
        log::error!("Failed to destroy the clipboard window. Error: {}", e);
        return;
    }
    if let Err(e) = inner.server.conn.flush() {
        log::error!("Failed to flush the clipboard window. Error: {}", e);
        return;
    }
    join_server_thread(server_handle);
}

fn join_server_thread(server_handle: JoinHandle<()>) {
    if let Err(e) = server_handle.join() {
        let message = e.downcast_ref::<&str>().copied();
        if let Some(message) = message.or_else(|| e.downcast_ref::<String>().map(String::as_str)) {
            log::error!("The clipboard server thread panicked. Panic message: '{message}'");
        } else {
            log::error!("The clipboard server thread panicked.");
        }
    }
}

fn into_unknown<E: std::fmt::Display>(error: E) -> Error {
    Error::Unknown {
        description: error.to_string(),
    }
}

/// Configuration on how long to wait for a new X11 copy event is emitted.
#[derive(Default)]
pub(crate) enum WaitConfig {
    /// Waits until the given [`Instant`] has reached.
    #[allow(
        unused,
        reason = "Right now we don't wait for clipboard contents to sync on app close, but we may in the future"
    )]
    Until(Instant),

    /// Waits forever until a new event is reached.
    #[allow(
        unused,
        reason = "Right now we don't wait for clipboard contents to sync on app close, but we may in the future"
    )]
    Forever,

    /// It shouldn't wait.
    #[default]
    None,
}

#[non_exhaustive]
pub(crate) enum Error {
    /// The clipboard contents were not available in the requested format.
    /// This could either be due to the clipboard being empty or the clipboard contents having
    /// an incompatible format to the requested one (eg when calling `get_image` on text)
    ContentNotAvailable,

    /// The native clipboard is not accessible due to being held by an other party.
    ///
    /// This "other party" could be a different process or it could be within
    /// the same program. So for example you may get this error when trying
    /// to interact with the clipboard from multiple threads at once.
    ///
    /// Note that it's OK to have multiple `Clipboard` instances. The underlying
    /// implementation will make sure that the native clipboard is only
    /// opened for transferring data and then closed as soon as possible.
    ClipboardOccupied,

    /// The image or the text that was about the be transferred to/from the clipboard could not be
    /// converted to the appropriate format.
    ConversionFailure,

    /// Any error that doesn't fit the other error types.
    ///
    /// The `description` field is only meant to help the developer and should not be relied on as a
    /// means to identify an error case during runtime.
    Unknown { description: String },
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
			Error::ContentNotAvailable => f.write_str("The clipboard contents were not available in the requested format or the clipboard is empty."),
			Error::ClipboardOccupied => f.write_str("The native clipboard is not accessible due to being held by an other party."),
			Error::ConversionFailure => f.write_str("The image or the text that was about the be transferred to/from the clipboard could not be converted to the appropriate format."),
			Error::Unknown { description } => f.write_fmt(format_args!("Unknown error while interacting with the clipboard: {description}")),
		}
    }
}

impl std::error::Error for Error {}

impl std::fmt::Debug for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use Error::*;
        macro_rules! kind_to_str {
			($( $e: pat ),*) => {
				match self {
					$(
						$e => stringify!($e),
					)*
				}
			}
		}
        let name = kind_to_str!(
            ContentNotAvailable,
            ClipboardOccupied,
            ConversionFailure,
            Unknown { .. }
        );
        f.write_fmt(format_args!("{name} - \"{self}\""))
    }
}

impl Error {
    pub(crate) fn unknown<M: Into<String>>(message: M) -> Self {
        Error::Unknown {
            description: message.into(),
        }
    }
}

#[cfg(test)]
mod display_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{Shutdown, TcpListener, TcpStream};
    use std::sync::{
        Arc,
        atomic::{AtomicU32, AtomicUsize},
        mpsc,
    };
    use x11rb::x11_utils::Serialize;

    pub(super) static CLIPBOARD_TEST: Mutex<()> = Mutex::new(());

    #[test]
    fn incr_reserve_hint_uses_x11_element_count() {
        let reply = GetPropertyReply {
            format: 32,
            sequence: 0,
            length: 0,
            type_: 0,
            bytes_after: 0,
            value_len: 1,
            value: 1u32.to_ne_bytes().to_vec(),
        };
        assert_eq!(incr_reserve_hint(&reply), 1);
    }

    #[test]
    fn incr_reserve_hint_caps_large_values() {
        let reply = GetPropertyReply {
            format: 32,
            sequence: 0,
            length: 0,
            type_: 0,
            bytes_after: 0,
            value_len: 1,
            value: u32::MAX.to_ne_bytes().to_vec(),
        };
        assert_eq!(incr_reserve_hint(&reply), INCR_RESERVE_HINT_MAX);
    }

    #[test]
    fn incr_reserve_hint_rejects_invalid_or_empty_values() {
        let invalid_format = GetPropertyReply {
            format: 16,
            sequence: 0,
            length: 0,
            type_: 0,
            bytes_after: 0,
            value_len: 1,
            value: 1u32.to_ne_bytes().to_vec(),
        };
        let empty = GetPropertyReply {
            format: 32,
            sequence: 0,
            length: 0,
            type_: 0,
            bytes_after: 0,
            value_len: 0,
            value: Vec::new(),
        };
        assert_eq!(incr_reserve_hint(&invalid_format), 0);
        assert_eq!(incr_reserve_hint(&empty), 0);
    }

    struct MockX11 {
        display: String,
        connection: mpsc::Receiver<TcpStream>,
        get_property_count: Arc<AtomicUsize>,
        incr_atom: Arc<AtomicU32>,
    }

    impl MockX11 {
        fn new() -> Self {
            Self::with_incr_delay(None)
        }

        /// With a delay, answers a conversion with an `INCR` transfer whose only segment, `text`,
        /// comes that late.
        fn with_incr_delay(incr_delay: Option<Duration>) -> Self {
            Self::with_incr_segments(incr_delay, 1)
        }

        /// The same with `segments` of `text`, each that late after the one before.
        fn with_incr_segments(incr_delay: Option<Duration>, segments: usize) -> Self {
            let listener = (50..=5000)
                .find_map(|d| TcpListener::bind(("127.0.0.1", 6000 + d)).ok())
                .unwrap();
            let display = format!("127.0.0.1:{}", listener.local_addr().unwrap().port() - 6000);
            let (sender, connection) = mpsc::channel();
            let get_property_count = Arc::new(AtomicUsize::new(0));
            let incr_atom = Arc::new(AtomicU32::new(0));
            let server_get_property_count = get_property_count.clone();
            let server_incr_atom = incr_atom.clone();
            std::thread::spawn(move || {
                let deadline = Instant::now() + LONG_TIMEOUT_DUR;
                while wait_for_readable(listener.as_raw_fd(), deadline).unwrap() {
                    let (mut stream, _) = listener.accept().unwrap();
                    let _ = sender.send(stream.try_clone().unwrap());
                    let get_property_count = server_get_property_count.clone();
                    let incr_atom = server_incr_atom.clone();
                    std::thread::spawn(move || {
                        let count = get_property_count;
                        Self::serve(&mut stream, count, incr_atom, incr_delay, segments)
                    });
                }
            });
            Self {
                display,
                connection,
                get_property_count,
                incr_atom,
            }
        }

        fn disconnect(self) {
            let stream = self.connection.recv().unwrap();
            stream.shutdown(Shutdown::Both).unwrap();
        }

        fn serve(
            stream: &mut TcpStream,
            get_property_count: Arc<AtomicUsize>,
            incr_atom: Arc<AtomicU32>,
            incr_delay: Option<Duration>,
            segments: usize,
        ) {
            use std::io::{Read, Write};
            use x11rb::protocol::xproto::*;

            let mut setup = [0; 12];
            stream.read_exact(&mut setup).unwrap();
            for field in [[setup[6], setup[7]], [setup[8], setup[9]]] {
                let len = usize::from(u16::from_ne_bytes(field)).next_multiple_of(4);
                stream.read_exact(&mut vec![0; len]).unwrap();
            }
            let setup = Setup {
                status: 1,
                protocol_major_version: 11,
                length: 18,
                resource_id_base: 0x0020_0000,
                resource_id_mask: 0x001f_ffff,
                maximum_request_length: u16::MAX,
                roots: vec![Screen {
                    root: 1,
                    ..Default::default()
                }],
                ..Default::default()
            };
            stream.write_all(&setup.serialize()).unwrap();

            let mut requestor_and_property = [0; 8];
            let property_notify = |sequence: u16, requestor_and_property: [u8; 8]| {
                let mut event = [0; 32];
                event[0] = PROPERTY_NOTIFY_EVENT;
                event[2..4].copy_from_slice(&sequence.to_ne_bytes());
                event[4..12].copy_from_slice(&requestor_and_property);
                event
            };

            for sequence in 1u16.. {
                let mut header = [0; 4];
                if stream.read_exact(&mut header).is_err() {
                    return;
                }
                let [opcode, _, lo, hi] = header;
                let mut body = vec![0; usize::from(u16::from_ne_bytes([lo, hi])) * 4 - 4];
                stream.read_exact(&mut body).unwrap();
                let mut reply = [0; 32];
                reply[0] = 1;
                reply[2..4].copy_from_slice(&sequence.to_ne_bytes());
                match opcode {
                    GET_PROPERTY_REQUEST => {
                        let count = get_property_count.fetch_add(1, Ordering::Relaxed);
                        if count == 0 {
                            reply[1] = 32;
                            reply[8..12]
                                .copy_from_slice(&incr_atom.load(Ordering::Relaxed).to_ne_bytes());
                            reply[16..20].copy_from_slice(&1u32.to_ne_bytes());
                            reply[4..8].copy_from_slice(&1u32.to_ne_bytes());
                            stream.write_all(&reply).unwrap();
                            stream.write_all(&65536u32.to_ne_bytes()).unwrap();
                            if let Some(delay) = incr_delay {
                                std::thread::sleep(delay);
                                let event = property_notify(sequence, requestor_and_property);
                                stream.write_all(&event).unwrap();
                            }
                            continue;
                        }
                        if (1..=segments).contains(&count)
                            && let Some(delay) = incr_delay
                        {
                            reply[1] = 8;
                            reply[4..8].copy_from_slice(&1u32.to_ne_bytes());
                            reply[8..12].copy_from_slice(&requestor_and_property[4..]);
                            reply[16..20].copy_from_slice(&4u32.to_ne_bytes());
                            if count < segments {
                                std::thread::sleep(delay);
                            }
                            let event = property_notify(sequence, requestor_and_property);
                            // The reader can give up and leave.
                            for bytes in [&reply[..], b"text", &event[..]] {
                                if stream.write_all(bytes).is_err() {
                                    return;
                                }
                            }
                            continue;
                        }
                    }
                    CONVERT_SELECTION_REQUEST if incr_delay.is_some() => {
                        requestor_and_property[..4].copy_from_slice(&body[..4]);
                        requestor_and_property[4..].copy_from_slice(&body[12..16]);
                        reply[0] = SELECTION_NOTIFY_EVENT;
                        reply[8..24].copy_from_slice(&body[..16]);
                    }
                    QUERY_EXTENSION_REQUEST
                    | GET_SELECTION_OWNER_REQUEST
                    | GET_INPUT_FOCUS_REQUEST => {}
                    INTERN_ATOM_REQUEST => {
                        reply[8..12].copy_from_slice(&u32::from(sequence).to_ne_bytes())
                    }
                    DESTROY_WINDOW_REQUEST => {
                        reply[0] = DESTROY_NOTIFY_EVENT;
                        reply[4..8].copy_from_slice(&body);
                        reply[8..12].copy_from_slice(&body);
                    }
                    _ => continue,
                }
                stream.write_all(&reply).unwrap();
            }
        }
    }

    #[test]
    fn read_selection_notify_starts_incr_from_deleted_reply() {
        let guard = CLIPBOARD_TEST.lock();
        let mock = MockX11::new();
        let clipboard = Clipboard::new(&mock.display).unwrap();
        mock.incr_atom
            .store(clipboard.inner.atoms.INCR, Ordering::Relaxed);
        let mut using_incr = false;
        let mut incr_data = Vec::new();
        let result = clipboard.inner.handle_read_selection_notify(
            &clipboard.inner.server,
            &mut using_incr,
            &mut incr_data,
            SelectionNotifyEvent {
                response_type: SELECTION_NOTIFY_EVENT,
                sequence: 0,
                time: 0,
                requestor: clipboard.inner.server.win_id,
                selection: clipboard.inner.atoms.CLIPBOARD,
                target: clipboard.inner.atoms.UTF8_STRING,
                property: clipboard.inner.atoms.UTF8_STRING,
            },
        );
        assert!(matches!(result.unwrap(), ReadSelNotifyResult::IncrStarted));
        assert!(using_incr);
        assert!(incr_data.capacity() >= 65536);
        assert_eq!(mock.get_property_count.load(Ordering::Relaxed), 1);
        drop(clipboard);
        drop(guard);
        wait_for_clipboard_handovers();
    }

    #[test]
    fn incr_read_outlasts_its_deadline_while_segments_arrive() {
        let guard = CLIPBOARD_TEST.lock();
        let mock = MockX11::new();
        let clipboard = Clipboard::new(&mock.display).unwrap();
        let owner = MockX11::with_incr_delay(Some(Duration::from_secs(1)));
        owner
            .incr_atom
            .store(clipboard.inner.atoms.INCR, Ordering::Relaxed);
        let reader = XContext::new(&owner.display).unwrap();

        let data = clipboard
            .inner
            .read_single(
                &reader,
                ClipboardKind::Standard,
                clipboard.inner.atoms.UTF8_STRING,
                Instant::now() + Duration::from_millis(500),
            )
            .unwrap();

        assert_eq!(data.bytes, b"text");
        drop(clipboard);
        drop(guard);
        wait_for_clipboard_handovers();
    }

    /// Pastes from an owner that sends `segments` of four bytes, through a reader with the given
    /// limits.
    fn paste_segments(
        delay: Duration,
        segments: usize,
        time_limit: Duration,
        max_bytes: usize,
    ) -> Result<ClipboardData> {
        let guard = CLIPBOARD_TEST.lock();
        let mock = MockX11::new();
        let clipboard = Clipboard::new(&mock.display).unwrap();
        let owner = MockX11::with_incr_segments(Some(delay), segments);
        owner
            .incr_atom
            .store(clipboard.inner.atoms.INCR, Ordering::Relaxed);
        let mut reader = XContext::new(&owner.display).unwrap();
        reader.paste_ends = Instant::now() + time_limit;
        reader.paste_max_bytes = max_bytes;

        let data = clipboard.inner.read_single(
            &reader,
            ClipboardKind::Standard,
            clipboard.inner.atoms.UTF8_STRING,
            Instant::now() + LONG_TIMEOUT_DUR,
        );

        drop(clipboard);
        drop(guard);
        wait_for_clipboard_handovers();
        data
    }

    #[test]
    fn incr_read_gives_up_on_an_owner_that_never_finishes() {
        let pause = Duration::from_millis(10);
        let limit = Duration::from_millis(500);
        let error = paste_segments(pause, 500, limit, CLIPBOARD_MAX_BYTES).unwrap_err();
        assert!(error.to_string().contains("in time"), "{error}");
    }

    #[test]
    fn incr_read_takes_no_more_than_the_byte_limit() {
        for (segments, accepted) in [(3, true), (4, false)] {
            let data = paste_segments(Duration::ZERO, segments, TRANSFER_TIME_LIMIT, 12);
            assert_eq!(data.is_ok(), accepted, "{segments} segments");
        }
    }

    #[test]
    fn a_frozen_owner_is_waited_for_once() {
        let guard = CLIPBOARD_TEST.lock();
        let mock = MockX11::new();
        let clipboard = Clipboard::new(&mock.display).unwrap();
        let start = Instant::now();

        let preferences = ClipboardImagePreferences::new(&[]);
        let item = clipboard.get_any(ClipboardKind::Primary, &preferences);

        assert!(item.is_err());
        let waited = start.elapsed();
        assert!(waited < LONG_TIMEOUT_DUR * 3 / 2, "waited {waited:?}");
        drop(clipboard);
        drop(guard);
        wait_for_clipboard_handovers();
    }

    fn wait_until(done: impl Fn() -> bool) {
        let deadline = Instant::now() + LONG_TIMEOUT_DUR;
        while !done() {
            assert!(Instant::now() < deadline, "clipboard worker did not finish");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn reconnect_after_server_disconnect_creates_live_clipboard() {
        let guard = CLIPBOARD_TEST.lock();
        let server_a = MockX11::new();
        let cb_a = Clipboard::new(&server_a.display).unwrap();
        let initial_refs = Arc::strong_count(&cb_a.inner);
        let server_b = MockX11::new();
        server_a.disconnect();
        wait_until(|| {
            cb_a.inner.serve_stopped.load(Ordering::Acquire)
                && Arc::strong_count(&cb_a.inner) < initial_refs
        });
        drop(cb_a);

        let cb_b = Clipboard::new(&server_b.display).unwrap();
        assert_eq!(cb_b.inner.display, server_b.display);
        assert!(!cb_b.inner.serve_stopped.load(Ordering::Acquire));
        let item = ClipboardItem::new_string("ok".into());
        cb_b.set(&item, ClipboardKind::Standard, WaitConfig::None)
            .unwrap();
        drop(cb_b);
        drop(guard);
        wait_for_clipboard_handovers();
    }

    #[test]
    fn reconnect_reaps_finished_clipboard_handovers() {
        let guard = CLIPBOARD_TEST.lock();
        let mut clipboard = Clipboard::new(&MockX11::new().display).unwrap();
        for _ in 0..2 {
            drop(clipboard);
            wait_until(|| {
                let handovers = HANDOVERS.lock();
                !handovers.is_empty() && handovers.iter().all(JoinHandle::is_finished)
            });
            clipboard = Clipboard::new(&MockX11::new().display).unwrap();
            assert!(HANDOVERS.lock().is_empty());
        }
        drop(clipboard);
        drop(guard);
        wait_for_clipboard_handovers();
    }

    #[test]
    fn waiting_for_readable_preserves_the_pending_byte() {
        use std::io::{Read, Write};
        use std::os::unix::net::UnixStream;

        let (mut reader, mut writer) = UnixStream::pair().unwrap();
        let fd = reader.as_raw_fd();
        assert!(!wait_for_readable(fd, Instant::now() + Duration::from_millis(1)).unwrap());

        writer.write_all(b"x").unwrap();
        assert!(wait_for_readable(fd, Instant::now() + LONG_TIMEOUT_DUR).unwrap());
        let mut byte = [0];
        reader.read_exact(&mut byte).unwrap();
        assert_eq!(&byte, b"x");
    }

    #[test]
    fn late_targets_reply_does_not_finish_the_text_request() {
        let window = 1;
        let selection = 2;
        let targets = 3;
        let text = 4;
        let property = 5;
        let reply = |target, property| SelectionNotifyEvent {
            response_type: SELECTION_NOTIFY_EVENT,
            requestor: window,
            selection,
            target,
            property,
            ..Default::default()
        };
        let for_text = |event| is_selection_reply(&event, window, selection, text);

        assert!(!for_text(reply(targets, targets)));
        assert!(!for_text(reply(targets, NONE)));
        assert!(for_text(reply(text, property)));
        assert!(for_text(reply(text, NONE)));
        assert!(!for_text(SelectionNotifyEvent {
            requestor: window + 1,
            ..reply(text, property)
        }));
        assert!(!for_text(SelectionNotifyEvent {
            selection: selection + 1,
            ..reply(text, NONE)
        }));
    }

    #[test]
    fn advertised_images_find_known_and_preferred_atoms_past_the_lookup_limit() {
        let preferred = ImageFormat::from_mime_type("image/jxl").unwrap();
        let preferences = ClipboardImagePreferences::new(&[preferred.clone(), ImageFormat::BMP]);
        let known = [
            (1, ImageFormat::JPEG),
            (2, ImageFormat::JPEG),
            (3, preferred.clone()),
        ];
        let mut targets = vec![4, 5, 1000, 1000];
        targets.extend(1001..1000 + MAX_UNKNOWN_TARGET_NAMES as Atom);
        targets.extend([3000, 2, 1, 3, 2]);
        let mut lookups = Vec::new();
        let (candidates, utf8_aliases) = advertised_formats(
            &targets,
            known.into_iter().collect(),
            &TextFormats {
                utf8: &[4],
                fallback: &[],
            },
            &[5],
            &preferences,
            |atom| {
                lookups.push(atom);
                Some(move || match atom {
                    1000 => Some(b"image/JPG; quality=high".to_vec()),
                    1001 => Some(b"image/custom-z".to_vec()),
                    1002 => Some(b"image/custom-a".to_vec()),
                    1003 => Some(b"image/x-MS-bmp".to_vec()),
                    _ => None,
                })
            },
        );
        assert!(utf8_aliases.is_empty());
        assert_eq!(
            lookups,
            (1000..1000 + MAX_UNKNOWN_TARGET_NAMES as Atom).collect::<Vec<_>>()
        );
        assert_eq!(
            candidates,
            [
                (3, preferred),
                (1003, ImageFormat::BMP),
                (1000, ImageFormat::JPEG),
                (2, ImageFormat::JPEG),
                (1, ImageFormat::JPEG),
                (1001, ImageFormat::from_mime_type("image/custom-z").unwrap()),
                (1002, ImageFormat::from_mime_type("image/custom-a").unwrap()),
            ]
        );
    }

    #[test]
    #[ignore = "requires an X11 display"]
    fn stale_selection_clear_does_not_discard_reclaimed_selection() {
        use x11rb::protocol::xproto::{DESTROY_NOTIFY_EVENT, DestroyNotifyEvent};

        let display = std::env::var("DISPLAY").unwrap();
        let other = XContext::new(&display).unwrap();
        for reclaim in [true, false] {
            let mut inner = Inner::new(&display).unwrap();
            let server = &inner.server;
            let selection = server
                .conn
                .intern_atom(false, b"_GPUI_TEST_RECLAIM")
                .unwrap()
                .reply()
                .unwrap()
                .atom;
            inner.atoms.CLIPBOARD = selection;
            let kind = inner.kind_of(selection).unwrap();
            let copy = || {
                inner.write(Vec::new(), kind, WaitConfig::None).unwrap();
                assert!(inner.is_owner(kind).unwrap());
            };
            copy();
            other
                .conn
                .set_selection_owner(other.win_id, selection, Time::CURRENT_TIME)
                .unwrap()
                .check()
                .unwrap();
            if reclaim {
                copy();
            }

            // Stop the loop after the queued SelectionClear without destroying the owner.
            server
                .conn
                .send_event(
                    false,
                    server.win_id,
                    EventMask::NO_EVENT,
                    DestroyNotifyEvent {
                        response_type: DESTROY_NOTIFY_EVENT,
                        sequence: 0,
                        event: server.win_id,
                        window: server.win_id,
                    },
                )
                .unwrap()
                .check()
                .unwrap();
            let inner = Arc::new(inner);
            serve_requests(inner.clone()).unwrap();
            assert_eq!(inner.clipboard.data.read().is_some(), reclaim);
        }
    }

    #[test]
    fn declined_and_empty_images_retry_before_text() {
        let images = [
            (1, ImageFormat::PNG),
            (2, ImageFormat::JPEG),
            (3, ImageFormat::GIF),
        ];
        let deadline = Instant::now() + LONG_TIMEOUT_DUR;
        let mut attempts = Vec::new();
        let result = read_representations(
            &images,
            &TextFormats {
                utf8: &[4],
                fallback: &[],
            },
            &[],
            Some(&[4, 3, 2, 1]),
            deadline,
            |target, attempt_deadline| {
                assert_eq!(deadline, attempt_deadline);
                attempts.push(target);
                match target {
                    1 | 4 => Err(Error::ContentNotAvailable),
                    2 => Ok(ClipboardData {
                        bytes: Vec::new(),
                        format: target,
                    }),
                    3 => Ok(ClipboardData {
                        bytes: vec![42],
                        format: target,
                    }),
                    _ => panic!("unexpected conversion to atom {target}"),
                }
            },
        )
        .unwrap();
        assert_eq!(attempts, [4, 1, 2, 3]);
        let ReadData::Image(image) = result else {
            panic!("expected an image");
        };
        assert_eq!(image.format, ImageFormat::GIF);
        assert_eq!(image.bytes, [42]);
    }

    #[test]
    #[ignore = "requires an isolated X11 display"]
    fn invalid_utf8_is_unavailable_but_the_same_string_bytes_are_valid() {
        let display = std::env::var("GPUI_TEST_ISOLATED_DISPLAY").unwrap();
        assert_eq!(std::env::var("DISPLAY").unwrap(), display);
        let owner = Clipboard::new(&display).unwrap();
        let reader = Inner::new(&display).unwrap();
        let requestor = XContext::new(&display).unwrap();
        let selection = ClipboardKind::Standard;
        let utf8 = reader.atoms.UTF8_STRING;
        let latin1 = reader.atoms.STRING;
        let data = [utf8, latin1]
            .into_iter()
            .map(|format| {
                ClipboardData {
                    bytes: b"caf\xe9".to_vec(),
                    format,
                }
                .into()
            })
            .collect();
        owner
            .inner
            .write(data, selection, WaitConfig::None)
            .unwrap();
        assert!(owner.is_owner(selection));
        let deadline = Instant::now() + LONG_TIMEOUT_DUR;
        assert!(matches!(
            reader.read_single(&requestor, selection, utf8, deadline),
            Err(Error::ContentNotAvailable)
        ));
        let fallback = reader
            .read_single(&requestor, selection, latin1, deadline)
            .unwrap();
        assert_eq!(fallback.format, latin1);
        assert_eq!(fallback.bytes, b"caf\xe9");
    }

    #[test]
    fn empty_images_fall_back_to_text_with_or_without_targets() {
        for advertised in [Some([2, 1].as_slice()), None] {
            let mut attempts = Vec::new();
            let result = read_representations(
                &[(1, ImageFormat::PNG)],
                &TextFormats {
                    utf8: &[2],
                    fallback: &[],
                },
                &[],
                advertised,
                Instant::now() + LONG_TIMEOUT_DUR,
                |target, _| {
                    attempts.push(target);
                    Ok(ClipboardData {
                        bytes: Vec::new(),
                        format: target,
                    })
                },
            )
            .unwrap();
            assert_eq!(attempts, [2, 1]);
            let ReadData::Text(data) = result else {
                panic!("expected text");
            };
            assert!(data.bytes.is_empty());
            assert_eq!(data.format, 2);
        }
    }

    #[test]
    fn pasted_utf8_uses_the_advertised_mime_atom() {
        let latin1 = Atom::from(AtomEnum::STRING);
        let known_text = TextFormats {
            utf8: &[1, 2, 3],
            fallback: &[latin1, 5, 6],
        };
        let utf8 = "Привет\r\nмир".as_bytes();
        for (mime, format, bytes, expected) in [
            ("text/plain; charset=UTF-8", 9, utf8, "Привет\nмир"),
            ("Text/Plain; Charset=\"utf-8\"", 9, utf8, "Привет\nмир"),
            ("text/plain; charset=UTF-8", latin1, &[0xe9], "é"),
        ] {
            let targets = [latin1, 7, 8, 9, 9];
            let (images, utf8_aliases) = advertised_formats(
                &targets,
                FxHashMap::default(),
                &known_text,
                &[],
                &ClipboardImagePreferences::new(&[]),
                |atom| {
                    Some(move || match atom {
                        7 => Some(b"text/html; charset=utf-8".to_vec()),
                        8 => Some(b"text/plain; charset=iso-8859-1".to_vec()),
                        9 => Some(mime.as_bytes().to_vec()),
                        _ => None,
                    })
                },
            );
            assert_eq!(utf8_aliases, [9]);
            let data = read_representations(
                &images,
                &known_text,
                &utf8_aliases,
                Some(&targets),
                Instant::now() + LONG_TIMEOUT_DUR,
                |target, _| {
                    assert_eq!(target, 9);
                    Ok(ClipboardData {
                        bytes: bytes.to_vec(),
                        format,
                    })
                },
            )
            .expect("владелец предлагает текст в UTF-8");
            let ReadData::Text(data) = data else {
                panic!("ожидался текст");
            };
            assert_eq!(data.into_text(latin1).unwrap(), expected);
        }
    }

    #[test]
    fn unusable_utf8_targets_fall_back_to_string_in_order() {
        let mut attempts = Vec::new();
        let result = read_representations(
            &[],
            &TextFormats {
                utf8: &[1, 2, 3],
                fallback: &[4, 5, 6],
            },
            &[9, 10, 11],
            Some(&[4, 9, 10, 11, 1]),
            Instant::now() + LONG_TIMEOUT_DUR,
            |target, _| {
                attempts.push(target);
                let (format, byte) = match target {
                    1 | 9 => return Err(Error::ContentNotAvailable),
                    10 => (10, 0xe9), // Невалидный UTF-8.
                    11 => (12, 42),   // Неизвестный тип ответа.
                    4 => (4, 0xe9),   // STRING в Latin-1.
                    _ => panic!("неожиданный формат {target}"),
                };
                Ok(ClipboardData {
                    bytes: vec![byte],
                    format,
                })
            },
        )
        .unwrap();
        assert_eq!(attempts, [1, 9, 10, 11, 4]);
        let ReadData::Text(data) = result else {
            panic!("ожидался текст");
        };
        assert_eq!(data.into_text(4).unwrap(), "é");
    }

    #[test]
    fn text_with_damaged_utf8_is_pasted_without_a_better_format() {
        let (utf8, latin1) = (1, Atom::from(AtomEnum::STRING));
        for (targets, expected) in [
            (&[utf8][..], "caf\u{fffd}!"),
            (&[latin1, utf8], "caf\u{e9}!"),
        ] {
            let data = read_representations(
                &[],
                &TextFormats {
                    utf8: &[utf8],
                    fallback: &[latin1],
                },
                &[],
                Some(targets),
                Instant::now() + LONG_TIMEOUT_DUR,
                |format, _| {
                    let bytes = b"caf\xe9!".to_vec();
                    Ok(ClipboardData { bytes, format })
                },
            );
            let Ok(ReadData::Text(data)) = data else {
                panic!("expected text");
            };
            assert_eq!(data.into_text(latin1).unwrap(), expected);
        }
    }

    #[test]
    fn pasted_text_has_unix_line_endings() {
        let (latin1, utf8) = (1, 2);
        for (format, bytes) in [
            (utf8, "é\r\nb\n\r\nc\r".as_bytes()),
            (latin1, b"\xe9\r\nb\n\r\nc\r"),
        ] {
            let data = ClipboardData {
                bytes: bytes.to_vec(),
                format,
            };
            assert_eq!(data.into_text(latin1).unwrap(), "é\nb\n\nc\r");
        }
    }

    #[test]
    fn exhausted_conversion_budget_does_not_probe_targets() {
        let result = read_representations(
            &[(1, ImageFormat::PNG)],
            &TextFormats {
                utf8: &[2],
                fallback: &[],
            },
            &[],
            Some(&[1, 2]),
            Instant::now(),
            |target, _| panic!("unexpected conversion to atom {target}"),
        );
        assert!(matches!(result, Err(Error::ContentNotAvailable)));
    }
}
