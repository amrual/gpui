//! System notifications over the XDG notifications D-Bus interface.
//!
//! A single task owns the connection to the session bus, and handles the app's requests and the
//! server's signals in order. All notifications share it: GNOME Shell lets only the connection
//! that posted a notification replace or close it, and removes it when that connection ends.

use gpui_util::collections::FxHashMap;
use std::cell::Cell;
use std::io;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::StreamExt as _;
use futures::channel::{mpsc, oneshot};
use futures::future::{Either, select};
use gpui::{
    BackgroundExecutor, ForegroundExecutor, SharedString, SystemNotification,
    SystemNotificationResponse, SystemNotificationResponses, Task,
};
use oo7::zbus::{self, Connection, MatchRule, Message, MessageStream, Variant, fdo, message};
use parking_lot::Mutex;

/// The bus name of the notification server, and the name of its interface.
const SERVER: &str = "org.freedesktop.Notifications";
const SERVER_PATH: &str = "/org/freedesktop/Notifications";
/// The bus itself, which tells when the server goes away.
const BUS: &str = "org.freedesktop.DBus";

/// The XDG action key invoked when the user activates the notification body
/// rather than a specific action button.
const DEFAULT_ACTION: &str = "default";

/// How long the server has to answer a call, as long as libdbus and GDBus wait by default.
const CALL_TIMEOUT: Duration = Duration::from_secs(25);

/// What the user chose, and the server's token that lets the app take the focus for it.
type Response = (SystemNotificationResponse, Option<String>);

/// The values given to `App::set_app_identity`.
#[derive(Clone)]
pub(crate) struct AppIdentity {
    pub(crate) identifier: String,
    pub(crate) name: String,
}

/// What the app posted with one tag.
struct TaggedPosts {
    /// The first post since this tag entry was created.
    first: u64,
    latest: u64,
    /// The post on screen, and the server's id for it.
    shown: Option<(u64, u32)>,
}

#[derive(Default)]
struct PostedNotifications {
    posts: u64,
    by_tag: FxHashMap<SharedString, TaggedPosts>,
}

impl PostedNotifications {
    /// Numbers a post. Called in the order that the app posts.
    fn begin(&mut self, tag: &SharedString) -> u64 {
        self.posts += 1;
        self.by_tag
            .entry(tag.clone())
            .or_insert(TaggedPosts {
                first: self.posts,
                latest: self.posts,
                shown: None,
            })
            .latest = self.posts;
        self.posts
    }

    /// Whether the app hasn't posted the tag again, or dismissed it.
    fn is_latest(&self, tag: &SharedString, post: u64) -> bool {
        self.by_tag
            .get(tag)
            .is_some_and(|posts| posts.latest == post)
    }

    /// The id that a notification with this tag has to replace.
    fn shown_id(&self, tag: &SharedString) -> Option<u32> {
        let (_, id) = self.by_tag.get(tag)?.shown?;
        Some(id)
    }

    /// Returns whether the app still wants the post, and didn't dismiss its tag meanwhile.
    fn record(&mut self, tag: &SharedString, post: u64, id: u32) -> bool {
        let Some(posts) = self.by_tag.get_mut(tag) else {
            return false;
        };
        if post < posts.first {
            return false;
        }
        posts.shown = Some((post, id));
        true
    }

    /// Forgets the tag, and returns the post on screen, if there is one, and its id.
    fn dismiss(&mut self, tag: &str) -> Option<(u64, u32)> {
        self.by_tag.remove(tag)?.shown
    }

    /// Returns whether the post was still on screen, and not replaced by a later one.
    fn finish(&mut self, tag: &SharedString, post: u64) -> bool {
        let Some(posts) = self.by_tag.get_mut(tag) else {
            return false;
        };
        let was_shown = posts.shown.take_if(|(shown, _)| *shown == post).is_some();
        // Keep the tag while a later post is on its way to the server.
        if posts.latest == post {
            match posts.shown {
                // This post failed, so the earlier one stays on screen.
                Some((shown, _)) => posts.latest = shown,
                None => {
                    self.by_tag.remove(tag);
                }
            }
        }
        was_shown
    }

    /// Forgets what is on screen, but not the posts on their way to the server.
    fn clear_shown(&mut self) {
        self.by_tag.retain(|_, posts| {
            let shown = posts.shown.take();
            shown.is_none_or(|(shown, _)| shown != posts.latest)
        });
    }
}

pub(crate) struct SystemNotificationState {
    posted: Arc<Mutex<PostedNotifications>>,
    /// Goes to the task that talks to the notification server. It is closed until the first post,
    /// so apps that never post a notification don't connect to the session bus.
    requests: mpsc::UnboundedSender<Request>,
    responses: SystemNotificationResponses<Response>,
    call_timeout: Duration,
    /// The token of the last response, and when the app got it.
    activation_token: Rc<Cell<Option<(String, Instant)>>>,
}

enum Request {
    Show(Post, NotifyArguments),
    /// The number of the post, and the server's id for it.
    Close(u64, u32, oneshot::Sender<()>),
}

struct Post {
    tag: SharedString,
    number: u64,
    /// The caller's action ids by the ones that the server gets.
    action_ids: FxHashMap<String, SharedString>,
    /// The server sends it right before the user's action.
    activation_token: Option<String>,
}

struct NotifyArguments {
    app_name: String,
    desktop_entry: Option<String>,
    summary: String,
    body: String,
    /// The id of each action, followed by its label.
    actions: Vec<String>,
}

impl NotifyArguments {
    fn message(&self, replaced: u32, capabilities: &[String]) -> zbus::Result<Message> {
        let icon = "";
        let desktop_entry = self.desktop_entry.as_deref();
        let hints = FxHashMap::from_iter(
            desktop_entry.map(|identifier| ("desktop-entry", Variant::from(identifier))),
        );
        // Leaves it to the server.
        let timeout = -1i32;
        method("Notify").build(&(
            &self.app_name,
            replaced,
            icon,
            &self.summary,
            plain_body(&self.body, capabilities),
            &self.actions,
            hints,
            timeout,
        ))
    }
}

impl SystemNotificationState {
    pub(crate) fn new() -> Self {
        Self {
            posted: Arc::default(),
            requests: mpsc::unbounded().0,
            responses: SystemNotificationResponses::default(),
            call_timeout: CALL_TIMEOUT,
            activation_token: Rc::default(),
        }
    }

    pub(crate) fn show(
        &mut self,
        executor: &BackgroundExecutor,
        app_identity: Option<&AppIdentity>,
        notification: SystemNotification,
    ) {
        let mut built = build_notification(app_identity, &notification);
        let mut action_ids = FxHashMap::default();
        for (index, action) in notification.actions.iter().enumerate() {
            let transport_id = format!("gpui-action-{index}");
            built.actions.push(transport_id.clone());
            built.actions.push(dbus_string(&action.label));
            action_ids.insert(transport_id, action.id.clone());
        }

        if self.requests.is_closed() {
            self.connect(executor);
        }
        let post = Post {
            number: self.posted.lock().begin(&notification.tag),
            tag: notification.tag,
            action_ids,
            activation_token: None,
        };
        self.requests
            .unbounded_send(Request::Show(post, built))
            .ok();
    }

    /// Starts the task that talks to the notification server. It ends with its connection, and
    /// what it posted is out of reach for the next one.
    fn connect(&mut self, executor: &BackgroundExecutor) {
        let (requests, pending_requests) = mpsc::unbounded();
        self.requests = requests;
        self.posted = Arc::default();
        let connection = ServerConnection::open(
            self.posted.clone(),
            self.responses.sender(),
            executor.clone(),
            self.call_timeout,
        );
        executor
            .spawn(async move {
                match connection.await {
                    Ok(connection) => connection.run(pending_requests).await,
                    Err(error) => log::warn!("failed to show system notifications: {error}"),
                }
            })
            .detach();
    }

    pub(crate) fn dismiss(&self, executor: &BackgroundExecutor, tag: &str) -> Task<()> {
        let Some((post, id)) = self.posted.lock().dismiss(tag) else {
            return Task::ready(());
        };
        let (closed_sender, closed) = oneshot::channel();
        self.requests
            .unbounded_send(Request::Close(post, id, closed_sender))
            .ok();
        executor.spawn(async move {
            closed.await.ok();
        })
    }

    pub(crate) fn on_response(
        &mut self,
        executor: &ForegroundExecutor,
        callback: Box<dyn FnMut(SystemNotificationResponse)>,
    ) {
        let activation_token = self.activation_token.clone();
        self.responses.set_callback(callback);
        self.responses
            .start_with(executor, move |(response, token)| {
                activation_token.set(token.map(|token| (token, Instant::now())));
                response
            });
    }

    /// Returns the token that lets a window take the focus, if the user has just clicked a
    /// notification. The app has a few seconds, in case it loads something before it shows the
    /// window.
    #[cfg_attr(not(any(feature = "wayland", feature = "x11")), allow(dead_code))]
    pub(crate) fn take_activation_token(&self) -> Option<String> {
        let (token, clicked_at) = self.activation_token.take()?;
        (clicked_at.elapsed() < Duration::from_secs(5)).then_some(token)
    }

    /// Acts as if the user had clicked a notification.
    #[cfg(test)]
    pub(crate) fn set_activation_token(&self, token: &str) {
        self.activation_token
            .set(Some((token.into(), Instant::now())));
    }
}

struct ServerConnection {
    posted: Arc<Mutex<PostedNotifications>>,
    response_sender: mpsc::UnboundedSender<Response>,
    connection: Connection,
    executor: BackgroundExecutor,
    call_timeout: Duration,
    /// Everything that arrives on the connection.
    messages: MessageStream,
    /// The connection that owns the server's name. A server that was replaced can still answer and
    /// send signals, and its ids mean nothing to the next one.
    server: Option<String>,
    /// The posts on screen by the server's id.
    shown: FxHashMap<u32, Post>,
}

impl ServerConnection {
    async fn open(
        posted: Arc<Mutex<PostedNotifications>>,
        response_sender: mpsc::UnboundedSender<Response>,
        executor: BackgroundExecutor,
        call_timeout: Duration,
    ) -> zbus::Result<Self> {
        let connection = Connection::session().await?;
        let messages = MessageStream::from(&connection);
        let signals = MatchRule::builder()
            .msg_type(message::Type::Signal)
            .interface(SERVER)
            .build()?;
        let server_changes = MatchRule::builder()
            .msg_type(message::Type::Signal)
            .sender(BUS)
            .interface(BUS)
            .member("NameOwnerChanged")
            .arg(0, SERVER)
            .build()?;
        let bus = fdo::DBusProxy::new(&connection).await?;
        bus.add_match_rule(signals).await?;
        bus.add_match_rule(server_changes).await?;
        // Fails while no server runs. The first post can start one.
        let server = bus.get_name_owner(SERVER.try_into()?).await.ok();
        Ok(Self {
            posted,
            response_sender,
            connection,
            executor,
            call_timeout,
            messages,
            server: server.map(|owner| owner.to_string()),
            shown: FxHashMap::default(),
        })
    }

    async fn run(mut self, mut requests: mpsc::UnboundedReceiver<Request>) {
        loop {
            match select(requests.next(), self.messages.next()).await {
                Either::Left((Some(Request::Show(post, arguments)), _)) => {
                    self.show(post, arguments).await;
                }
                Either::Left((Some(Request::Close(post, id, closed)), _)) => {
                    // The user or a new server can have closed it in the meantime.
                    let is_shown = self
                        .shown
                        .get(&id)
                        .is_some_and(|shown| shown.number == post);
                    if is_shown && let Err(error) = self.close(id).await {
                        log::warn!("failed to dismiss system notification: {error}");
                    }
                    closed.send(()).ok();
                }
                Either::Right((Some(Ok(message)), _)) => self.receive(&message),
                Either::Left((None, _)) | Either::Right(_) => return,
            }
        }
    }

    async fn show(&mut self, post: Post, arguments: NotifyArguments) {
        let id = match self.notify(&post, &arguments).await {
            Ok(Some(id)) => id,
            Ok(None) => return,
            Err(error) => {
                self.posted.lock().finish(&post.tag, post.number);
                log::warn!("failed to show system notification: {error}");
                return;
            }
        };
        if self.posted.lock().record(&post.tag, post.number, id) {
            self.shown.insert(id, post);
        } else {
            self.close(id).await.ok();
        }
    }

    /// Returns the server's id, or `None` if the app doesn't want the post anymore.
    async fn notify(
        &mut self,
        post: &Post,
        arguments: &NotifyArguments,
    ) -> zbus::Result<Option<u32>> {
        // Without an answer, `Notify` fails for the same reason.
        let capabilities: Vec<String> = self
            .call(method("GetCapabilities").build(&())?)
            .await
            .and_then(|reply| reply.body().deserialize())
            .unwrap_or_default();
        let replaced = {
            let posted = self.posted.lock();
            if !posted.is_latest(&post.tag, post.number) {
                return Ok(None);
            }
            posted.shown_id(&post.tag).unwrap_or(0)
        };
        let reply = self
            .call(arguments.message(replaced, &capabilities)?)
            .await?;
        if !self.is_from_server(&reply) {
            let error = io::Error::other("the notification server was replaced");
            return Err(error.into());
        }
        Ok(Some(reply.body().deserialize()?))
    }

    async fn close(&mut self, id: u32) -> zbus::Result<()> {
        self.call(method("CloseNotification").build(&id)?).await?;
        Ok(())
    }

    /// Returns the reply to `call`, after handling the signals that the server sent before it.
    async fn call(&mut self, call: Message) -> zbus::Result<Message> {
        self.connection.send(&call).await?;
        let serial = Some(call.primary_header().serial_num());
        // A server that hangs must not hold up what comes after this call.
        let mut timeout = self.executor.timer(self.call_timeout);
        loop {
            let next = select(self.messages.next(), &mut timeout).await;
            let message = match next {
                Either::Left((Some(message), _)) => message,
                Either::Left((None, _)) => break,
                Either::Right(_) => return Err(io::Error::from(io::ErrorKind::TimedOut).into()),
            };
            let message = message?;
            if message.header().reply_serial() != serial {
                self.receive(&message);
            } else if message.message_type() == message::Type::Error {
                return Err(message.into());
            } else {
                return Ok(message);
            }
        }
        Err(io::Error::from(io::ErrorKind::NotConnected).into())
    }

    fn is_from_server(&self, message: &Message) -> bool {
        let header = message.header();
        let sender = header.sender().map(|sender| sender.as_str());
        sender.is_some() && sender == self.server.as_deref()
    }

    fn receive(&mut self, message: &Message) {
        if let Some(server) = parse_new_server(message) {
            // The notifications of the last one went with it, and the next one gives their ids to
            // others.
            self.server = server;
            self.shown.clear();
            self.posted.lock().clear_shown();
            return;
        }
        if !self.is_from_server(message) {
            return;
        }
        let Some((id, answer)) = parse_answer(message) else {
            return;
        };
        if let Answer::ActivationToken(token) = answer {
            if let Some(post) = self.shown.get_mut(&id) {
                post.activation_token = Some(token);
            }
            return;
        }
        let Some(post) = self.shown.remove(&id) else {
            return;
        };
        // The app can have dismissed the notification in the meantime.
        if !self.posted.lock().finish(&post.tag, post.number) {
            return;
        }
        let Answer::Action(transport_id) = answer else {
            return;
        };
        let Some(action_id) = response_action_id(&transport_id, &post.action_ids) else {
            log::warn!("system notification returned unknown action {transport_id:?}");
            return;
        };
        let response = SystemNotificationResponse {
            tag: post.tag,
            action_id,
        };
        self.response_sender
            .unbounded_send((response, post.activation_token))
            .ok();
    }
}

fn method(name: &'static str) -> message::Builder<'static> {
    Message::method_call(SERVER_PATH, name)
        .destination(SERVER)
        .interface(SERVER)
}

/// Returns the connection that is the notification server from now on, if the bus says that this
/// changed. There is none after the server ended.
fn parse_new_server(signal: &Message) -> Option<Option<String>> {
    let header = signal.header();
    if header.sender()?.as_str() != BUS || header.member()?.as_str() != "NameOwnerChanged" {
        return None;
    }
    let (name, _, owner): (String, String, String) = signal.body().deserialize().ok()?;
    (name == SERVER).then(|| Some(owner).filter(|owner| !owner.is_empty()))
}

enum Answer {
    ActivationToken(String),
    Action(String),
    Closed,
}

/// Returns the id of the notification, and what the server says about it.
fn parse_answer(signal: &Message) -> Option<(u32, Answer)> {
    let body = signal.body();
    match signal.header().member()?.as_str() {
        "ActivationToken" => {
            let (id, token) = body.deserialize().ok()?;
            Some((id, Answer::ActivationToken(token)))
        }
        "ActionInvoked" => {
            let (id, transport_id) = body.deserialize().ok()?;
            Some((id, Answer::Action(transport_id)))
        }
        "NotificationClosed" => {
            let (id, _reason) = body.deserialize::<(u32, u32)>().ok()?;
            Some((id, Answer::Closed))
        }
        _ => None,
    }
}

/// Builds everything but the caller's action buttons.
fn build_notification(
    app_identity: Option<&AppIdentity>,
    notification: &SystemNotification,
) -> NotifyArguments {
    let set = |value: &String| (!value.is_empty()).then(|| value.clone());
    NotifyArguments {
        app_name: app_identity
            .and_then(|identity| set(&identity.name))
            .or_else(executable_name)
            .unwrap_or_default(),
        desktop_entry: app_identity.and_then(|identity| set(&identity.identifier)),
        summary: dbus_string(&notification.title),
        body: dbus_string(&notification.body),
        actions: vec![DEFAULT_ACTION.to_owned(), DEFAULT_ACTION.to_owned()],
    }
}

fn executable_name() -> Option<String> {
    let path = std::env::current_exe().ok()?;
    Some(path.file_name()?.to_string_lossy().into_owned())
}

/// D-Bus strings can't hold NUL bytes.
fn dbus_string(text: &str) -> String {
    text.replace('\0', " ")
}

/// Escapes `body` for servers that read it as markup, so that they show it as written.
/// <https://specifications.freedesktop.org/notification/latest/markup.html>
fn plain_body(body: &str, capabilities: &[String]) -> String {
    if capabilities.iter().any(|name| name == "body-markup") {
        body.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
    } else {
        body.to_owned()
    }
}

fn response_action_id(
    transport_id: &str,
    action_ids: &FxHashMap<String, SharedString>,
) -> Option<Option<SharedString>> {
    if transport_id == DEFAULT_ACTION {
        Some(None)
    } else {
        action_ids.get(transport_id).cloned().map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linux::LinuxPlatform;
    use futures::FutureExt as _;
    use gpui::{Platform as _, SystemNotificationAction, WindowingModes, WindowingRequest};
    use std::cell::RefCell;
    use std::pin::pin;

    #[test]
    fn body_is_escaped_only_for_servers_that_read_markup() {
        let body = "Tom &amp; Jerry <b>S01</b> <new";
        let plain = "body".to_string();
        let markup = "body-markup".to_string();

        assert_eq!(
            plain_body(body, &[plain.clone(), markup]),
            "Tom &amp;amp; Jerry &lt;b&gt;S01&lt;/b&gt; &lt;new"
        );
        assert_eq!(plain_body(body, &[plain]), body);
    }

    #[test]
    fn a_tag_posted_again_replaces_its_notification() {
        let mut posted = PostedNotifications::default();
        let tag = SharedString::from("chat");

        let first = posted.begin(&tag);
        assert!(posted.is_latest(&tag, first));
        assert_eq!(posted.shown_id(&tag), None);
        posted.record(&tag, first, 7);

        let second = posted.begin(&tag);
        assert_eq!(posted.shown_id(&tag), Some(7));
        posted.record(&tag, second, 7);

        // A click on this id is a click on the second post.
        assert!(!posted.finish(&tag, first));
        assert!(posted.finish(&tag, second));
        assert_eq!(posted.shown_id(&tag), None);
        assert!(posted.by_tag.is_empty());
    }

    #[test]
    fn a_late_post_does_not_replace_a_newer_one() {
        let mut posted = PostedNotifications::default();
        let tag = SharedString::from("chat");
        let other = SharedString::from("call");

        let first = posted.begin(&tag);
        let second = posted.begin(&tag);
        let unrelated = posted.begin(&other);

        assert!(posted.is_latest(&tag, second));
        posted.record(&tag, second, 7);
        assert!(!posted.is_latest(&tag, first));
        assert!(posted.is_latest(&other, unrelated));

        assert!(posted.finish(&tag, second));
        assert!(!posted.is_latest(&tag, first));
    }

    #[test]
    fn notification_text_has_no_nul_bytes() {
        let built = build_notification(
            None,
            &SystemNotification {
                tag: "chat".into(),
                title: "Al\0ice".into(),
                body: "Hel\0lo".into(),
                actions: Vec::new(),
            },
        );
        assert_eq!(
            (built.summary.as_str(), built.body.as_str()),
            ("Al ice", "Hel lo")
        );
    }

    #[test]
    fn notifications_name_the_desktop_entry_of_the_app() {
        let notification = SystemNotification {
            tag: "chat".into(),
            title: "Alice".into(),
            body: "Hello".into(),
            actions: Vec::new(),
        };
        let identity = AppIdentity {
            identifier: "com.example.Chat".to_string(),
            name: "Chat".to_string(),
        };

        let sent = |app_identity| {
            let built = build_notification(app_identity, &notification);
            let message = built.message(7, &[]).expect("valid arguments");
            let (app_name, replaced, _icon, title, body, actions, hints, _timeout): (
                String,
                u32,
                String,
                String,
                String,
                Vec<String>,
                FxHashMap<String, zbus::OwnedVariant>,
                i32,
            ) = message.body().deserialize().expect("what a server expects");
            assert_eq!((replaced, &*title, &*body), (7, "Alice", "Hello"));
            assert_eq!(actions, ["default", "default"]);
            (app_name, hints)
        };

        let (app_name, hints) = sent(Some(&identity));
        assert_eq!(app_name, "Chat");
        assert_eq!(hints.len(), 1);
        assert_eq!(*hints["desktop-entry"], Variant::from("com.example.Chat"));

        let (app_name, hints) = sent(None);
        assert!(app_name.starts_with("gpui_platform_linux"), "{app_name}");
        assert!(hints.is_empty());
    }

    #[test]
    fn caller_action_ids_do_not_collide_with_transport_action_ids() {
        let action_ids = FxHashMap::from_iter([
            ("gpui-action-0".to_string(), SharedString::from("default")),
            ("gpui-action-1".to_string(), SharedString::from("__closed")),
        ]);

        assert_eq!(response_action_id(DEFAULT_ACTION, &action_ids), Some(None));
        assert_eq!(
            response_action_id("gpui-action-0", &action_ids),
            Some(Some("default".into()))
        );
        assert_eq!(
            response_action_id("gpui-action-1", &action_ids),
            Some(Some("__closed".into()))
        );
        assert_eq!(response_action_id("unknown", &action_ids), None);
    }

    #[test]
    fn a_dismissed_tag_starts_over() {
        let mut posted = PostedNotifications::default();
        let tag = SharedString::from("chat");

        let shown = posted.begin(&tag);
        assert!(posted.record(&tag, shown, 7));
        let pending = posted.begin(&tag);
        assert_eq!(posted.dismiss(&tag), Some((shown, 7)));
        assert_eq!(posted.dismiss(&tag), None);

        // Neither the post on its way to the server nor the click on the earlier one counts.
        assert!(!posted.is_latest(&tag, pending));
        assert!(!posted.record(&tag, pending, 7));
        assert!(!posted.finish(&tag, shown));

        let next = posted.begin(&tag);
        assert_eq!(posted.shown_id(&tag), None);
        assert!(posted.record(&tag, next, 8));
    }

    #[test]
    fn a_post_from_before_dismiss_is_rejected_after_the_tag_is_reposted() {
        let mut posted = PostedNotifications::default();
        let tag = SharedString::from("chat");

        let first = posted.begin(&tag);
        assert!(posted.is_latest(&tag, first));
        assert_eq!(posted.dismiss(&tag), None);

        let second = posted.begin(&tag);
        assert!(posted.is_latest(&tag, second));

        // The worker for `first` finishes showing after the tag was dismissed and reposted.
        assert!(!posted.record(&tag, first, 7));
        assert_eq!(posted.shown_id(&tag), None);
        assert!(!posted.finish(&tag, first));

        // If `second` fails to show, the dismissed `first` post is not resurrected.
        assert!(!posted.finish(&tag, second));
        assert!(!posted.is_latest(&tag, first));
        assert_eq!(posted.shown_id(&tag), None);
        assert!(posted.by_tag.is_empty());

        // A repost after dismiss still records and finishes normally when it succeeds.
        let third = posted.begin(&tag);
        assert_eq!(posted.dismiss(&tag), None);
        let fourth = posted.begin(&tag);
        assert!(!posted.record(&tag, third, 8));
        assert_eq!(posted.shown_id(&tag), None);
        assert!(posted.record(&tag, fourth, 9));
        assert_eq!(posted.shown_id(&tag), Some(9));
        assert!(!posted.finish(&tag, third));
        assert!(posted.finish(&tag, fourth));
        assert!(posted.by_tag.is_empty());
    }

    #[test]
    fn a_pending_repost_without_dismiss_still_records_the_earlier_post() {
        let mut posted = PostedNotifications::default();
        let tag = SharedString::from("chat");

        let first = posted.begin(&tag);
        let second = posted.begin(&tag);

        // `first` finishes showing while `second` is queued without an intervening dismiss.
        assert!(posted.record(&tag, first, 7));
        assert_eq!(posted.shown_id(&tag), Some(7));

        // If `second` fails, the non-dismissed `first` notification stays active.
        assert!(!posted.finish(&tag, second));
        assert!(posted.is_latest(&tag, first));
        assert_eq!(posted.shown_id(&tag), Some(7));

        // A later repost replaces the live notification in place.
        let third = posted.begin(&tag);
        assert_eq!(posted.shown_id(&tag), Some(7));
        assert!(posted.record(&tag, third, 7));
        assert!(!posted.finish(&tag, first));
        assert!(posted.finish(&tag, third));
        assert!(posted.by_tag.is_empty());
    }

    const PRIVATE_BUS_ENV: &str = "GPUI_TEST_NOTIFICATION_BUS";

    /// The session bus is found in the environment, so this runs the test in a child process with
    /// a private one.
    #[expect(
        clippy::disallowed_methods,
        reason = "real D-Bus I/O requires a wall-clock timeout, not a GPUI scheduler timer"
    )]
    fn run_on_private_bus(test_name: &str, scenario: impl Future<Output = ()>) {
        if std::env::var_os(PRIVATE_BUS_ENV).is_some() {
            let timeout = async_io::Timer::after(std::time::Duration::from_secs(15));
            if let Either::Right(_) = async_io::block_on(select(pin!(scenario), timeout)) {
                panic!("timed out waiting for the notification server");
            }
            return;
        }
        let module = module_path!()
            .split_once("::")
            .map_or(module_path!(), |(_, module)| module);
        let output = gpui_util::new_std_command("dbus-run-session")
            .arg("--")
            .arg(std::env::current_exe().expect("current test executable"))
            .args(["--exact", &format!("{module}::{test_name}"), "--nocapture"])
            .env(PRIVATE_BUS_ENV, "1")
            .output()
            .expect("run the test on a private bus");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "stdout:\n{stdout}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stderr),
        );
    }

    #[derive(Debug, PartialEq)]
    enum ServerCall {
        Notify {
            title: String,
            replaces: u32,
        },
        Close(u32),
        /// A try to close what the app didn't post.
        Refused(u32),
    }

    fn notify(title: &str, replaces: u32) -> Option<ServerCall> {
        Some(ServerCall::Notify {
            title: title.into(),
            replaces,
        })
    }

    /// Like GNOME Shell, this lets only the connection that posted a notification replace it or
    /// close it. In both cases, the user clicks the notification at the last moment.
    struct Server {
        calls: mpsc::UnboundedSender<ServerCall>,
        /// Who posted the notifications, from the first id on.
        senders: Vec<String>,
        /// Makes the server wait before it answers a post with the title "Slow".
        slow_answer: Option<oneshot::Receiver<()>>,
    }

    impl Server {
        async fn start() -> (Connection, mpsc::UnboundedReceiver<ServerCall>) {
            Self::start_with(None).await
        }

        async fn start_with(
            slow_answer: Option<oneshot::Receiver<()>>,
        ) -> (Connection, mpsc::UnboundedReceiver<ServerCall>) {
            let (calls, received) = mpsc::unbounded();
            let server = Server {
                calls,
                senders: Vec::new(),
                slow_answer,
            };
            let connection = zbus::connection::Builder::session()
                .serve_at(SERVER_PATH, server)
                .name(SERVER)
                .build()
                .await
                .expect("serve notifications");
            (connection, received)
        }

        fn check_sender(&self, id: u32, header: &message::Header<'_>) -> fdo::Result<()> {
            let owner = self.senders.get(id as usize - 1).map(String::as_str);
            if owner == header.sender().map(|sender| sender.as_str()) {
                Ok(())
            } else {
                Err(fdo::Error::InvalidArgs("Invalid notification ID".into()))
            }
        }
    }

    #[zbus::interface(name = "org.freedesktop.Notifications", crate = "oo7::zbus")]
    impl Server {
        fn get_capabilities(&self) -> Vec<String> {
            Vec::new()
        }

        #[expect(clippy::too_many_arguments, reason = "the protocol defines them")]
        async fn notify(
            &mut self,
            #[zbus(header)] header: message::Header<'_>,
            #[zbus(connection)] connection: &Connection,
            _app_name: String,
            replaces: u32,
            _app_icon: String,
            title: String,
            _body: String,
            _actions: Vec<String>,
            _hints: FxHashMap<String, zbus::OwnedVariant>,
            _expire_timeout: i32,
        ) -> fdo::Result<u32> {
            let id = if replaces == 0 {
                let sender = header.sender().expect("the bus adds the sender");
                self.senders.push(sender.to_string());
                self.senders.len() as u32
            } else {
                self.check_sender(replaces, &header)?;
                emit(connection, "ActionInvoked", (replaces, "gpui-action-0")).await;
                replaces
            };
            let slow_answer = self.slow_answer.take_if(|_| title == "Slow");
            self.calls
                .unbounded_send(ServerCall::Notify { title, replaces })
                .ok();
            if let Some(answer) = slow_answer {
                answer.await.ok();
            }
            Ok(id)
        }

        async fn close_notification(
            &self,
            #[zbus(header)] header: message::Header<'_>,
            #[zbus(connection)] connection: &Connection,
            id: u32,
        ) -> fdo::Result<()> {
            if let Err(error) = self.check_sender(id, &header) {
                self.calls.unbounded_send(ServerCall::Refused(id)).ok();
                return Err(error);
            }
            emit(connection, "ActionInvoked", (id, "gpui-action-0")).await;
            self.calls.unbounded_send(ServerCall::Close(id)).ok();
            Ok(())
        }
    }

    async fn emit(server: &Connection, signal: &str, arguments: (u32, &str)) {
        server
            .emit_signal(None::<&str>, SERVER_PATH, SERVER, signal, &arguments)
            .await
            .expect("send the signal");
    }

    fn notification(tag: &'static str, title: &'static str) -> SystemNotification {
        SystemNotification {
            tag: tag.into(),
            title: title.into(),
            body: "Hello".into(),
            actions: vec![SystemNotificationAction {
                id: title.into(),
                label: "Reply".into(),
            }],
        }
    }

    #[test]
    fn dismissing_a_notification_closes_it_on_the_server() {
        let scenario = async {
            let platform = LinuxPlatform::new(WindowingModes::HEADLESS);
            let (_server, mut received) = Server::start().await;
            let show = |title| platform.show_system_notification(notification("chat", title));

            // The server may not have answered the post yet.
            show("Alice");
            assert_eq!(received.next().await, notify("Alice", 0));
            platform.dismiss_system_notification("chat").await;
            assert_eq!(received.next().await, Some(ServerCall::Close(1)));

            // The second post waits for the id of the first one.
            show("Bob");
            assert_eq!(received.next().await, notify("Bob", 0));
            show("Carol");
            assert_eq!(received.next().await, notify("Carol", 2));
            platform.dismiss_system_notification("chat").await;
            assert_eq!(received.next().await, Some(ServerCall::Close(2)));
        };
        run_on_private_bus(
            "dismissing_a_notification_closes_it_on_the_server",
            scenario,
        );
    }

    #[test]
    fn a_response_belongs_to_the_notification_that_was_on_screen() {
        let scenario = async {
            let platform = LinuxPlatform::new(WindowingModes::HEADLESS);
            let executor = platform.foreground_executor().background_executor();
            let mut notifications = SystemNotificationState::new();
            let mut responses = notifications.responses.take_receiver().expect("a receiver");
            let (server, mut received) = Server::start().await;
            let response = |action_id: &'static str, token: Option<&str>| {
                let response = SystemNotificationResponse {
                    tag: "chat".into(),
                    action_id: Some(action_id.into()),
                };
                Some((response, token.map(String::from)))
            };

            notifications.show(&executor, None, notification("chat", "Alice"));
            assert_eq!(received.next().await, notify("Alice", 0));
            notifications.show(&executor, None, notification("chat", "Bob"));
            assert_eq!(received.next().await, notify("Bob", 1));
            assert_eq!(responses.next().await, response("Alice", None));

            // Posts go out one after the other, so the answer to the second one is there.
            notifications.show(&executor, None, notification("call", "Carol"));
            assert_eq!(received.next().await, notify("Carol", 0));
            emit(&server, "ActivationToken", (1, "for Bob")).await;
            emit(&server, "ActivationToken", (2, "for Carol")).await;
            emit(&server, "ActionInvoked", (1, "gpui-action-0")).await;
            assert_eq!(responses.next().await, response("Bob", Some("for Bob")));

            // Nothing is left to replace.
            notifications.show(&executor, None, notification("chat", "Dave"));
            assert_eq!(received.next().await, notify("Dave", 0));

            // The click on the dismissed notification doesn't count.
            notifications.dismiss(&executor, "call").await;
            assert_eq!(
                received.next().now_or_never(),
                Some(Some(ServerCall::Close(2)))
            );
            emit(&server, "ActionInvoked", (3, "gpui-action-0")).await;
            assert_eq!(responses.next().await, response("Dave", None));
        };
        run_on_private_bus(
            "a_response_belongs_to_the_notification_that_was_on_screen",
            scenario,
        );
    }

    #[test]
    fn the_token_of_a_response_is_there_while_the_app_handles_it() {
        let platform = Rc::new(LinuxPlatform::new(WindowingModes::HEADLESS));
        platform.set_initial_windowing(WindowingRequest::Headless);
        let notifications = Rc::new(RefCell::new(SystemNotificationState::new()));
        let respond = |action_id: &'static str, token: Option<&str>| {
            let response = SystemNotificationResponse {
                tag: "chat".into(),
                action_id: Some(action_id.into()),
            };
            let sender = notifications.borrow().responses.sender();
            sender
                .unbounded_send((response, token.map(String::from)))
                .expect("send the response");
        };
        respond("show", Some("one"));
        respond("mark as read", Some("two"));
        respond("show", None);

        let tokens = Rc::new(RefCell::new(Vec::new()));
        platform.run(Box::new({
            let platform = platform.clone();
            let tokens = tokens.clone();
            move || {
                let callback = {
                    let platform = platform.clone();
                    let notifications = notifications.clone();
                    move |response: SystemNotificationResponse| {
                        if response.action_id.as_deref() == Some("show") {
                            let token = notifications.borrow().take_activation_token();
                            tokens.borrow_mut().push(token);
                        }
                        if tokens.borrow().len() == 2 {
                            platform.quit();
                        }
                    }
                };
                notifications
                    .borrow_mut()
                    .on_response(&platform.foreground_executor(), Box::new(callback));
            }
        }));
        assert_eq!(*tokens.borrow(), [Some("one".to_owned()), None]);
    }

    #[test]
    fn a_token_lasts_for_one_window_and_a_few_seconds() {
        let notifications = SystemNotificationState::new();
        notifications.set_activation_token("new");
        assert_eq!(notifications.take_activation_token(), Some("new".into()));
        assert_eq!(notifications.take_activation_token(), None);

        let clicked_at = Instant::now() - Duration::from_secs(60);
        let token = Some(("old".into(), clicked_at));
        notifications.activation_token.set(token);
        assert_eq!(notifications.take_activation_token(), None);
    }

    #[test]
    fn a_post_connects_again_after_the_connection_was_lost() {
        let scenario = async {
            let platform = LinuxPlatform::new(WindowingModes::HEADLESS);
            let executor = platform.foreground_executor().background_executor();
            let mut notifications = SystemNotificationState::new();
            let (_server, mut received) = Server::start().await;

            let mut connection = ServerConnection::open(
                notifications.posted.clone(),
                notifications.responses.sender(),
                executor.clone(),
                CALL_TIMEOUT,
            )
            .await
            .expect("connect to the bus");
            assert!(connection.close(1).await.is_err(), "nothing was posted");
            assert_eq!(received.next().await, Some(ServerCall::Refused(1)));
            let bus = connection.connection.clone();
            let (requests, pending_requests) = mpsc::unbounded();
            notifications.requests = requests;
            let ended = executor.spawn(connection.run(pending_requests));

            notifications.show(&executor, None, notification("chat", "Alice"));
            assert_eq!(received.next().await, notify("Alice", 0));
            notifications.show(&executor, None, notification("call", "Bob"));
            assert_eq!(received.next().await, notify("Bob", 0));
            bus.close().await.expect("close the connection");
            ended.await;

            // The server wouldn't let the new connection replace what the lost one posted.
            notifications.show(&executor, None, notification("chat", "Carol"));
            assert_eq!(received.next().await, notify("Carol", 0));
        };
        run_on_private_bus(
            "a_post_connects_again_after_the_connection_was_lost",
            scenario,
        );
    }

    #[test]
    fn a_restarted_server_gives_the_old_ids_to_new_notifications() {
        let scenario = async {
            let platform = LinuxPlatform::new(WindowingModes::HEADLESS);
            let show = |tag, title| platform.show_system_notification(notification(tag, title));
            let (server, mut received) = Server::start().await;
            show("chat", "Alice");
            assert_eq!(received.next().await, notify("Alice", 0));
            show("group", "Bob");
            assert_eq!(received.next().await, notify("Bob", 0));
            // This one is posted after the answers for the others arrived.
            show("news", "Zoe");
            assert_eq!(received.next().await, notify("Zoe", 0));
            server.close().await.expect("stop the server");

            let (_server, mut received) = Server::start().await;
            show("call", "Carol");
            assert_eq!(received.next().await, notify("Carol", 0));
            show("channel", "Dave");
            assert_eq!(received.next().await, notify("Dave", 0));

            // Carol has the id that Alice had, and Dave has the one that Bob had.
            platform.dismiss_system_notification("chat").await;
            show("group", "Eve");
            assert_eq!(received.next().await, notify("Eve", 0));

            // The new notifications can still be replaced and closed.
            show("call", "Frank");
            assert_eq!(received.next().await, notify("Frank", 1));
            platform.dismiss_system_notification("group").await;
            assert_eq!(received.next().await, Some(ServerCall::Close(3)));
        };
        run_on_private_bus(
            "a_restarted_server_gives_the_old_ids_to_new_notifications",
            scenario,
        );
    }

    #[test]
    fn a_replaced_server_does_not_answer_for_the_new_one() {
        let scenario = async {
            let platform = LinuxPlatform::new(WindowingModes::HEADLESS);
            let executor = platform.foreground_executor().background_executor();
            let mut notifications = SystemNotificationState::new();
            let mut responses = notifications.responses.take_receiver().expect("a receiver");
            let (old_server, mut received) = Server::start().await;
            notifications.show(&executor, None, notification("chat", "Alice"));
            assert_eq!(received.next().await, notify("Alice", 0));

            old_server.release_name(SERVER).await.expect("step down");
            let (_server, mut received) = Server::start().await;
            notifications.show(&executor, None, notification("call", "Bob"));
            assert_eq!(received.next().await, notify("Bob", 0));
            notifications.show(&executor, None, notification("group", "Carol"));
            assert_eq!(received.next().await, notify("Carol", 0));

            // The user clicks Alice, who is still on screen and has the id that Bob has now.
            emit(&old_server, "ActionInvoked", (1, "gpui-action-0")).await;
            notifications.show(&executor, None, notification("group", "Dave"));
            assert_eq!(received.next().await, notify("Dave", 2));
            notifications.dismiss(&executor, "call").await;
            assert_eq!(received.next().await, Some(ServerCall::Close(1)));

            let answered: Vec<_> = std::iter::from_fn(|| responses.next().now_or_never()?)
                .map(|(response, _)| response.tag)
                .collect();
            assert_eq!(answered, ["group"]);
        };
        run_on_private_bus(
            "a_replaced_server_does_not_answer_for_the_new_one",
            scenario,
        );
    }

    #[test]
    fn a_dismissal_for_a_replaced_server_does_not_reach_the_new_one() {
        let scenario = async {
            let platform = LinuxPlatform::new(WindowingModes::HEADLESS);
            let show = |tag, title| platform.show_system_notification(notification(tag, title));
            let (answer, slow_answer) = oneshot::channel();
            let (old_server, mut received) = Server::start_with(Some(slow_answer)).await;
            show("chat", "Alice");
            assert_eq!(received.next().await, notify("Alice", 0));
            show("news", "Zoe");
            assert_eq!(received.next().await, notify("Zoe", 0));
            show("group", "Slow");
            assert_eq!(received.next().await, notify("Slow", 0));
            // These wait until the old server answers. Bob gets the id on the new server that
            // Alice had on the old one.
            let zoe_dismissed = platform.dismiss_system_notification("news");
            show("call", "Bob");
            let alice_dismissed = platform.dismiss_system_notification("chat");

            old_server.release_name(SERVER).await.expect("step down");
            let (_server, mut received) = Server::start().await;
            answer.send(()).expect("the server waits");
            zoe_dismissed.await;
            alice_dismissed.await;

            // The id of the post that the old server answered too late can also be another
            // app's on the new one.
            assert_eq!(received.next().await, notify("Bob", 0));
            show("group", "Carol");
            assert_eq!(received.next().await, notify("Carol", 0));
        };
        run_on_private_bus(
            "a_dismissal_for_a_replaced_server_does_not_reach_the_new_one",
            scenario,
        );
    }

    #[test]
    fn a_server_that_does_not_answer_does_not_hold_up_later_posts() {
        let scenario = async {
            let platform = LinuxPlatform::new(WindowingModes::HEADLESS);
            let executor = platform.foreground_executor().background_executor();
            let mut notifications = SystemNotificationState::new();
            notifications.call_timeout = Duration::from_secs(1);
            let (_answer, slow_answer) = oneshot::channel();
            let (hung_server, mut received) = Server::start_with(Some(slow_answer)).await;

            notifications.show(&executor, None, notification("chat", "Slow"));
            assert_eq!(received.next().await, notify("Slow", 0));
            notifications.show(&executor, None, notification("call", "Bob"));

            hung_server.release_name(SERVER).await.expect("step down");
            let (_server, mut received) = Server::start().await;
            assert_eq!(received.next().await, notify("Bob", 0));
        };
        run_on_private_bus(
            "a_server_that_does_not_answer_does_not_hold_up_later_posts",
            scenario,
        );
    }

    #[test]
    fn desktop_entry_hint_is_set_from_app_id() {
        let notification = SystemNotification {
            tag: "test-tag".into(),
            title: "Title".into(),
            body: "Body".into(),
            actions: Vec::new(),
        };

        let identity = |identifier: &str| AppIdentity {
            identifier: identifier.into(),
            name: "Zed".into(),
        };
        let built = build_notification(Some(&identity("dev.zed.Zed")), &notification);
        assert_eq!(built.desktop_entry.as_deref(), Some("dev.zed.Zed"));
        assert_eq!(built.app_name, "Zed");

        let without_id = build_notification(None, &notification);
        assert_eq!(without_id.desktop_entry, None);

        let empty_id = build_notification(Some(&identity("")), &notification);
        assert_eq!(empty_id.desktop_entry, None);
    }
}
