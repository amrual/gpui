gpui_platform_linux: Give up an X11 paste after 30 seconds or 256 MiB. Before, a
clipboard owner that never finished sending froze the app for good or used up its
memory.
