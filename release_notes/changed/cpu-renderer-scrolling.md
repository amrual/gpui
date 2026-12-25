gpui_renderer_cpu, gpui_platform_linux: Without a GPU, scroll small lists on X11,
and on one processor also large ones, by moving the pixels that stay the same and
drawing only the rest.
