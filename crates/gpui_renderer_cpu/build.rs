//! GPUI's scene API evolves independently of the software renderer. Probe the
//! workspace sources so optional primitives can be handled when available.
use std::fs;

fn source(file: &str) -> String {
    let path = format!("../gpui/src/{file}.rs");
    println!("cargo:rerun-if-changed={path}");
    fs::read_to_string(&path).unwrap_or_else(|error| panic!("cannot read {path}: {error}"))
}

fn capability(name: &str, available: bool) {
    println!("cargo:rustc-check-cfg=cfg({name})");
    if available {
        println!("cargo:rustc-cfg={name}");
    }
}

fn main() {
    // Match the reference shader's handling of translucent underlines and
    // borders that reach past the midpoint of a box.
    let shaders = "../gpui_renderer_wgpu/src/shaders.wgsl";
    println!("cargo:rerun-if-changed={shaders}");
    let wgsl = fs::read_to_string(shaders)
        .unwrap_or_else(|error| panic!("cannot read {shaders}: {error}"));
    capability(
        "gpui_double_underline_alpha",
        wgsl.contains("blend_color(input.color, alpha * input.color.a)"),
    );
    capability(
        "gpui_overlapping_borders",
        wgsl.contains("start_distance - end_distance"),
    );
    let scene = source("scene");
    capability(
        "gpui_frame_damage",
        scene.contains("mod damage;")
            && scene.contains("mod painted_frame;")
            && scene.contains("pub enum CornerCurve")
            && source("scene/painted_frame").contains("pub fn batches(")
            && {
                let atlas = source("atlas");
                atlas.contains("pub enum AtlasChanges") && atlas.contains("pub fn tile_filter(")
            },
    );
    capability("gpui_corner_curve", scene.contains("pub enum CornerCurve"));
    capability(
        "gpui_custom_passes",
        scene.contains("Customs(Range<usize>)"),
    );
    capability(
        "gpui_premultiplied_alpha",
        scene.contains("pub fn with_premultiplied_alpha("),
    );
    capability("gpui_changing_scene", scene.contains("mod changing_scene;"));
    let platform = source("platform");
    let headless = platform
        .split_once("pub trait PlatformHeadlessRenderer")
        .expect("GPUI must provide PlatformHeadlessRenderer")
        .1
        .split_once("\n}")
        .expect("unterminated PlatformHeadlessRenderer trait")
        .0;
    capability(
        "gpui_headless_effects",
        headless.contains("fn supports_backdrop_effects("),
    );
}
