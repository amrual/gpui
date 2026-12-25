#![doc = include_str!("../README.md")]

mod atlas;
mod blend;
mod cache;
mod canvas;
mod corner;
#[cfg(not(gpui_frame_damage))]
mod damage;
#[cfg(not(gpui_frame_damage))]
pub use damage::{DamageRegion, MAX_DAMAGE_REGIONS};
#[cfg(gpui_frame_damage)]
pub use gpui::{DamageRegion, MAX_DAMAGE_REGIONS};
mod frame;
mod glyph;
mod gradient;
#[cfg(any(test, feature = "headless-renderer"))]
mod headless;
mod image;
mod paint;
mod path;
mod quad;
mod renderer;
mod sample;
#[cfg(gpui_frame_damage)]
mod scroll;
mod shadow;
mod shape;
mod underline;

pub use atlas::CpuAtlas;
pub use canvas::Canvas;
#[cfg(any(test, feature = "headless-renderer"))]
pub use headless::CpuHeadlessRenderer;
pub use renderer::CpuRenderer;
