// Modified by ibis inc. for ibisOffice (2026-12-07, GitHub issue #401): an atlas texture no tile uses is destroyed (`destroy()`) when it is let go, not left to the browser's garbage collection; the textures made and destroyed are counted.
// Modified by ibis inc. (ibisOffice K0120): a picture wider or taller than 128 px has a texture of its own, of its own size, freed when the picture goes;
// the graphics memory of the atlas is recorded by the region each tile takes, not by the whole texture.
use anyhow::{Context as _, Result};
use etagere::{BucketedAtlasAllocator, size2};
use gpui::{
    AtlasBackend, AtlasKey, AtlasState, AtlasTextureId, AtlasTextureKind, AtlasTextureList,
    AtlasTile, Bounds, DevicePixels, PlatformAtlas, Point, Size,
};
use parking_lot::Mutex;
use std::{borrow::Cow, ops, sync::Arc};

use crate::WgpuContext;

/// Modified by ibis inc.: glyphs rasterized by the browser's canvas (the web text system's canvas fonts) already carry the browser's own
/// contrast and gamma, so they must not go through the shader's `apply_contrast_and_gamma_correction` a second time (the text looked bold).
/// They are kept in textures of their own: a texture whose `AtlasTextureId::index` is at least this base is drawn by the pipeline without the
/// correction (`is_raw_coverage_texture`); the index inside the list is the index minus the base.
pub const RAW_COVERAGE_INDEX_BASE: u32 = 1 << 30;

/// Whether the texture holds coverage that is already corrected (see `RAW_COVERAGE_INDEX_BASE`).
pub fn is_raw_coverage_texture(id: AtlasTextureId) -> bool {
    id.kind == AtlasTextureKind::Monochrome && id.index >= RAW_COVERAGE_INDEX_BASE
}

/// The font ids of the web text system's canvas fonts carry the top bit (`CANVAS_FONT_BIT` of `gpui-pre-web`'s `text_system.rs`).
const CANVAS_FONT_BIT: usize = 1 << (usize::BITS - 1);

fn is_canvas_glyph(key: &AtlasKey) -> bool {
    matches!(key, AtlasKey::Glyph(params) if params.font_id.0 & CANVAS_FONT_BIT != 0 && key.texture_kind() == AtlasTextureKind::Monochrome)
}

fn device_size_to_etagere(size: Size<DevicePixels>) -> etagere::Size {
    size2(size.width.0, size.height.0)
}

fn etagere_point_to_device(point: etagere::Point) -> Point<DevicePixels> {
    Point {
        x: DevicePixels(point.x),
        y: DevicePixels(point.y),
    }
}

pub struct WgpuAtlas(Mutex<AtlasState<WgpuAtlasTextures>>);

struct PendingUpload {
    id: AtlasTextureId,
    bounds: Bounds<DevicePixels>,
    data: Vec<u8>,
}

struct WgpuAtlasTextures {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    max_texture_size: u32,
    color_texture_format: wgpu::TextureFormat,
    storage: WgpuAtlasStorage,
    pending_uploads: Vec<PendingUpload>,
    /// The glyph being inserted is a canvas glyph (set by `WgpuAtlas::get_or_insert_with` while it inserts).
    insert_raw_coverage: bool,
}

pub struct WgpuTextureInfo {
    pub view: wgpu::TextureView,
}

impl WgpuAtlas {
    pub fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        color_texture_format: wgpu::TextureFormat,
    ) -> Self {
        let max_texture_size = device.limits().max_texture_dimension_2d;
        WgpuAtlas(Mutex::new(AtlasState::new(WgpuAtlasTextures {
            device,
            queue,
            max_texture_size,
            color_texture_format,
            storage: WgpuAtlasStorage::default(),
            pending_uploads: Vec::new(),
            insert_raw_coverage: false,
        })))
    }

    pub fn from_context(context: &WgpuContext) -> Self {
        Self::new(
            context.device.clone(),
            context.queue.clone(),
            context.color_texture_format(),
        )
    }

    pub fn before_frame(&self) {
        let mut lock = self.0.lock();
        lock.backend.flush_uploads();
    }

    pub fn get_texture_info(&self, id: AtlasTextureId) -> WgpuTextureInfo {
        let lock = self.0.lock();
        let texture = &lock.backend.storage[id];
        WgpuTextureInfo {
            view: texture.view.clone(),
        }
    }

    /// Clears all cached textures and tiles, forcing them to be recreated.
    /// Use this for incremental recovery when the device is still valid.
    pub fn clear(&self) {
        self.0.lock().clear(|textures| {
            textures.storage = WgpuAtlasStorage::default();
            textures.pending_uploads.clear();
        });
    }

    /// Handles device lost by clearing all textures and cached tiles.
    /// The atlas will lazily recreate textures as needed on subsequent frames.
    pub fn handle_device_lost(&self, context: &WgpuContext) {
        self.0.lock().clear(|textures| {
            textures.device = context.device.clone();
            textures.queue = context.queue.clone();
            textures.color_texture_format = context.color_texture_format();
            textures.storage = WgpuAtlasStorage::default();
            textures.pending_uploads.clear();
        });
    }
}

/// Pictures wider or taller than this many pixels have a texture of their own (K0120); smaller ones, glyphs and icons share the atlas.
const DEDICATED_ABOVE: i32 = 128;

fn is_dedicated(kind: AtlasTextureKind, size: Size<DevicePixels>) -> bool {
    kind == AtlasTextureKind::Polychrome && (size.width.0 > DEDICATED_ABOVE || size.height.0 > DEDICATED_ABOVE)
}

impl PlatformAtlas for WgpuAtlas {
    fn get_or_insert_with<'a>(
        &self,
        key: AtlasKey,
        build: &mut dyn FnMut() -> Result<Option<(Size<DevicePixels>, Cow<'a, [u8]>)>>,
    ) -> Result<Option<AtlasTile>> {
        let mut lock = self.0.lock();
        lock.backend.insert_raw_coverage = is_canvas_glyph(&key);
        let tile = lock.get_or_insert_with(key, build);
        lock.backend.insert_raw_coverage = false;
        tile
    }

    fn remove(&self, key: &AtlasKey) {
        self.0.lock().remove(key);
    }
}

impl AtlasBackend for WgpuAtlasTextures {
    fn insert(
        &mut self,
        kind: AtlasTextureKind,
        size: Size<DevicePixels>,
        bytes: &[u8],
    ) -> Result<AtlasTile> {
        let raw = self.insert_raw_coverage && kind == AtlasTextureKind::Monochrome;
        let tile = self.allocate(size, kind, raw).context("failed to allocate")?;
        self.upload_texture(tile.texture_id, tile.bounds, bytes);
        Ok(tile)
    }

    fn remove(&mut self, tile: AtlasTile) {
        let id = tile.texture_id;
        let raw = is_raw_coverage_texture(id);
        let local = id.index as usize - if raw { RAW_COVERAGE_INDEX_BASE as usize } else { 0 };
        let list = if raw { &mut self.storage.raw_coverage_textures } else { &mut self.storage[id.kind] };
        let Some(texture_slot) = list.textures.get_mut(local) else {
            return;
        };

        if let Some(mut texture) = texture_slot.take() {
            texture.allocator.deallocate(tile.tile_id.into());
            texture.leases.remove(&tile.tile_id.0);
            texture.decrement_ref_count();
            if texture.is_unreferenced() {
                self.pending_uploads
                    .retain(|upload| upload.id != texture.id);
                list.free_list.push(local);
                // ibis (#401): given back at once; the browser's WebGPU does nothing when a texture is dropped, and keeps it until its garbage collection. The frames
                // already submitted that drew from it finish first (a destroyed texture is freed when the device is done with it).
                gpui::gpu_memory::destroyed("atlas", texture_bytes(&texture.texture));
                texture.texture.destroy();
            } else {
                *texture_slot = Some(texture);
            }
        }
    }
}

impl WgpuAtlasTextures {
    fn allocate(
        &mut self,
        size: Size<DevicePixels>,
        texture_kind: AtlasTextureKind,
        raw: bool,
    ) -> Option<AtlasTile> {
        // A picture of its own texture is not put in a texture that is shared (K0120).
        let dedicated = !raw && is_dedicated(texture_kind, size);
        if !dedicated {
            let textures = if raw { &mut self.storage.raw_coverage_textures } else { &mut self.storage[texture_kind] };

            if let Some(tile) = textures
                .iter_mut()
                .rev()
                .find_map(|texture| texture.allocate(size))
            {
                return Some(tile);
            }
        }

        let texture = self.push_texture(size, texture_kind, raw, dedicated);
        texture.allocate(size)
    }

    fn push_texture(
        &mut self,
        min_size: Size<DevicePixels>,
        kind: AtlasTextureKind,
        raw: bool,
        dedicated: bool,
    ) -> &mut WgpuAtlasTexture {
        const DEFAULT_ATLAS_SIZE: Size<DevicePixels> = Size {
            width: DevicePixels(1024),
            height: DevicePixels(1024),
        };
        let max_texture_size = self.max_texture_size as i32;
        let max_atlas_size = Size {
            width: DevicePixels(max_texture_size),
            height: DevicePixels(max_texture_size),
        };

        // A shared texture is at least 1024 x 1024; a picture's own is the picture's size, as it is (K0120).
        let size = if dedicated { min_size.min(&max_atlas_size) } else { min_size.min(&max_atlas_size).max(&DEFAULT_ATLAS_SIZE) };
        let format = match kind {
            AtlasTextureKind::Monochrome => wgpu::TextureFormat::R8Unorm,
            AtlasTextureKind::Subpixel | AtlasTextureKind::Polychrome => self.color_texture_format,
        };

        // gpu-destroy: `remove` destroys a texture no tile uses any more; a cleared atlas's go with the device.
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("atlas"),
            size: wgpu::Extent3d {
                width: size.width.0 as u32,
                height: size.height.0 as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        gpui::gpu_memory::made("atlas", texture_bytes(&texture));

        let texture_list = if raw { &mut self.storage.raw_coverage_textures } else { &mut self.storage[kind] };
        let index = texture_list.free_list.pop();

        let atlas_texture = WgpuAtlasTexture {
            id: AtlasTextureId {
                index: index.unwrap_or(texture_list.textures.len()) as u32 + if raw { RAW_COVERAGE_INDEX_BASE } else { 0 },
                kind,
            },
            allocator: BucketedAtlasAllocator::new(device_size_to_etagere(size)),
            format,
            texture,
            view,
            live_atlas_keys: 0,
            dedicated,
            leases: std::collections::HashMap::new(),
        };

        if let Some(ix) = index {
            texture_list.textures[ix] = Some(atlas_texture);
            texture_list
                .textures
                .get_mut(ix)
                .and_then(|t| t.as_mut())
                .expect("texture must exist")
        } else {
            texture_list.textures.push(Some(atlas_texture));
            texture_list
                .textures
                .last_mut()
                .and_then(|t| t.as_mut())
                .expect("texture must exist")
        }
    }

    fn upload_texture(&mut self, id: AtlasTextureId, bounds: Bounds<DevicePixels>, bytes: &[u8]) {
        let data = self
            .storage
            .get(id)
            .map(|texture| swizzle_upload_data(bytes, texture.format))
            .unwrap_or_else(|| bytes.to_vec());

        self.pending_uploads
            .push(PendingUpload { id, bounds, data });
    }

    fn flush_uploads(&mut self) {
        for upload in self.pending_uploads.drain(..) {
            let Some(texture) = self.storage.get(upload.id) else {
                continue;
            };
            let bytes_per_pixel = texture.bytes_per_pixel();

            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: upload.bounds.origin.x.0 as u32,
                        y: upload.bounds.origin.y.0 as u32,
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                &upload.data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(upload.bounds.size.width.0 as u32 * bytes_per_pixel as u32),
                    rows_per_image: None,
                },
                wgpu::Extent3d {
                    width: upload.bounds.size.width.0 as u32,
                    height: upload.bounds.size.height.0 as u32,
                    depth_or_array_layers: 1,
                },
            );
        }
    }
}

#[derive(Default)]
struct WgpuAtlasStorage {
    monochrome_textures: AtlasTextureList<WgpuAtlasTexture>,
    subpixel_textures: AtlasTextureList<WgpuAtlasTexture>,
    polychrome_textures: AtlasTextureList<WgpuAtlasTexture>,
    /// Monochrome textures of canvas glyphs (see `RAW_COVERAGE_INDEX_BASE`).
    raw_coverage_textures: AtlasTextureList<WgpuAtlasTexture>,
}

impl ops::Index<AtlasTextureKind> for WgpuAtlasStorage {
    type Output = AtlasTextureList<WgpuAtlasTexture>;
    fn index(&self, kind: AtlasTextureKind) -> &Self::Output {
        match kind {
            AtlasTextureKind::Monochrome => &self.monochrome_textures,
            AtlasTextureKind::Subpixel => &self.subpixel_textures,
            AtlasTextureKind::Polychrome => &self.polychrome_textures,
        }
    }
}

impl ops::IndexMut<AtlasTextureKind> for WgpuAtlasStorage {
    fn index_mut(&mut self, kind: AtlasTextureKind) -> &mut Self::Output {
        match kind {
            AtlasTextureKind::Monochrome => &mut self.monochrome_textures,
            AtlasTextureKind::Subpixel => &mut self.subpixel_textures,
            AtlasTextureKind::Polychrome => &mut self.polychrome_textures,
        }
    }
}

impl WgpuAtlasStorage {
    fn list_of(&self, id: AtlasTextureId) -> (&AtlasTextureList<WgpuAtlasTexture>, usize) {
        if is_raw_coverage_texture(id) {
            (&self.raw_coverage_textures, (id.index - RAW_COVERAGE_INDEX_BASE) as usize)
        } else {
            (&self[id.kind], id.index as usize)
        }
    }

    fn get(&self, id: AtlasTextureId) -> Option<&WgpuAtlasTexture> {
        let (list, index) = self.list_of(id);
        list.textures.get(index).and_then(|t| t.as_ref())
    }
}

impl ops::Index<AtlasTextureId> for WgpuAtlasStorage {
    type Output = WgpuAtlasTexture;
    fn index(&self, id: AtlasTextureId) -> &Self::Output {
        let (list, index) = self.list_of(id);
        list.textures[index].as_ref().expect("texture must exist")
    }
}

/// The bytes of a texture's one level (the atlas's textures have no mipmaps).
fn texture_bytes(texture: &wgpu::Texture) -> u64 {
    let per_pixel = texture.format().block_copy_size(None).unwrap_or(4);
    u64::from(texture.width()) * u64::from(texture.height()) * u64::from(per_pixel)
}

struct WgpuAtlasTexture {
    id: AtlasTextureId,
    allocator: BucketedAtlasAllocator,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    format: wgpu::TextureFormat,
    live_atlas_keys: u32,
    /// A picture's own texture (K0120): the size of the picture, it holds that one picture and no other, and it is freed with it.
    dedicated: bool,
    /// The graphics memory each tile takes (its region: width x height x the bytes of a pixel), recorded for the application (issue #323, K0120), by the tile's id.
    leases: std::collections::HashMap<u32, gpui::gpu_memory::Lease>,
}


impl WgpuAtlasTexture {
    fn allocate(&mut self, size: Size<DevicePixels>) -> Option<AtlasTile> {
        // A picture's own texture holds the one picture.
        if self.dedicated && self.live_atlas_keys > 0 {
            return None;
        }
        let allocation = self.allocator.allocate(device_size_to_etagere(size))?;
        let tile = AtlasTile {
            texture_id: self.id,
            tile_id: allocation.id.into(),
            padding: 0,
            bounds: Bounds {
                origin: etagere_point_to_device(allocation.rectangle.min),
                size,
            },
        };
        self.live_atlas_keys += 1;
        // The region the tile takes is the graphics memory recorded (a picture's own texture: the picture's bytes).
        let bytes = size.width.0.max(0) as usize * size.height.0.max(0) as usize * self.bytes_per_pixel() as usize;
        self.leases.insert(tile.tile_id.0, gpui::gpu_memory::lease(gpui::gpu_memory::Kind::Atlas, bytes));
        Some(tile)
    }

    fn bytes_per_pixel(&self) -> u8 {
        match self.format {
            wgpu::TextureFormat::R8Unorm => 1,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm => 4,
            _ => 4,
        }
    }

    fn decrement_ref_count(&mut self) {
        self.live_atlas_keys -= 1;
    }

    fn is_unreferenced(&self) -> bool {
        self.live_atlas_keys == 0
    }
}

fn swizzle_upload_data(bytes: &[u8], format: wgpu::TextureFormat) -> Vec<u8> {
    match format {
        wgpu::TextureFormat::Rgba8Unorm => {
            let mut data = bytes.to_vec();
            for pixel in data.chunks_exact_mut(4) {
                pixel.swap(0, 2);
            }
            data
        }
        _ => bytes.to_vec(),
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use gpui::block_on;
    use gpui::{ImageId, RenderImageParams};
    use std::sync::Arc;

    fn test_device_and_queue() -> anyhow::Result<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
        block_on(async {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::all(),
                flags: wgpu::InstanceFlags::default(),
                backend_options: wgpu::BackendOptions::default(),
                memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
                display: None,
            });
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::LowPower,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                })
                .await
                .map_err(|error| anyhow::anyhow!("failed to request adapter: {error}"))?;
            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some("wgpu_atlas_test_device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::downlevel_defaults()
                        .using_resolution(adapter.limits())
                        .using_alignment(adapter.limits()),
                    memory_hints: wgpu::MemoryHints::MemoryUsage,
                    trace: wgpu::Trace::Off,
                    experimental_features: wgpu::ExperimentalFeatures::disabled(),
                })
                .await
                .map_err(|error| anyhow::anyhow!("failed to request device: {error}"))?;
            Ok((Arc::new(device), Arc::new(queue)))
        })
    }

    #[test]
    fn only_monochrome_canvas_glyphs_are_raw_coverage() {
        use gpui::{FontId, GlyphId, RenderGlyphParams, px};
        let glyph = |font: usize, emoji: bool| {
            AtlasKey::Glyph(RenderGlyphParams {
                font_id: FontId(font),
                glyph_id: GlyphId(1),
                font_size: px(14.),
                subpixel_variant: Point::default(),
                scale_factor: 1.0,
                is_emoji: emoji,
                subpixel_rendering: false,
                dilation: 0,
            })
        };
        assert!(is_canvas_glyph(&glyph(CANVAS_FONT_BIT | 3, false)));
        assert!(!is_canvas_glyph(&glyph(3, false)), "the native text system's glyphs keep the correction");
        assert!(!is_canvas_glyph(&glyph(CANVAS_FONT_BIT | 3, true)), "colour glyphs are not monochrome");
        let id = |index, kind| AtlasTextureId { index, kind };
        assert!(is_raw_coverage_texture(id(RAW_COVERAGE_INDEX_BASE + 2, AtlasTextureKind::Monochrome)));
        assert!(!is_raw_coverage_texture(id(2, AtlasTextureKind::Monochrome)));
    }

    #[test]
    fn before_frame_skips_uploads_for_removed_texture() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;

        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);
        let key = AtlasKey::Image(RenderImageParams {
            image_id: ImageId(1),
            frame_index: 0,
        });
        let size = Size {
            width: DevicePixels(1),
            height: DevicePixels(1),
        };
        let mut build = || Ok(Some((size, Cow::Owned(vec![0, 0, 0, 255]))));

        // Regression test: before the fix, this panicked in flush_uploads
        atlas
            .get_or_insert_with(key.clone(), &mut build)?
            .expect("tile should be created");
        atlas.remove(&key);
        atlas.before_frame();
        Ok(())
    }

    #[test]
    fn remove_deallocates_tile_space_for_reuse() -> anyhow::Result<()> {
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);

        let small = Size {
            width: DevicePixels(64),
            height: DevicePixels(64),
        };
        // (Not more than 128 px: a bigger picture has its own texture, K0120.)
        let big = Size {
            width: DevicePixels(100),
            height: DevicePixels(100),
        };

        let make_key = |image_id: usize| {
            AtlasKey::Image(RenderImageParams {
                image_id: ImageId(image_id),
                frame_index: 0,
            })
        };
        let insert = |key: AtlasKey, size: Size<DevicePixels>| {
            let byte_count = (size.width.0 as usize) * (size.height.0 as usize) * 4;
            atlas
                .get_or_insert_with(key, &mut || {
                    Ok(Some((size, Cow::Owned(vec![0u8; byte_count]))))
                })
                .expect("allocation should succeed")
                .expect("callback returns Some")
        };

        let keeper_key = make_key(1);
        let big_key_a = make_key(2);
        let big_key_b = make_key(3);

        let keeper_tile = insert(keeper_key, small);
        let tile_a = insert(big_key_a.clone(), big);
        assert_eq!(keeper_tile.texture_id, tile_a.texture_id);

        atlas.remove(&big_key_a);
        let tile_b = insert(big_key_b, big);
        assert_eq!(tile_b.texture_id, keeper_tile.texture_id);
        Ok(())
    }

    #[test]
    fn swizzle_upload_data_preserves_bgra_uploads() {
        let input = vec![0x10, 0x20, 0x30, 0x40];
        assert_eq!(
            swizzle_upload_data(&input, wgpu::TextureFormat::Bgra8Unorm),
            input
        );
    }

    #[test]
    fn swizzle_upload_data_converts_bgra_to_rgba() {
        let input = vec![0x10, 0x20, 0x30, 0x40, 0xAA, 0xBB, 0xCC, 0xDD];
        assert_eq!(
            swizzle_upload_data(&input, wgpu::TextureFormat::Rgba8Unorm),
            vec![0x30, 0x20, 0x10, 0x40, 0xCC, 0xBB, 0xAA, 0xDD]
        );
    }

    /// K0120: a picture wider or taller than 128 px has a texture of its own, of its own size; smaller ones share the atlas; the memory is counted by the regions.
    #[test]
    fn a_picture_over_128_px_has_a_texture_of_its_own() -> anyhow::Result<()> {
        // (The graphics memory record is shared by the whole process: the atlas tests that change it run one at a time.)
        static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _lock = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let (device, queue) = test_device_and_queue()?;
        let atlas = WgpuAtlas::new(device, queue, wgpu::TextureFormat::Bgra8Unorm);
        let size = |w: i32, h: i32| Size { width: DevicePixels(w), height: DevicePixels(h) };
        let key = |i: usize| AtlasKey::Image(RenderImageParams { image_id: ImageId(i), frame_index: 0 });
        let insert = |i: usize, s: Size<DevicePixels>| {
            let n = (s.width.0 as usize) * (s.height.0 as usize) * 4;
            atlas.get_or_insert_with(key(i), &mut || Ok(Some((s, Cow::Owned(vec![0u8; n]))))).expect("allocation").expect("tile")
        };
        let before = gpui::gpu_memory::bytes_of(gpui::gpu_memory::Kind::Atlas);
        let small = insert(1, size(128, 128));
        let mut expected = 128 * 128 * 4;
        for (i, (w, h)) in [(129, 128), (128, 129), (129, 129), (1, 129), (129, 1), (300, 200)].into_iter().enumerate() {
            let tile = insert(10 + i, size(w, h));
            assert_ne!(tile.texture_id, small.texture_id, "{w} x {h} has a texture of its own");
            assert_eq!(tile.bounds.origin, Point { x: DevicePixels(0), y: DevicePixels(0) });
            expected += (w * h * 4) as usize;
            assert_eq!(gpui::gpu_memory::bytes_of(gpui::gpu_memory::Kind::Atlas) - before, expected);
        }
        atlas.remove(&key(15));
        expected -= 300 * 200 * 4;
        assert_eq!(gpui::gpu_memory::bytes_of(gpui::gpu_memory::Kind::Atlas) - before, expected);
        let again = insert(99, size(64, 64));
        assert_eq!(again.texture_id, small.texture_id, "a small picture goes to the shared texture");
        Ok(())
    }
}
