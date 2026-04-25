use crate::{
    meshing::{
        MeshData, VoxelLodSpec, build_chunk_mesh, build_voxel_lod_mesh, build_voxel_lod_tile_mesh,
        distance_for_projected_pixels,
    },
    world::{
        BlockId, CHUNK_HEIGHT, CHUNK_SIZE, Chunk, ChunkCoord, EditStore, REACH_DISTANCE,
        TerrainSampler, floor_div, local_block_pos, raycast_voxels, world_to_block,
    },
};
use bevy::{
    diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin},
    input::mouse::AccumulatedMouseMotion,
    prelude::*,
    render::render_resource::Face,
    tasks::{AsyncComputeTaskPool, Task},
    window::{CursorGrabMode, CursorOptions, PresentMode, WindowPlugin},
};
use futures_lite::future;
use std::collections::{HashMap, HashSet, VecDeque};

const NEAR_RADIUS_CHUNKS: i32 = 14;
const CHUNK_REQUESTS_PER_FRAME: usize = 5;
const CHUNK_UPLOADS_PER_FRAME: usize = 2;
const CHUNK_UPLOAD_QUAD_BUDGET: usize = 12_000;
const DIRTY_REMESHES_PER_FRAME: usize = 2;
const DIRTY_REMESH_QUAD_BUDGET: usize = 8_000;
const CACHED_CHUNK_RESTORES_PER_FRAME: usize = 10;
const CHUNK_CACHE_LIMIT: usize = 1_600;
const PREWARM_RADIUS_CHUNKS: i32 = 4;
const LOD_ANCHOR_STEP_CHUNKS: i32 = 10;
const LOD_TASKS_IN_FLIGHT: usize = 2;
const LOD_UPLOADS_PER_FRAME: usize = 2;
const LOD_UPLOAD_QUAD_BUDGET: usize = 18_000;
const LOD_TILE_SIZE_BLOCKS: i32 = 192;
const LOD_CACHE_LIMIT: usize = 384;
const LOD_STALE_DESPAWNS_PER_FRAME: usize = 12;
const LOD_TARGET_PIXEL_SIZE: f32 = 4.0;
const LOD_REFERENCE_VIEWPORT_HEIGHT: f32 = 1080.0;
const LOD_MAX_VISUAL_RADIUS_BLOCKS: i32 = 2_304;
const DEFAULT_FOV_Y: f32 = 75.0_f32.to_radians();
const PLAYER_HEIGHT: f32 = 1.8;
const PLAYER_HALF_WIDTH: f32 = 0.32;
const WALK_SPEED: f32 = 8.0;
const SPRINT_SPEED: f32 = 18.0;
const JUMP_SPEED: f32 = 9.2;
const GRAVITY: f32 = 28.0;
const MOUSE_SENSITIVITY: f32 = 0.0017;
const ANIMAL_HALF_WIDTH: f32 = 0.45;
const ANIMAL_PARENT_GROUND_OFFSET: f32 = 0.61;
const ANIMAL_MAX_STEP_UP: f32 = 0.95;

pub fn run() {
    App::new()
        .insert_resource(ClearColor(Color::srgb(0.54, 0.70, 0.94)))
        .insert_resource(TerrainSampler::default())
        .init_resource::<EditStore>()
        .init_resource::<LoadedWorld>()
        .init_resource::<ChunkMeshCache>()
        .init_resource::<RequestedChunks>()
        .init_resource::<PendingChunkTasks>()
        .init_resource::<PendingLodTasks>()
        .init_resource::<LodTerrainState>()
        .init_resource::<LodMeshCache>()
        .init_resource::<DirtyChunks>()
        .init_resource::<Hotbar>()
        .init_resource::<AnimalSpawnMemory>()
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "VoxelVista".to_string(),
                resolution: (1280, 720).into(),
                present_mode: PresentMode::AutoNoVsync,
                ..default()
            }),
            primary_cursor_options: Some(CursorOptions {
                visible: false,
                grab_mode: CursorGrabMode::Locked,
                ..default()
            }),
            ..default()
        }))
        .add_plugins(FrameTimeDiagnosticsPlugin::default())
        .add_systems(Startup, setup)
        .add_systems(
            Update,
            (
                capture_mouse,
                player_look,
                update_hotbar_selection,
                player_move,
                request_chunk_tasks,
                apply_chunk_tasks,
                request_lod_terrain_tasks,
                apply_lod_terrain_tasks,
                handle_interactions,
                remesh_dirty_chunks,
                spawn_animals_near_player,
                update_animals,
                update_day_night,
                update_ui,
            )
                .chain(),
        )
        .run();
}

pub fn headless_smoke_check() {
    let sampler = TerrainSampler::default();
    let mut edits = EditStore::default();
    let coord = ChunkCoord { x: 0, z: 0 };
    let chunk = Chunk::generate(coord, &sampler, &edits);
    let mesh = build_chunk_mesh(&chunk, &sampler);
    assert!(mesh.quad_count() > 0, "near chunk mesh should not be empty");
    edits.set(IVec3::new(1, sampler.height_at(1, 1) + 1, 1), BlockId::Wool);
    let edited = Chunk::generate(coord, &sampler, &edits);
    assert_eq!(
        edited.get_world(IVec3::new(1, sampler.height_at(1, 1) + 1, 1)),
        BlockId::Wool
    );
    let lod1 = build_voxel_lod_mesh(
        &sampler,
        coord,
        VoxelLodSpec {
            inner_radius_blocks: 192,
            outer_radius_blocks: 384,
            cell_size: 4,
            vertical_offset_centi: -6,
            fade_blocks: 48,
        },
    );
    let lod2 = build_voxel_lod_mesh(
        &sampler,
        coord,
        VoxelLodSpec {
            inner_radius_blocks: 640,
            outer_radius_blocks: 1_280,
            cell_size: 16,
            vertical_offset_centi: -12,
            fade_blocks: 96,
        },
    );
    assert!(
        lod1.quad_count() > 100 && lod2.quad_count() > 100,
        "voxel LOD terrain rings should be populated"
    );
    println!(
        "VoxelVista headless smoke passed: near_quads={}, lod1_quads={}, lod2_quads={}, edits={}",
        mesh.quad_count(),
        lod1.quad_count(),
        lod2.quad_count(),
        edits.len()
    );
}

#[derive(Component)]
struct PlayerController {
    yaw: f32,
    pitch: f32,
    velocity: Vec3,
    on_ground: bool,
}

#[derive(Component)]
struct PerfText;

#[derive(Component)]
struct HotbarText;

#[derive(Component)]
struct Sun;

#[derive(Component)]
struct LoadedChunkMarker;

#[derive(Component)]
struct FarTerrain;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum FarTerrainTier {
    Lod1Fine,
    Lod1Coarse,
    Lod2Fine,
    Lod2Coarse,
}

#[derive(Component)]
struct Animal {
    kind: AnimalKind,
    heading: f32,
    turn_timer: f32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum AnimalKind {
    Pig,
    Cow,
    Sheep,
}

#[derive(Resource)]
struct GameMaterials {
    terrain: Handle<StandardMaterial>,
    lod_terrain: Handle<StandardMaterial>,
    pig: Handle<StandardMaterial>,
    cow: Handle<StandardMaterial>,
    sheep: Handle<StandardMaterial>,
    sheep_wool: Handle<StandardMaterial>,
    dark: Handle<StandardMaterial>,
}

#[derive(Resource)]
struct AnimalMeshes {
    body: Handle<Mesh>,
    head: Handle<Mesh>,
    leg: Handle<Mesh>,
}

#[derive(Default, Resource)]
struct LoadedWorld {
    chunks: HashMap<ChunkCoord, LoadedChunkData>,
}

struct LoadedChunkData {
    chunk: Chunk,
    entity: Entity,
    mesh: Handle<Mesh>,
    quad_count: usize,
}

#[derive(Default, Resource)]
struct ChunkMeshCache {
    entries: HashMap<ChunkCoord, CachedChunkMesh>,
    order: VecDeque<ChunkCoord>,
}

#[derive(Clone)]
struct CachedChunkMesh {
    chunk: Chunk,
    mesh: Handle<Mesh>,
    quad_count: usize,
}

impl ChunkMeshCache {
    fn insert(&mut self, coord: ChunkCoord, cached: CachedChunkMesh) {
        if !self.entries.contains_key(&coord) {
            self.order.push_back(coord);
        }
        self.entries.insert(coord, cached);
        self.trim();
    }

    fn get(&self, coord: &ChunkCoord) -> Option<&CachedChunkMesh> {
        self.entries.get(coord)
    }

    fn trim(&mut self) {
        while self.entries.len() > CHUNK_CACHE_LIMIT {
            let Some(coord) = self.order.pop_front() else {
                break;
            };
            self.entries.remove(&coord);
        }
    }
}

#[derive(Default, Resource)]
struct RequestedChunks(HashSet<ChunkCoord>);

#[derive(Default, Resource)]
struct PendingChunkTasks {
    tasks: Vec<ChunkTask>,
    ready: VecDeque<ChunkBuildResult>,
}

struct ChunkTask {
    coord: ChunkCoord,
    task: Task<ChunkBuildResult>,
}

struct ChunkBuildResult {
    coord: ChunkCoord,
    chunk: Chunk,
    mesh: MeshData,
}

#[derive(Default, Resource)]
struct PendingLodTasks {
    tasks: Vec<LodTask>,
    queue: VecDeque<LodTileJob>,
    ready: VecDeque<LodBuildResult>,
}

struct LodTask {
    task: Task<LodBuildResult>,
}

struct LodBuildResult {
    key: LodTileKey,
    mesh: MeshData,
}

#[derive(Default, Resource)]
struct LodTerrainState {
    anchor: Option<ChunkCoord>,
    requested_anchor: Option<ChunkCoord>,
    active_tiles: HashMap<LodTileKey, Entity>,
    stale_entities: VecDeque<Entity>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct LodTileKey {
    anchor: ChunkCoord,
    tier: FarTerrainTier,
    min_x: i32,
    min_z: i32,
}

#[derive(Clone, Copy, Debug)]
struct LodTileJob {
    key: LodTileKey,
    spec: VoxelLodSpec,
    tile_size_blocks: i32,
}

#[derive(Default, Resource)]
struct LodMeshCache {
    entries: HashMap<LodTileKey, CachedLodMesh>,
    order: VecDeque<LodTileKey>,
}

#[derive(Clone)]
struct CachedLodMesh {
    mesh: Handle<Mesh>,
    quad_count: usize,
}

impl LodMeshCache {
    fn insert(&mut self, key: LodTileKey, cached: CachedLodMesh) {
        if !self.entries.contains_key(&key) {
            self.order.push_back(key);
        }
        self.entries.insert(key, cached);
        self.trim();
    }

    fn get(&self, key: &LodTileKey) -> Option<&CachedLodMesh> {
        self.entries.get(key)
    }

    fn trim(&mut self) {
        while self.entries.len() > LOD_CACHE_LIMIT {
            let Some(key) = self.order.pop_front() else {
                break;
            };
            self.entries.remove(&key);
        }
    }
}

struct MeshUploadBudget {
    remaining_quads: usize,
    uploads_remaining: usize,
    uploaded_any: bool,
}

impl MeshUploadBudget {
    fn new(quad_budget: usize, upload_budget: usize) -> Self {
        Self {
            remaining_quads: quad_budget,
            uploads_remaining: upload_budget,
            uploaded_any: false,
        }
    }

    fn try_consume(&mut self, quads: usize) -> bool {
        if self.uploads_remaining == 0 {
            return false;
        }
        if self.uploaded_any && quads > self.remaining_quads {
            return false;
        }
        self.uploads_remaining -= 1;
        self.remaining_quads = self.remaining_quads.saturating_sub(quads);
        self.uploaded_any = true;
        true
    }
}

#[derive(Default, Resource)]
struct DirtyChunks(HashSet<ChunkCoord>);

#[derive(Resource)]
struct Hotbar {
    slots: [BlockId; 9],
    active: usize,
    discovered: HashSet<BlockId>,
}

impl Default for Hotbar {
    fn default() -> Self {
        let slots = BlockId::HOTBAR_BLOCKS;
        let discovered = [BlockId::Grass, BlockId::Dirt, BlockId::Stone]
            .into_iter()
            .collect();
        Self {
            slots,
            active: 0,
            discovered,
        }
    }
}

impl Hotbar {
    fn active_block(&self) -> BlockId {
        self.slots[self.active]
    }

    fn copy_into_active_slot(&mut self, block: BlockId) {
        if block.is_solid() {
            self.discovered.insert(block);
            self.slots[self.active] = block;
        }
    }
}

#[derive(Default, Resource)]
struct AnimalSpawnMemory {
    cells: HashSet<(i32, i32, AnimalKind)>,
}

fn setup(
    mut commands: Commands,
    sampler: Res<TerrainSampler>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut loaded: ResMut<LoadedWorld>,
    mut chunk_cache: ResMut<ChunkMeshCache>,
    mut pending_lod: ResMut<PendingLodTasks>,
    mut lod_state: ResMut<LodTerrainState>,
) {
    commands.insert_resource(GlobalAmbientLight {
        color: Color::srgb(0.74, 0.80, 0.90),
        brightness: 420.0,
        ..default()
    });

    let terrain_material = materials.add(StandardMaterial {
        base_color: Color::WHITE,
        perceptual_roughness: 0.94,
        unlit: false,
        cull_mode: None,
        ..default()
    });
    let lod_terrain_material = materials.add(StandardMaterial {
        base_color: Color::WHITE,
        perceptual_roughness: 0.96,
        unlit: false,
        cull_mode: None,
        alpha_mode: AlphaMode::Blend,
        ..default()
    });
    let pig = materials.add(StandardMaterial {
        base_color: Color::srgb(0.93, 0.55, 0.62),
        perceptual_roughness: 0.88,
        unlit: false,
        cull_mode: Some(Face::Back),
        ..default()
    });
    let cow = materials.add(StandardMaterial {
        base_color: Color::srgb(0.40, 0.30, 0.23),
        perceptual_roughness: 0.9,
        unlit: false,
        cull_mode: Some(Face::Back),
        ..default()
    });
    let sheep = materials.add(StandardMaterial {
        base_color: Color::srgb(0.42, 0.36, 0.30),
        perceptual_roughness: 0.9,
        unlit: false,
        cull_mode: Some(Face::Back),
        ..default()
    });
    let sheep_wool = materials.add(StandardMaterial {
        base_color: Color::srgb(0.86, 0.86, 0.78),
        perceptual_roughness: 0.96,
        unlit: false,
        cull_mode: Some(Face::Back),
        ..default()
    });
    let dark = materials.add(StandardMaterial {
        base_color: Color::srgb(0.08, 0.07, 0.06),
        perceptual_roughness: 0.92,
        unlit: false,
        cull_mode: Some(Face::Back),
        ..default()
    });

    commands.insert_resource(GameMaterials {
        terrain: terrain_material.clone(),
        lod_terrain: lod_terrain_material.clone(),
        pig,
        cow,
        sheep,
        sheep_wool,
        dark,
    });

    commands.insert_resource(AnimalMeshes {
        body: meshes.add(Cuboid::new(1.0, 0.72, 1.45)),
        head: meshes.add(Cuboid::new(0.62, 0.58, 0.62)),
        leg: meshes.add(Cuboid::new(0.22, 0.62, 0.22)),
    });

    let start_y = sampler.height_at(0, 0) as f32 + PLAYER_HEIGHT + 2.0;
    commands.spawn((
        Camera3d::default(),
        Projection::Perspective(PerspectiveProjection {
            fov: 75.0_f32.to_radians(),
            far: 4_000.0,
            ..default()
        }),
        DistanceFog {
            color: Color::srgba(0.60, 0.76, 0.96, 1.0),
            falloff: FogFalloff::Linear {
                start: 650.0,
                end: 2_400.0,
            },
            ..default()
        },
        Transform::from_xyz(0.5, start_y, 0.5),
        PlayerController {
            yaw: 0.0,
            pitch: 0.0,
            velocity: Vec3::ZERO,
            on_ground: false,
        },
    ));

    commands.spawn((
        DirectionalLight {
            shadows_enabled: false,
            illuminance: 14_000.0,
            ..default()
        },
        Transform::from_xyz(0.0, 10.0, 0.0).looking_at(Vec3::new(-1.0, -0.8, -0.4), Vec3::Y),
        Sun,
    ));

    commands.spawn(Camera2d);

    commands.spawn((
        Text::new(""),
        TextFont {
            font_size: 14.0,
            ..default()
        },
        TextColor(Color::WHITE),
        Node {
            position_type: PositionType::Absolute,
            top: px(12),
            left: px(12),
            ..default()
        },
        PerfText,
    ));

    commands.spawn((
        Text::new(""),
        TextFont {
            font_size: 18.0,
            ..default()
        },
        TextColor(Color::WHITE),
        Node {
            position_type: PositionType::Absolute,
            bottom: px(18),
            left: px(24),
            ..default()
        },
        HotbarText,
    ));

    prewarm_initial_chunks(
        &mut commands,
        &sampler,
        &mut meshes,
        &terrain_material,
        &mut loaded,
        &mut chunk_cache,
    );
    let initial_anchor = lod_anchor_for(ChunkCoord { x: 0, z: 0 });
    enqueue_lod_jobs_for_anchor(
        initial_anchor,
        DEFAULT_FOV_Y,
        &mut pending_lod,
        &mut lod_state,
    );
}

fn prewarm_initial_chunks(
    commands: &mut Commands,
    sampler: &TerrainSampler,
    meshes: &mut Assets<Mesh>,
    terrain_material: &Handle<StandardMaterial>,
    loaded: &mut LoadedWorld,
    chunk_cache: &mut ChunkMeshCache,
) {
    let edits = EditStore::default();
    let mut coords = Vec::new();
    for dz in -PREWARM_RADIUS_CHUNKS..=PREWARM_RADIUS_CHUNKS {
        for dx in -PREWARM_RADIUS_CHUNKS..=PREWARM_RADIUS_CHUNKS {
            coords.push((dx * dx + dz * dz, ChunkCoord { x: dx, z: dz }));
        }
    }
    coords.sort_by_key(|(distance, _)| *distance);

    for (_, coord) in coords {
        let chunk = Chunk::generate(coord, sampler, &edits);
        let mesh = build_chunk_mesh(&chunk, sampler);
        let quad_count = mesh.quad_count();
        let handle = meshes.add(mesh.into_mesh());
        let entity = commands
            .spawn((
                Mesh3d(handle.clone()),
                MeshMaterial3d(terrain_material.clone()),
                Transform::from_translation(coord.origin()),
                LoadedChunkMarker,
                coord,
            ))
            .id();
        chunk_cache.insert(
            coord,
            CachedChunkMesh {
                chunk: chunk.clone(),
                mesh: handle.clone(),
                quad_count,
            },
        );
        loaded.chunks.insert(
            coord,
            LoadedChunkData {
                chunk,
                entity,
                mesh: handle,
                quad_count,
            },
        );
    }
}

fn capture_mouse(
    keys: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    mut cursor_options: Query<&mut CursorOptions, With<Window>>,
) {
    let Ok(mut cursor) = cursor_options.single_mut() else {
        return;
    };
    if keys.just_pressed(KeyCode::Escape) {
        cursor.visible = true;
        cursor.grab_mode = CursorGrabMode::None;
    }
    if mouse.just_pressed(MouseButton::Left) || mouse.just_pressed(MouseButton::Right) {
        cursor.visible = false;
        cursor.grab_mode = CursorGrabMode::Locked;
    }
}

fn player_look(
    mouse_motion: Res<AccumulatedMouseMotion>,
    cursor_options: Query<&CursorOptions, With<Window>>,
    mut player: Query<(&mut Transform, &mut PlayerController), With<Camera3d>>,
) {
    let Ok(cursor) = cursor_options.single() else {
        return;
    };
    if cursor.grab_mode == CursorGrabMode::None {
        return;
    }
    let Ok((mut transform, mut controller)) = player.single_mut() else {
        return;
    };

    controller.yaw -= mouse_motion.delta.x * MOUSE_SENSITIVITY;
    controller.pitch =
        (controller.pitch - mouse_motion.delta.y * MOUSE_SENSITIVITY).clamp(-1.52, 1.52);
    transform.rotation =
        Quat::from_rotation_y(controller.yaw) * Quat::from_rotation_x(controller.pitch);
}

fn update_hotbar_selection(keys: Res<ButtonInput<KeyCode>>, mut hotbar: ResMut<Hotbar>) {
    let key_map = [
        KeyCode::Digit1,
        KeyCode::Digit2,
        KeyCode::Digit3,
        KeyCode::Digit4,
        KeyCode::Digit5,
        KeyCode::Digit6,
        KeyCode::Digit7,
        KeyCode::Digit8,
        KeyCode::Digit9,
    ];
    for (index, key) in key_map.into_iter().enumerate() {
        if keys.just_pressed(key) {
            hotbar.active = index;
        }
    }
}

fn player_move(
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    loaded: Res<LoadedWorld>,
    edits: Res<EditStore>,
    sampler: Res<TerrainSampler>,
    mut player: Query<(&mut Transform, &mut PlayerController), With<Camera3d>>,
) {
    let Ok((mut transform, mut controller)) = player.single_mut() else {
        return;
    };
    let dt = time.delta_secs().min(0.05);
    let yaw_rotation = Quat::from_rotation_y(controller.yaw);
    let forward = yaw_rotation * Vec3::NEG_Z;
    let right = yaw_rotation * Vec3::X;
    let mut wish = Vec3::ZERO;
    if keys.pressed(KeyCode::KeyW) {
        wish += forward;
    }
    if keys.pressed(KeyCode::KeyS) {
        wish -= forward;
    }
    if keys.pressed(KeyCode::KeyD) {
        wish += right;
    }
    if keys.pressed(KeyCode::KeyA) {
        wish -= right;
    }
    wish.y = 0.0;
    if wish.length_squared() > 0.0 {
        wish = wish.normalize();
    }

    let speed = if keys.pressed(KeyCode::ShiftLeft) {
        SPRINT_SPEED
    } else {
        WALK_SPEED
    };
    if controller.on_ground {
        controller.velocity.x = wish.x * speed;
        controller.velocity.z = wish.z * speed;
    }
    controller.velocity.y -= GRAVITY * dt;
    if keys.pressed(KeyCode::Space) && controller.on_ground {
        controller.velocity.y = JUMP_SPEED;
        controller.on_ground = false;
    }

    let mut position = transform.translation;
    let delta = controller.velocity * dt;
    move_axis(
        &mut position,
        &mut controller.velocity,
        Vec3::new(delta.x, 0.0, 0.0),
        &loaded,
        &edits,
        &sampler,
    );
    move_axis(
        &mut position,
        &mut controller.velocity,
        Vec3::new(0.0, delta.y, 0.0),
        &loaded,
        &edits,
        &sampler,
    );
    move_axis(
        &mut position,
        &mut controller.velocity,
        Vec3::new(0.0, 0.0, delta.z),
        &loaded,
        &edits,
        &sampler,
    );

    let foot_probe = position + Vec3::new(0.0, -0.08, 0.0);
    controller.on_ground = player_aabb_collides(foot_probe, &loaded, &edits, &sampler);
    transform.translation = position;
}

fn request_chunk_tasks(
    player: Query<&Transform, With<Camera3d>>,
    sampler: Res<TerrainSampler>,
    edits: Res<EditStore>,
    materials: Res<GameMaterials>,
    mut loaded: ResMut<LoadedWorld>,
    mut chunk_cache: ResMut<ChunkMeshCache>,
    mut requested: ResMut<RequestedChunks>,
    mut pending: ResMut<PendingChunkTasks>,
    mut commands: Commands,
) {
    let Ok(transform) = player.single() else {
        return;
    };
    let center = ChunkCoord::from_world_position(transform.translation);

    let mut to_unload = Vec::new();
    for (&coord, data) in loaded.chunks.iter() {
        if coord.distance_chebyshev(center) > NEAR_RADIUS_CHUNKS + 1 {
            to_unload.push((coord, data.entity));
        }
    }
    for (_, entity) in &to_unload {
        commands.entity(*entity).despawn();
    }
    for (coord, _) in to_unload {
        if let Some(data) = loaded.chunks.remove(&coord) {
            chunk_cache.insert(
                coord,
                CachedChunkMesh {
                    chunk: data.chunk,
                    mesh: data.mesh,
                    quad_count: data.quad_count,
                },
            );
        }
        requested.0.remove(&coord);
    }

    let mut desired = Vec::new();
    for dz in -NEAR_RADIUS_CHUNKS..=NEAR_RADIUS_CHUNKS {
        for dx in -NEAR_RADIUS_CHUNKS..=NEAR_RADIUS_CHUNKS {
            let coord = ChunkCoord {
                x: center.x + dx,
                z: center.z + dz,
            };
            desired.push((dx * dx + dz * dz, coord));
        }
    }
    desired.sort_by_key(|(distance, _)| *distance);

    let pool = AsyncComputeTaskPool::get();
    let mut spawned = 0;
    let mut restored = 0;
    for (_, coord) in desired {
        if spawned >= CHUNK_REQUESTS_PER_FRAME {
            break;
        }
        if loaded.chunks.contains_key(&coord) || requested.0.contains(&coord) {
            continue;
        }
        if restored < CACHED_CHUNK_RESTORES_PER_FRAME {
            if let Some(cached) = chunk_cache.get(&coord).cloned() {
                let entity = commands
                    .spawn((
                        Mesh3d(cached.mesh.clone()),
                        MeshMaterial3d(materials.terrain.clone()),
                        Transform::from_translation(coord.origin()),
                        LoadedChunkMarker,
                        coord,
                    ))
                    .id();
                loaded.chunks.insert(
                    coord,
                    LoadedChunkData {
                        chunk: cached.chunk,
                        entity,
                        mesh: cached.mesh,
                        quad_count: cached.quad_count,
                    },
                );
                restored += 1;
                continue;
            }
        }
        let sampler_copy = *sampler;
        let edits_copy = edits.clone();
        let task = pool.spawn(async move {
            let chunk = Chunk::generate(coord, &sampler_copy, &edits_copy);
            let mesh = build_chunk_mesh(&chunk, &sampler_copy);
            ChunkBuildResult { coord, chunk, mesh }
        });
        pending.tasks.push(ChunkTask { coord, task });
        requested.0.insert(coord);
        spawned += 1;
    }
}

fn apply_chunk_tasks(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    materials: Res<GameMaterials>,
    mut loaded: ResMut<LoadedWorld>,
    mut chunk_cache: ResMut<ChunkMeshCache>,
    mut requested: ResMut<RequestedChunks>,
    mut pending: ResMut<PendingChunkTasks>,
) {
    let mut index = 0;
    while index < pending.tasks.len() {
        if let Some(result) = future::block_on(future::poll_once(&mut pending.tasks[index].task)) {
            let task = pending.tasks.swap_remove(index);
            requested.0.remove(&task.coord);
            pending.ready.push_back(result);
        } else {
            index += 1;
        }
    }

    let mut budget = MeshUploadBudget::new(CHUNK_UPLOAD_QUAD_BUDGET, CHUNK_UPLOADS_PER_FRAME);
    while let Some(result) = pending.ready.pop_front() {
        if loaded.chunks.contains_key(&result.coord) {
            continue;
        }
        let quad_count = result.mesh.quad_count();
        if !budget.try_consume(quad_count) {
            pending.ready.push_front(result);
            break;
        }
        let handle = meshes.add(result.mesh.into_mesh());
        let entity = commands
            .spawn((
                Mesh3d(handle.clone()),
                MeshMaterial3d(materials.terrain.clone()),
                Transform::from_translation(result.coord.origin()),
                LoadedChunkMarker,
                result.coord,
            ))
            .id();
        chunk_cache.insert(
            result.coord,
            CachedChunkMesh {
                chunk: result.chunk.clone(),
                mesh: handle.clone(),
                quad_count,
            },
        );
        loaded.chunks.insert(
            result.coord,
            LoadedChunkData {
                chunk: result.chunk,
                entity,
                mesh: handle,
                quad_count,
            },
        );
    }
}

fn request_lod_terrain_tasks(
    player: Query<(&Transform, &Projection), With<Camera3d>>,
    mut pending: ResMut<PendingLodTasks>,
    mut state: ResMut<LodTerrainState>,
) {
    if !pending.tasks.is_empty() || !pending.queue.is_empty() || !pending.ready.is_empty() {
        return;
    }
    let Ok((transform, projection)) = player.single() else {
        return;
    };
    let center = lod_anchor_for(ChunkCoord::from_world_position(transform.translation));
    let should_update = state
        .anchor
        .map(|old| center.distance_chebyshev(old) >= LOD_ANCHOR_STEP_CHUNKS)
        .unwrap_or(true);
    if !should_update || state.requested_anchor == Some(center) {
        return;
    }

    let fov_y = match projection {
        Projection::Perspective(perspective) => perspective.fov,
        _ => DEFAULT_FOV_Y,
    };
    enqueue_lod_jobs_for_anchor(center, fov_y, &mut pending, &mut state);
}

fn apply_lod_terrain_tasks(
    sampler: Res<TerrainSampler>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut commands: Commands,
    materials: Res<GameMaterials>,
    mut pending: ResMut<PendingLodTasks>,
    mut state: ResMut<LodTerrainState>,
    mut lod_cache: ResMut<LodMeshCache>,
) {
    let mut upload_budget = MeshUploadBudget::new(LOD_UPLOAD_QUAD_BUDGET, LOD_UPLOADS_PER_FRAME);

    let mut index = 0;
    while index < pending.tasks.len() {
        if let Some(result) = future::block_on(future::poll_once(&mut pending.tasks[index].task)) {
            pending.tasks.swap_remove(index);
            pending.ready.push_back(result);
        } else {
            index += 1;
        }
    }

    while let Some(result) = pending.ready.pop_front() {
        let quad_count = result.mesh.quad_count();
        if !upload_budget.try_consume(quad_count) {
            pending.ready.push_front(result);
            break;
        }
        let handle = meshes.add(result.mesh.into_mesh());
        spawn_lod_tile(
            &mut commands,
            &materials,
            &mut state,
            result.key,
            handle.clone(),
            quad_count,
        );
        lod_cache.insert(
            result.key,
            CachedLodMesh {
                mesh: handle,
                quad_count,
            },
        );
    }

    while pending.tasks.len() < LOD_TASKS_IN_FLIGHT {
        let Some(job) = pending.queue.pop_front() else {
            break;
        };
        if let Some(cached) = lod_cache.get(&job.key).cloned() {
            if !upload_budget.try_consume(cached.quad_count) {
                pending.queue.push_front(job);
                break;
            }
            spawn_lod_tile(
                &mut commands,
                &materials,
                &mut state,
                job.key,
                cached.mesh,
                cached.quad_count,
            );
            continue;
        }
        let sampler_copy = *sampler;
        let task = AsyncComputeTaskPool::get().spawn(async move {
            let mesh = build_voxel_lod_tile_mesh(
                &sampler_copy,
                job.key.anchor,
                job.spec,
                job.key.min_x,
                job.key.min_z,
                job.tile_size_blocks,
            );
            LodBuildResult { key: job.key, mesh }
        });
        pending.tasks.push(LodTask { task });
    }

    if pending.tasks.is_empty() {
        if pending.queue.is_empty() && pending.ready.is_empty() {
            if let Some(anchor) = state.requested_anchor {
                state.anchor = Some(anchor);
                state.requested_anchor = None;
                retire_stale_lod_tiles(&mut state);
            }
        }
    }

    for _ in 0..LOD_STALE_DESPAWNS_PER_FRAME {
        let Some(entity) = state.stale_entities.pop_front() else {
            break;
        };
        commands.entity(entity).despawn();
    }
}

fn spawn_lod_tile(
    commands: &mut Commands,
    materials: &GameMaterials,
    state: &mut LodTerrainState,
    key: LodTileKey,
    mesh: Handle<Mesh>,
    _quad_count: usize,
) {
    if let Some(old_entity) = state.active_tiles.remove(&key) {
        state.stale_entities.push_back(old_entity);
    }
    let entity = commands
        .spawn((
            Mesh3d(mesh),
            MeshMaterial3d(materials.lod_terrain.clone()),
            Transform::default(),
            FarTerrain,
        ))
        .id();
    state.active_tiles.insert(key, entity);
}

fn retire_stale_lod_tiles(state: &mut LodTerrainState) {
    let Some(anchor) = state.anchor else {
        return;
    };
    let stale_keys: Vec<_> = state
        .active_tiles
        .iter()
        .filter_map(|(&key, &entity)| (key.anchor != anchor).then_some((key, entity)))
        .collect();
    for (key, entity) in stale_keys {
        state.active_tiles.remove(&key);
        state.stale_entities.push_back(entity);
    }
}

fn enqueue_lod_jobs_for_anchor(
    anchor: ChunkCoord,
    fov_y: f32,
    pending: &mut PendingLodTasks,
    state: &mut LodTerrainState,
) {
    pending.queue.clear();
    pending.ready.clear();
    let mut jobs = lod_tile_jobs_for_view(anchor, LOD_REFERENCE_VIEWPORT_HEIGHT, fov_y);
    jobs.sort_by_key(|job| {
        (
            lod_tier_order(job.key.tier),
            tile_distance_key(anchor, job.key.min_x, job.key.min_z, job.tile_size_blocks),
        )
    });
    pending.queue.extend(jobs);
    state.requested_anchor = Some(anchor);
}

fn lod_tile_jobs_for_view(anchor: ChunkCoord, viewport_height: f32, fov_y: f32) -> Vec<LodTileJob> {
    let mut jobs = Vec::new();
    for (tier, spec) in lod_specs_for_view(anchor, viewport_height, fov_y) {
        let center_x = anchor.x * CHUNK_SIZE + CHUNK_SIZE / 2;
        let center_z = anchor.z * CHUNK_SIZE + CHUNK_SIZE / 2;
        let tile_size = lod_tile_size_for_tier(tier);
        let start_x = align_down(center_x - spec.outer_radius_blocks, tile_size);
        let end_x = align_up(center_x + spec.outer_radius_blocks, tile_size);
        let start_z = align_down(center_z - spec.outer_radius_blocks, tile_size);
        let end_z = align_up(center_z + spec.outer_radius_blocks, tile_size);

        let mut z = start_z;
        while z < end_z {
            let mut x = start_x;
            while x < end_x {
                if tile_intersects_lod_ring(x, z, tile_size, center_x, center_z, spec) {
                    jobs.push(LodTileJob {
                        key: LodTileKey {
                            anchor,
                            tier,
                            min_x: x,
                            min_z: z,
                        },
                        spec,
                        tile_size_blocks: tile_size,
                    });
                }
                x += tile_size;
            }
            z += tile_size;
        }
    }
    jobs
}

fn lod_tile_size_for_tier(tier: FarTerrainTier) -> i32 {
    match tier {
        FarTerrainTier::Lod1Fine => LOD_TILE_SIZE_BLOCKS,
        FarTerrainTier::Lod1Coarse => LOD_TILE_SIZE_BLOCKS,
        FarTerrainTier::Lod2Fine => LOD_TILE_SIZE_BLOCKS * 2,
        FarTerrainTier::Lod2Coarse => LOD_TILE_SIZE_BLOCKS * 2,
    }
}

fn lod_tier_order(tier: FarTerrainTier) -> i32 {
    match tier {
        FarTerrainTier::Lod1Fine => 0,
        FarTerrainTier::Lod1Coarse => 1,
        FarTerrainTier::Lod2Fine => 2,
        FarTerrainTier::Lod2Coarse => 3,
    }
}

fn tile_distance_key(anchor: ChunkCoord, min_x: i32, min_z: i32, tile_size: i32) -> i32 {
    let center_x = anchor.x * CHUNK_SIZE + CHUNK_SIZE / 2;
    let center_z = anchor.z * CHUNK_SIZE + CHUNK_SIZE / 2;
    let tile_center_x = min_x + tile_size / 2;
    let tile_center_z = min_z + tile_size / 2;
    (tile_center_x - center_x)
        .abs()
        .max((tile_center_z - center_z).abs())
}

fn tile_intersects_lod_ring(
    min_x: i32,
    min_z: i32,
    tile_size: i32,
    center_x: i32,
    center_z: i32,
    spec: VoxelLodSpec,
) -> bool {
    let max_x = min_x + tile_size;
    let max_z = min_z + tile_size;
    let nearest_dx = if center_x < min_x {
        min_x - center_x
    } else if center_x > max_x {
        center_x - max_x
    } else {
        0
    };
    let nearest_dz = if center_z < min_z {
        min_z - center_z
    } else if center_z > max_z {
        center_z - max_z
    } else {
        0
    };
    let nearest = nearest_dx.max(nearest_dz);
    let farthest = [
        (min_x - center_x).abs().max((min_z - center_z).abs()),
        (max_x - center_x).abs().max((min_z - center_z).abs()),
        (min_x - center_x).abs().max((max_z - center_z).abs()),
        (max_x - center_x).abs().max((max_z - center_z).abs()),
    ]
    .into_iter()
    .max()
    .unwrap_or(0);
    nearest <= spec.outer_radius_blocks && farthest >= spec.inner_radius_blocks
}

fn lod_anchor_for(center: ChunkCoord) -> ChunkCoord {
    ChunkCoord {
        x: round_chunk_to_step(center.x, LOD_ANCHOR_STEP_CHUNKS),
        z: round_chunk_to_step(center.z, LOD_ANCHOR_STEP_CHUNKS),
    }
}

fn round_chunk_to_step(value: i32, step: i32) -> i32 {
    floor_div(value + step / 2, step) * step
}

fn lod_specs_for_view(
    _center: ChunkCoord,
    viewport_height: f32,
    fov_y: f32,
) -> [(FarTerrainTier, VoxelLodSpec); 4] {
    let full_radius = NEAR_RADIUS_CHUNKS * CHUNK_SIZE;
    let lod2_distance = round_to_multiple(
        distance_for_projected_pixels(2, LOD_TARGET_PIXEL_SIZE, viewport_height, fov_y) as i32,
        CHUNK_SIZE,
    )
    .max(full_radius + 96);
    let lod4_distance = round_to_multiple(
        distance_for_projected_pixels(4, LOD_TARGET_PIXEL_SIZE, viewport_height, fov_y) as i32,
        CHUNK_SIZE,
    )
    .max(lod2_distance + 192);
    let lod8_distance = round_to_multiple(
        distance_for_projected_pixels(8, LOD_TARGET_PIXEL_SIZE, viewport_height, fov_y) as i32,
        CHUNK_SIZE,
    )
    .max(lod4_distance + 384);
    let lod16_distance = round_to_multiple(
        distance_for_projected_pixels(16, LOD_TARGET_PIXEL_SIZE, viewport_height, fov_y) as i32,
        CHUNK_SIZE,
    )
    .clamp(lod8_distance + 512, LOD_MAX_VISUAL_RADIUS_BLOCKS);

    [
        (
            FarTerrainTier::Lod1Fine,
            VoxelLodSpec {
                inner_radius_blocks: (full_radius - 32).max(CHUNK_SIZE),
                outer_radius_blocks: lod2_distance + 64,
                cell_size: 2,
                vertical_offset_centi: -5,
                fade_blocks: 48,
            },
        ),
        (
            FarTerrainTier::Lod1Coarse,
            VoxelLodSpec {
                inner_radius_blocks: lod2_distance - 64,
                outer_radius_blocks: lod4_distance + 96,
                cell_size: 4,
                vertical_offset_centi: -7,
                fade_blocks: 72,
            },
        ),
        (
            FarTerrainTier::Lod2Fine,
            VoxelLodSpec {
                inner_radius_blocks: lod4_distance - 96,
                outer_radius_blocks: lod8_distance + 160,
                cell_size: 8,
                vertical_offset_centi: -10,
                fade_blocks: 128,
            },
        ),
        (
            FarTerrainTier::Lod2Coarse,
            VoxelLodSpec {
                inner_radius_blocks: lod8_distance - 192,
                outer_radius_blocks: lod16_distance,
                cell_size: 16,
                vertical_offset_centi: -14,
                fade_blocks: 192,
            },
        ),
    ]
}

fn round_to_multiple(value: i32, multiple: i32) -> i32 {
    ((value + multiple - 1) / multiple) * multiple
}

fn align_down(value: i32, alignment: i32) -> i32 {
    floor_div(value, alignment) * alignment
}

fn align_up(value: i32, alignment: i32) -> i32 {
    align_down(value + alignment - 1, alignment)
}

fn handle_interactions(
    mouse: Res<ButtonInput<MouseButton>>,
    mut commands: Commands,
    camera: Query<&Transform, With<Camera3d>>,
    animals: Query<(Entity, &Transform, &Animal)>,
    sampler: Res<TerrainSampler>,
    mut loaded: ResMut<LoadedWorld>,
    mut edits: ResMut<EditStore>,
    mut dirty: ResMut<DirtyChunks>,
    mut hotbar: ResMut<Hotbar>,
) {
    if !(mouse.just_pressed(MouseButton::Left)
        || mouse.just_pressed(MouseButton::Right)
        || mouse.just_pressed(MouseButton::Middle))
    {
        return;
    }

    let Ok(camera_transform) = camera.single() else {
        return;
    };
    let origin = camera_transform.translation;
    let direction = camera_transform.rotation * Vec3::NEG_Z;

    let block_hit = {
        let loaded_ref = &loaded;
        let edits_ref = &edits;
        raycast_voxels(origin, direction, REACH_DISTANCE, |pos| {
            block_at(pos, loaded_ref, edits_ref, &sampler)
        })
    };

    if mouse.just_pressed(MouseButton::Left) {
        if let Some((entity, kind, distance)) = raycast_animals(origin, direction, &animals) {
            let block_distance = block_hit
                .map(|hit| hit.distance)
                .unwrap_or(REACH_DISTANCE + 1.0);
            if distance < block_distance {
                commands.entity(entity).despawn();
                if kind == AnimalKind::Sheep {
                    hotbar.copy_into_active_slot(BlockId::Wool);
                }
                return;
            }
        }

        if let Some(hit) = block_hit {
            set_world_block(hit.block, BlockId::Air, &mut loaded, &mut edits, &mut dirty);
        }
    }

    if mouse.just_pressed(MouseButton::Right) {
        if let Some(hit) = block_hit {
            let place_pos = hit.block + hit.normal;
            let player_block = world_to_block(origin - Vec3::Y * (PLAYER_HEIGHT - 0.2));
            if place_pos != player_block {
                set_world_block(
                    place_pos,
                    hotbar.active_block(),
                    &mut loaded,
                    &mut edits,
                    &mut dirty,
                );
            }
        }
    }

    if mouse.just_pressed(MouseButton::Middle) {
        if let Some(hit) = block_hit {
            hotbar.copy_into_active_slot(hit.block_id);
        }
    }
}

fn remesh_dirty_chunks(
    mut commands: Commands,
    sampler: Res<TerrainSampler>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut loaded: ResMut<LoadedWorld>,
    mut chunk_cache: ResMut<ChunkMeshCache>,
    mut dirty: ResMut<DirtyChunks>,
) {
    let coords: Vec<_> = dirty
        .0
        .iter()
        .copied()
        .filter(|coord| loaded.chunks.contains_key(coord))
        .take(DIRTY_REMESHES_PER_FRAME)
        .collect();

    let mut budget = MeshUploadBudget::new(DIRTY_REMESH_QUAD_BUDGET, DIRTY_REMESHES_PER_FRAME);
    for coord in coords {
        dirty.0.remove(&coord);
        if let Some(data) = loaded.chunks.get_mut(&coord) {
            let mesh = build_chunk_mesh(&data.chunk, &sampler);
            let quad_count = mesh.quad_count();
            if !budget.try_consume(quad_count) {
                dirty.0.insert(coord);
                break;
            }
            let handle = meshes.add(mesh.into_mesh());
            commands.entity(data.entity).insert(Mesh3d(handle.clone()));
            data.mesh = handle;
            data.quad_count = quad_count;
            chunk_cache.insert(
                coord,
                CachedChunkMesh {
                    chunk: data.chunk.clone(),
                    mesh: data.mesh.clone(),
                    quad_count,
                },
            );
        }
    }
}

fn spawn_animals_near_player(
    mut commands: Commands,
    player: Query<&Transform, With<Camera3d>>,
    sampler: Res<TerrainSampler>,
    materials: Res<GameMaterials>,
    meshes: Res<AnimalMeshes>,
    mut memory: ResMut<AnimalSpawnMemory>,
) {
    let Ok(transform) = player.single() else {
        return;
    };
    let player_cell_x = (transform.translation.x / 48.0).floor() as i32;
    let player_cell_z = (transform.translation.z / 48.0).floor() as i32;

    for dz in -2..=2 {
        for dx in -2..=2 {
            let cell_x = player_cell_x + dx;
            let cell_z = player_cell_z + dz;
            for kind in [AnimalKind::Pig, AnimalKind::Cow, AnimalKind::Sheep] {
                let key = (cell_x, cell_z, kind);
                if memory.cells.contains(&key) {
                    continue;
                }
                let h = crate::world::hash2(0xA11A_0000 ^ kind as u32, cell_x, cell_z);
                if h % 100 > 8 {
                    continue;
                }
                let x = cell_x * 48 + 8 + ((h >> 8) % 32) as i32;
                let z = cell_z * 48 + 8 + ((h >> 17) % 32) as i32;
                let y = sampler.height_at(x, z) as f32 + 1.0 + ANIMAL_PARENT_GROUND_OFFSET;
                spawn_animal(
                    &mut commands,
                    &materials,
                    &meshes,
                    kind,
                    Vec3::new(x as f32 + 0.5, y, z as f32 + 0.5),
                    (h as f32 / u32::MAX as f32) * std::f32::consts::TAU,
                );
                memory.cells.insert(key);
            }
        }
    }
}

fn update_animals(
    time: Res<Time>,
    sampler: Res<TerrainSampler>,
    loaded: Res<LoadedWorld>,
    edits: Res<EditStore>,
    player: Query<&Transform, (With<Camera3d>, Without<Animal>)>,
    mut animals: Query<(Entity, &mut Transform, &mut Animal)>,
    mut commands: Commands,
) {
    let Ok(player_transform) = player.single() else {
        return;
    };
    let dt = time.delta_secs().min(0.05);
    for (entity, mut transform, mut animal) in &mut animals {
        if transform
            .translation
            .xz()
            .distance(player_transform.translation.xz())
            > 150.0
        {
            commands.entity(entity).despawn();
            continue;
        }

        animal.turn_timer -= dt;
        if animal.turn_timer <= 0.0 {
            let pos = transform.translation;
            let h = crate::world::hash2(0xA51A_5EED, pos.x as i32, pos.z as i32);
            animal.heading += ((h as f32 / u32::MAX as f32) - 0.5) * 1.2;
            animal.turn_timer = 1.5 + ((h >> 12) % 200) as f32 / 100.0;
        }
        let speed = match animal.kind {
            AnimalKind::Pig => 0.95,
            AnimalKind::Cow => 0.72,
            AnimalKind::Sheep => 0.82,
        };
        let dir = Vec3::new(animal.heading.sin(), 0.0, animal.heading.cos());
        let current_surface =
            ground_surface_y_for_animal(transform.translation, &loaded, &edits, &sampler);
        let mut target = transform.translation + dir * speed * dt;
        let target_surface = ground_surface_y_for_animal(target, &loaded, &edits, &sampler);
        target.y = target_surface + ANIMAL_PARENT_GROUND_OFFSET;

        if target_surface - current_surface > ANIMAL_MAX_STEP_UP
            || animal_aabb_collides(target, &loaded, &edits, &sampler)
        {
            animal.heading += 1.7;
            animal.turn_timer = 0.8;
        } else {
            transform.translation = target;
        }
        transform.rotation = Quat::from_rotation_y(animal.heading);
    }
}

fn update_day_night(
    time: Res<Time>,
    mut clear: ResMut<ClearColor>,
    mut sun: Query<(&mut Transform, &mut DirectionalLight), With<Sun>>,
    mut fog: Query<&mut DistanceFog, With<Camera3d>>,
) {
    let day = (time.elapsed_secs() * 0.035) % std::f32::consts::TAU;
    let daylight = (day.sin() * 0.5 + 0.5).powf(0.55);
    let sky = Color::srgb(
        0.08 + 0.46 * daylight,
        0.10 + 0.60 * daylight,
        0.18 + 0.76 * daylight,
    );
    clear.0 = sky;

    if let Ok((mut transform, mut light)) = sun.single_mut() {
        let sun_dir = Vec3::new(day.cos(), day.sin().max(-0.2), 0.35).normalize();
        *transform = Transform::from_translation(sun_dir * 10.0).looking_at(Vec3::ZERO, Vec3::Y);
        light.illuminance = 1_200.0 + 14_000.0 * daylight;
    }

    if let Ok(mut fog) = fog.single_mut() {
        fog.color = Color::srgba(
            0.10 + 0.50 * daylight,
            0.12 + 0.64 * daylight,
            0.20 + 0.76 * daylight,
            1.0,
        );
    }
}

fn update_ui(
    diagnostics: Res<DiagnosticsStore>,
    loaded: Res<LoadedWorld>,
    pending: Res<PendingChunkTasks>,
    pending_lod: Res<PendingLodTasks>,
    lod_state: Res<LodTerrainState>,
    hotbar: Res<Hotbar>,
    mut perf_text: Query<&mut Text, (With<PerfText>, Without<HotbarText>)>,
    mut hotbar_text: Query<&mut Text, With<HotbarText>>,
) {
    if let Ok(mut text) = perf_text.single_mut() {
        let fps = diagnostics
            .get(&FrameTimeDiagnosticsPlugin::FPS)
            .and_then(|d| d.smoothed())
            .unwrap_or(0.0);
        let frame_ms = diagnostics
            .get(&FrameTimeDiagnosticsPlugin::FRAME_TIME)
            .and_then(|d| d.smoothed())
            .unwrap_or(0.0);
        **text = format!(
            "{fps:>5.1} fps  {frame_ms:>5.2} ms\nchunks {}  chunk q {}+{}  lod q {}+{}+{}  tiles {}",
            loaded.chunks.len(),
            pending.tasks.len(),
            pending.ready.len(),
            pending_lod.queue.len(),
            pending_lod.tasks.len(),
            pending_lod.ready.len(),
            lod_state.active_tiles.len()
        );
    }

    if let Ok(mut text) = hotbar_text.single_mut() {
        let mut line = String::new();
        for (index, block) in hotbar.slots.iter().enumerate() {
            if index == hotbar.active {
                line.push_str("[");
            } else {
                line.push(' ');
            }
            let marker = if hotbar.discovered.contains(block) {
                ""
            } else {
                "*"
            };
            line.push_str(&format!("{} {}{}", index + 1, block.name(), marker));
            if index == hotbar.active {
                line.push_str("] ");
            } else {
                line.push_str("  ");
            }
        }
        **text = line;
    }
}

fn move_axis(
    position: &mut Vec3,
    velocity: &mut Vec3,
    delta: Vec3,
    loaded: &LoadedWorld,
    edits: &EditStore,
    sampler: &TerrainSampler,
) {
    if delta == Vec3::ZERO {
        return;
    }
    *position += delta;
    if player_aabb_collides(*position, loaded, edits, sampler) {
        *position -= delta;
        if delta.x != 0.0 {
            velocity.x = 0.0;
        }
        if delta.y != 0.0 {
            velocity.y = 0.0;
        }
        if delta.z != 0.0 {
            velocity.z = 0.0;
        }
    }
}

fn player_aabb_collides(
    camera_position: Vec3,
    loaded: &LoadedWorld,
    edits: &EditStore,
    sampler: &TerrainSampler,
) -> bool {
    let min =
        camera_position - Vec3::new(PLAYER_HALF_WIDTH, PLAYER_HEIGHT - 0.1, PLAYER_HALF_WIDTH);
    let max = camera_position + Vec3::new(PLAYER_HALF_WIDTH, 0.1, PLAYER_HALF_WIDTH);
    let min_block = world_to_block(min);
    let max_block = world_to_block(max);
    for y in min_block.y..=max_block.y {
        for z in min_block.z..=max_block.z {
            for x in min_block.x..=max_block.x {
                if block_at(IVec3::new(x, y, z), loaded, edits, sampler).is_solid() {
                    return true;
                }
            }
        }
    }
    false
}

fn ground_surface_y_for_animal(
    position: Vec3,
    loaded: &LoadedWorld,
    edits: &EditStore,
    sampler: &TerrainSampler,
) -> f32 {
    let x = position.x.floor() as i32;
    let z = position.z.floor() as i32;
    let start_y = ((position.y + 8.0).ceil() as i32).clamp(0, CHUNK_HEIGHT - 1);
    for y in (0..=start_y).rev() {
        if block_at(IVec3::new(x, y, z), loaded, edits, sampler).is_solid() {
            return y as f32 + 1.0;
        }
    }
    sampler.height_at(x, z) as f32 + 1.0
}

fn animal_aabb_collides(
    parent_position: Vec3,
    loaded: &LoadedWorld,
    edits: &EditStore,
    sampler: &TerrainSampler,
) -> bool {
    let min = parent_position + Vec3::new(-ANIMAL_HALF_WIDTH, -0.58, -ANIMAL_HALF_WIDTH);
    let max = parent_position + Vec3::new(ANIMAL_HALF_WIDTH, 0.82, ANIMAL_HALF_WIDTH);
    let min_block = world_to_block(min);
    let max_block = world_to_block(max);
    for y in min_block.y..=max_block.y {
        for z in min_block.z..=max_block.z {
            for x in min_block.x..=max_block.x {
                if block_at(IVec3::new(x, y, z), loaded, edits, sampler).is_solid() {
                    return true;
                }
            }
        }
    }
    false
}

fn block_at(
    pos: IVec3,
    loaded: &LoadedWorld,
    edits: &EditStore,
    sampler: &TerrainSampler,
) -> BlockId {
    if let Some(block) = edits.get(pos) {
        return block;
    }
    let coord = ChunkCoord::from_world_block(pos);
    if let Some(data) = loaded.chunks.get(&coord) {
        return data.chunk.get_world(pos);
    }
    sampler.generated_block_at(pos)
}

fn set_world_block(
    pos: IVec3,
    block: BlockId,
    loaded: &mut LoadedWorld,
    edits: &mut EditStore,
    dirty: &mut DirtyChunks,
) {
    if pos.y < 0 || pos.y >= CHUNK_HEIGHT {
        return;
    }
    edits.set(pos, block);
    let coord = ChunkCoord::from_world_block(pos);
    if let Some(data) = loaded.chunks.get_mut(&coord) {
        data.chunk.set_world(pos, block);
    }
    dirty.0.insert(coord);

    let local = local_block_pos(pos);
    if local.x == 0 {
        dirty.0.insert(ChunkCoord {
            x: coord.x - 1,
            z: coord.z,
        });
    } else if local.x == CHUNK_SIZE - 1 {
        dirty.0.insert(ChunkCoord {
            x: coord.x + 1,
            z: coord.z,
        });
    }
    if local.z == 0 {
        dirty.0.insert(ChunkCoord {
            x: coord.x,
            z: coord.z - 1,
        });
    } else if local.z == CHUNK_SIZE - 1 {
        dirty.0.insert(ChunkCoord {
            x: coord.x,
            z: coord.z + 1,
        });
    }
}

fn raycast_animals(
    origin: Vec3,
    direction: Vec3,
    animals: &Query<(Entity, &Transform, &Animal)>,
) -> Option<(Entity, AnimalKind, f32)> {
    let dir = direction.normalize_or_zero();
    let mut best = None;
    let mut best_distance = REACH_DISTANCE;
    for (entity, transform, animal) in animals.iter() {
        let center = transform.translation + Vec3::Y * 0.35;
        let to_center = center - origin;
        let projected = to_center.dot(dir);
        if !(0.0..=REACH_DISTANCE).contains(&projected) {
            continue;
        }
        let closest = origin + dir * projected;
        let radius = match animal.kind {
            AnimalKind::Pig => 0.78,
            AnimalKind::Cow => 0.88,
            AnimalKind::Sheep => 0.86,
        };
        if closest.distance(center) <= radius && projected < best_distance {
            best_distance = projected;
            best = Some((entity, animal.kind, projected));
        }
    }
    best
}

fn spawn_animal(
    commands: &mut Commands,
    materials: &GameMaterials,
    meshes: &AnimalMeshes,
    kind: AnimalKind,
    position: Vec3,
    heading: f32,
) {
    let (body_material, head_material) = match kind {
        AnimalKind::Pig => (materials.pig.clone(), materials.pig.clone()),
        AnimalKind::Cow => (materials.cow.clone(), materials.dark.clone()),
        AnimalKind::Sheep => (materials.sheep_wool.clone(), materials.sheep.clone()),
    };
    commands
        .spawn((
            Transform::from_translation(position).with_rotation(Quat::from_rotation_y(heading)),
            Visibility::Visible,
            Animal {
                kind,
                heading,
                turn_timer: 1.0,
            },
        ))
        .with_children(|parent| {
            parent.spawn((
                Mesh3d(meshes.body.clone()),
                MeshMaterial3d(body_material.clone()),
                Transform::from_xyz(0.0, 0.25, 0.0),
            ));
            parent.spawn((
                Mesh3d(meshes.head.clone()),
                MeshMaterial3d(head_material),
                Transform::from_xyz(0.0, 0.42, -0.92),
            ));
            for x in [-0.34, 0.34] {
                for z in [-0.44, 0.44] {
                    parent.spawn((
                        Mesh3d(meshes.leg.clone()),
                        MeshMaterial3d(materials.dark.clone()),
                        Transform::from_xyz(x, -0.30, z),
                    ));
                }
            }
        });
}
