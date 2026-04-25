# VoxelVista

VoxelVista is a peaceful creative voxel exploration sandbox built with Rust and
Bevy. It focuses on long sightlines, smooth terrain streaming, instant block
editing, and a lightweight Minecraft-family building flow without survival
systems.

## Features

- Infinite deterministic procedural terrain with hills, mountains, biomes, and
  simple trees.
- Full-detail editable voxel chunks near the player, backed by voxel-derived
  distant LOD terrain for long clear views.
- First-person movement with instant break, place, and copy-block controls.
- Lightweight hotbar for freely reusing discovered block types.
- Sparse ambient pigs, cows, and sheep with simple terrain-aware wandering.
- Cheap day/night lighting, fog, and procedural block color variation.
- Headless smoke mode and unit tests for terrain, meshing, raycasts, edits, and
  LOD generation.

## Requirements

- Windows, Linux, or macOS with a Vulkan/Metal/DX12-capable GPU supported by
  Bevy/wgpu.
- Rust toolchain compatible with the 2024 edition.

The project pins Bevy to `0.18.1` in `Cargo.toml`.

## Running

```powershell
cargo run --release
```

The first build downloads dependencies and can take a while. Later release
builds should be much faster.

## Controls

- `W/A/S/D`: move
- `Left Shift`: sprint
- `Space`: jump
- Mouse: look
- Left click: break block or remove an animal
- Right click: place active block
- Middle click: copy the looked-at block into the active hotbar slot
- `1`-`9`: select hotbar slot
- `Esc`: release mouse cursor

## Verification

Useful checks before publishing or changing renderer behavior:

```powershell
cargo fmt --check
cargo test
cargo check
cargo run --release -- --headless-smoke
```

The headless smoke command builds representative terrain, edit, and LOD meshes
without opening the game window.

## Project Layout

- `src/world.rs`: deterministic terrain, chunks, block IDs, edits, and raycasts.
- `src/meshing.rs`: greedy voxel meshing and voxel-derived LOD mesh generation.
- `src/game.rs`: Bevy app setup, streaming, controls, UI, animals, and lighting.
- `src/main.rs`: executable entry point.

## Release Notes

`target/` and local runtime artifacts are intentionally ignored. `Cargo.lock` is
kept because this is an application, not a library crate.

## License

VoxelVista is licensed under the MIT License. See `LICENSE` for details.
