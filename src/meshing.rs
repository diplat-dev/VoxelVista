use crate::world::{
    BlockId, CHUNK_HEIGHT, CHUNK_SIZE, Chunk, ChunkCoord, TerrainSampler, floor_div, hash2,
};
use bevy::{
    asset::RenderAssetUsages, mesh::Indices, prelude::*, render::render_resource::PrimitiveTopology,
};
use std::collections::HashMap;

#[derive(Clone, Debug, Default)]
pub struct MeshData {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub colors: Vec<[f32; 4]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VoxelLodSpec {
    pub inner_radius_blocks: i32,
    pub outer_radius_blocks: i32,
    pub cell_size: i32,
    pub vertical_offset_centi: i32,
    pub fade_blocks: i32,
}

impl VoxelLodSpec {
    pub fn vertical_offset(self) -> f32 {
        self.vertical_offset_centi as f32 / 100.0
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LodCellSample {
    pub height: i32,
    pub block: BlockId,
    pub tree_count: u8,
    pub tree_top: i32,
}

impl MeshData {
    pub fn quad_count(&self) -> usize {
        self.indices.len() / 6
    }

    pub fn into_mesh(self) -> Mesh {
        Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
        )
        .with_inserted_indices(Indices::U32(self.indices))
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, self.colors)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, self.uvs)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct FaceKey {
    block: BlockId,
    normal: IVec3,
}

pub fn build_chunk_mesh(chunk: &Chunk, sampler: &TerrainSampler) -> MeshData {
    let dims = [CHUNK_SIZE, CHUNK_HEIGHT, CHUNK_SIZE];
    let mut data = MeshData::default();

    for d in 0..3 {
        let u = (d + 1) % 3;
        let v = (d + 2) % 3;
        let mut q = [0, 0, 0];
        q[d] = 1;
        let mask_len = (dims[u] * dims[v]) as usize;
        let mut mask = vec![None; mask_len];
        let mut x = [0, 0, 0];

        for slice in -1..dims[d] {
            x[d] = slice;
            let mut n = 0;
            for j in 0..dims[v] {
                x[v] = j;
                for i in 0..dims[u] {
                    x[u] = i;
                    let a_pos = x;
                    let b_pos = [x[0] + q[0], x[1] + q[1], x[2] + q[2]];
                    let a = sample_for_mesh(chunk, sampler, a_pos);
                    let b = sample_for_mesh(chunk, sampler, b_pos);
                    let a_inside = is_inside_chunk_local(a_pos);
                    let b_inside = is_inside_chunk_local(b_pos);
                    let normal = match d {
                        0 => IVec3::X,
                        1 => IVec3::Y,
                        _ => IVec3::Z,
                    };
                    mask[n] = if a_inside && a.is_solid() && !b.is_solid() {
                        Some(FaceKey { block: a, normal })
                    } else if b_inside && !a.is_solid() && b.is_solid() {
                        Some(FaceKey {
                            block: b,
                            normal: -normal,
                        })
                    } else {
                        None
                    };
                    n += 1;
                }
            }

            n = 0;
            let mut j = 0;
            while j < dims[v] {
                let mut i = 0;
                while i < dims[u] {
                    let Some(key) = mask[n] else {
                        i += 1;
                        n += 1;
                        continue;
                    };

                    let mut width = 1;
                    while i + width < dims[u] && mask[n + width as usize] == Some(key) {
                        width += 1;
                    }

                    let mut height = 1;
                    'height: while j + height < dims[v] {
                        for k in 0..width {
                            let idx = n + (height * dims[u] + k) as usize;
                            if mask[idx] != Some(key) {
                                break 'height;
                            }
                        }
                        height += 1;
                    }

                    let mut coord = [0, 0, 0];
                    coord[d] = slice + 1;
                    coord[u] = i;
                    coord[v] = j;
                    let mut du = [0, 0, 0];
                    let mut dv = [0, 0, 0];
                    du[u] = width;
                    dv[v] = height;
                    push_quad(&mut data, coord, du, dv, key);

                    for y in 0..height {
                        for x_offset in 0..width {
                            mask[n + (y * dims[u] + x_offset) as usize] = None;
                        }
                    }

                    i += width;
                    n += width as usize;
                }
                j += 1;
            }
        }
    }

    data
}

pub fn build_heightfield_mesh(
    sampler: &TerrainSampler,
    center_chunk: ChunkCoord,
    inner_radius_blocks: i32,
    outer_radius_blocks: i32,
    step: i32,
    vertical_offset: f32,
) -> MeshData {
    let mut data = MeshData::default();
    let center_x = center_chunk.x * CHUNK_SIZE + CHUNK_SIZE / 2;
    let center_z = center_chunk.z * CHUNK_SIZE + CHUNK_SIZE / 2;
    let start = -outer_radius_blocks;
    let end = outer_radius_blocks;

    let mut z = start;
    while z < end {
        let mut x = start;
        while x < end {
            let max_radius = x.abs().max(z.abs());
            if max_radius >= inner_radius_blocks {
                let wx = center_x + x;
                let wz = center_z + z;
                push_height_quad(&mut data, sampler, wx, wz, step, vertical_offset);
            }
            x += step;
        }
        z += step;
    }

    data
}

pub fn projected_cell_pixels(
    cell_size: i32,
    distance_blocks: f32,
    viewport_height: f32,
    fov_y_radians: f32,
) -> f32 {
    let projection_scale = viewport_height / (2.0 * (fov_y_radians * 0.5).tan());
    cell_size as f32 * projection_scale / distance_blocks.max(1.0)
}

pub fn distance_for_projected_pixels(
    cell_size: i32,
    target_pixels: f32,
    viewport_height: f32,
    fov_y_radians: f32,
) -> f32 {
    let projection_scale = viewport_height / (2.0 * (fov_y_radians * 0.5).tan());
    cell_size as f32 * projection_scale / target_pixels.max(0.1)
}

pub fn sample_lod_cell(
    sampler: &TerrainSampler,
    min_x: i32,
    min_z: i32,
    cell_size: i32,
) -> LodCellSample {
    let sample_step = (cell_size / 4).max(1);
    let mut counts: HashMap<BlockId, u32> = HashMap::new();
    let mut min_height = i32::MAX;
    let mut max_height = i32::MIN;
    let mut height_sum = 0i32;
    let mut sample_count = 0i32;

    let mut dz = 0;
    while dz < cell_size {
        let mut dx = 0;
        while dx < cell_size {
            let x = min_x + dx;
            let z = min_z + dz;
            let height = sampler.height_at(x, z);
            min_height = min_height.min(height);
            max_height = max_height.max(height);
            height_sum += height;
            sample_count += 1;
            *counts.entry(sampler.top_block_at(x, z)).or_default() += 1;
            dx += sample_step;
        }
        dz += sample_step;
    }

    let avg_height = height_sum as f32 / sample_count.max(1) as f32;
    let silhouette_weight = if cell_size <= 2 {
        0.90
    } else if cell_size <= 4 {
        0.78
    } else {
        0.68
    };
    let height = (max_height as f32 * silhouette_weight + avg_height * (1.0 - silhouette_weight))
        .round()
        .clamp(min_height as f32, max_height as f32) as i32;
    let block = choose_dominant_lod_block(&counts);
    let (tree_count, tree_top) = sample_tree_mass(sampler, min_x, min_z, cell_size, max_height);

    LodCellSample {
        height,
        block,
        tree_count,
        tree_top,
    }
}

pub fn choose_dominant_lod_block(counts: &HashMap<BlockId, u32>) -> BlockId {
    counts
        .iter()
        .max_by_key(|(block, count)| (**count, block_priority(**block)))
        .map(|(&block, _)| block)
        .unwrap_or(BlockId::Grass)
}

pub fn build_voxel_lod_mesh(
    sampler: &TerrainSampler,
    center_chunk: ChunkCoord,
    spec: VoxelLodSpec,
) -> MeshData {
    let center_x = center_chunk.x * CHUNK_SIZE + CHUNK_SIZE / 2;
    let center_z = center_chunk.z * CHUNK_SIZE + CHUNK_SIZE / 2;
    let start_x = align_down(center_x - spec.outer_radius_blocks, spec.cell_size);
    let end_x = align_up(center_x + spec.outer_radius_blocks, spec.cell_size);
    let start_z = align_down(center_z - spec.outer_radius_blocks, spec.cell_size);
    let end_z = align_up(center_z + spec.outer_radius_blocks, spec.cell_size);

    build_voxel_lod_mesh_for_bounds(
        sampler, center_x, center_z, spec, start_x, start_z, end_x, end_z,
    )
}

pub fn build_voxel_lod_tile_mesh(
    sampler: &TerrainSampler,
    center_chunk: ChunkCoord,
    spec: VoxelLodSpec,
    tile_min_x: i32,
    tile_min_z: i32,
    tile_size_blocks: i32,
) -> MeshData {
    let center_x = center_chunk.x * CHUNK_SIZE + CHUNK_SIZE / 2;
    let center_z = center_chunk.z * CHUNK_SIZE + CHUNK_SIZE / 2;
    build_voxel_lod_mesh_for_bounds(
        sampler,
        center_x,
        center_z,
        spec,
        tile_min_x,
        tile_min_z,
        tile_min_x + tile_size_blocks,
        tile_min_z + tile_size_blocks,
    )
}

fn build_voxel_lod_mesh_for_bounds(
    sampler: &TerrainSampler,
    center_x: i32,
    center_z: i32,
    spec: VoxelLodSpec,
    emit_start_x: i32,
    emit_start_z: i32,
    emit_end_x: i32,
    emit_end_z: i32,
) -> MeshData {
    let mut data = MeshData::default();
    let sample_start_x = emit_start_x - spec.cell_size;
    let sample_start_z = emit_start_z - spec.cell_size;
    let sample_end_x = emit_end_x + spec.cell_size;
    let sample_end_z = emit_end_z + spec.cell_size;

    let mut cells = HashMap::new();
    let mut z = sample_start_z;
    while z < sample_end_z {
        let mut x = sample_start_x;
        while x < sample_end_x {
            let radius = cell_radius_from_center(x, z, spec.cell_size, center_x, center_z);
            if radius >= spec.inner_radius_blocks as f32
                && radius <= spec.outer_radius_blocks as f32
            {
                cells.insert((x, z), sample_lod_cell(sampler, x, z, spec.cell_size));
            }
            x += spec.cell_size;
        }
        z += spec.cell_size;
    }

    let mut keys: Vec<_> = cells.keys().copied().collect();
    keys.retain(|(x, z)| {
        *x >= emit_start_x && *x < emit_end_x && *z >= emit_start_z && *z < emit_end_z
    });
    keys.sort_unstable();

    for &(x, z) in &keys {
        let sample = cells[&(x, z)];
        let radius = cell_radius_from_center(x, z, spec.cell_size, center_x, center_z);
        let alpha = radial_lod_alpha(radius, spec);
        push_lod_column(&mut data, &cells, x, z, sample, spec, alpha);
    }

    for &(x, z) in &keys {
        let sample = cells[&(x, z)];
        if sample.tree_count == 0 {
            continue;
        }
        let radius = cell_radius_from_center(x, z, spec.cell_size, center_x, center_z);
        let alpha = radial_lod_alpha(radius, spec) * 0.96;
        push_lod_tree_mass(&mut data, x, z, sample, spec, alpha);
    }

    data
}

fn sample_for_mesh(chunk: &Chunk, sampler: &TerrainSampler, local: [i32; 3]) -> BlockId {
    let local_pos = IVec3::new(local[0], local[1], local[2]);
    if Chunk::contains_local(local_pos) {
        return chunk.get_local(local_pos);
    }
    if local[1] < 0 {
        return BlockId::DarkStone;
    }
    if local[1] >= CHUNK_HEIGHT {
        return BlockId::Air;
    }
    let world = IVec3::new(
        chunk.coord.x * CHUNK_SIZE + local[0],
        local[1],
        chunk.coord.z * CHUNK_SIZE + local[2],
    );
    sampler.generated_block_at(world)
}

fn sample_tree_mass(
    sampler: &TerrainSampler,
    min_x: i32,
    min_z: i32,
    cell_size: i32,
    terrain_height: i32,
) -> (u8, i32) {
    let min_cell_x = floor_div(
        min_x - TerrainSampler::TREE_CELL_SIZE,
        TerrainSampler::TREE_CELL_SIZE,
    );
    let max_cell_x = floor_div(
        min_x + cell_size + TerrainSampler::TREE_CELL_SIZE,
        TerrainSampler::TREE_CELL_SIZE,
    );
    let min_cell_z = floor_div(
        min_z - TerrainSampler::TREE_CELL_SIZE,
        TerrainSampler::TREE_CELL_SIZE,
    );
    let max_cell_z = floor_div(
        min_z + cell_size + TerrainSampler::TREE_CELL_SIZE,
        TerrainSampler::TREE_CELL_SIZE,
    );
    let mut count = 0u8;
    let mut top = terrain_height;

    for cell_x in min_cell_x..=max_cell_x {
        for cell_z in min_cell_z..=max_cell_z {
            let Some(center) = sampler.tree_center(cell_x, cell_z) else {
                continue;
            };
            if center.x < min_x
                || center.x >= min_x + cell_size
                || center.y < min_z
                || center.y >= min_z + cell_size
            {
                continue;
            }
            let biome = sampler.biome_at(center.x, center.y);
            if matches!(biome, crate::world::Biome::Dry | crate::world::Biome::Snow) {
                continue;
            }
            count = count.saturating_add(1);
            top = top.max(sampler.height_at(center.x, center.y) + 7);
        }
    }

    (count, top)
}

fn push_lod_column(
    data: &mut MeshData,
    cells: &HashMap<(i32, i32), LodCellSample>,
    x: i32,
    z: i32,
    sample: LodCellSample,
    spec: VoxelLodSpec,
    alpha: f32,
) {
    let y = sample.height as f32 + spec.vertical_offset();
    let s = spec.cell_size as f32;
    let xf = x as f32;
    let zf = z as f32;

    push_world_quad(
        data,
        [
            [xf, y, zf],
            [xf + s, y, zf],
            [xf + s, y, zf + s],
            [xf, y, zf + s],
        ],
        IVec3::Y,
        sample.block,
        alpha,
    );

    for (dx, dz, normal) in [
        (-spec.cell_size, 0, IVec3::NEG_X),
        (spec.cell_size, 0, IVec3::X),
        (0, -spec.cell_size, IVec3::NEG_Z),
        (0, spec.cell_size, IVec3::Z),
    ] {
        let Some(neighbor) = cells.get(&(x + dx, z + dz)) else {
            continue;
        };
        if neighbor.height >= sample.height {
            continue;
        }
        push_lod_side(data, x, z, sample, neighbor.height, spec, normal, alpha);
    }
}

fn push_lod_side(
    data: &mut MeshData,
    x: i32,
    z: i32,
    sample: LodCellSample,
    low_height: i32,
    spec: VoxelLodSpec,
    normal: IVec3,
    alpha: f32,
) {
    let s = spec.cell_size as f32;
    let x0 = x as f32;
    let x1 = x0 + s;
    let z0 = z as f32;
    let z1 = z0 + s;
    let y0 = low_height as f32 + spec.vertical_offset();
    let y1 = sample.height as f32 + spec.vertical_offset();
    let block = lod_side_block(sample.block);

    let verts = match normal {
        IVec3::X => [[x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]],
        IVec3::NEG_X => [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]],
        IVec3::Z => [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
        _ => [[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]],
    };
    push_world_quad(data, verts, normal, block, alpha);
}

fn push_lod_tree_mass(
    data: &mut MeshData,
    x: i32,
    z: i32,
    sample: LodCellSample,
    spec: VoxelLodSpec,
    alpha: f32,
) {
    let canopy_height = (spec.cell_size / 2).clamp(2, 7) as f32;
    let base_y = (sample.tree_top as f32 - canopy_height).max(sample.height as f32 + 2.0);
    let size = spec.cell_size as f32;
    push_lod_box(
        data,
        Vec3::new(x as f32, base_y + spec.vertical_offset(), z as f32),
        Vec3::new(size, canopy_height, size),
        BlockId::Leaves,
        alpha,
    );

    if spec.cell_size <= 4 {
        let trunk_size = (spec.cell_size as f32 * 0.45).max(1.0);
        let inset = (size - trunk_size) * 0.5;
        push_lod_box(
            data,
            Vec3::new(
                x as f32 + inset,
                sample.height as f32 + spec.vertical_offset(),
                z as f32 + inset,
            ),
            Vec3::new(
                trunk_size,
                (base_y - sample.height as f32).max(2.0),
                trunk_size,
            ),
            BlockId::Wood,
            alpha,
        );
    }
}

fn push_lod_box(data: &mut MeshData, min: Vec3, size: Vec3, block: BlockId, alpha: f32) {
    let max = min + size;
    let x0 = min.x;
    let y0 = min.y;
    let z0 = min.z;
    let x1 = max.x;
    let y1 = max.y;
    let z1 = max.z;

    for (verts, normal) in [
        (
            [[x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]],
            IVec3::Y,
        ),
        (
            [[x0, y0, z0], [x0, y0, z1], [x1, y0, z1], [x1, y0, z0]],
            IVec3::NEG_Y,
        ),
        (
            [[x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]],
            IVec3::X,
        ),
        (
            [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]],
            IVec3::NEG_X,
        ),
        (
            [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
            IVec3::Z,
        ),
        (
            [[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]],
            IVec3::NEG_Z,
        ),
    ] {
        push_world_quad(data, verts, normal, block, alpha);
    }
}

fn push_world_quad(
    data: &mut MeshData,
    vertices: [[f32; 3]; 4],
    normal: IVec3,
    block: BlockId,
    alpha: f32,
) {
    let base = data.positions.len() as u32;
    data.positions.extend(vertices);
    let normal_array = [normal.x as f32, normal.y as f32, normal.z as f32];
    data.normals.extend([normal_array; 4]);
    let shade = face_shade(normal);
    for vertex in vertices {
        data.colors.push(procedural_face_color_with_alpha(
            block, normal, shade, vertex, alpha,
        ));
    }
    data.uvs
        .extend([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
    data.indices
        .extend([base, base + 1, base + 2, base, base + 2, base + 3]);
}

fn is_inside_chunk_local(local: [i32; 3]) -> bool {
    local[0] >= 0
        && local[0] < CHUNK_SIZE
        && local[1] >= 0
        && local[1] < CHUNK_HEIGHT
        && local[2] >= 0
        && local[2] < CHUNK_SIZE
}

fn push_quad(data: &mut MeshData, p: [i32; 3], du: [i32; 3], dv: [i32; 3], key: FaceKey) {
    let base = data.positions.len() as u32;
    let p0 = ivec_to_array(p);
    let p1 = ivec_to_array(add3(p, du));
    let p2 = ivec_to_array(add3(add3(p, du), dv));
    let p3 = ivec_to_array(add3(p, dv));

    let vertices = if key.normal.x + key.normal.y + key.normal.z > 0 {
        [p0, p1, p2, p3]
    } else {
        [p0, p3, p2, p1]
    };
    data.positions.extend(vertices);

    let normal = [
        key.normal.x as f32,
        key.normal.y as f32,
        key.normal.z as f32,
    ];
    data.normals.extend([normal; 4]);

    let shade = face_shade(key.normal);
    for vertex in vertices {
        data.colors
            .push(procedural_face_color(key.block, key.normal, shade, vertex));
    }

    let width = (du[0].abs() + du[1].abs() + du[2].abs()) as f32;
    let height = (dv[0].abs() + dv[1].abs() + dv[2].abs()) as f32;
    data.uvs
        .extend([[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]]);
    data.indices
        .extend([base, base + 1, base + 2, base, base + 2, base + 3]);
}

fn push_height_quad(
    data: &mut MeshData,
    sampler: &TerrainSampler,
    wx: i32,
    wz: i32,
    step: i32,
    vertical_offset: f32,
) {
    let base = data.positions.len() as u32;
    let corners = [
        (wx, wz),
        (wx + step, wz),
        (wx + step, wz + step),
        (wx, wz + step),
    ];
    let mut positions = Vec::with_capacity(4);
    for &(x, z) in &corners {
        let y = sampler.height_at(x, z) as f32 + vertical_offset;
        positions.push([x as f32, y, z as f32]);
    }
    let normal = height_quad_normal(positions[0], positions[1], positions[3]);
    for (index, &(x, z)) in corners.iter().enumerate() {
        data.positions.push(positions[index]);
        data.normals.push(normal);
        data.colors.push(procedural_face_color(
            sampler.top_block_at(x, z),
            IVec3::Y,
            0.94,
            positions[index],
        ));
    }
    data.uvs
        .extend([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
    data.indices
        .extend([base, base + 1, base + 2, base, base + 2, base + 3]);
}

fn ivec_to_array(v: [i32; 3]) -> [f32; 3] {
    [v[0] as f32, v[1] as f32, v[2] as f32]
}

fn add3(a: [i32; 3], b: [i32; 3]) -> [i32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn face_shade(normal: IVec3) -> f32 {
    if normal == IVec3::Y {
        1.0
    } else if normal == IVec3::NEG_Y {
        0.56
    } else if normal.x != 0 {
        0.82
    } else {
        0.74
    }
}

fn procedural_face_color(block: BlockId, normal: IVec3, shade: f32, vertex: [f32; 3]) -> [f32; 4] {
    procedural_face_color_with_alpha(block, normal, shade, vertex, 1.0)
}

fn procedural_face_color_with_alpha(
    block: BlockId,
    normal: IVec3,
    shade: f32,
    vertex: [f32; 3],
    alpha: f32,
) -> [f32; 4] {
    let vx = vertex[0].floor() as i32;
    let vy = vertex[1].floor() as i32;
    let vz = vertex[2].floor() as i32;
    let h = hash2(
        0xC010_7EAD ^ ((normal.x as u32) << 1) ^ ((normal.y as u32) << 7),
        vx.wrapping_add(vy.wrapping_mul(37)),
        vz.wrapping_sub(vy.wrapping_mul(19)),
    );
    let variation = 0.90 + ((h & 0xFF) as f32 / 255.0) * 0.16;
    let mut color = match block {
        BlockId::Grass if normal != IVec3::Y => {
            mix(BlockId::Dirt.color(1.0), [0.30, 0.54, 0.24, 1.0], 0.28)
        }
        BlockId::DryGrass if normal != IVec3::Y => {
            mix(BlockId::Sand.color(1.0), [0.52, 0.48, 0.24, 1.0], 0.24)
        }
        BlockId::Snow if normal != IVec3::Y => [0.70, 0.78, 0.82, 1.0],
        BlockId::Stone | BlockId::DarkStone if h % 13 == 0 => {
            mix(block.color(1.0), [0.62, 0.64, 0.62, 1.0], 0.25)
        }
        BlockId::Leaves if h % 5 == 0 => mix(block.color(1.0), [0.25, 0.58, 0.20, 1.0], 0.30),
        BlockId::Wood if normal.y == 0 => mix(block.color(1.0), [0.35, 0.18, 0.08, 1.0], 0.22),
        _ => block.color(1.0),
    };

    for channel in &mut color[0..3] {
        *channel = (*channel * shade * variation).clamp(0.0, 1.0);
    }
    color[3] = alpha.clamp(0.0, 1.0);
    color
}

fn mix(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
        1.0,
    ]
}

fn block_priority(block: BlockId) -> u32 {
    match block {
        BlockId::Snow => 7,
        BlockId::Grass | BlockId::DryGrass => 6,
        BlockId::Leaves => 5,
        BlockId::Sand | BlockId::Clay => 4,
        BlockId::Stone | BlockId::DarkStone => 3,
        BlockId::Dirt => 2,
        BlockId::Wood => 1,
        BlockId::Air | BlockId::Wool => 0,
    }
}

fn lod_side_block(block: BlockId) -> BlockId {
    match block {
        BlockId::Grass | BlockId::DryGrass | BlockId::Snow => BlockId::Dirt,
        other => other,
    }
}

fn radial_lod_alpha(radius: f32, spec: VoxelLodSpec) -> f32 {
    let fade = spec.fade_blocks.max(spec.cell_size) as f32;
    let inner = ((radius - spec.inner_radius_blocks as f32) / fade).clamp(0.0, 1.0);
    let outer = ((spec.outer_radius_blocks as f32 - radius) / fade).clamp(0.0, 1.0);
    inner.min(outer)
}

fn cell_radius_from_center(x: i32, z: i32, cell_size: i32, center_x: i32, center_z: i32) -> f32 {
    let half = cell_size as f32 * 0.5;
    ((x as f32 + half - center_x as f32).abs()).max((z as f32 + half - center_z as f32).abs())
}

fn align_down(value: i32, alignment: i32) -> i32 {
    floor_div(value, alignment) * alignment
}

fn align_up(value: i32, alignment: i32) -> i32 {
    align_down(value + alignment - 1, alignment)
}

fn height_quad_normal(p0: [f32; 3], p1: [f32; 3], p3: [f32; 3]) -> [f32; 3] {
    let a = Vec3::new(p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]);
    let b = Vec3::new(p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]);
    let n = b.cross(a).normalize_or_zero();
    if n == Vec3::ZERO {
        [0.0, 1.0, 0.0]
    } else {
        [n.x, n.y.max(0.2), n.z]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::{EditStore, TerrainSampler};
    use std::collections::HashMap;

    #[test]
    fn isolated_block_mesh_merges_to_six_quads() {
        let sampler = TerrainSampler::default();
        let mut edits = EditStore::default();
        let coord = ChunkCoord { x: 2000, z: 2000 };
        let mut chunk = Chunk::generate(coord, &sampler, &edits);
        for x in 0..CHUNK_SIZE {
            for y in 0..CHUNK_HEIGHT {
                for z in 0..CHUNK_SIZE {
                    chunk.set_local(IVec3::new(x, y, z), BlockId::Air);
                }
            }
        }
        chunk.set_local(IVec3::new(5, 5, 5), BlockId::Stone);
        edits.set(IVec3::new(0, 0, 0), BlockId::Air);
        let mesh = build_chunk_mesh(&chunk, &sampler);
        assert_eq!(mesh.quad_count(), 6);
    }

    #[test]
    fn flat_square_surface_is_greedily_merged() {
        let sampler = TerrainSampler::default();
        let coord = ChunkCoord { x: 2001, z: 2001 };
        let edits = EditStore::default();
        let mut chunk = Chunk::generate(coord, &sampler, &edits);
        for x in 0..CHUNK_SIZE {
            for y in 0..CHUNK_HEIGHT {
                for z in 0..CHUNK_SIZE {
                    chunk.set_local(IVec3::new(x, y, z), BlockId::Air);
                }
            }
        }
        for x in 0..2 {
            for z in 0..2 {
                chunk.set_local(IVec3::new(x, 0, z), BlockId::Grass);
            }
        }
        let mesh = build_chunk_mesh(&chunk, &sampler);
        assert!(
            mesh.quad_count() < 24,
            "expected greedy merging to reduce face count"
        );
    }

    #[test]
    fn dominant_lod_block_uses_count_then_readability_priority() {
        let mut counts = HashMap::new();
        counts.insert(BlockId::Dirt, 5);
        counts.insert(BlockId::Grass, 4);
        assert_eq!(choose_dominant_lod_block(&counts), BlockId::Dirt);

        counts.insert(BlockId::Grass, 5);
        assert_eq!(choose_dominant_lod_block(&counts), BlockId::Grass);
    }

    #[test]
    fn lod_cell_aggregation_is_bounded_by_sampled_heights() {
        let sampler = TerrainSampler::default();
        let min_x = -48;
        let min_z = 96;
        let cell_size = 8;
        let sample = sample_lod_cell(&sampler, min_x, min_z, cell_size);
        let mut min_height = i32::MAX;
        let mut max_height = i32::MIN;
        for x in min_x..min_x + cell_size {
            for z in min_z..min_z + cell_size {
                let height = sampler.height_at(x, z);
                min_height = min_height.min(height);
                max_height = max_height.max(height);
            }
        }

        assert!(sample.block.is_solid());
        assert!(sample.height >= min_height);
        assert!(sample.height <= max_height);
    }

    #[test]
    fn voxel_lod_mesh_generation_is_deterministic() {
        let sampler = TerrainSampler::default();
        let spec = VoxelLodSpec {
            inner_radius_blocks: 32,
            outer_radius_blocks: 96,
            cell_size: 8,
            vertical_offset_centi: -8,
            fade_blocks: 16,
        };
        let coord = ChunkCoord { x: 0, z: 0 };
        let a = build_voxel_lod_mesh(&sampler, coord, spec);
        let b = build_voxel_lod_mesh(&sampler, coord, spec);

        assert!(a.quad_count() > 0);
        assert_eq!(a.positions, b.positions);
        assert_eq!(a.normals, b.normals);
        assert_eq!(a.colors, b.colors);
        assert_eq!(a.indices, b.indices);
    }

    #[test]
    fn voxel_lod_tile_mesh_is_smaller_than_full_ring() {
        let sampler = TerrainSampler::default();
        let spec = VoxelLodSpec {
            inner_radius_blocks: 32,
            outer_radius_blocks: 160,
            cell_size: 4,
            vertical_offset_centi: -8,
            fade_blocks: 16,
        };
        let coord = ChunkCoord { x: 0, z: 0 };
        let full = build_voxel_lod_mesh(&sampler, coord, spec);
        let tile = build_voxel_lod_tile_mesh(&sampler, coord, spec, 64, 64, 64);

        assert!(tile.quad_count() > 0);
        assert!(tile.quad_count() < full.quad_count());
    }

    #[test]
    fn projected_pixel_size_shrinks_with_distance() {
        let near = projected_cell_pixels(4, 256.0, 1080.0, 75.0_f32.to_radians());
        let far = projected_cell_pixels(4, 1024.0, 1080.0, 75.0_f32.to_radians());
        assert!(near > far);
        assert!(distance_for_projected_pixels(8, 4.0, 1080.0, 75.0_f32.to_radians()) > 1000.0);
    }
}
