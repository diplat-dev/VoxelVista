use bevy::prelude::*;
use std::collections::HashMap;

pub const CHUNK_SIZE: i32 = 16;
pub const CHUNK_SIZE_USIZE: usize = CHUNK_SIZE as usize;
pub const CHUNK_HEIGHT: i32 = 96;
pub const CHUNK_HEIGHT_USIZE: usize = CHUNK_HEIGHT as usize;
pub const REACH_DISTANCE: f32 = 10.0;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum BlockId {
    Air = 0,
    Grass,
    Dirt,
    Stone,
    Sand,
    Clay,
    Snow,
    Wood,
    Leaves,
    Wool,
    DryGrass,
    DarkStone,
}

impl BlockId {
    pub const HOTBAR_BLOCKS: [BlockId; 9] = [
        BlockId::Grass,
        BlockId::Dirt,
        BlockId::Stone,
        BlockId::Wood,
        BlockId::Leaves,
        BlockId::Sand,
        BlockId::Clay,
        BlockId::Snow,
        BlockId::Wool,
    ];

    pub fn is_solid(self) -> bool {
        self != BlockId::Air
    }

    pub fn name(self) -> &'static str {
        match self {
            BlockId::Air => "Air",
            BlockId::Grass => "Grass",
            BlockId::Dirt => "Dirt",
            BlockId::Stone => "Stone",
            BlockId::Sand => "Sand",
            BlockId::Clay => "Clay",
            BlockId::Snow => "Snow",
            BlockId::Wood => "Wood",
            BlockId::Leaves => "Leaves",
            BlockId::Wool => "Wool",
            BlockId::DryGrass => "Dry Grass",
            BlockId::DarkStone => "Dark Stone",
        }
    }

    pub fn color(self, shade: f32) -> [f32; 4] {
        let base = match self {
            BlockId::Air => [0.0, 0.0, 0.0],
            BlockId::Grass => [0.30, 0.62, 0.25],
            BlockId::Dirt => [0.45, 0.29, 0.16],
            BlockId::Stone => [0.49, 0.50, 0.48],
            BlockId::Sand => [0.77, 0.69, 0.43],
            BlockId::Clay => [0.63, 0.48, 0.40],
            BlockId::Snow => [0.86, 0.91, 0.94],
            BlockId::Wood => [0.45, 0.27, 0.11],
            BlockId::Leaves => [0.18, 0.48, 0.18],
            BlockId::Wool => [0.86, 0.86, 0.80],
            BlockId::DryGrass => [0.55, 0.52, 0.26],
            BlockId::DarkStone => [0.32, 0.34, 0.34],
        };
        [
            (base[0] * shade).clamp(0.0, 1.0),
            (base[1] * shade).clamp(0.0, 1.0),
            (base[2] * shade).clamp(0.0, 1.0),
            1.0,
        ]
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Component)]
pub struct ChunkCoord {
    pub x: i32,
    pub z: i32,
}

impl ChunkCoord {
    pub fn from_world_block(pos: IVec3) -> Self {
        Self {
            x: floor_div(pos.x, CHUNK_SIZE),
            z: floor_div(pos.z, CHUNK_SIZE),
        }
    }

    pub fn from_world_position(pos: Vec3) -> Self {
        Self::from_world_block(world_to_block(pos))
    }

    pub fn origin(self) -> Vec3 {
        Vec3::new(
            (self.x * CHUNK_SIZE) as f32,
            0.0,
            (self.z * CHUNK_SIZE) as f32,
        )
    }

    pub fn distance_chebyshev(self, other: ChunkCoord) -> i32 {
        (self.x - other.x).abs().max((self.z - other.z).abs())
    }
}

#[derive(Clone)]
pub struct Chunk {
    pub coord: ChunkCoord,
    blocks: Vec<BlockId>,
}

impl Chunk {
    pub fn generate(coord: ChunkCoord, sampler: &TerrainSampler, edits: &EditStore) -> Self {
        let mut chunk = Self {
            coord,
            blocks: vec![BlockId::Air; CHUNK_SIZE_USIZE * CHUNK_HEIGHT_USIZE * CHUNK_SIZE_USIZE],
        };

        for lx in 0..CHUNK_SIZE {
            for lz in 0..CHUNK_SIZE {
                let wx = coord.x * CHUNK_SIZE + lx;
                let wz = coord.z * CHUNK_SIZE + lz;
                let column = sampler.column(wx, wz);
                let max_y = column.height.min(CHUNK_HEIGHT - 1);
                for y in 0..=max_y {
                    let block = sampler.base_block_for_y(y, column);
                    chunk.set_local(IVec3::new(lx, y, lz), block);
                }
            }
        }

        chunk.add_trees(sampler);
        chunk.apply_edits(edits);
        chunk
    }

    pub fn get_local(&self, pos: IVec3) -> BlockId {
        if !Self::contains_local(pos) {
            return BlockId::Air;
        }
        self.blocks[Self::index(pos)]
    }

    pub fn set_local(&mut self, pos: IVec3, block: BlockId) {
        if Self::contains_local(pos) {
            let index = Self::index(pos);
            self.blocks[index] = block;
        }
    }

    pub fn get_world(&self, world_pos: IVec3) -> BlockId {
        self.get_local(local_block_pos(world_pos))
    }

    pub fn set_world(&mut self, world_pos: IVec3, block: BlockId) {
        self.set_local(local_block_pos(world_pos), block);
    }

    pub fn contains_local(pos: IVec3) -> bool {
        pos.x >= 0
            && pos.x < CHUNK_SIZE
            && pos.y >= 0
            && pos.y < CHUNK_HEIGHT
            && pos.z >= 0
            && pos.z < CHUNK_SIZE
    }

    pub fn index(pos: IVec3) -> usize {
        debug_assert!(Self::contains_local(pos));
        ((pos.y as usize * CHUNK_SIZE_USIZE + pos.z as usize) * CHUNK_SIZE_USIZE) + pos.x as usize
    }

    fn apply_edits(&mut self, edits: &EditStore) {
        let min_x = self.coord.x * CHUNK_SIZE;
        let min_z = self.coord.z * CHUNK_SIZE;
        for (&pos, &block) in edits.blocks.iter() {
            if pos.x >= min_x
                && pos.x < min_x + CHUNK_SIZE
                && pos.z >= min_z
                && pos.z < min_z + CHUNK_SIZE
                && pos.y >= 0
                && pos.y < CHUNK_HEIGHT
            {
                self.set_world(pos, block);
            }
        }
    }

    fn add_trees(&mut self, sampler: &TerrainSampler) {
        let min_x = self.coord.x * CHUNK_SIZE - 5;
        let max_x = (self.coord.x + 1) * CHUNK_SIZE + 5;
        let min_z = self.coord.z * CHUNK_SIZE - 5;
        let max_z = (self.coord.z + 1) * CHUNK_SIZE + 5;
        let min_cell_x = floor_div(min_x, TerrainSampler::TREE_CELL_SIZE);
        let max_cell_x = floor_div(max_x, TerrainSampler::TREE_CELL_SIZE);
        let min_cell_z = floor_div(min_z, TerrainSampler::TREE_CELL_SIZE);
        let max_cell_z = floor_div(max_z, TerrainSampler::TREE_CELL_SIZE);

        for cell_x in min_cell_x..=max_cell_x {
            for cell_z in min_cell_z..=max_cell_z {
                let Some(center) = sampler.tree_center(cell_x, cell_z) else {
                    continue;
                };
                if center.x < min_x || center.x >= max_x || center.y < min_z || center.y >= max_z {
                    continue;
                }
                let biome = sampler.biome_at(center.x, center.y);
                if matches!(biome, Biome::Dry | Biome::Snow) {
                    continue;
                }
                let ground_y = sampler.height_at(center.x, center.y);
                let trunk_height =
                    4 + (hash2(sampler.seed ^ 0xA53C_91E7, center.x, center.y) % 3) as i32;

                for y in ground_y + 1..=ground_y + trunk_height {
                    self.set_world_if_inside(IVec3::new(center.x, y, center.y), BlockId::Wood);
                }

                let leaf_center_y = ground_y + trunk_height;
                for dx in -2i32..=2i32 {
                    for dz in -2i32..=2i32 {
                        for dy in -1i32..=2i32 {
                            let radius = dx.abs() + dz.abs() + dy.max(0);
                            if radius <= 3 {
                                let pos =
                                    IVec3::new(center.x + dx, leaf_center_y + dy, center.y + dz);
                                if self.get_world_if_inside(pos) == Some(BlockId::Air) {
                                    self.set_world_if_inside(pos, BlockId::Leaves);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn set_world_if_inside(&mut self, pos: IVec3, block: BlockId) {
        if ChunkCoord::from_world_block(pos) == self.coord && pos.y >= 0 && pos.y < CHUNK_HEIGHT {
            self.set_world(pos, block);
        }
    }

    fn get_world_if_inside(&self, pos: IVec3) -> Option<BlockId> {
        (ChunkCoord::from_world_block(pos) == self.coord && pos.y >= 0 && pos.y < CHUNK_HEIGHT)
            .then(|| self.get_world(pos))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TerrainColumn {
    pub height: i32,
    pub biome: Biome,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Biome {
    Meadow,
    Dry,
    Snow,
    Highlands,
}

#[derive(Clone, Copy, Debug, Resource)]
pub struct TerrainSampler {
    pub seed: u32,
}

impl Default for TerrainSampler {
    fn default() -> Self {
        Self { seed: 0x5EED_7175 }
    }
}

impl TerrainSampler {
    pub const TREE_CELL_SIZE: i32 = 9;

    pub fn column(&self, x: i32, z: i32) -> TerrainColumn {
        TerrainColumn {
            height: self.height_at(x, z),
            biome: self.biome_at(x, z),
        }
    }

    pub fn height_at(&self, x: i32, z: i32) -> i32 {
        let broad = fractal_noise(self.seed, x as f32, z as f32, 140.0, 4, 0.52);
        let hills = fractal_noise(self.seed ^ 0xBEEF_4411, x as f32, z as f32, 42.0, 3, 0.54);
        let ridges = fractal_noise(self.seed ^ 0x7A11_03C9, x as f32, z as f32, 230.0, 4, 0.58);
        let ridge_gain = ((ridges - 0.56) * 2.8).max(0.0);
        let raw = 28.0 + broad * 23.0 + hills * 12.0 + ridge_gain * 46.0;
        raw.round().clamp(6.0, (CHUNK_HEIGHT - 8) as f32) as i32
    }

    pub fn biome_at(&self, x: i32, z: i32) -> Biome {
        let moisture = value_noise(self.seed ^ 0xCAFE_1777, x as f32, z as f32, 260.0);
        let temperature = value_noise(self.seed ^ 0x51F1_EA5E, x as f32, z as f32, 310.0);
        let height = self.height_at_raw_without_biome(x, z);
        if temperature < 0.28 || height > 68.0 {
            Biome::Snow
        } else if moisture < 0.27 {
            Biome::Dry
        } else if height > 55.0 {
            Biome::Highlands
        } else {
            Biome::Meadow
        }
    }

    pub fn base_block_for_y(&self, y: i32, column: TerrainColumn) -> BlockId {
        if y == column.height {
            match column.biome {
                Biome::Meadow => BlockId::Grass,
                Biome::Dry => BlockId::DryGrass,
                Biome::Snow => BlockId::Snow,
                Biome::Highlands => BlockId::Grass,
            }
        } else if y > column.height - 4 {
            match column.biome {
                Biome::Dry => BlockId::Sand,
                Biome::Snow => BlockId::Dirt,
                Biome::Highlands if y < column.height - 1 => BlockId::Stone,
                _ => BlockId::Dirt,
            }
        } else if y < 14 {
            BlockId::DarkStone
        } else if matches!(column.biome, Biome::Dry) && y > column.height - 7 {
            BlockId::Clay
        } else {
            BlockId::Stone
        }
    }

    pub fn generated_block_at(&self, pos: IVec3) -> BlockId {
        if pos.y < 0 {
            return BlockId::DarkStone;
        }
        if pos.y >= CHUNK_HEIGHT {
            return BlockId::Air;
        }
        let column = self.column(pos.x, pos.z);
        if pos.y > column.height {
            BlockId::Air
        } else {
            self.base_block_for_y(pos.y, column)
        }
    }

    pub fn top_block_at(&self, x: i32, z: i32) -> BlockId {
        let column = self.column(x, z);
        self.base_block_for_y(column.height, column)
    }

    pub fn tree_center(&self, cell_x: i32, cell_z: i32) -> Option<IVec2> {
        let h = hash2(self.seed ^ 0x7EED_7EED, cell_x, cell_z);
        if h % 100 >= 23 {
            return None;
        }
        let ox = 2 + ((h >> 8) % (Self::TREE_CELL_SIZE as u32 - 4)) as i32;
        let oz = 2 + ((h >> 17) % (Self::TREE_CELL_SIZE as u32 - 4)) as i32;
        Some(IVec2::new(
            cell_x * Self::TREE_CELL_SIZE + ox,
            cell_z * Self::TREE_CELL_SIZE + oz,
        ))
    }

    fn height_at_raw_without_biome(&self, x: i32, z: i32) -> f32 {
        let broad = fractal_noise(self.seed, x as f32, z as f32, 140.0, 4, 0.52);
        let hills = fractal_noise(self.seed ^ 0xBEEF_4411, x as f32, z as f32, 42.0, 3, 0.54);
        28.0 + broad * 23.0 + hills * 12.0
    }
}

#[derive(Clone, Default, Resource)]
pub struct EditStore {
    blocks: HashMap<IVec3, BlockId>,
}

impl EditStore {
    pub fn set(&mut self, pos: IVec3, block: BlockId) {
        self.blocks.insert(pos, block);
    }

    pub fn get(&self, pos: IVec3) -> Option<BlockId> {
        self.blocks.get(&pos).copied()
    }

    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoxelRaycastHit {
    pub block: IVec3,
    pub normal: IVec3,
    pub block_id: BlockId,
    pub distance: f32,
}

pub fn raycast_voxels<F>(
    origin: Vec3,
    direction: Vec3,
    max_distance: f32,
    mut block_at: F,
) -> Option<VoxelRaycastHit>
where
    F: FnMut(IVec3) -> BlockId,
{
    let direction = direction.normalize_or_zero();
    if direction == Vec3::ZERO {
        return None;
    }

    let mut previous_cell = world_to_block(origin);
    let mut t = 0.0;
    while t <= max_distance {
        let cell = world_to_block(origin + direction * t);
        if cell != previous_cell {
            let block = block_at(cell);
            if block.is_solid() {
                let mut normal = previous_cell - cell;
                if normal == IVec3::ZERO || normal.abs().element_sum() != 1 {
                    normal = major_axis_normal(-direction);
                }
                return Some(VoxelRaycastHit {
                    block: cell,
                    normal,
                    block_id: block,
                    distance: t,
                });
            }
            previous_cell = cell;
        }
        t += 0.035;
    }

    None
}

pub fn world_to_block(pos: Vec3) -> IVec3 {
    IVec3::new(
        pos.x.floor() as i32,
        pos.y.floor() as i32,
        pos.z.floor() as i32,
    )
}

pub fn local_block_pos(world_pos: IVec3) -> IVec3 {
    IVec3::new(
        mod_floor(world_pos.x, CHUNK_SIZE),
        world_pos.y,
        mod_floor(world_pos.z, CHUNK_SIZE),
    )
}

pub fn floor_div(value: i32, divisor: i32) -> i32 {
    let mut result = value / divisor;
    let remainder = value % divisor;
    if remainder != 0 && ((remainder > 0) != (divisor > 0)) {
        result -= 1;
    }
    result
}

pub fn mod_floor(value: i32, divisor: i32) -> i32 {
    let mut result = value % divisor;
    if result < 0 {
        result += divisor.abs();
    }
    result
}

pub fn hash2(seed: u32, x: i32, z: i32) -> u32 {
    let mut h = seed ^ (x as u32).wrapping_mul(0x9E37_79B1);
    h ^= (z as u32).wrapping_mul(0x85EB_CA77);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    h ^ (h >> 16)
}

fn value_noise(seed: u32, x: f32, z: f32, scale: f32) -> f32 {
    let sx = x / scale;
    let sz = z / scale;
    let x0 = sx.floor() as i32;
    let z0 = sz.floor() as i32;
    let tx = smoothstep(sx - x0 as f32);
    let tz = smoothstep(sz - z0 as f32);

    let h00 = unit_hash(seed, x0, z0);
    let h10 = unit_hash(seed, x0 + 1, z0);
    let h01 = unit_hash(seed, x0, z0 + 1);
    let h11 = unit_hash(seed, x0 + 1, z0 + 1);
    let a = lerp(h00, h10, tx);
    let b = lerp(h01, h11, tx);
    lerp(a, b, tz)
}

fn fractal_noise(seed: u32, x: f32, z: f32, scale: f32, octaves: usize, persistence: f32) -> f32 {
    let mut total = 0.0;
    let mut amplitude = 1.0;
    let mut frequency = 1.0;
    let mut norm = 0.0;
    for octave in 0..octaves {
        total += value_noise(
            seed ^ ((octave as u32).wrapping_mul(0x632B_E5AB)),
            x * frequency,
            z * frequency,
            scale,
        ) * amplitude;
        norm += amplitude;
        amplitude *= persistence;
        frequency *= 2.0;
    }
    total / norm.max(0.0001)
}

fn unit_hash(seed: u32, x: i32, z: i32) -> f32 {
    (hash2(seed, x, z) as f32) / (u32::MAX as f32)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn smoothstep(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

fn major_axis_normal(v: Vec3) -> IVec3 {
    let av = v.abs();
    if av.x >= av.y && av.x >= av.z {
        IVec3::new(v.x.signum() as i32, 0, 0)
    } else if av.y >= av.z {
        IVec3::new(0, v.y.signum() as i32, 0)
    } else {
        IVec3::new(0, 0, v.z.signum() as i32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_index_is_stable_and_unique_for_corners() {
        let a = Chunk::index(IVec3::new(0, 0, 0));
        let b = Chunk::index(IVec3::new(15, 0, 0));
        let c = Chunk::index(IVec3::new(0, 95, 15));
        assert_ne!(a, b);
        assert_ne!(a, c);
        assert_ne!(b, c);
        assert_eq!(a, 0);
    }

    #[test]
    fn negative_world_positions_map_to_expected_chunks_and_locals() {
        let pos = IVec3::new(-1, 10, -17);
        assert_eq!(
            ChunkCoord::from_world_block(pos),
            ChunkCoord { x: -1, z: -2 }
        );
        assert_eq!(local_block_pos(pos), IVec3::new(15, 10, 15));
    }

    #[test]
    fn terrain_sampling_is_deterministic() {
        let sampler = TerrainSampler::default();
        let a = sampler.column(-123, 456);
        let b = sampler.column(-123, 456);
        assert_eq!(a.height, b.height);
        assert_eq!(a.biome, b.biome);
    }

    #[test]
    fn edit_store_overrides_generated_chunk() {
        let sampler = TerrainSampler::default();
        let coord = ChunkCoord { x: 0, z: 0 };
        let pos = IVec3::new(3, 30, 4);
        let mut edits = EditStore::default();
        edits.set(pos, BlockId::Wool);
        let chunk = Chunk::generate(coord, &sampler, &edits);
        assert_eq!(chunk.get_world(pos), BlockId::Wool);
    }

    #[test]
    fn raycast_reports_hit_face_normal() {
        let hit = raycast_voxels(Vec3::new(0.5, 0.5, -2.0), Vec3::Z, 5.0, |pos| {
            if pos == IVec3::new(0, 0, 0) {
                BlockId::Stone
            } else {
                BlockId::Air
            }
        })
        .expect("expected ray to hit test block");

        assert_eq!(hit.block, IVec3::new(0, 0, 0));
        assert_eq!(hit.normal, IVec3::new(0, 0, -1));
        assert_eq!(hit.block_id, BlockId::Stone);
    }
}
