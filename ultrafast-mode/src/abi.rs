// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The structs `cuda/common.h` shares with the host, field for field.
//! `Solver::new` compares their sizes with the device's.

pub const WALL: i32 = 0;
pub const OPEN: i32 = 1;
pub const NONE: i32 = 2;
pub const C_STEP: usize = 0;
pub const C_PCG: usize = 1;
pub const C_PAIR: usize = 2;
pub const MAX_LEVELS: usize = 16;
pub const MAX_HARMONICS: usize = 8;
pub const MODES: usize = 16;
pub const FIRST: usize = 4;
pub const SKIN_SUMS: usize = 10;

pub type Ptr = u64;

/// Every struct here is plain numbers; all zero bits is a value of each.
pub trait Pod: Copy {
    fn zeroed() -> Self {
        // SAFETY: see the trait's contract.
        unsafe { std::mem::zeroed() }
    }
}
macro_rules! pod { ($($t:ty),*) => { $(impl Pod for $t {})* } }
pod!(u8, u16, i32, i64, u64, f32, f64, Level, Motion, Gas, Ctl, Row, Globals, Wall, Skin, Steam, Face, Point);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Level {
    pub n: [i32; 3],
    pub s: [i32; 3],
    pub mid: [i32; 3],
    pub sh: [i32; 3],
    pub co: [i32; 3],
    pub cells: i32,
    pub b: [Ptr; 3],
    pub di: Ptr,
    pub r: Ptr,
    pub x: Ptr,
    pub t: Ptr,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Motion {
    pub kind: i32,
    pub rows: i32,
    pub count: [i32; 6],
    pub ramp: f64,
    pub amp: [[f64; MAX_HARMONICS]; 6],
    pub period: [[f64; MAX_HARMONICS]; 6],
    pub phase: [[f64; MAX_HARMONICS]; 6],
    pub table: Ptr,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Gas {
    pub p: f64,
    pub rho: f64,
    pub mass: f64,
    pub energy: f64,
    pub t: f64,
    pub t_sat: f64,
    pub enthalpy: f64,
    pub mean: f64,
    pub side: f64,
    pub exact: [f64; 2],
    pub made: f64,
    pub left: f64,
    pub vented: f64,
    pub vent: f64,
    pub surf: [f32; 2],
    pub moved: [f32; 2],
    pub off: f32,
    pub thin: f32,
    pub kd: f32,
    pub vol: [f32; 2],
    pub flow: f32,
    pub sink: f32,
    pub pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Ctl {
    pub t: f64,
    pub t_stop: f64,
    pub t_end: f64,
    pub dt: f64,
    pub dt_prev: f64,
    pub kick: f64,
    pub dt_free: f64,
    pub geff: [f64; 3],
    pub om: [f64; 3],
    pub omd: [f64; 3],
    pub pose: [f64; 6],
    pub rz: f64,
    pub rz_old: f64,
    pub rr: f64,
    pub rr0: f64,
    pub tol2: f64,
    pub u_sum: f64,
    pub u_max: f64,
    pub step: i64,
    pub iters: i64,
    pub sums: [i64; 8],
    pub fg: [f32; 3],
    pub fw: [f32; 3],
    pub fwd: [f32; 3],
    pub phi0: f32,
    pub fkick: f32,
    pub alpha: f32,
    pub beta: f32,
    pub lam: f32,
    pub cond: [i32; 4],
    pub hold: i32,
    pub diverged: i32,
    pub n_batch: i32,
    pub batch_max: i32,
    pub pairs: i32,
    pub npairs: i32,
    pub it: i32,
    pub it_peak: i32,
    pub unconverged: i32,
    pub warm: i32,
    pub pairs_peak: i32,
    pub pad: i32,
    pub evaporated: f64,
    pub heat: [f64; 2],
    pub area: f64,
    pub age: f64,
    pub warm_max: f64,
    pub content: [f64; 2],
    pub left_out: f64,
    pub out: f64,
    pub out_step: f64,
    pub p_level: f64,
    pub volume0: f64,
    pub due: [f64; 2],
    pub mend_volume: f64,
    pub mend_heat: [f64; 2],
    pub mended_volume: f64,
    pub mended_heat: [f64; 2],
    pub owed: i64,
    pub side: [i64; 2],
    pub energy: i64,
    pub power: [i64; 2],
    pub own: i64,
    pub kinetic: f64,
    pub half_work: f64,
    pub kinetic_mean: f64,
    pub loss_mean: f64,
    pub breaking: f64,
    pub liquid_mean: f64,
    pub lost: f64,
    pub broke: f64,
    pub near: f64,
    pub depth: f64,
    pub busy: i32,
    pub too_old: f32,
    pub b_break: f32,
    pub exchange: f32,
    pub gas: Gas,
    pub skin: [i64; SKIN_SUMS],
    pub boiled: f64,
    pub crest: f64,
    pub crests: [i64; 2],
    pub hottest: i64,
    pub crested: i32,
    pub mix: f32,
}

/// See `writeRow` in cuda/uf.cu for the columns.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Row {
    pub v: [f64; 66],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Wall {
    pub m: [f32; 3],
    pub w: f32,
    pub area: f32,
    pub id: i32,
    pub listed: i32,
    pub layer: i16,
    pub shut: i16,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Skin {
    pub y: [[f32; MODES]; 2],
    pub t: f32,
    pub t0: f32,
    pub wet: f32,
    pub area: f32,
    pub id: i32,
    pub inner: i32,
    pub next: i32,
    pub dir: i32,
    pub patch: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Face {
    pub id: i32,
    pub d: i16,
    pub open: i16,
    pub lo: f32,
    pub hi: f32,
    pub cap: f32,
    pub n: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Point {
    pub id: i32,
    pub x: [f32; 3],
    pub n: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Steam {
    pub y: i64,
    pub to: i32,
    pub out: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Outside {
    pub kind: i32,
    pub layer: i32,
    pub q: f32,
    pub h: f32,
    pub t: f32,
    pub cap: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Globals {
    pub l: [Level; MAX_LEVELS],
    pub nlev: i32,
    pub tail: i32,
    pub three: i32,
    pub side: [i32; 6],
    pub it_max: i32,
    pub h: [f32; 3],
    pub rh: [f32; 3],
    pub w: [f32; 3],
    pub hmin: f32,
    pub rho1: f32,
    pub rho2: f32,
    pub mu1: f32,
    pub mu2: f32,
    pub pfix: [f32; 6],
    pub rc: [f32; 3],
    pub xref: [f32; 3],
    pub xmid: [f32; 3],
    pub grav: [f64; 3],
    pub centre: [f64; 3],
    pub mid: [f64; 3],
    pub rref: [f64; 3],
    pub max_co: f64,
    pub wave_h: f64,
    pub visc_dt: f64,
    pub motion_dt: f64,
    pub dt_max: f64,
    pub tol_rel: f64,
    pub tol_abs: f64,
    pub u_bound: f64,
    pub mot: Motion,
    pub a: [Ptr; 2],
    pub q: [[Ptr; 3]; 2],
    pub u: [Ptr; 3],
    pub f: Ptr,
    pub phi: Ptr,
    pub p: Ptr,
    pub pd: Ptr,
    pub ap: Ptr,
    pub c: Ptr,
    pub part: Ptr,
    pub ipart: Ptr,
    pub ctl: Ptr,
    pub ring: Ptr,
    pub handle: [u64; 4],
    pub heat: i32,
    pub sealed: i32,
    pub renew: f32,
    pub w1: f64,
    pub still: f64,
    pub whole: f64,
    pub mixes: f64,
    pub kd: [f32; 2],
    pub vol: [f32; 2],
    pub tbc: [i32; 6],
    pub tval: [[f32; 2]; 6],
    pub th: [[Ptr; 2]; 2],
    pub th0: Ptr,
    pub tau: [Ptr; 2],
    pub area: Ptr,
    pub face: Ptr,
    pub awake: Ptr,
    pub grid: [i32; 2],
    pub rate: [Ptr; 2],
    pub owed: [Ptr; 2],
    pub counted: f64,
    pub open: [Ptr; 3],
    pub cap: Ptr,
    pub real: [Ptr; 2],
    pub slot: Ptr,
    pub wall: Ptr,
    pub plane: [Ptr; 2],
    pub rim_plane: Ptr,
    pub rim: Ptr,
    pub busy: Ptr,
    pub near: Ptr,
    pub walls: i32,
    pub wbc: i32,
    pub cuts: i32,
    pub opens: i32,
    pub second: i32,
    pub rims: i32,
    pub nears: [i32; 5],
    pub wval: [f32; 2],
    pub pad: [i32; 3],
    pub user: [i32; 3],
    pub law: Ptr,
    pub law_p0: f64,
    pub law_dp: f64,
    pub law_drho: f64,
    pub p_low: f64,
    pub p_high: f64,
    pub t_start: f64,
    pub latent: f64,
    pub rho_l: f64,
    pub rho_g: f64,
    pub cp_g: f64,
    pub cv_g: f64,
    pub space: f64,
    pub lap: f64,
    pub src: Ptr,
    pub made: Ptr,
    pub gas_age: [Ptr; 2],
    pub p_vent: f64,
    pub expand: [f32; 2],
    pub level: [f32; 2],
    pub skin: Ptr,
    pub gain: [Ptr; 2],
    pub skin_cell: Ptr,
    pub skins: i32,
    pub skin_cells: i32,
    pub outside: [Outside; 6],
    pub kappa: [f32; 2],
    pub cell_volume: f32,
    pub modes_rest: f32,
    pub mode_rate: [f32; MODES],
    pub mode_share: [f32; MODES],
    pub mode_far: [f32; FIRST],
    pub pad2: f32,
    pub boil: Ptr,
    pub steam: Ptr,
    pub boil_p0: f32,
    pub boil_dp: f32,
    pub boil_x0: f32,
    pub boil_dx: f32,
    pub p_gas: f32,
    pub bulk: f32,
    pub load_face: Ptr,
    pub load_point: Ptr,
    pub load_part: Ptr,
    pub load_sum: Ptr,
    pub load_ring: Ptr,
    pub load_phi: Ptr,
    pub load_first: Ptr,
    pub load_faces: i32,
    pub load_patches: i32,
    pub load_points: i32,
    pub load_len: i32,
    pub load_blocks: i32,
    pub load_area: [f32; 3],
}
