// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! A cryogen by its name: its liquid and its vapour at saturation, from the
//! triple point to 0.9 of the critical temperature. Host only, in f64, without
//! dependencies, and nothing of this crate in it: the file is meant to be
//! copied as it is.
//!
//! One equation for the Helmholtz energy a fluid gives the densities, the
//! pressure, the latent heat and both heat capacities. Saturation is where the
//! two phases have the same pressure and the same Gibbs energy; no separate
//! curves are fitted to it, so these numbers agree with one another.
//!
//! Every coefficient was read in the source named here (all opened 2026-12-25):
//!
//!   nitrogen      Span, Lemmon, Jacobsen, Wagner, Yokozeki, J. Phys. Chem.
//!                 Ref. Data 29 (2000) 1361, Tables 17 and 18, Eq. 49; 63.151
//!                 to 1000 K
//!   hydrogen      Leachman, Jacobsen, Penoncello, Lemmon, same journal 38
//!                 (2009) 721, Tables 4 to 7; from the triple point to 1000 K
//!   CO2           Span, Wagner, same journal 25 (1996) 1509, Tables 27 and
//!                 31; 216.592 to 1100 K
//!   methane       Setzmann, Wagner, same journal 20 (1991) 1061, Tables 33
//!                 and 35; 90.6941 to 625 K
//!   oxygen        Schmidt and Wagner's equation (1985) as given by Stewart,
//!                 Jacobsen, Wagner, same journal 20 (1991) 917, Table 4 and
//!                 Eq. 11; 54.361 to 300 K. Its temperatures are of the scale
//!                 of 1968 and are taken as they are
//!   mu, kappa     nitrogen, oxygen: Lemmon, Jacobsen, Int. J. Thermophys. 25
//!                 (2004) 21, Tables I to IV; all liquid and vapour states
//!                 hydrogen, mu, both kinds: the dilute gas from Assael,
//!                 Mixafendi, Wakeham, J. Phys. Chem. Ref. Data 15 (1986)
//!                 1315, Eqs. 1 and 3, Table 2, normal hydrogen, 20 to 2200 K,
//!                 continued here to the triple point; the rest from McCarty,
//!                 Weber, NBS Technical Note 617 (1972) Eqs. 14 to 16,
//!                 parahydrogen under 100 K after Diller. Eq. 15 prints its
//!                 third coefficient as 3868.092, which misses the note's own
//!                 table of saturated states by a factor of up to 3; with
//!                 38680.92, which stands here, the table comes back within
//!                 0.4 % from 25 to 30 K and 2.1 % at 14.4 K
//!                 hydrogen, kappa: Assael et al., J. Phys. Chem. Ref. Data 40
//!                 (2011) 033101, Tables 2 and 5; triple point to 1000 K
//!                 CO2, mu: Fenghour, Wakeham, Vesovic, same journal 27 (1998)
//!                 31, Tables 1 and 3; 200 to 1500 K
//!                 CO2, kappa: Huber et al., same journal 45 (2016) 013102,
//!                 Tables 3 and 4; triple point to 1100 K
//!                 methane: Friend, Ely, Ingham, same journal 18 (1989) 583,
//!                 Tables 1, 8, 9 and 10; 91 to 600 K. Eq. 16 prints 11 for
//!                 the liquid's reduced density of saturation, which misses the
//!                 paper's own Table A2 by a third; 1 gives the table, and is
//!                 what stands here
//!   sigma         hydrogen: Corruccini, NBS Technical Note 322 (1965), as
//!                 given in Technical Note 617, Eq. 17; measured to the boiling
//!                 point alone
//!                 CO2: Jasper, J. Phys. Chem. Ref. Data 1 (1972) 841, Table
//!                 29; -30 to 30 C, continued to the triple point
//!                 nitrogen, oxygen, methane: a fit of ours, A (1 - T/Tc)^n, to
//!                 measured points of Baidakov, Kaverin, Andbaeva, Fluid Phase
//!                 Equilib. 270 (2008) 116 (80 to 120 and 80 to 132 K) and of
//!                 Baidakov et al., same journal 301 (2011) 67 (95 to 170 K),
//!                 read in NIST's ThermoML archive; it is within 0.7, 0.3 and
//!                 1.1 % of them

use std::f64::consts::PI;

/// Boltzmann's constant, J/K.
const BOLTZMANN: f64 = 1.380658e-23;
/// No numbers are given above this part of the critical temperature.
pub const HIGHEST: f64 = 0.9;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fluid {
    Nitrogen,
    Parahydrogen,
    NormalHydrogen,
    CarbonDioxide,
    Methane,
    Oxygen,
}
use Fluid::*;
pub const FLUIDS: [Fluid; 6] = [Nitrogen, Parahydrogen, NormalHydrogen, CarbonDioxide, Methane, Oxygen];

/// SI: kg/m3, Pa s, J/(kg K), W/(m K).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Phase {
    pub rho: f64,
    pub mu: f64,
    pub cp: f64,
    pub kappa: f64,
}

/// A gas by its temperature and density.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gas {
    /// Pa.
    pub p: f64,
    /// dp/dT at constant density, Pa/K.
    pub slope: f64,
    /// J/(kg K).
    pub cv: f64,
    pub cp: f64,
}

/// Liquid and vapour in equilibrium. SI; the molar mass in kg/mol.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Saturated {
    pub t: f64,
    pub p: f64,
    pub liquid: Phase,
    pub vapour: Phase,
    /// J/kg.
    pub latent: f64,
    /// N/m.
    pub sigma: f64,
    pub molar_mass: f64,
}

/// One term n delta^d tau^t, times what its kind says.
#[derive(Clone, Copy)]
enum Term {
    /// exp(-delta^c); c = 0 is a factor of 1.
    P(f64, f64, f64, i32),
    /// exp(-a (delta - e)^2 - b (tau - g)^2): n, d, t, a, b, g, e.
    G(f64, f64, f64, f64, f64, f64, f64),
    /// Span and Wagner's term for the critical point: n, a, b, B, C.
    N(f64, f64, f64, f64, f64),
}
use Term::*;

/// cp of the ideal gas over R.
struct Ideal {
    /// n T^m.
    powers: &'static [(f64, f64)],
    /// a u^2 e^u/(e^u - 1)^2, u = theta Tc/T.
    vibrations: &'static [(f64, f64)],
    /// Oxygen's low electronic state: a and its temperature.
    electrons: Option<(f64, f64)>,
}

struct Equation {
    /// J/(kg K).
    r: f64,
    /// kg/mol.
    molar_mass: f64,
    /// K, Pa, kg/m3.
    tc: f64,
    pc: f64,
    rhoc: f64,
    triple: f64,
    /// Near the pressure of the triple point, Pa: where the search starts.
    pt: f64,
    ideal: Ideal,
    residual: &'static [Term],
    /// A, N/m, n and Tc, K, of the surface tension.
    sigma: (f64, f64, f64),
}

static NITROGEN: Equation = Equation {
    r: 8.314510 / 28.01348e-3,
    molar_mass: 28.01348e-3,
    tc: 126.192,
    pc: 3.3958e6,
    rhoc: 11.1839 * 28.01348,
    triple: 63.151,
    pt: 12.5e3,
    ideal: Ideal {
        powers: &[(3.5, 0.0), (3.066469e-6, 1.0), (4.701240e-9, 2.0), (-3.987984e-13, 3.0)],
        vibrations: &[(1.012941, 3364.011 / 126.192)],
        electrons: None,
    },
    residual: &[
        P(0.924803575275, 1.0, 0.25, 0),
        P(-0.492448489428, 1.0, 0.875, 0),
        P(0.661883336938, 2.0, 0.5, 0),
        P(-0.192902649201e1, 2.0, 0.875, 0),
        P(-0.622469309629e-1, 3.0, 0.375, 0),
        P(0.349943957581, 3.0, 0.75, 0),
        P(0.564857472498, 1.0, 0.5, 1),
        P(-0.161720005987e1, 1.0, 0.75, 1),
        P(-0.481395031883, 1.0, 2.0, 1),
        P(0.421150636384, 3.0, 1.25, 1),
        P(-0.161962230825e-1, 3.0, 3.5, 1),
        P(0.172100994165, 4.0, 1.0, 1),
        P(0.735448924933e-2, 6.0, 0.5, 1),
        P(0.168077305479e-1, 6.0, 3.0, 1),
        P(-0.107626664179e-2, 7.0, 0.0, 1),
        P(-0.137318088513e-1, 7.0, 2.75, 1),
        P(0.635466899859e-3, 8.0, 0.75, 1),
        P(0.304432279419e-2, 8.0, 2.5, 1),
        P(-0.435762336045e-1, 1.0, 4.0, 2),
        P(-0.723174889316e-1, 2.0, 6.0, 2),
        P(0.389644315272e-1, 3.0, 6.0, 2),
        P(-0.212201363910e-1, 4.0, 3.0, 2),
        P(0.408822981509e-2, 5.0, 3.0, 2),
        P(-0.551990017984e-4, 8.0, 6.0, 2),
        P(-0.462016716479e-1, 4.0, 16.0, 3),
        P(-0.300311716011e-2, 5.0, 11.0, 3),
        P(0.368825891208e-1, 5.0, 15.0, 3),
        P(-0.255856846220e-2, 8.0, 12.0, 3),
        P(0.896915264558e-2, 3.0, 12.0, 4),
        P(-0.441513370350e-2, 5.0, 7.0, 4),
        P(0.133722924858e-2, 6.0, 4.0, 4),
        P(0.264832491957e-3, 9.0, 16.0, 4),
        G(0.196688194015e2, 1.0, 0.0, 20.0, 325.0, 1.16, 1.0),
        G(-0.209115600730e2, 1.0, 1.0, 20.0, 325.0, 1.16, 1.0),
        G(0.167788306989e-1, 3.0, 2.0, 15.0, 300.0, 1.13, 1.0),
        G(0.262767566274e4, 2.0, 3.0, 25.0, 275.0, 1.25, 1.0),
    ],
    sigma: (29.411e-3, 1.2572, 126.192),
};

static PARAHYDROGEN: Equation = Equation {
    r: 8.314472 / 2.01588e-3,
    molar_mass: 2.01588e-3,
    tc: 32.938,
    pc: 1.2858e6,
    rhoc: 15.538 * 2.01588,
    triple: 13.8033,
    pt: 7.041e3,
    ideal: Ideal {
        powers: &[(2.5, 0.0)],
        vibrations: &[
            (4.30256, 15.1496751472),
            (13.0289, 25.0925982148),
            (-47.7365, 29.4735563787),
            (50.0013, 35.4059141417),
            (-18.6261, 40.724998482),
            (0.993973, 163.7925799988),
            (0.536078, 309.2173173842),
        ],
        electrons: None,
    },
    residual: &[
        P(-7.33375, 1.0, 0.6855, 0),
        P(0.01, 4.0, 1.0, 0),
        P(2.60375, 1.0, 1.0, 0),
        P(4.66279, 1.0, 0.489, 0),
        P(0.682390, 2.0, 0.774, 0),
        P(-1.47078, 2.0, 1.133, 0),
        P(0.135801, 3.0, 1.386, 0),
        P(-1.05327, 1.0, 1.619, 1),
        P(0.328239, 3.0, 1.162, 1),
        G(-0.0577833, 2.0, 3.96, 1.7437, 0.194, 0.8048, 1.5487),
        G(0.0449743, 1.0, 5.276, 0.5516, 0.2019, 1.5248, 0.1785),
        G(0.0703464, 3.0, 0.99, 0.0634, 0.0301, 0.6648, 1.28),
        G(-0.0401766, 1.0, 6.791, 2.1341, 0.2383, 0.6832, 0.6319),
        G(0.119510, 1.0, 3.19, 1.777, 0.3253, 1.493, 1.7104),
    ],
    sigma: (5.328e-3, 1.065, 32.976),
};

static NORMAL_HYDROGEN: Equation = Equation {
    r: 8.314472 / 2.01588e-3,
    molar_mass: 2.01588e-3,
    tc: 33.145,
    pc: 1.2964e6,
    rhoc: 15.508 * 2.01588,
    triple: 13.957,
    pt: 7.36e3,
    ideal: Ideal {
        powers: &[(2.5, 0.0)],
        vibrations: &[(1.616, 16.0205159149), (-0.4117, 22.6580178006), (-0.792, 60.0090511389), (0.758, 74.9434303817), (1.217, 206.9392065168)],
        electrons: None,
    },
    residual: &[
        P(-6.93643, 1.0, 0.6844, 0),
        P(0.01, 4.0, 1.0, 0),
        P(2.1101, 1.0, 0.989, 0),
        P(4.52059, 1.0, 0.489, 0),
        P(0.732564, 2.0, 0.803, 0),
        P(-1.34086, 2.0, 1.1444, 0),
        P(0.130985, 3.0, 1.409, 0),
        P(-0.777414, 1.0, 1.754, 1),
        P(0.351944, 3.0, 1.311, 1),
        G(-0.0211716, 2.0, 4.187, 1.685, 0.171, 0.7164, 1.506),
        G(0.0226312, 1.0, 5.646, 0.489, 0.2245, 1.3444, 0.156),
        G(0.032187, 3.0, 0.791, 0.103, 0.1304, 1.4517, 1.736),
        G(-0.0231752, 1.0, 7.249, 2.506, 0.2785, 0.7204, 0.67),
        G(0.0557346, 1.0, 2.986, 1.607, 0.3967, 1.5445, 1.662),
    ],
    sigma: (5.369e-3, 1.065, 33.18),
};

static CARBON_DIOXIDE: Equation = Equation {
    r: 188.9241,
    molar_mass: 44.0098e-3,
    tc: 304.1282,
    pc: 7.3773e6,
    rhoc: 467.6,
    triple: 216.592,
    pt: 517.95e3,
    ideal: Ideal {
        powers: &[(3.5, 0.0)],
        vibrations: &[(1.99427042, 3.15163), (0.62105248, 6.11190), (0.41195293, 6.77708), (1.04028922, 11.32384), (0.08327678, 27.08792)],
        electrons: None,
    },
    residual: &[
        P(0.38856823203161, 1.0, 0.0, 0),
        P(0.29385475942740e1, 1.0, 0.75, 0),
        P(-0.55867188534934e1, 1.0, 1.0, 0),
        P(-0.76753199592477, 1.0, 2.0, 0),
        P(0.31729005580416, 2.0, 0.75, 0),
        P(0.54803315897767, 2.0, 2.0, 0),
        P(0.12279411220335, 3.0, 0.75, 0),
        P(0.21658961543220e1, 1.0, 1.5, 1),
        P(0.15841735109724e1, 2.0, 1.5, 1),
        P(-0.23132705405503, 4.0, 2.5, 1),
        P(0.58116916431436e-1, 5.0, 0.0, 1),
        P(-0.55369137205382, 5.0, 1.5, 1),
        P(0.48946615909422, 5.0, 2.0, 1),
        P(-0.24275739843501e-1, 6.0, 0.0, 1),
        P(0.62494790501678e-1, 6.0, 1.0, 1),
        P(-0.12175860225246, 6.0, 2.0, 1),
        P(-0.37055685270086, 1.0, 3.0, 2),
        P(-0.16775879700426e-1, 1.0, 6.0, 2),
        P(-0.11960736637987, 4.0, 3.0, 2),
        P(-0.45619362508778e-1, 4.0, 6.0, 2),
        P(0.35612789270346e-1, 4.0, 8.0, 2),
        P(-0.74427727132052e-2, 7.0, 6.0, 2),
        P(-0.17395704902432e-2, 8.0, 0.0, 2),
        P(-0.21810121289527e-1, 2.0, 7.0, 3),
        P(0.24332166559236e-1, 3.0, 12.0, 3),
        P(-0.37440133423463e-1, 3.0, 16.0, 3),
        P(0.14338715756878, 5.0, 22.0, 4),
        P(-0.13491969083286, 5.0, 24.0, 4),
        P(-0.23151225053480e-1, 6.0, 16.0, 4),
        P(0.12363125492901e-1, 7.0, 24.0, 4),
        P(0.21058321972940e-2, 8.0, 8.0, 4),
        P(-0.33958519026368e-3, 10.0, 2.0, 4),
        P(0.55993651771592e-2, 4.0, 28.0, 5),
        P(-0.30335118055646e-3, 8.0, 14.0, 6),
        G(-0.21365488688320e3, 2.0, 1.0, 25.0, 325.0, 1.16, 1.0),
        G(0.26641569149272e5, 2.0, 0.0, 25.0, 300.0, 1.19, 1.0),
        G(-0.24027212204557e5, 2.0, 1.0, 25.0, 300.0, 1.19, 1.0),
        G(-0.28341603423999e3, 3.0, 3.0, 15.0, 275.0, 1.25, 1.0),
        G(0.21247284400179e3, 3.0, 3.0, 20.0, 275.0, 1.22, 1.0),
        N(-0.66642276540751, 3.5, 0.875, 0.3, 10.0),
        N(0.72608632349897, 3.5, 0.925, 0.3, 10.0),
        N(0.55068668612842e-1, 3.0, 0.875, 1.0, 12.5),
    ],
    // gamma = 0.05902 (304.26 - T)^1.25 dyn/cm
    sigma: (0.05902e-3, 1.25, 304.26),
};

static METHANE: Equation = Equation {
    r: 518.2705,
    molar_mass: 16.0428e-3,
    tc: 190.564,
    pc: 4.5992e6,
    rhoc: 162.66,
    triple: 90.6941,
    pt: 11.696e3,
    ideal: Ideal {
        powers: &[(4.0016, 0.0)],
        vibrations: &[(0.008449, 3.40043240), (4.6942, 10.26951575), (3.4865, 20.43932747), (1.6572, 29.93744884), (1.4115, 79.13351945)],
        electrons: None,
    },
    residual: &[
        P(0.4367901028e-1, 1.0, -0.5, 0),
        P(0.6709236199, 1.0, 0.5, 0),
        P(-0.1765577859e1, 1.0, 1.0, 0),
        P(0.8582330241, 2.0, 0.5, 0),
        P(-0.1206513052e1, 2.0, 1.0, 0),
        P(0.5120467220, 2.0, 1.5, 0),
        P(-0.4000010791e-3, 2.0, 4.5, 0),
        P(-0.1247842423e-1, 3.0, 0.0, 0),
        P(0.3100269701e-1, 4.0, 1.0, 0),
        P(0.1754748522e-2, 4.0, 3.0, 0),
        P(-0.3171921605e-5, 8.0, 1.0, 0),
        P(-0.2240346840e-5, 9.0, 3.0, 0),
        P(0.2947056156e-6, 10.0, 3.0, 0),
        P(0.1830487909, 1.0, 0.0, 1),
        P(0.1511883679, 1.0, 1.0, 1),
        P(-0.4289363877, 1.0, 2.0, 1),
        P(0.6894002446e-1, 2.0, 0.0, 1),
        P(-0.1408313996e-1, 4.0, 0.0, 1),
        P(-0.3063054830e-1, 5.0, 2.0, 1),
        P(-0.2969906708e-1, 6.0, 2.0, 1),
        P(-0.1932040831e-1, 1.0, 5.0, 2),
        P(-0.1105739959, 2.0, 5.0, 2),
        P(0.9952548995e-1, 3.0, 5.0, 2),
        P(0.8548437825e-2, 4.0, 2.0, 2),
        P(-0.6150555662e-1, 4.0, 4.0, 2),
        P(-0.4291792423e-1, 3.0, 12.0, 3),
        P(-0.1813207290e-1, 5.0, 8.0, 3),
        P(0.3445904760e-1, 5.0, 10.0, 3),
        P(-0.2385919450e-2, 8.0, 10.0, 3),
        P(-0.1159094939e-1, 2.0, 10.0, 4),
        P(0.6641693602e-1, 3.0, 14.0, 4),
        P(-0.2371549590e-1, 4.0, 12.0, 4),
        P(-0.3961624905e-1, 4.0, 18.0, 4),
        P(-0.1387292044e-1, 4.0, 22.0, 4),
        P(0.3389489599e-1, 5.0, 18.0, 4),
        P(-0.2927378753e-2, 6.0, 14.0, 4),
        G(0.9324799946e-4, 2.0, 2.0, 20.0, 200.0, 1.07, 1.0),
        G(-0.6287171518e1, 0.0, 0.0, 40.0, 250.0, 1.11, 1.0),
        G(0.1271069467e2, 0.0, 1.0, 40.0, 250.0, 1.11, 1.0),
        G(-0.6423953466e1, 0.0, 2.0, 40.0, 250.0, 1.11, 1.0),
    ],
    sigma: (38.373e-3, 1.2310, 190.564),
};

static OXYGEN: Equation = Equation {
    r: 8.31434 / 31.9988e-3,
    molar_mass: 31.9988e-3,
    tc: 154.581,
    pc: 5.043e6,
    rhoc: 13.63 * 31.9988,
    triple: 54.361,
    pt: 146.33,
    ideal: Ideal {
        powers: &[(1.06778, -1.5), (3.50042, 0.0), (0.166961e-7, 2.0)],
        vibrations: &[(1.01258, 2242.45 / 154.581)],
        electrons: Some((0.944365, 11580.4)),
    },
    residual: &[
        P(0.3983768749, 1.0, 0.0, 0),
        P(-1.846157454, 1.0, 1.5, 0),
        P(0.4183473197, 1.0, 2.5, 0),
        P(0.2370620711e-1, 2.0, -0.5, 0),
        P(0.9771730573e-1, 2.0, 1.5, 0),
        P(0.3017891294e-1, 2.0, 2.0, 0),
        P(0.2273353212e-1, 3.0, 0.0, 0),
        P(0.1357254086e-1, 3.0, 1.0, 0),
        P(-0.4052698943e-1, 3.0, 2.5, 0),
        P(0.5454628515e-3, 6.0, 0.0, 0),
        P(0.5113182277e-3, 7.0, 2.0, 0),
        P(0.2953466883e-6, 7.0, 5.0, 0),
        P(-0.8687645072e-4, 8.0, 2.0, 0),
        P(-0.2127082589, 1.0, 5.0, 2),
        P(0.8735941958e-1, 1.0, 6.0, 2),
        P(0.1275509190, 2.0, 3.5, 2),
        P(-0.9067701064e-1, 2.0, 5.5, 2),
        P(-0.3540084206e-1, 3.0, 3.0, 2),
        P(-0.3623278059e-1, 3.0, 7.0, 2),
        P(0.1327699290e-1, 5.0, 6.0, 2),
        P(-0.3254111865e-3, 6.0, 8.5, 2),
        P(-0.8313582932e-2, 7.0, 4.0, 2),
        P(0.2124570559e-2, 8.0, 6.5, 2),
        P(-0.8325206232e-3, 10.0, 5.5, 2),
        P(-0.2626173276e-4, 2.0, 22.0, 4),
        P(0.2599581482e-2, 3.0, 11.0, 4),
        P(0.9984649663e-2, 3.0, 18.0, 4),
        P(0.2199923153e-2, 4.0, 11.0, 4),
        P(-0.2591350486e-1, 4.0, 23.0, 4),
        P(-0.1259630848, 5.0, 17.0, 4),
        P(0.1478355637, 5.0, 18.0, 4),
        P(-0.1011251078e-1, 5.0, 23.0, 4),
    ],
    sigma: (38.842e-3, 1.2299, 154.581),
};

/// A value with its first and second derivatives by delta and by tau.
#[derive(Clone, Copy)]
struct Jet {
    v: f64,
    d: f64,
    t: f64,
    dd: f64,
    dt: f64,
    tt: f64,
}
impl Jet {
    fn of(v: f64) -> Self {
        Jet { v, d: 0.0, t: 0.0, dd: 0.0, dt: 0.0, tt: 0.0 }
    }
    /// f of this, of f's value and first two derivatives here.
    fn chain(self, f: f64, f1: f64, f2: f64) -> Self {
        Jet {
            v: f,
            d: f1 * self.d,
            t: f1 * self.t,
            dd: f1 * self.dd + f2 * self.d * self.d,
            dt: f1 * self.dt + f2 * self.d * self.t,
            tt: f1 * self.tt + f2 * self.t * self.t,
        }
    }
    fn pow(self, n: f64) -> Self {
        if n == 0.0 {
            return Jet::of(1.0);
        }
        self.chain(self.v.powf(n), n * self.v.powf(n - 1.0), n * (n - 1.0) * self.v.powf(n - 2.0))
    }
    fn exp(self) -> Self {
        let e = self.v.exp();
        self.chain(e, e, e)
    }
    fn times(self, k: f64) -> Self {
        self.chain(k * self.v, k, 0.0)
    }
}
impl std::ops::Add for Jet {
    type Output = Jet;
    fn add(self, o: Jet) -> Jet {
        Jet { v: self.v + o.v, d: self.d + o.d, t: self.t + o.t, dd: self.dd + o.dd, dt: self.dt + o.dt, tt: self.tt + o.tt }
    }
}
impl std::ops::Mul for Jet {
    type Output = Jet;
    fn mul(self, o: Jet) -> Jet {
        Jet {
            v: self.v * o.v,
            d: self.d * o.v + self.v * o.d,
            t: self.t * o.v + self.v * o.t,
            dd: self.dd * o.v + 2.0 * self.d * o.d + self.v * o.dd,
            dt: self.dt * o.v + self.d * o.t + self.t * o.d + self.v * o.dt,
            tt: self.tt * o.v + 2.0 * self.t * o.t + self.v * o.tt,
        }
    }
}

/// What the equation gives at one temperature and density.
struct State {
    p: f64,
    /// The Gibbs energy over R T, less a function of T alone.
    g: f64,
    /// The enthalpy, J/kg, less a function of T alone.
    h: f64,
    cp: f64,
    cv: f64,
    /// dp/drho at constant T.
    dp: f64,
    /// T/rho dp/dT over R T, at constant rho.
    heating: f64,
}

/// The two densities, kg/m3, and the pressure, Pa.
struct Balance {
    p: f64,
    rho: [f64; 2],
}

impl Equation {
    fn cp_ideal(&self, t: f64) -> f64 {
        let i = &self.ideal;
        let mut c: f64 = i.powers.iter().map(|(n, m)| n * t.powf(*m)).sum();
        for (a, theta) in i.vibrations {
            let u = theta * self.tc / t;
            // written with exp(-u), which cannot overflow
            c += a * u * u * (-u).exp() / (1.0 - (-u).exp()).powi(2);
        }
        if let Some((a, theta)) = i.electrons {
            let (u, k) = (theta / t, 2.0 / 3.0);
            c += a * k * u * u * (-u).exp() / (1.0 + k * (-u).exp()).powi(2);
        }
        c * self.r
    }

    fn residual(&self, delta: f64, tau: f64) -> Jet {
        let d = Jet { d: 1.0, ..Jet::of(delta) };
        let t = Jet { t: 1.0, ..Jet::of(tau) };
        let mut sum = Jet::of(0.0);
        for term in self.residual {
            let part = match *term {
                P(n, i, j, 0) => (d.pow(i) * t.pow(j)).times(n),
                P(n, i, j, c) => (d.pow(i) * t.pow(j) * d.pow(f64::from(c)).times(-1.0).exp()).times(n),
                G(n, i, j, a, b, g, e) => {
                    let (x, y) = (d + Jet::of(-e), t + Jet::of(-g));
                    (d.pow(i) * t.pow(j) * ((x * x).times(-a) + (y * y).times(-b)).exp()).times(n)
                }
                N(n, a, b, big_b, c) => {
                    // with beta = 0.3, A = 0.7 and D = 275 in all three
                    let (x, y) = (d + Jet::of(-1.0), t + Jet::of(-1.0));
                    let square = x * x;
                    if square.v == 0.0 {
                        continue; // the critical density, which no saturated state here has
                    }
                    let theta = y.times(-1.0) + square.pow(1.0 / 0.6).times(0.7);
                    let big = theta * theta + square.pow(a).times(big_b);
                    (big.pow(b) * d * (square.times(-c) + (y * y).times(-275.0)).exp()).times(n)
                }
            };
            sum = sum + part;
        }
        sum
    }

    fn state(&self, t: f64, rho: f64) -> State {
        let (delta, tau, rt) = (rho / self.rhoc, self.tc / t, self.r * t);
        let a = self.residual(delta, tau);
        let z = 1.0 + delta * a.d;
        let stiff = 1.0 + 2.0 * delta * a.d + delta * delta * a.dd;
        let heating = 1.0 + delta * a.d - delta * tau * a.dt;
        let cv = self.cp_ideal(t) - self.r - self.r * tau * tau * a.tt;
        State {
            p: rho * rt * z,
            g: a.v + delta * a.d + delta.ln(),
            h: rt * (tau * a.t + delta * a.d),
            cv,
            cp: cv + self.r * heating * heating / stiff,
            dp: rt * stiff,
            heating,
        }
    }

    /// The density at which the pressure is p, by Newton's method from `rho`.
    fn density(&self, t: f64, p: f64, mut rho: f64) -> f64 {
        for _ in 0..60 {
            let s = self.state(t, rho);
            // On the wrong side of the spinodal there is no slope to follow.
            let step = if s.dp > 0.0 { (p - s.p) / s.dp } else { -0.2 * rho };
            let step = step.clamp(-0.3 * rho, 0.3 * rho);
            rho += step;
            if step.abs() < 1e-15 * rho {
                break;
            }
        }
        rho
    }

    fn balance(&self, t: f64) -> Balance {
        // A straight line of ln p over 1/T from the triple to the critical
        // point is a few per cent off, near enough to start from.
        let slope = (self.pt / self.pc).ln() / (1.0 - self.tc / self.triple);
        let mut p = self.pc * (slope * (1.0 - self.tc / t)).exp();
        let mut rho = [3.3 * self.rhoc, p / (self.r * t)];
        for _ in 0..40 {
            rho = rho.map(|v| self.density(t, p, v));
            let s = rho.map(|v| self.state(t, v));
            // d(g_v - g_l)/dp = v_v - v_l
            let step = -(s[1].g - s[0].g) * self.r * t / (1.0 / rho[1] - 1.0 / rho[0]);
            p += step.clamp(-0.5 * p, 0.5 * p);
            if step.abs() < 1e-15 * p {
                break;
            }
        }
        Balance { p, rho: rho.map(|v| self.density(t, p, v)) }
    }
}

/// The critical enhancement of the thermal conductivity, W/(m K), by Olchowy
/// and Sengers as the papers on nitrogen, oxygen, hydrogen and CO2 give it.
struct Critical {
    /// R_D and gamma; nu is 0.63 in all.
    amplitude: f64,
    gamma: f64,
    /// The amplitude of the compressibility.
    big_gamma: f64,
    /// Of the correlation length, m, and the cut-off 1/q, m.
    length: f64,
    cutoff: f64,
    /// Where nothing is left of it, K.
    reference: f64,
}
impl Critical {
    fn enhancement(&self, e: &Equation, t: f64, rho: f64, mu: f64) -> f64 {
        let (s, far) = (e.state(t, rho), e.state(self.reference, rho));
        let chi = e.pc * rho / (e.rhoc * e.rhoc) * (1.0 / s.dp - self.reference / t / far.dp);
        if !(chi > 0.0 && rho > 0.0) {
            return 0.0;
        }
        let xi = self.length * (chi / self.big_gamma).powf(0.63 / self.gamma);
        let y = xi / self.cutoff;
        let part = s.cv / s.cp;
        let omega = 2.0 / PI * ((1.0 - part) * y.atan() + part * y);
        let omega0 = 2.0 / PI * (1.0 - (-1.0 / (1.0 / y + (y * e.rhoc / rho).powi(2) / 3.0)).exp());
        rho * s.cp * self.amplitude * BOLTZMANN * t / (6.0 * PI * mu * xi) * (omega - omega0)
    }
}

/// Lemmon and Jacobsen: a residual term N tau^t delta^d exp(-delta^l).
type Residual = &'static [(f64, f64, f64, i32)];
fn residual_sum(terms: Residual, tau: f64, delta: f64) -> f64 {
    terms.iter().map(|(n, t, d, l)| n * tau.powf(*t) * delta.powf(*d) * if *l > 0 { (-delta.powi(*l)).exp() } else { 1.0 }).sum()
}

/// The viscosity of a dilute gas, uPa s: the logarithm of the collision
/// integral as a series in that of T over the energy, K; the size, nm.
fn collision(e: &Equation, terms: &[f64], energy: f64, size: f64, t: f64) -> f64 {
    let omega = series(terms, (t / energy).ln()).exp();
    0.0266958 * (1e3 * e.molar_mass * t).sqrt() / (size * size * omega)
}
/// Lemmon and Jacobsen's, for nitrogen and for oxygen.
const LEMMON: [f64; 5] = [0.431, -0.4623, 0.08406, 0.005341, -0.00331];

const N2_MU: Residual = &[(10.72, 0.1, 2.0, 0), (0.03989, 0.25, 10.0, 1), (0.001208, 3.2, 12.0, 1), (-7.402, 0.9, 2.0, 2), (4.620, 0.3, 1.0, 3)];
const N2_KAPPA: Residual = &[
    (8.862, 0.0, 1.0, 0),
    (31.11, 0.03, 2.0, 0),
    (-73.13, 0.2, 3.0, 1),
    (20.03, 0.8, 4.0, 2),
    (-0.7096, 0.6, 8.0, 2),
    (0.2672, 1.9, 10.0, 2),
];
const O2_MU: Residual = &[(17.67, 0.05, 1.0, 0), (0.4042, 0.0, 5.0, 0), (0.0001077, 2.10, 12.0, 0), (0.3510, 0.0, 8.0, 1), (-13.67, 0.5, 1.0, 2)];
const O2_KAPPA: Residual = &[
    (15.31, 0.0, 1.0, 0),
    (8.898, 0.0, 3.0, 0),
    (-0.7336, 0.3, 4.0, 0),
    (6.728, 4.3, 5.0, 2),
    (-4.374, 0.5, 7.0, 2),
    (-0.4747, 1.8, 10.0, 2),
];

/// a[0] + a[1] x + ...
fn series(a: &[f64], x: f64) -> f64 {
    a.iter().rev().fold(0.0, |s, c| s * x + c)
}
/// (B1 + B2 T/Tc) (rho/rhoc)^i, i from 1.
fn excess(b: &[(f64, f64)], tr: f64, delta: f64) -> f64 {
    b.iter().rev().fold(0.0, |s, (b1, b2)| (s + b1 + b2 * tr) * delta)
}

/// The constants of Friend, Ely and Ingham's own critical point.
const CH4_TC: f64 = 190.551;
const CH4_RHOC: f64 = 10.139 * 16.043;

impl Fluid {
    /// The names a case may use.
    pub fn name(self) -> &'static str {
        match self {
            Nitrogen => "nitrogen",
            Parahydrogen => "parahydrogen",
            NormalHydrogen => "normalHydrogen",
            CarbonDioxide => "carbonDioxide",
            Methane => "methane",
            Oxygen => "oxygen",
        }
    }

    pub fn named(name: &str) -> Result<Self, String> {
        FLUIDS.into_iter().find(|f| f.name() == name).ok_or_else(|| {
            let known: Vec<String> = FLUIDS.iter().map(|f| format!("\"{}\"", f.name())).collect();
            format!("\"{name}\" is not a fluid known here; the fluids are {}", known.join(", "))
        })
    }

    fn equation(self) -> &'static Equation {
        match self {
            Nitrogen => &NITROGEN,
            Parahydrogen => &PARAHYDROGEN,
            NormalHydrogen => &NORMAL_HYDROGEN,
            CarbonDioxide => &CARBON_DIOXIDE,
            Methane => &METHANE,
            Oxygen => &OXYGEN,
        }
    }

    /// The temperatures that have an answer, K: triple point, 0.9 Tc.
    pub fn temperatures(self) -> (f64, f64) {
        let e = self.equation();
        (e.triple, HIGHEST * e.tc)
    }

    /// The pressures that have an answer, Pa.
    pub fn pressures(self) -> (f64, f64) {
        let (a, b) = self.temperatures();
        (self.equation().balance(a).p, self.equation().balance(b).p)
    }

    /// kg/mol.
    pub fn molar_mass(self) -> f64 {
        self.equation().molar_mass
    }

    fn check(self, value: f64, unit: &str, (low, high): (f64, f64)) -> Result<(), String> {
        // the range's own ends are in it, however they were rounded
        if value >= low * (1.0 - 1e-9) && value <= high * (1.0 + 1e-9) {
            return Ok(());
        }
        let ((t0, t1), (p0, p1)) = (self.temperatures(), self.pressures());
        let range = format!("the range of {} is {t0:.6} to {t1:.6} K, {p0:.6} to {p1:.6} Pa", self.name());
        Err(if value < low {
            format!("{value} {unit}: no liquid below the triple point; {range}")
        } else {
            format!("{value} {unit}: above {HIGHEST} of the critical temperature, or not a number; {range}")
        })
    }

    pub fn p_sat(self, t: f64) -> Result<f64, String> {
        self.check(t, "K", self.temperatures())?;
        Ok(self.equation().balance(t).p)
    }

    pub fn t_sat(self, p: f64) -> Result<f64, String> {
        self.check(p, "Pa", self.pressures())?;
        let e = self.equation();
        // Newton's method on ln p over 1/T, by Clapeyron's slope.
        let (low, high) = self.temperatures();
        let mut x = 1.0 / (0.5 * (low + high));
        for _ in 0..60 {
            let t = 1.0 / x;
            let b = e.balance(t);
            let [l, v] = b.rho.map(|r| e.state(t, r));
            let slope = -(v.h - l.h) / (b.p * (1.0 / b.rho[1] - 1.0 / b.rho[0])) * t;
            let step = (p / b.p).ln() / slope;
            // a little outside the range is still well defined
            x = (x + step).clamp(0.999 / high, 1.001 / low);
            if step.abs() < 2e-16 * x {
                break;
            }
        }
        Ok(1.0 / x)
    }

    /// Liquid and vapour in equilibrium at a temperature, K.
    pub fn at_temperature(self, t: f64) -> Result<Saturated, String> {
        self.check(t, "K", self.temperatures())?;
        let e = self.equation();
        let b = e.balance(t);
        let s = b.rho.map(|r| e.state(t, r));
        let phase = |i: usize| {
            let (mu, kappa) = self.transport(t, b.rho[i], b.rho[1]);
            Phase { rho: b.rho[i], mu, cp: s[i].cp, kappa }
        };
        let (a, n, tc) = e.sigma;
        let sigma = if self == CarbonDioxide { a * (tc - t).powf(n) } else { a * (1.0 - t / tc).powf(n) };
        Ok(Saturated { t, p: b.p, liquid: phase(0), vapour: phase(1), latent: s[1].h - s[0].h, sigma, molar_mass: e.molar_mass })
    }

    /// Liquid and vapour in equilibrium at a pressure, Pa, absolute.
    pub fn at_pressure(self, p: f64) -> Result<Saturated, String> {
        let s = self.at_temperature(self.t_sat(p)?)?;
        Ok(Saturated { p, ..s })
    }

    /// The vapour at a pressure and a temperature not below saturation: the
    /// density and the heat capacity of the equation, and the viscosity and
    /// thermal conductivity of the dilute gas. To 300 K.
    pub fn vapour(self, p: f64, t: f64) -> Result<Phase, String> {
        let cold = self.t_sat(p)?;
        if !(t >= cold * (1.0 - 1e-9) && t <= 300.0) {
            return Err(format!("{t} K: the vapour of {} at {p} Pa is given from {cold:.6} to 300 K", self.name()));
        }
        let e = self.equation();
        let (mu, kappa) = self.transport(t, 0.0, 0.0);
        let rho = e.density(t, p, p / (e.r * t));
        Ok(Phase { rho, mu, cp: e.state(t, rho).cp, kappa })
    }

    /// Thermal expansion at constant pressure of the saturated liquid, 1/K:
    /// -(d rho/dT)_p/rho = (dp/dT)_rho/(rho (dp/d rho)_T).
    pub fn expansion(self, at: &Saturated) -> f64 {
        let e = self.equation();
        let s = e.state(at.t, at.liquid.rho);
        e.r * s.heating / s.dp
    }

    /// The gas of one phase at a temperature, K, and a density, kg/m3, below
    /// that of its saturated vapour, where there is one.
    pub fn gas(self, t: f64, rho: f64) -> Gas {
        let e = self.equation();
        let s = e.state(t, rho);
        Gas { p: s.p, slope: rho * e.r * s.heating, cv: s.cv, cp: s.cp }
    }

    /// Viscosity, Pa s, and thermal conductivity, W/(m K), at a temperature
    /// and a density; 0 is the dilute gas. `vapour` is the saturated vapour's
    /// density, which methane's equation asks for.
    // 6.283 is a coefficient of oxygen's, not a turn of a circle.
    #[allow(clippy::approx_constant)]
    fn transport(self, t: f64, rho: f64, vapour: f64) -> (f64, f64) {
        let e = self.equation();
        let (tau, tr, delta) = (e.tc / t, t / e.tc, rho / e.rhoc);
        let near = |c: Critical, mu: f64| if rho > 0.0 { c.enhancement(e, t, rho, mu) } else { 0.0 };
        match self {
            Nitrogen => {
                let dilute = collision(e, &LEMMON, 98.94, 0.3656, t);
                let mu = 1e-6 * (dilute + residual_sum(N2_MU, tau, delta));
                let k = 1.511 * dilute + 2.117 * tau.powf(-1.0) - 3.332 * tau.powf(-0.7) + residual_sum(N2_KAPPA, tau, delta);
                let c = Critical { amplitude: 1.01, gamma: 1.2415, big_gamma: 0.055, length: 0.17e-9, cutoff: 0.40e-9, reference: 252.384 };
                (mu, 1e-3 * k + near(c, mu))
            }
            Oxygen => {
                let dilute = collision(e, &LEMMON, 118.5, 0.3428, t);
                let mu = 1e-6 * (dilute + residual_sum(O2_MU, tau, delta));
                let k = 1.036 * dilute + 6.283 * tau.powf(-0.9) - 4.262 * tau.powf(-0.6) + residual_sum(O2_KAPPA, tau, delta);
                let c = Critical { amplitude: 1.01, gamma: 1.2415, big_gamma: 0.055, length: 0.24e-9, cutoff: 0.51e-9, reference: 309.162 };
                (mu, 1e-3 * k + near(c, mu))
            }
            Parahydrogen | NormalHydrogen => {
                // micropascal second; the excess in micropoise, of g/cm3
                let dilute = collision(e, &[0.354125, -0.427581, 0.149251, -0.037174, 0.003176], 33.3, 0.2968, t);
                let r = 1e-3 * rho;
                let a = r * series(&[306.4636, -3350.628, 38680.92], r) / series(&[1.0, -18.47830, 110.915, 25.3524], r);
                let x = r / 0.07;
                let b = 10.0 + 7.2 * (x.powi(6) - x.powf(1.5)) - 17.63 * (-58.75 * x.powi(3)).exp();
                let mu = 1e-6 * (dilute + 0.1 * a * (b / t).exp());
                let para = self == Parahydrogen;
                let k0 = if para {
                    series(&[-1.24500, 3.10212e2, -3.31004e2, 2.46016e2, -6.57810e1, 1.08260e1, -5.19659e-1, 1.43979e-2], tr)
                        / series(&[1.42304e4, -1.93922e4, 1.58379e4, -4.81812e3, 7.28639e2, -3.57365e1, 1.0], tr)
                } else {
                    series(&[-3.40976e-1, 4.58820, -1.45080, 3.26394e-1, 3.16939e-3, 1.90592e-4, -1.13900e-6], tr)
                        / series(&[1.38497e2, -2.21878e1, 4.57151, 1.0], tr)
                };
                let b = if para {
                    [(2.65975e-2, -1.21727e-3), (-1.33826e-3, 3.66663e-3), (1.30219e-2, 3.88715e-3), (-5.67678e-3, -9.21055e-3), (-9.23380e-5, 4.00723e-3)]
                } else {
                    [(3.63081e-2, 1.83370e-3), (-2.07629e-2, -8.86716e-3), (3.14810e-2, 1.58260e-2), (-1.43097e-2, -1.06283e-2), (1.74980e-3, 2.80673e-3)]
                };
                let cutoff = if para { 5.0e-10 } else { 4.0e-10 };
                let c = Critical { amplitude: 1.01, gamma: 1.2415, big_gamma: 0.052, length: 1.5e-10, cutoff, reference: 1.5 * e.tc };
                (mu, k0 + excess(&b, tr, delta) + near(c, mu))
            }
            CarbonDioxide => {
                let warm = t / 251.196;
                let x = warm.ln();
                let dilute = 1.00697 * t.sqrt() / series(&[0.235156, -0.491266, 5.211155e-2, 5.347906e-2, -1.537102e-2], x).exp();
                let more = 0.4071119e-2 * rho + 0.7198037e-4 * rho.powi(2) + 0.2411697e-16 * rho.powi(6) / warm.powi(3)
                    + (0.2971072e-22 - 0.1627888e-22 / warm) * rho.powi(8);
                let mu = 1e-6 * (dilute + more);
                let k0 = 1e-3 * tr.sqrt() / series(&[1.51874307e-2, 2.80674040e-2, 2.28564190e-2, -7.41624210e-3], 1.0 / tr);
                let b = [
                    (1.00128e-2, 4.30829e-3),
                    (5.60488e-2, -3.58563e-2),
                    (-8.11620e-2, 6.71480e-2),
                    (6.24337e-2, -5.22855e-2),
                    (-2.06336e-2, 1.74571e-2),
                    (2.53248e-3, -1.96414e-3),
                ];
                let c = Critical { amplitude: 1.02, gamma: 1.239, big_gamma: 0.052, length: 1.5e-10, cutoff: 4.0e-10, reference: 1.5 * e.tc };
                (mu, k0 + excess(&b, tr, delta) + near(c, mu))
            }
            Methane => {
                let (tau, delta, x) = (CH4_TC / t, rho / CH4_RHOC, t / 174.0);
                let c = [-3.0328138281, 16.918880086, -37.189364917, 41.288861858, -24.615921140, 8.9488430959, -1.8739245042, 0.20966101390, -9.6570437074e-3];
                let omega = 1.0 / c.iter().enumerate().map(|(i, c)| c * x.powf(i as f64 / 3.0 - 1.0)).sum::<f64>();
                let dilute = 10.50 * x.sqrt() / omega;
                let g = |t: &[(f64, i32, f64)]| t.iter().map(|(g, r, s)| g * delta.powi(*r) * tau.powf(*s)).sum::<f64>();
                let above = g(&[
                    (0.41250137, 1, 0.0),
                    (-0.14390912, 1, 1.0),
                    (0.10366993, 2, 0.0),
                    (0.40287464, 2, 1.0),
                    (-0.24903524, 2, 1.5),
                    (-0.12953131, 3, 0.0),
                    (0.06575776, 3, 2.0),
                    (0.02566628, 4, 0.0),
                    (-0.03716526, 4, 1.0),
                ]);
                let mu = dilute + 12.149 * above / (1.0 + g(&[(-0.38798341, 1, 0.0), (0.03533815, 1, 1.0)]));
                let k0 = 0.51826 * dilute * (3.75 + (1.458850 - 0.4377162 / x) * (e.cp_ideal(t) / e.r - 2.5));
                // delta^2 over the saturated vapour's delta, or over 1 in the liquid
                let last = if rho <= 0.0 { 0.0 } else if rho < CH4_RHOC { delta * rho / vapour } else { delta * delta };
                let more = g(&[
                    (2.4149207, 1, 0.0),
                    (0.55166331, 3, 0.0),
                    (-0.52837734, 4, 0.0),
                    (0.073809553, 4, 1.0),
                    (0.24465507, 5, 0.0),
                    (-0.047613626, 5, 1.0),
                ]) + 1.5554612 * last;
                let near = if rho > 0.0 {
                    let s = e.state(t, rho);
                    let chi = rho * 4.5992e6 / (CH4_RHOC * CH4_RHOC) / s.dp;
                    let (far, thin) = (1.0 - 1.0 / tau, 1.0 - delta);
                    let damping = (-(2.646 * far.abs().sqrt() + 2.678 * thin * thin - 0.637 * thin)).exp();
                    91.855 / (mu * tau * tau) * s.heating.powi(2) * chi.powf(0.4681) * damping
                } else {
                    0.0
                };
                (1e-6 * mu, 1e-3 * (k0 + 6.29638 * more + near))
            }
        }
    }
}
