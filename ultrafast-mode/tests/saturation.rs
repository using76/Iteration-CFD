// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The gates of the fluids by name (THEORY.md 13).

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::{Gate, FLUIDS as TYPED};
use ofgpu_ultrafast::case::Case;
use ofgpu_ultrafast::saturation::{Fluid, FLUIDS};
use serde_json::Value;
use Fluid::*;

/// NIST Chemistry WebBook, SRD 69, thermophysical properties of fluid systems,
/// saturation by temperature, read 2026-12-25: T K, p MPa; of the liquid rho
/// kg/m3, cp kJ/(kg K), mu uPa s, kappa W/(m K), sigma N/m, h kJ/kg; of the
/// vapour rho, cp, mu, kappa, h.
type Row = [f64; 13];
#[rustfmt::skip]
const PUBLISHED: [(Fluid, &[Row]); 6] = [
    (Nitrogen, &[
        [64.0, 0.0146023, 863.732, 2.00162, 297.499, 0.171564, 0.0120007, -149.035, 0.776894, 1.06052, 4.43864, 0.00571045, 65.5895],
        [72.0, 0.0512129, 829.875, 2.02036, 201.07, 0.15552, 0.0101087, -132.926, 2.46156, 1.09107, 5.03386, 0.00657524, 72.8317],
        [80.0, 0.136872, 793.937, 2.05553, 145.11, 0.139588, 0.00828444, -116.576, 6.08939, 1.14494, 5.6517, 0.00750571, 79.0991],
        [88.0, 0.302509, 755.244, 2.11854, 109.695, 0.123746, 0.00653658, -99.8052, 12.7703, 1.23486, 6.30878, 0.00856875, 84.0064],
        [96.0, 0.583158, 712.673, 2.23051, 85.3777, 0.107986, 0.00487706, -82.3363, 23.9887, 1.38672, 7.03034, 0.00989274, 87.0954],
        [104.0, 1.01644, 664.169, 2.44058, 67.2737, 0.0922399, 0.00332333, -63.7129, 42.042, 1.66373, 7.864, 0.0117426, 87.7055],
        [112.0, 1.64297, 605.363, 2.90096, 52.4746, 0.0765073, 0.00190397, -43.0442, 71.4052, 2.27463, 8.92461, 0.0147754, 84.587],
    ]),
    (Parahydrogen, &[
        [14.0, 0.00788398, 76.8187, 6.98065, 25.1278, 0.0880044, 0.00295554, -52.3641, 0.138783, 10.5594, 0.647025, 0.0104312, 398.135],
        [17.0, 0.0328858, 74.2196, 8.06204, 18.0862, 0.0961934, 0.00246174, -29.6261, 0.490695, 11.0628, 0.810838, 0.0132177, 423.965],
        [20.0, 0.0934144, 71.1353, 9.5688, 13.8043, 0.1005, 0.00197352, -2.69158, 1.24398, 11.9203, 0.975017, 0.01639, 444.543],
        [23.0, 0.209832, 67.4246, 11.6351, 10.879, 0.101067, 0.00149211, 29.9245, 2.61139, 13.5528, 1.14794, 0.02013, 457.53],
        [26.0, 0.403837, 62.8267, 14.8271, 8.69061, 0.0982989, 0.00101946, 70.2296, 4.9236, 16.8979, 1.34573, 0.0248519, 460.031],
        [29.0, 0.698328, 56.677, 21.6534, 6.85108, 0.0923217, 0.000559313, 122.413, 8.883, 25.6364, 1.60797, 0.0319764, 446.333],
    ]),
    (NormalHydrogen, &[
        [14.0, 0.0075414, 76.9687, 7.03117, 25.4465, 0.0976329, 0.00302479, -53.6218, 0.132722, 10.5696, 0.64763, 0.0106416, 400.223],
        [17.0, 0.0317592, 74.3448, 8.1368, 18.2441, 0.101646, 0.00249767, -30.7331, 0.473559, 11.0474, 0.81165, 0.0136129, 426.044],
        [20.0, 0.0907172, 71.2647, 9.56967, 13.9096, 0.103613, 0.0019754, -3.66727, 1.20585, 11.8917, 0.975787, 0.0169955, 446.641],
        [23.0, 0.204385, 67.5917, 11.4898, 10.9711, 0.103512, 0.00146123, 28.7242, 2.53338, 13.4716, 1.14817, 0.0210477, 459.883],
        [26.0, 0.393985, 63.0792, 14.4868, 8.7872, 0.101417, 0.000961344, 68.3456, 4.76738, 16.6033, 1.34406, 0.0262218, 463.096],
        [29.0, 0.68205, 57.1193, 20.8074, 6.96773, 0.0968894, 0.000490129, 119.198, 8.56014, 24.4447, 1.5999, 0.0338919, 450.922],
    ]),
    (CarbonDioxide, &[
        [217.0, 0.527216, 1177.0, 1.95415, 251.634, 0.176649, 0.0163981, 80.8352, 13.9954, 0.911212, 10.9119, 0.0111524, 430.568],
        [228.0, 0.827025, 1136.34, 1.98861, 209.601, 0.16302, 0.013845, 102.575, 21.595, 0.98875, 11.4711, 0.0122019, 434.088],
        [239.0, 1.23873, 1092.98, 2.04454, 175.288, 0.149678, 0.0113842, 124.788, 32.1576, 1.09218, 12.0675, 0.0134429, 436.354],
        [250.0, 1.78504, 1045.97, 2.13205, 146.923, 0.136546, 0.0090271, 147.71, 46.644, 1.23656, 12.7264, 0.0149809, 437.044],
        [261.0, 2.49012, 993.887, 2.27099, 123.05, 0.12353, 0.00678931, 171.675, 66.4968, 1.45354, 13.4911, 0.0170193, 435.694],
        [272.0, 3.38023, 934.259, 2.50787, 102.419, 0.110515, 0.00469322, 197.207, 94.1476, 1.8128, 14.4446, 0.02, 431.54],
    ]),
    (Methane, &[
        [92.0, 0.0138015, 449.735, 3.37233, 186.128, 0.209635, 0.0168035, -67.4158, 0.291971, 2.11408, 3.64139, 0.00894781, 474.992],
        [105.0, 0.0563768, 431.916, 3.43674, 134.636, 0.192885, 0.014229, -23.1235, 1.0613, 2.1725, 4.08806, 0.0105279, 499.313],
        [118.0, 0.165741, 412.948, 3.53139, 102.676, 0.174792, 0.0116903, 22.2901, 2.85573, 2.27273, 4.55213, 0.0123176, 520.987],
        [131.0, 0.389863, 392.385, 3.67099, 79.7654, 0.156262, 0.00921823, 69.3186, 6.32463, 2.4365, 5.03539, 0.014406, 538.878],
        [144.0, 0.784149, 369.53, 3.89437, 62.5357, 0.137715, 0.00684144, 118.718, 12.3426, 2.71305, 5.55729, 0.0169447, 551.61],
        [157.0, 1.40857, 343.137, 4.29514, 49.206, 0.119214, 0.00459239, 171.795, 22.2884, 3.23194, 6.1703, 0.0202524, 557.151],
        [170.0, 2.32835, 310.502, 5.18725, 38.4319, 0.100457, 0.00251857, 231.242, 38.9739, 4.45852, 7.01749, 0.0253135, 551.54],
    ]),
    (Oxygen, &[
        [55.0, 0.000178573, 1303.45, 1.6716, 747.527, 0.201038, 0.0224244, -192.546, 0.0124986, 0.928082, 4.14805, 0.00448417, 49.6846],
        [69.0, 0.00520589, 1241.53, 1.67802, 386.886, 0.181156, 0.0186259, -169.097, 0.291417, 0.976557, 5.27583, 0.00589084, 62.2098],
        [83.0, 0.0445301, 1176.19, 1.68491, 238.193, 0.161195, 0.0149652, -145.556, 2.10164, 0.970925, 6.38492, 0.00734816, 74.1537],
        [97.0, 0.195838, 1106.62, 1.72325, 163.882, 0.140951, 0.0114629, -121.668, 8.19366, 0.990042, 7.48871, 0.00895618, 84.333],
        [111.0, 0.581825, 1029.63, 1.81605, 118.858, 0.120447, 0.00814879, -96.816, 22.7138, 1.11479, 8.63122, 0.0109054, 91.4329],
        [125.0, 1.35087, 939.719, 2.02067, 87.0864, 0.0999125, 0.00506926, -70.0236, 52.1092, 1.41087, 9.91116, 0.0136068, 94.0556],
        [139.0, 2.66782, 823.435, 2.60635, 61.8943, 0.0796519, 0.00231144, -39.1825, 110.579, 2.24772, 11.6537, 0.018438, 89.2819],
    ]),
];

#[test]
fn f2_saturation_against_published_points() {
    let mut g = Gate::new("F2");
    let what = ["p", "liquid rho", "liquid cp", "liquid mu", "liquid kappa", "sigma", "latent heat", "vapour rho", "vapour cp", "vapour mu", "vapour kappa"];
    let bars = [0.5, 0.2, 3.0, 3.0, 3.0, 3.0, 0.5, 1.0, 3.0, 3.0, 3.0];
    for (f, rows) in PUBLISHED {
        let mut worst = [(0.0f64, 0.0); 11];
        for r in rows {
            let s = f.at_temperature(r[0]).unwrap();
            let (l, v) = (s.liquid, s.vapour);
            let ours = [s.p, l.rho, l.cp, l.mu, l.kappa, s.sigma, s.latent, v.rho, v.cp, v.mu, v.kappa];
            let theirs = [1e6 * r[1], r[2], 1e3 * r[3], 1e-6 * r[4], r[5], r[6], 1e3 * (r[12] - r[7]), r[8], 1e3 * r[9], 1e-6 * r[10], r[11]];
            for i in 0..11 {
                let off = 100.0 * (ours[i] / theirs[i] - 1.0);
                if off.abs() > worst[i].0.abs() {
                    worst[i] = (off, r[0]);
                }
            }
        }
        for i in 0..11 {
            g.note(&format!("{} {}: {:+.3} % at {} K", f.name(), what[i], worst[i].0, worst[i].1));
            g.below(&format!("{} {}, %", f.name(), what[i]), worst[i].0.abs(), bars[i]);
        }
    }
    // The web book takes later correlations for these (THEORY.md 13.4).
    g.judge(&[
        "parahydrogen liquid mu, %",
        "parahydrogen vapour mu, %",
        "normalHydrogen liquid mu, %",
        "normalHydrogen vapour mu, %",
        "normalHydrogen sigma, %",
        "carbonDioxide sigma, %",
        "methane liquid mu, %",
        "methane vapour mu, %",
    ]);
}

#[test]
fn f1_the_fixed_points() {
    let mut g = Gate::new("F1");
    // The triple point as the papers of the equations state it, K and Pa; then
    // the web book at 1 atm (carbon dioxide: 1 MPa): Pa, K, kJ/kg of liquid and
    // vapour.
    let points = [
        (Nitrogen, 63.151, 12523.0, 101325.0, 77.3550, -122.018, 77.1577),
        (Parahydrogen, 13.8033, 7041.0, 101325.0, 20.2713, 0.0, 446.065),
        (NormalHydrogen, 13.957, 7360.0, 101325.0, 20.3689, 0.0, 448.711),
        (CarbonDioxide, 216.592, 517950.0, 1e6, 233.028, 112.657, 435.296),
        (Methane, 90.6941, 11696.0, 101325.0, 111.667, 0.0, 510.828),
        (Oxygen, 54.361, 146.33, 101325.0, 90.1878, -133.368, 79.6882),
    ];
    for (f, tt, pt, p, t, liquid, vapour) in points {
        let ours = f.p_sat(tt).unwrap();
        let slope = (f.p_sat(tt + 0.01).unwrap() - ours) / 0.01;
        g.below(&format!("{} triple point, K", f.name()), ((pt - ours) / slope).abs(), 0.05);
        let s = f.at_pressure(p).unwrap();
        g.below(&format!("{} saturation at {p} Pa, K", f.name()), (s.t - t).abs(), 0.05);
        g.below(&format!("{} latent heat there, %", f.name()), 100.0 * (s.latent / (1e3 * (vapour - liquid)) - 1.0).abs(), 0.5);
    }
    g.judge(&[]);
}

#[test]
fn f3_f4_the_curves_agree_with_one_another() {
    let mut g = Gate::new("F3, F4");
    for f in FLUIDS {
        let ((t0, t1), (p0, p1)) = (f.temperatures(), f.pressures());
        let (mut clapeyron, mut back) = (0.0f64, 0.0f64);
        for i in 0..=20 {
            let x = i as f64 / 20.0;
            let p = p0 * (p1 / p0).powf(x);
            back = back.max((f.p_sat(f.t_sat(p).unwrap()).unwrap() / p - 1.0).abs());
            let t = t0 + (0.01 + 0.98 * x) * (t1 - t0);
            let h = 1e-4 * t;
            let slope = (f.p_sat(t + h).unwrap() - f.p_sat(t - h).unwrap()) / (2.0 * h);
            let s = f.at_temperature(t).unwrap();
            clapeyron = clapeyron.max((t * (1.0 / s.vapour.rho - 1.0 / s.liquid.rho) * slope / s.latent - 1.0).abs());
        }
        g.below(&format!("{} Clapeyron, %", f.name()), 100.0 * clapeyron, 0.5);
        g.below(&format!("{} p_sat(T_sat(p)) over p", f.name()), back, 1e-10);
    }
    g.judge(&[]);
}

/// Values the papers print to check a program by, and rows of their tables.
#[test]
fn the_papers_own_values() {
    let mut g = Gate::new("papers");
    // Lemmon and Jacobsen, Table V, at zero density: K, uPa s, mW/(m K).
    for (f, t, mu, kappa) in [
        (Nitrogen, 100.0, 6.90349, 9.27749),
        (Nitrogen, 300.0, 17.8771, 25.9361),
        (Oxygen, 100.0, 7.70243, 8.94334),
        (Oxygen, 300.0, 20.6307, 26.4403),
    ] {
        let v = f.vapour(1e5, t).unwrap();
        g.below(&format!("{} dilute mu at {t} K, %", f.name()), 100.0 * (1e6 * v.mu / mu - 1.0).abs(), 1e-3);
        g.below(&format!("{} dilute kappa at {t} K, %", f.name()), 100.0 * (1e3 * v.kappa / kappa - 1.0).abs(), 1e-3);
    }
    // Assael et al. 2011, Table 7, and 1986, Table 3; Huber et al. 2016.
    let kappa = |f: Fluid, t, p| 1e3 * f.vapour(p, t).unwrap().kappa;
    g.below("normalHydrogen dilute kappa at 298.15 K, %", 100.0 * (kappa(NormalHydrogen, 298.15, 1e5) / 185.67 - 1.0).abs(), 0.01);
    g.below("parahydrogen dilute kappa at 298.15 K, %", 100.0 * (kappa(Parahydrogen, 298.15, 1e5) / 192.38 - 1.0).abs(), 0.01);
    g.below("normalHydrogen dilute kappa at 35 K, %", 100.0 * (kappa(NormalHydrogen, 35.0, 1e5) / 26.988 - 1.0).abs(), 0.01);
    g.below("carbonDioxide dilute kappa at 250 K, %", 100.0 * (kappa(CarbonDioxide, 250.0, 6e5) / 12.99 - 1.0).abs(), 0.05);
    for (t, mu) in [(25.0, 1.318), (100.0, 4.219), (300.0, 8.969)] {
        let ours = 1e6 * NormalHydrogen.vapour(1e5, t).unwrap().mu;
        g.below(&format!("normalHydrogen dilute mu at {t} K, %"), 100.0 * (ours / mu - 1.0).abs(), 0.05);
    }
    // Technical Note 617, page 29: saturated liquid, degrees Rankine and 1e-5
    // lb/(ft s). Its densities are another equation's, its dilute gas is
    // Woolley's, and the equation it prints is 2 % off it on the coldest rows
    // with both; as printed, with 3868.092, 32 to 72 %.
    for (rankine, mu) in [(26.0, 1.605), (30.0, 1.240), (36.0, 0.917), (45.0, 0.634), (50.0, 0.519)] {
        let ours = Parahydrogen.at_temperature(rankine / 1.8).unwrap().liquid.mu;
        g.below(&format!("parahydrogen liquid mu at {rankine} R, %"), 100.0 * (ours / (mu * 1e-5 * 1.488164) - 1.0).abs(), 3.0);
    }
    // Friend, Ely, Ingham, Table A2: K, uPa s, mW/(m K).
    for (t, mu, kappa) in [(92.0, 194.89, 209.7), (110.0, 122.39, 186.0), (144.0, 61.85, 137.9), (170.0, 38.76, 100.5)] {
        let l = Methane.at_temperature(t).unwrap().liquid;
        g.below(&format!("methane liquid mu at {t} K, %"), 100.0 * (1e6 * l.mu / mu - 1.0).abs(), 0.5);
        g.below(&format!("methane liquid kappa at {t} K, %"), 100.0 * (1e3 * l.kappa / kappa - 1.0).abs(), 0.5);
    }
    // The ideal gas's heat capacity: 5/2 R of motion alone, which is all cold
    // parahydrogen has, and R more where the molecules turn freely.
    let r = |f: Fluid| 8.3145 / f.molar_mass();
    for (f, t, cp) in [(Nitrogen, 300.0, 3.5), (Parahydrogen, 21.0, 2.5), (Oxygen, 200.0, 3.5)] {
        let v = f.gas(t, 1e-6); // thin enough to be an ideal gas
        g.below(&format!("{} ideal cp over R at {t} K from {cp}, %", f.name()), 100.0 * (v.cp / r(f) / cp - 1.0).abs(), 0.5);
    }
    // The liquid's thermal expansion against its own densities at one pressure.
    for f in FLUIDS {
        let s = f.at_temperature(0.6 * f.temperatures().0 + 0.4 * f.temperatures().1).unwrap();
        let density = |t: f64| {
            let (mut lo, mut hi) = (0.95 * s.liquid.rho, 1.05 * s.liquid.rho);
            for _ in 0..60 {
                let mid = 0.5 * (lo + hi);
                if f.gas(t, mid).p < s.p { lo = mid } else { hi = mid }
            }
            lo
        };
        let d = 1e-3 * s.t;
        let slope = (density(s.t - d) - density(s.t + d)) / (2.0 * d * s.liquid.rho);
        g.below(&format!("{} liquid's expansion against its densities, relative", f.name()), (f.expansion(&s) / slope - 1.0).abs(), 1e-3);
    }
    // The vapour is that of saturation where the two meet.
    for f in FLUIDS {
        let s = f.at_temperature(f.temperatures().0).unwrap();
        let v = f.vapour(s.p, s.t).unwrap();
        g.below(&format!("{} vapour's density at saturation, relative", f.name()), (v.rho / s.vapour.rho - 1.0).abs(), 1e-9);
        g.below(&format!("{} vapour's cp at saturation, relative", f.name()), (v.cp / s.vapour.cp - 1.0).abs(), 1e-7);
    }
    g.judge(&[]);
}

#[test]
fn outside_the_range_is_refused_with_the_range() {
    for f in FLUIDS {
        let ((t0, t1), (p0, p1)) = (f.temperatures(), f.pressures());
        for ok in [f.at_temperature(t0), f.at_temperature(t1), f.at_pressure(p0), f.at_pressure(p1)] {
            let s = ok.unwrap();
            assert!(s.liquid.rho > s.vapour.rho && s.latent > 0.0 && s.sigma > 0.0, "{}: {s:?}", f.name());
        }
        for (bad, low) in [(f.p_sat(t0 - 0.01), true), (f.t_sat(0.99 * p0), true), (f.p_sat(t1 + 0.01), false), (f.t_sat(1.01 * p1), false), (f.t_sat(f64::NAN), false)] {
            let e = bad.unwrap_err();
            assert_eq!(e.contains("no liquid below the triple point"), low, "{e}");
            assert!(e.contains(&format!("{t0:.6} to {t1:.6} K")), "{e}");
        }
        assert!(f.vapour(p0, t0 - 1.0).is_err() && f.vapour(p0, 301.0).is_err());
        assert_eq!(Fluid::named(f.name()), Ok(f));
    }
    assert!(Fluid::named("helium").unwrap_err().contains("\"parahydrogen\""));
}

fn shipped() -> String {
    std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("cases/nitrogenTank.jsonc")).unwrap()
}

#[test]
fn a_case_by_name() {
    let read = |text: &str| Case::parse(text, Path::new("."));
    let c = read(&shipped()).unwrap();
    let q = c.heat.as_ref().unwrap();
    assert!((q.t_sat - 77.355).abs() < 1e-3 && (c.rho[0] - 806.1).abs() < 0.1, "{c:?}");
    assert_eq!(c.phases, ["nitrogenLiquid", "nitrogenVapour"]);
    let named = c.fluid.as_ref().unwrap();
    assert!(named.values.len() == 11 && named.values.iter().all(|v| !v.3));

    // A number of the case's own goes before the table's, and is said to.
    let own = r#""fluid": "nitrogen", "phases": [ { "name": "LN2", "nu": 2e-7 }, { "cp": 1111 } ], "sigma": 0,"#;
    let own = read(&shipped().replace("\"fluid\": \"nitrogen\",", own).replace("\"model\"", "\"latentHeat\": 2e5, \"model\"")).unwrap();
    let r = own.heat.as_ref().unwrap();
    assert_eq!((r.latent, r.cp[1], r.cp[0], own.rho, own.mu[0]), (2e5, 1111.0, q.cp[0], c.rho, 2e-7 * c.rho[0]));
    assert_eq!((own.phases[0].as_str(), own.phases[1].as_str()), ("LN2", "nitrogenVapour"));
    let mine: Vec<&str> = own.fluid.as_ref().unwrap().values.iter().filter(|v| v.3).map(|v| v.0.as_str()).collect();
    assert_eq!(mine, ["vof.phases[0].nu", "vof.phases[1].cp", "vof.sigma", "vof.phaseChange.latentHeat"]);

    for (from, to, says) in [
        ("\"nitrogen\"", "\"helium\"", "vof.fluid: \"helium\" is not a fluid known here"),
        ("\"nitrogen\"", "7", "vof.fluid: 7; it is a name"),
        ("\"fluid\": \"nitrogen\",", "", "vof.pressure: belongs to vof.fluid"),
        ("\"pressure\": 101325,", "", "vof.pressure: missing"),
        ("101325", "\"1 atm\"", "vof.pressure: \"1 atm\"; it is a number"),
        ("101325", "1000", "vof.pressure: 1000 Pa: no liquid below the triple point"),
        ("101325", "3e6", "above 0.9 of the critical temperature"),
        ("\"fluid\": \"nitrogen\",", "\"fluid\": \"nitrogen\", \"phases\": [ {} ],", "vof.phases: names 1"),
        ("\"fluid\": \"nitrogen\",", "\"fluid\": \"nitrogen\", \"phases\": [ { \"rho\": \"a\" }, {} ],", "vof.phases[0].rho"),
        ("\"fluid\": \"nitrogen\",\n    \"pressure\": 101325,", "\"fluid\": \"carbonDioxide\", \"pressure\": 101325,", "no liquid below the triple point"),
    ] {
        let text = shipped();
        assert!(text.contains(from), "{from}");
        let e = read(&text.replace(from, to)).err().map(|e| e.to_string()).unwrap_or_default();
        assert!(e.contains(says), "{to}: {e}");
    }
}

/// The command prints one JSON value, the numbers a case gets, and refuses with
/// the same words on stderr.
#[test]
fn the_fluid_command() {
    let ask = |args: &[&str]| {
        let r = Command::new(env!("CARGO_BIN_EXE_ofgpu-ultrafast")).arg("fluid").args(args).output().unwrap();
        (r.status.success(), String::from_utf8(r.stdout).unwrap(), String::from_utf8(r.stderr).unwrap())
    };
    let json = |args: &[&str]| -> Value {
        let (ok, out, err) = ask(args);
        assert!(ok && err.is_empty(), "{args:?}: {err}");
        serde_json::from_str(&out).unwrap()
    };
    let v = json(&["nitrogen", "101325"]);
    let c = Case::parse(&shipped(), Path::new(".")).unwrap();
    let q = c.heat.as_ref().unwrap();
    // The liquid's expansion, which a case takes with "buoyancy" alone.
    let beta = Fluid::Nitrogen.expansion(&Fluid::Nitrogen.at_pressure(101325.0).unwrap());
    assert!((v["beta"].as_f64().unwrap() / beta - 1.0).abs() < 1e-8);
    for (key, is) in [("name", Value::from("nitrogen")), ("pressure", 101325.0.into()), ("TSat", q.t_sat.into()), ("latentHeat", q.latent.into()), ("molarMass", 28.01348e-3.into())] {
        assert_eq!(v[key], is, "{key}");
    }
    assert_eq!(v["sigma"], c.fluid.as_ref().unwrap().values.iter().find(|w| w.0 == "vof.sigma").unwrap().1);
    for (i, phase) in ["liquid", "vapour"].into_iter().enumerate() {
        assert_eq!(v[phase], serde_json::json!({ "rho": c.rho[i], "mu": c.mu[i], "cp": q.cp[i], "kappa": q.kappa[i] }));
    }
    // The ends the list gives are pressures the command takes.
    let list = json(&[]);
    assert_eq!(list.as_array().unwrap().len(), FLUIDS.len());
    for f in list.as_array().unwrap() {
        for (p, t) in f["pressure"].as_array().unwrap().iter().zip(f["temperature"].as_array().unwrap()) {
            let v = json(&[f["name"].as_str().unwrap(), &p.to_string()]);
            assert!((v["TSat"].as_f64().unwrap() - t.as_f64().unwrap()).abs() < 1e-5, "{f}");
        }
    }
    for (args, says) in [
        (&["helium", "1e5"][..], "\"helium\" is not a fluid known here"),
        (&["carbonDioxide", "101325"], "no liquid below the triple point"),
        (&["nitrogen", "3e6"], "above 0.9 of the critical temperature"),
        (&["nitrogen", "NaN"], "not a number"),
        (&["nitrogen", "1 atm"], "\"1 atm\" is not a pressure"),
        (&["nitrogen"], "a name and an absolute pressure"),
    ] {
        let (ok, out, err) = ask(args);
        assert!(!ok && out.is_empty() && err.contains(says), "{args:?}: {out} {err}");
    }
}

/// Every file under `dir`, by its path from there.
fn files(dir: &Path, base: &Path, out: &mut Vec<(PathBuf, Vec<u8>)>) {
    let mut all: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    all.sort();
    for p in all {
        if p.is_dir() {
            files(&p, base, out);
        } else {
            out.push((p.strip_prefix(base).unwrap().to_path_buf(), std::fs::read(&p).unwrap()));
        }
    }
}

/// F5: the numbers the start of the run prints, typed into the case in place of
/// the name, give the same run to the byte.
#[test]
fn f5_by_name_and_by_its_numbers() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("by_name");
    let _ = std::fs::remove_dir_all(&dir);
    let run = |sub: &str, text: &str| {
        let d = dir.join(sub);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("case.jsonc"), text).unwrap();
        let r = Command::new(env!("CARGO_BIN_EXE_ofgpu-ultrafast"))
            .arg(d.join("case.jsonc"))
            .args(["-cells", "24", "16", "16", "-endTime", "0.5", "-out"])
            .arg(d.join("out"))
            .output()
            .unwrap();
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        let mut f = Vec::new();
        files(&d.join("out"), &d.join("out"), &mut f);
        (String::from_utf8_lossy(&r.stdout).into_owned(), f)
    };
    let (said, named) = run("named", &shipped());
    let number = |key: &str| {
        let line = said.lines().find(|l| l.trim_start().starts_with(&format!("{key} = "))).unwrap_or_else(|| panic!("{key} in {said}"));
        assert!(line.ends_with("(the table)"), "{line}");
        line.split_whitespace().nth(2).unwrap().to_string()
    };
    let phase = |i: usize| {
        let all: Vec<String> = ["rho", "mu", "cp", "kappa"].iter().map(|k| format!("\"{k}\": {}", number(&format!("vof.phases[{i}].{k}")))).collect();
        format!("{{ \"name\": \"nitrogen{}\", {} }}", ["Liquid", "Vapour"][i], all.join(", "))
    };
    let typed = shipped()
        .replace("\"fluid\": \"nitrogen\",", &format!("\"phases\": [ {}, {} ],", phase(0), phase(1)))
        .replace("\"pressure\": 101325,", &format!("\"sigma\": {},", number("vof.sigma")))
        .replace(
            "\"model\": \"InterfaceHeat\"",
            &format!(
                "\"model\": \"InterfaceHeat\", \"TSat\": {}, \"latentHeat\": {}",
                number("vof.phaseChange.TSat"),
                number("vof.phaseChange.latentHeat")
            ),
        );
    let (_, typed) = run("typed", &typed);
    assert!(named.len() >= 2, "{:?}", named.iter().map(|f| &f.0).collect::<Vec<_>>());
    for (a, b) in named.iter().zip(&typed) {
        println!("[F5] {}: {} bytes, {}", a.0.display(), a.1.len(), if a == b { "the same" } else { "MISSED" });
    }
    assert!(named == typed);
}

/// F6, a list and no gate: the numbers typed into the tests before there was a
/// table, against the table.
#[test]
fn f6_the_numbers_used_so_far() {
    for (typed, f, p) in [(&TYPED[0], Nitrogen, Some(101325.0)), (&TYPED[1], Parahydrogen, Some(101325.0)), (&TYPED[2], CarbonDioxide, None)] {
        let s = match p {
            Some(p) => f.at_pressure(p),
            None => f.at_temperature(typed.t_sat),
        }
        .unwrap();
        let mut rows = vec![("T_sat", typed.t_sat, s.t), ("latent heat", typed.latent, s.latent)];
        for (i, (what, q)) in [(["liquid rho", "liquid mu", "liquid cp", "liquid kappa"], s.liquid), (["vapour rho", "vapour mu", "vapour cp", "vapour kappa"], s.vapour)]
            .into_iter()
            .enumerate()
        {
            let pairs = [(typed.rho[i], q.rho), (typed.mu[i], q.mu), (typed.cp[i], q.cp), (typed.kappa[i], q.kappa)];
            rows.extend(what.into_iter().zip(pairs).map(|(w, (was, is))| (w, was, is)));
        }
        for (what, was, is) in rows {
            let off = 100.0 * (was / is - 1.0);
            println!("[F6] {} {what}: typed {was}, table {is:.6e}: {off:+.2} %{}", typed.name, if off.abs() > 5.0 { "  ABOVE 5 %" } else { "" });
        }
    }
}
