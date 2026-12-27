// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! The report of `verify`, in Korean or English: what was run, how far the two
//! agree and until when, and what neither can say. `verify.csv` holds the
//! table's figures in SI units.

use std::fmt::Write;
use std::path::{Path, PathBuf};

use crate::case::Case;
use crate::compare::{Compared, Diff, End, Table, What, PARTED};
use crate::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lang {
    Ko,
    En,
}

impl Lang {
    /// One of two texts, Korean first; every text here is a pair of them.
    pub(crate) fn of<T>(self, [ko, en]: [T; 2]) -> T {
        if self == Self::Ko { ko } else { en }
    }
}

/// Why a run cannot be trusted to its end.
#[derive(Debug, Clone, PartialEq)]
pub enum Trouble {
    /// By Ctrl-C.
    Stopped,
    Died { code: Option<i32>, said: String },
    /// It did not name itself `ofgpu-vof`.
    Stranger,
    NoHistory(String),
}

/// One of the two runs.
#[derive(Debug, Clone)]
pub struct Side {
    pub title: [&'static str; 2],
    pub version: String,
    pub options: String,
    pub cells: [usize; 3],
    /// Cells of a mesh that is not a block.
    pub count: Option<usize>,
    pub steps: i64,
    /// s: in the time loop, and from start to end.
    pub wall: f64,
    pub whole: f64,
    pub table: Option<Table>,
    pub history: String,
    pub trouble: Option<Trouble>,
    pub reused: bool,
}

pub struct Report {
    pub lang: Lang,
    pub file: PathBuf,
    /// The second run's own case for the same tank.
    pub own_case: Option<PathBuf>,
    pub case: Case,
    pub until: f64,
    /// The second run is this solver's own, on finer cells.
    pub fine: bool,
    pub fast: Side,
    pub other: Side,
    pub compared: Option<Compared>,
    /// The case states a surface tension.
    pub tension: bool,
}

/// What is said of a quantity; the names are `verify.csv`'s.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Verdict {
    Agrees,
    Parts,
    /// The two were not run alike, or one not to the end.
    Withheld,
    TooSmall,
    /// The second run cannot resolve it, so it does not judge the first.
    NoMeasure,
    /// One of the runs had a law that the other had not.
    OtherModel,
    /// After the surface broke, by the end alone: within [`BROKEN`] or not.
    Near,
    Far,
}

/// How far apart the evaporated masses may be at the end once a surface broke,
/// where both runs have the law for it: THEORY.md 11.2.
const BROKEN: f64 = 0.25;

/// A surface that broke while heat crossed it.
struct Broke {
    /// When, in either run that has a law for it, s.
    from: [Option<f64>; 2],
    /// Both runs have the law.
    alike: bool,
}

impl Verdict {
    fn key(self) -> &'static str {
        match self {
            Self::Agrees => "agrees",
            Self::Parts => "parts",
            Self::Withheld => "withheld",
            Self::TooSmall => "tooSmall",
            Self::NoMeasure => "noMeasure",
            Self::OtherModel => "otherModel",
            Self::Near => "agreesAtEnd",
            Self::Far => "partsAtEnd",
        }
    }
}

pub fn is_open(case: &Case) -> bool {
    case.sides.iter().any(|s| matches!(s, crate::case::Side::Open(_)))
}

/// `2026-12-25` from seconds since 1970, UTC.
pub fn day(seconds: u64) -> String {
    let (mut d, mut y) = (seconds / 86400, 1970);
    let leap = |y: u64| y % 4 == 0 && (y % 100 != 0 || y % 400 == 0);
    while d >= 365 + u64::from(leap(y)) {
        d -= 365 + u64::from(leap(y));
        y += 1;
    }
    let mut m = 0;
    for n in [31, 28 + u64::from(leap(y)), 31, 30, 31, 30, 31, 31, 30, 31, 30, 31] {
        if d < n {
            break;
        }
        d -= n;
        m += 1;
    }
    format!("{y}-{:02}-{:02}", m + 1, d + 1)
}

/// Four significant digits.
pub(crate) fn figure(v: f64) -> String {
    if v == 0.0 || !v.is_finite() {
        return format!("{v}");
    }
    let e = v.abs().log10().floor() as i32;
    if (-3..5).contains(&e) { format!("{v:.*}", (3 - e).max(0) as usize) } else { format!("{v:.3e}") }
}

/// A share as a percentage, two significant digits.
fn percent(v: f64) -> String {
    let p = 100.0 * v;
    let digits = if p >= 10.0 || p == 0.0 { 0 } else { (1 - p.log10().floor() as i32).max(0) as usize };
    if digits > 4 { "< 0.001 %".into() } else { format!("{p:.digits$} %") }
}

pub fn mesh(n: [usize; 3], count: Option<usize>) -> String {
    if let Some(c) = count {
        return c.to_string();
    }
    format!("{} x {} x {}", n[0], n[1], n[2])
}

/// The report of a case this solver does not take.
pub fn refused(l: Lang, case: &Path, version: &str, why: &Error) -> String {
    let case = case.display();
    l.of([
        format!(
            "# 검증 보고서: 대조하지 못했습니다\n\n- 케이스: `{case}`\n- 빠른 솔버: {version}\n\n\
             빠른 솔버가 이 케이스를 받지 않았습니다. 이유는 다음과 같습니다.\n\n> {why}\n\n\
             비교할 값이 없으므로 정확한 솔버도 돌리지 않았습니다. 대조한 시간은 0초입니다.\n"
        ),
        format!(
            "# Verification report: nothing was compared\n\n- case: `{case}`\n- fast solver: {version}\n\n\
             The fast solver does not take this case. It says:\n\n> {why}\n\n\
             There is nothing to compare with, so the accurate solver was not run. Compared: 0 s.\n"
        ),
    ])
}

/// The difference at the end as a share of the second run's figure.
fn at_end(d: &Diff) -> f64 {
    (d.value[0] - d.value[1]).abs() / d.scale
}

impl Report {
    /// Were the two runs alike, and compared as far as was asked or as makes
    /// sense?
    pub fn whole(&self) -> bool {
        self.other.trouble.is_none()
            && self.compared.as_ref().is_some_and(|c| !matches!(c.end, End::Short(_)) && c.start.is_none() && c.motion.is_none())
    }

    fn verdict(&self, d: &Diff) -> Verdict {
        match d {
            _ if !self.whole() => Verdict::Withheld,
            d if d.still => Verdict::TooSmall,
            // The mean rate is the mass at the end over the time: one verdict.
            d if matches!(d.what, What::Mass | What::Rate) && self.mixed().is_some() => Verdict::OtherModel,
            d if matches!(d.what, What::Mass | What::Rate) && self.broke().is_some() => match self.broke() {
                Some(b) if !b.alike => Verdict::OtherModel,
                _ if at_end(d) <= BROKEN => Verdict::Near,
                _ => Verdict::Far,
            },
            d if matches!(d.what, What::Mass | What::Rate) && self.unresolved().is_some() => Verdict::NoMeasure,
            d if d.parted.is_some() => Verdict::Parts,
            _ => Verdict::Agrees,
        }
    }

    /// Whether the second run has a law for the surface's thermal layer: a
    /// build that has one, on a case that asks for it, writes the layer's age.
    /// The only place that asks.
    fn layer_law(&self) -> bool {
        self.fine || self.other.table.as_ref().is_some_and(|t| t.has("meanLayerAge").is_some())
    }

    /// Whether the second run has the law of a breaking surface: `ofgpu-vof`
    /// writes the loss by breaking with it alone.
    fn renewal_law(&self) -> bool {
        self.fine || self.other.table.as_ref().is_some_and(|t| t.has("breakingLoss").is_some())
    }

    /// What waves did to the fast run's layer where the second run has no law
    /// for it (`Table::mixed`): `ofgpu-vof` has none.
    fn mixed(&self) -> Option<[f64; 3]> {
        let c = self.compared.as_ref().filter(|_| !self.fine)?;
        self.fast.table.as_ref()?.mixed(c.t)
    }

    /// Whether a surface broke in a run whose heat then came by `renewal`.
    fn broke(&self) -> Option<Broke> {
        let (q, c) = (self.case.heat.as_ref().filter(|_| !self.fine)?, self.compared.as_ref()?);
        let starts = |s: &Side| s.table.as_ref().and_then(|t| t.starts("breakingLoss", c.t));
        let from = [starts(&self.fast).filter(|_| q.renewal), starts(&self.other)];
        from.iter().any(Option::is_some).then(|| Broke { from, alike: q.renewal && self.renewal_law() })
    }

    /// The thickness that a layer of heat in the liquid has at the end, and
    /// the second run's smallest cell, where the cell is too large for it and
    /// `ofgpu-vof` finds the evaporation by its cells. Four cells: THEORY.md 11.2.
    fn unresolved(&self) -> Option<[f64; 2]> {
        let (q, c) = (self.case.heat.as_ref()?, self.compared.as_ref()?);
        if self.layer_law() {
            return None;
        }
        let a = q.kappa[0] / (self.case.rho[0] * q.cp[0]);
        let thick = (std::f64::consts::PI * a * (c.t + q.initial_age)).sqrt();
        let dims = if self.case.two_d() { 2 } else { 3 };
        let size: [f64; 3] = std::array::from_fn(|d| self.case.max[d] - self.case.min[d]);
        let cell = match self.other.count {
            // a mean cell of the box round the tank
            Some(n) => (size.iter().product::<f64>() / n as f64).cbrt(),
            None => (0..dims).map(|d| size[d] / self.other.cells[d] as f64).fold(f64::INFINITY, f64::min),
        };
        (4.0 * cell > thick).then_some([thick, cell])
    }

    /// Every assumption both runs make: where they agree on these, that says
    /// nothing of their truth. The only list of them.
    fn shared(&self) -> Vec<[String; 2]> {
        let mut v: Vec<[&str; 2]> = vec![
            ["탱크는 변형되지 않고 정해진 대로만 움직입니다. 액체의 힘이 탱크나 배를 되밀지 않습니다.", "The tank is rigid and moves as stated; the liquid does not push the tank or the ship back."],
            ["기체는 압축되지 않습니다. 갇힌 기체의 완충과 파도가 벽을 때리는 순간의 압력은 나오지 않습니다.", "The gas is incompressible: no cushion of trapped gas, no impact pressures."],
            ["벽 마찰은 셀이 분해하는 만큼만 있습니다. 벽 경계층은 대개 셀보다 얇습니다.", "Wall friction as far as the cells resolve it; the layer at a wall is mostly thinner than a cell."],
        ];
        let renewal = self.case.heat.as_ref().is_some_and(|q| q.renewal);
        let mixing = self.case.heat.as_ref().is_some_and(|q| q.mixing);
        v.push(if mixing {
            ["난류 모형이 없습니다. 셀보다 작은 소용돌이는 흐름에 없고, 열에는 문헌의 두 식으로만 들어갑니다(`renewal`, `mixing`).", "No turbulence model: eddies below the cell are not in the flow, and in the heat by two laws of the literature alone (`renewal`, `mixing`)."]
        } else if renewal && !self.renewal_law() {
            ["난류 모형이 없습니다. 셀보다 작은 소용돌이는 흐름에 없고, 열에는 수면이 부서질 때만, 빠른 솔버에만 있습니다(`renewal`).", "No turbulence model: eddies below the cell are not in the flow, and in the heat only where the surface breaks and in the fast solver alone (`renewal`)."]
        } else if renewal {
            ["난류 모형이 없습니다. 셀보다 작은 소용돌이는 흐름에 없고, 열에는 수면이 부서질 때만 문헌의 식으로 들어갑니다(`renewal`).", "No turbulence model: eddies below the cell are not in the flow, and in the heat only where the surface breaks, by a law of the literature (`renewal`)."]
        } else {
            ["난류 모형이 없습니다. 셀보다 작은 소용돌이는 흐름에도 열에도 없습니다.", "No turbulence model: eddies below the cell are in neither the flow nor the heat."]
        });
        if self.case.heat.is_some() {
            v.extend(if self.case.gas.is_some() {
                [
                    ["기체 공간의 압력과 밀도는 어디서나 같습니다. 기체의 층은 온도에만 있습니다.", "One pressure and one density for the whole gas space; only its temperature varies."],
                    ["표면은 언제나 그 순간 기체 압력의 포화 온도입니다.", "The surface is always at saturation at the gas's pressure of the moment."],
                ]
            } else {
                [
                    ["압력이 일정합니다. 증발해도 탱크 압력이 오르지 않습니다.", "Constant pressure: evaporation does not raise the tank's."],
                    ["포화 온도가 하나로 일정하고, 표면은 언제나 그 온도입니다.", "One constant saturation temperature, and the surface is at it always."],
                ]
            });
            if !mixing {
                v.push(["부서지지 않는 파도 밑의 약한 난류가 증발에 더하는 몫은 없습니다. 오래 이어지는 잔잔한 흔들림에서는 둘 다 적을 수 있습니다.", "What the weak turbulence under waves that do not break adds to the evaporation is in neither: over long gentle motion both may give too little."]);
            } else if self.fine {
                v.push(["부서지지 않는 파도가 표면 온도층을 섞는 몫(`mixing`)은 작은 탱크의 측정 아홉 개에서 나온 식 하나입니다.", "What waves that do not break mix into the surface's layer (`mixing`) is one law, from nine measurements in small tanks."]);
            }
            v.extend([
                if self.case.gas.is_some() {
                    ["액체의 밀도와 두 상의 점도, 비열, 열전도율이 일정합니다.", "Constant density of the liquid, and constant viscosity, heat capacity and conductivity of both phases."]
                } else {
                    ["밀도, 점도, 비열, 열전도율, 잠열이 일정합니다.", "Constant density, viscosity, heat capacity, conductivity and latent heat."]
                },
            ]);
            if crate::wall::with_history(&self.case) {
                v.extend([
                    ["벽 옆 온도층은 유체가 벽을 떠날 때만 새로 시작합니다. 벽을 따라 흐르는 액체는 멈춘 것으로 보고, 벽 옆의 자연 대류도 없습니다. 온도를 고정한 벽은 수십 초 뒤부터 열이 적게 나옵니다.", "The thermal layer at a wall begins anew only where fluid leaves it: liquid that slides along counts as resting, and there is no natural convection in it. A wall held at a temperature gives too little heat after some tens of seconds."],
                    ["벽의 온도는 두께 방향으로 하나이고, 벽을 따라 열이 흐르지 않습니다.", "One temperature through a wall, and no conduction along it."],
                ]);
                v.push(match self.case.heat.as_ref().is_some_and(|q| q.boiling.is_some()) {
                    true => ["벽의 비등은 고여 있는 포화 액체의 문헌 식입니다. 벽의 방향, 거칠기, 액체의 흐름은 넣지 않습니다. 잰 값은 두세 배까지 흩어지고, 핵비등에서는 더합니다. 기포는 한 스텝 안에 수면에 닿습니다.", "Boiling at a wall is the literature's for a pool of saturated liquid: no orientation, roughness or flow. Measurements scatter by a factor of two or three, more in nucleate boiling. Bubbles are at the surface within the step."],
                    false => ["벽에서 끓는 것은 넣지 않습니다.", "Boiling at a wall is in neither."],
                });
            }
        }
        if self.case.heat.is_some() && self.layer_law() && !self.fine {
            v.push(["표면 온도층을 둘 다 같은 법칙으로 구합니다. 법칙이 틀리면 함께 틀립니다.", "Both take the surface's thermal layer from the same law; where it is wrong, both are."]);
        }
        if renewal && self.renewal_law() && !self.fine {
            v.push(["부서진 수면이 새 액체로 바뀌는 몫(`renewal`)도 둘 다 같은 법칙으로 구합니다. 부서진 뒤에 증발량이 맞아도 한 법칙을 두 프로그램이 같게 셈했다는 뜻이고, 잰 증발량과 맞는다는 뜻이 아닙니다.", "Both take what a breaking surface renews (`renewal`) from the same law too: masses that agree after it breaks show one law stated twice, not a measured rate."]);
        }
        if self.fine {
            v.push(["나머지 가정과 수치 기법도 모두 같습니다. 같은 솔버이기 때문입니다.", "Every other assumption and the whole method: it is the same solver."]);
        }
        v.into_iter().map(|p| p.map(String::from)).collect()
    }

    /// Where the two solvers differ by what they solve.
    fn unlike(&self) -> Vec<[String; 2]> {
        if self.fine {
            return Vec::new();
        }
        let mut v = vec![["수치 기법이 다릅니다. 빠른 솔버는 단정밀도로 셈합니다.", "The methods differ; the fast solver works in single precision."]];
        if self.tension {
            v.push(["표면장력은 정확한 솔버에만 있습니다.", "Surface tension is in the accurate solver alone."]);
        }
        if is_open(&self.case) {
            v.push(["열린 면에 닿은 액체를 다르게 다룹니다. 그래서 액체가 넘치면 그때까지만 비교합니다.", "They treat liquid at an open side differently, so a comparison ends when liquid spills."]);
        }
        if self.case.heat.is_some() {
            v.push(["증발한 기체의 부피는 정확한 솔버의 흐름에만 들어갑니다.", "The volume of the vapour is in the accurate solver's flow alone."]);
            if self.case.heat.as_ref().is_some_and(|q| q.renewal) && !self.renewal_law() {
                v.push(["수면이 부서질 때 새 액체로 바뀌는 몫(`renewal`)은 빠른 솔버에만 있습니다. 부서진 뒤의 증발량 차이는 모형의 차이입니다.", "What a breaking surface renews (`renewal`) is in the fast solver alone: once it breaks, a difference in evaporated mass is one of models."]);
            }
            if self.case.heat.as_ref().is_some_and(|q| q.mixing) {
                v.push(["부서지지 않는 파도가 표면 온도층을 섞는 몫(`mixing`)은 빠른 솔버에만 있습니다. 그런 파도가 있으면 증발량 차이는 모형의 차이입니다.", "What waves that do not break mix into the surface's layer (`mixing`) is in the fast solver alone: where there are such waves, a difference in evaporated mass is one of models."]);
            }
            if !self.layer_law() {
                v.push(["표면 온도층을 빠른 솔버는 정확한 해의 법칙으로, 정확한 솔버는 셀로 풉니다.", "The surface's thermal layer: by a law from the exact solution in the fast solver, by the cells in the accurate one."]);
            }
        }
        v.into_iter().map(|p| p.map(String::from)).collect()
    }

    fn name(&self, w: What) -> &'static str {
        self.lang.of(match w {
            What::Path => ["무게중심의 최대 이동, mm", "centroid's largest excursion, mm"],
            What::Axis(d) => [["x 방향 최대 이동, mm", "along x, mm"], ["y 방향 최대 이동, mm", "along y, mm"], ["z 방향 최대 이동, mm", "along z, mm"]][d],
            What::Volume => ["액체 부피(끝), m³", "liquid volume at the end, m³"],
            What::Area => ["계면 넓이(평균), m²", "interface area, mean, m²"],
            What::Mass => ["증발량(끝), kg", "evaporated by the end, kg"],
            What::Rate => ["증발 속도(평균), kg/s", "rate of evaporation, mean, kg/s"],
            What::Pressure => ["기체 압력(끝), Pa(차이는 압력 변화량 대비)", "pressure of the gas at the end, Pa (difference over its change)"],
            What::Vented => ["배기한 기체(끝), kg", "vented by the end, kg"],
        })
    }

    fn say(&self, d: &Diff, t: f64, end: &End) -> String {
        let (l, most, t, bar) = (self.lang, percent(d.largest), figure(t), 100.0 * BROKEN);
        match (self.verdict(d), d.parted) {
            (Verdict::OtherModel, _) => l.of([format!("판정 안 함, 모형이 다름(최대 {most} 차이)"), format!("not judged: the models differ (up to {most} apart)")]),
            (Verdict::Near, _) => l.of([format!("부서진 뒤라 끝의 값으로 판정: {} 차이로 일치(기준 {bar} %)", percent(at_end(d))), format!("judged at the end, as it broke: agrees within {} (bar {bar} %)", percent(at_end(d)))]),
            (Verdict::Far, _) => l.of([format!("부서진 뒤라 끝의 값으로 판정: **{} 차이로 갈라짐**(기준 {bar} %)", percent(at_end(d))), format!("judged at the end, as it broke: **parts, {} apart** (bar {bar} %)", percent(at_end(d)))]),
            (Verdict::NoMeasure, _) => l.of([format!("판정 안 함, 정확한 솔버가 온도층을 못 풂(최대 {most} 차이)"), format!("not judged: the accurate run does not resolve the layer (up to {most} apart)")]),
            (Verdict::Withheld, _) => l.of([format!("판정 보류. {t} s까지 최대 {most} 차이"), format!("no verdict; up to {most} apart by {t} s")]),
            (Verdict::TooSmall, _) => l.of([format!("거의 움직이지 않아 판정 안 함(최대 {most})"), format!("hardly moves, not judged (at most {most})")]),
            (_, Some(p)) => l.of([format!("**{} s부터 갈라짐**(최대 {most})", figure(p)), format!("**parts from t = {} s on** (at most {most})", figure(p))]),
            (_, None) if matches!(end, End::Spill(_)) => l.of([format!("넘치기 전까지 {most} 이내로 일치"), format!("agrees within {most} until the spill")]),
            _ => l.of([format!("{most} 이내로 일치"), format!("agrees within {most}")]),
        }
    }

    /// What went wrong or ended early, in words.
    fn remarks(&self) -> Vec<String> {
        let l = self.lang;
        let (one, two) = (l.of(self.fast.title), l.of(self.other.title));
        let mut out = Vec::new();
        match &self.other.trouble {
            None => {}
            Some(Trouble::Stopped) => out.push(l.of([
                format!("{two}를 사용자가 도중에 멈췄습니다."),
                format!("The {two} was stopped by the user."),
            ])),
            Some(Trouble::Died { code, said }) => {
                let code = code.map_or(l.of(["없음", "none"]).to_string(), |c| c.to_string());
                out.push(if self.other.steps == 0 {
                    l.of([
                        format!("{two}가 이 케이스를 시작하지 못했습니다(종료 코드 {code}). 그 이유로 남긴 말: `{said}`"),
                        format!("The {two} did not start on this case (exit code {code}). It says: `{said}`"),
                    ])
                } else {
                    l.of([
                        format!("{two}가 끝까지 돌지 못했습니다(종료 코드 {code}). 마지막 말: `{said}`"),
                        format!("The {two} did not run to its end (exit code {code}). Its last words: `{said}`"),
                    ])
                });
            }
            Some(Trouble::Stranger) => out.push(l.of([
                "`-with`로 준 프로그램이 `ofgpu-vof`라고 밝히지 않았습니다. 아래 값을 검증으로 쓸 수 없습니다.".into(),
                "The program given by `-with` does not name itself `ofgpu-vof`. Its figures verify nothing.".into(),
            ])),
            Some(Trouble::NoHistory(e)) => out.push(l.of([
                format!("{two}의 이력을 읽지 못했습니다: {e}"),
                format!("The {two}'s history cannot be read: {e}"),
            ])),
        }
        for (side, name) in [(&self.fast, one), (&self.other, two)] {
            if let Some(d) = side.table.as_ref().and_then(|t| t.damage.as_ref()) {
                out.push(l.of([
                    format!("{name}의 이력 파일이 손상됐습니다({d}). 그 앞까지만 읽었습니다."),
                    format!("The {name}'s history is damaged ({d}); it was read up to there."),
                ]));
            }
        }
        let Some(c) = &self.compared else {
            out.push(l.of(["비교한 값이 없습니다. 대조한 시간은 0초입니다.".into(), "Nothing was compared: 0 s.".into()]));
            return out;
        };
        let t = figure(c.t);
        match &c.end {
            End::Whole => {}
            End::Short(who) => {
                let who = [one, two][*who];
                let until = self.until;
                out.push(l.of([
                    format!("{who}의 이력이 {t} s에서 끝납니다. 요청한 {until} s 가운데 그때까지만 비교했고, 그 뒤는 알 수 없습니다."),
                    format!("The {who}'s history ends at {t} s. Of the {until} s asked for, only that much was compared; nothing is known beyond."),
                ]));
            }
            End::Spill(when) => {
                let when = when.map(|w| w.map_or(l.of(["그때까지 넘치지 않음", "not by then"]).to_string(), |w| format!("{} s", figure(w))));
                out.push(l.of([
                    format!("액체가 열린 면으로 넘쳤습니다({one} {}, {two} {}). 그 뒤는 두 계산이 다른 문제를 풀게 되므로 {t} s까지만 비교했습니다.", when[0], when[1]),
                    format!("Liquid left through the open side ({one} {}, {two} {}). From then on the two solve different problems, so they were compared up to {t} s.", when[0], when[1]),
                ]));
            }
        }
        if let Some([path, volume]) = c.start {
            out.push(l.of([
                format!("**두 계산의 시작이 다릅니다.** 처음부터 무게중심이 최대 이동의 {}, 부피가 {} 다릅니다. 격자가 처음 수면을 다르게 자르거나 다른 계산의 이력일 수 있습니다. 그래서 판정하지 않습니다.", percent(path), percent(volume)),
                format!("**The two runs do not begin alike:** at the start the centroids are {} of the excursion apart and the volumes {}. The meshes may cut the first surface differently, or a history is of another run. No verdict is given.", percent(path), percent(volume)),
            ]));
        }
        if let Some(p) = self.own_case.as_ref().filter(|_| c.start.is_none()) {
            let (p, [path, volume]) = (p.display(), c.apart);
            out.push(l.of([
                format!("{two}는 같은 탱크를 다른 격자로 적은 자기 케이스(`{p}`)를 풀었습니다. 두 케이스가 같은 문제인지는 여기서 부피, 무게중심, 탱크의 움직임으로만 확인합니다. 처음에 무게중심이 최대 이동의 {}, 부피가 {} 다릅니다.", percent(path), percent(volume)),
                format!("The {two} solved a case of its own for the same tank on another mesh (`{p}`). That the two state the same problem is checked here by volume, centroid and the tank's motion alone. At the start the centroids are {} of the excursion apart and the volumes {}.", percent(path), percent(volume)),
            ]));
        }
        if let Some(m) = c.motion {
            out.push(l.of([
                format!("**두 이력의 탱크 움직임이 다릅니다**(최대 {} m 또는 도). 같은 조건의 계산이 아니므로 판정하지 않습니다.", figure(m)),
                format!("**The tank moves differently in the two histories** (by up to {} m or degrees): not the same case, so no verdict is given.", figure(m)),
            ]));
        }
        if !c.missing.is_empty() {
            let names: Vec<_> = c.missing.iter().map(|w| self.name(*w).split(',').next().unwrap_or("")).collect();
            let names = names.join(", ");
            out.push(l.of([
                format!("한쪽 이력에 없어 비교하지 않은 것: {names}."),
                format!("Not compared, as one of the histories does not have it: {names}."),
            ]));
        }
        if !c.alone.is_empty() {
            let names = c.alone.iter().map(|n| format!("`{n}`")).collect::<Vec<_>>().join(", ");
            out.push(l.of([
                format!("한쪽 이력에만 있어 비교하지 않은 열: {names}."),
                format!("Not compared, columns that only one of the histories has: {names}."),
            ]));
        }
        if let Some([from, mean, most]) = self.mixed() {
            let (from, mean, most) = (figure(from), figure(mean), figure(most));
            out.push(l.of([
                format!("**증발량은 판정하지 않습니다. 두 솔버의 모형이 다릅니다.** {one}에는 부서지지 않는 파도가 표면 온도층을 섞는 식(`mixing`)이 켜져 있고 {two}에는 그런 식이 없습니다. {from} s부터 층의 열 확산이 시간 평균 {mean}배, 최대 {most}배였습니다. 움직임은 비교할 수 있습니다. 증발량까지 대조하려면 `\"mixing\": \"none\"`으로 두고 다시 돌리십시오."),
                format!("**The evaporated mass is not judged: the models differ.** The {one} has a law for what waves that do not break mix into the surface's layer (`mixing`), and the {two} has none. From {from} s on the layer's diffusivity was raised, {mean} times the molecular one in the mean of time and {most} times at most. The motion is compared. To compare the mass as well, run it again with `\"mixing\": \"none\"`."),
            ]));
        }
        if let Some(Broke { from, alike: true }) = self.broke().filter(|_| self.mixed().is_none()) {
            let bar = 100.0 * BROKEN;
            // A single step of it counts as a beginning, so how long it lasted is said as well.
            let [a, b] = [(&self.fast, from[0]), (&self.other, from[1])].map(|(s, f)| match f {
                None => l.of(["부서지지 않음", "it did not"]).to_string(),
                Some(f) => {
                    let (f, long) = (figure(f), figure(s.table.as_ref().map_or(0.0, |t| t.lasts("breakingLoss", c.t))));
                    l.of([format!("{f} s부터 모두 합쳐 {long} s 동안"), format!("from {f} s on, for {long} s in all")])
                }
            });
            out.push(l.of([
                format!("**수면이 부서져서 증발량은 {t} s의 값만으로, 기준 {bar} %로 판정합니다.** 부서진 때: {one}는 {a}, {two}는 {b}. 그 뒤의 증발은 대부분 부서짐에서 오므로 이 시간이 다른 만큼 증발량이 벌어지고, 짧게 돌릴수록 크게 벌어집니다. 두 솔버가 같은 법칙(`renewal`)을 쓰므로 맞아도 한 법칙을 두 번 셈한 것이고, 잰 증발량으로 확인된 것이 아닙니다."),
                format!("**The surface broke, so the evaporated mass is judged at {t} s alone, by a bar of {bar} %.** It broke: {one} {a}; {two} {b}. Most of what evaporates afterwards comes of the breaking, so the masses part by as much as these times do, the more the shorter the run. Both solvers use one law (`renewal`): agreement is that law stated twice, not a measured rate."),
            ]));
        }
        if let Some(Broke { from: [None, Some(from)], alike: false }) = self.broke() {
            let from = figure(from);
            out.push(l.of([
                format!("**증발량은 판정하지 않습니다. 두 솔버의 모형이 다릅니다.** {two}에서는 {from} s부터 부서진 수면이 새 액체로 바뀌는 법칙(`renewal`)이 증발에 들어가고 {one}에서는 꺼져 있습니다. 움직임은 비교할 수 있습니다."),
                format!("**The evaporated mass is not judged: the models differ.** From {from} s on the {two} has a law for what a breaking surface renews (`renewal`), and in the {one} it is off. The motion is compared."),
            ]));
        }
        if let Some(Broke { from: [Some(from), _], alike: false }) = self.broke() {
            let from = figure(from);
            out.push(l.of([
                format!("**증발량은 판정하지 않습니다. 두 솔버의 모형이 다릅니다.** 수면이 {from} s에 부서지기 시작했습니다. 빠른 솔버에는 부서진 수면이 새 액체로 바뀌는 법칙(`renewal`)이 있고 이 {two}의 계산에는 없습니다. 차이가 커도 빠른 솔버의 잘못이라는 뜻이 아니고, 작아도 옳다는 뜻이 아닙니다. 움직임은 비교할 수 있습니다."),
                format!("**The evaporated mass is not judged: the models differ.** The surface began to break at {from} s. The fast solver has a law for what a breaking surface renews (`renewal`) and this run of the {two} has none. A large difference does not make the fast solver wrong, nor a small one right. The motion is compared."),
            ]));
        }
        if let Some([thick, cell]) = self.unresolved() {
            let (thick, cell) = (figure(1e3 * thick), figure(1e3 * cell));
            out.push(l.of([
                format!("**{two}가 표면 온도층을 풀지 못합니다. 증발량은 판정하지 않습니다.** 온도층은 {t} s에 약 {thick} mm인데 {two}의 셀은 {cell} mm이고, 이 계산에는 온도층의 법칙이 없습니다. 이런 셀에서는 {two}의 증발량이 정지한 수면에서도 크게 틀리므로, 차이를 빠른 솔버의 잘못으로 읽으면 안 됩니다. 온도층에 셀이 넷 이상 들어가게 하거나, `vof.phaseChange.layer`를 아는 `ofgpu-vof`라면 케이스에 `\"layer\": \"age\"`를 적으십시오."),
                format!("**The accurate run does not resolve the layer: mass not judged.** The surface's thermal layer is about {thick} mm thick at {t} s, the {two}'s cells are {cell} mm, and this run has no law for the layer. On such cells its evaporation is far off even for a surface at rest, so the difference is not to be read as the fast solver's error. Put four cells or more in the layer, or, if this `ofgpu-vof` knows `vof.phaseChange.layer`, state `\"layer\": \"age\"` in the case."),
            ]));
        }
        if !self.fine && !self.case.silent.is_empty() {
            let walls = self.case.silent.iter().map(|n| format!("`{n}`")).collect::<Vec<_>>().join(", ");
            out.push(l.of([
                format!("케이스에 온도 조건 `T`가 없는 벽({walls})은 두 계산 모두 단열로 풀었습니다. 케이스를 `ofgpu-vof`로 따로 돌리면 이 벽들이 시작 온도로 유지되어 결과가 달라집니다. 벽마다 `T`를 적으십시오."),
                format!("The walls without a `T` in the case ({walls}) were solved as insulated in both runs. A plain `ofgpu-vof` run of the case holds them at their starting temperature and gives another result. State `T` on every wall."),
            ]));
        }
        out
    }

    pub fn markdown(&self) -> String {
        let l = self.lang;
        let (one, two) = (l.of(self.fast.title), l.of(self.other.title));
        let mut s = String::new();
        let mut put = |line: &str| {
            s.push_str(line);
            s.push('\n');
        };
        put(&format!("# {}: {}\n", l.of(if self.fine { ["격자 점검 보고서", "Mesh check"] } else { ["검증 보고서", "Verification report"] }), self.case.name));
        if self.fine {
            put(l.of([
                "빠른 솔버를 두 격자로 돌려 비교했습니다. **검증이 아닙니다.** 답이 셀 크기에 얼마나 흔들리는지만 보여 주며, 솔버 자체의 잘못은 드러나지 않습니다.\n",
                "The fast solver on two meshes. **This is not a verification**: it shows how far the answer depends on the cells, and no fault of the solver itself.\n",
            ]));
        }
        let remarks = self.remarks();
        if let Some(c) = &self.compared {
            let t = figure(c.t);
            let judged: Vec<_> = c.rows.iter().map(|d| (d, self.verdict(d))).collect();
            let of = |v: Verdict| judged.iter().filter(|j| j.1 == v).map(|j| self.name(j.0.what).split(',').next().unwrap_or("")).collect::<Vec<_>>();
            let (near, far) = (of(Verdict::Near), of(Verdict::Far));
            let (agree, part, not) = (of(Verdict::Agrees), of(Verdict::Parts), [of(Verdict::NoMeasure), of(Verdict::OtherModel)].concat());
            let bar = 100.0 * PARTED;
            put(&if !self.whole() {
                l.of([format!("**결론: 판정하지 않습니다.** 대조가 온전하지 않습니다. 비교한 시간은 0~{t} s입니다.\n"), format!("**Outcome: no verdict.** The comparison is not sound. Compared: 0 to {t} s.\n")])
            } else {
                let mut line = l.of([format!("**결론:** 0~{t} s를 비교했습니다."), format!("**Outcome:** compared from 0 to {t} s.")]);
                if !agree.is_empty() {
                    line += &l.of([format!(" {bar} % 이내: {}.", agree.join(", ")), format!(" Within {bar} %: {}.", agree.join("; "))]);
                }
                if !part.is_empty() {
                    line += &l.of([format!(" 갈라짐: {}.", part.join(", ")), format!(" Parted: {}.", part.join("; "))]);
                }
                let end = 100.0 * BROKEN;
                if !near.is_empty() {
                    line += &l.of([format!(" 부서진 뒤 끝의 값이 {end} % 이내: {}.", near.join(", ")), format!(" At the end, after it broke, within {end} %: {}.", near.join("; "))]);
                }
                if !far.is_empty() {
                    line += &l.of([format!(" 부서진 뒤 끝의 값이 {end} % 넘게 다름: {}.", far.join(", ")), format!(" At the end, after it broke, over {end} % apart: {}.", far.join("; "))]);
                }
                if !not.is_empty() {
                    line += &l.of([format!(" 판정 안 함: {}.", not.join(", ")), format!(" Not judged: {}.", not.join("; "))]);
                }
                line + "\n"
            });
        } else {
            put(l.of(["**결론: 비교하지 못했습니다.**\n", "**Outcome: nothing was compared.**\n"]));
        }
        for r in &remarks {
            put(&format!("- {r}"));
        }
        if !remarks.is_empty() {
            put("");
        }

        if let Some(c) = &self.compared {
            put(&format!("## {}\n", l.of(["얼마나 맞는가", "How far they agree"])));
            put(&l.of([
                format!("| 항목 | {one} | {two} | 차이 | 차이의 RMS | 최대 차이 | 5 %를 처음 넘은 때 | 판정 |"),
                format!("| quantity | {one} | {two} | difference | its RMS | its largest | first past 5 % | verdict |"),
            ]));
            put("|---|---|---|---|---|---|---|---|");
            for d in &c.rows {
                let k = if d.what.unit() == "m" { 1e3 } else { 1.0 };
                put(&format!(
                    "| {} | {} | {} | {} | {} | {} | {} | {} |",
                    self.name(d.what), figure(k * d.value[0]), figure(k * d.value[1]), figure(k * (d.value[0] - d.value[1])), percent(d.rms), percent(d.largest),
                    d.parted.map_or("-".into(), |t| format!("{} s", figure(t))), self.say(d, c.t, &c.end)
                ));
            }
            put(&l.of([
                format!(
                    "\nRMS와 최대 차이는 시간에 따른 차이를 {two}의 값으로 나눈 것입니다. 나누는 값은 무게중심은 최대 이동(방향마다 그 방향의 것), \
                     부피는 처음 부피, 넓이는 평균 넓이, 증발은 끝의 증발량과 평균 속도입니다. 증발 속도는 시간을 20등분한 구간의 평균끼리 비교합니다. \
                     같은 숫자가 SI 단위로 `verify.csv`에 있고, 모두 두 `tankHistory.csv`에서 나옵니다.\n"
                ),
                format!(
                    "\nRMS and largest are the difference over time as a share of the {two}'s own figure: the largest excursion for the centroid (each \
                     axis by its own), the volume at the start, the mean area, the mass at the end and the mean rate. Rates are compared as means over \
                     twentieths of the time. `verify.csv` has the same figures in SI units; all of them come from the two `tankHistory.csv`.\n"
                ),
            ]));
        }

        put(&format!("## {}\n", l.of(["무엇을 돌렸나", "What was run"])));
        put(&format!("- {}: `{}`, {} {} s", l.of(["케이스", "case"]), self.file.display(), l.of(["끝나는 시각", "to t ="]), self.until));
        put(&format!("\n| | {one} | {two} |\n|---|---|---|"));
        let sides = [&self.fast, &self.other];
        let mut row = |name: [&str; 2], f: &dyn Fn(&Side) -> String| put(&format!("| {} | {} | {} |", l.of(name), f(sides[0]), f(sides[1])));
        row(["격자", "mesh"], &|s| mesh(s.cells, s.count));
        row(["버전", "version"], &|s| s.version.clone());
        row(["옵션", "options"], &|s| format!("`{}`", s.options));
        row(["스텝", "steps"], &|s| if s.steps > 0 { s.steps.to_string() } else { "-".into() });
        row(["푸는 데 걸린 시간", "wall time, solving"], &|s| format!("{} s", figure(s.wall)));
        row(["시작부터 끝까지", "wall time, all"], &|s| format!("{} s{}", figure(s.whole), if s.reused { l.of([" (전에 돌린 것을 다시 씀)", " (an earlier run, used again)"]) } else { "" }));
        row(["이력", "history"], &|s| format!("`{}`", s.history));
        if self.fast.wall > 0.0 && self.other.wall > 0.0 {
            let sound = self.other.trouble.is_none();
            let ratio = figure(self.other.wall / self.fast.wall);
            put(&if !sound {
                l.of(["\n도중에 끝난 계산이라 걸린 시간의 비는 내지 않습니다.\n".into(), "\nOne run ended early, so no ratio of the times is given.\n".into()])
            } else {
                l.of([format!("\n푸는 시간은 {two}가 {ratio}배입니다.\n"), format!("\nSolving took the {two} {ratio} times as long.\n")])
            });
        }

        put(&format!("## {}\n", l.of(["둘이 함께 두는 가정", "What both assume"])));
        put(l.of([
            "아래에 대해서는 두 계산이 맞아도 옳다는 뜻이 아닙니다. 함께 틀릴 수 있습니다.\n",
            "On these, agreement does not mean that either is right: both can be wrong together.\n",
        ]));
        for a in self.shared() {
            put(&format!("- {}", l.of(a)));
        }
        let unlike = self.unlike();
        if !unlike.is_empty() {
            put(&format!("\n## {}\n", l.of(["둘이 다르게 푸는 것", "What they solve differently"])));
            for a in unlike {
                put(&format!("- {}", l.of(a)));
            }
        }
        put(&format!("\n## {}\n", l.of(["인용하면 안 되는 것", "What must not be quoted"])));
        put(l.of(if self.fine {
            ["- 이 표를 검증 결과로 인용하지 마십시오.", "- This table as a verification."]
        } else {
            ["- 이 일치를 실험과의 일치로 인용하지 마십시오. 두 프로그램끼리 비교한 것입니다.", "- This agreement as agreement with an experiment: two programs were compared."]
        }));
        if self.case.heat.is_some() {
            put(l.of([
                "- 하루 증발률(BOR, `borPerDay`)을 이 계산에서 인용하지 마십시오. 수면이 부서지면 증발량은 잘해야 두 배 안팎으로 맞고, 약하게 부서지면 열 배 넘게 적을 수 있습니다.",
                "- A boil-off rate (BOR, `borPerDay`) from these runs: once the surface breaks the mass is good to a factor of two at best, and may be ten times too low where it breaks weakly.",
            ]));
        }
        put(l.of(["- 파도가 벽을 때리는 압력을 인용하지 마십시오.", "- Pressures of waves that hit a wall."]));
        s
    }

    /// The table in SI units: shares, not percentages, and seconds.
    pub fn csv(&self) -> String {
        let mut s = String::from("quantity,unit,fast,other,difference,scale,rms,largest,partedAt,comparedTo,verdict\n");
        if let Some(c) = &self.compared {
            for d in &c.rows {
                let [a, b] = d.value;
                let parted = d.parted.map(|t| format!("{t:e}")).unwrap_or_default();
                let _ = writeln!(
                    s, "{},{},{a:e},{b:e},{:e},{:e},{:e},{:e},{parted},{:e},{}",
                    d.what.key(), d.what.unit(), a - b, d.scale, d.rms, d.largest, c.t, self.verdict(d).key()
                );
            }
            for w in &c.missing {
                let _ = writeln!(s, "{},{},,,,,,,,{:e},notCompared", w.key(), w.unit(), c.t);
            }
            for n in &c.alone {
                let _ = writeln!(s, "{n},,,,,,,,,{:e},notCompared", c.t);
            }
        }
        let _ = writeln!(s, "wallTimeSolving,s,{:e},{:e},,,,,,,", self.fast.wall, self.other.wall);
        let _ = writeln!(s, "wallTimeAll,s,{:e},{:e},,,,,,,", self.fast.whole, self.other.whole);
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn figures_and_days() {
        assert_eq!([0.0, 12.3456, -0.00123456, 98765.4, 1.23456e-7].map(figure), ["0", "12.35", "-0.001235", "98765", "1.235e-7"]);
        assert_eq!([0.0, 0.00312, 0.1234, 1.5, 1e-9].map(percent), ["0 %", "0.31 %", "12 %", "150 %", "< 0.001 %"]);
        assert_eq!([0, 951_782_400, 1_798_156_800].map(day), ["1970-01-01", "2000-02-29", "2026-12-25"]);
    }
}
