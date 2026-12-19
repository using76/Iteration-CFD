# 20. 난류 · VOF · 화학종 수송 트랜치 (tranche 20)

## 1. 사용자 요청 (원문, 2026-12-18)

> 모두 구현하고 난류쪽 vof 쪽 스피시즈트렌스포트쪽은 어떻게되어가 이거확인해서 이 거 3개부터 구현한다음 다음 업무들을
> 진행해, 그리고 사용자 결정이 필요한 부분은 추천안해도 가자

해석: 세 영역(난류, VOF, 화학종 수송)의 현황을 확인하고 이 세 영역부터 구현한다. 그다음 남은 업무(docs/19 V&V의 나머지,
docs/18의 33단위, docs/17-review-later의 백로그)를 이어간다. 사용자 결정이 필요한 항목은 추천안대로 정하고 진행한다.

## 2. 현황 (2026-12-18, `de2fe5f` + 커밋 전 VER-02 기준 조사)

### 2.1 난류
- 있음(모두 f64/single 빌드): kEpsilon, LaunderSharmaKE, realizableKE, RNGkEpsilon, kOmega(1988), kOmegaSST,
  kOmegaSSTLM, kOmegaSSTGamma, SpalartAllmaras(noft2/neg/ft2), DES97/DDES/IDDES(SA·SST), LES Smagorinsky·WALE·Deardorff,
  벽함수 카탈로그 대부분. 선택은 `models/registry.rs` (`select_turbulence_model`, `build_coupled`).
- 연결 틈:
  - `ofgpu-plume`, `ofgpu-datacentre`는 `KEpsilon::new`를 직접 불러 선택기를 거치지 않는다. 다른 모델 이름의 케이스가 조용히
    k-ε로 돌 수 있다.
  - `ofgpu-vof`는 `momentumTransport`를 읽지 않는다. 난류 VOF 케이스가 조용히 층류로 돈다.
  - 결합 드라이버(lowmach, buoyant)는 nuTilda, gamma, ReThetat 초기장을 넣지 못한다(B21). 비압축 전체 유동 SA 드라이버가 없다.
  - 정상(steady) 순수 LES가 거부되지 않는다(`select_les`).
  - JSONC `coeffs`는 kEpsilon만 받는다.
  - `faces_where`가 패치 종류를 보지 않아 cyclic 패치에 벽함수 이름이 붙는다(A39, A96).
- 없음: kEqn LES, Vreman, kOmegaSSTSAS, kOmega2006(호스트 1-D 오라클만, C10), buoyantKEpsilon 이름.

### 2.2 VOF
- 있음: `ofgpu-vof` (OpenFOAM 케이스만), 2상 비압축 등온 층류 PISO + p_rgh, 대수적 압축 + Zalesak FCT + 부분 순환,
  CSF 표면장력, 접촉각(정적·동적), VOF 경계조건 계열, 적응 Δt, 재시작, `-forceSplitDouble`.
- 게이트: 섹션 11(16행, f64 16/16, single 13/16 — A24 정지 액적 NaN), 섹션 63 Martin & Moyce(9/9 양 빌드).
- 없음: VOF 검증(VER-15), 난류, 에너지 방정식(Marangoni `dSigmaDT` 경로 포함), 상변화(공동·열), p_rgh GAMG, PIMPLE 바깥 반복,
  backward, JSONC 경로, 압축성·3상, 접촉각 Gate 2-4.
- 설정 정직성 틈: `solvers/alpha.*`(`nAlphaCorr`, `nAlphaSubCycles`, `MULESCorr`)와 `div(phi,alpha)`를 읽지도 거부하지도
  않는다. prgh 계열의 `rho_f`가 매 단계 갱신되지 않는다(C12).

### 2.3 화학종 수송
- 있음: `species.rs` (N−1 수송 + 불활성 종, [0,1] 클립, 밀도 가중, Sc_t, 반응 소스, 종 경계조건 2종, 혼합 몰질량 밀도),
  `ofgpu-lowmach`의 반응 경로(JSONC `species` + `chemistry`), NASA-7/thermo12 열역학.
- 없음:
  - **비반응 경로가 없다.** `species` 블록은 `chemistry` 없이 거부된다(io/case_chem.rs). NH3 누출 같은 가스 확산을 돌릴
    드라이버가 없다.
  - **조성이 부력에 들어가지 않는다.** 체적력은 T만으로 `g(T_ref/T − 1)`이다. 무거운 가스가 깔리지 않는다.
  - 종의 정상 계산, 재시작, 체적 소스, 초기 영역, 시간 변화 입구, D[m²/s] 입력, 확산 검증 게이트.
- 공통 버그(VER-02에서 발견): `ScalarTransport` 경로가 `Ddt` 단계 카운터를 넘기지 않고 f00을 돌리지 않는다. 그래서
  backward가 Euler로 돈다. `RasCore` 조립은 `apply_theta`를 쓰지 않아 Crank-Nicolson도 Euler 계수로 돈다. buoyant, plume,
  datacentre의 스칼라와 화학종, 그리고 비정상 난류 방정식이 모두 영향을 받는다.

## 3. 추천안대로 정한 것 (사용자 2026-12-18 "추천안대로 가자")

| # | 항목 | 정한 것 |
|---|---|---|
| 1 | ScalarTransport/RasCore의 backward·CN이 Euler로 도는 것 | 버그로 보고 바로 고친다(스킴이 이름과 다르게 도는 것). backward·CN을 쓰던 비정상 스칼라·난류 결과가 바뀐다 |
| 2 | A39/A96 cyclic 패치의 벽함수 이름(docs/18 §8-6) | 고친다. `faces_where`가 패치 종류를 본다 |
| 3 | C10 kOmega2006 | 장치(device) 모델로 만든다 |
| 4 | A137 MMS 관측 차수 추정기 | MMS는 극한이 0으로 알려져 있으므로 `log2(E_h/E_{h/2})`를 게이트 값으로 쓴다(Roache 2002). 대역은 그대로 |
| 5 | A138 스칼라 relax의 대각 우세 Picard | 옵션으로 만든다. `relax` 기본은 그대로이고, α=1에서 대각 우세 강제를 끄는 선택을 추가한다(기본 꺼짐) |
| 6 | 조성 부력 | 새 비반응 경로는 기본 켜짐. 기존 반응 경로는 결과 보존을 위해 기본 꺼짐, 키로 켠다 |
| 7 | 그 밖에 수치 변경이 필요한 결정 | 기본값을 그대로 두고 켜고 끄는 옵션(한 줄 도움말)으로 만든다 |

docs/18 §8의 나머지 USER 항목은 이 트랜치 뒤 tranche 18을 이어갈 때 같은 원칙(추천안, 수치 변경은 옵션)으로 정한다.

## 4. 단위

코더: Opus 5.5 effort medium (사용자 2026-12-18 "오푸스 5.5 미디움으로 코딩"; GLM은 잔액 소진 429/1113, 첫 단위 TS-01만
Sonnet 5.5로 시작해 그대로 끝냄). Opus 5.5가 계약 브리프를 쓰고 리뷰하고 커밋한다.
단위는 한 번에 하나, 이 폴더의 `feat/t20`에서. 각 단위는 표적 테스트 + REDUCED 게이트 10분 이내, 미달은 MISSED로 기록하고
진행한다. single 빌드도 컴파일과 표적 테스트를 한다.

### W1 — 공통 정확성과 설정 정직성
| id | 끝나면 참인 것 | 닫는 것 |
|---|---|---|
| T20-TS-01 | `ScalarTransport`가 단계마다 시간 단계(카운터, f00)를 넘겨 backward가 BDF2로 돈다. `RasCore` 조립이 CN의 θ 가중을 쓴다. VER-02의 backward·CN 행이 정식 차수 대역에 든다 | VER-02 발견, 비정상 스칼라·난류 정확도 |
| T20-TS-02 | 비압축 운동량(U)의 CN이 θ 가중을 쓴다(지금은 조용히 Euler). 난류 모델의 첫 단계가 SPEC-LIT 105.16의 Euler 행이다(지금은 같은 두 수준의 BDF2). lowmach_chem의 바깥 수준 회전을 정리해 backward를 열 준비 | TS-01 리뷰 발견 |
| T20-TRB-01 | plume·datacentre가 선택기를 거치거나 다른 모델을 이름으로 거부한다. 정상 순수 LES 거부. `faces_where`가 패치 종류를 본다 | A39, A96, 조사 §2.1 |
| T20-VOF-01 | `ofgpu-vof`가 `momentumTransport`를 읽어 층류가 아니면 이름으로 거부한다. `solvers/alpha.*`와 `div(phi,alpha)`를 읽거나 이름으로 거부한다. prgh 계열 `rho_f`를 매 단계 갱신한다. 낡은 주석 정리 | C12, 조사 §2.2 |

### W2 — 화학종 수송 (NH3 · 무거운 가스 확산)
| id | 끝나면 참인 것 |
|---|---|
| T20-SPC-01 | `ofgpu-lowmach`가 `chemistry` 없는 `species` 블록(비반응 혼합)을 돈다. 종마다 몰질량 W, 확산계수 D[m²/s] 또는 Sc, Sc_t. 반응기는 돌지 않는다. 혼합 밀도는 W로 |
| T20-SPC-02 | 체적력과 난류 부력 생성항이 혼합 밀도(가상 온도 T·W_ref/W_mix)를 쓴다. 비반응 경로 기본 켜짐, 반응 경로는 키로 |
| T20-SPC-03 | 종 체적 소스(kg/s, 영역), 종 초기 영역, Function1 시간 변화 입구, 종 정상 계산과 재시작 |
| T20-SPC-04 | 게이트: 1-D 이성분 확산 erf 해(드라이버 끝까지), 잠금 교환(lock-exchange) 선단 Froude 수 0.5 (Shin, Dalziel & Linden 2004) |
| T20-SPC-05 | GUIDEBOOK의 NH3 부지 안내와 "종은 케이스 형식이 없다" 문장을 새 경로에 맞춘다. **T20-SPC-03에 합침 (2026-12-19)**: GUIDEBOOK 문장은 SPC-01(`4d67c69`)·SPC-02(`d27759d`)가 이미 고쳤고, 남은 README 쌍의 화학종 문장과 NH3 부지 안내의 소스·영역·시간 변화 입구·정상·재시작은 SPC-03 `aa8c63e`가 고쳤다(docs/17 A157 화학종 절반 해결 `4408c14`) |

### W3 — VOF
| id | 끝나면 참인 것 |
|---|---|
| T20-VOF-02 | VER-15 검증(하네스 수준): Zalesak 형상오차 차수, Rider-Kothe 역전 와류, 감쇠 모세관파(Prosperetti 1981), 정지 액적 격자 수렴 |
| T20-VOF-03 | VOF RAS 난류(kEpsilon, realizableKE, kOmegaSST): 혼합 μ_eff = μ_mix + ρ_mix ν_t. alpha≡1에서 단상 PISO 결과와 일치 |
| T20-VOF-04 | 2상 에너지 방정식(혼합 ρc_p, k)과 Marangoni `dSigmaDT` 케이스 경로 |
| T20-VOF-05 | 공동(cavitation) 상변화: Schnerr-Sauer, Kunz, Merkle (alpha 소스 + p_rgh 발산 소스) |
| T20-VOF-06 | 열 상변화 Lee 모델, 1-D Stefan 문제 게이트 |
| T20-VOF-07 | p_rgh에 GAMG |
| T20-VOF-08 | PIMPLE 바깥 반복(`nOuterCorrectors > 1`)과 backward |
| T20-VOF-09 | JSONC VOF 경로(case-1.json) |

### W4 — 난류
| id | 끝나면 참인 것 |
|---|---|
| T20-TRB-02 | 결합 드라이버가 nuTilda, gamma, ReThetat 초기장을 받는다(JSONC `initial`). 비압축 전체 유동 SA, 천이 케이스 배포(B21) |
| T20-TRB-03 | kOmega2006 장치 모델 (Wilcox 2006), 1-D 오라클 대비 |
| T20-TRB-04 | LES kEqn(1방정식 SGS)과 Vreman |
| T20-TRB-05 | kOmegaSSTSAS |
| T20-TRB-06 | buoyantKEpsilon 이름, JSONC `coeffs`를 모든 RAS 모델에 |

### W5 — 2026 공개 소스 반영 (사용자 2026-12-18, 조사 docs/20a)
각 영역 웨이브 안에서 해당 단위 뒤에 이어서 한다. 참고한 허용 라이선스 코드는 PROVENANCE에 "informed by a review of"로 적고,
코드는 새로 쓴다. GPL 계열은 논문 수식만.

| id | 끝나면 참인 것 | 참고 |
|---|---|---|
| T20-VOF-10 | 다면체 THINC/QQ 선명화, VOF 질량유속 운동량 이송, 균형 모세관 분할 (옵션, 기본 꺼짐). VER-15로 개선량 기록 | CaNS-Fizzy 2.0 (MIT) |
| T20-VOF-11 | DAVOF 닫힌 꼴 계면 법선·위치를 PLIC 단계로 (옵션) | arXiv 2610.38863 (수식만) |
| T20-SPC-06 | 혼합평균 확산(Hirschfelder–Curtiss + 질량 보정 유속), Cantera 3.2로 만든 NH3/공기 오라클 표 대비 | Foehncraft v2.1 (MIT), Cantera (BSD) |
| T20-TRB-07 | 평형 ODE 벽모델 LES(Kawai–Larsson 2012), 면 걷기 교환점, 재시작 정확 | Mallard (Apache, 0.7.0 이상만) |
| T20-SOL-01 | f64 Krylov 안의 f32 AMG 전처리, single 빌드 확장정밀 전역 합 | hypre 3.0 (MIT/Apache), Neko 1.1 (BSD) |
| T20-SOL-02 | 이전 단계 최소제곱 투영 초기추정 (옵션) | arXiv 2609.19828 (수식만) |
| T20-ML-01 | DrivAerML 형식 내보내기(VTU/VTP, 힘 CSV, 셀 면적) — PhysicsNeMo·Transolver-3가 바로 학습 | DrivAerML (CC BY-SA), PhysicsNeMo (Apache) |
| T20-TRB-08 | KAN SST 생성 보정 (옵션, 기본 꺼짐) | arXiv 2612.10832 (수식만) |

기존 단위 보강: TRB-04는 Vreman·Sigma·kEqn(Mallard·Neko 참고), VOF-05/06은 Foehncraft·MFC 참고와 Stefan·sucking
interface·Scriven 검증(arXiv 2604.14938), SPC-04는 SMEDIS v2.4의 Thorney Island·Desert Tortoise·FLADIS(라이선스 없음 →
내부 전용, 저장소에 넣지 않음).

### W6 — 고체역학과 FSI (사용자가 준 논문 arXiv 2612.26766, docs/20a #24)
트리에는 선형 열탄성 고체(분리·블록 결합 풀이)와 Turek–Hron CFD1–3이 있고, 초탄성·소성·접촉·FSI 결합은 `NotBuilt`로
거부된다. 원 solids4Foam은 GPL이므로 이 논문과 그 인용 논문(Jasak–Weller 2000, Cardiff 외 solid FV 논문, Turek–Hron 2006,
Degroote IQN-ILS 2009, Küttler–Wall Aitken 2008, Simo–Hughes radial return 등)의 수식만 쓴다. 10분 규칙에 맞춰 REDUCED 격자로
게이트를 둔다. 세 영역(W1–W5) 뒤에 한다.

| id | 끝나면 참인 것 | 게이트 |
|---|---|---|
| T20-SLD-01 | 직교이방 선형탄성, 왜곡 patch 시험 | 일정 응력 patch, 14:1 직교이방 patch, Kirsch 평판, Timoshenko 열원통 |
| T20-SLD-02 | 초탄성 TL/UL: Neo-Hookean, St Venant–Kirchhoff, Mooney–Rivlin | 강체 회전 객관성, Neo-Hookean 두꺼운 용기, Cook 막 GCI |
| T20-SLD-03 | J2 소성: 소변형 radial return + 구간선형 경화, 대변형 UL 곱 분해 | Hill(1950) 원통, 주기 하중에서 det(b̄_E)=1 |
| T20-SLD-04 | 접촉: penalty, Coulomb 마찰, Uzawa 증강 Lagrangian, 다각형 겹침 간극 | 2-D Hertz |
| T20-SLD-05 | 변위 세 성분이 집합 계층 하나를 공유하는 벡터 AMG, 다색 hybrid GS ("fast" 모드) | 반복 수·시간을 PCG+DIC와 비교, 결과 일치 |
| T20-FSI-01 | 분할 FSI: ALE 비정상 유체(기존 ale_flow), 비정합 계면 전치 일관 힘 사상, 고정·Aitken·IQN-ILS 완화 | perpendicularFlap 힘 균형, Turek–Hron CSM1–3 / FSI3 (FSI3는 진동 기준 대비, 논문은 정상 처짐으로 실패 — 우리 목표는 진동 재현) |

## 4.1 단위 진행 방식과 규칙

- 단위마다: Opus 감독이 트리를 읽고 계약 브리프를 쓴다(목적, 맡은 파일, 시그니처, 거부 문구, 기대값이 적힌 픽스처, Verify
  블록 — 함수 본문은 쓰지 않는다) → 코더(Opus 5.5 medium)가 구현하고 Verify를 돈다 → Opus 감독이 diff를 리뷰하고 고칠 것을 실패 증상으로
  돌려준다(최대 3회) → Opus 감독이 커밋한다.
- docs/18 §4.1–§5(트리, review-later 표기, V-RUST/V-GUI/V-PY, 규칙)를 그대로 따른다. 바뀐 것: 브랜치 `feat/t20`, 단위 id
  `T20-*`, 새 review-later 행은 **A141, B56, C96**부터(오케스트레이터가 쓴다), 코더는 Opus 5.5 medium.
- 깨끗한 방(clean room): 수식은 공개 문헌에서만, SPEC-LIT에 인용하고 새 파일에는 하우스 머리말과 PROVENANCE 행을 단다.
  OpenFOAM이나 다른 GPL/LGPL 소스는 열지 않는다.
- dc.seed 앵커: re-anchor 도구(T18-TOOL-01)가 아직 없다. Rust 단위가 앵커 줄을 옮겨 gui shared `dc.seed` 테스트가 앵커
  불일치로만 실패하면 기록만 하고 넘어간다. T18-TOOL-01이 한 번에 다시 맞춘다.

## 5. 그다음

1. docs/19 V&V 나머지: VER-03..17, VAL-R0 + TMR 다섯 게이트, 포털.
2. tranche 18의 33단위 (docs/18 §7 웨이브 순서), §8 USER 항목은 §3 원칙으로.
3. docs/17-review-later 백로그.

푸시는 사용자가 한다. 각 웨이브 끝에 푸시할 SHA를 알린다.
