# 20a. 2026년 공개 소스 조사 (참고할 것)

조사일 2026-12-18 (Opus 5.5 조사 에이전트, 웹 검색으로 출시일과 라이선스를 확인). 사용자 요청: "요즘 오픈소스 많이
나왓던데 2026년 에 나온것중 참고할만한것들도 찾아서 만들어줘".

## 0. 쓰는 규칙

- **GPL/LGPL/AGPL 소스는 열지 않는다.** 그 논문의 수식만 쓴다(ADOPT-IDEA). 깨끗한 방 규칙은 그대로다.
- **MIT/BSD/Apache-2.0/CC0 코드는 읽고 참고할 수 있다**(ADOPT-CODE). 다만 이 트리의 코드는 새로 쓴다. 참고한 저장소와
  버전은 해당 파일의 머리말과 `rust/PROVENANCE.md` 행에 "informed by a review of <project> <version> (<licence>)"로
  적는다. 코드를 그대로 옮기면 그 라이선스 문구를 NOTICE에 넣어야 하므로, 옮기지 않는 것을 기본으로 한다.
- **비상업 라이선스(CC BY-NC, PolyForm Noncommercial 등)는 제품에 쓰지 않는다.**
- **라이선스가 적혀 있지 않은 자료**(SMEDIS 파일, Closure Challenge 저장소)는 내부 검증에만 쓰고 저장소에 넣지 않는다
  (`fetched`).
- 출시일·라이선스 중 조사에서 확인하지 못한 것은 표에 "확인 못 함"으로 둔다. 단위를 시작할 때 감독이 다시 확인한다.

## 1. 표

| # | 항목 | 출시 (확인) | 라이선스 | 가져올 것 | 분류 |
|---|---|---|---|---|---|
| 1 | CaNS-Fizzy (GPU OpenACC 2상 DNS, 유한차분) | v2.0.0, 2026-11-27 | MIT | PLIC + 보존 방향분할 이송, height-function 곡률, THINC/QQ, ACDI, VOF 질량유속으로 운동량·스칼라 이송, 균형 모세관 압력 분할, 접촉각. 직교격자 전용이라 알고리즘만 | ADOPT-CODE |
| 2 | Foehncraft (Rust 다면체 FV, CUDA crate) | v1.2.0 2026-11-27 → v2.2.0 2026-12-14 | MIT | v2.1 혼합 몰질량으로 면 밀도(조성 부력), Rayleigh–Plesset 2유체 공동, v1.4 VOF 증발·응축 + 에너지, 혼합평균 확산(NH3/H2), 혼합정밀 SA-AMG-CG. 3주에 9번 출시한 매우 젊은 코드 — 구조만 보고 모두 검증 | ADOPT-CODE |
| 3 | Mallard (Kokkos GPU 비정렬 고차 FV) | 0.7.0 2026-10-09 (첫 Apache) … 0.12.1 2026-12-12, 연도 추정 | Apache-2.0 (0.7.0부터, 0.1–0.6은 AGPL — 그 버전은 열지 않는다) | Vreman·Sigma SGS, 평형 ODE 벽모델(Kawai–Larsson), Griffin–Fu–Moin 벽모델, 면을 따라 걷는 교환점 탐색, 무상태라 재시작이 정확, Cantera 혼합평균 Soret, 시간 단계 전체를 CUDA graph로 | ADOPT-CODE |
| 4 | Neko (스펙트럴 요소 LES) | v1.0.2 2026-03-10 … v1.1.2 2026-09-14 | BSD-3 | 1방정식 SGS(kEqn 기준), MOST·Cai–Sagaut·Richardson 벽모델, 단정밀도 실행의 확장정밀 전역 합, Boussinesq 소스 부호 수정(우리 것도 점검) | ADOPT-CODE |
| 5 | nekRS v26.0 | 2026-01-27 | BSD-3 | FP32 솔버 모드, k-tau RANS + SST/DDES/IDDES, AmgX 대신 HYPRE, Robin 경계 | ADOPT-CODE |
| 6 | MFC (압축성 다상) | v5.3.1 → v5.8.0 2026-12-01, 연도 추정 | MIT | 6방정식 pT/pTg 상변화 이완(유계 Newton, 공동), 오일러–라그랑주 기포, α-QSS 화학 부분단계, 척도 무관 부동소수점 안정성 시험 | ADOPT-CODE |
| 7 | hypre 3.0–3.2.1 | 2025-09-26, 2026-01-23 / 08-20 / 11-02 | MIT 또는 Apache-2.0 | 실행 중 정밀도 전환, 고정밀 Krylov + 저정밀 전처리, GPU 혼합정밀, SSAMG, Chebyshev, 유연 AMG 사이클 | ADOPT-CODE |
| 8 | Ginkgo 1.10/1.11 | 2025 (추정, 확인 못 함) | BSD-3 | bfloat16/FP16, 혼합정밀 분산 행렬, pipelined CG, 2단 Schwarz | ADOPT-CODE |
| 9 | Cantera 3.2.0 | 2025-11-18 | BSD-3 계열 | NH3/공기 혼합평균 확산·점성·전도 시험 오라클 표, 혼합평균 Soret, Chung 고압 수송 | ADOPT-CODE (오라클) |
| 10 | PeleLMeX / PelePhysics | v1.1.4 2026-02-17, v1.3.1 2026-06-27, 연도 추정 | BSD-3 | 간이 혼합평균 수송, 혼합평균 수송 LES, Cantera YAML → 코드(CEPTR) | ADOPT-CODE |
| 11 | PhysicsNeMo v2.0–2.3.0 | v2.3.0 2026-11-21, 연도 추정 | Apache-2.0 | GeoTransolver, VTU/VTP 외부공력 레시피, GPU 부호거리, VOF 대리모델 레시피 | ADOPT-CODE (ML) |
| 12 | Transolver-3 | arXiv 2602.04940 (2026-02), ICML 2026 | MIT (체크포인트는 라이선스 없음) | DrivAerML 표면·체적장 학습/추론, 1.6억 셀 이상 | ADOPT-CODE (ML) |
| 13 | DrivAerML | 2026-08-17 갱신, 2026-09-12 STEP | CC BY-SA 4.0 | 484 척도해상 승용차 해석 — 외부공력 검증, 내보내기 형식의 기준 | DATA |
| 14 | SuperWing | arXiv 2512.14397 (2025-12-16) | CC BY-SA 4.0 (README 메타데이터, 파일 확인 못 함) | 천음속 날개 RANS 28,856 해 | DATA |
| 15 | Closure Challenge | arXiv 2603.28884 (2026-03-30) | 저장소에 라이선스 없음 | 주기 언덕, 덕트, hump, 날개-동체, Ahmed 후류 + SST 기준 + DNS/LES | DATA (내부 전용) |
| 16 | KAN 닫힌 꼴 SST 보정 | arXiv 2612.10832 (2026-12-07) | 논문만 | SST k 생성 곱수의 기호식(계수 11개) | ADOPT-IDEA |
| 17 | DAVOF | arXiv 2610.38863 (2026-10-28) | 논문 CC BY 4.0, 코드는 GPL 저장소 → 논문만 | 다면체에서 셀 국소 닫힌 꼴 계면 법선·위치(공동 이송된 면적 분율), 이웃·반복 없음 → GPU에 맞음 | ADOPT-IDEA |
| 18 | 비정렬 sharp-interface 상변화 VOF | arXiv 2604.14938 (2026-04-16) | 코드 미공개 | 계면 온도구배로 질량전달, 검증: 1-D Stefan, sucking interface, 3-D Scriven 기포 성장 | ADOPT-IDEA |
| 19 | GPU 혼합정밀 난류 | arXiv 2609.19828 (2026-09-17) | 논문 CC BY-NC-ND (수식만) | 모든 선형풀이 FP32 + 최소제곱 투영 초기추정으로 상대허용 1e-3, 1.7배 | ADOPT-IDEA |
| 20 | SU2 8.5.0 | 2026-04-27 | LGPL-2.1 → 문서·논문만 | DES 회색영역 확률 역산란, SST 교차확산·완화 수정, SST 거칠기 경계 | ADOPT-IDEA |
| 21 | libWallModelledLES 0.8.0 | 2026-05-04 | GPL-3.0 → 문서만 | 벽모델·표본 설계 | ADOPT-IDEA |
| 22 | SMEDIS v2.4 (Desert Tortoise NH3, FLADIS NH3, Thorney Island) + Jack Rabbit II | 옛 자료, 내려받기 가능 / JR II는 요청 | 라이선스 없음 | 무거운 가스·NH3 확산 검증 (내부 전용) | DATA (내부 전용) |
| 23 | 제외 | — | — | AB-UPT 원 저장소(비생산 라이선스), DrivAerStar·DrivAerNet++(CC BY-NC), VelaCFD(PolyForm NC), rapidmesh(0.6.0부터 AGPL), TetGen(AGPL), cfMesh·interLevelSetFoam(GPL), JAX-Fluids 2.0(GPL) | SKIP |

| 24 | **gncSolids4Foam** (사용자가 준 논문, arXiv 2612.26766, cs.CE) — 의존성 없는 CUDA 유한체적 고체역학 + 비압축 분할 FSI, 원 solids4Foam와 0 ULP 일치 | 2026-12-16 v1 | 논문: arXiv 비독점 배포 라이선스. 코드: 공개 저장소 없음(요청 시). 원본 solids4Foam은 GPL → 논문과 그 인용 논문의 수식만 | 직교이방 선형탄성, 열탄성, TL/UL 초탄성(Neo-Hookean, St Venant–Kirchhoff, Mooney–Rivlin), J2 소성(소변형 radial return, 대변형 UL 곱 분해), 접촉(penalty, Coulomb 마찰, Uzawa 증강 Lagrangian, 다각형 겹침 간극), 세 변위 성분이 한 계층을 공유하는 벡터 AMG + 다색 hybrid GS, 분할 FSI(ALE PIMPLE, DGCL, 비정합 계면 전치 일관 힘 사상, Aitken, IQN-ILS). 검증 목록: 왜곡 patch, Kirsch, 14:1 CFRP, Timoshenko 열원통, 강체 회전 객관성, Neo-Hookean 용기, Cook 막(GCI), Hill 원통, Hertz, perpendicularFlap, Turek–Hron FSI3 | ADOPT-IDEA |

확인 못 함: PyFR v3.1 라이선스, NVIDIA cuISS 문서·라이선스. 2026년에 나온 허용 라이선스의 경계층 격자기는 찾지 못했다.

참고: 검색 결과에 이 저장소의 공개 포크(`Py-CI-Park/Iteration-CFD`)가 나왔다. 저장소는 PUBLIC이다.

## 2. 이 트리에 넣을 단위 (docs/20 §4에 반영)

| 순위 | 단위 | 영역 | 참고 |
|---|---|---|---|
| 1 | T20-VOF-10: 다면체 THINC/QQ 선명화 + VOF 질량유속 운동량 이송 + 균형 모세관 분할 (옵션, 기본 꺼짐) | VOF | CaNS-Fizzy (MIT) |
| 2 | T20-VOF-11: DAVOF 닫힌 꼴 법선·위치를 PLIC 단계로 (옵션) | VOF | arXiv 2610.38863 (수식만) |
| 3 | T20-SPC-02 보강 + T20-SPC-06: 혼합평균 확산, Cantera 3.2 오라클 표(NH3/공기) | 화학종 | Foehncraft v2.1 (MIT), Cantera (BSD) |
| 4 | T20-TRB-04 확장: Vreman + Sigma + kEqn | 난류 | Mallard (Apache), Neko (BSD) |
| 5 | T20-TRB-07: 평형 ODE 벽모델 LES (면 걷기 교환점) | 난류 | Mallard PR #307 (Apache), Kawai–Larsson 2012 |
| 6 | T20-SOL-01: f64 Krylov 안의 f32 AMG 전처리, single 빌드 확장정밀 전역 합 | 솔버·f32 | hypre 3.0 (MIT/Apache), Neko 1.1 (BSD) |
| 7 | T20-SOL-02: 이전 단계 최소제곱 투영 초기추정 (옵션) | 솔버 | arXiv 2609.19828 (수식만) |
| 8 | T20-VOF-05/06 보강: 공동(Schnerr–Sauer/Rayleigh–Plesset), Lee 증발·응축 + Stefan·sucking interface·Scriven 검증 | VOF | Foehncraft, MFC (MIT), arXiv 2604.14938 |
| 9 | T20-SPC-04 보강: Thorney Island·Desert Tortoise·FLADIS (SMEDIS, 내부 전용) | 화학종 | SMEDIS v2.4 |
| 10 | T20-ML-01: DrivAerML 형식 내보내기(VTU/VTP/힘 CSV/셀 면적) | ML | DrivAerML (CC BY-SA), PhysicsNeMo (Apache), Transolver-3 (MIT) |
| 11 | T20-TRB-08: KAN SST 생성 보정 (옵션, 기본 꺼짐), Closure Challenge 내부 검증 | 난류 | arXiv 2612.10832 (수식만) |
