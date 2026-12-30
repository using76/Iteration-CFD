# ofgpu-cpu: 같은 커널을 프로세서에서

`ofgpu-ultrafast`의 계산을 NVIDIA 그래픽카드 없이 프로세서 코어에서 돌리는 엔진입니다.
식은 다시 쓰지 않았습니다. `ultrafast-mode/cuda`의 커널 소스를 C++ 컴파일러로 한 번 더 컴파일합니다.

## 빌드와 실행

Visual Studio C++ 빌드 도구(nvcc가 이미 쓰는 `cl.exe`)와 Rust가 필요합니다. x86-64 전용입니다.
이 엔진의 빌드에 CUDA 툴킷은 필요 없습니다. `ofgpu-ultrafast`의 빌드에는 여전히 필요합니다.

```
cd cpu
cargo build --release
../ultrafast-mode/target/release/ofgpu-ultrafast ../cases/sloshingTank.jsonc -device cpu
```

| 옵션, 환경 변수 | 뜻 |
|---|---|
| `-device gpu\|cpu` | 그래픽카드(기본) 또는 프로세서. 실행, `verify`, `map`에 씁니다. `fluid`는 어느 장치도 쓰지 않습니다 |
| `-threads N` | 스레드 수. 기본은 물리 코어 수(두 종류의 코어가 있으면 빠른 쪽) |
| `OFGPU_CPU_LEVEL=base\|avx2` | 명령어 수준을 낮춤. 기본은 이 프로세서가 할 수 있는 가장 높은 것(SSE2, AVX2, AVX-512) |
| `OFGPU_CPU_ENGINE` | 엔진 파일의 경로 |
| `OFGPU_CPU_PROFILE=1` | 끝날 때 커널마다 걸린 시간을 stderr에 적음 |
| `OFGPU_DEVICE=cpu`, `OFGPU_CPU_THREADS` | 시험용. 명령 줄에 적은 것이 먼저입니다 |

프로그램은 엔진을 자기 옆의 `cpu/nvcuda.dll`에서, 그다음 소스 폴더의 `cpu/target/release/`에서 찾습니다.
배포할 때는 프로그램 옆에 `cpu` 폴더를 만들어 그 안에 넣습니다. **프로그램과 같은 폴더에 두면 안 됩니다.** 그러면 시스템이 진짜 드라이버 대신 이것을 엽니다.

## 어떻게 맞물리는가

- 엔진은 CUDA 드라이버와 같은 이름의 함수를 가진 라이브러리입니다. 프로그램이 전체 경로로 먼저 열어 두면,
  `cudarc`가 `nvcuda`를 찾을 때 이미 열린 이것을 받습니다. 그래서 `solver.rs`는 하나입니다.
- `-device cpu`가 없으면 엔진을 열지 않고, 있으면 드라이버를 열지 않습니다. 한쪽이 안 된다고 다른 쪽으로 바꾸지도 않습니다.
- 프로그램과 엔진은 커널 소스의 표식(해시)을 서로 맞춰 봅니다. 다르면 엔진을 다시 빌드하라고 말합니다.
- `shim/`이 CUDA C++의 낱말을 프로세서의 것으로 바꿉니다. 한 블록의 스레드는 "레인"으로, 끝에서부터 하나씩 돕니다.
  합은 0번 레인이 마지막에 그래픽카드와 같은 순서로 더합니다(`shim/lanes.h`).
- 스레드는 저마다 같은 블록을 맡고, 먼저 끝나면 남의 것을 나눕니다. 한 캐시(L3)에 드는 수라면 그 캐시의 코어를 부탁하되 고정하지는 않습니다.

## 답이 같은가

- 스레드 수와 명령어 수준이 달라도 결과는 바이트까지 같습니다.
- 그래픽카드와는 라이브러리 함수(`sinf`, `asinf`, `cbrtf`, `expf`, `sincos` 등)의 마지막 자리만 다릅니다. NVIDIA의 것은 가장 가까운 수에서 한두 자리 벗어나고,
  여기 것(`shim/own_math.h`)은 f32에서 거의 언제나 가장 가까운 수입니다. 출렁임은 작은 차이를 키우므로 긴 계산의 셀 값은 달라집니다.
- 두 쪽에 같은 함수를 주면 모든 필드와 이력이 비트까지 같습니다. 이 비교는 다음과 같이 합니다.
  이렇게 빌드한 프로그램은 이름에 `for tests`가 붙고, 결과를 내는 데 쓰지 않습니다.

```
cd ultrafast-mode
OFGPU_SAME_MATH=1 CARGO_TARGET_DIR=<다른 폴더> cargo test --test engine
```

## 아직 없는 것

`rust/`의 프로그램(`ofgpu-vof` 등)은 아직 이 엔진으로 돌지 않습니다. 리눅스용 코드는 있으나 돌려 보지 않았습니다.
