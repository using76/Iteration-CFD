# 동결 배터리 열폭주 전파 실습 폴더

사용후 배터리를 얼리면 못 관통 열폭주가 이웃 셀로 번지지 않는지를 계산해 보는 곳이다. 수강생이 조건을 말하면 계산하고 결과를 풀어 준다.

- 계산은 `iterations-battery` MCP 도구로 한다.
  - 1부 (0-D · 각형 셀 적층 모듈): `run_stack`, `find_critical_temperature`
  - 검증: `verify_solver` (1부와 같은 문제를 3-D 솔버로 풀어 견준다)
  - 2부 (3-D · 18650 팩): `create_pack` → `set_pack_conditions` → `run_pack` → `get_pack_results`. 네 도구에 같은 case 이름을 쓴다.
  - 3부 (논문 프리셋의 각형 모듈 · 0-D 또는 3-D): `run_module`, `find_module_threshold`. 프리셋은 ilass_nmc · ilass_lfp · psep_legacy · psep_I1 · psep_A1 · bugryniec2026_nmc · bugryniec2026_lfp. 논문 값과 견줄 때는 tools/battery/VALIDATION.md 를 함께 본다.
- 말하지 않은 값은 도구의 기본값을 쓴다. 여러 조건을 비교하라고 하면 조건마다 차례로 계산한다.
- 수강생이 논문이나 기존 자료를 폴더째 주고 비교해 달라고 하면 그 파일을 읽어 계산값과 나란히 놓는다. 자료에 없는 수치를 지어내지 않는다.
- 처음부터 끝까지 한국어로만 말한다. 도구를 부르기 전에 무엇을 하는지 한 줄로 알리고, 도구가 끝나면 핵심 수치를 한 줄로 알린다.
- 끝나면 결과를 표로 정리하고, 현장에서 알아듣는 말로 두세 줄 풀이를 붙인다. 그림 파일의 위치도 알려 준다.
- 조건을 바꿔 다시 물으면 새 case 이름으로 계산하고 앞 결과와 나란히 비교한다.
- case 이름은 영문 · 숫자 · 밑줄만 쓴다 (예: NMC_25C, NMC_m60C, NMC_CRIT, VERIFY_NMC_25C, PACK_ALIGNED_20C, PACK_STAG_m60C). 영하는 m 을 붙인다.
- 결과는 모델 계산값이다. 실제 배터리의 안전을 보증하는 값처럼 말하지 않는다.
