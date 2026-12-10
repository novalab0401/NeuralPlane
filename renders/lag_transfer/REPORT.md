# LAG(JSBSim) F-16의 GPU 포팅과 Sim-to-Sim 정합성 검증: 연구기록

- 기간: 2026-12-07 (`dev_bvr` 브랜치, 미커밋 상태에서 작성)
- 범위: NeuralPlane BVR 환경(`envs/bvr_env.py`)의 비행 모델을 LAG의 JSBSim F-16과 같은 동역학으로 맞추는 작업 전 과정
- 표기 원칙
  - 모든 수치는 이 저장소의 결과 파일이나 실행 로그에서 확인한 값이다. 출처를 각 항목에 적었다.
  - 결과 파일이 이후 실행으로 덮어써져 당시 세션 기록으로만 남은 값은 **(세션 기록)**, 확인되지 않은 값은 **(로그 확인 필요)**로 표시했다.

---

## 1. 연구 목적 및 배경

### 1.1 목적
학습은 NeuralPlane에서 GPU로 빠르게 하고, 학습한 정책은 LAG(JSBSim 기반)에서 **같은 비행·교전 양상**을 보여야 한다.

| | NeuralPlane | LAG (JSBSim) |
|---|---|---|
| 계산 방식 | PyTorch, 수천 대를 한 번에 배치 계산(GPU) | C++ FDM 1대씩, CPU |
| 측정 속도 (기체-결정/s, 결정 1회 = 비행 1 s) | `lag_f16` 8,116 (8,000대) | 약 36 |
| 출처 | 세션 측정. 4,000교전 = 8,000대, 결정 1회에 0.99 s | 세션 측정. BVREnv에 `aircraft_model: jsbsim` |

JSBSim만으로는 PPO에 필요한 샘플 수(예: `bvr_dodge` 3e7 env step)를 현실적인 시간 안에 모을 수 없다. 그래서 학습은 GPU 시뮬레이터에서 해야 한다.

문제는 **두 시뮬레이터의 동역학 차이가 그대로 전이 오차가 된다**는 점이다. 정책은 학습한 기체의 성능을 기준으로 전술을 배운다. 선회율, 에너지 유지, 롤 응답, 받음각 한계에서의 g가 다르면 LAG에서는 다른 교전이 된다.

### 1.2 초기 접근과 그 구조적 한계
처음에는 NeuralPlane의 기존 F-16(`nlplant`, UMN/NASA nlplant 공력 데이터)을 **보정 테이블과 제어기 정렬로 LAG에 맞추는** 방식을 택했다(2장).

이 방식에는 구조적 한계가 있다.
- **모델 자체가 다르다.** `nlplant`와 LAG의 `f16.xml`은 같은 기체(질량 20,630 vs 20,493 lb, 관성·날개 형상 동일, 트림 AoA 0.2° 이내)를 서로 다른 공력 데이터와 구조로 표현한다. 세션 측정(20,000 ft / 700 ft/s) 기준으로 항력이 `nlplant` 약 1,200 lb, LAG 기어업 약 2,800 lb, 기어다운 약 5,300 lb였다. 추력도 `nlplant`는 고도와 무관하게 19,000 lb, LAG는 10,000 ft 21.7k lb에서 36,000 ft 11.8k lb로 떨어진다.
- **보정은 데이터가 있는 영역만 맞춘다.** 공력 보정(dCx, dCz)은 AoA × Mach 격자에서 정상상태에 가까운 표본으로 맞춘 것이다. 받음각 한계, 급격한 명령 변화, 롤과 피치가 결합된 기동 같은 과도 응답은 FCS 구조(액추에이터 속도, PID, 스케줄)에 따라 달라지는데, 테이블로는 이를 옮길 수 없다.
- **결과**: 보정과 정렬을 모두 적용해도 랜덤 파일럿 교전 40전의 결과 일치율이 70%에 머물렀다(세션 기록, 2.7절). 사용자는 이를 "너무 다르다"고 판단했다.

그래서 **LAG가 쓰는 JSBSim F-16 자체를 PyTorch로 직접 포팅**(`envs/models/lag_f16.py`)하는 쪽으로 전환했다. 같은 XML과 같은 계산 순서를 쓰면 차이는 부동소수점 수준으로 줄고, 남는 것은 카오스뿐이라는 것이 설계 가설이다. 5장에서 이 가설을 검증했다.

---

## 2. 초기 매칭과 시행착오 (`lag_f16.py` 이전)

### 2.1 LAG 측 수정: 랜딩기어
- **현상**: LAG의 F-16이 같은 추력에서 NeuralPlane보다 크게 감속했다.
- **원인**
  - JSBSim의 `f16`은 기어를 내린 상태로 시작하는데, LAG의 `AircraftSimulator.reload`에는 기어를 올리는 코드가 없었다.
  - 기어 항력 CD 0.027은 깨끗한 형상의 CD0 전체와 맞먹는다.
  - 기어 명령은 LEF와 속도브레이크 스케줄의 입력(`gear/gear-cmd-norm`)이기도 하다.
- **해결**
  - 사용자 결정("당연히 랜딩기어는 올려야")에 따라 LAG 자체를 고쳤다. `LAG/envs/JSBSim/core/simulatior.py`에서 `propulsion.get_steady_state()` 다음에 4줄을 추가했다(미커밋).
    ```python
    self.set_property_value(Catalog.gear_gear_cmd_norm, 0.0)
    self.set_property_value(Catalog.gear_gear_pos_norm, 0.0)
    ```
  - NeuralPlane 쪽은 `gear_down: false`를 기본값으로 했고, 공력 보정도 기어업 기준(`aero_gear_up.json`)으로 다시 맞췄다.
- **근거**: 이 항목만은 "LAG를 그대로 재현"하지 않고 LAG를 바꿨다. 기어다운 BVR 교전은 비현실적이고, 수정이 LAG와 NeuralPlane 양쪽에 똑같이 적용되므로 정합성을 해치지 않는다.

### 2.2 명령 경로(브리지) 정렬 — `envs/models/jsbsim_f16_model.py`의 `bridge_commands`
NeuralPlane의 제어기는 조종면 각도(deg)와 추력(lb)을 출력한다. LAG의 F-16은 정규화된 명령 프로퍼티를 받는다. 이 둘을 잇는 브리지를 만들었다.

| 항목 | 문제 | 원인 | 해결 |
|---|---|---|---|
| FBW 우회 | `fcs/*-cmd-norm`이 내장 FBW(피치 g 명령, 롤레이트 명령)를 거친다 | f16.xml 비행제어 구조 | `fcs/fbw-override = 1` |
| 에일러론 부호 | 롤 방향이 반대 | JSBSim은 + = 오른쪽 롤 | 부호 반전 |
| 에일러론 Mach 스케일 | 고속에서 롤이 느리다 | `fcs/aileron-speed-compensated`가 Mach 0→1에서 1.0→0.15로 줄인다(f16.xml 443행 부근) | 브리지에서 `1 − 0.85·Mach`(하한 0.15)로 나눠 보상 |
| 러더 | 명령 [-1, 1]을 줘도 러더가 0.083만 움직이고, 75° 뱅크 선회에서 옆미끄럼 2.1°가 생긴다 | 요 댐퍼 PID(`fcs/yaw-load-pid`)와 러더 액추에이터(`fcs/rudder-position`)가 같은 `fcs/rudder-pos-norm`에 쓴다(736, 761행). 그래서 액추에이터가 매 스텝 댐퍼 출력에서 다시 출발한다 | 원하는 러더 위치가 나오는 명령을 역산하는 `_rudder_command` 추가(범위 밖 명령 허용). 옆미끄럼이 2.1°에서 0.25°로 줄었다 |
| 스로틀 | LAG의 레버 상한 0.9의 의미 | 스로틀 채널이 레버를 2배로 쓰고, 레버 0.5 이상은 애프터버너 | 추력 비율 × 0.9. 0.9 = 애프터버너 80%(처음에 "밀리터리 출력"이라고 쓴 것을 정정) |

러더 액추에이터 스텝 크기는 처음에 2/0.4/60으로 두었다가, 4장 1번 quirk를 발견한 뒤 **2/0.4/120**으로 고쳤다.

### 2.3 엔진 — `envs/models/F16/F100_engine.py` (`engine_model: f100`)
- **문제**: `nlplant`의 엔진에는 고도에 따른 추력 감소가 없다.
- **해결**: LAG 엔진 파일의 F100 테이블(idle, mil, aug)과 FGTurbine의 로직(dry는 N2², aug는 선형)을 옮겼다. 연료 소모에 따라 무게가 줄고, 시작 무게는 LAG와 같게 했다.
- **검증** (`engine_check.txt`)
  - 고도 6개 × 레버 11단계의 정상 추력에서 **최대 차이 0 lb**.
  - 과도 응답(20,000 ft, M0.6)은 레버 0→0.5에서 2 s 후 1,549 vs 1,393 lb, 0.25→0.45에서 1 s 후 6,924 vs 7,219 lb로 차이가 남았다. 스풀 법칙을 맞춤(fit)으로 근사했기 때문이다.

### 2.4 공력 보정 — `fit_aero.py` (`aero_correction`)
같은 무작위 명령으로 두 기체를 날리고, AoA × Mach 빈마다 dCx, dCz를 반복해서 맞췄다. 기어업 기준, 양쪽 240대 × 150 s (`fit_aero_gear_up.txt`):

| pass | Cx RMS 잔차 | Cz RMS 잔차 |
|---|---|---|
| 0 (보정 없음) | 0.0132 | 0.0519 |
| 1 | 0.0016 | 0.0072 |
| 3 | 0.0003 | 0.0016 |

**한계**
- 보정은 표본이 있는 빈(138개)에서만 의미가 있다.
- AoA 22–26° 빈에서는 dCx가 -0.05 ~ -0.09로 커졌다. 모델 구조 차이가 큰 영역이라는 뜻이다.

### 2.5 LEF 스케줄 (`lef_schedule: lag`)
- **문제**: `nlplant`는 LEF를 0°로 고정한다.
- **해결**: LAG의 switch 스케줄을 따랐다. AoA 15° 초과에서 25°, 5° 초과에서 15°, 이동 속도 16.7°/s. 그다음 공력 보정을 다시 맞췄다(잔차 Cx 0.0003 / Cz 0.0016). LEF를 고정했던 이전 맞춤은 `aero_gear_up_lef_fixed.json`으로 보존했다.

### 2.6 제어기 — `envs/models/F16/F16_fcs.py` (`F16FlightControl`)
사용자 요청("BVR Gym과 같이 혹은 JSBSim과 같이")에 따라, 정책은 고수준 명령(방위, 상승각, 속도, 발사)만 내고 고전 제어기가 조종면을 움직이는 구조로 바꿨다. 기본 파라미터는 다음과 같다.
- g 루프: PI + 피치레이트 감쇠(`kp_n 4, ki_n 8, kq 0.8`), g 명령 모델 `n_tau 0.25 s`. 24개 설정을 스윕해 양쪽 g 스텝 응답이 가장 비슷한 값을 골랐다.
- 롤 루프:
  - 롤레이트 명령 상한은 LAG 측정 테이블의 0.85배다(`roll_limit.json`, `roll_margin 0.85`). LAG의 최대 롤레이트는 18–166°/s로 Mach에 따라 크게 줄어든다.
  - 명령 모델은 `p_tau 0.35 s`다. 1 s 후 뱅크가 0–5° 이내로 맞았다(세션 기록).
- AoA 제한 20°.
- 뱅크 상한: AoA 16°에서 낼 수 있는 g로 뱅크를 제한한다(`alpha_turn_deg 16`).
  - **문제**: 25–32k ft에서 최대 뱅크로 지속 선회하면 에너지 한계에 걸린다. 진입이 조금만 달라도 한쪽은 AoA 20°의 고항력 상태로 빠졌다.
  - **확인**: 각 시뮬레이터를 ±1 ft/s 차이로 따로 돌리면 같은 결과가 나왔다. 즉 카오스가 아니라 모델 차이였다.
  - **결과**: 이 제한 후 hard 기동의 최종 위치 차이가 최대 6.5 km에서 0.5–0.7 km로 줄었다(세션 기록).
- 목표가 정후방(±10°)일 때 선회 방향 결정: 계속 선회 중이면 유지, 뱅크가 15°를 넘으면 그 방향, 아니면 오른쪽. 원래는 정확히 180° 명령에서 미세한 차이로 선회 방향이 갈렸다.

### 2.7 결과와 드러난 한계
**단일 비행 비교** (`compare_flight*.txt`, NeuralPlane = 보정 적용 `nlplant`)

| 스크립트 | 평균 고도 차이 | 끝 위치 차이 |
|---|---|---|
| normal (100 s) | 18–25 ft | 0.07–0.25 km |
| hard (120 s) | 214–402 ft | 0.25 / 0.38 / **7.84 km** (800 ft/s, 32k ft) |
| random (120 s) | 285–533 ft | **6.08–14.07 km** |

**AoA 한계 성능** (`perf_map.txt`, 9 g 당기기에서 유지한 g, NeuralPlane/LAG)
- 10k ft 500 ft/s: 3.50 / 3.94.
- 36k ft 700 ft/s: 3.29 / 3.52.
- LAG가 10–20% 더 높은 g를 유지한다. 보정 후에도 남는 차이다.

**교전 40전**

| 조건 | 결과 일치 | 미사일 결과 일치 | 출처 |
|---|---|---|---|
| 보정 없음 (`engine_model: nlplant`, `aero_correction: null`), random | 58% | 81% | `compare_fights_bvr_selfplay_random_uncorrected.txt` (120 s 위치 차이 7.72 km) |
| 보정 적용, rule | 100% | 93% | 세션 기록 |
| 보정 적용, tactic | 90% | 84% | 세션 기록 |
| 보정 적용, random | **70%** | 76% | 세션 기록 |

**결론**
- 보정은 정상상태 성능(추력, 트림)을 거의 완벽하게 맞췄다.
- 그러나 AoA 한계, 급격한 명령 변화, 롤-피치 결합 구간에서는 FCS 구조 차이가 남았다.
- 랜덤 파일럿처럼 이런 구간을 자주 밟는 조종에서는 교전 결과가 30% 달라졌다. 이것이 직접 포팅으로 전환한 근거다.

---

## 3. `lag_f16.py` GPU 포팅: 아키텍처와 구현

### 3.1 설계 원칙
"F-16 일반 모델"이 아니라 **LAG가 실제로 돌리는 JSBSim v1.1.10 + `f16.xml` + LAG의 초기화 절차**를 계산 순서까지 그대로 따른다. JSBSim C++ 소스를 읽고 옮겼다(소스 사본은 스크래치에만 두고 저장소에는 넣지 않음). 모든 상태와 프로퍼티는 `float64`다. 위치를 관성좌표(약 2e7 ft)로 다루므로 `float32`로는 JSBSim과 같은 값을 낼 수 없다.

### 3.2 구성 (`envs/models/lag_f16.py`, 885행)
**XML 평가기**
- `Table`: FGTable과 같다(범위 밖은 클램프).
- `compile_node`: function, product, sum, cos, sin, value, property, table을 텐서 함수로 컴파일한다.
- `Bus`: 프로퍼티 저장소다.
  - 정의되지 않은 프로퍼티는 0으로 읽는다.
  - `-name` 접두어는 부호 반전이다(f16.xml이 `<input>-fcs/left-aileron-pos-rad</input>`처럼 쓴다).
  - FGFCS의 단위 연결(tie)을 재현한다. 표준 조종면(elevator, left/right-aileron, rudder, flap, speedbrake, spoiler)만 `-pos-deg`와 `-pos-rad`를 같은 값으로 묶는다.

**FCS 컴포넌트**
- `PureGain`, `ScheduledGain`, `AerosurfaceScale`, `Summer`, `Switch`, `FCSFunction`.
- `Kinematic`: 일반 detent를 지원하고, 출력 프로퍼티가 있으면 거기서 출발한다.
- `PID`: JSBSim의 비표준형이다. 적분은 Adams-Bashforth 2이고 |trigger| > 1e-6이면 멈춘다. 미분은 (x − prev)/dt다.

**운동방정식** (FGPropagate / FGAccelerations)
- ECI 좌표, 자전하는 WGS84 지구, J2 중력(`J2 = 1.08262982E-03`), 쿼터니언 자세.
- 적분기는 JSBSim 기본값을 쓴다. 회전 rate는 rect, 병진 rate는 AB2, 쿼터니언은 rect, 위치는 AB3.
- 측지 위치는 Fukushima 방법으로 계산한다.

**모델 실행 순서** (FGFDMExec::Run)
- Propagate → Inertial(중력) → Atmosphere → FCS → MassBalance → Auxiliary → Propulsion → Aerodynamics → Accelerations.
- 그래서 **FCS는 이전 스텝의 받음각, Mach, 하중배수를 읽는다**(4장 7번).

**대기**: JSBSim 표준대기를 10 ft 간격으로 표로 만들었다(`F16/lag_match/std_atmosphere.npz`, `make_atmosphere_table.py`).

**질량**
- 빈 기체, 조종사, 내부 탱크 2개로 질량, 무게중심, 관성을 계산한다(pointmass 관성 포함).
- 연료는 FGTurbine 연료 유량으로 두 탱크에서 같은 양씩 뺀다. LAG는 3,000 lb로 시작하고, 레버 0.9에서 약 8 lb/s를 소모한다(세션 기록).

**엔진**: FGTurbine의 idle/mil/aug 테이블, FGSpoolUp 스풀 법칙, augmentation method 2.

**공력**: f16.xml의 함수를 그대로 평가한다. 힘은 Tw2b로 변환하고, 모멘트에 기준점 차이 r_rp × F를 더한다.

**초기화** (`reset`): 측지 고도를 반복 계산으로 맞춘다. RunIC 재현 방식은 4장 2번을 보라.

**환경 연결** (`LAGF16Model`): BVREnv가 쓰는 F16Model 인터페이스다.
- LAG 전장 중심(60°N, 120°E)의 접평면 북/동 좌표를 `pymap3d.ned2geodetic`으로 위경도로 바꾼다.
- `fcs/fbw-override = 1`을 설정한다.
- 출력은 NeuralPlane 상태 12개, 속도, 조종면, 가속도다.
- 명령은 JSBSim 경로와 **같은** `bridge_commands`를 거친다.

**모델링하지 않은 것**: 지면 접촉, 난류(LAG에도 없음).
- 주의: 파일 docstring 22행에 "speedbrake not modelled"라고 적혀 있지만 사실과 다르다. 속도브레이크 채널은 XML에서 읽혀 평가되고, deg/rad 연결도 들어가 있다(4장 4번). docstring 수정이 필요하다.

### 3.3 수치 정합성 (`parity_lag_f16.py`)
같은 초기 상태 4개(15–32k ft, 500–800 ft/s)에서 JSBSim과 포트에 같은 무작위 조종면 명령(0.5–2 s 간격 piecewise-linear)을 넣었다. 폐루프 제어가 없는 거친 비행이라 작은 차이가 그대로 커지는 조건이다. 2026-12-07에 다시 실행해 아래 값을 확인했다(`parity_lag_f16_cpu.txt`, `parity_lag_f16_cuda.txt`).

**첫 스텝 후 최대 차이** (CPU)
- 고도 3.7e-9 ft, u 3.0e-10 ft/s, 받음각 7.5e-16 rad, 추력 1.5e-9 lb, 공력 모멘트 1.4e-8 – 6.0e-8 lb·ft, n-pilot 4.7e-14.
- 유일하게 큰 값은 `velocities/vc-kts` 2.5e-5 kt다. 대기를 표로 근사한 영향으로 보인다(로그 확인 필요: 원인은 따로 확인하지 않음).

**시간에 따른 최대 위치 차이** (최악 기체, ft)

| t (s) | 1 | 2 | 5 | 10 | 20 | 30 | 60 |
|---|---|---|---|---|---|---|---|
| CPU | 7.5e-6 | 4.9e-5 | 0.004 | 0.028 | 0.091 | 0.38 | 10.15 |
| GPU (`cuda`) | 1.5e-5 | 3.7e-4 | 0.004 | 0.55 | 5.29 | 50.03 | — |

GPU가 더 빨리 벌어지는 원인은 CUDA의 연산 순서나 FMA 같은 비트 수준 차이로 추정한다(미확인). 1 s 차이가 1.5e-5 ft로 CPU와 같은 수준이므로, 그 뒤의 증폭은 거친 비행의 민감도로 본다.

**포팅 중 parity로 잡은 결함** (세션 기록). 최초 버전은 1 s에 7.2 ft, 5 s에 192 ft가 벌어졌다.

| 현상 | 원인 | 수정 |
|---|---|---|
| 첫 스텝에 엔진이 목표 N2로 점프 | JSBSim은 트림 후에도 스풀을 따라간다 | 트림 점프 제거 |
| 연료 유량 불일치 | dry 연료 유량 seek는 직전 스텝이 augmenting이 아닐 때만 돈다 | `self.augmenting`에 직전 스텝 상태를 보관 |
| 첫 스텝 u, q 불일치 | JSBSim의 IC 미분은 기어다운 상태에서 계산된다 | IC 평가에 `gear=1` 사용(4장 2번) |
| TEF, n-pilot 불일치 | RunIC는 모든 모델을 두 번 평가한다 | IC에서 `_evaluate`를 두 번 호출 |
| 속도브레이크가 무시됨 | 속도브레이크는 deg로 쓰고 rad로 읽는다 | deg↔rad 연결 추가. 처음에 모든 프로퍼티에 적용했다가 `lef-pos-rad`가 깨져 표준 조종면으로 한정 |
| 속도브레이크 발동이 한 스텝 늦음 | u/v/w-fps를 auxiliary가 아니라 propagate 직후 값으로 읽어야 한다 | propagate 직후 버스에 기록 |
| 액추에이터가 2배 빠름 | FCS dt 문제(4장 1번) | `FCS_DT = 1/120` |

**미해결 미세 차이**: RunIC 직후 n-pilot이 -0.326 vs -0.340으로 다르다(세션 기록). 첫 IC 패스 중 어딘가가 다르다. 첫 스텝 이후 n-pilot 차이는 4.7e-14라서 궤적에는 영향이 없다고 판단해 남겨두었다.

---

## 4. LAG 특이사항(quirk)을 의도적으로 재현한 근거와 항목

### 4.1 왜 고치지 않았는가
전이 목표는 "물리적으로 올바른 F-16"이 아니라 **"LAG에서 실제로 실행되는 F-16"**이다.

아래 항목 중 일부는 JSBSim이나 f16.xml의 버그 또는 의도와 다른 동작으로 보인다. 그러나 포트에서만 고치면:
- 학습 기체에는 있는 성능(예: XML 명세대로 2배 빠른 액추에이터)이 LAG에는 없게 된다.
- 정책은 LAG에서 낼 수 없는 기동을 전제로 전술을 학습한다.

반대로 LAG 쪽을 고치면 기존 LAG 실험(LAG 자체 학습이나 평가 결과)과 비교할 수 없게 된다.

그래서 원칙은 **"LAG를 바꾸지 않는다. 바꾼다면 LAG와 포트에 같이, 사용자 결정으로만"**이다. 예외는 랜딩기어 하나뿐이다(2.1절).

### 4.2 항목

**1. FCS 컴포넌트의 dt가 1/120 s → 액추에이터가 XML 속도의 절반으로 움직임**
- 현상: LAG는 `load_model` 다음에 `set_dt(1/60)`을 부른다. FCS 컴포넌트는 로드 시점의 dt(JSBSim 기본 1/120 s)를 생성자에서 저장하므로, 1/60 s 스텝마다 1/120 s만큼만 움직인다.
- 근거: JSBSim에서 직접 측정했다. 엘리베이터(XML 속도 2/0.3 = 6.67/s)를 -1로 명령했을 때 `elevator-pos-norm`이 -0.0496, -0.1051, -0.1607, -0.2162로 움직였다. 스텝당 0.0556으로, 1/60 s라면 0.111이어야 할 값의 절반이다.
- 재현: `FCS_DT = 1/120`. 브리지의 러더 스텝도 2/0.4/120.

**2. RunIC가 기어다운 상태로 모든 모델을 두 번 평가**
- 현상: JSBSim의 f16은 기어다운으로 시작하고, LAG는 `run_ic()` **다음에** 기어를 올린다. 그래서 첫 적분 스텝은 기어다운 상태에서 계산된 가속도를 쓴다(25,000 ft에서 항력 약 2,100 lb 차이, `lag_f16.py` 545–546행 주석). 또 `FGFDMExec::RunIC`는 Initialize에서 한 번, 자체에서 한 번 더, 모든 모델을 두 번 돈다.
- 재현: `reset()`에서 `self.gear = 1`로 `_evaluate`를 두 번 부르고 기어를 0으로 바꾼다(`ic_gear_down = True`).

**3. 요 댐퍼가 러더 액추에이터를 덮어씀**
- 현상: `fcs/yaw-load-pid`의 `<output>`과 `fcs/rudder-position`(kinematic)의 `<output>`이 모두 `fcs/rudder-pos-norm`이다(f16.xml 736, 761행). kinematic은 출력 프로퍼티에서 출발하므로 매 스텝 댐퍼 출력에서 다시 시작한다.
- 재현: `Kinematic`이 출력 프로퍼티를 먼저 읽게 했다. 브리지는 이 구조를 전제로 러더 명령을 역산한다.
- 이유: 이 구조를 고치면 LAG에서 정책이 내는 러더가 다른 결과를 낸다.

**4. 받음각 53° 이상에서 속도브레이크 자동 전개**
- 현상: `fcs/speedbrake-alpha-limiter`가 `aero/alpha-deg ge 53` AND `velocities/v-fps le 18`일 때 켜진다(f16.xml 886행).
- 추가 발견: XML 주석은 "low speeds"라고 하지만 `velocities/v-fps`는 대기속도가 아니라 **동체 y축(측방) 속도**다. 따라서 실제 조건은 "AoA ≥ 53°이고 측방속도 ≤ 18 ft/s"다. 측방속도가 음수여도 참이다.
- 재현: XML대로 평가한다. 속도브레이크는 `-pos-deg`로 쓰고 공력은 `-pos-rad`로 읽으므로 FGFCS의 deg/rad 연결이 필요하다. 연결은 표준 조종면에만 한정했다. `lef-pos-rad`까지 연결하면 값이 깨지는 것을 parity로 확인했다.
- 비고: 정상 교전에서는 AoA 제한(20°) 때문에 거의 발동하지 않는다. 그래도 학습 정책이 극단 상태를 만들 경우를 대비해 재현했다.

**5. 롤 공력이 롤레이트 명령 경로의 `fcs/aileron-pos-rad`를 읽음**
- 현상: 공력 롤 모멘트 함수들(f16.xml 1538, 1567행 등)은 `fcs/aileron-pos-rad`를 쓴다. 이 값은 `fcs/roll-rate-command`(= 롤레이트 PID + `aileron-cmd-norm`)에서 만들어진다. `fbw-override`는 실제 조종면 경로(`left/right-aileron`)만 바꾸므로 **PID는 override 상태에서도 공력에 영향을 준다**.
- 재현: XML 그대로 평가하고, 롤 성능은 측정한 `roll_limit.json`으로 제어기에 반영했다.

**6. LEF의 공력 효과가 switch 값을 바로 따름**
- 현상: LEF 액추에이터는 16.7°/s로 움직이지만, 공력이 읽는 프로퍼티는 액추에이터 출력이 아니라 switch 값이다.
- 재현: XML 그대로 둔다.

**7. FCS는 이전 스텝의 auxiliary 값을 읽음**
- 현상: 실행 순서상 FCS가 Auxiliary보다 먼저 돈다. 받음각, Mach, n-pilot은 직전 스텝 값이고, u/v/w와 자세는 이번 스텝 propagate 결과다.
- 재현: 버스에 남은 이전 값을 FCS가 읽도록 순서를 그대로 따랐다.

**8. 스로틀 2배와 엔진 시작 거동**
- 현상: 스로틀 채널이 레버를 2배로 쓴다(0.9 = 애프터버너 80%). 엔진은 트림 후에도 목표 N2로 바로 가지 않고 스풀을 따라간다.
- 재현: 그대로 둔다.

**9. FGTurbine의 dry 연료 유량 seek**
- 현상: 직전 스텝이 augmenting이 아닐 때만 seek가 돈다.
- 재현: `self.augmenting`에 직전 상태를 보관한다.

---

## 5. 정합성 검증: 교전 비교, 카오스 기준선, 시각화

### 5.1 실험 설계 — `renders/lag_transfer/scripts/compare_fights.py`
같은 초기 조건(BVREnv 전용 `torch.Generator`, seed 3)의 교전 40전을 두 번 돌렸다. 한 번은 `aircraft_model=lag_f16`, 한 번은 `jsbsim`이다. 미사일, 레이더, 제어기, 보상은 같은 코드다.

**파일럿**
- `rule`: 서로 마주 보고 날아가며, 교전마다 뽑은 사거리 안에서 발사한다.
- `tactic`: rule에 더해, 미사일 경보를 받으면 빔 기동(90°, 하강)을 하고, 자기 미사일을 유도하는 동안 60° 크랭크를 한다.
- `random`: 매 1 s마다 고정된 무작위 행동열을 따른다. 상대 방위 명령이 누적되므로 차이를 가장 크게 증폭한다.
- `<exp>/<ep>`: 학습된 정책.

**지표**: 결과 일치(누가 이겼나/무승부), 양쪽 모두에서 발사된 미사일의 명중/빗나감 일치, 발사 시각 차이, 두 시뮬레이터 간 같은 기체의 위치 차이(중앙값).

### 5.2 결과: `lag_f16` vs LAG-JSBSim, 40전
출처는 `compare_fights_lag_f16_first_run.log`(최초 실행)이고, 2026-12-07 재실행으로 같은 값이 나오는지 확인했다(5.5절 참조).

| 파일럿 | 결과 일치 | 미사일 결과 일치 | 발사 수 (양쪽 모두/전체) | 발사 시각 차 중앙값/90% | 위치 차 30 / 60 / 90 / 120 / 180 s (km) |
|---|---|---|---|---|---|
| rule | **100%** | 100% | 320/320 | 0.0 / 0.0 s | 0.00 / 0.00 / 0.00 / 0.00 / — |
| tactic | **100%** | 97% | 273/274 | 0.0 / 0.0 s | 0.00 / 0.00 / 0.00 / 0.00 / 0.01 |
| random | **90%** | 98% | 319/319 | 0.0 / 0.0 s | 0.00 / 0.01 / 0.04 / 0.34 / 0.44 |

`nlplant` 보정 방식(2.7절)과 비교하면 rule은 100→100%, tactic은 90→100%, random은 70→90%가 되었다.

주의: rule 파일럿은 40전이 모두 "둘 다 격추"로 끝난다(부록 A). 서로 정면으로 날아가 사거리 안에서 동시에 쏘는 대칭 교전이라서 결과 일치 100%는 변별력이 약한 증거다. 결과 분포가 다양한 tactic(빨강 승 4, 파랑 승 1, 둘 다 격추 28, 무승부 7)과 random이 더 의미 있는 시험이다.

### 5.3 카오스 기준선(twin test)
**질문**: random의 90%와 0.34 km는 포트의 결함인가, 아니면 교전이라는 시스템 자체의 민감도인가?

**방법**: **같은 시뮬레이터**를 두 번 돌리되, 두 번째는 모든 초기 속도를 아주 조금 높인다(`--twin <model> --nudge <ft/s>`). 시작 속도는 `float32`로 뽑히므로 1e-6 ft/s는 반올림되어 사라진다(800 ft/s에서 float32 간격은 약 6e-5). 그래서 0.001 ft/s를 썼다.

random 파일럿, 40전, seed 3:

| 비교 | 결과 일치 | 미사일 결과 일치 | 위치 차 60 / 90 / 120 / 180 s (km) | 출처 |
|---|---|---|---|---|
| **lag_f16 vs JSBSim** | 90% | 98% | 0.01 / 0.04 / 0.34 / 0.44 | 5.2절 |
| JSBSim vs JSBSim (+0.001 ft/s) | 95% | 100% | 0.01 / 0.03 / 0.30 / 0.55 | `..._twin-jsbsim-0.001fps.txt` |
| lag_f16 vs lag_f16 (+0.001 ft/s) | 95% | 98% | 0.01 / 0.04 / 0.04 / 0.33 | `..._twin-lag_f16-0.001fps.txt` |
| lag_f16 vs lag_f16 (+0.5 ft/s) | 92% | 98% | 0.03 / 0.07 / 0.23 / 0.59 | `..._twin-lag_f16.txt` |
| (참고) nlplant vs nlplant (+0.5 ft/s) | 98% | 100% | 0.00 / 0.01 / 0.01 / 0.01 | `..._twin-nlplant.txt` |

**해석**
1. 초기 속도 차이가 0.001 ft/s(0.0003 m/s)뿐인데도 **JSBSim 자신이 120 s에 0.30 km, 180 s에 0.55 km 벌어지고 결과는 5% 달라진다**. 포트와 JSBSim의 차이(0.34 / 0.44 km, 10%)는 이 기준선과 같은 크기다.
2. 결과 일치 90% vs 95%는 40전 중 2전 차이다. 이항 표준오차(p = 0.9~0.95, n = 40에서 약 3.5~4.7%p) 안이다. 이 표본으로는 구별할 수 없다.
3. 시각화로 본 메커니즘(5.4절의 위치 차이 패널):
   - 위치 차이는 처음 수십 초 동안 거의 0이다가 어느 순간 꺾여 커진다.
   - 그 시점은 발사 여부, 명중/빗나감, 선회 방향 같은 **이산 결정**이 한 번 갈린 시점이다.
   - 이산 결정이 없는 rule과 tactic은 100% 일치했다. 이것과도 맞는다.
4. 따라서 남은 불일치는 **모델 결함이 아니라 교전 시스템의 카오스 영역**에 있다고 판단했다. 포트가 JSBSim을 더 정확히 흉내 내도 이 이상 줄일 수 없다.

**교훈**: 이전 세션에서는 `nlplant` twin(98%, 0.01 km)을 기준선으로 썼다. 그러나 `nlplant`는 JSBSim F-16보다 훨씬 덜 민감하다. **기준선은 비교 대상과 같은 모델(여기서는 JSBSim)로 재야 한다.** `nlplant` twin을 기준으로 하면 카오스를 과소평가하고, 정상적인 차이를 모델 결함으로 오인하게 된다.

### 5.4 검증 도구
**`compare_fights.py` 버그 수정**

| 문제 | 원인 | 수정 |
|---|---|---|
| 모든 교전 종료 시각이 0 s로 기록됨 | 교전이 끝나면 env가 즉시 재시작해서 `env.t`를 읽을 때 이미 0이었다 | 결정 횟수로 종료 시각 기록(t + 1 s) |
| 교전 수가 6 미만이면 플롯에서 IndexError | 2×3 패널 고정 | 남는 패널 숨김 |
| `bvr_dodge` 정책 비교 시 상대(blue)까지 정책이 조종 | 스크립트가 항상 `opponent='self'`를 강제했다. 학습 때 blue는 규칙 조종이었다 | 학습 정책은 config의 opponent를 유지하고, 관측도 `env._obs()[env.learner]`만 사용. 무작위 초기화 actor로 경로 동작 확인 |
| 짧은 테스트 실행이 40전 결과 파일을 덮어씀 | 결과 파일 이름에 교전 수가 들어가지 않는다 | 미수정. 40전 결과를 다시 실행해 복원했다. 파일명에 교전 수 추가 고려 |
| (탐침 실수) 생존율이 100%로 보임 | 교전이 끝나면 재시작하므로 step 이후 `env.alive`는 다시 살아 있다 | 손실은 `_lose`에서 집계 |

**Tacview 출력** (`acmi.py`, `--acmi K`)
- ACMI 2.2 텍스트 형식이다. 위경도는 LAG 원점(60°N, 120°E) 기준으로 `pymap3d`를 써서 LAG 자체 Tacview 출력과 겹친다.
- 겹침 파일 하나에 두 시뮬레이터를 담는다.
  - 객체 id: 첫 시뮬레이터 1xx, 둘째 2xx(기체 x01–x02, 미사일 x10–, 폭발 x40–/x60–).
  - 색: 첫째 빨강/파랑, 둘째 주황/보라.
  - CallSign, Pilot, Group에 시뮬레이터 이름을 넣었다.
- 이벤트: 발사, 명중, 빗나감, 기체 손실 메시지, `Destroyed`, 1프레임 폭발 객체. 미사일에는 `Parent`와 시커 획득 라벨을 붙였다.
- 0.2 s 공통 시계를 쓰고, 파일 주석에 양쪽 결과를 기록한다.
- 한계: 파일 구조만 확인했고 Tacview 프로그램에서 직접 열어보지는 않았다. `LockedTarget` 표시가 모든 Tacview 버전에서 되는지도 확인하지 않았다.

**3D 궤적** (`traj3d.py`, `--plot3d K`)
- PNG(matplotlib, 보고서용)와 HTML(plotly, 회전·호버·시뮬레이터별 숨기기)을 만든다.
- 인코딩
  - 팀은 색상: 주황/파랑.
  - 시뮬레이터는 선 종류: 첫째 실선, 둘째는 같은 색의 어두운 단계 점선. 일치하면 점선이 실선 위에 정확히 포개진다.
  - 이벤트 마커: 시작 ●, 발사 ▲, 명중 ★, 빗나감 ✕, 손실 ✖, 생존 ■. 첫째는 채운 마커, 둘째는 속이 빈 마커.
- 3D는 깊이를 읽기 어려워서, 두 시뮬레이터 간 위치 차이와 시간별 고도를 보조 패널로 붙였다.
- 고도축은 과장해서 그렸다(교전 폭 약 100 km, 높이 약 10 km).
- HTML용 `plotly.min.js`는 폴더에 한 번만 쓴다(오프라인 동작, 파일당 약 300 KB).

**비교 영상** (`traj3d.plot_video`, `--video K`, `--video-speed`)
- mp4로 교전을 재생한다. 기체와 미사일이 시간에 따라 움직이고, 카메라가 천천히 돈다.
- 현재 위치는 첫째 시뮬레이터를 채운 점, 둘째를 고리로 그린다. **점이 고리 중심에 있으면 그 순간 일치**한다.
- 오른쪽에 위치 차이와 고도를 현재 시각까지 그리고, 최근 사건 로그를 붙였다.
- 환경 문제: 환경의 ffmpeg 4.3은 libx264가 없고, libopenh264는 "Incorrect library version"으로 실패했다. MPEG-4 part 2는 브라우저와 VSCode에서 재생되지 않는다. 그래서 `imageio-ffmpeg`(libx264 내장)를 설치해 H.264로 출력하고, 없으면 MPEG-4로 대체한다.
- 비용: 1920×1080, 25 fps, 10배속. 렌더링 시간은 다른 작업과 CPU를 나눠 쓰는 상태에서만 재서 정확한 값은 로그 확인 필요(교전 2전 시뮬레이션 포함 약 4–5분).

**사용 예**
```bash
conda activate Neuralplane        # base python에는 torch가 없다
python renders/lag_transfer/scripts/compare_fights.py bvr_selfplay tactic --fights 40 --acmi 3 --plot3d 3 --video 3 aircraft_model=lag_f16
python renders/lag_transfer/scripts/compare_fights.py bvr_selfplay random --fights 40 --twin jsbsim --nudge 0.001
```

### 5.5 재현성 확인
- 5.2절의 40전 결과는 2026-12-07에 같은 명령으로 다시 실행했다(`compare_fights_bvr_selfplay_{rule,tactic,random}.txt`).
- 최초 실행과 요약 수치가 완전히 같았다(CPU, 같은 seed, 결정적). 결과별 분포는 부록 A에 있다.

---

## 6. 성능, 반영 현황, 한계, 향후 계획

### 6.1 처리 속도

| 모델 | 기체-결정/s (결정 1회 = 비행 1 s) | 조건 | 출처 |
|---|---|---|---|
| `lag_f16` (GPU) | 8,116 | 8,000대(4,000교전), 결정당 0.99 s | 세션 측정 |
| `nlplant` + 매칭 (GPU) | 14,615 | 8,000대, 결정당 0.55 s | 세션 측정 |
| `nlplant` 매칭 없음 | 약 16,800 | "매칭으로 약 13% 느려짐"에서 역산 | 세션 기록(역산값) |
| JSBSim (CPU) | 약 36 | BVREnv `aircraft_model: jsbsim` | 세션 측정 |

- `lag_f16`은 JSBSim보다 약 225배 빠르고, 보정 `nlplant`의 약 0.56배다.
- **학습 시간**
  - 학습 스모크 테스트 FPS: `lag_f16` `bvr_dodge` 2,164. 그 이전 `bvr_dodge` 스모크 테스트는 3,232–4,173이었다(당시 `nlplant`로 추정, 설정은 로그 확인 필요).
  - 3e7 step 환산: `lag_f16` 약 3.9 h, `nlplant` 약 2.0–2.6 h.
  - 실제 학습(`train_bvr_dodge.sh`, 4,000 스레드 × 150 = 업데이트당 60만 step, 2026-12-07)은 마지막 업데이트 기준 **3,085 FPS**였다. 3e7 step에 약 2.7 h가 걸렸다(학습 콘솔 로그).
- **병목**
  - 세션 관찰로는 GPU 연산량이 아니라 **작은 커널 실행 횟수**가 병목이다.
  - 스텝마다 FCS 컴포넌트, 테이블 조회, 공력 함수 수백 개가 각각 작은 텐서 연산으로 실행된다.
  - 이 판단은 세션 중 관찰에 근거한 것이다. 대수별 스케일링 측정이나 프로파일링은 하지 않았다(로그 확인 필요).
- **최적화 여지 (미시도)**
  - CUDA Graphs로 스텝 전체를 캡처.
  - `torch.compile`로 연산 융합.
  - 같은 축의 테이블 조회를 묶기.
  - 정밀도가 덜 중요한 공력 계산만 `float32`로 내리기(위치와 적분은 `float64` 유지 필요).

### 6.2 반영 현황
- `envs/configs/bvr_selfplay.yaml`, `bvr_dodge.yaml`, `bvr_selfplay_radar.yaml`이 모두 `aircraft_model: lag_f16`, `controller: fcs`, `control_interval: 0.2`, `decision_repeat: 5`다.
- `lag_f16`은 `controller: fcs`만 지원하고 `gear_down: true`는 거부한다(`NotImplementedError`).
- **`nlplant`로 되돌리기**
  - config의 `aircraft_model: nlplant`로 바로 되돌릴 수 있다.
  - `engine_model`, `lef_schedule`, `aero_correction`, `throttle_max` 키는 `nlplant` 전용으로 config에 남아 있다.
  - 단, 되돌리면 2.7절 수준의 정합성(random 70%)으로 돌아간다.

### 6.3 아직 검증되지 않은 범위
1. **학습된 정책의 전이**
   - 스크립트 파일럿은 저속, 고받음각, 연속 급기동 같은 영역을 거의 밟지 않는다. 정책은 보상을 위해 이런 영역을 찾아갈 수 있다.
   - 포트는 XML을 그대로 평가하므로 원리상 이 영역도 같아야 한다. 그러나 parity 시험의 명령 범위(엘리베이터 -0.4 ~ 0.25, 에일러론 ±0.5, 러더 ±0.3)를 넘는 영역은 직접 확인하지 않았다.
2. **LAG 자체 환경 루프 안에서의 실행**
   - 지금 비교는 **NeuralPlane BVREnv 안에서 비행 모델만** JSBSim으로 바꾼 것이다. 미사일 모델, 레이더, 관측, 제어기(`F16FlightControl`, `bridge_commands`), 교전 판정은 모두 NeuralPlane 코드다.
   - LAG의 환경 루프(LAG의 미사일·관측·보상·종료 조건)에서 정책을 돌리려면 다음 둘 중 하나가 필요하다.
     - LAG 쪽에 같은 제어기, 브리지, 관측 변환을 이식한다.
     - LAG의 미사일 모델과 관측을 NeuralPlane에 맞춘다.
   - 이것은 별도 단계다.
3. **GPU 상의 장시간 일치도**: 교전 비교는 CPU(`device='cpu'`)에서 했다. GPU 포트는 parity에서 CPU보다 빨리 벌어진다(30 s에 50 ft). 이 정도 차이는 5.3절의 카오스 기준선(0.001 ft/s 섭동) 안이라고 보지만, GPU로 교전 비교를 직접 하지는 않았다.

### 6.4 미커밋 변경사항 (2026-12-07 기준)
**LAG 저장소**
- `envs/JSBSim/core/simulatior.py`: 기어업 4줄(2.1절).

**NeuralPlane `dev_bvr`**
- 수정: `envs/models/F16/F16_dynamics.py`, `envs/models/F16_model.py`, `runner/F16sim_runner.py`, `scripts/train/train_F16sim.py`.
- 새 파일:
  - `envs/bvr_env.py`, `envs/models/lag_f16.py`, `envs/models/jsbsim_f16_model.py`, `envs/models/missile_model.py`.
  - `envs/models/F16/F100_engine.py`, `envs/models/F16/F16_fcs.py`, `envs/models/F16/lag_match/`, `envs/models/F16/control_policy/`.
  - `envs/configs/bvr_{dodge,selfplay,selfplay_radar}.yaml`.
  - `scripts/train_bvr_{dodge,selfplay,selfplay_radar}.sh`.
  - `renders/{bvr_env,bvr_missile,fcs,lag_transfer}/`.
- 커밋 제외 권장: `scripts/train_realistic.log`, `renders/lag_transfer/plot3d/plotly.min.js`(4.8 MB, 생성물).

**`Neuralplane` conda 환경에 추가 설치**: plotly 7.2.0, imageio-ffmpeg.

### 6.5 향후 단계
1. **변경사항 커밋으로 고정**: NeuralPlane과 LAG 각각. push는 사용자 터미널에서 한다.
2. **단기 학습으로 전이 검증**
   - `scripts/train_bvr_dodge.sh`를 episode 10 체크포인트까지 돌린다(업데이트 약 11회, 약 50분 추정. 실제 FPS는 로그 확인 필요).
   - 그다음 `compare_fights.py bvr_dodge bvr_dodge/10 --fights 40 --video 3 --plot3d 3 --acmi 3 aircraft_model=lag_f16`을 돌린다.
   - 판정 기준: 결과와 위치 차이가 5.3절의 JSBSim twin 기준선(95%, 120 s에 0.30 km) 수준이면 전이 가능.
3. 결과가 기준선 안이면 **풀 학습**으로 간다(`bvr_dodge` 3e7 → `bvr_selfplay` → `bvr_selfplay_radar`). 기준선을 넘으면 정책이 방문한 상태(AoA, 속도, g)를 기록해 차이가 나는 영역을 찾는다.
4. **LAG 환경 루프 이식**(6.3절 2번)과 적기 BT 등 추가 실험 연동.
5. (선택) `lag_f16` 속도 최적화(6.1절).

---

## 부록 A. 40전 재실행 결과 (2026-12-07)
같은 명령(`compare_fights.py bvr_selfplay <pilot> --fights 40 aircraft_model=lag_f16`, seed 3, CPU)으로 다시 실행한 결과다. 요약 수치는 최초 실행 로그(`compare_fights_lag_f16_first_run.log`)와 **완전히 같다**. 결정적 재현이 확인되었다.

| 파일럿 | 결과 | lag_f16 (NeuralPlane) | LAG-JSBSim |
|---|---|---|---|
| rule | 둘 다 격추 | 40 | 40 |
| tactic | 빨강 승 / 파랑 승 / 둘 다 격추 / 무승부 | 4 / 1 / 28 / 7 | 4 / 1 / 28 / 7 |
| random | 빨강 승 / 파랑 승 / 둘 다 격추 / 무승부 | 8 / 16 / 10 / 6 | 7 / 15 / 12 / 6 |

- tactic: 발사 273 vs 274. 양쪽 모두에서 발사된 273발 중 97%가 같은 결과였다.
- random: 결과가 다른 교전은 4전(10%)이다. 결과별 분포 차이는 항목마다 2전 이내다. 교전별로 어떤 결과가 어떻게 바뀌었는지는 따로 집계하지 않았다.
- 원본: `compare_fights_bvr_selfplay_{rule,tactic,random}.txt`.

## 부록 B. 관련 파일
| 파일 | 내용 |
|---|---|
| `envs/models/lag_f16.py` | JSBSim F-16 포트(`LAGF16`), BVREnv 인터페이스(`LAGF16Model`) |
| `envs/models/jsbsim_f16_model.py` | JSBSim CPU 래퍼, `bridge_commands` |
| `envs/models/F16/F16_fcs.py` | 고전 비행제어기 |
| `envs/models/F16/lag_match/` | `std_atmosphere.npz`, `roll_limit.json`, `aero_gear_up.json` |
| `renders/lag_transfer/scripts/parity_lag_f16.py` | 포트 vs JSBSim 수치 비교 |
| `renders/lag_transfer/scripts/compare_fights.py` | 교전 비교, twin, Tacview/3D/영상 출력 |
| `renders/lag_transfer/scripts/acmi.py`, `traj3d.py` | Tacview 작성기, 3D 그림·영상 |
| `renders/lag_transfer/scripts/{compare_flight,perf_map,fit_aero,engine_check,roll_check,pitch_check}.py` | 2장 보정 단계 도구 |
