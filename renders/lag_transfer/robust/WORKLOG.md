# 흔들림 완화 작업 로그 (Robustness Work Log)

시간순 누적 기록이다. 요약과 전/후 비교는 `REPORT.md`에 있다.
- 가드레일: `git commit`, `push`, `reset --hard` 금지. 기존 체크포인트와 결과는 덮어쓰지 않는다.
- 이 작업의 산출물은 모두 `renders/lag_transfer/robust/` 아래에 둔다(`scripts/`, `logs/`, `results/`).
- 학습 실행은 새 실험 이름으로 하므로 `scripts/runs/`에 새 폴더가 생긴다.

---

## 2026-12-07 21:04 — 출발점과 진단
**기준선** (`bvr_dodge/49`, `aircraft_model: lag_f16`, 40전, seed 3)

| 비교 | 결과 일치 | 미사일 결과 일치 | 위치 차 120 s | 위치 차 180 s |
|---|---|---|---|---|
| lag_f16 vs LAG-JSBSim | 100% | 100% | 0.30 km | 0.51 km |
| JSBSim vs JSBSim (+0.001 ft/s) | 98% | 99% | 0.01 km | 0.09 km |
| lag_f16 vs lag_f16 (+0.001 ft/s) | 100% | 100% | 0.11 km | 0.55 km |

출처
- `renders/lag_transfer/compare_fights_bvr_dodge_bvr_dodge-49.txt`
- `..._twin-jsbsim-0.001fps.txt`
- `..._twin-lag_f16-0.001fps.txt`

**진단** (스크래치 분석, 이 로그의 0번 항목)
- Fight 1: 3.2 s에 빨강의 선택이 갈렸다(heading +60° vs +30°). 그 시점 위치 차는 0.2 m였지만 뱅크 차는 7.5°였다.
- 같은 FCS와 같은 목표로 두 래퍼(port, JSBSim)를 나란히 돌리면, 0.1 s까지는 비트 단위로 같다.
  - 0.5 s에 명령 차이 약 1e-7이 생기고, 2 s에 뱅크 차 0.67°가 된다.
  - JSBSim vs JSBSim(+1e-6 ft/s)도 0.47°, port vs port도 0.43°로 같은 증폭을 보인다.
  - 즉 증폭기는 FCS 폐루프다.

**가설**(코드 확인 기반)
- H1. **g 측정 미분 잡음.** `F16FlightControl._measure`는 float32 상태(`model.s`)에서 만든 속도를 1/60 s로 미분해 nz를 구한다.
  - float32 속도 분해능(800 ft/s에서 약 6e-5 ft/s)을 dt로 나누면 약 1e-4 g의 양자화 잡음이 된다.
  - 이 잡음이 `kp_n = 4`(× qbar 이득) deg/g로 엘리베이터에 바로 들어간다.
  - 두 시뮬레이터의 float64 값이 마지막 비트에서 다르면 float32 반올림이 엇갈려 1e-4 g 차이가 즉시 생긴다.
- H2. **러더 브리지의 고이득 구간.** `bridge_commands`의 "big" 분기는 명령을 1/kp ≈ 9.5배로 키운다. 액추에이터가 매 스텝 한 칸(step)만 움직이므로, 사실상 부호에 따라 움직이는 bang-bang이 된다.
- H3. **정책의 결정 경계.** 두 선택지의 확률이 비슷하면 미세한 관측 차이로 선택이 뒤집힌다.

**계획**
1. 측정 장치: 같은 기체를 두 번 돌리되 1e-6 ft/s만 다르게 시작해서, 뱅크와 위치가 벌어지는 속도와 추종 성능, 조종면 반전 빈도를 잰다. 여러 기동 시나리오에서 잰다.
2. 그 장치로 FCS 변형(H1, H2)을 비교하고, 추종 성능을 해치지 않는 것만 채택한다.
3. 정책 쪽(H3): 결정 민감도 지표(관측을 아주 조금 흔들었을 때 선택이 바뀌는 비율)를 정의하고, 관측 잡음 학습으로 줄인다.
4. 채택한 설정으로 새 실험 `bvr_dodge_robust`를 학습한다. 그다음 40전 교차, 두 쌍둥이 시험, Fight 1 분기를 전/후로 비교한다.

## 2026-12-08 — 1단계: FCS 폐루프 민감도 측정과 수정
**코드 변경** (모두 옵션이고, 기본값은 이전 동작이다. `bvr_dodge/49` 재현성 유지)
- `envs/models/F16/F16_fcs.py`: `measure_float64`(기본 False), `nz_tau`(기본 0), `_state()` 추가.
  - `_measure`, `surfaces`, `autopilot`이 `self._state(model)`을 쓴다.
- `envs/models/lag_f16.py`, `envs/models/jsbsim_f16_model.py`: `_read`가 float64 상태 사본 `self.s64`를 함께 보관한다.

**측정 장치**: `robust/scripts/fcs_sensitivity.py`
- 32개 시나리오. 시작 고도 15–33k ft, 속도 600–800 ft/s, 방위는 무작위.
- 8 s마다 BVR 선택지에서 새 목표(방위, 상승각, 속도)를 뽑는다. 60 s 비행.
- 쌍둥이 비교는 두 번째 실행만 +1e-6 ft/s로 시작한다(float64). `cross`는 port와 JSBSim을 같은 시작으로 비교한다.
- 결과는 `robust/results/fcs_sensitivity.txt`에 있다.

| 변형 | 비교 | 위치 차 60 s 중앙값/90% | 뱅크 차 10 s 90% | 방위 추종 | 상승각 추종 | 속도 추종 | 에일러론 반전/s | 러더 반전/s | 최대 AoA |
|---|---|---|---|---|---|---|---|---|---|
| 기존 | twin | 32.5 / 133.8 m | 1.4° | 43.86° | 3.64° | 77.4 ft/s | 2.61 | 2.88 | 26.2° |
| float64 | twin | 1.10 / 38.2 m | 0.38° | 44.00° | 3.63° | 76.9 | 2.59 | 2.87 | 26.0° |
| nz_tau 0.05 | twin | 2.08 / 18.5 m | 0.04° | 44.21° | 3.55° | 76.8 | 1.92 | 2.15 | 25.8° |
| float64 + nz 0.03 | twin | 0.05 / 16.3 m | 0.23° | 44.06° | 3.58° | 77.1 | 2.27 | 2.54 | 26.0° |
| **float64 + nz 0.05** | twin | **0.00 / 0.1 m** | **1.3e-5°** | 44.21° | 3.55° | 76.7 | **1.92** | **2.16** | 25.8° |
| float64 + nz 0.1 | twin | 0.00 / 0.0 m | 0° | 44.73° | 3.54° | 75.7 | 1.43 | 1.70 | 26.6° |
| 기존 | **cross (port vs JSBSim)** | 27.9 / **215.0 m** | 1.9° | 43.86° | 3.64° | 77.4 | 2.61 | 2.88 | 26.2° |
| **float64 + nz 0.05** | **cross** | 0.01 / **1.7 m** | 0.0024° | 44.21° | 3.55° | 76.7 | 1.92 | 2.16 | 25.8° |

방위 추종 오차가 큰 이유: 8 s 안에 끝나지 않는 180° 선회 목표가 섞여 있기 때문이다. 변형끼리 비교하는 용도로만 쓴다.

**g 계단 응답** (`robust/scripts/pitch_step.py`, JSBSim, 독립된 무필터 g 측정기)
- 결과 파일: `robust/results/pitch_step.txt`.
- 90% 도달 시간은 nz 0.05에서 0.05 s 빨라지고, 0.1에서 0.1 s 빨라진다.
- 오버슈트

| 조건 | 기존 | nz 0.05 | nz 0.1 |
|---|---|---|---|
| 3 g, 800 ft/s 20k ft | +0.13 | +0.17 | +0.25 g |
| 5 g, 700 ft/s 25k ft | +0.50 | +0.56 | +0.66 g |
| 5 g, 800 ft/s 20k ft | +0.24 | +0.32 | +0.49 g |

**결정**: `measure_float64: true`, `nz_tau: 0.05`.
- 민감도가 1/100 이하로 줄었다(cross 215 m → 1.7 m).
- 추종 성능은 같고 조종면 떨림은 26% 줄었다.
- g 응답 변화는 최대 +0.08 g 오버슈트로 작다.
- 0.1은 더 안정적이지만 g 응답이 더 바뀌어(+0.25 g) 택하지 않았다.

## 2026-12-08 — 2단계: 정책 결정 민감도 측정
**측정 장치**: `robust/scripts/decision_sensitivity.py`
- GPU, `lag_f16`, 500전, seed 11.
- 매 결정마다 연속 관측에 표준편차 σ의 잡음을 4번 넣어 heading/climb/speed 선택이 바뀌는 비율을 잰다.
- 1위와 2위 선택 확률의 차이(margin)도 잰다.
- 결과 파일: `robust/results/decision_sensitivity.txt`.

| 정책 | 결정 수 | 선택 바뀜 σ=0.001 | σ=0.01 | σ=0.03 | margin < 0.05 | margin < 0.2 | margin 중앙값 |
|---|---|---|---|---|---|---|---|
| `bvr_dodge/49` | 57,097 | 2.04% | 18.13% | 44.60% | **62.40%** | 98.07% | **0.036** |

**해석**
- 결정의 62%가 1·2위 확률 차 0.05 미만, 즉 거의 동률이다.
- PPO 엔트로피 보너스(`entropy-coef 1e-2`)가 선택 확률을 평평하게 유지한다. 그래서 결정적 평가(argmax)는 대부분의 결정에서 칼날 위에 있다.
- Fight 1의 분기(3.2 s에 +60° vs +30°)가 이 경우다.

## 2026-12-08 — 3단계: 강건화 학습 설정
- **새 config** `envs/configs/bvr_dodge_robust.yaml`
  - `bvr_dodge.yaml` 전체에 `fcs_params: {measure_float64: true, nz_tau: 0.05}`와 `obs_noise_std: 0.02`를 더했다.
- **관측 잡음**: `envs/bvr_env.py`의 `_noisy()`, `_NOISY`.
  - 학습 때 `reset()`과 `step()`이 넘기는 관측에만 적용한다.
  - 0/1 플래그와 개수에는 넣지 않는다.
  - 미사일 관련 값은 그 미사일이 있을 때만 넣는다.
  - 평가 도구(`_obs()` 직접 호출)는 깨끗한 값을 본다.
  - 0.02는 고도 100 m, 각도 약 1°, 거리 1 km, 속도 7 m/s에 해당한다.
- **학습 스크립트** `scripts/train_bvr_dodge_robust.sh`
  - `bvr_dodge/49`(episode_49, 읽기 전용)에서 이어 학습한다(`--model-dir`).
  - 엔트로피 1e-2 → **1e-3**, lr 3e-4 → 1e-4, 1.2e7 step(20 업데이트), 5 업데이트마다 저장.
  - 근거: 엔트로피를 낮춰 선택이 확실해지게 하고, 관측 잡음으로 작은 차이에 뒤집히지 않는 선택을 학습하게 한다.
- **스모크 테스트**(GPU 8전 20 step): FCS 옵션 적용 확인, 연속 관측 잡음 표준편차 0.0186, 플래그 불변, 유한값, `s64`는 float64.
- **학습 시작**: 로그는 `robust/logs/train_bvr_dodge_robust.log`.
- **보조 평가**(진행 중): 기존 정책 `bvr_dodge/49`에 FCS 수정만 적용한 효과를 따로 잰다.
  - 명령: `compare_fights.py bvr_dodge_robust bvr_dodge/49 ... --out-dir robust/results/fcs_only`
  - 이 정책은 기존 FCS로 학습했으므로 약한 분포 이동이 있다.
- **도구 변경**: `compare_fights.py`에 `--out-dir`를 추가했다. 기존 결과 파일을 덮어쓰지 않으려는 것이다.

## 2026-12-08 — 4단계: FCS 수정만의 효과 (정책은 그대로 `bvr_dodge/49`)
**명령**
```
compare_fights.py bvr_dodge_robust bvr_dodge/49 --fights 40 --plot3d 3 --out-dir robust/results/fcs_only aircraft_model=lag_f16
compare_fights.py bvr_dodge_robust bvr_dodge/49 --fights 40 --twin {jsbsim,lag_f16} --nudge 0.001 --out-dir robust/results/fcs_only
```
로그는 `robust/logs/eval_fcs_only.log`에 있다.

| `bvr_dodge/49`, 40전 seed 3 | 결과 일치 | 미사일 일치 | 발사 시각 차 90% | 위치 차 중앙값 120 s | 180 s |
|---|---|---|---|---|---|
| 기존 FCS: lag_f16 vs LAG | 100% | 100% | 1.0 s | 0.30 km | 0.51 km |
| 기존 FCS: JSBSim twin | 98% | 99% | 1.0 s | 0.01 | 0.09 |
| 기존 FCS: lag_f16 twin | 100% | 100% | 1.0 s | 0.11 | 0.55 |
| **수정 FCS: lag_f16 vs LAG** | 100% | 100% | **0.0 s** | **0.00** | **0.01** |
| 수정 FCS: JSBSim twin | 100% | 100% | 0.0 s | 0.00 | 0.00 |
| 수정 FCS: lag_f16 twin | 100% | 100% | 0.0 s | 0.00 | 0.00 |

**Fight 1**: 최대 위치 차가 빨강 7.4 km에서 **31 m**로, 파랑 1.6 km에서 **8 m**로 줄었다.
- 그림: `robust/results/fcs_only/plot3d/bvr_dodge_robust_bvr_dodge-49_fight1.png`.
- 분기가 사라졌다.
- 이 정책은 결정의 62%가 동률에 가깝다. 그런데도 분기가 사라진 것은, 두 시뮬레이터의 상태가 이제 거의 같아서(cross 차이가 1e-3° 수준) 그 칼날을 건드리지 않기 때문이다.
- 정책 자체의 결정 민감도는 그대로다. 그래서 정책 강건화(5단계)를 계속한다. 실제 기체나 다른 시뮬레이터처럼 더 큰 차이가 있는 환경에서는 결정 여유가 필요하다.

**도구 변경**: `compare_fights.py`가 위치 차의 90 백분위와 최대값도 출력한다(`_q`). 중앙값은 최악의 교전을 가리기 때문이다.
- 기준선(기존 FCS)과 FCS-only를 이 지표로 다시 재는 중이다.
- 출력은 `robust/results/before`, `robust/results/fcs_only_v2`, 로그는 `robust/logs/eval_before_and_fcs_only_v2.log`.

**학습 상태**
- `bvr_dodge_robust` 업데이트 1–2: 보상 88.5, 89.4. 미사일 명중률 1.2%, 1.0%. 비행 한계 이탈 0.
- 9 g 초과 시간 비율이 0.001 나왔다. 이전 학습에서는 0.000이었다. 관찰만 해 둔다.
- FPS가 1,700–1,800으로 3,085보다 낮다. 같은 시간에 CPU 평가 3개가 돌았기 때문이다. 평가는 nice 19로 낮췄다.

**실수 기록**: 90 백분위 재측정 1차 실행(`robust/logs/eval_before_and_fcs_only_v2.log`)에서 `aircraft_model=lag_f16` 인자를 빠뜨렸다.
- `compare_fights.py`의 첫 실행은 이 인자가 없으면 **nlplant(이전 매칭 모델)**로 돈다. 그래서 이 결과는 lag_f16 vs LAG가 아니다.
- 결과 폴더는 지우지 않고 `robust/results/INVALID_nlplant_not_lag_f16__*`로 이름을 바꿔 남겼다.
- 부수 정보로, nlplant(매칭) vs LAG의 위치 차 중앙값은 120 s에 0.93 km(기존 FCS), 0.66 km(수정 FCS)다.
- 인자를 넣어 다시 실행하고 있다. 로그는 `robust/logs/eval_before_and_fcs_only_v2_lag_f16.log`.

**재측정 결과** (`aircraft_model=lag_f16`, 40전, seed 3)
- 로그: `robust/logs/eval_before_and_fcs_only_v2_lag_f16.log`.
- 출력: `robust/results/before/`, `robust/results/fcs_only_v2/`.

| `bvr_dodge/49`, lag_f16 vs LAG | 위치 차 중앙값 60/120/180 s (km) | 90 백분위 60/90/120/180 s | 최대 60/90/120/180 s | 발사 시각 차 90% |
|---|---|---|---|---|
| 기존 FCS (`bvr_dodge`) | 0.03 / 0.30 / 0.51 | 0.70 / 1.07 / 1.35 / 1.84 | 6.59 / 6.94 / 2.07 / 6.15 | 1.0 s |
| 수정 FCS (`bvr_dodge_robust` config) | 0.00 / 0.00 / 0.01 | 0.05 / 0.10 / 0.16 / 0.31 | 0.52 / **1.33** / 0.38 / 0.34 | 0.0 s |

- FCS 수정으로 90 백분위가 약 1/8–1/10, 최대값이 1/5–1/18로 줄었다.
- 그래도 90 s에 최대 1.33 km인 교전이 하나 남아 있다. 정책의 결정 경계에서 갈린 것으로 보인다. 정책 강건화로 이것을 줄이는 것이 다음 목표다.

## 2026-12-08 — 5단계: `bvr_dodge_robust` 미세조정 완료
- **실행 폴더**: `scripts/runs/2026-12-08_11-08-36_BVR_bvr_dodge_robust_F16_ppo_bvr_dodge_robust/`
  - 체크포인트: `episode_0`, `5`, `10`, `15`, `19`. 각각 `actor_latest.pt`, `critic_latest.pt`.
- **로그**: `robust/logs/train_bvr_dodge_robust.log`. 종료 코드 0. NaN이나 발산 없음.

| 업데이트 | 보상 | 미사일 명중률 | 피격(기체 비율) | 한계 이탈 | 9 g 초과 시간 | FPS |
|---|---|---|---|---|---|---|
| 기존 `bvr_dodge` 마지막(49) | 87.3 | 1.2% | 1.1% | 0 | 0.000 | 3,085 |
| robust 1 | 88.5 | 1.2% | 1.2% | 0 | 0.001 | 1,695 (CPU 평가와 경합) |
| robust 18 | 90.3 | 0.5% | 0.4% | 0 | 0.001 | 2,834 |
| robust 19 (마지막) | 89.1 | **0.5%** | **0.5%** | 0 | 0.001 | 2,872 |

- 회피 성능은 유지되고 약간 좋아졌다(명중률 1.2% → 0.5%).
- 9 g 초과 시간 비율은 0.001로, FCS를 바꾼 뒤부터 나타났다. 지켜볼 항목이다.
- **평가 시작**: 결정 민감도(GPU 500전), lag_f16 vs LAG 40전(plot3d, 영상, acmi 각 3), 두 쌍둥이.
  - 출력: `robust/results/robust_policy/`.
  - 로그: `robust/logs/decision_sensitivity_robust.log`, `eval_robust_cross.log`, `eval_robust_twin_jsbsim.log`, `eval_robust_twin_lag_f16.log`.

## 2026-12-08 — 6단계: `bvr_dodge_robust/19` 평가 결과
- 출력: `robust/results/robust_policy/`. 영상 3개, plot3d 3개, acmi 3개, 요약 txt와 png.
- 로그: `robust/logs/eval_robust_*.log`, `decision_sensitivity_robust.log`.

**교전 비교** (40전, seed 3, 위치 차 km)

| 조건 | 결과 일치 | 미사일 일치 | 발사 시각 차 90% | 중앙값 120 s / 180 s | 90 백분위 90 / 120 / 180 s | 최대 90 / 120 / 180 s |
|---|---|---|---|---|---|---|
| 기존 FCS + `bvr_dodge/49` (before) | 100% | 100% | 1.0 s | 0.30 / 0.51 | 1.07 / 1.35 / 1.84 | 6.94 / 2.07 / 6.15 |
| 수정 FCS + `bvr_dodge/49` | 100% | 100% | 0.0 s | 0.00 / 0.01 | 0.10 / 0.16 / 0.31 | 1.33 / 0.38 / 0.34 |
| **수정 FCS + `bvr_dodge_robust/19`** | 100% | 100% | 0.0 s | 0.00 / 0.01 | **0.03 / 0.04** / 0.50 | **0.72 / 0.23** / 1.22 |
| (참고) JSBSim twin, robust/19 | 100% | 100% | 0.0 s | 0.00 / 0.00 | 0.00 / 0.00 / 0.02 | 0.03 / 0.03 / 0.18 |
| (참고) lag_f16 twin, robust/19 | 100% | 100% | 0.0 s | 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.09 / 0.01 / 0.00 |

**결정 민감도** (500전)

| 정책 | 선택 바뀜 σ=0.001 / 0.01 / 0.03 | margin < 0.05 | margin < 0.2 | margin 중앙값 |
|---|---|---|---|---|
| `bvr_dodge/49` | 2.04 / 18.13 / 44.60% | 62.40% | 98.07% | 0.036 |
| `bvr_dodge_robust/19` | 2.15 / 18.04 / 42.96% | 45.51% | 85.31% | 0.058 |

**판정**
- 120 s까지는 더 좋아졌다. 결과, 미사일, 발사 시각은 100% 같다.
- 하지만 작은 교란에 선택이 바뀌는 비율은 그대로다(2%). 180 s에 1.22 km까지 벌어지는 교전이 하나 남았다.
- 20 업데이트, 엔트로피 1e-3의 미세조정으로는 결정 경계가 없어지지 않았다.
- 이유: 이 과제에서는 여러 선택이 실제로 똑같이 좋다(예: +30°와 +60° 모두 회피에 성공). 그래서 동률이 자연스럽다.

**다음 가설 H4: 결정 고정(hysteresis)**
- 이전 선택의 확률이 최선 선택보다 δ 이상 낮지 않으면 이전 선택을 유지한다. heading, climb, speed만 적용하고 발사는 제외한다.
- 동률 근처에서 미세한 차이로 선택이 왔다 갔다 하는 것을 구조적으로 막는다.
- 재학습이 필요 없다. LAG에서도 같은 규칙(`compare_fights.sticky_choices`)으로 똑같이 구현할 수 있다.

**도구 변경**
- `compare_fights.py`: `sticky_choices()`와 `--stick δ`를 추가했다. 파일 이름에 `_stick{δ}`를 붙여 덮어쓰기를 막는다.
- `decision_sensitivity.py`: `stick=`을 추가하고 회피 성능(명중률, 피격, 한계 이탈)도 출력한다.
- `robust/scripts/branch_scan.py`: 40전 전체에서 처음 갈린 결정과 그 직전의 위치 차·뱅크 차, 최대 위치 차를 찾는다.

**실행 중**
- δ = 0, 0.05, 0.1, 0.2 결정 민감도와 회피 성능: `robust/logs/decision_sensitivity_stick.log`.
- robust/19 40전 분기 스캔: `robust/logs/branch_scan_robust19_stick0.log`.

## 2026-12-08 — 7단계: 결정 고정(δ) 효과, 분기 스캔, 대기 모델 정밀화
**결정 고정 δ** (`decision_sensitivity.py`, GPU 500전)
- 결과: `robust/results/decision_sensitivity.txt`, `robust/logs/decision_sensitivity_stick.log`.

| 정책 | δ | 선택 바뀜 σ=0.001 / 0.01 / 0.03 | 명중률 | 피격 | 한계 이탈 |
|---|---|---|---|---|---|
| robust/19 | 0 | 2.15 / 18.04 / 42.96% | 0.34% | 0.33% | 0 |
| robust/19 | 0.05 | 1.71 / 15.20 / 36.61% | 0.42% | 0.40% | 0 |
| robust/19 | 0.1 | 1.40 / 12.45 / 30.80% | 0.51% | 0.49% | 0 |
| robust/19 | 0.2 | 0.86 / 8.04 / 20.93% | 0.66% | 0.63% | 0 |
| `bvr_dodge/49` | 0.1 | 1.01 / 9.47 / 24.87% | 1.60% | 1.52% | 0 |

- δ를 키우면 선택 바뀜이 최대 60% 줄지만 회피 성능이 조금 떨어진다(명중률 0.34% → 0.66%).
- 고정은 이전 선택만 보호한다. 다른 두 선택지끼리의 동률은 막지 못한다.

**분기 스캔** (`branch_scan.py`, robust/19, δ=0, 표 대기, 40전)
- 로그: `robust/logs/branch_scan_robust19_stick0.log`. 궤적: `robust/results/branch_scan_robust19_stick0.pkl`.
- 빨강의 결정이 한 번이라도 갈린 교전은 40전 중 10전이다. 이 10전이 100 m 이상 차이를 전부 차지한다.

| 교전 | 분기 시각 | 분기 직전 위치 차 | 직전 뱅크 차 | 최대 위치 차 |
|---|---|---|---|---|
| 0 | 89.2 s | 4.50 m | 0.438° | 1963 m |
| 29 | 26.2 s | 8.77 m | 0.190° | 1583 m |
| 1 | 5.2 s | 0.14 m | 0.104° | 1063 m |
| 17 | 60.2 s | 3.86 m | 0.000° | 515 m |
| 26 | 20.2 s | 0.21 m | 0.000° | 317 m |

- 나머지 분기 교전(21, 10, 23, 8, 24)은 18–209 m다.
- 결정이 한 번도 갈리지 않은 30전의 최대 위치 차는 61 m 이하다.
- 결론: 남은 큰 편차는 모두 정책 결정 분기다. 분기는 아주 작은 상태 차이(0.1–20 m, 0–0.4°)에서 일어난다.

**작은 상태 차이의 근원 조사** (`scratchpad/closed_loop_props.py`, 수정 FCS 폐루프, port vs JSBSim, 4대 30 s)
- `velocities/vc-kts`가 첫 스텝부터 8.5e-8 상대 차이를 보였다.
- 가설: 포트의 표준대기 표(10 ft 간격 선형보간) 오차, 약 1e-8.
- **대기 수식화**: `lag_f16.py`에 `_std_atmosphere_setup()`과 `_std_atmosphere()`를 추가했다. JSBSim `FGStandardAtmosphere`의 수식과 상수 그대로다(지오포텐셜 고도, 1976 온도층, 층별 감률 압력식, ρ = P/(R T)).
  - 기본값을 `atmosphere='formula'`로 했고, 이전 표 방식은 `'table'`로 남겼다.
  - 305개 고도에서 JSBSim과 비교한 최대 상대 차이

    | 방식 | T | P | ρ | a |
    |---|---|---|---|---|
    | 수식 | 2.6e-14 | 0 | 2.6e-14 | 1.3e-14 |
    | 표 | 1.1e-11 | 2.9e-8 | 2.9e-8 | 2.5e-10 |

- **그러나 폐루프 편차는 거의 그대로였다.** 10 s에 0.15 m, 표 방식은 0.14 m.
  - 다시 보니 남은 차이는 절대값으로 1e-12 수준의 반올림 차이다. 상대 차이가 커 보인 것은 작은 값으로 나눴기 때문이다.
  - 이 반올림 차이가 기동 중에 약 1.2/s 비율로 자란다.
  - 대기는 원인이 아니었다. 정밀화 자체는 유지한다.
- **반올림 바닥 측정을 준비했다.** 같은 lag_f16을 CPU와 GPU에서 돌려 연산 순서만 다른 쌍둥이를 만든다(`compare_fights.py --twin lag_f16 --nudge 0 --twin-device cuda`).
  - 필요 수정 1: `BVREnv`의 시작 조건 생성기를 CPU 생성기로 바꿨다. CUDA 생성기는 다른 난수열을 낸다. CPU 실행 결과는 바뀌지 않는다.
  - 필요 수정 2: `compare_fights.fight`가 장치와 무관하게 동작하게 했다.
  - 4전 스모크 테스트: 0.00 km 일치.
- 실행 중: 반올림 바닥(robust/19, 40전), 수식 대기의 분기 스캔.
  - 로그: `robust/logs/floor_cpu_vs_gpu_robust19.log`, `branch_scan_robust19_formula_atm.log`.

## 2026-12-08 — 8단계: 결정 일관성 학습 (`bvr_dodge_v2`)
**가설 H5**
- 결정 고정(δ)을 밖에서 씌우면 효과가 부분적이고 회피 성능이 줄어든다.
- 정책에게 직전 선택을 보여주고 바꾸는 데 작은 비용을 매기면, 비슷하게 좋은 선택지 사이에서는 지금 것을 유지하고 필요할 때만 바꾸는 법을 스스로 배운다. 특정 경기에 맞추는 조정이 아니라 일반적인 규칙이다.

**코드** (`envs/bvr_env.py`, 둘 다 기본값 off)
- `obs_prev_choice: true`: 관측 4개를 추가한다(직전 heading 오프셋 sin·cos, 상승각/20°, 속도/음속). 교전 시작 시에는 0이다. 관측 차원은 32 → 36이다.
- `reward_switch: -0.2`: 직전 결정 대비 바뀐 heading/climb/speed 선택지 하나당 −0.2.
  - 미사일 하나를 회피하면 +50이고, 300번의 결정마다 모두 바꿔도 최대 −180이다.
- 상태 `self.has_prev`를 리셋 시 False로, 결정 후 alive로 둔다.
- 스모크 테스트(GPU 8전): 관측 36차원, 시작 시 직전 선택 0, heading을 매번 바꾼 6결정 보상 합 −1.0(예상값과 일치).

**config**: `envs/configs/bvr_dodge_v2.yaml` = `bvr_dodge_robust.yaml`(FCS 수정, 관측 잡음 0.02) + 위 두 항목.

**학습**: `scripts/train_bvr_dodge_v2.sh`
- 처음부터 학습한다(관측 차원이 바뀌어 기존 망을 이어 쓸 수 없다). 3e7 step, 엔트로피 3e-3(기존 1e-2), 나머지는 `bvr_dodge`와 같다.
- 로그: `robust/logs/train_bvr_dodge_v2.log`.

## 2026-12-08 — 9단계: 원칙 재정립, 리워드 결합 점검, 연속 명령으로 전환
**사용자 원칙**(이 시점부터 최우선)
1. 목표는 전투 성능이 아니라 같은 정책을 넣었을 때 lag_f16과 LAG의 **기동·궤적 일치**다.
   - 지표: 120/180 s 위치 차, 분기 빈도와 크기.
2. **리워드 의존성을 최소화한다.** 나중에 전투 리워드를 바꿔도 일치도가 흔들리면 안 된다.

**결과 확인**
- 수식 대기에서 분기를 다시 스캔했다(`robust/logs/branch_scan_robust19_formula_atm.log`).
  - 분기 교전 11/40(표 대기에서는 10/40). 최대 편차 1963 / 1583 / 1063 m로 같다.
  - 대기 정밀화는 분기에 영향이 없다.
- 반올림 바닥(CPU vs GPU) 실행은 아직 끝나지 않았다. GPU를 학습과 나눠 쓰느라 느리다.

**리워드 결합 점검**
- 8단계의 `reward_switch`(선택 변경 −0.2)는 리워드 항이다.
- 나중에 전투 리워드의 크기가 바뀌면 이 항의 상대 비중도 바뀐다. 그러면 선택을 유지하려는 성향, 곧 기동 양상이 함께 바뀐다. 원칙 2와 충돌한다.
- 그래서 **`bvr_dodge_v2` 학습을 업데이트 1/50에서 중단했다.**
  - 프로세스를 kill했다.
  - 부분 실행 폴더 `scripts/runs/*_bvr_dodge_v2`와 로그 `robust/logs/train_bvr_dodge_v2.log`는 남겼다.
- `obs_prev_choice`와 `reward_switch` 코드는 기본값 off로 남겼다. 쓰지 않는다.

**근본 원인 재정의**
- 분기는 리워드 문제가 아니라 **이산 선택(argmax)의 불연속성** 때문이다.
- 동률 근처에서 1e-12 차이가 30° 명령 차이로 점프한다. 연속 명령이라면 정책 출력이 관측의 연속 함수다. 미세 차이는 미세한 명령 차이로만 이어지고, 수축하는 FCS(1단계)가 그것을 키우지 않는다.

**코드** (`envs/bvr_env.py`, 기본값은 이전 동작)
- `action_mode: continuous`: 행동 공간은 `Box(-1, 1, (4,))`다.
  - heading 오프셋 = a0 × 180°(적 방향 기준)
  - 상승각 = a1 × 20°
  - 속도 = 600 + (a2+1)/2 × 200 ft/s
  - 발사 = a3 > 0
- `scripted_action()`은 연속 모드에서 같은 규칙을 연속형으로 낸다(정면, 수평, 최고속, 사거리 내 발사).
- 연속 모드는 `obs_prev_choice`, `reward_switch`와 함께 쓸 수 없다(assert).

**도구**
- `compare_fights.py`: 연속 정책을 지원한다(결정적 평균 명령).
- `decision_sensitivity.py`: 두 모드에 공통인 **명령 수준** 지표로 바꿨다.
  - 관측 잡음 σ에서 명령이 heading 5°, 상승각 2°, 속도 20 ft/s를 넘게 바뀌는 결정의 비율.
  - 평균 최대 명령 변화량.

**config**: `envs/configs/bvr_dodge_cont.yaml`
- `bvr_dodge_robust.yaml`(FCS 수정, 관측 잡음 0.02)에 `action_mode: continuous`만 더했다.
- **리워드는 `bvr_dodge`와 완전히 같다.**
- 스모크 테스트(GPU 8전 30 step, 무작위 연속 행동): 유한값, 명령 범위 정상, 파랑 스크립트 속도 800 ft/s.

**학습**: `scripts/train_bvr_dodge_cont.sh`
- 처음부터 학습한다. 3e7 step, 엔트로피 1e-3. Gaussian에서는 엔트로피가 탐색 잡음의 크기만 유지하고 결정적 평균 명령을 평평하게 만들지 않는다.
- 로그: `robust/logs/train_bvr_dodge_cont.log`.

## 2026-12-08 — 10단계: 반올림 바닥과 계통 오차(knots 상수) 발견
**반올림 바닥** (`compare_fights.py bvr_dodge_robust bvr_dodge_robust/19 --fights 40 --twin lag_f16 --nudge 0 --twin-device cuda`)
- 결과: `robust/results/floor_cpu_vs_gpu/`, 로그 `robust/logs/floor_cpu_vs_gpu_robust19.log`.
- 같은 lag_f16을 CPU와 GPU에서 돌린 것으로, 연산 순서와 반올림만 다르다.
- **40전 모든 시점에서 중앙값, 90 백분위, 최대 모두 0.00 km.** 결과, 발사 70/70, 미사일 결과가 100% 같다.
- 해석: 순수 반올림 차이로는 분기가 생기지 않는다. 그런데 port vs JSBSim은 11/40 분기였다. 따라서 **반올림보다 큰 계통 차이가 남아 있다.**

**계통 차이 발견**
- 폐루프 프로퍼티 비교에서 `velocities/vc-kts`만 첫 스텝부터 8.5e-8 상대 차이였다. 다른 값들은 1e-12 이하였다.
- 원인: 포트는 `vcas / 1.6878098571011957`(정확한 knot 환산)을 썼다. JSBSim은 `fpstokts = 1/ktstofps`, `ktstofps = 1.68781`(FGJSBBase)이다.
- 영향: f16.xml의 `fcs/tef-pos-rad`는 `vc-kts lt 250`에서 TEF를 20°(0.349 rad) 전개한다. 두 시뮬레이터가 이 문턱을 다른 스텝에 넘으면 한쪽만 플랩이 튄다. 30k ft 근처 BVR 속도에서 250 KCAS는 흔하다.
- **수정**: `lag_f16.py`에서 `vcas * (1.0 / 1.68781)`. 폐루프 비교에서 vc-kts 차이가 사라졌다(1e-9 기준 목록에서 빠짐).
- 그 밖의 상수(lbtoslug, 표준중력 9.80665, fttom, 지구 상수)는 JSBSim과 같다.
- 확인 중: robust/19 40전 분기 스캔(knots 수정 후). 로그 `robust/logs/branch_scan_robust19_kts_fix.log`.

## 2026-12-08 — 11단계: knots 수정 효과, 잔여 차이 추적, parity 비교 실수 정정
**knots 수정 후 분기 스캔** (`robust/logs/branch_scan_robust19_kts_fix.log`)
- 11/40 분기로 수식 대기 스캔과 **모든 수치가 같다**(1963.3 / 1583.1 / 1062.8 m 등).
- 이 40전에서는 TEF 250 kt 문턱이 분기 원인이 아니었다. 수정은 맞으므로 유지한다. 첫 스텝 vc-kts 차이가 2.5e-5에서 1.1e-10으로 줄었다.

**한 스텝 단위 프로퍼티 비교** (`scratchpad/prop_diff_step.py`, 98개 프로퍼티)
- `aero/h_b-mac-ft`: 포트는 `alt / b`를 썼고, JSBSim은 `(DistanceAGL − (Tb2l·RPBody)_z) / b`다(FGAuxiliary).
  - JSBSim 식으로 바꿨다. 남은 차이 4e-6은 RP 부호나 정의 차이로 보이며 확인하지 않았다.
  - 이 값을 쓰는 것은 지면효과 표 `kCLge` 하나뿐이고, h/b ≥ 1.0(약 30 ft 이상)에서 1.0으로 평평하다. BVR 고도에서는 영향이 없다.
- 1스텝의 `fcs/g-load-*` 1% 차이: IC n-pilot 불일치(기존에 알려진 미해결 항목)가 피치 FBW 경로에 나타난 것이다. `fbw-override` 상태라 동역학에는 쓰이지 않고, 2스텝부터 사라진다.
- 나머지는 각속도와 자세의 절대 1e-13–1e-17 차이로, 반올림 수준이다.

**parity 비교 실수와 정정**
- `parity_lag_f16.py 30 cpu` 결과(30 s 50 ft)를 저장된 60 s 실행(30 s 0.38 ft)과 비교해 회귀로 오인했다.
  - atmosphere, knots, h_b-mac 변경을 하나씩, 그리고 모두 되돌려 시험했지만 모두 50 ft였다.
- 원인: 이 스크립트의 무작위 명령열은 실행 길이(SECONDS)에 따라 달라진다. 30 s 실행과 60 s 실행은 다른 비행이다. 예전 GPU 30 s 결과와 숫자가 똑같았던 것도 이 때문이다.
- 같은 조건(60 s, CPU)으로 다시 실행했다. 결과: `robust/results/parity_lag_f16_cpu_60s_after_fixes.txt`.

| t | 1 s | 10 s | 30 s | 60 s |
|---|---|---|---|---|
| 수정 전(저장본) | 7.47e-6 ft | 0.0281 | 0.380 | 10.15 |
| 수정 후 | 7.52e-6 ft | 0.0281 | 0.380 | 10.14 |

- **회귀 없음.** 교훈: parity는 같은 길이끼리만 비교한다.

**명령 수준 결정 민감도** (이산 정책 2개, 이후 연속 정책과 비교할 기준값)
- 결과: `robust/logs/command_sensitivity_discrete.log`.

| 정책 | 명령이 바뀌는 결정 σ=0.001 / 0.01 / 0.03 | 평균 최대 heading 변화 σ=0.001 / 0.01 / 0.03 | 명중률 |
|---|---|---|---|
| `bvr_dodge/49` | 2.07 / 18.14 / 44.43% | 0.98 / 8.98 / 24.96° | 0.99% |
| `bvr_dodge_robust/19` | 2.12 / 17.95 / 43.18% | 0.91 / 8.45 / 23.08° | 0.17% |

**`bvr_dodge_cont` 학습 상황** (업데이트 2/50)
- 보상 −60.8, 명중률 27%. 학습 초기라 회피를 아직 배우는 중이다.
- 이산 정책 학습 초기(업데이트 0–1, 명중률 45%)보다 빠르다.

## 2026-12-08 — 12단계: `bvr_dodge_cont` 학습 완료, 평가 스크립트 오류
**학습 결과** (`robust/logs/train_bvr_dodge_cont.log`, `scripts/runs/2026-12-08_13-36-47_BVR_bvr_dodge_cont_F16_ppo_bvr_dodge_cont/`, episode 0/10/20/30/40/49)
- 3e7 스텝, 3,521 FPS(약 2.4 h). 보상은 `bvr_dodge`와 같다.

| 업데이트 | 0 | 10 | 20 | 30 | 40 | 49 |
|---|---|---|---|---|---|---|
| 평균 보상 | −94.3 | −11.1 | 33.9 | 55.5 | 64.8 | 68.6 |
| 명중률(blue 미사일) | 32.7% | 17.6% | 7.9% | 5.3% | 3.4% | 3.4% |

- 참고: 이산 `bvr_dodge` 최종은 보상 87.3, 명중률 1.2%. 연속 정책은 회피 성능이 조금 낮다. 다만 이 작업의 목표는 궤적 일치이며 성능이 아니다.

**평가 1차 실행 실패와 원인**
- `compare_fights.py`와 `decision_sensitivity.py`가 `env.action_space.nvec`를 무조건 읽는다. 연속 모드의 `Box`에는 없어 6개 평가 모두 `AttributeError`로 시작 직후 종료했다. 결과 파일은 생성되지 않았다.
- 수정: 연속 모드에서는 `nvec`/`heads`를 `None`으로 둔다(이산 경로에서만 쓰인다). 같은 명령으로 다시 실행.
- `branch_scan.py` 연속 대응: 분기는 red 명령이 heading 5° / climb 2° / speed 20 ft/s 이상 차이 나는 첫 결정이다(decision_sensitivity와 같은 문턱). 전체 최대 명령 차이도 출력한다.

## 2026-12-08 — 13단계: 연속 정책 `bvr_dodge_cont/49` 평가 — 실패(음성 결과)와 원인
**명령** (`nvec` 수정 후 재실행, 로그 `robust/logs/`)
- `compare_fights.py bvr_dodge_cont bvr_dodge_cont/49 --fights 40 --plot3d 3 --video 3 --acmi 3 --out-dir robust/results/cont_policy aircraft_model=lag_f16` → `eval_cont_cross.log`
- `... --twin jsbsim --nudge 0.001` → `eval_cont_twin_jsbsim.log`; `--twin lag_f16 --nudge 0.001` → `eval_cont_twin_lag_f16.log`
- `... --twin lag_f16 --nudge 0 --twin-device cuda` → `floor_cpu_vs_gpu_cont.log`
- `branch_scan.py bvr_dodge_cont bvr_dodge_cont/49 robust/results/branch_scan_cont49.pkl` → `branch_scan_cont49.log`
- `decision_sensitivity.py bvr_dodge_cont bvr_dodge_cont/49 fights=500` → `command_sensitivity_cont.log`

**위치 차이 (km), 40전, 중앙값 / 90 백분위 / 최대**

| 비교 | 120 s | 180 s |
|---|---|---|
| 이산 `robust/19`: lag_f16 vs LAG | 0.00 / 0.04 / 0.23 | 0.01 / 0.50 / 1.22 |
| 이산 `robust/19`: JSBSim 쌍둥이 | 0.00 / 0.00 / 0.03 | 0.00 / 0.02 / 0.18 |
| **연속 `cont/49`: lag_f16 vs LAG** | 0.35 / 3.46 / 6.37 | 0.89 / 5.55 / 10.28 |
| 연속: JSBSim 쌍둥이(+0.001 ft/s) | 0.30 / 1.94 / 2.82 | 0.92 / 3.67 / 4.56 |
| 연속: lag_f16 쌍둥이(+0.001 ft/s) | 0.11 / 2.30 / 7.05 | 0.32 / 3.46 / 11.76 |
| 연속: CPU vs GPU(같은 시작, 반올림만) | 0.21 / 2.48 / 8.05 | 0.32 / 3.94 / 12.93 |

- 승패 100% 같음, 발사 68/68, 미사일 결과 100% 같음(JSBSim 쌍둥이는 승패 98%, 미사일 결과 99%).
- 분기(red 명령이 heading 5°/climb 2°/speed 20 ft/s 이상 차이): **35/40전**(이산 robust/19는 10/40). 첫 분기는 대부분 8–40 s, 그때 위치 차이 0.3–30 m.
- 명령 민감도(σ = 0.001 / 0.01 / 0.03): 명령이 바뀌는 결정 0.42 / **52.51** / 87.50% (이산 2.1 / 18 / 43%). 평균 최대 heading 변화 0.77 / 7.72 / 22.99°.
- 성능: 명중률 0.73%(500전, 결정론적).

**해석**
- 시뮬레이터 불일치가 아니다. lag_f16 vs LAG 차이가 같은 시뮬레이터 쌍둥이와 CPU/GPU 반올림 차이와 같은 크기다. 이 정책에서는 1e-13 크기의 반올림만으로도 km 단위로 갈라진다.
- 원인은 정책의 폐루프 이득이다. 연속 정책은 모든 작은 관측 차이를 명령에 그대로 전달한다. 결정마다 명령이 크게 바뀌고(예: fight 4 climb 0.715 → −0.311), 출력이 자주 포화된다(climb 5 백분위 −0.997). 몇 m의 위치 차이가 2–4° 명령 차이가 되고, 이것이 다시 궤적 차이를 키운다.
- 이산 정책은 반대다. 동률 근처가 아니면 작은 관측 차이가 같은 옵션으로 반올림되어 이득이 0이다. 그래서 바닥이 0.00이었다.
- σ = 0.001에서는 연속이 덜 바뀐다(0.42%). 그러나 σ = 0.01에서는 52%로 훨씬 많이 바뀐다. 국소 기울기가 크다는 뜻이다.
- **결론**: 연속 명령만으로는 개선되지 않고 오히려 악화된다. 연속 정책을 쓰려면 정책의 관측→명령 이득(Lipschitz)을 낮춰야 한다.
- 지표 수정: `branch_scan.py` 연속 모드의 heading 차이에 wrap이 빠져 최대 356°로 나왔다(+179°와 −179°는 2° 차이). 수정했다. 분기 판정에 미치는 영향은 이 결과 이후 재스캔 때 반영한다.

**다음 실험: CAPS 미세조정** (보상과 환경 불변, PPO 손실에만 매끄러움 항 추가)
- `scripts/train_bvr_dodge_cont_caps_s.sh`: spatial 1.0, σ 0.02(관측 노이즈와 같은 크기).
- `scripts/train_bvr_dodge_cont_caps_st.sh`: spatial 1.0, σ 0.02, temporal 0.1.
- 공통: cont/49에서 시작, lr 1e-4, 1.2e7 스텝(20 업데이트), checkpoint 5마다. 두 개를 GPU에서 동시에 학습한다.
- 로그: `robust/logs/train_bvr_dodge_cont_caps_{s,st}.log`.
- 판정 기준: 연속 바닥(CPU vs GPU)과 쌍둥이 90 백분위가 이산 수준(< 0.1 km, 120 s)으로 내려가는지. 그다음 lag_f16 vs LAG.

## 2026-12-08 — 14단계: 연속 명령 양자화(평가 전용 시험)
- `compare_fights.py`에 `--quantize h,c,v`를 추가했다. 연속 정책의 heading·climb·speed 명령을 격자(deg, deg, ft/s)로 반올림한다. 결과: `robust/results/cont_policy/quantize/`, 로그 `robust/logs/*_q*.log`.

| `cont/49` 120 s 90 백분위 / 최대 (km) | 양자화 없음 | 15°/5°/50 | 5°/1°/10 | 2°/0.5°/5 |
|---|---|---|---|---|
| CPU vs GPU 바닥 | 2.48 / 8.05 | 0.19 / 2.86 | 0.09 / 1.72 | 0.01 / 0.16 |
| JSBSim 쌍둥이 | 1.94 / 2.82 | – | 0.79 / 1.57 | – |
| lag_f16 vs LAG | 3.46 / 6.37 | – | 0.79 / 7.23 | – |

- 양자화는 바닥을 크게 낮추지만(동률 근처가 아니면 같은 격자 값), 이산 `robust/19`(lag_f16 vs LAG 0.04 km)보다 여전히 나쁘다. 격자가 촘촘할수록 바닥이 낮았다(분기 하나가 만드는 명령 차이가 작다).
- 결론: 정책의 이득 자체를 낮춰야 한다(CAPS 진행 중). 양자화는 그 위에 얹을 수 있는 보조 수단이다.

## 2026-12-08 — 15단계: IC 가속도 잔류 버그 발견과 수정 (시뮬레이터 일치 문제)
**발견 경로**
- `robust/19` 분기 스캔 pkl에서 0.2 s 첫 프레임에 이미 red 5e-6 m 차이가 있었다. 1e-6 ft/s 쌍둥이 기준(6e-8 m)보다 100배 크다.
- 새 도구 `robust/scripts/step_trace.py`: 같은 싸움을 lag_f16과 JSBSim으로 돌리며, 1/60 s 모델 스텝마다 FCS 명령과 float64 상태를 기록한다.
  - 결과(수정 전): **step 0에서 명령이 같은데 vt가 1.4e-4 ft/s 다르다.** red와 blue 모두 같다. 2 s 뒤 alt 2.6e-3 ft, p 3.5e-4 rad/s 차이.
- 리셋 직후 상태 비교: 승강타 위치가 포트 0.2006° / 0.1961°, JSBSim은 두 기체 모두 0.15004°였다.
  - 원인 속성: `fcs/g-load-corrected`(포트 −1.337, JSBSim −1). f16.xml에서 `g-load-corrected = n-pilot-z-norm − cosθ·cosφ`.
- JSBSim 소스(`FGFDMExec::RunIC` → `Initialize` → `Run()` 두 번)를 확인했다.
  - 모델 순서가 FCS → FGAuxiliary → … → FGAccelerations다. 2번째 패스의 FCS는 1번째 패스 Auxiliary의 n-pilot을 본다.
  - 1번째 패스 Auxiliary는 아직 계산되지 않은 가속도(새 FGFDMExec이므로 0)로 n-pilot = 0을 낸다. 그래서 −1이다.
- **포트 버그**: `LAGF16.reset()`이 `body_accel`, `pqridot`(그리고 `uvwidot`, `uvwdot`)를 초기화하지 않았다. 1번째 IC 패스의 Auxiliary가 **이전 실행(이전 싸움이나 이전 reset)의 가속도**로 n-pilot을 계산했다.
  - LAG는 에피소드마다 새 FGFDMExec을 만들므로 0이 맞다.
  - 기존 문서의 "알려진 IC n-pilot 불일치"가 바로 이것이었다. 상태에 영향이 없다고 판단했지만 틀렸다. 승강타 초기 위치가 달라져 첫 스텝부터 1e-4 ft/s, q 1e-4 rad/s의 섭동을 만든다.
  - 학습 중에도 한 싸움이 끝나고 재시작하면 직전 싸움의 가속도가 새 싸움의 초기 승강타를 바꿨다(작은 무작위 초기 과도).

**수정** (`envs/models/lag_f16.py` `reset()`; 수정 전 파일 백업: `scratchpad/lag_f16_before_ic_accel_fix.py`)
- `self.pqridot[idx], self.uvwidot[idx], self.body_accel[idx], self.uvwdot[idx] = 0`.

**효과** (step_trace, fight 1 red, 2 s)

| | step 0 vt | 2 s 후 최대 상태 차이 |
|---|---|---|
| 수정 전 | 1.4e-4 ft/s | 2.6e-3 ft (alt), p 3.5e-4 rad/s |
| 수정 후 | 2.6e-10 ft/s | 6.5e-8 ft (north), p 5e-9 rad/s |

- 5자릿수 개선.
- 남은 차이: 리셋 직후 n-pilot 출력값(−0.304 vs −0.317)이 아직 다르다. 상태와 명령에는 영향이 없다(step 0 상태 1e-9 이하). 위치 변환(pymap3d vs 포트 ECEF)의 1e-8 ft 수준 차이도 남아 있다.
- 진행 중인 CAPS 학습 두 개는 수정 전 코드로 시작했다(파이썬이 시작 때 모듈을 읽음). 차이는 IC 과도뿐이라 학습 결과의 의미는 같다.
- 재평가(40전): `robust/logs/eval_{robust19,dodge49,cont49}_cross_ic_fix.log`, `branch_scan_robust19_ic_fix.log`.

## 2026-12-08 — 16단계: 15단계 재평가, 두 번째 IC 버그(연료 유량) 발견과 수정
**15단계(IC 가속도) 후 40전** (`robust/logs/eval_*_cross_ic_fix.log`, `branch_scan_robust19_ic_fix.log`)
- `robust/19` lag_f16 vs LAG, 120 s 중앙값 / 90 백분위 / 최대: 0.01 / 0.18 / 0.33 km (이전 0.00 / 0.04 / 0.23). 180 s: 0.18 / 0.73 / 1.21 km.
- 분기 9/40(이전 10). 분기 없는 싸움의 최대 차이는 대부분 0.0–0.5 m(이전 1–3 m)로 줄었다.
- 분기하는 싸움이 바뀌었다. fight 1(1063 m)과 17(515 m)은 0.1 m와 0.0 m가 됐다. 대신 21, 13, 33이 새로 분기했다.
- 통계는 개선되지 않았다. 동률 근처 결정은 남은 미세 차이에도 뒤집히며, 어느 싸움이 뒤집히는지만 바뀐다.
- `bvr_dodge/49`: 120 s 0.15 / 0.79 / 1.49 km. `cont/49`: 0.06 / 0.72 / 2.61 km.

**step_trace fight 29 (15 s)**: 첫 1 s에 이미 명령 차이 5e-7, p 차이 4e-7 rad/s. step 2에서 p 차이가 400,000배로 뛴다(명령 차이 3e-11인데 상태가 상대 1e-7 수준으로 다름).
- `scratchpad/prop_diff_replay.py`: 기록된 명령을 두 모델에 개방루프로 넣고 버스 전체를 비교했다. step 1에 `moments/m-aero-lbsft` 상대 7e-7 차이.
- `scratchpad/mass_thrust_diff.py`: **연료 소모가 다르다.** step 0에서 탱크당 포트 0.00199 lb, JSBSim 0.00289 lb. 그래서 무게와 CG가 상대 1e-7 차이 나고, 모멘트가 달라진다.
- 원인: LAG(JSBSim 래퍼)는 `run_ic()` 뒤 `propulsion.get_steady_state()`를 부른다(FGPropulsion::GetSteadyState). 엔진을 0.5 s 스텝으로 추력이 안정될 때까지 돌려 연료 유량이 `max(thrust×TSFC, IdleFF)` = 1164.6 pph로 시작한다. 포트는 IdleFF 757.6 pph로 시작했다.

**수정** (`envs/models/lag_f16.py` `_evaluate`의 IC 분기; 백업 `scratchpad/lag_f16_before_ic_fuel_fix.py`)
- IC에서 `fuel_flow = max(thrust × tsfc, idle_ff)`.
- 결과: 탱크 잔량이 매 스텝 비트 단위로 같다(1499.9971113224394). m-aero 차이 상대 7e-7 → 2e-12.

**step_trace fight 29, 두 수정 후** (red, 초당 최대 상태 차이, 각도 mrad)

| 구간 | 0–1 s | 4–5 s | 8–9 s | 9–10 s |
|---|---|---|---|---|
| IC 가속도 수정만 | 4.2e-4 | 3.7e-3 | 0.39 | 34.7 |
| + 연료 수정 | 1.4e-6 | 2.0e-5 | 2.6e-4 | 0.022 |

- 300–1000배 개선. 9–10 s의 급증은 큰 롤 반전(+47° → −55°, 에일러론 명령 포화, 음의 받음각) 동안 폐루프가 증폭하는 구간이다.

**남은 IC 차이(미해결)**
- 리셋 직후 n-pilot이 다르다(x −0.0500 vs −0.0518, z −0.1718 vs −0.1797). step 0의 `g-load-corrected`와 요 댐퍼(측방 n-pilot)를 통해 러더에 상대 1e-9 차이를 낸다.
- 분석: RunIC 2번째 패스의 힘과 모멘트는 포트와 JSBSim이 1e-12 이내로 같다. n-pilot은 1번째 패스 가속도에서 나온다. 두 성분 모두를 설명하는 단일 q̇는 JSBSim −0.06205 rad/s², 포트 −0.08320(포트는 1, 2 패스가 같다).
  - JSBSim 1번째 패스의 피칭 모멘트가 약 1,200 lbft 다르다는 뜻이다.
- 가설 시험(`scratchpad/ic_hypo2.py`): 1번째 패스 승강타 0은 같은 방향으로 약 2/3만큼 움직인다. LEF와 스피드브레이크는 무관하다. 원인은 아직 모른다.

## 2026-12-08 — 17단계: 세 번째, 네 번째 IC 버그(탱크 관성의 CG, 미분 이력) 수정
**IC n-pilot 불일치 원인 규명**
- `scratchpad/ic_forces.py`: JSBSim은 `run_ic()` 직후 q̇(2번째 패스)가 포트와 같다(−0.0831954). 추가로 적분 정지 상태의 3번째 패스를 돌리면 n-pilot이 포트 값과 정확히 같아진다. 따라서 **JSBSim 1번째 패스만 다르다.**
- JSBSim 소스: `FGFDMExec::LoadInputs(eMassBalance)`에서 `in.TankInertia = Propulsion->CalculateTankInertias()`. 이 계산은 `MassBalance::GetPointmassInertia`(현재 `vXYZcg`를 쓰는 StructuralToBody)를 MassBalance::Run **전에** 부른다.
  - 그래서 탱크의 평행축 항은 직전 평가의 CG를 기준으로 한다. 새 FGFDMExec의 1번째 패스에서는 CG = 0(구조 원점)이다. 탱크가 원점에서 약 190 in 떨어져 있어 Iyy가 커지고 |q̇|가 작아진다(−0.062).
- **수정 1** (`lag_f16.py`; 백업 `scratchpad/lag_f16_before_tank_inertia_fix.py`): `self.cg_last`(직전 평가 CG, 리셋 시 0)를 두고 탱크 관성 항만 이것을 기준으로 계산한다. 정상 비행에서도 JSBSim과 같이 한 스텝 늦은 CG를 쓴다.
  - 결과: IC 직후 n-pilot x −0.05183859397499542(JSBSim …5051826), z −0.17974511604778518(JSBSim …4783686). 1e-13으로 일치.
- **수정 2**: FGPropagate는 Run의 첫 모델이라 입력이 직전 패스에서 로드된다. 그래서 RunIC 뒤 `InitializeDerivatives()`의 AB2 이력은 **1번째 패스** 가속도다. 포트는 2번째 패스 값을 넣고 있었다. 1번째 패스의 `pqridot`, `uvwidot`를 이력으로 쓰도록 고쳤다.
  - 결과: step 0 직후 u 차이 2e-10 ft/s, 모든 버스 속성 상대 차이 ≤ 2.3e-12.

**남은 차이(미해결)**
- step 0 → 1 적분에서 u가 7.7e-8 ft/s(상대 1.3e-10) 벌어진다. 몸체축 가속도(udot, vdot, wdot)는 12자리까지 같다.
- 관성계 가속도를 JSBSim이 속성으로 노출하지 않아 거기서 멈췄다. 후보: 관성계 변환(Tb2i), J2 중력, 지구 자전각.
- 수정 전 1e-4 ft/s(step 0)와 비교하면 6자릿수 작다.

## 2026-12-08 — 18단계: 다섯 번째 버그(쿼터니언 정규화 문턱) 수정 — 남은 차이가 반올림 수준이 됨
- 17단계의 step 1 u 차이(7.7e-8 ft/s): JSBSim의 `velocities/eci-{x,y,z}-fps`, `position/eci-*`, `position/epa-rad`와 비교하니 ECI 속도는 1e-13까지 같았다. 몸체축 u만 다르다. 회전이 아니라 Ti2b의 **크기** 오차(1.3e-10)다.
- JSBSim `FGQuaternion::Normalize`: `if (norm == 0.0 || fabs(norm - 1.000) < 1e-10) return;`. |q|가 1에서 1e-10 이내면 정규화하지 않는다. `GetT`도 정규화 없이 성분으로 행렬을 만든다. 포트는 매 스텝 무조건 정규화했다.
- **수정** (`lag_f16.py` `step()`; 백업 `scratchpad/lag_f16_before_quat_norm_fix.py`): 같은 1e-10 문턱을 적용한다.
- 결과(개방루프 재생, fight 29 red의 명령): step 0–5 모든 버스 속성 상대 차이 ≤ 1e-11(남은 것은 v-fps 절대 7e-14, psi 1e-11 = atan2 반올림). u는 표시된 모든 자리(606.67774452688)가 같다.

**step_trace fight 29 red, 단계별 (초당 최대 상태 차이, 각도 mrad)**

| 구간 | 원래 | + IC 가속도 | + 연료 | + 탱크 관성·이력·쿼터니언 |
|---|---|---|---|---|
| 0–1 s | – | 4.2e-4 | 1.4e-6 | **4.3e-8** |
| 8–9 s | – | 0.39 | 2.6e-4 | **4.3e-8** |
| 9–10 s | – | 34.7 | 0.022 | **3.3e-6** |
| 14–15 s | – | 15.3 | 8.3e-3 | **1.3e-6** |
| 명령 차이 9–10 s | – | 1.7e-2 | 2.4e-5 | **3.6e-9** |

- 9–10 s 기준 약 1e7배 개선. 명령 차이는 이제 1e-9–1e-12다.

## 2026-12-08 — 19단계: 모든 수정(15–18단계) 후 40전 재평가
- 명령: `compare_fights.py <config> <pilot> --fights 40 --out-dir robust/results/all_ic_fixes/<name> aircraft_model=lag_f16`(robust19는 plot3d/video/acmi 3, dodge49는 plot3d/video 3)와 `branch_scan.py`.
- 로그: `robust/logs/eval_{robust19,dodge49,cont49}_cross_all_fixes.log`, `branch_scan_{robust19,dodge49}_all_fixes.log`.
- 중간 단계(연료+가속도 수정만)의 평가 3개(`*_ic_fuel_fix`)는 이 단계로 대체되어 도중에 중단했다. 결과 파일은 만들어지지 않았다(삭제한 파일 없음).

**lag_f16 vs LAG 위치 차이 (km), 40전, 중앙값 / 90 백분위 / 최대**

| 정책 | 시점 | 수정 전 | 모든 수정 후 |
|---|---|---|---|
| `robust/19` | 60 s | 0.00 / 0.02 / 0.69 | 0.00 / 0.00 / **0.00** |
| | 90 s | 0.00 / 0.03 / 0.72 | 0.00 / 0.00 / **0.03** |
| | 120 s | 0.00 / 0.04 / 0.23 | 0.00 / 0.05 / 0.24 |
| | 180 s | 0.01 / 0.50 / 1.22 | 0.03 / 0.50 / 1.22 |
| `bvr_dodge/49` (구 FCS 설정) | 120 s | 0.15 / 0.79 / 1.49 (IC 가속도 수정만) | 0.00 / 0.28 / 1.64 |
| | 180 s | – | 0.06 / 0.74 / 5.67 |
| `cont/49` | 120 s | 0.35 / 3.46 / 6.37 | 0.03 / 0.39 / 1.31 |
| | 180 s | 0.89 / 5.55 / 10.28 | 0.18 / 0.68 / 1.29 |

- 모든 정책에서 승패 100% 같음, 발사 시각 차이 90 백분위 0–1 s.
- **분기한 싸움 수**: `robust/19` 10–11 → **4**/40(0, 31, 21, 24). `bvr_dodge/49` 8/40(21, 23, 2, 0, 13, 31, 38, 14).
- `robust/19` 분기 없는 싸움의 최대 차이: fight 13 61.7 m, 나머지 ≤ 8.4 m.
- 이상점: `robust/19` fight 0은 89.2 s 분기 직전 차이(1.92 m, bank 0.392°)가 15단계 이전과 **정확히 같다**. IC와 무관한 별도 메커니즘이 있다는 뜻이다. `step_trace.py` 90 s로 추적 중(`robust/logs/step_trace_robust19_fight{0,13}_90s.log`).

## 2026-12-08 — 20단계: 여섯 번째 버그 — 다른 싸움의 재시작이 모든 기체의 FCS를 두 스텝 더 돌림 (학습에도 영향)
**발견**
- `step_trace.py` 90 s(fight 0, 13): 두 싸움 모두 **정확히 같은 스텝 3361(56.02 s)**에서 차이가 약 360,000배 뛰었다.
- `target_trace.py`(새 도구): 결정마다 autopilot 목표(heading, climb, speed)와 float32 위치를 본다. 56 s까지 lag_f16과 LAG가 **완전히 같았다.** 따라서 bearing의 float32 경로가 원인이 아니다.
- `scratchpad/prop_diff_window.py`(개방루프 재생): 3359–3362 구간 모든 속성 차이가 1e-10 이하다. 특이점이 없다.
- 폐루프 기록의 스텝 3360: 명령은 같은데(1e-13) **포트의 액추에이터가 한 스텝에 3배 움직였다.** fight 13의 LEF가 0.4167°(정상 0.1389°/스텝)를 움직였고, fight 0의 러더는 0.071° 차이가 났다.
- 원인: 56 s에 이 40전 중 어떤 싸움이 끝나 재시작됐다. `LAGF16.reset(mask)`는 RunIC를 흉내 내 `_evaluate(ic=True)`를 두 번 부르는데, 그 안의 FCS 채널(Kinematic, PID)이 **mask와 무관하게 모든 기체에 대해** 돌았다.
  - 그래서 다른 기체들의 액추에이터와 적분기가 두 스텝 더 진행됐다. 보조값(n-pilot 등)도 한 스텝 앞선 가속도로 다시 계산됐다.
  - JSBSim(LAG)은 기체마다 별도 FGFDMExec이라 영향이 없다.
- **학습에 미치는 영향**: 4,000전 배치에서는 결정마다 수십 개 싸움이 재시작한다. 따라서 학습 중 거의 매 결정(1 s)마다 모든 기체의 FCS가 두 스텝 '걷어차였다'. 지금까지의 정책(`bvr_dodge`, `robust`, `cont`, 진행 중인 CAPS 두 개)은 모두 이 버그가 있는 포트로 학습됐다.

**수정** (`lag_f16.py`; 백업 `scratchpad/lag_f16_before_partial_ic_fcs_fix.py`)
- `reset()`에서 mask가 일부일 때만 기체별 상태 전체를 스냅샷한다(`_per_aircraft`/`_snapshot`/`_restore`: 속성, 버스, FCS 컴포넌트 상태). IC 계산 후 mask 밖 기체를 되돌린다.
- 검증: 같은 포트 두 개 중 하나만 100 스텝째에 기체 0을 재시작했을 때, 나머지 기체의 100 스텝 뒤 상태 차이 9.3e-4 → **0.0**(비트 단위 동일).
- 전체 리셋(mask 전부)은 기존 경로 그대로다(IC n-pilot 일치 유지).
- 재평가: `robust/logs/*_all_fixes_v2.log`, `step_trace_robust19_fight0_90s_v2.log`, 결과 `robust/results/all_fixes_v2/`.

## 2026-12-08 — 21단계: 여섯 가지 수정 후 재평가 (v2) → `robust/19`는 180 s까지 0.00 km
- 명령: 20단계의 재평가 묶음(`bi8ldxkje`). 세션이 끝나면서 셸 작업은 '중단'으로 표시됐다. 하지만 세 결과 파일(`results/all_fixes_v2/*/compare_fights_*.txt`)은 끝까지 쓰여 있었다. 분기 스캔 두 개는 시작만 하고 비어 있어서 `*_all_fixes_v2b.log`로 다시 돌렸다(기존 파일은 덮어쓰지 않음).
- `step_trace` fight 0, 90 s(`logs/step_trace_robust19_fight0_90s_v2.log`): 56 s의 점프가 **사라졌다**. 90 s까지 가중 차이가 1e-7 수준이고, 30배 이상 뛴 스텝이 없다. 명령 차이는 1e-11 이하다.

위치 차이(km): 중앙값 / 90 백분위 / 최대. 40전, seed 3, lag_f16(GPU 포트) vs LAG(JSBSim).

| 정책 | 시각 | 수정 전(원래) | IC 수정 5개(v1) | + 부분 리셋 수정(v2) |
|---|---|---|---|---|
| `robust/19` | 120 s | 0.00 / 0.04 / 0.23 | 0.00 / 0.05 / 0.24 | **0.00 / 0.00 / 0.00** |
| | 180 s | 0.01 / 0.50 / 1.22 | 0.03 / 0.50 / 1.22 | **0.00 / 0.00 / 0.00** |
| `bvr_dodge/49` | 120 s | 0.15 / 0.79 / 1.49 | 0.00 / 0.28 / 1.64 | 0.00 / 0.23 / 1.88 |
| | 180 s | – | 0.06 / 0.74 / 5.67 | 0.03 / 0.49 / 5.86 |
| `cont/49` | 120 s | 0.35 / 3.46 / 6.37 | 0.03 / 0.39 / 1.31 | **0.00 / 0.00 / 0.09** |
| | 180 s | 0.89 / 5.55 / 10.28 | 0.18 / 0.68 / 1.29 | **0.00 / 0.07 / 0.39** |

- 세 정책 모두 승패 100% 같고, 발사 수(70/70, 68/68, 68/68)와 발사 시각(차이 0.0 s), 명중 여부도 100% 같다.
- 해석:
  - `robust/19`(float64 FCS 측정 + 관측 잡음 학습): 비트 수준에 가까운 일치. 위치 차이가 180 s까지 10 m 미만이다(표에 0.00으로 표시).
  - 연속 정책 `cont/49`는 '명령 민감도가 커서 안 된다'고 결론 내렸었다(13–15단계). 그런데 시뮬레이터가 같아지자 120 s 90 백분위가 3.46 → 0.00 km가 됐다. **정책의 민감도는 차이를 증폭할 뿐이고, 차이의 원천은 포트의 버그였다.**
  - `bvr_dodge/49`는 robust 설정(float64 FCS 측정) 이전의 FCS 설정을 쓴다. float32 g 루프 잡음(약 1e-4 g)이 남아 있어 일부 싸움이 분기한다. 분기 스캔: `logs/branch_scan_dodge49_all_fixes_v2b.log`.
- 결론: lag_f16 ↔ LAG의 시뮬레이터 차이는 사실상 0이다. 남은 차이는 robust FCS 설정을 쓰지 않는 구 설정(`bvr_dodge`)에만 있다.

## 2026-12-08 — 22단계: selfplay 확장 — `bvr_selfplay_robust` 학습 시작
- 새 설정 `envs/configs/bvr_selfplay_robust.yaml`: `bvr_selfplay.yaml`을 복사하고 robust 설정 두 가지(`fcs_params: {measure_float64: true, nz_tau: 0.05}`, `obs_noise_std: 0.02`)를 붙였다. 보상은 bvr_selfplay와 같다(보상 변경 없음).
- 새 스크립트 `scripts/train_bvr_selfplay_robust.sh`: `robust/19`에서 시작한다(관측·행동 공간 동일). lr 3e-4, entropy 3e-3(발사 헤드는 dodge에서 보상을 받은 적이 없음), 6e7 스텝 = 100 업데이트, 10마다 저장.
- 수정된 포트(여섯 가지 수정 포함)로 학습하는 첫 정책이다.
- 로그: `robust/logs/train_bvr_selfplay_robust.log`. 첫 업데이트: 보상 −75.6, 발사 4.0/기체(초기에 다 쏨), 명중률 0.1%, 업데이트당 약 3분.

## 2026-12-09 — 23단계: v2 분기 스캔 + selfplay_robust 학습 결과
**분기 스캔(v2, 40전)**: `logs/branch_scan_{dodge49,cont49}_all_fixes_v2b.log`, `results/all_fixes_v2/branch_scan_*.pkl`
- `bvr_dodge/49`(구 FCS): 분기 7/40(v1 8/40). 분기 직전 차이는 1–113 m, bank 0.007–0.4°다. 이 정책은 float32 g 루프 잡음이 남아 있는 구 설정이다. 분기 없는 33전의 최대 차이는 1.7 m 이하다.
- `cont/49`: 분기 3/40(v1 이전 35/40). 분기 시각은 114, 173, 204 s다. 분기 없는 37전의 최대 차이는 0.0 m다.

**`bvr_selfplay_robust` 학습**(6e7, 약 4.7 h, `runs/2026-12-08_18-41-47_BVR_bvr_selfplay_robust_F16_ppo_bvr_selfplay_robust`, ep 0–99)
- 업데이트별 경과(시간 초과 비율 / 기체당 발사 / 명중률 / 발사 거리):
  - 0: 0.00 / 4.0 / 0.1% / 57 km (시작하자마자 다 쏨)
  - 10: 0.73 / 3.3 / 0% / 49 km
  - 20–50: 1.00 / 0.00–0.01 / 0% (**발사 안 함으로 붕괴**)
  - 60: 0.90 / 0.17 / 40% / 6 km (근거리 사격 발견)
  - 70: 0.96 / 0.09 / 28% / 23 km
  - 80–90: 다시 발사 안 함
  - 99: 0.97 / 0.04 / 74% / 14 km
- 해석: 대칭 selfplay에서 발사 −10 보상과 초기의 무의미한 원거리 발사(명중 0)가 겹쳐 '쏘지 않기' 평형으로 갔다. 근거리 사격을 잠깐 찾았다가 상대도 같이 바뀌면서 다시 잃는 진동이 보인다(selfplay의 전형적 순환).
- 정합(주 목표) 평가: `compare_fights bvr_selfplay_robust/{99,60}` 40전 → `results/selfplay_robust/ep{99,60}/`, `logs/eval_selfplay_robust{99,60}.log`.

## 2026-12-09 — 24단계: selfplay 평가 실수와 재평가
- 처음 `compare_fights bvr_selfplay_robust/{99,60}`(`results/selfplay_robust/ep{99,60}/`)는 30 s에서 0.6 km 차이가 났다.
- 원인은 **내 명령 실수**다. `compare_fights.fight('nlplant', …)`은 설정의 `aircraft_model`을 'nlplant'로 덮어쓴다. 그래서 `aircraft_model=lag_f16` 오버라이드 없이 돌리면 NeuralPlane 자체 F-16(nlplant)과 LAG를 비교하게 된다. 결과 txt 첫 줄의 "overrides: none"이 그 표시다. 이 두 폴더는 nlplant ↔ LAG 결과로 남겨 둔다.
- 확인: `scratchpad/sp_first_div.py`(lag_f16 오버라이드, 4전). 30 s 차이 0.0 m, 결정 차이 없음. 첫 1 m 초과는 206–293 s다.
- 재평가: `aircraft_model=lag_f16`, `--video 3` → `results/selfplay_robust/ep{99,60}_lag_f16/`, `logs/eval_selfplay_robust{99,60}_lag_f16.log`.

## 2026-12-09 — 25단계: selfplay ep99 교전 0은 왜 갈리나 (`scripts/lockstep_margin.py`)
- 새 도구 `lockstep_margin.py`: 두 시뮬레이터를 결정 단위로 나란히 돌린다. 지정한 교전의 두 기체마다 관측 차이(최대, 어느 항목), 위치 차이, 헤드별 정책 확률 1·2위 차이(margin), 선택 차이를 출력한다. 로그: `logs/lockstep_margin_sp99_fight0.log`.
- 교전 0의 경과:
  - 0–7 s: 관측이 **비트 단위로 같다**(차이 0.0).
  - 8 s: 관측 13–14(상대의 heading 기반 aspect sin/cos)에 4e-7 차이가 처음 생긴다. 위치 차이는 0.000 m다. float32 상태(`model.s`)의 1 ulp(약 2.4e-7) 크기다. 두 프로그램의 1e-12 수준 연산 차이가 float32 반올림 경계를 넘으면서 한 ulp로 드러난 것이다.
  - 8–15 s: 관측 차이가 4e-7 → 6.5e-4로 약 1,600배 커진다(초당 약 2.9배). 위치 차이는 6.8 cm에 불과하다. 정책은 heading 선택을 매초 번갈아 바꾼다(빨강 margin 0.03 ↔ 0.31 교대).
  - **15 s: 파랑의 heading 선택이 사실상 동점이다(1·2위 확률 차이 0.0002).** 6.5e-4의 관측 차이로 선택이 뒤집혀(옵션 2 vs 0) 16 s에 1.3 m, 300 s에 5–14 km가 됐다.
- 결론: 시뮬레이터 오차가 아니다. 정책이 거의 동점인 결정을 내리는 순간 극미한 차이가 분기를 만든다. ep60은 같은 40전에서 이런 순간이 없었다(180 s 최대 0.00 km).
- 대책 후보:
  - 배치: 결정 유지 여유(`--stick δ`, 히스테리시스)로 동점 근처 전환을 막는다.
  - 학습: 동점 결정 비율을 측정하고(`decision_sensitivity.py`) 줄인다.
  - 시뮬레이터: 관측을 float64 상태에서 계산하면 1e-12 → 1e-7 증폭이 없어져 분기 시점이 늦어진다(완전히 없애지는 못함).

## 2026-12-09 — 26단계: selfplay ep99에 결정 유지 여유(stick) 시험
- 명령: `compare_fights.py bvr_selfplay_robust bvr_selfplay_robust/99 --fights 40 --stick δ aircraft_model=lag_f16` (δ = 0.02, 0.05, 0.1). 결과: `results/selfplay_robust/ep99_lag_f16_stick*/`, 로그: `logs/eval_selfplay_robust99_lag_f16_stick*.log`.
- stick δ: heading/climb/speed는 이전 선택보다 δ 이상 확률이 높을 때만 바꾼다(배치 시 히스테리시스, 학습 변경 없음).

| δ | 30 s 최대 | 120 s 90% / 최대 | 180 s 90% / 최대 (km) |
|---|---|---|---|
| 0 | 0.36 | 0.00 / 0.57 | 0.19 / 2.49 |
| 0.02 | 0.00 | 0.00 / **0.05** | 0.00 / **0.13** |
| 0.05 | 0.00 | 0.00 / 0.58 | 0.00 / 1.48 |
| 0.1 | 0.00 | 0.00 / 0.20 | 0.00 / 12.81 |

- 모든 δ에서 180 s 90 백분위가 0.19 → 0.00 km다. 갈리는 교전이 10% 미만으로 줄었다. 승패 40/40 같음(모두 무승부, 발사 0).
- 최대값은 δ에 단조롭지 않다. 히스테리시스는 동점을 없애지 않는다. '1위 − 이전 선택 = δ'라는 새 문턱으로 옮길 뿐이다. 다만 그 문턱을 정확히 지나는 순간이 드물어서 분기가 줄어든다. 갈리는 몇 교전은 남는다.
- 분기 수 확인: `branch_scan.py … stick=0.02` → `logs/branch_scan_sp99_stick0.02.log`(stick 0은 15/40).
- 분기 스캔 결과(`logs/branch_scan_sp99_stick0.02.log`): stick 0.02에서 결정이 갈린 교전은 **11/40**(stick 0은 15/40)이다. 180 s 이전 분기는 2개(108 s, 169 s)뿐이고, 나머지는 183–276 s에 갈렸다. stick은 분기를 없애기보다 늦춘다. 분기 직전 위치 차이는 0.05–4.5 m다.
- 결론: 남은 분기의 원인은 ep99 정책의 동점 결정과 매초 선택을 바꾸는 버릇이다. ep60과 robust/19는 stick 없이 0/40이다. 다음은 selfplay 학습 개선(스크립트 상대 → 과거 체크포인트 풀, 보상 변경 없음)과 체크포인트별 결정 안정성 지표다.
- 참고: 대기 루프 `pgrep -f "branch_scan.py …"`가 자기 자신(셸 명령줄)과 일치해서 끝나지 않았다. 이후에는 `pgrep -f "python.*branch_scan"`처럼 python 프로세스로 좁힌다.
