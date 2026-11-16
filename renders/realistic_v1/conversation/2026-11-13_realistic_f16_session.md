# 대화 기록: 현실화 F-16 강화학습 세션 (2026-11-13 ~ 11-14)

Claude Code 대화에서 질문과 답변 텍스트만 뽑았습니다(도구 실행 내용과 내부 메시지는 제외).


## 🧑 사용자  <sub>2026-11-13 04:04 UTC</sub>

이제 강화학습을 통한 항공기 비행 성능을 향상 시키기 위해서 작업을 하자!


### 🤖 Claude  <sub>2026-11-13 04:04 UTC</sub>

먼저 현재 상태(첫 PPO 실험 로그와 설정)를 확인하겠습니다.


### 🤖 Claude  <sub>2026-11-13 04:04 UTC</sub>

성공/실패 판정 조건과 action 처리 방식도 확인하겠습니다.


### 🤖 Claude  <sub>2026-11-13 04:05 UTC</sub>

중요한 단서가 보여서 F16 모델의 자세(pitch) 계산과 reset 동작을 확인하겠습니다.


### 🤖 Claude  <sub>2026-11-13 04:07 UTC</sub>

## 공부를 먼저 끝내야 할까?

공부를 끝내고 시작할 필요는 없고, **병행하면 됩니다.** A3C 직전까지 들었다면 지금 작업에 필요한 기초는 이미 있습니다.

- **이미 아는 것으로 충분한 부분:** episode, reward, policy, value, actor-critic 같은 개념입니다. 아래 진단도 이것만으로 이해할 수 있습니다.
- **다음에 들으면 좋은 강의:** A3C를 마친 뒤 바로 **PPO**를 들으세요. 이 코드가 PPO로 학습하고, 지난 보고서에 나온 `ratio`, `policy_entropy_loss`, `value_loss` 같은 지표가 모두 PPO 용어입니다. PPO는 A2C/A3C를 안정적으로 만든 개량판이라 지금 진도에서 자연스럽게 이어집니다.
- **지금 몰라도 되는 것:** DQN 세부, model-based RL, 다중 에이전트 이론 등은 나중에 들어도 됩니다.

이렇게 말하는 근거가 아래 진단 결과입니다. 성능 문제의 큰 원인이 **RL 알고리즘이 아니라 문제 설계**에 있었습니다. 이런 부분은 강의를 더 듣는다고 보이는 것이 아니라, 코드를 직접 들여다볼 때 보입니다.

## 진단 결과: 성공률이 50%에 머무는 이유

최종 체크포인트(episode_2499)를 200개 환경에서 3000 step 돌려 472개 episode를 얻었고, 목표 pitch 크기별로 성공률을 나눠 봤습니다.

| 목표 pitch 크기 | episode 수 | 성공률 |
|---|---|---|
| 0–30° | 92 | **93.5%** |
| 30–60° | 84 | **88.1%** |
| 60–80° | 57 | **84.2%** |
| 80–90° | 41 | **85.4%** |
| **90–180°** | 198 | **4.0%** |
| 전체 | 472 | 53.2% |

- **원인:** [control_task.py:62](envs/tasks/control_task.py#L62)가 목표 pitch를 최대 ±172°까지 뽑습니다. 그런데 pitch는 기수가 수평선에서 들린 각도라서 정의상 ±90°를 넘을 수 없습니다. 그래서 episode의 약 42%가 **애초에 도달할 수 없는 목표**였습니다.
- **실제 실력:** 도달 가능한 목표(90° 미만)만 보면 성공률은 **88.7%**입니다. 지난번 50%라는 숫자는 정책이 못나서가 아니라, 시험 문제의 40% 이상이 풀 수 없는 문제였기 때문입니다.
- **학습 정체와의 관계:** 이것은 보고서의 "150M 스텝 이후 reward 정체"도 설명할 수 있습니다. 불가능한 목표는 아무리 학습해도 실패하고, 그때마다 −200 벌점이 쌓입니다.

## 제안하는 다음 단계 (아직 코드는 수정하지 않았습니다)

1. **목표 pitch 범위 수정:** 예를 들어 ±60° 이내로 제한해 "풀 수 있는 문제"만 내도록 합니다. 가장 효과가 클 것으로 예상합니다.
2. **진동 억제:** reward에 조종면 변화율 페널티(smoothness term)를 추가합니다. 지난 보고서에서 승인 대기 중이던 항목입니다.
3. **짧은 비교 실험:** 지난 학습은 150M 스텝 이후 거의 개선이 없었으니, 2.25B(54시간) 대신 약 300M 스텝(약 7시간)으로 학습해 수정 전후를 비교합니다.

1번부터 진행할지, pitch 범위를 몇 도로 할지 정해 주시면 그에 맞춰 수정하겠습니다. 사용한 분석 스크립트는 /tmp/claude-1000/-home-jaeho-jaeho-ws-f16-combat-src-NeuralPlane/6a2fec3b-86c5-4365-8e71-5d70f0d14e0c/scratchpad/eval_by_pitch.py 에 있습니다.


## 🧑 사용자  <sub>2026-11-13 04:08 UTC</sub>

3000스텝을 못돌리지 않았어? 성능 때문에?


### 🤖 Claude  <sub>2026-11-13 04:08 UTC</sub>

아니요, 이번 평가는 **3000 step을 끝까지 다 돌았습니다.** 결과 표는 3000 step 루프가 끝난 뒤에야 출력되는 구조라서, 표가 나왔다는 것 자체가 완주했다는 뜻입니다. 중간에 보인 `altitude is too low!` 같은 줄은 오류가 아니라, 일부 비행기가 실패 조건에 걸려 그 episode가 끝났다는 정상 로그입니다.

헷갈리기 쉬운 이유는 이 프로젝트에 **"3000"이 세 군데** 나오는데 뜻이 서로 다르기 때문입니다.

| 어디서 | 의미 | 상태 |
|---|---|---|
| 학습: `--n-rollout-threads 3000` | 동시에 띄우는 **비행기(환경) 수** | GPU 메모리 부족(OOM)으로 **300으로 줄임** ← 기억하신 건 이것 |
| 학습: `--buffer-size 3000` | 업데이트 한 번 전에 각 환경이 진행하는 **step 수** | 원래대로 3000 유지 |
| 이번 평가: `steps = 3000` | 평가 때 진행한 **step 수** (환경 200개) | 끝까지 완료 |

**학습 때만 메모리가 부족했던 이유:**
- 학습은 3000개 환경 × 3000 step의 경험(관측, 행동, reward 등)을 전부 GPU에 쌓아 둡니다. 그 데이터로 신경망을 업데이트하려면 역전파(gradient 계산)용 중간값까지 메모리에 올려야 합니다.
- 평가는 정책을 실행만 하고 학습은 하지 않습니다. 그래서 데이터를 쌓지 않고 gradient도 계산하지 않아(`torch.no_grad()`) 메모리를 훨씬 적게 씁니다. 지난번에 200개 환경으로 평가했을 때 사용량이 약 2.7GB였습니다.

참고로 3000 step은 0.02초 × 3000 = 60초 분량의 비행입니다. 한 episode가 이보다 짧게 끝나는 경우가 많아서, 환경 200개에서 episode 472개가 나왔습니다. 지난 보고서의 robust 평가(459 episode, 50.1%)와 같은 설정이고, 결과도 53.2%로 비슷하게 재현됐습니다.


## 🧑 사용자  <sub>2026-11-13 04:10 UTC</sub>

조종면 변화율에 패널티 준다는 것이 어떤 것이야?


### 🤖 Claude  <sub>2026-11-13 04:10 UTC</sub>

한 줄로 말하면, **"목표를 잘 따라가는 것"만 점수로 주던 데서, "조종간을 거칠게 흔드는 것"에도 감점을 주는 것**입니다.

## 비유: 운전 연수

연수 강사가 **"차가 차선 중앙에 있느냐"만 채점**한다고 해 봅시다. 그러면 핸들을 좌우로 미친 듯이 꺾으면서 중앙을 지키는 운전도 만점입니다. 승객은 멀미가 나겠지만 점수에는 반영되지 않습니다. 이때 **"핸들을 급하게 꺾을 때마다 감점"** 항목을 추가하는 것이 조종면 변화율 페널티입니다.

## 지금 코드에서는 어떤가

**정책이 내는 행동(action):** 매 step(0.02초)마다 4개 값을 냅니다. 범위는 −1~1이고, [F16_model.py:52-56](envs/models/F16_model.py#L52-L56)에서 실제 조종면 각도로 바뀝니다.

```
action[0] → 추력(throttle)     action[2] → aileron (좌우 기울기)
action[1] → elevator (기수 상하)  action[3] → rudder  (기수 좌우)
```

**현재 reward:** 매 step 받는 점수는 [posture_reward.py:30-33](envs/reward_functions/posture_reward.py#L30-L33)입니다.

```
reward = −(pitch 오차²) − (heading 오차²) − (속도 오차²)   + 성공 +200 / 실패 −200
```

이 식에는 조종면이 어떻게 움직였는지가 전혀 들어 있지 않습니다. 그래서 정책 입장에서는 elevator를 위아래로 마구 흔들어도 손해가 없습니다. 지난 보고서에서 측정한 **elevator 방향 반전 53.6%**(절반 이상의 step에서 조종 방향이 바뀜)가 바로 그 결과입니다.

## 페널티를 넣으면

직전 step과 이번 step의 조종면 차이가 클수록 점수를 깎습니다.

```
reward = (기존 reward) − k × [ (Δelevator)² + (Δaileron)² + (Δrudder)² + (Δthrottle)² ]
                              └ 이번 조종면 − 직전 조종면 ┘
```

마침 모델이 직전 조종면 값을 `self.recent_u`에 이미 저장하고 있어서([F16_model.py:58](envs/models/F16_model.py#L58)), 구현은 새 reward 파일 하나 정도로 간단합니다. 개념만 보여드리면 이런 모양입니다(아직 적용하지 않았습니다).

```python
class SmoothnessReward(BaseRewardFunction):
    def get_reward(self, task, env):
        du = (env.model.u[:, 1:4] - env.model.recent_u[:, 1:4]) / 45   # 조종면 변화량, 정규화
        return -self.k * (du ** 2).sum(dim=1)
```

이렇게 원래 목표(오차 줄이기)에 **원하는 행동을 유도하는 항을 추가하는 것**을 RL 용어로 **reward shaping**이라고 합니다.

## 핵심 난점: 가중치 k 정하기

| k | 결과 |
|---|---|
| 너무 작음 | 효과 없음, 여전히 흔들림 |
| 너무 큼 | 정책이 "조종간을 아예 안 움직이는 게 이득"이라고 배워, 목표에 도달하지 못하고 성공률이 떨어짐 |
| 적당함 | 목표는 따라가면서 부드럽게 비행 |

그래서 감으로 정하지 않고, 학습된 정책을 돌려 **현재 오차 항과 조종면 변화량의 실제 크기를 먼저 측정**하겠습니다. 그 값으로 "페널티가 오차 항의 10~20% 정도가 되는" k를 출발점으로 잡는 방식을 쓸 생각입니다.

## 함께 알아둘 것: 진동의 또 다른 원인

코드를 보면서 하나 더 발견했습니다. 지금은 성공 판정([unreach_posture.py:52](envs/termination_conditions/unreach_posture.py#L52))이 **목표 범위를 한 순간이라도 스치면 성공**입니다. 그래서 목표에 **머무를(정착할) 이유가 없습니다.** 페널티와 별개로 **"목표 범위 안에 N step 동안 머물러야 성공"**으로 바꾸는 방법도 진동을 줄이는 데 효과적일 수 있습니다.

그래서 진행 순서는 이렇게 제안합니다.

1. 목표 pitch 범위 수정 (앞서 찾은 도달 불가능한 목표 문제)
2. smoothness 페널티 추가
3. 필요하면 "머물러야 성공"으로 판정 조건 변경

한 번에 하나씩 바꿔야 어떤 변경이 효과를 냈는지 구분할 수 있습니다.


## 🧑 사용자  <sub>2026-11-13 04:12 UTC</sub>

실제 전투기 모델을 반영해서, 한계 등을 알아야 이것을 맞출 수 있지 않을까? 아까 피치 각도 등처럼


### 🤖 Claude  <sub>2026-11-13 04:12 UTC</sub>

좋은 지적입니다. 실제 F-16의 물리적 한계를 기준으로 삼으면 "목표 범위"와 "페널티 크기"를 감이 아니라 근거 있게 정할 수 있습니다. 먼저 이 시뮬레이터 모델이 어떤 한계를 이미 반영하고 있는지 확인하겠습니다.


### 🤖 Claude  <sub>2026-11-13 04:13 UTC</sub>

맞습니다. 확인해 보니 이 모델은 **실제 F-16의 한계를 상당 부분 반영하지 않고** 있었습니다. 한계는 두 종류로 나눠 봐야 합니다.

1. **기체가 물리적으로 낼 수 없는 것:** 조종면 각도, 조종면 움직임 속도, 추력. 이런 것은 reward로 "하지 마"라고 가르칠 일이 아니라 **모델에서 아예 불가능하게** 막아야 합니다.
2. **과제로 내줄 목표 범위:** 목표 pitch, 목표 속도 등. 1번의 비행 가능 범위(flight envelope) 안에서 정하는 **과제 설계 선택**입니다.

## 실제 F-16 vs 현재 코드

실제 값은 이 시뮬레이터의 원본 모델 출처(Stevens & Lewis 교재, NASA TP-1538)에 나오는 공개 수치이고, 제 기억에서 가져온 것입니다. 적용하기 전에 원문으로 한 번 확인할 필요가 있습니다.

| 항목 | 실제 F-16 (원본 모델) | 현재 코드 | 판단 |
|---|---|---|---|
| elevator 각도 | ±25° | **±45°** ([F16_model.py:54](envs/models/F16_model.py#L54)) | ❌ 초과 |
| aileron 각도 | ±21.5° | **±45°** | ❌ 초과 |
| rudder 각도 | ±30° | **±45°** | ❌ 초과 |
| elevator 움직임 속도 | 60°/s | **최대 450°/s** (step당 9°) | ❌ 7.5배 |
| aileron / rudder 속도 | 80°/s / 120°/s | 최대 450°/s | ❌ |
| 추력 | 약 1,000 ~ 19,000 lbf | **−56,000 ~ +56,000 lbf** | ❌ 역추력 가능, 최대치 약 3배 |
| 하중(G) 한계 | +9g | 300 ft/s² ≈ 9.3g ([overload.py:16](envs/termination_conditions/overload.py#L16)) | ✅ 대체로 맞음 |
| 받음각(α) | 공력 데이터 범위 −20 ~ 45/90° | 45°에서 종료 | ✅ 데이터 범위 안 |
| 목표 pitch | 정의상 ±90° | ±172° | ❌ (앞서 찾은 문제) |

**조종면 각도가 특히 문제인 이유:** 공력 계수(양력, 모멘트 등)는 원래 표 데이터를 작은 신경망(MLP)으로 근사한 것입니다([hifi_F16_AeroData.py:44](envs/models/F16/hifi_F16_AeroData.py#L44)). 그런데 elevator 데이터는 **±25°까지만** 있습니다(`example/data/DH1.dat`). 25°를 넘으면 신경망이 본 적 없는 영역을 **추측(외삽)** 하게 되어, 물리적으로 의미 없는 힘이 나올 수 있습니다. 정책이 이런 "가짜 물리"를 이용하도록 학습됐을 수도 있습니다.

**추력:** `0.225 * 76300 / 0.3048`에서 76300 N × 0.225 = 17,168 lbf까지는 단위 변환이 맞습니다. 그런데 여기에 다시 `/0.3048`(ft↔m 변환)을 한 것은 단위 실수로 보입니다. 게다가 action이 음수면 추력도 음수가 되어 역추진이 됩니다.

## 진동 문제와의 관계 (중요)

실제 F-16 elevator는 1초에 60°까지만 움직입니다. step당(0.02초)으로는 **1.2°** 입니다. 지금은 step당 9°까지 움직일 수 있으니, 정책이 조종면을 고주파로 흔들 수 있었던 것입니다. **움직임 속도 제한(rate limit)을 모델에 넣으면 진동의 상당 부분이 물리적으로 차단**됩니다. 그 경우 smoothness 페널티는 남은 부분을 다듬는 보조 역할이 됩니다. 앞서 설명드린 순서보다 이쪽이 더 근본적인 해결입니다.

## 최종 목표와의 연결

장기 목표가 학습한 정책을 JSBSim 기반 LAG로 옮기는 것이었습니다. JSBSim의 F-16은 이런 실제 한계를 적용합니다. 그래서 NeuralPlane에서 ±45°, 450°/s로 학습한 정책은 LAG에서 그대로 작동하지 않을 가능성이 큽니다. 한계를 맞추는 작업은 성능 개선과 이전(transfer) 두 가지 모두에 필요합니다.

## 바뀐 진행 순서 제안

1. **모델에 실제 한계 적용:** 조종면 각도와 움직임 속도 제한, 추력 범위 수정.
2. **과제 범위 수정:** 목표 pitch를 비행 가능 범위(예: ±60°) 안으로 제한.
3. 위 상태로 짧게 학습(약 300M 스텝)하고 평가. 진동이 남아 있으면 그때 smoothness 페널티를 추가.

한계를 바꾸면 기체 거동 자체가 달라지므로, 기존 체크포인트는 기준선(baseline) 비교용으로만 쓰고 새로 학습해야 합니다. 아직 코드는 수정하지 않았습니다. 1번의 수치를 적용하기 전에 실제 값을 원문으로 확인할지, 이대로 진행할지 정해 주시면 그에 맞춰 시작하겠습니다.


## 🧑 사용자  <sub>2026-11-13 04:20 UTC</sub>

물론 JSBsim 시뮬레이터에 이 시뮬레이터를 반영해 JSBsim 기반으로도 GPU로 빠르게 학습할 수 있도록 만들 수는 있겠지만, 실제 AI 파일럿으로 성공해서 실기체에 추후 반영하고자 하는 연구원이 되기 위해서는 여기에서 성능을 향상 시키는 것이 좋겠지?


### 🤖 Claude  <sub>2026-11-13 04:20 UTC</sub>

네, 여기서 성능을 높이는 게 맞습니다. 다만 **무엇을 "성능"으로 볼지**를 바꿔야 합니다. 실기체를 목표로 하는 연구자에게 NeuralPlane의 성공률 숫자 자체는 목표가 아니라 수단입니다.

## 왜 여기서 하는 게 맞나

- **빠르게 반복할 수 있습니다.** GPU 병렬 덕분에 reward 설계, 제약 조건, 학습 설정을 바꿔 보는 실험을 수십 번 돌릴 수 있습니다. RL을 다루는 감각은 이런 반복에서 생깁니다.
- **JSBSim을 GPU로 옮기는 작업은 지금 단계에서 시간 대비 얻는 것이 적습니다.** 대형 엔지니어링 프로젝트라 수개월이 걸리고, 그 기간 동안 AI 파일럿 연구 자체는 진행되지 않습니다.

## 하지만 실기체 관점에서 이 시뮬레이터의 약점

- 공력 계수가 표 데이터를 신경망으로 근사한 값이고, 원본 모델 자체가 단순화된 F-16 모델입니다.
- 오늘 찾았듯 조종면, 추력, 목표 범위가 실제와 다릅니다.
- 센서 지연, 액추에이터 지연, 바람 같은 현실 요소가 거의 없습니다.

그래서 "NeuralPlane에서 성공률 95%"만으로는 실기체에 대해 아무것도 증명하지 못합니다. 실제 사례를 보면, DARPA ACE 프로그램에서 AI가 실제 F-16 기반 시험기(X-62A VISTA)를 조종했을 때(2022~2024) 평가된 것도 성공률보다는 **안전 한계를 지키는지, 실제 기체에서도 같은 성능이 나오는지**였습니다. 이때 AI가 위험한 조종을 하면 안전 감시 시스템이 개입하도록 되어 있었습니다.

## 실기체 연구자에게 의미 있는 "성능"

| 지금 지표 | 실기체 관점에서 봐야 할 지표 |
|---|---|
| 성공률 | 실제 기체 한계(조종면, 추력, G) 안에서의 성공률 |
| reward | 조종 부드러움: 조종면 반전율, 오버슈트, 정착 시간 |
| 한 가지 기체 모델 | **강건성(robustness):** 질량, 무게중심, 공력 계수가 ±10~20% 틀려도 작동하는지 |
| RL끼리 비교 | **고전 제어기(PID)와 비교:** 항공 분야에서는 "기존 제어기보다 무엇이 나은가"를 반드시 묻습니다 |
| NeuralPlane 내부 성능 | **다른 시뮬레이터(JSBSim)로 옮겨도 유지되는지** |

마지막 줄이 핵심입니다. NeuralPlane에서 학습한 정책을 JSBSim/LAG로 옮기는 sim-to-sim 실험은, 실기체로 옮기는 sim-to-real 문제의 **축소판 연습**입니다. "모델이 달라도 버티는 정책"을 만드는 능력이 실기체 연구에서 가장 중요한 역량입니다. 그래서 JSBSim 이전은 돌아가는 길이 아니라 연구의 본론입니다.

## 정리한 로드맵

1. **현실화:** 실제 F-16 한계를 모델에 적용하고 목표 범위를 수정합니다 (오늘 찾은 것들).
2. **성능 향상:** 이 조건에서 성공률과 부드러움을 같이 개선하고, PID 기준선과 비교합니다.
3. **강건성:** 학습할 때 기체 파라미터를 무작위로 흔듭니다. 이 기법을 domain randomization이라고 합니다.
4. **이전 검증:** JSBSim/LAG에서 성능이 유지되는지 확인합니다.

공부 쪽으로는 지금 듣는 RL 강의(다음은 PPO)와 함께, 나중에 **비행역학/고전 비행제어 기초**를 보시길 권합니다. 이 시뮬레이터의 원본인 Stevens & Lewis의 *Aircraft Control and Simulation*이 좋은 교재입니다. 항공 분야에서는 RL만 아는 연구자보다 제어와 비행역학을 같이 아는 연구자를 훨씬 신뢰합니다. 오늘 조종면 한계 문제를 발견한 것도 결국 비행역학 지식에서 나온 질문이었습니다.

이 목표는 메모리에 저장해 두었습니다. 앞으로 실험을 제안할 때 실기체 관점의 지표를 우선하겠습니다.


## 🧑 사용자  <sub>2026-11-13 04:25 UTC</sub>

그럼 이제 뭐할까?


### 🤖 Claude  <sub>2026-11-13 04:25 UTC</sub>

다음 할 일은 로드맵 1단계, **모델에 실제 F-16 한계를 적용하는 것**으로 정하겠습니다. 근거 없는 수치를 코드에 넣지 않도록, 먼저 앞서 기억으로 말한 한계값을 원문 자료로 확인하겠습니다.


### 🤖 Claude  <sub>2026-11-13 04:26 UTC</sub>

속도 제한(60/80/120°/s)은 확인됐습니다. 위치 한계와 추력 범위도 같은 자료에서 확인하겠습니다.


### 🤖 Claude  <sub>2026-11-13 04:29 UTC</sub>

측정 방식을 고치자 모든 한계가 정확히 지켜졌습니다. 이제 학습 스크립트를 만들겠습니다.


### 🤖 Claude  <sub>2026-11-13 04:29 UTC</sub>

다음 단계로 로드맵 1단계(실제 F-16 한계 적용 + 도달 가능한 목표 범위)를 정했고, 구현과 검증까지 마쳤습니다. 7시간짜리 학습은 아직 시작하지 않았습니다. 노트북 GPU를 그동안 계속 쓰게 되니, 시작할지는 정해 주셔야 합니다.

## 변경 내용 (커밋 안 함)

| 파일 | 내용 |
|---|---|
| [F16_model.py](envs/models/F16_model.py) | 설정에서 `realistic_actuators: true`이면 action을 조종면의 "목표 위치"로 해석하고, 실제 범위와 실제 속도 한계 안에서만 움직입니다. 꺼져 있으면 기존 동작 그대로입니다 |
| [control_realistic.yaml](envs/configs/control_realistic.yaml) (새 파일) | 스위치를 켜고 목표 pitch를 ±60°로 제한한 설정입니다 |
| [control_env.py](envs/control_env.py) | 새 설정 이름 `control_realistic`을 인식하게 했습니다 |
| [train_control_realistic.sh](scripts/train_control_realistic.sh) (새 파일) | 기존 학습 스크립트와 같고, 설정만 새 것으로, 학습 길이는 3억 스텝(약 7시간)으로 줄였습니다 |

기존 `control.yaml`은 손대지 않았습니다. 지난 학습 결과(기준선)는 그대로 재현할 수 있습니다.

한계값은 원본 모델 문서 기준으로 확인했습니다. 추력 1,000~19,000 lbs(초당 10,000 lbs까지 변화), elevator ±25°(60°/s), aileron ±21.5°(80°/s), rudder ±30°(120°/s)입니다.

## 검증 결과

랜덤 action으로 200대 × 1000 step을 돌렸습니다.
- 조종면이 한 step(0.02초)에 움직인 최대량이 한계와 정확히 같았습니다. elevator 1.2°, aileron 1.6°, rudder 2.4°, 추력 200 lbs입니다.
- 위치도 모두 범위 안이었습니다.
- 계산이 깨지는 값(NaN)은 없었고, 목표 pitch는 최대 60°였습니다.

## 발견: 기존 정책은 비현실적인 조종면에 의존하고 있었습니다

기존 학습 정책을 재학습 없이 현실적인 기체에 그대로 태워 봤습니다.

| 조건 | 성공률 |
|---|---|
| 기존 기체, 목표 pitch 60° 이내 | 약 90% |
| **현실적 기체**, 목표 pitch 60° 이내 | **38.3%** (339 episode) |

목표 난이도는 비슷한데 성공률이 절반 이하로 떨어졌습니다. 기존 정책이 실제 F-16보다 거의 2배 큰 조종면 각도와 7.5배 빠른 조종면 속도로 문제를 풀고 있었다는 뜻입니다. 그래서 다시 학습해야 하고, 이 38.3%가 새 학습이 넘어야 할 기준선입니다.

## 다음 단계

학습은 아래 명령으로 시작하며, 약 7시간 걸립니다.

```bash
cd scripts && ./train_control_realistic.sh
```

학습이 끝나면 다음을 측정해 기존 결과와 비교합니다.
- 성공률
- 진동 지표(elevator 방향 반전율, heading 오차 표준편차)

진동이 아직 남아 있으면 그때 smoothness 페널티를 추가합니다.

이번에 쓴 검증 스크립트는 /tmp/claude-1000/-home-jaeho-jaeho-ws-f16-combat-src-NeuralPlane/6a2fec3b-86c5-4365-8e71-5d70f0d14e0c/scratchpad/sanity_realistic.py 에 있습니다.


## 🧑 사용자  <sub>2026-11-13 04:30 UTC</sub>

무엇을 어떻게 바꿨는지 알려줘! 내가 알아야 학습하니깐


### 🤖 Claude  <sub>2026-11-13 04:31 UTC</sub>

모두 4개 파일을 바꿨습니다. 변경의 중심은 [F16_model.py](envs/models/F16_model.py) 하나이고, 나머지는 그 기능을 켜기 위한 설정입니다.

## 0. 큰 그림: 어디를 바꿨나

매 step(0.02초)마다 다음 순서로 진행됩니다.

```
정책(신경망) → action 4개 (−1~1) → [F16_model.update()] → 조종면 각도 u → 운동방정식 → 새 비행 상태 s
                                      ↑ 여기를 바꿈
```

RL 용어로 하면, **에이전트(정책)는 그대로 두고 환경을 바꾼 것**입니다. MDP에서 "상태 s에서 행동 a를 하면 다음 상태가 어떻게 되는가"(전이 확률 P(s'|s,a))가 달라졌습니다. 같은 action이 이제 다른 결과를 내기 때문에, 기존 정책이 38.3%로 떨어졌고 다시 학습해야 합니다.

## 1. 기존 방식 ([F16_model.py:63-66](envs/models/F16_model.py#L63-L66))

```python
el = 0.9 * self.u[:, 1] + 0.1 * action[:, 1] * 45
```

- **뜻:** 새 elevator 각도 = 이전 각도의 90% + 이번 명령(action × 45°)의 10%.
- 같은 action을 계속 주면 elevator는 `action × 45°`에 수렴합니다. 그래서 action=1이면 **45°**가 되는데, 실제 한계는 25°입니다.
- 한 step에 변할 수 있는 최대량은 −45°에서 +45°로 뒤집을 때 0.1 × 90° = **9°**입니다. 초당으로는 450°/s이고, 실제 한계는 60°/s입니다.
- 추력도 같은 구조인데, 곱하는 값이 `0.225 * 76300 / 0.3048` ≈ 56,324 lbs라서 −56,324 ~ +56,324 lbs가 됩니다. action이 음수면 **역추력**까지 나옵니다.

## 2. 새 방식 ([F16_model.py:78-88](envs/models/F16_model.py#L78-L88))

action을 **"조종면을 이 위치로 보내라"는 목표 위치 명령**으로 해석합니다. 조종면은 실제 서보 모터처럼 정해진 속도 이상으로는 움직이지 못합니다.

```python
cmd = self.u_min + (action + 1) / 2 * (self.u_max - self.u_min)   # ① 목표 위치
max_step = self.u_rate * self.dt                                  # ② 한 step 최대 이동량
delta = torch.clamp(cmd - self.u[:, :4], -max_step, max_step)     # ③ 이번 이동량 (제한)
new_u = torch.clamp(self.u[:, :4] + delta, self.u_min, self.u_max)# ④ 이동 + 범위 확인
lef = torch.zeros((self.n, 1), device=self.device)                # ⑤ 앞전 플랩은 기존처럼 0
return torch.hstack((new_u, lef))
```

**① 목표 위치:** −1~1 범위의 action을 실제 범위에 직선으로 대응시킵니다.

| action | elevator 목표 | 추력 목표 |
|---|---|---|
| −1 | −25° | 1,000 lbs |
| 0 | 0° | 10,000 lbs |
| +1 | +25° | 19,000 lbs |

**② 한 step 최대 이동량:** 초당 속도 × 0.02초입니다. elevator는 60 × 0.02 = 1.2°, aileron 1.6°, rudder 2.4°, 추력 200 lbs입니다.

**③ 이번 이동량:** 목표까지 남은 거리를 ±최대 이동량으로 자릅니다. `torch.clamp(x, 하한, 상한)`은 x가 범위를 벗어나면 경계값으로 바꿔 주는 함수입니다.

**④ 이동 + 범위 확인:** 실제로 움직이고, 혹시라도 범위를 넘지 않게 한 번 더 자릅니다. 안전장치입니다.

**⑤ 앞전 플랩(lef):** 기존 코드도 항상 0이었으므로 그대로 둡니다.

**구체적인 예:** elevator가 0°인데 정책이 action = +1(목표 +25°)을 계속 낸다고 해 봅시다.

| step | 시간 | 남은 거리 | 이동량 | elevator |
|---|---|---|---|---|
| 1 | 0.02s | 25° | 1.2° (제한) | 1.2° |
| 2 | 0.04s | 23.8° | 1.2° | 2.4° |
| … | … | … | 1.2° | … |
| 21 | 0.42s | 1.0° | 1.0° | **25°** 도착 |

기존 방식이라면 5 step 만에 20° 이상 움직였을 거리를, 이제는 실제 F-16처럼 약 0.4초에 걸쳐 갑니다. 정책이 매 step 방향을 뒤집어도 조종면은 ±1.2°밖에 못 움직이므로, 고주파 진동이 물리적으로 제한됩니다.

**코드 읽는 팁:**
- `self.u`는 **(비행기 수 n) × 5** 행렬입니다. 한 행이 비행기 한 대이고, 열은 [추력, el, ail, rud, lef] 순서입니다. `self.u[:, :4]`는 "모든 비행기의 앞 4개 열"이라는 뜻입니다.
- `u_min`, `u_max`, `u_rate`는 길이 4짜리 벡터인데, n개 행에 자동으로 똑같이 적용됩니다. 이것을 브로드캐스팅(broadcasting)이라고 하며, 덕분에 n대를 for문 없이 한 번에 GPU에서 계산합니다.

## 3. 한계값 정의와 스위치 ([F16_model.py:31-35](envs/models/F16_model.py#L31-L35))

```python
self.realistic_actuators = getattr(self.config, 'realistic_actuators', False)
self.u_min  = [ 1000, -25, -21.5, -30]   # 추력(lbs), el, ail, rud (도)
self.u_max  = [19000,  25,  21.5,  30]
self.u_rate = [10000,  60,  80,  120]    # 초당
```

`getattr(config, 'realistic_actuators', False)`는 "설정 파일에 이 항목이 있으면 그 값을, 없으면 False를 쓴다"는 뜻입니다. 그래서 기존 `control.yaml`, `heading.yaml` 등은 이 항목이 없어 **자동으로 기존 방식**으로 동작합니다. 기존 코드는 `else:` 아래([F16_model.py:62-71](envs/models/F16_model.py#L62-L71))에 한 글자도 바꾸지 않고 옮겨 두었습니다.

## 4. 설정 파일 [control_realistic.yaml](envs/configs/control_realistic.yaml) (새 파일)

`control.yaml`을 복사해서 두 줄만 바꿨습니다.

```yaml
realistic_actuators: true        # 추가: 위 스위치를 켬
max_pitch_increment: 1.0472      # 3 → 1.0472 rad (= 60°)
```

목표 pitch는 `현재 pitch ± max_pitch_increment`로 뽑습니다([control_task.py:59](envs/tasks/control_task.py#L59)). 그리고 episode 시작 시 pitch는 항상 0입니다([F16_model.py:45](envs/models/F16_model.py#L45)). 따라서 목표가 −60° ~ +60° 범위에서만 나옵니다. 앞서 찾은 "42%가 도달 불가능한 목표" 문제를 고친 것입니다.

## 5. [control_env.py:30](envs/control_env.py#L30): 한 줄

```python
elif config in ('control', 'control_realistic'):
```

환경이 설정 파일 **이름**을 보고 과제(ControlTask)를 고르는 구조라서, 새 이름도 같은 과제로 연결했습니다.

## 6. [train_control_realistic.sh](scripts/train_control_realistic.sh) (새 파일)

기존 스크립트와의 차이는 세 가지입니다.
- `scenario="control_realistic"`: 새 설정 사용
- `exp="realistic_v1"`: 결과 폴더 이름을 구분
- `--num-env-steps 3e8`: 22.5억 대신 3억 스텝. 지난번에 1.5억 스텝 이후로는 거의 개선이 없었으므로 약 7시간으로 줄였습니다.

## 바꾸지 않은 것 (중요)

reward 함수, 관측(observation) 구성, 신경망 구조, PPO 하이퍼파라미터는 **모두 그대로**입니다. 실험에서 여러 가지를 동시에 바꾸면, 결과가 좋아지거나 나빠져도 무엇 때문인지 알 수 없습니다.

다만 이번에는 **조종면 한계와 목표 범위, 두 가지를 함께** 바꿨습니다. 목표 범위 수정은 개선이라기보다 "풀 수 없는 문제를 빼는" 버그 수정에 가까워서 묶었습니다. 대신 결과를 볼 때 이 둘의 효과는 구분할 수 없습니다.

**알아둘 점 하나:** 관측값에서 조종면 각도는 여전히 `el / 45`로 정규화됩니다([control_task.py:119](envs/tasks/control_task.py#L119)). 그래서 정책이 보는 elevator 값의 범위가 ±1이 아니라 ±0.56이 됩니다. 학습에는 문제가 없지만, 나중에 JSBSim으로 옮길 때 이 정규화 공식을 똑같이 맞춰야 합니다.


## 🧑 사용자  <sub>2026-11-13 04:32 UTC</sub>

<ide_opened_file>The user opened the file /home/jaeho/jaeho_ws/f16_combat/src/NeuralPlane/envs/models/F16_model.py in the IDE. This may or may not be related to the current task.</ide_opened_file>
그리고 지금 f-16의 현실 모델을 반영했다고 했는데 그 현실 근거도 같이 알려줘


### 🤖 Claude  <sub>2026-11-13 04:32 UTC</sub>

근거를 정확히 드리려고, 앞서 확인한 자료 외에 원본 패키지의 매뉴얼도 직접 확인해 보겠습니다.


### 🤖 Claude  <sub>2026-11-13 04:33 UTC</sub>

매뉴얼 PDF는 받았지만 텍스트로 읽히지 않았습니다. 원본 파일에서 직접 텍스트를 추출해 보겠습니다.


### 🤖 Claude  <sub>2026-11-13 04:34 UTC</sub>

원본 패키지 소스에서 정확한 값을 찾았습니다. 해당 부분을 원문 그대로 확인하겠습니다.


### 🤖 Claude  <sub>2026-11-13 04:35 UTC</sub>

한계값의 근거를 1차 출처(원본 소스 코드)까지 추적해서 확인했습니다. 그 과정에서 **학습 전에 결정해야 할 문제**도 하나 새로 찾았습니다.

## 1. 출처 계보

NeuralPlane의 F-16 모델은 아래 계보를 따라 내려온 것입니다.

```
NASA Technical Paper 1538 (1979)
  F-16 축소 모형 풍동 실험 데이터 (실속/실속 후 특성 연구)
        ↓
Stevens & Lewis, 「Aircraft Control and Simulation」 (교재)
  위 데이터로 F-16 비선형 운동방정식 모델 구성
        ↓
미네소타대(UMN) / Honeywell 비선형 F-16 시뮬레이션 패키지 (2002~2003)
  nlplant.c + Simulink 모델 + 매뉴얼
        ↓
NeuralPlane: nlplant.c를 PyTorch(GPU)로 이식
  envs/models/F16/F16_dynamics.py
```

## 2. 1차 출처: 원본 패키지 소스 (직접 확인)

원본 패키지([F16Simulation.tar.gz](https://dept.aem.umn.edu/~balas/darpa_sec/software/F16Simulation.tar.gz))를 받아, 액추에이터 모델 파일 `F16_Actuator_Library.mdl`에 적힌 값을 원문 그대로 확인했습니다. 이 파일의 `Saturate` 블록이 한계를 정의합니다.

| 액추에이터 | Command Saturation (위치) | Rate Saturation (속도) | 내 구현 |
|---|---|---|---|
| 추력 | 1000 ~ 19000 lbs | ±10000 lbs/s | ✅ 동일 |
| elevator | −25 ~ 25° | ±60°/s | ✅ 동일 |
| aileron | −21.5 ~ 21.5° | ±80°/s | ✅ 동일 |
| rudder | −30 ~ 30° | ±120°/s | ✅ 동일 |
| 앞전 플랩(LEF) | 0 ~ 25° | ±25°/s | 기존처럼 0 고정 |

같은 패키지의 실행 스크립트 `runF16Sim.m`에도 같은 값이 "허용 범위" 표로 출력됩니다.

**교차 확인 두 가지:**
- **NeuralPlane 코드 자체에도 흔적이 있습니다.** [F16_dynamics.py:114-116](envs/models/F16/F16_dynamics.py#L114-L116)에서 `ail / 21.5`, `rud / 30.0`, `lef / 25.0`으로 정규화합니다. 원본 nlplant.c가 이 한계값을 전제로 만들어졌기 때문입니다. 공력 데이터 `example/data/DH1.dat`의 elevator 범위도 ±25°입니다. 즉 **이 모델은 원래 이 한계 안에서 쓰도록 만들어졌는데, NeuralPlane이 ±45°로 그 범위를 벗어나 쓰고 있었던 것**입니다.
- 원본을 Julia로 옮긴 [isrlab/F16Model.jl](https://www.github.com/isrlab/F16Model.jl) README에도 같은 값이 적혀 있습니다.

## 3. 정직하게 말해야 할 한계

**"실제 F-16"이 아니라 "F-16 표준 연구 모델"입니다.** 실제 기체의 정확한 사양은 블록(생산 버전)과 엔진에 따라 다르고, 상당 부분이 공개되어 있지 않습니다. 실제 기체와의 대표적인 차이는 다음과 같습니다.
- 실제 F-16은 elevator/aileron 대신 전체가 움직이는 수평꼬리(stabilator)와 플랩+aileron을 겸하는 flaperon을 씁니다. 그리고 조종사는 조종면을 직접 움직이지 않고, 비행제어컴퓨터(FLCS)가 대신 움직입니다.
- 실제 엔진 추력은 고도와 속도에 따라 변하고, 애프터버너를 켜면 2만 lbs를 넘습니다(엔진에 따라 다름). 이 모델은 1,000~19,000 lbs의 고정 범위로 단순화했습니다.

그래도 이 값들은 학계에서 F-16 제어 연구에 가장 널리 쓰는 기준이고, 이 시뮬레이터의 공력 데이터와 짝이 맞는 값입니다.

**구현하지 않은 것:** 원본에는 조종면 액추에이터에 1차 지연(gain 20.2, 시정수 약 0.05초 ≈ 2.5 step)도 있습니다. 위치·속도 한계에 비해 영향이 작아 이번에는 넣지 않았습니다.

**확인하지 못한 것:** 매뉴얼 PDF는 숫자가 없는 블록도 위주였고, NASA TP-1538 원문과 Stevens & Lewis 교재는 직접 읽지 못했습니다. 위 수치의 근거는 원본 패키지 소스 파일입니다.

## 4. ⚠️ 새로 발견: 속도 범위가 모델의 유효 범위를 벗어남

`runF16Sim.m`이 출력하는 표에 모델의 **유효 비행 범위**가 있습니다.

```
Altitude:   ft      5000    40000
AOA         deg    -10      45 (lofi) / 90 (hifi)
Velocity    ft/s    300     900
```

그런데 현재 control 과제는 다음과 같습니다.
- 시작 속도: **1,000~1,200 ft/s**
- 목표 속도: 그 ±300, 즉 **700~1,500 ft/s**

**전부 유효 범위(300~900 ft/s) 밖이거나 경계에 걸려 있습니다.** 20,000 ft에서 1,100 ft/s는 약 마하 1.07, 즉 초음속입니다. 그런데 이 모델의 공력 데이터는 저속 풍동 실험 기반이라 압축성 효과(음속 근처에서 급증하는 항력 등)가 없습니다. 지금까지는 **모델이 신뢰할 수 없는 속도 영역에서 학습해 온 것**입니다. 기존 실험에도 해당되는 문제이고, 이 상태로 학습한 정책은 JSBSim 같은 고충실도 모델에서 다르게 동작할 가능성이 큽니다.

## 다음 결정: 속도 범위도 지금 고칠지

7시간 학습을 시작하기 전이라 지금이 고치기 좋은 시점입니다. 제 권장은 **고치고 학습하는 것**입니다. 예를 들어 다음처럼 바꾸면 모든 속도가 유효 범위 안에 들어갑니다.
- 시작 속도 500~700 ft/s
- 목표 ±150 ft/s → 350~850 ft/s

다만 그러면 한 실험에서 바꾸는 것이 세 가지(조종면, pitch 목표, 속도 범위)가 됩니다. 이 셋은 모두 "모델이 유효한 범위 안에서 문제를 내도록 하는" 같은 성격의 수정이라, 하나의 "현실화" 묶음으로 보는 것이 타당하다고 판단합니다.

속도 범위 수정까지 묶어서 진행할지 정해 주시면 설정 파일에 반영하겠습니다. 원본 패키지는 /tmp/claude-1000/-home-jaeho-jaeho-ws-f16-combat-src-NeuralPlane/6a2fec3b-86c5-4365-8e71-5d70f0d14e0c/scratchpad/f16pkg/x/F16Sim 에 풀어 두었습니다.

Sources:
- [UMN Balas group: Nonlinear F-16 Simulation 배포 페이지](https://dept.aem.umn.edu/~balas/darpa_sec/SEC.Software.html)
- [F16Simulation.tar.gz (원본 패키지)](https://dept.aem.umn.edu/~balas/darpa_sec/software/F16Simulation.tar.gz)
- [F16Manual.pdf](https://dept.aem.umn.edu/~balas/darpa_sec/software/F16Manual.pdf)
- [isrlab/F16Model.jl](https://www.github.com/isrlab/F16Model.jl)
- [Adaptive Flight Control in the Presence of Limits on Magnitude and Rate (arXiv 1907.11913)](https://arxiv.org/pdf/1907.11913): 같은 F-16 모델의 액추에이터 포화값을 사용한 연구 사례


## 🧑 사용자  <sub>2026-11-13 04:39 UTC</sub>

반영해!


### 🤖 Claude  <sub>2026-11-13 04:39 UTC</sub>

속도 범위를 반영하기 전에, 속도와 관련된 설정이 코드의 어디에서 쓰이는지 확인하겠습니다.


### 🤖 Claude  <sub>2026-11-13 04:39 UTC</sub>

Now I'll check that the changed settings actually apply and that the task is still solvable, meaning episodes don't fail immediately.


### 🤖 Claude  <sub>2026-11-13 04:42 UTC</sub>

상태 업데이트: 속도·고도 범위를 반영했고 검증까지 끝났습니다. 결과를 정리하겠습니다.


### 🤖 Claude  <sub>2026-11-13 04:42 UTC</sub>

속도와 고도 범위를 모델의 유효 범위 안으로 맞췄고, 반영된 것까지 확인했습니다. 학습은 아직 시작하지 않았고, 커밋도 하지 않았습니다.

## 이번에 바꾼 것 ([control_realistic.yaml](envs/configs/control_realistic.yaml))

| 항목 | 기존 | 변경 | 이유 |
|---|---|---|---|
| 시작 속도 (`min_vt`~`max_vt`) | 1,000~1,200 ft/s | **500~700 ft/s** | 유효 범위 300~900 ft/s 안으로 |
| 목표 속도 변화폭 | ±300 ft/s | **±150 ft/s** | 목표가 350~850 ft/s, 즉 경계에서 50 ft/s 여유를 두고 유효 범위 안에 들어오게 |
| 최고 속도 종료 조건 | 마하 3 수준 (사실상 없음) | **900 ft/s** | 유효 범위를 벗어나면 실패로 처리 |
| 최저 속도 종료 조건 | 약 11 ft/s | **300 ft/s** | 위와 같음 |
| 최저 고도 종료 조건 | 2,500 ft | **5,000 ft** | 유효 고도 범위 하한 |

- 수치 근거는 원본 패키지 `runF16Sim.m`의 유효 범위 표입니다. 설정 파일 주석에도 출처를 적어 두었습니다.
- 속도 종료 조건은 "마하" 단위(미터/초 ÷ 340)를 씁니다. 그래서 900 ft/s × 0.3048 ÷ 340 = 0.807, 300 ft/s는 0.269로 환산해 넣었습니다.
- 종료 조건까지 바꾼 이유는, 시작 속도와 목표만 바꾸면 비행 중에 기체가 유효 범위를 벗어나도 계속 날기 때문입니다. 이제 범위를 벗어나면 −200 실패 벌점을 받습니다. 정책이 **모델이 믿을 만한 영역 안에서 비행하도록** 배우게 됩니다. 실제 항공기의 비행 영역 보호(envelope protection)와 같은 개념입니다.
- 사용하지 않는 값 `init_vt_ft`도 혼동을 막으려고 600으로 맞췄습니다.

## 검증 결과 (200대 × 3000 step)

| 조종 방식 | 성공률 | episode 길이 (중앙값) |
|---|---|---|
| 아무 조작 없음 (추력 중간, 조종면 0) | 0.2% | 19.5초 |
| 랜덤 조작 | 0.9% | 6.1초 |
| **기존 정책 (재학습 없이)** | **27.6%** | 18.0초 |

- 시작 속도는 501~700 ft/s, 목표 속도는 376~841 ft/s로 설정이 의도대로 적용됐습니다.
- 1초 안에 끝나는 episode는 거의 0%입니다. 리셋 직후 바로 실패하는 설정 오류는 없습니다.
- 조작하지 않으면 실패 원인이 대부분 **"speed is too high"**였습니다. 이 속도에서는 받음각 0°로 시작하면 양력이 모자라서, 기수가 내려가며 900 ft/s를 넘어 가속하기 때문입니다. 물리적으로 자연스러운 결과입니다. 이제 정책은 **추력과 자세로 속도 에너지를 관리하는 법**까지 배워야 합니다.
- 기존 정책의 27.6%가 새 학습이 넘어야 할 기준선입니다. 조종면 한계만 적용했을 때 38.3%였던 것보다 낮은데, 기존 정책이 이 속도 영역을 경험한 적이 없으니 예상할 수 있는 결과입니다.

## 지금까지의 "현실화" 묶음 전체

1. **조종면·추력 한계:** 원본 F-16 모델 값 ([F16_model.py](envs/models/F16_model.py))
2. **목표 pitch ±60°:** 도달 불가능한 목표 제거
3. **속도·고도 유효 범위:** 이번 변경

기존 `control.yaml`은 그대로라서, 지난 결과는 언제든 재현할 수 있습니다. 학습은 `cd scripts && ./train_control_realistic.sh`로 시작하면 되고, 약 7시간 동안 GPU를 씁니다. 이번 검증 스크립트는 /tmp/claude-1000/-home-jaeho-jaeho-ws-f16-combat-src-NeuralPlane/6a2fec3b-86c5-4365-8e71-5d70f0d14e0c/scratchpad/sanity_envelope.py 에 있습니다.


## 🧑 사용자  <sub>2026-11-13 05:35 UTC</sub>

```
(base) jaeho@jaeho:~/jaeho_ws/f16_combat/src/NeuralPlane$ cd scripts && ./train_control_realistic.sh
env is Control, scenario is control_realistic, model is F16, algo is ppo, exp is realistic_v1, seed is 0
Traceback (most recent call last):
  File "/home/jaeho/jaeho_ws/f16_combat/src/NeuralPlane/scripts/train/train_F16sim.py", line 6, in <module>
    import torch
ModuleNotFoundError: No module named 'torch'
(base) jaeho@jaeho:~/jaeho_ws/f16_combat/src/NeuralPlane/scripts$
```


### 🤖 Claude  <sub>2026-11-13 05:35 UTC</sub>

## 원인

프롬프트 앞의 `(base)`가 원인입니다. 지금 conda의 **기본(base) 환경**에서 실행하셨는데, PyTorch는 이 프로젝트용으로 만든 **`Neuralplane` 환경**에만 설치되어 있습니다. base 환경의 Python에는 torch가 없어서 `import torch`에서 멈춘 것입니다.

코드나 이번 수정과는 관계없는 문제이고, 고칠 파일도 없습니다. 제가 검증 스크립트를 돌릴 때도 `~/anaconda3/envs/Neuralplane/bin/python`, 즉 이 환경의 Python을 직접 지정해서 실행했습니다.

## 해결: 환경을 바꾼 뒤 실행

```bash
conda activate Neuralplane
cd ~/jaeho_ws/f16_combat/src/NeuralPlane/scripts
./train_control_realistic.sh
```

프롬프트 앞이 `(Neuralplane)`으로 바뀌었는지 확인한 뒤 실행하시면 됩니다.

**7시간 학습이라 하나 더:** 위처럼 실행하면 터미널을 닫거나 VSCode가 꺼질 때 학습도 같이 종료됩니다. 터미널과 상관없이 계속 돌게 하려면 이렇게 실행하세요.

```bash
nohup ./train_control_realistic.sh > train_realistic.log 2>&1 &
tail -f train_realistic.log     # 진행 상황 보기 (Ctrl+C로 보기만 종료, 학습은 계속됨)
```


## 🧑 사용자  <sub>2026-11-13 05:38 UTC</sub>

지금 학습 시작했어


### 🤖 Claude  <sub>2026-11-13 05:38 UTC</sub>

학습이 정상적으로 돌고 있는지 확인하겠습니다.


### 🤖 Claude  <sub>2026-11-13 05:38 UTC</sub>

첫 PPO 업데이트가 끝나는지까지 확인하겠습니다. 한 번에 300대 × 3000 step을 모은 뒤 업데이트하므로 1~2분 정도 걸립니다.


### 🤖 Claude  <sub>2026-11-13 05:38 UTC</sub>

첫 체크포인트가 저장되는지 확인하고 있습니다. 결과가 나오면 바로 알려드리겠습니다.


## 🧑 사용자  <sub>2026-11-13 05:39 UTC</sub>

<task-notification>
<task-id>b3wntpbji</task-id>
<tool-use-id>toolu_01Q4bHV5XNvUxAYJVasSG1Zs</tool-use-id>
<output-file>/tmp/claude-1000/-home-jaeho-jaeho-ws-f16-combat-src-NeuralPlane/6a2fec3b-86c5-4365-8e71-5d70f0d14e0c/tasks/b3wntpbji.output</output-file>
<status>completed</status>
<summary>Background command "Wait for first checkpoint or process exit" completed (exit code 0)</summary>
</task-notification>


### 🤖 Claude  <sub>2026-11-13 05:39 UTC</sub>

학습이 정상적으로 시작됐고, 첫 PPO 업데이트까지 문제없이 끝났습니다.

## 확인 결과

- **업데이트 1회 완료:** 90만 step(300대 × 3000 step)을 모은 뒤 신경망 업데이트까지 마쳤고, 메모리 부족(OOM) 같은 오류 없이 학습 지표가 기록됐습니다. 첫 체크포인트 `episode_0`도 저장됐습니다.
- **GPU 메모리:** 약 1GB를 사용 중이고, 16GB 중 여유가 충분합니다.
- **첫 지표:** 평균 reward −330, `ratio` 0.9998. ratio는 업데이트 전후 정책이 얼마나 달라졌는지를 나타내는 값으로, 학습 초반에 1에 가까운 것은 정상입니다.
- **소요 시간:** 첫 업데이트 주기가 약 36초 걸렸습니다. 이 속도가 유지되면 333회 × 36초 ≈ **3.5시간**으로, 앞서 말씀드린 7시간보다 빨리 끝납니다. 다만 학습이 진행되며 episode 양상이 바뀌면 속도도 달라질 수 있어서 정확하지는 않습니다.

## 주의할 점

학습이 **지금 열려 있는 터미널에서 foreground로** 돌고 있습니다. 그 터미널 창을 닫거나 Ctrl+C를 누르면 학습이 중단되니, 끝날 때까지 그대로 두세요.

## 진행 상황 보는 법

다른 터미널을 하나 더 열고 실행합니다.

```bash
conda activate Neuralplane
cd ~/jaeho_ws/f16_combat/src/NeuralPlane/scripts
tensorboard --logdir runs
```

브라우저에서 `http://localhost:6006`을 열면 reward 곡선을 실시간으로 볼 수 있습니다. 가장 중요한 지표는 `average_episode_rewards`입니다. 이번 과제는 기존과 조건이 달라서, 초반 reward를 지난 학습과 직접 비교하지는 않습니다.

학습이 끝나면 기존 정책의 기준선 27.6%와 비교하겠습니다. 비교 항목은 성공률, 목표 pitch 구간별 성공률, 진동 지표(elevator 방향 반전율, heading 오차 표준편차)입니다.


## 🧑 사용자  <sub>2026-11-13 05:40 UTC</sub>

```
base) jaeho@jaeho:~/jaeho_ws/f16_combat/src/NeuralPlane$ conda activate Neuralplane
cd ~/jaeho_ws/f16_combat/src/NeuralPlane/scripts
tensorboard --logdir runs
TensorFlow installation not found - running with reduced feature set.

NOTE: Using experimental fast data loading logic. To disable, pass
    "--load_fast=false" and report issues on GitHub. More details:
    https://github.com/tensorflow/tensorboard/issues/4784

Serving TensorBoard on localhost; to expose to the network, use a proxy or pass --bind_all
TensorBoard 2.16.2 at http://localhost:6006/ (Press CTRL+C to quit)
E1113 14:39:39.992446 129979987777216 _internal.py:96] Error on request:
Traceback (most recent call last):
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/werkzeug/serving.py", line 362, in run_wsgi
    execute(self.server.app)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/werkzeug/serving.py", line 323, in execute
    application_iter = app(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/application.py", line 528, in __call__
    return self._app(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/application.py", line 569, in wrapper
    return wsgi_app(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/security_validator.py", line 91, in __call__
    return self._application(environ, start_response_proxy)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/path_prefix.py", line 68, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/experiment_id.py", line 73, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/empty_path_redirect.py", line 43, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/client_feature_flags.py", line 55, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/auth_context_middleware.py", line 38, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/application.py", line 551, in _route_request
    return self.exact_routes[clean_path](environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/werkzeug/wrappers/request.py", line 189, in application
    resp = f(*args[:-2] + (request,))
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/plugins/hparams/hparams_plugin.py", line 121, in get_experiment_route
    json_format.MessageToJson(
TypeError: MessageToJson() got an unexpected keyword argument 'including_default_value_fields'
E1113 14:39:40.137959 129979467691712 _internal.py:96] Error on request:
Traceback (most recent call last):
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/werkzeug/serving.py", line 362, in run_wsgi
    execute(self.server.app)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/werkzeug/serving.py", line 323, in execute
    application_iter = app(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/application.py", line 528, in __call__
    return self._app(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/application.py", line 569, in wrapper
    return wsgi_app(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/security_validator.py", line 91, in __call__
    return self._application(environ, start_response_proxy)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/path_prefix.py", line 68, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/experiment_id.py", line 73, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/empty_path_redirect.py", line 43, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/client_feature_flags.py", line 55, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/auth_context_middleware.py", line 38, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/application.py", line 551, in _route_request
    return self.exact_routes[clean_path](environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/werkzeug/wrappers/request.py", line 189, in application
    resp = f(*args[:-2] + (request,))
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/plugins/hparams/hparams_plugin.py", line 121, in get_experiment_route
    json_format.MessageToJson(
TypeError: MessageToJson() got an unexpected keyword argument 'including_default_value_fields'
```


### 🤖 Claude  <sub>2026-11-13 05:40 UTC</sub>

TensorBoard 오류의 원인을 확인하겠습니다. 버전만 조회하고, 아무것도 수정하지 않습니다.


### 🤖 Claude  <sub>2026-11-13 05:40 UTC</sub>

## 원인

TensorBoard와 protobuf 라이브러리의 **버전이 맞지 않아서** 생긴 오류입니다. 학습과는 무관합니다.

- 환경에 설치된 버전은 `tensorboard 2.16.2`, `protobuf 5.26.1`입니다.
- protobuf 5.26부터 `MessageToJson()` 함수의 인자 이름이 `including_default_value_fields`에서 `always_print_fields_with_no_presence`로 바뀌었습니다. 설치된 protobuf의 함수 시그니처를 직접 확인해 보니 실제로 옛 이름이 없습니다.
- 그런데 TensorBoard 2.16.2의 **HPARAMS(하이퍼파라미터) 탭** 코드는 아직 옛 이름으로 호출합니다([hparams_plugin.py:121](../../anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/plugins/hparams/hparams_plugin.py)). 그래서 `unexpected keyword argument` 오류가 납니다.

## 영향

- **학습:** 영향 없습니다. 별도 프로세스로 정상 진행 중입니다.
- **TensorBoard:** 서버는 정상 실행 중입니다(`Serving TensorBoard ... http://localhost:6006/`). 브라우저가 페이지를 열 때 HPARAMS 탭 데이터도 같이 요청해서 이 오류 로그가 찍히는 것뿐입니다. **SCALARS 탭(reward 곡선 등)은 정상적으로 보입니다.** 이 학습은 HPARAMS 탭을 쓰지 않으니 실질적인 손해도 없습니다.

## 해결 방법 (아직 적용 안 함)

| 방법 | 내용 | 비고 |
|---|---|---|
| A. 무시 (권장) | 지금은 그대로 사용 | SCALARS 탭이 정상이라 당장 필요 없음 |
| B. protobuf 낮추기 | 학습이 끝난 뒤 `pip install "protobuf<5"` | 이 환경에서 protobuf를 쓰는 패키지는 tensorboard뿐이라 부작용이 적음. `requirement.txt`에도 버전 고정 필요 |

방법 B를 학습 **중에** 하지 않는 게 좋은 이유가 있습니다. 학습 프로세스도 TensorBoard 로그 파일을 쓸 때 protobuf를 사용합니다. 실행 중인 프로세스는 이미 불러온 라이브러리를 메모리에 들고 있어서 대개 괜찮지만, 3시간 넘게 도는 학습에 굳이 위험을 줄 이유가 없습니다.

제 권장은 지금은 A로 두고, 오류 로그가 거슬리면 학습이 끝난 뒤 B를 적용하는 것입니다. B를 할지 정해 주시면 그때 적용하겠습니다.


## 🧑 사용자  <sub>2026-11-13 05:41 UTC</sub>

내 말은 지금 실시간으로 못본다는 거 얘기하는 데 무슨 소리야? 지금 뭐 잘못됐어?


### 🤖 Claude  <sub>2026-11-13 05:41 UTC</sub>

실제로 TensorBoard가 무엇을 보여주고 있는지 직접 확인해 보겠습니다.


### 🤖 Claude  <sub>2026-11-13 05:41 UTC</sub>

죄송합니다. 질문을 잘못 이해하고 오류 로그 얘기만 했습니다. 확인해 보니 **잘못된 것은 없고, 학습 데이터도 TensorBoard에 정상적으로 들어오고 있습니다.** 화면에서 안 보이는 데는 이유가 있습니다.

## TensorBoard가 실제로 갖고 있는 데이터

TensorBoard에 직접 조회해 보니, 새 학습의 reward 값이 이미 3개 들어와 있습니다.

| step | reward |
|---|---|
| 0.9M | −330 |
| 1.8M | −477 |
| 2.7M | −690 |

## 화면에서 안 보이는 이유

1. **지난 학습과 한 그래프에 겹쳐 그려집니다.** `runs` 폴더 전체를 열었기 때문에, x축이 지난 학습의 22.5억 스텝까지 잡힙니다. 새 학습의 270만 스텝은 그 축에서 0.1%라서 **왼쪽 끝 한 점에 뭉개져** 거의 안 보입니다.
2. **점이 천천히 찍힙니다.** 업데이트 1회(90만 스텝)마다 점이 하나씩 생기는데, 간격이 약 70초입니다. TensorBoard도 30초마다 새로고침하므로 실시간으로 쭉 움직이는 느낌은 아닙니다.

## 해결: 새 학습만 보기

TensorBoard 창에서 Ctrl+C로 끄고, 새 학습 폴더만 지정해 다시 실행하세요. 학습에는 영향이 없습니다.

```bash
tensorboard --logdir runs/2026-11-13_14-37-49_Control_control_realistic_F16_ppo_realistic_v1
```

또는 지금 화면에서 왼쪽 Runs 목록에 있는 지난 학습(`2026-11-10_...`)들의 체크를 해제해도 됩니다.

## 함께 알려드릴 것

**학습 시간 정정:** 점 사이 간격을 보니 업데이트 1회에 약 **70초**가 걸립니다. 앞서 첫 체크포인트 저장 시점(36초)만 보고 3.5시간이라고 했는데, 잘못된 추정이었습니다. 333회 × 70초 ≈ **6.5시간**으로, 처음 예상한 7시간에 가깝습니다.

**reward가 내려가는 것은 정상입니다:** −330에서 −690으로 떨어지는 중입니다. 지난 학습도 초반 1,800만 스텝 동안 −230에서 −864까지 떨어졌다가 회복했습니다. 초반에는 정책이 이것저것 시도하며 실패를 많이 겪는 탐험(exploration) 구간이라서 그렇습니다. 수천만 스텝 정도 지나서도 계속 내려가기만 하면 그때 점검하면 됩니다.


## 🧑 사용자  <sub>2026-11-13 05:42 UTC</sub>

지금 학습 껐는데...


### 🤖 Claude  <sub>2026-11-13 05:42 UTC</sub>

학습 상태를 먼저 확인하겠습니다.


### 🤖 Claude  <sub>2026-11-13 05:43 UTC</sub>

학습이 꺼진 것을 확인했습니다. TensorBoard는 아직 켜져 있습니다. 아마 TensorBoard를 끄려고 Ctrl+C를 누른 것이 학습 터미널에 들어간 것 같습니다. 앞서 터미널 두 개를 오가는 방식을 안내드린 제 설명이 헷갈리게 만든 탓도 있습니다.

## 피해: 거의 없음

약 4분, 업데이트 3회분만 진행된 상태였습니다. 처음부터 다시 시작하면 됩니다.

## 다시 시작하기

이번에는 **터미널과 분리해서** 실행하겠습니다. 이렇게 하면 Ctrl+C나 터미널 종료로 학습이 꺼지지 않습니다.

```bash
conda activate Neuralplane
cd ~/jaeho_ws/f16_combat/src/NeuralPlane/scripts

# 4분짜리 미완성 기록 정리 (TensorBoard 화면이 깔끔해짐, 선택사항)
rm -r runs/2026-11-13_14-37-49_Control_control_realistic_F16_ppo_realistic_v1

# 학습 시작 (터미널과 분리됨)
nohup ./train_control_realistic.sh > train_realistic.log 2>&1 &
```

- 시작 직후 `[1] 12345`처럼 번호가 나오고 프롬프트가 바로 돌아오면 정상입니다.
- 이제 이 터미널에서는 Ctrl+C를 눌러도, 창을 닫아도 학습이 계속됩니다.
- 일부러 학습을 멈추고 싶을 때는 `pkill -f train_F16sim`을 실행하세요.

## TensorBoard 보기

TensorBoard는 지금 켜진 것을 그대로 쓰면 됩니다. 새 학습 폴더가 생기면 자동으로 인식합니다. 화면 왼쪽 Runs 목록 위의 검색창(Filter runs)에 `realistic`이라고 입력하면 새 학습만 보입니다. 첫 점은 시작 후 1~2분 뒤에 나타납니다.

다시 시작하신 뒤 말씀해 주시면, 정상적으로 도는지 제가 확인하겠습니다.


## 🧑 사용자  <sub>2026-11-13 05:45 UTC</sub>

(Neuralplane) jaeho@jaeho:~/jaeho_ws/f16_combat/src/NeuralPlane/scripts$  ./train_control_realistic.sh
이것으로 다시 할게


### 🤖 Claude  <sub>2026-11-13 05:45 UTC</sub>

학습 프로세스가 다시 시작됐습니다. 첫 업데이트 결과가 기록되는지까지 확인하겠습니다.


### 🤖 Claude  <sub>2026-11-13 05:45 UTC</sub>

학습이 다시 정상적으로 돌고 있습니다. 첫 업데이트가 끝났고, reward −330이 기록되어 TensorBoard에도 들어왔습니다. 이 값은 아까 꺼진 학습의 첫 값과 정확히 같습니다. seed를 0으로 고정해 두었기 때문에, 같은 설정이면 같은 결과가 나와야 정상입니다.

학습 폴더는 `runs/2026-11-13_14-44-12_..._realistic_v1`이고, 약 6.5시간 뒤인 **21시 10분경** 끝날 예정입니다.

이번에도 학습이 지금 터미널에서 직접 돌고 있으니 두 가지만 지켜 주세요.
- **이 터미널에서는 Ctrl+C를 누르지 말고, 창도 닫지 마세요.** 노트북 절전 모드도 학습을 멈추게 하니 전원 연결을 유지하세요.
- TensorBoard는 **다른 터미널**에서 이미 실행 중입니다. 브라우저 Runs 검색창에 `realistic`을 입력하면 새 학습만 보입니다.

reward는 초반에 한동안 더 떨어지다가 회복하는 것이 정상입니다. 학습이 끝나면 기존 정책의 기준선 27.6%와 비교하겠습니다. 비교 항목은 성공률, 목표 pitch 구간별 성공률, 진동 지표(elevator 방향 반전율, heading 오차 표준편차)입니다.


## 🧑 사용자  <sub>2026-11-13 05:45 UTC</sub>

학습 하는 거 꺼봐. 내가 보고 싶어 되는거! 백 그라운드에서 돌아가는 거 말고


### 🤖 Claude  <sub>2026-11-13 05:46 UTC</sub>

학습을 껐습니다. 프로세스가 정상 종료됐고, 지금 돌고 있는 학습은 없습니다.

참고로, 제가 학습을 따로 백그라운드로 실행한 적은 없습니다. 방금 끈 것은 직접 실행하신 `./train_control_realistic.sh`(터미널 `pts/0`)였습니다. 저는 그 학습이 잘 도는지 TensorBoard 데이터를 조회해서 확인만 했습니다.

## 진행 상황을 직접 보면서 실행하기

터미널에서 아래처럼 실행하면 출력이 그 터미널에 바로 나옵니다.

```bash
./train_control_realistic.sh
```

다만 화면이 이런 이벤트 메시지로 가득 찹니다.

```
tensor(3, device='cuda:0') reset target!       ← 목표 도달(성공)한 비행기 수
tensor(1, device='cuda:0') extreme state!      ← 받음각 등 한계 초과로 실패
tensor(2, device='cuda:0') speed is too high!  ← 900 ft/s 초과로 실패
```

이 메시지들 사이에 약 70초마다 한 번씩 **학습 진행 요약**이 나옵니다.

```
 Scenario control_realistic Algo ppo Exp realistic_v1 updates 5/333 episodes, total num timesteps 4500000/300000000, FPS ...
average episode rewards is -512.3
```

요약만 깔끔하게 보고 싶으면 이렇게 실행하세요. 70초마다 진행률과 reward만 찍힙니다.

```bash
./train_control_realistic.sh 2>&1 | grep --line-buffered -E "updates|average episode rewards|Error|Traceback"
```

`Error|Traceback`을 넣은 이유는, 학습이 오류로 멈추면 그 메시지도 화면에 보이게 하기 위해서입니다.

**정리할 것:** 방금 중단된 미완성 폴더 `runs/2026-11-13_14-44-12_..._realistic_v1`이 남아 있습니다. TensorBoard 화면을 깔끔하게 하려면 `rm -r`로 지우셔도 됩니다.


## 🧑 사용자  <sub>2026-11-13 05:46 UTC</sub>

다 꺼. 다시 시작하자


### 🤖 Claude  <sub>2026-11-13 05:47 UTC</sub>

모두 꺼졌습니다. 방금 중단한 2분짜리 미완성 학습 폴더도 확인한 뒤 정리하겠습니다.


### 🤖 Claude  <sub>2026-11-13 05:47 UTC</sub>

학습과 TensorBoard를 모두 껐고, GPU도 비어 있습니다(15MB 사용). 중간에 멈춘 미완성 학습 폴더(`2026-11-13_14-44-12_..._realistic_v1`)는 지웠습니다. 체크포인트 1개뿐인 2분짜리 기록이었습니다. 지난 학습 기록은 그대로 있습니다.

이제 직접 보면서 시작하시면 됩니다. **터미널 두 개**를 사용합니다.

**터미널 1: 학습** (진행 요약만 보기)
```bash
conda activate Neuralplane
cd ~/jaeho_ws/f16_combat/src/NeuralPlane/scripts
./train_control_realistic.sh 2>&1 | grep --line-buffered -E "updates|average episode rewards|Error|Traceback"
```
- 약 70초마다 `updates 1/333 ...`과 `average episode rewards is ...`가 한 쌍씩 찍힙니다.
- 실패/성공 이벤트까지 전부 보고 싶으면 `| grep ...` 부분을 빼고 실행하세요.
- **이 터미널에서는 Ctrl+C를 누르지 마세요.** 누르면 학습이 멈춥니다.

**터미널 2: 그래프** (TensorBoard)
```bash
conda activate Neuralplane
cd ~/jaeho_ws/f16_combat/src/NeuralPlane/scripts
tensorboard --logdir runs
```
- 브라우저에서 `http://localhost:6006`을 열고, 왼쪽 Runs 검색창에 `realistic`을 입력합니다.
- 끌 때는 **반드시 이 터미널에서** Ctrl+C를 누르세요.
- 앞서 나온 HPARAMS 오류 로그는 이 창에 계속 찍혀도 무시하셔도 됩니다.

학습은 약 6.5시간 걸립니다. 노트북 전원을 연결하고 절전 모드에 들어가지 않게 해 두세요.


## 🧑 사용자  <sub>2026-11-13 05:49 UTC</sub>

지금 뭐가 되고 있어?


### 🤖 Claude  <sub>2026-11-13 05:49 UTC</sub>

지금 **학습 1개**와 **TensorBoard 1개**가 정상적으로 돌고 있습니다. 둘 다 직접 여신 터미널에서 실행 중이고, 확인한 시각은 14:49입니다.

| 프로세스 | 터미널 | 상태 |
|---|---|---|
| 학습 (`train_F16sim.py`) | pts/3 | 14:47에 시작, 정상 진행 중 |
| TensorBoard | pts/4 | 14:48에 시작, 새 학습 데이터 인식 중 |

- **학습 폴더:** `runs/2026-11-13_14-47-54_Control_control_realistic_F16_ppo_realistic_v1`
- **진행:** 333회 업데이트 중 첫 번째가 끝났습니다. 90만 스텝째의 평균 reward는 −330입니다.
- **GPU:** 약 1GB 사용, 사용률 31%. 실행 중인 학습이 하나뿐이라 중복 실행은 없습니다.
- **예상 종료:** 약 21시 15분경. 약 6.5시간 남았습니다.

지금 학습 터미널에는 약 70초마다 `updates N/333`과 reward 줄이 찍힙니다. TensorBoard에서는 `realistic`으로 필터하면 점이 하나씩 늘어나는 것을 볼 수 있습니다. 초반 몇십 번의 업데이트 동안 reward가 −600~−800대까지 떨어지는 것은 탐험 구간이라 정상입니다.


## 🧑 사용자  <sub>2026-11-13 05:49 UTC</sub>

```
(base) jaeho@jaeho:~$ conda activate Neuralplane
cd ~/jaeho_ws/f16_combat/src/NeuralPlane/scripts
tensorboard --logdir runs
TensorFlow installation not found - running with reduced feature set.

NOTE: Using experimental fast data loading logic. To disable, pass
    "--load_fast=false" and report issues on GitHub. More details:
    https://github.com/tensorflow/tensorboard/issues/4784

Serving TensorBoard on localhost; to expose to the network, use a proxy or pass --bind_all
TensorBoard 2.16.2 at http://localhost:6006/ (Press CTRL+C to quit)
E1113 14:48:31.532099 135862750795456 _internal.py:96] Error on request:
Traceback (most recent call last):
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/werkzeug/serving.py", line 362, in run_wsgi
    execute(self.server.app)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/werkzeug/serving.py", line 323, in execute
    application_iter = app(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/application.py", line 528, in __call__
    return self._app(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/application.py", line 569, in wrapper
    return wsgi_app(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/security_validator.py", line 91, in __call__
    return self._application(environ, start_response_proxy)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/path_prefix.py", line 68, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/experiment_id.py", line 73, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/empty_path_redirect.py", line 43, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/client_feature_flags.py", line 55, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/auth_context_middleware.py", line 38, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/application.py", line 551, in _route_request
    return self.exact_routes[clean_path](environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/werkzeug/wrappers/request.py", line 189, in application
    resp = f(*args[:-2] + (request,))
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/plugins/hparams/hparams_plugin.py", line 121, in get_experiment_route
    json_format.MessageToJson(
TypeError: MessageToJson() got an unexpected keyword argument 'including_default_value_fields'
E1113 14:48:31.622305 135862742402752 _internal.py:96] Error on request:
Traceback (most recent call last):
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/werkzeug/serving.py", line 362, in run_wsgi
    execute(self.server.app)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/werkzeug/serving.py", line 323, in execute
    application_iter = app(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/application.py", line 528, in __call__
    return self._app(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/application.py", line 569, in wrapper
    return wsgi_app(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/security_validator.py", line 91, in __call__
    return self._application(environ, start_response_proxy)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/path_prefix.py", line 68, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/experiment_id.py", line 73, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/empty_path_redirect.py", line 43, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/client_feature_flags.py", line 55, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/auth_context_middleware.py", line 38, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/application.py", line 551, in _route_request
    return self.exact_routes[clean_path](environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/werkzeug/wrappers/request.py", line 189, in application
    resp = f(*args[:-2] + (request,))
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/plugins/hparams/hparams_plugin.py", line 121, in get_experiment_route
    json_format.MessageToJson(
TypeError: MessageToJson() got an unexpected keyword argument 'including_default_value_fields'
E1113 14:48:39.181086 135862725617344 _internal.py:96] Error on request:
Traceback (most recent call last):
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/werkzeug/serving.py", line 362, in run_wsgi
    execute(self.server.app)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/werkzeug/serving.py", line 323, in execute
    application_iter = app(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/application.py", line 528, in __call__
    return self._app(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/application.py", line 569, in wrapper
    return wsgi_app(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/security_validator.py", line 91, in __call__
    return self._application(environ, start_response_proxy)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/path_prefix.py", line 68, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/experiment_id.py", line 73, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/empty_path_redirect.py", line 43, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/client_feature_flags.py", line 55, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/auth_context_middleware.py", line 38, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/application.py", line 551, in _route_request
    return self.exact_routes[clean_path](environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/werkzeug/wrappers/request.py", line 189, in application
    resp = f(*args[:-2] + (request,))
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/plugins/hparams/hparams_plugin.py", line 121, in get_experiment_route
    json_format.MessageToJson(
TypeError: MessageToJson() got an unexpected keyword argument 'including_default_value_fields'
```


### 🤖 Claude  <sub>2026-11-13 05:49 UTC</sub>

이 로그는 앞서 진단한 것과 **같은 오류**이고, 이번에도 문제없습니다.

- **원인:** TensorBoard 2.16.2의 HPARAMS 탭 코드가 protobuf 5.26에서 이름이 바뀐 인자(`including_default_value_fields`)를 쓰고 있습니다. 브라우저가 페이지를 열거나 새로고침할 때마다 이 탭 데이터도 요청해서, 그때마다 같은 오류가 찍힙니다.
- **영향 없음:** 방금 TensorBoard에 직접 조회해 보니 새 학습의 reward 데이터(90만 스텝, −330)가 정상적으로 제공되고 있습니다. 학습도 계속 돌고 있습니다. **SCALARS 탭**에서 그래프를 보시면 됩니다. 이 오류 메시지는 무시해도 됩니다.

오류 로그가 거슬리면 해결 방법은 `pip install "protobuf<5"`입니다. 다만 **학습이 끝난 뒤에** 하는 게 안전합니다. 실행 중인 학습도 로그 파일을 쓸 때 protobuf를 사용하는데, 도중에 라이브러리 파일이 바뀌면 나중에 불러오는 부분에서 버전이 섞여 학습이 멈출 위험이 있기 때문입니다. 학습이 끝난 뒤 적용할지 정해 주시면 그때 하겠습니다.


## 🧑 사용자  <sub>2026-11-13 05:49 UTC</sub>

근데, 조금 더 미니 배치 등 더 사용하게 하면 깨지려나? 지금 테스트 계속 해봐야 시간 단축할거아니야


### 🤖 Claude  <sub>2026-11-13 05:50 UTC</sub>

좋은 질문입니다. 실험을 여러 번 돌려야 하니 학습 속도가 곧 연구 속도입니다. 답하기 전에 메모리를 무엇이 차지하는지와 시간이 어디에 쓰이는지를 코드에서 확인하겠습니다.


### 🤖 Claude  <sub>2026-11-13 05:51 UTC</sub>

측정 결과, 메모리보다 훨씬 중요한 사실이 나왔습니다. **병렬 비행기 수를 늘려도 한 step에 걸리는 시간이 거의 그대로입니다.**

## 측정 결과 (현재 학습과 GPU를 같이 쓰며 측정)

| 병렬 비행기 수 | 1 step 시간 | 초당 처리 샘플 | 3000 step 수집 시간 | GPU 메모리 |
|---|---|---|---|---|
| **300 (현재)** | 17.8 ms | 16,833 | 53초 | 0.02 GB |
| 1000 | 18.3 ms | 54,688 | 55초 | 0.04 GB |
| 3000 (원저자 설정) | 19.8 ms | 151,267 | 59초 | 0.08 GB |

**왜 이렇게 되나:** GPU는 300대든 3000대든 한 번에 병렬로 계산합니다. 그래서 시간은 비행기 수보다 **step을 몇 번 진행하느냐**에 좌우됩니다. 지금은 GPU 사용률이 31%로, GPU를 놀리고 있는 상태입니다.

**현재 시간 분석:** 업데이트 1회 약 70초 중 **데이터 수집(rollout)이 53초**, 신경망 학습(update)이 약 17초입니다.

## 그럼 늘리면 깨지나?

메모리 위험은 두 곳에 있습니다.

1. **CPU RAM (데이터 버퍼):** 비행기 수에 비례해 커집니다. 지금 학습 프로세스가 3.1 GB이고, 남은 RAM은 23 GB입니다.
   - 1000대: 약 8~10 GB로 예상되어 **안전**합니다.
   - 3000대: 25 GB 이상으로 예상되어 **위험**합니다. RAM이 부족하면 노트북 전체가 느려지거나 프로세스가 강제 종료될 수 있습니다.
2. **GPU (학습 단계):** 예전 OOM의 원인이 여기였습니다. 미니배치 하나의 크기는 `비행기 수 × 3000 ÷ num-mini-batch`로 정해집니다.
   - 원래 설정(3000대, 5개로 나눔): 180만 샘플 → OOM
   - 지금(300대, 50개로 나눔): 1.8만 샘플, GPU 약 1 GB 사용
   - 1000대, 50개로 나누면: 6만 샘플(지금의 3.3배)이고, 약 2~3 GB로 예상되어 여유가 충분합니다.

## 주의: 속도만 바뀌는 게 아니라 학습 방식도 바뀝니다

총 3억 스텝은 그대로 두더라도 다음이 달라집니다.

| | 300대 (현재) | 1000대 |
|---|---|---|
| 정책 업데이트 횟수 | 333회 | **100회** |
| 업데이트 1회가 보는 데이터 | 90만 | 300만 |
| 예상 소요 시간 | 약 6.5시간 | **약 2.5~3시간** (추정) |

데이터를 많이 보고 업데이트하면 gradient가 덜 흔들려 안정적입니다. 대신 업데이트 횟수가 줄어서, 같은 스텝 수에서 학습이 덜 될 수도 있습니다. 어느 쪽이 나은지는 해 봐야 압니다. 1000대로 바꾸는 것은 원저자 설정(3000대)에 더 가까워지는 방향이기도 합니다.

**연구상 중요한 원칙:** 앞으로 비교할 실험들(smoothness 페널티 등)은 **모두 같은 설정**으로 돌려야 합니다. 그래서 설정을 바꿀 거라면 지금, 첫 실험 전에 정하는 것이 좋습니다.

## 제 권장

현재 학습(4분째)을 멈추고, **1000대, num-mini-batch 50**으로 다시 시작하는 것을 권합니다.
- 첫 업데이트 1~2회에서 GPU 메모리와 RAM을 실제로 확인하고, 문제가 있으면 바로 조정하면 됩니다.
- 이후 모든 실험을 이 설정으로 통일하면, 실험 1회당 약 3시간을 아낄 수 있습니다.

이 방향으로 진행할지 정해 주시면 학습 스크립트를 수정하겠습니다. 현재 학습은 그동안 계속 돌게 두겠습니다.


## 🧑 사용자  <sub>2026-11-13 05:52 UTC</sub>

그럼 2000대로 하면 되려나?


### 🤖 Claude  <sub>2026-11-13 05:52 UTC</sub>

2000대가 RAM에 들어가는지 추정하려면, 학습 단계에서 버퍼가 복사되는지 알아야 합니다. 코드를 확인하겠습니다.


### 🤖 Claude  <sub>2026-11-13 05:53 UTC</sub>

**2000대도 메모리상으로는 들어가지만 여유가 빠듯하고, 1000대에 비해 시간 이득은 크지 않습니다.** 그래서 1000대를 권합니다.

## RAM 실측 (CPU에서 버퍼만 만들어 학습 단계를 흉내 냄)

| 병렬 비행기 수 | 버퍼 크기 | 학습 단계 최대 사용량 | 학습 프로세스 전체 (예상) |
|---|---|---|---|
| 300 (현재) | 1.0 GB | 2.5 GB | 약 4.5 GB |
| 1000 | 3.4 GB | 8.3 GB (실측) | **약 10 GB** |
| 2000 | 6.8 GB | 약 16.6 GB (비례 계산) | **약 19 GB** |
| 3000 | 10.1 GB | 약 25 GB (비례 계산) | 약 27 GB → 불가 |

- **최대 사용량이 버퍼의 2.5배인 이유:** 학습 단계에서 버퍼 데이터를 섞기 좋은 형태로 바꾸며 복사본을 만들기 때문입니다([buffer.py:207-215](algorithms/utils/buffer.py#L207-L215)).
- **"프로세스 전체"는 실측값이 아닙니다.** 위 최대 사용량에 PyTorch/CUDA 기본 사용량 약 2 GB를 더한 추정치입니다.
- **2000대의 여유:** 노트북 RAM은 30 GB입니다. 지금 학습을 끄면 약 26 GB를 쓸 수 있습니다. 2000대는 19 GB를 쓰고, 남는 7 GB를 VSCode, 브라우저, TensorBoard, OS가 나눠 써야 합니다. 대개 돌아가겠지만, RAM이 모자라면 시스템이 학습 프로세스를 강제 종료할 수 있습니다.
- **GPU는 2000대도 문제없을 것으로 봅니다.** 미니배치가 12만 샘플(지금의 6.7배)이 되는데, 지금 1 GB를 쓰는 것으로 보아 수 GB 수준일 것으로 예상합니다.

## 시간: 2000대로 늘려도 많이 줄지 않는 이유

학습 시간은 두 부분으로 나뉩니다.
- **데이터 수집:** 비행기 수를 늘릴수록 줄어듭니다. 같은 시간에 더 많은 비행기를 날리기 때문입니다.
- **신경망 학습:** 총 데이터량(3억 × 16 epoch)이 같으므로 **비행기 수와 상관없이 거의 일정**합니다. 약 1.6시간입니다.

| | 데이터 수집 | 신경망 학습 | 합계 (추정) | 정책 업데이트 횟수 |
|---|---|---|---|---|
| 300대 | 4.9 h | 1.6 h | 6.5 h | 333회 |
| **1000대** | 1.5 h | ~1.5 h | **~3 h** | 100회 |
| 2000대 | 0.8 h | ~1.5 h | ~2.3 h | 50회 |

1000대에서 2000대로 가면 약 40분을 아낍니다. 그 대가로 RAM 위험이 커지고, 업데이트 횟수가 50회로 줄어 3억 스텝 안에 학습이 덜 될 가능성도 커집니다.

## 결론

**1000대, num-mini-batch 50**을 권합니다. 6.5시간이 약 3시간으로 줄고, 메모리 여유도 충분합니다. 2000대를 원하시면 가능은 합니다. 다만 그 경우 첫 업데이트 몇 회 동안 제가 RAM 사용량을 지켜보면서 진행하는 게 좋습니다.

어느 쪽으로 할지 정해 주시면, 현재 학습을 멈추고 스크립트를 수정한 뒤 다시 시작할 수 있게 준비하겠습니다.


## 🧑 사용자  <sub>2026-11-13 05:53 UTC</sub>

2000해보자! 여유로우면 뭐해~


### 🤖 Claude  <sub>2026-11-13 05:53 UTC</sub>

좋습니다. 2000대로 진행하겠습니다. 먼저 현재 학습을 멈추고 스크립트를 수정합니다.


### 🤖 Claude  <sub>2026-11-13 05:53 UTC</sub>

학습은 이미 꺼져 있었습니다. 직접 멈추신 것으로 보입니다. 14:53에 멈춘 5분짜리 미완성 폴더를 정리하고 스크립트를 수정하겠습니다.


### 🤖 Claude  <sub>2026-11-13 05:54 UTC</sub>

준비가 끝났습니다. 학습 터미널에서 직접 시작하시면 됩니다.

```bash
conda activate Neuralplane
cd ~/jaeho_ws/f16_combat/src/NeuralPlane/scripts
./train_control_realistic.sh 2>&1 | grep --line-buffered -E "updates|average episode rewards|Error|Traceback|Killed"
```

**바뀐 것:** 병렬 비행기 수 300→2000, 이 한 가지뿐입니다([train_control_realistic.sh:21](scripts/train_control_realistic.sh#L21)). 그 밖의 학습 설정은 같고, 5분 만에 멈춘 미완성 폴더는 정리했습니다.

**예상:**
- 업데이트 1회에 약 2~3분이 걸립니다. 300대일 때는 70초였는데, 한 번에 처리하는 데이터가 6.7배라서 길어집니다.
- 총 50회 업데이트로, 약 2.3시간이면 끝날 것으로 봅니다(추정).
- 터미널에는 `updates 1/50 ...` 형식으로 찍힙니다.

**RAM 감시:** 학습 프로세스가 뜨면 제가 자동으로 감지해서, 첫 업데이트 2회(약 15분) 동안 RAM 최대 사용량과 시스템 여유 메모리를 기록하고 결과를 알려드리겠습니다. 여유가 너무 빠듯하면 1000대로 낮추자고 말씀드리겠습니다.

TensorBoard는 학습 시작 후 다른 터미널에서 실행하시면 되고, 이번에도 학습 터미널에서는 Ctrl+C를 누르지 마세요.


## 🧑 사용자  <sub>2026-11-13 05:56 UTC</sub>

지금 했어


### 🤖 Claude  <sub>2026-11-13 05:56 UTC</sub>

실제 학습 프로세스는 34초 전에 시작됐고(PID 9428), 정상적으로 돌고 있습니다. 잘못 연결된 감시를 끄고 이 프로세스에 다시 연결하겠습니다.


### 🤖 Claude  <sub>2026-11-13 05:56 UTC</sub>

학습은 정상적으로 시작됐습니다(PID 9428, 2000대). 시작 30초 만에 RAM 약 6.4 GB를 쓰고 있는데, 데이터 버퍼(약 6.8 GB)를 채워 가는 중이라 예상대로입니다.

처음 띄운 감시 스크립트는 검색 문자열이 자기 명령줄에도 들어 있어서 학습 대신 자기 자신을 잡았습니다. 그 감시는 껐습니다(방금 뜬 "failed" 알림이 이것입니다). 지금은 학습 프로세스 PID 9428에 직접 연결한 새 감시가 돌고 있습니다.

RAM 사용량이 가장 커지는 순간은 데이터 수집이 끝나고 첫 신경망 업데이트가 시작될 때입니다. 시작 후 약 1분 뒤부터입니다. 약 15분 동안 최대 RAM 사용량과 시스템 여유 메모리를 기록한 뒤 결과를 알려드리겠습니다.


## 🧑 사용자  <sub>2026-11-13 05:58 UTC</sub>

```
^C(Neuralplane) jaeho@jaeho:~/jaeho_ws/f16_combat/src/NeuralPlane/scripts$ tensorboard --logdir runs
TensorFlow installation not found - running with reduced feature set.

NOTE: Using experimental fast data loading logic. To disable, pass
    "--load_fast=false" and report issues on GitHub. More details:
    https://github.com/tensorflow/tensorboard/issues/4784

Serving TensorBoard on localhost; to expose to the network, use a proxy or pass --bind_all
TensorBoard 2.16.2 at http://localhost:6006/ (Press CTRL+C to quit)
E1113 14:56:44.303097 125988058932928 _internal.py:96] Error on request:
Traceback (most recent call last):
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/werkzeug/serving.py", line 362, in run_wsgi
    execute(self.server.app)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/werkzeug/serving.py", line 323, in execute
    application_iter = app(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/application.py", line 528, in __call__
    return self._app(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/application.py", line 569, in wrapper
    return wsgi_app(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/security_validator.py", line 91, in __call__
    return self._application(environ, start_response_proxy)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/path_prefix.py", line 68, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/experiment_id.py", line 73, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/empty_path_redirect.py", line 43, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/client_feature_flags.py", line 55, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/auth_context_middleware.py", line 38, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/application.py", line 551, in _route_request
    return self.exact_routes[clean_path](environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/werkzeug/wrappers/request.py", line 189, in application
    resp = f(*args[:-2] + (request,))
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/plugins/hparams/hparams_plugin.py", line 121, in get_experiment_route
    json_format.MessageToJson(
TypeError: MessageToJson() got an unexpected keyword argument 'including_default_value_fields'
E1113 14:56:44.391424 125987555632832 _internal.py:96] Error on request:
Traceback (most recent call last):
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/werkzeug/serving.py", line 362, in run_wsgi
    execute(self.server.app)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/werkzeug/serving.py", line 323, in execute
    application_iter = app(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/application.py", line 528, in __call__
    return self._app(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/application.py", line 569, in wrapper
    return wsgi_app(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/security_validator.py", line 91, in __call__
    return self._application(environ, start_response_proxy)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/path_prefix.py", line 68, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/experiment_id.py", line 73, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/empty_path_redirect.py", line 43, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/client_feature_flags.py", line 55, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/auth_context_middleware.py", line 38, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/application.py", line 551, in _route_request
    return self.exact_routes[clean_path](environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/werkzeug/wrappers/request.py", line 189, in application
    resp = f(*args[:-2] + (request,))
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/plugins/hparams/hparams_plugin.py", line 121, in get_experiment_route
    json_format.MessageToJson(
TypeError: MessageToJson() got an unexpected keyword argument 'including_default_value_fields'
E1113 14:56:48.526136 125988050540224 _internal.py:96] Error on request:
Traceback (most recent call last):
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/werkzeug/serving.py", line 362, in run_wsgi
    execute(self.server.app)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/werkzeug/serving.py", line 323, in execute
    application_iter = app(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/application.py", line 528, in __call__
    return self._app(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/application.py", line 569, in wrapper
    return wsgi_app(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/security_validator.py", line 91, in __call__
    return self._application(environ, start_response_proxy)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/path_prefix.py", line 68, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/experiment_id.py", line 73, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/empty_path_redirect.py", line 43, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/client_feature_flags.py", line 55, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/auth_context_middleware.py", line 38, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/application.py", line 551, in _route_request
    return self.exact_routes[clean_path](environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/werkzeug/wrappers/request.py", line 189, in application
    resp = f(*args[:-2] + (request,))
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/plugins/hparams/hparams_plugin.py", line 121, in get_experiment_route
    json_format.MessageToJson(
TypeError: MessageToJson() got an unexpected keyword argument 'including_default_value_fields'
E1113 14:56:57.038451 125988050540224 _internal.py:96] Error on request:
Traceback (most recent call last):
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/werkzeug/serving.py", line 362, in run_wsgi
    execute(self.server.app)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/werkzeug/serving.py", line 323, in execute
    application_iter = app(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/application.py", line 528, in __call__
    return self._app(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/application.py", line 569, in wrapper
    return wsgi_app(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/security_validator.py", line 91, in __call__
    return self._application(environ, start_response_proxy)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/path_prefix.py", line 68, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/experiment_id.py", line 73, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/empty_path_redirect.py", line 43, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/client_feature_flags.py", line 55, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/auth_context_middleware.py", line 38, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/application.py", line 551, in _route_request
    return self.exact_routes[clean_path](environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/werkzeug/wrappers/request.py", line 189, in application
    resp = f(*args[:-2] + (request,))
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/plugins/hparams/hparams_plugin.py", line 121, in get_experiment_route
    json_format.MessageToJson(
TypeError: MessageToJson() got an unexpected keyword argument 'including_default_value_fields'
E1113 14:56:57.143942 125987564025536 _internal.py:96] Error on request:
Traceback (most recent call last):
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/werkzeug/serving.py", line 362, in run_wsgi
    execute(self.server.app)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/werkzeug/serving.py", line 323, in execute
    application_iter = app(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/application.py", line 528, in __call__
    return self._app(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/application.py", line 569, in wrapper
    return wsgi_app(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/security_validator.py", line 91, in __call__
    return self._application(environ, start_response_proxy)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/path_prefix.py", line 68, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/experiment_id.py", line 73, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/empty_path_redirect.py", line 43, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/client_feature_flags.py", line 55, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/auth_context_middleware.py", line 38, in __call__
    return self._application(environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/backend/application.py", line 551, in _route_request
    return self.exact_routes[clean_path](environ, start_response)
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/werkzeug/wrappers/request.py", line 189, in application
    resp = f(*args[:-2] + (request,))
  File "/home/jaeho/anaconda3/envs/Neuralplane/lib/python3.10/site-packages/tensorboard/plugins/hparams/hparams_plugin.py", line 121, in get_experiment_route
    json_format.MessageToJson(
TypeError: MessageToJson() got an unexpected keyword argument 'including_default_value_fields'
```

뭐 되는 거 맞아? 원래 이러나?


### 🤖 Claude  <sub>2026-11-13 05:58 UTC</sub>

붙여주신 로그 맨 앞에 `^C`가 보여서, 학습이 같이 꺼지지 않았는지부터 확인하겠습니다.


### 🤖 Claude  <sub>2026-11-13 05:58 UTC</sub>

네, 정상적으로 되고 있습니다. 붙여주신 `^C`는 TensorBoard 터미널(pts/4)에서 눌린 것이라, 학습(pts/3)에는 영향이 없었습니다.

## 지금 상태 (14:58 기준)

| 항목 | 상태 |
|---|---|
| 학습 (PID 9428) | 14:56에 시작, **첫 신경망 업데이트 진행 중** |
| GPU | 6.2 GB / 16 GB 사용, 사용률 83% (업데이트 중이라 높음, 정상) |
| RAM | 학습 프로세스 15.6 GB, 시스템 여유 11 GB |
| TensorBoard | 정상 실행 중 |

**그래프가 아직 안 보이는 이유:** 첫 점은 첫 업데이트가 **끝나야** 기록됩니다. 2000대는 업데이트 1회에 2~3분이 걸리니, 1~2분 안에 첫 점이 나타날 겁니다. TensorBoard 왼쪽 Runs 검색창에 `realistic`을 입력해 두세요.

**빨간 오류 로그는 원래 이렇습니다.** 앞서 진단한 것과 같은 HPARAMS 탭 오류입니다. 설치된 TensorBoard와 protobuf 버전이 맞지 않아, 페이지를 열거나 새로고침할 때마다 찍힙니다. 그래프(SCALARS 탭)와 학습에는 영향이 없으니 무시하셔도 됩니다. 학습이 끝난 뒤 원하시면 `protobuf<5`로 고칠 수 있습니다.

**RAM:** 여유가 11 GB 남아 있어서 지금까지는 괜찮습니다. 업데이트 중 최대 사용량은 예상치(약 19 GB)에 근접할 수 있습니다. 첫 업데이트 2회 동안의 최대치를 감시 중이니, 결과가 나오면 알려드리겠습니다.


## 🧑 사용자  <sub>2026-11-13 06:11 UTC</sub>

<task-notification>
<task-id>b16debxja</task-id>
<tool-use-id>toolu_012mM2Y7VqSNN1y3opsU4vCB</tool-use-id>
<output-file>/tmp/claude-1000/-home-jaeho-jaeho-ws-f16-combat-src-NeuralPlane/6a2fec3b-86c5-4365-8e71-5d70f0d14e0c/tasks/b16debxja.output</output-file>
<status>completed</status>
<summary>Background command "Watch training RAM over first updates" completed (exit code 0)</summary>
</task-notification>


### 🤖 Claude  <sub>2026-11-13 06:12 UTC</sub>

첫 업데이트 4회까지 학습은 정상적으로 진행됐습니다. 다만 **RAM 여유가 예상보다 훨씬 빠듯했습니다.**

## RAM 감시 결과 (14:57~15:12)

| 항목 | 값 |
|---|---|
| 학습 프로세스 최대 사용량 | **18.6 GB** (예상 약 19 GB와 일치) |
| 시스템 여유 메모리 최저치 | **1.0 GB** ⚠️ |
| 스왑(디스크를 메모리처럼 쓰는 비상 공간) | 7 GB, 아직 사용 0 |

- 학습 프로세스 자체는 예측대로였습니다.
- 그런데 그 밖의 프로그램(VSCode, 브라우저, TensorBoard 등)이 생각보다 RAM을 많이 써서, 업데이트가 몰리는 순간에는 여유가 1 GB까지 떨어졌습니다.
- 지금 당장 위험하지는 않습니다. 매 업데이트마다 같은 패턴이 반복될 뿐 점점 늘지 않고, 그래도 부족하면 스왑 7 GB가 받쳐 줍니다.
- 다만 학습 중에 **브라우저 탭을 많이 열거나 무거운 프로그램을 실행하면** 스왑을 쓰면서 노트북이 크게 느려지거나, 최악의 경우 시스템이 학습 프로세스를 강제 종료할 수 있습니다.

**제 판단:** 이대로 계속 진행합니다. 학습이 끝날 때까지 TensorBoard 탭 하나 정도만 열어 두고, 다른 무거운 작업은 피해 주세요. 다음 실험부터는 여유를 위해 1500대 정도로 낮추는 것을 권합니다.

## 학습 진행 상황

| step | 평균 reward | value_loss |
|---|---|---|
| 6M | −332 | 372 |
| 12M | −484 | 159 |
| 18M | −729 | 75 |
| 24M | −696 | 61 |

- **reward:** 초반 탐험 구간에서 떨어지다가, 24M에서 처음으로 반등하기 시작했습니다. 지난 학습과 같은 정상 패턴입니다.
- **value_loss 372 → 61:** critic이 "이 상태가 얼마나 좋은지" 예측하는 실력이 빠르게 늘고 있다는 뜻입니다. critic은 actor-critic 구조에서 상태의 가치를 평가하는 쪽 신경망입니다.

## 소요 시간 정정

업데이트 1회에 실제로 **약 225초**가 걸립니다. 데이터 수집은 약 60초였지만, 신경망 학습 단계가 제 추정보다 느렸습니다. 총 50회 × 225초 ≈ **3.1시간**으로, 앞서 말씀드린 2.3시간은 과소추정이었습니다. **18시 05분경** 종료 예정이고, 300대(6.5시간)에 비하면 여전히 절반 이하입니다.


## 🧑 사용자  <sub>2026-11-13 06:16 UTC</sub>

어때? 지금 학습 괜찮아? 잘 되고 있어? 컴퓨터 상태는 어때? 앞으로 조금 더 학습 많이 돌려도 될 것 같아?


### 🤖 Claude  <sub>2026-11-13 06:16 UTC</sub>

현재 학습 진행 상황과 컴퓨터 상태를 함께 확인하겠습니다.


### 🤖 Claude  <sub>2026-11-13 06:16 UTC</sub>

잘 되고 있습니다. 학습, 컴퓨터 모두 지금은 문제없습니다. 다만 RAM과 디스크는 앞으로 실험을 늘릴 때 신경 써야 할 부분입니다.

## 학습 상태 (15:16 기준, 20분 경과)

진행률은 3억 스텝 중 3,000만, **10%**입니다.

| step | 평균 reward | value_loss |
|---|---|---|
| 6M | −332 | 372 |
| 12M | −484 | 159 |
| 18M | −729 | 75 |
| 24M | −696 | 61 |
| **30M** | **−563** | 60 |

- **reward:** 18M에서 바닥(−729)을 찍고 −696, −563으로 **확실히 회복 중**입니다. 초반 탐험 구간을 지나 학습이 본격적으로 진행되는 패턴입니다.
- **value_loss:** 60 근처에서 안정됐습니다. critic이 상태의 가치를 꽤 정확히 예측하고 있다는 뜻입니다.
- **예상 종료:** 현재 속도(10%에 20분)면 **18시 15분경**입니다.

**참고: `policy_entropy_loss` 지표는 지금 해석하지 않겠습니다.** 처음부터 −0.0000475로 고정되어 있는데, 이 크기는 이론상 나와야 할 값과 맞지 않습니다. 로그를 기록하는 방식에 문제가 있을 가능성이 있습니다. 지난 보고서에서 이 값을 근거로 "탐험 부족"이라고 해석했는데, 그 해석도 다시 봐야 할 수 있습니다. 학습이 끝난 뒤 코드를 확인하겠습니다.

## 컴퓨터 상태

| 항목 | 값 | 판단 |
|---|---|---|
| GPU 온도 / 전력 | 58°C / 77 W | ✅ 여유 있음 |
| GPU 성능 제한(스로틀링) | 없음 | ✅ 과열로 속도가 떨어지는 일 없음 |
| GPU 메모리 | 6.2 / 16 GB | ✅ |
| RAM | 학습 최대 18.6 GB, 여유 최저 1 GB | ⚠️ 빠듯함 |
| 스왑 | 7 GB 중 0 사용 | ✅ 아직 비상 공간을 쓰지 않음 |
| **디스크** | **192 GB 중 16 GB 남음 (92%)** | ⚠️ 주의 |

## 앞으로 학습을 더 많이 돌려도 되나?

**네, 됩니다.** 다만 두 가지를 조정하면 좋겠습니다.

1. **학습 시간(스텝 수)은 늘려도 괜찮습니다.** 메모리 사용량은 비행기 수에만 좌우되고 학습 길이와는 무관합니다. GPU 온도도 여유가 있어 몇 시간 연속으로 돌려도 무리가 없습니다. 전원 연결과 통풍만 유지해 주세요.
2. **비행기 수는 1500대를 권합니다.** 2000대는 RAM 여유가 1 GB까지 떨어집니다. 1500대로 낮추면 업데이트 횟수도 늘고 여유도 약 5 GB 생깁니다. 시간은 3.1시간에서 약 3.5시간으로 조금 늘어나는 정도입니다.
3. **디스크 정리가 필요합니다.** 체크포인트는 크지 않지만(지난 22.5억 스텝 학습 전체가 약 3 GB), 남은 공간이 16 GB뿐이라 실험이 쌓이면 부족해집니다. 지난 학습에서 쓰지 않는 중간 체크포인트를 정리하면 공간을 확보할 수 있습니다.

**3억 스텝으로 충분한지**는 이번 학습이 끝날 때 판단할 수 있습니다. 끝날 때까지 reward가 계속 오르고 있으면 다음 실험부터 스텝을 늘리고, 일찍 정체되면 지금 길이를 유지하면 됩니다.


## 🧑 사용자  <sub>2026-11-13 06:19 UTC</sub>

알겠어. 우선 학습이 될 동안 기다리면 되는 것이지?


### 🤖 Claude  <sub>2026-11-13 06:19 UTC</sub>

네, 이제 학습이 끝날 때까지 기다리시면 됩니다. **18시 15분경** 끝날 예정입니다.

**기다리는 동안 지킬 것:**
- 학습 터미널에서는 Ctrl+C를 누르지 말고, 창도 닫지 마세요.
- 노트북 전원 연결을 유지하고, 절전 모드에 들어가지 않게 해 주세요.
- 브라우저 탭을 많이 열거나 무거운 프로그램을 실행하는 것은 피해 주세요. RAM 여유가 빠듯합니다.

TensorBoard에서 reward 곡선이 올라가는 것을 지켜보시면 됩니다. 중간에 reward가 다시 크게 떨어지거나 학습 터미널에 `Error`, `Killed`가 보이면 바로 알려 주세요.

**학습이 끝나면 할 일:**
1. 기존 정책 기준선(27.6%)과 성공률 비교
2. 목표 pitch 구간별 성공률, 진동 지표(elevator 방향 반전율, heading 오차 표준편차) 측정
3. 결과를 보고 다음 실험 결정 (smoothness 페널티, 학습 길이 등)

기다리는 동안 PPO 강의를 들으시면 좋습니다. TensorBoard에 나오는 `ratio`, `value_loss`, `policy_loss`가 각각 무엇인지 강의 내용과 바로 연결되어서, 학습 곡선이 훨씬 잘 읽힐 겁니다.


## 🧑 사용자  <sub>2026-11-13 06:21 UTC</sub>

알겠어. 강의 들을 게


### 🤖 Claude  <sub>2026-11-13 06:21 UTC</sub>

좋습니다. 강의 잘 들으세요.

PPO 강의에서 다음 세 가지에 주목하시면, 지금 TensorBoard에 나오는 지표와 바로 연결됩니다.

- **clipping:** `ratio`가 1에서 너무 멀어지지 않게 막는 장치입니다. 지금 학습에서 ratio가 1에 가깝게 나오는 이유와 연결됩니다.
- **advantage(GAE):** "이 행동이 평균보다 얼마나 좋았나"를 계산하는 방법입니다. critic의 예측(`value_loss`)이 왜 중요한지와 연결됩니다.
- **entropy bonus:** 탐험을 유지시키는 항입니다. 학습이 끝나면 확인하기로 한 `policy_entropy_loss`와 연결됩니다.

학습이 끝나면 말씀해 주세요. 결과 분석을 같이 하겠습니다.


## 🧑 사용자  <sub>2026-11-13 06:38 UTC</sub>

성능이 전보다 빠르게 학습되는 것 같은데? 그치? 빠른 시간안에! 그리고 지금 항공기 현실만 반영했고 다른 거 학습 측면에서는 안 바꿨잖아


### 🤖 Claude  <sub>2026-11-13 06:38 UTC</sub>

실제 데이터로 비교해 보겠습니다. 지난 학습과 이번 학습의 reward를 **같은 스텝 기준**과 **같은 경과 시간 기준**으로 나란히 뽑아 보겠습니다.


### 🤖 Claude  <sub>2026-11-13 06:38 UTC</sub>

## 1. 빨라진 것은 맞지만, "학습을 더 잘한다"와는 구분해야 합니다

| 기준 | 지난 학습 (300대) | 이번 학습 (2000대) |
|---|---|---|
| 6,000만 스텝 도달 시간 | 78분 | **39분** |
| 같은 6,000만 스텝에서 reward | −369 | −306 |
| 곡선 모양 | 1,800만 스텝에서 바닥 후 회복 | 1,800만 스텝에서 바닥 후 회복 |

**확실한 것:** 같은 양의 경험을 **2배 빠르게** 쌓고 있습니다. 병렬 비행기 수를 늘린 효과입니다.

**아직 말할 수 없는 것:** "같은 경험으로 더 잘 배운다"는 아직 모릅니다. reward 숫자를 직접 비교할 수 없기 때문입니다.
- 이번 과제는 목표 pitch가 ±60°(전에는 ±172°), 목표 속도 변화가 ±150 ft/s(전에는 ±300 ft/s)입니다. 목표가 가까우니 오차 벌점이 원래 작게 나옵니다.
- 대신 속도·고도 범위를 벗어나면 실패하는 조건이 새로 생겼습니다.
- 즉 시험 문제 자체가 바뀌었으니, 점수만으로 실력을 비교하면 안 됩니다. 공정한 비교는 학습이 끝난 뒤 **같은 조건에서 성공률을 측정**해서 하겠습니다.

곡선 모양이 비슷하다는 것은 좋은 신호입니다. 현실적인 한계를 넣었는데도 학습이 무너지지 않고 같은 패턴으로 진행되고 있다는 뜻입니다.

## 2. 정정: 학습 측면에서도 바뀐 것이 있습니다

항공기 현실화만 한 것이 아니라, 학습 설정도 **두 가지** 바뀌었습니다.

| 구분 | 항목 | 지난 학습 | 이번 학습 |
|---|---|---|---|
| **항공기/과제** | 조종면·추력 한계, 목표 범위, 속도·고도 범위 | 비현실적 | 현실화 |
| **학습 설정** | 병렬 비행기 수 | 300 | **2000** |
| | 총 학습 스텝 | 22.5억 | **3억** |
| 그대로 | reward 함수, 관측, 신경망 구조, 학습률, PPO 설정(epoch, clip, entropy 계수, gamma), 미니배치 개수(50) | | |

**비행기 수가 바뀌면 학습 방식이 달라지는 이유:**
- 업데이트 1회가 보는 데이터가 90만에서 **600만**으로 늘었습니다.
- 미니배치 개수는 50으로 같지만, 미니배치 하나의 크기가 6.7배 커졌습니다.
- 3억 스텝 동안 정책 업데이트 횟수는 **50회**입니다. 지난 학습은 같은 3억 스텝에 333회였습니다.

그래서 이번 결과가 지난번과 다르게 나와도, 그것이 **현실화 때문인지 학습 설정 때문인지 구분할 수 없습니다.** 실험 기록에 이 점을 명시해 두겠습니다.

앞으로의 실험(smoothness 페널티 등)은 이번 학습을 기준선으로 삼고 **이 설정 그대로** 비교할 것이므로, 그 비교들은 공정합니다.


## 🧑 사용자  <sub>2026-11-13 06:43 UTC</sub>

아까 성능은 몇이였지? REWARD


### 🤖 Claude  <sub>2026-11-13 06:43 UTC</sub>

지난 학습(22.5억 스텝, 54시간)의 최종 성능은 다음과 같습니다.

| 지표 | 값 |
|---|---|
| **평균 reward (마지막 구간, 22억~22.5억 스텝)** | **−222** (범위 −249 ~ −192) |
| 정체 구간 평균 (1.5억 스텝 이후) | −215 |
| 성공률 (전체 목표) | 50.1% (보고서), 53.2% (오늘 재측정) |
| 성공률 (도달 가능한 목표만) | 88.7% |

이번 학습은 15:43 기준 6,600만 스텝에서 **−288**이고, 계속 오르는 중입니다.

다만 앞서 말씀드린 이유로 **−222와 −288을 직접 비교하면 안 됩니다.** 과제(목표 범위, 실패 조건)가 바뀌어서 reward의 기준 자체가 다릅니다. 이번 학습이 −222를 넘든 못 넘든, 그것만으로는 더 잘했다거나 못했다고 말할 수 없습니다.

비교할 수 있는 지표는 학습이 끝난 뒤 같은 조건에서 측정할 **성공률**입니다. 이번 과제 조건에서 기존 정책은 **27.6%**였으니, 새 정책이 이 숫자를 얼마나 넘는지가 진짜 성능 비교입니다.


## 🧑 사용자  <sub>2026-11-13 06:44 UTC</sub>

알곘어. 기다릴게


### 🤖 Claude  <sub>2026-11-13 06:44 UTC</sub>

네, 학습은 18시 15분경 끝날 예정입니다. 끝나면 말씀해 주세요. 성공률 비교와 진동 지표 측정을 바로 진행하겠습니다.


## 🧑 사용자  <sub>2026-11-13 07:12 UTC</sub>

이거 현재 데이터를 차트로 보자!


### 🤖 Claude  <sub>2026-11-13 07:12 UTC</sub>

차트를 만들고 있는데, 한글 글꼴이 인식되지 않아 그 부분을 고치는 중입니다.


### 🤖 Claude  <sub>2026-11-13 07:13 UTC</sub>

16시 13분 기준 학습 진행 차트를 만들었습니다. 학습은 잘 되고 있습니다. VSCode에서 이 파일을 열면 볼 수 있습니다.

/tmp/claude-1000/-home-jaeho-jaeho-ws-f16-combat-src-NeuralPlane/6a2fec3b-86c5-4365-8e71-5d70f0d14e0c/scratchpad/training_progress.png

## 차트 읽는 법

**위: 평균 episode reward (가장 중요)**
- 1,800만 스텝에서 바닥(−729)을 찍은 뒤 **꾸준히 오르고 있습니다.** 1억 200만 스텝(34%)에서 **−133**입니다.
- 지난 학습은 1.5억 스텝 이후 −200대에서 정체됐는데, 이번 곡선은 아직 정체 없이 오르는 중입니다. 다만 앞서 말씀드렸듯 과제가 달라 reward 숫자를 직접 비교할 수는 없습니다.
- 회색 영역은 아직 학습하지 않은 구간입니다. 오른쪽으로 갈수록 채워집니다.

**왼쪽 아래: value_loss**
- 초반 372에서 빠르게 떨어져 **60~75에서 안정**됐습니다. critic이 "이 상태가 얼마나 좋은지"를 안정적으로 예측하고 있다는 뜻입니다.

**오른쪽 아래: critic_grad_norm**
- 업데이트 때 critic 신경망이 얼마나 크게 바뀌려 했는지를 나타내는 값입니다. 280대에서 449로 서서히 오르고 있습니다.
- 지금은 걱정할 수준이 아닙니다. 지난 학습에서는 496~1101 사이를 오갔습니다. 또 실제 업데이트 크기는 `--max-grad-norm 2` 설정으로 잘려서 적용되므로, 이 숫자가 커져도 학습이 바로 불안정해지지는 않습니다. 계속 크게 치솟으면 그때 점검하겠습니다.

**종료 시각 정정:** 지금 속도로는 약 **18시 35분**에 끝납니다(남은 시간 약 2시간 20분). 앞서 18시 15분으로 말씀드렸는데, 실제 진행 속도로 다시 계산한 값입니다.

차트를 다시 그리고 싶을 때는 같은 스크립트를 다시 실행하면 그 시점 기준으로 새로 만들어집니다.

```bash
~/anaconda3/envs/Neuralplane/bin/python /tmp/claude-1000/-home-jaeho-jaeho-ws-f16-combat-src-NeuralPlane/6a2fec3b-86c5-4365-8e71-5d70f0d14e0c/scratchpad/plot_progress.py
```


## 🧑 사용자  <sub>2026-11-13 07:15 UTC</sub>

track chart 보고 싶다고 한 것이야


### 🤖 Claude  <sub>2026-11-13 07:15 UTC</sub>

3D 비행 궤적(track chart)을 말씀하신 거군요. 지금 학습 중인 최신 체크포인트로 비행기 한 대를 날려서, 그 궤적을 그림처럼 시간에 따라 색이 변하는 3D 선으로 그리겠습니다. 먼저 기존 렌더링 코드와 사용할 체크포인트를 확인합니다.


### 🤖 Claude  <sub>2026-11-13 07:17 UTC</sub>

두 가지를 고치겠습니다. 성공/실패 기호(✔/✘)가 글꼴에 없어 네모로 깨졌고, 위쪽 설명문이 첫 번째 비행기 제목과 겹쳤습니다.


### 🤖 Claude  <sub>2026-11-13 07:18 UTC</sub>

목표를 함께 표시한 3D 궤적 차트를 만들었습니다. VSCode에서 이 파일을 열면 됩니다.

/tmp/claude-1000/-home-jaeho-jaeho-ws-f16-combat-src-NeuralPlane/6a2fec3b-86c5-4365-8e71-5d70f0d14e0c/scratchpad/track_chart.png

이번 그림은 체크포인트 `episode_10`, 약 6,600만 스텝 시점의 정책입니다. 학습은 지금 1억 스텝을 넘었지만, 체크포인트가 업데이트 10회마다만 저장되어 이것이 가장 최신입니다.

## 차트 보는 법

- **왼쪽 3D:** 파란 선이 실제 궤적이고, 진할수록 나중입니다. **주황 점선과 ★는 목표 방향**, 즉 목표 pitch·heading으로 곧게 날아갈 때의 방향입니다.
- **오른쪽:** pitch, heading, 속도 각각의 **실제값(파랑)과 목표(주황 점선)**입니다. 주황 띠는 **성공 허용 범위**입니다. 세 값이 **동시에** 띠 안에 들어가야 성공합니다.

## 이 시점 정책의 결과: 4대 중 1대 성공

| 비행기 | 결과 | 관찰 |
|---|---|---|
| 1 | **성공 (4.2초)** | pitch, heading, 속도가 함께 목표로 수렴하는 깔끔한 비행 |
| 2 | 실패 (50초) | heading은 5초 만에 목표에 도달해 25초간 유지. 하지만 **속도가 588→390 ft/s로 떨어짐** |
| 3 | 실패 (50초) | 목표 속도는 617인데 **890 ft/s까지 가속**(한계 900 직전). heading도 점점 벗어남 |
| 4 | 실패 (50초) | heading은 12초에 목표 도달 후 대체로 유지. 하지만 **목표 723인데 속도가 400대로 떨어짐** |

## 이 시점 정책의 약점: 속도(에너지) 관리

heading 추종은 꽤 배웠는데, **속도를 목표에 맞추는 법은 아직 못 배웠습니다.**

- 기수를 들면(2번, 4번) 속도가 떨어지고, 수평으로 가속하면(3번) 속도가 계속 붙습니다.
- 이번 현실화에서 **역추력이 사라졌습니다**(추력 1,000~19,000 lbs). 그래서 감속하려면 기수를 들어 속도를 고도로 바꾸는 식의 에너지 관리가 필요합니다. 실제 조종사가 하는 것과 같은 문제를 이제 정책이 풀어야 하는 것입니다.
- 3번 비행기는 pitch가 ±10° 안에서 자잘하게 흔들리는 것도 보입니다. 나중에 진동 지표로 정량 측정하겠습니다.

다음 체크포인트(`episode_20`, 약 1억 2,600만 스텝)는 곧 저장됩니다. 학습이 진행된 뒤 같은 스크립트를 다시 실행하면 최신 체크포인트로 **같은 4대, 같은 목표**의 비행을 다시 그립니다. 그래서 학습이 진행되며 무엇이 나아졌는지 직접 비교할 수 있습니다.

```bash
~/anaconda3/envs/Neuralplane/bin/python /tmp/claude-1000/-home-jaeho-jaeho-ws-f16-combat-src-NeuralPlane/6a2fec3b-86c5-4365-8e71-5d70f0d14e0c/scratchpad/track_chart.py
```


## 🧑 사용자  <sub>2026-11-13 07:18 UTC</sub>

Png? 이거 움직이는 것으로는 안나오나?


### 🤖 Claude  <sub>2026-11-13 07:18 UTC</sub>

GIF 애니메이션으로 만들겠습니다. 비행기마다 3D 궤적이 그려지면서 진행되고, 오른쪽 pitch / heading / 속도 그래프도 목표 띠와 함께 실시간으로 따라가도록 하겠습니다. 먼저 차트 스크립트가 시뮬레이션 결과를 파일로 저장하게 하겠습니다. 그래야 정적 차트와 애니메이션이 **같은 비행**을 보여줍니다.


### 🤖 Claude  <sub>2026-11-13 07:21 UTC</sub>

움직이는 GIF로 만들었습니다. 비행기마다 한 파일씩입니다.

| 파일 | 내용 | 재생 속도 |
|---|---|---|
| /tmp/claude-1000/-home-jaeho-jaeho-ws-f16-combat-src-NeuralPlane/6a2fec3b-86c5-4365-8e71-5d70f0d14e0c/scratchpad/track_anim_plane1.gif | 비행기 1: 성공 (4.2초) | 0.4배속 (짧아서 느리게) |
| /tmp/claude-1000/-home-jaeho-jaeho-ws-f16-combat-src-NeuralPlane/6a2fec3b-86c5-4365-8e71-5d70f0d14e0c/scratchpad/track_anim_plane2.gif | 비행기 2: 실패 (속도 저하) | 4.8배속 |
| /tmp/claude-1000/-home-jaeho-jaeho-ws-f16-combat-src-NeuralPlane/6a2fec3b-86c5-4365-8e71-5d70f0d14e0c/scratchpad/track_anim_plane3.gif | 비행기 3: 실패 (과속) | 4.8배속 |
| /tmp/claude-1000/-home-jaeho-jaeho-ws-f16-combat-src-NeuralPlane/6a2fec3b-86c5-4365-8e71-5d70f0d14e0c/scratchpad/track_anim_plane4.gif | 비행기 4: 실패 (속도 저하) | 4.8배속 |

## 화면 구성

- **왼쪽 3D:** 비행기(▲)가 날아가며 궤적이 그려집니다. 주황 점선과 ★는 목표 방향입니다. 끝나면 ▲가 초록(성공) 또는 빨강(실패)으로 바뀝니다.
- **오른쪽:** pitch, heading, 속도의 실제값(파랑)이 목표(주황 점선)와 허용 범위(주황 띠)에 대해 실시간으로 그려집니다. 각 그래프 오른쪽 위에 현재값과 목표값이 나오고, 범위 안이면 "(범위 안)"이 표시됩니다.
- **위쪽 상태줄:** `t = 29.0초  범위 안: 1/3`처럼, 세 목표 중 몇 개를 동시에 만족하는지 보여줍니다. 3/3이 되는 순간 성공입니다.
- 마지막 장면은 2초간 멈춰서 결과를 볼 수 있게 했습니다.

예를 들어 비행기 2를 보면, heading은 5초 만에 목표 범위에 들어와 30초 가까이 유지됩니다. 그런데 속도가 처음부터 500 ft/s로 떨어진 채 회복하지 못해서 끝까지 1/3에 머무는 과정이 그대로 보입니다.

이번 GIF도 체크포인트 `episode_10`(약 6,600만 스텝)의 정책입니다. 다음 체크포인트(`episode_20`)가 아직 저장되지 않았습니다. 학습이 더 진행된 뒤 아래 두 명령을 차례로 실행하면, 최신 체크포인트로 **같은 4대, 같은 목표**의 정지 차트와 GIF가 새로 만들어집니다.

```bash
cd /tmp/claude-1000/-home-jaeho-jaeho-ws-f16-combat-src-NeuralPlane/6a2fec3b-86c5-4365-8e71-5d70f0d14e0c/scratchpad
~/anaconda3/envs/Neuralplane/bin/python track_chart.py && ~/anaconda3/envs/Neuralplane/bin/python track_anim.py
```

두 번째 명령은 GIF 4개를 만드는 데 약 1분 반이 걸립니다. 특정 비행기만 만들려면 `track_anim.py 2`처럼 번호를 붙이면 됩니다.


## 🧑 사용자  <sub>2026-11-13 08:06 UTC</sub>

<ide_opened_file>The user opened the file /home/jaeho/jaeho_ws/f16_combat/src/NeuralPlane/envs/models/F16_model.py in the IDE. This may or may not be related to the current task.</ide_opened_file>
어때? 노트북 성능 아직 충분하지? 더 학습 많이 한 번에 해도 되겠지?


### 🤖 Claude  <sub>2026-11-13 08:06 UTC</sub>

현재 상태를 다시 측정해서 답하겠습니다.


### 🤖 Claude  <sub>2026-11-13 08:07 UTC</sub>

노트북은 2시간 넘게 학습을 돌리는 동안 안정적이었습니다. 다만 **"한 번에 더 많이"는 의미에 따라 답이 다릅니다.** 학습을 길게 돌리는 것은 괜찮지만, 여러 개를 동시에 돌리거나 규모를 더 키우는 것은 권하지 않습니다.

## 현재 상태 (17:06, 학습 2시간 10분째)

| 항목 | 값 | 판단 |
|---|---|---|
| GPU 온도 | 60°C | ✅ 2시간 넘게 안정 |
| GPU 사용률 | 98% (업데이트 중) | ⚠️ 이미 거의 한계까지 사용 중 |
| GPU 성능 제한 | 전력 상한(SW power cap)에 걸림 | 노트북 GPU의 정상 동작. 과열 때문이 아님 |
| RAM | 학습 15.6 GB, 여유 10.9 GB (업데이트 순간엔 약 1 GB) | ⚠️ 빠듯하지만 안정적 |
| 스왑 | 2시간 동안 **한 번도 사용 안 함** | ✅ RAM 부족으로 디스크를 쓴 적 없음 |
| 디스크 | 16 GB 남음 (92%) | ⚠️ 정리 필요 |

## "한 번에 더 많이" 학습해도 되나?

| 방식 | 가능? | 이유 |
|---|---|---|
| **학습을 더 길게** (예: 3억 → 6억 스텝) | ✅ 가능 | 메모리 사용량은 길이와 무관합니다. 온도도 안정적이라 시간만 더 걸립니다 |
| **학습 2개 동시에** | ❌ 불가 | 하나가 RAM을 최대 18.6 GB 쓰므로 둘이면 RAM이 부족합니다. GPU도 이미 98%라서, 동시에 돌려도 각각 절반 속도가 되어 이득이 없습니다 |
| **비행기 수 더 늘리기** (2000대 초과) | ❌ 비추천 | RAM 여유가 업데이트 순간 1 GB뿐입니다. GPU도 이미 포화 상태라 속도 이득이 거의 없습니다 |

**결론:** 2000대가 이 노트북의 실질적인 최대치입니다. 실험을 늘리려면 **하나씩 순서대로, 필요하면 길게** 돌리는 방식이 맞습니다. 여러 설정을 동시에 비교해야 할 만큼 실험이 많아지면, 그때는 클라우드 GPU를 고려할 단계입니다.

## 학습 진행

| step | 144M | 150M | 156M | 162M | 168M |
|---|---|---|---|---|---|
| reward | −81 | −77 | −76 | −60 | −71 |

- 1억 스텝 시점의 −133에서 −60~−80대까지 올라왔습니다.
- 다만 최근에는 오르는 속도가 느려지며 **정체 구간에 들어가는 조짐**이 보입니다.
- 속도가 처음보다 느려져서 끝나는 시각은 **18시 45분경**으로 예상합니다.

학습이 끝나면 최종 곡선을 보고 판단하겠습니다. 끝까지 정체되면 3억 스텝으로 충분한 것이고, 계속 오르면 다음 실험은 더 길게 돌리면 됩니다.


## 🧑 사용자  <sub>2026-11-13 08:30 UTC</sub>

리워드가 많이 줄었네~ 이 전이랑 정말 학습 방법에 따라서 달랐던 것일까? 실제 항공기 반영했다고 이렇게 좋아지지는 않을 것 같은데?


### 🤖 Claude  <sub>2026-11-13 08:31 UTC</sub>

좋은 의심입니다. 말씀하신 대로 reward 개선의 상당 부분은 **과제가 쉬워져서 생긴 착시**일 가능성이 큽니다. 추측으로 답하지 않고 측정으로 나눠 보겠습니다. 먼저 학습 중 표시되는 reward가 어떻게 계산되는지 확인합니다.


### 🤖 Claude  <sub>2026-11-13 08:33 UTC</sub>

말씀하신 의심이 반은 맞습니다. **reward 숫자가 크게 좋아진 건 대부분 과제가 바뀐 효과**입니다. 하지만 같은 과제에서 공정하게 비교하면, 새 정책이 **실제로도** 훨씬 잘 비행합니다. 교차 평가로 확인했습니다(200대 × 3000 step, CPU).

## 교차 평가 결과

| 정책 | 과제 | 성공률 | episode당 reward |
|---|---|---|---|
| 기존 정책 (22.5억 스텝, 54시간) | 기존 과제 | 59.9% | −178 |
| 기존 정책 | **새 과제** | 28.5% | −236 |
| **새 정책** (약 1.86억 스텝, 약 2.5시간) | **새 과제** | **82.6%** | **+24.5** |

평가는 CPU로 돌렸는데, 오늘 오전 GPU 평가(53.2%, 27.6%)와 몇 % 차이가 납니다. 계산 장치에 따른 수치 차이와 표본 오차 범위로 보입니다.

## 읽는 법

**1. 같은 새 과제에서 새 정책 82.6% vs 기존 정책 28.5%: 실력 향상은 진짜입니다.**
같은 시험지로 비교한 것이라 reward 기준 차이가 없습니다. 다만 이것은 "학습 방법이 좋아서"라기보다, **새 정책이 이 과제(현실적인 기체)에 맞춰 학습했기 때문**입니다. 기존 정책은 비현실적인 조종면으로 배웠으니 새 기체에서 못 나는 게 당연합니다.

**2. 학습 중 reward가 −222에서 −70으로 좋아진 것: 대부분 과제 변화 때문입니다.**
기존 과제에는 **도달 불가능한 목표가 42%** 있었습니다. 그런 episode는 무조건 50초 동안 큰 오차 벌점을 쌓다가 −200으로 끝나서 평균을 크게 끌어내렸습니다. 새 과제에서는 그런 목표를 없앴으니 점수 기준 자체가 올라간 것입니다.

**3. 실력만 따지면 비슷한 수준입니다.**
오늘 오전 측정에서, 기존 정책은 **도달 가능한 목표만 보면 88.7%** 성공했습니다. 새 정책은 82.6%입니다. 새 정책이 더 어려운 조건(실제 조종면 한계, 속도·고도 범위 이탈 시 실패)에서, **12분의 1 스텝, 20분의 1 시간**으로 비슷한 수준에 왔다는 것이 정확한 평가입니다.

## "학습 방법 때문인가?"에 대한 답: 아직 모릅니다

이번 학습은 과제와 학습 설정(비행기 300→2000대)이 **동시에** 바뀌었습니다. 그래서 2000대 설정이 300대보다 학습을 더 잘하게 했는지는 이 데이터로 판단할 수 없습니다. 확인하려면 **같은 새 과제를 300대로** 학습해서 비교해야 하고, 약 6.5시간이 걸립니다.

**참고: 학습 화면의 reward(−70)와 평가 reward(+24.5)가 다른 이유.** 학습 중에는 정책이 일부러 무작위성을 섞어 행동합니다. 새로운 행동을 시도하는 탐험(exploration) 때문입니다. 평가 때는 가장 좋다고 판단한 행동만 합니다. 그래서 평가 점수가 더 높게 나옵니다.


## 🧑 사용자  <sub>2026-11-13 09:54 UTC</sub>

```
tal num timesteps 300000000/300000000, FPS 21168.
average episode rewards is 38.17815987384765
(Neuralplane) jaeho@jaeho:~/jaeho_ws/f16_combat/src/NeuralPlane/scripts$ ;[=
bash: syntax error near unexpected token `;'
(Neuralplane) jaeho@jaeho:~/jaeho_ws/f16_combat/src/NeuralPlane/scripts$
```


### 🤖 Claude  <sub>2026-11-13 09:54 UTC</sub>

학습이 끝났습니다. 마지막 줄의 `bash: syntax error`는 키보드로 `;[=`가 잘못 입력된 것이라 학습과 관계없습니다. 최종 체크포인트를 평가하겠습니다.


### 🤖 Claude  <sub>2026-11-13 09:54 UTC</sub>

GPU가 비었으니 GPU로 평가하겠습니다. 목표 pitch 구간별 성공률과 실패 원인까지 보려면 환경의 reset 구조를 먼저 확인해야 합니다.


### 🤖 Claude  <sub>2026-11-13 09:57 UTC</sub>

맞습니다. 평가 결과도 아직 수렴하지 않았다는 쪽입니다. 이어서 학습할 수 있는지 코드와 reward 곡선을 확인하겠습니다.


### 🤖 Claude  <sub>2026-11-13 09:58 UTC</sub>

네, 아직 수렴하지 않았습니다. reward와 성공률이 끝까지 오르고 있었습니다. 3억 스텝까지 학습이 끝났고, 최종 reward는 +38입니다.

## 근거 1: reward가 마지막까지 오르는 중

| 스텝 | 150M | 186M | 222M | 258M | 294M | 300M |
|---|---|---|---|---|---|---|
| reward | −77 | −41 | −10 | +7 | +43 | +38 |

18M 스텝마다 15~35씩 꾸준히 올랐습니다. 수렴했다면 곡선이 평평해져야 합니다. 마지막 +38은 한 번 흔들린 값이고, 추세는 아직 위쪽입니다.

## 근거 2: 같은 조건에서 체크포인트 비교 (GPU, 1000대 × 60초)

| 체크포인트 | 성공률 | 목표 pitch +30~+60° 성공률 | 50초 안에 도달 못함 |
|---|---|---|---|
| ep30 (186M) | 80.5% | 22% | 18.7% |
| ep40 (246M) | 85.0% | 48% | 13.2% |
| **ep49 (300M, 최종)** | **90.4%** | **71%** | **9.0%** |

- 다른 목표 구간은 이미 92~99%입니다.
- 남은 실패는 거의 **급상승 목표(+30° 이상)**에서 나옵니다. 위로 올라가면 속도가 줄어서, 속도까지 ±20 ft/s 안에 맞추기가 어렵습니다. 바로 이 구간이 22%→48%→71%로 빠르게 오르는 중이라 더 학습할 여지가 큽니다.
- 속도·고도 범위를 벗어나 실패한 경우는 합쳐도 1% 미만입니다. 범위 안에서 나는 법은 이미 배웠습니다.
- 성공한 비행에서 세 목표에 동시에 도달하는 데는 평균 10.2초 걸렸습니다.

## 이어서 학습하는 스크립트를 만들어 뒀습니다

[train_control_realistic_cont.sh](scripts/train_control_realistic_cont.sh)는 기존 스크립트와 두 가지만 다릅니다.
- `--model-dir ...episode_49`: 처음부터가 아니라 **최종 체크포인트의 신경망 가중치에서 이어서** 학습합니다. 이 저장소에 원래 있는 기능입니다([base_runner.py:97](runner/base_runner.py#L97)).
- `exp="realistic_v1_cont"`: 결과가 새 폴더에 저장되어 기존 결과를 덮어쓰지 않습니다.

```
conda activate Neuralplane
cd ~/jaeho_ws/f16_combat/src/NeuralPlane/scripts
./train_control_realistic_cont.sh
```

3억 스텝을 더 돌리며, 약 3.1시간 걸립니다. 실행하기 전에 알아둘 점이 두 가지 있습니다.
- **TensorBoard x축이 0부터 다시 시작합니다.** 새 실행으로 기록되기 때문입니다. reward가 처음부터 +38 근처에서 시작하면 정상적으로 이어진 것입니다.
- **처음 몇 번의 업데이트에서 reward가 잠깐 흔들릴 수 있습니다.** 가중치만 이어받고 optimizer(Adam)의 내부 상태는 저장되지 않아서 새로 시작하기 때문입니다.

## 학습을 더 해도 안 고쳐지는 문제: 조종면 떨림

평가에서 문제가 하나 더 보였습니다. **엘리베이터(승강타)가 초당 약 25번 방향을 바꿉니다.**
- 시뮬레이터는 초당 50번 계산하는데, 그중 절반에서 방향이 뒤집힙니다.
- 한 번에 움직이는 양은 평균 1.04°입니다. 제가 넣은 실제 속도 한계(60°/s, 한 번에 최대 1.2°)에 거의 붙어 있습니다.

즉 **조종면을 최대 속도로 위아래로 계속 털면서** 비행하고 있습니다. 이런 제어를 bang-bang이라고 합니다. 실제 기체라면 작동기가 마모되고, 기체가 진동하고, 조종사가 견디기 어렵습니다. 실기체로 옮기려면 반드시 고쳐야 합니다.

ep30에서 ep49 사이에 이 수치는 전혀 줄지 않았습니다. **reward에 떨림에 대한 벌점이 없어서 정책이 줄일 이유가 없기 때문입니다.** 학습량을 늘려도 해결되지 않고, 아까 얘기한 "조종면 변화율 패널티"가 필요합니다.

**추천 순서:**
1. 지금 스크립트로 이어서 학습하고, 성공률이 어디서 멈추는지 확인합니다. reward를 바꾸지 않아야 "학습량" 효과만 깨끗하게 볼 수 있습니다.
2. 그다음 실험으로 떨림 패널티를 추가합니다.

최종 체크포인트로 궤적 GIF를 다시 만들어 보고 싶으면 말해 주세요.


## 🧑 사용자  <sub>2026-11-13 10:00 UTC</sub>

컴퓨터 끄고 있다가 다시 시작해도 돼?


### 🤖 Claude  <sub>2026-11-13 10:00 UTC</sub>

네, 꺼도 됩니다.

**안전한 이유:**
- 학습은 18:52에 끝났습니다. 지금은 아무 학습도 돌고 있지 않습니다.
- 결과는 모두 디스크에 저장돼 있어서 재부팅해도 남습니다.
  - 체크포인트 ep0~ep49와 TensorBoard 기록: `scripts/runs/2026-11-13_14-56-13_..._realistic_v1/`
  - 오늘 수정·추가한 파일(F16_model.py, control_env.py, control_realistic.yaml, 학습 스크립트 2개): 아직 commit하지 않았지만 작업 폴더에 그대로 있습니다.
- TensorBoard는 아직 켜져 있지만, 컴퓨터를 끄면 같이 꺼집니다. 저장할 것은 없습니다.

**방금 옮긴 것:** 차트·GIF·평가 스크립트는 재부팅 때 지워지는 `/tmp`에 있었습니다. [renders/realistic_v1/](renders/realistic_v1/)로 복사해 뒀고(6.6 MB), 스크립트 안의 저장 경로도 새 폴더로 바꿨습니다.
- `figures/`: training_progress.png, track_chart.png, track_anim_plane1~4.gif
- `scripts/`: final_eval.py(체크포인트 비교 평가), cross_eval.py, track_chart.py, track_anim.py, plot_progress.py

**다시 켠 뒤 이어서 학습하려면:**
```
conda activate Neuralplane
cd ~/jaeho_ws/f16_combat/src/NeuralPlane/scripts
./train_control_realistic_cont.sh
```
그래프를 보려면 터미널을 하나 더 열어 `tensorboard --logdir runs`를 실행하세요.

이 대화는 VSCode의 Claude 대화 기록에서 다시 열면 이어서 할 수 있습니다.


## 🧑 사용자  <sub>2026-11-13 10:43 UTC</sub>

안껐는데, 다시 학습해도 돼? 혹인해봐


### 🤖 Claude  <sub>2026-11-13 10:46 UTC</sub>

API Error: Can't reach the API server — check your internet or DNS (EAI_AGAIN)


## 🧑 사용자  <sub>2026-11-13 10:49 UTC</sub>

다시 봐봐


### 🤖 Claude  <sub>2026-11-13 10:49 UTC</sub>

학습을 다시 돌려도 되는지 GPU, 메모리, 디스크, 스크립트 경로를 확인하겠습니다.


### 🤖 Claude  <sub>2026-11-13 10:50 UTC</sub>

네, 지금 바로 학습해도 됩니다. 확인 결과 문제 없습니다.

| 항목 | 상태 |
|---|---|
| GPU | 15 MB 사용 중(비어 있음), 34°C |
| RAM | 25 GB 여유. 이전 학습 최고 사용량이 18.6 GB였으니 충분합니다. swap 사용 0 |
| 디스크 | 16 GB 여유. 체크포인트 50개를 저장해도 약 60 MB라 충분합니다 |
| 다른 학습 | 돌고 있는 것 없음 |
| 이어받을 체크포인트 | `episode_49`의 actor와 critic 파일이 있습니다 |
| 스크립트 | `--model-dir`가 [base_runner.py:61](runner/base_runner.py#L61)에서 학습 시작 전에 가중치를 불러옵니다. 경로는 `scripts/` 폴더 기준이라, 아래처럼 실행하면 맞습니다 |

```
conda activate Neuralplane
cd ~/jaeho_ws/f16_combat/src/NeuralPlane/scripts
./train_control_realistic_cont.sh
```

**이어받기가 됐는지 확인하는 법:** 가중치를 불러와도 따로 메시지는 나오지 않습니다. 대신 **첫 reward를** 보세요.
- +38 근처(수십 정도 흔들릴 수 있음)에서 시작하면 제대로 이어받은 것입니다.
- 처음 학습할 때처럼 −300 이하로 시작하면 이어받지 못한 것입니다. 바로 끄고 알려주세요.

약 3.1시간 걸립니다. TensorBoard는 아직 켜져 있으니, `realistic_v1_cont`로 필터하면 새 곡선만 볼 수 있습니다.


## 🧑 사용자  <sub>2026-11-13 10:50 UTC</sub>

./train_control_realistic_cont.sh
이거 하면 돼?


### 🤖 Claude  <sub>2026-11-13 10:50 UTC</sub>

네, `./train_control_realistic_cont.sh`를 실행하면 됩니다. 실행 전에 두 가지만 맞춰 주세요.

1. 프롬프트 앞이 **`(Neuralplane)`**인지 보세요. `(base)`면 아까처럼 torch를 못 찾는 오류가 납니다. 그때는 먼저 `conda activate Neuralplane`을 실행하세요.
2. **`scripts` 폴더 안에서** 실행해야 합니다. 이어받을 체크포인트 경로가 이 폴더를 기준으로 되어 있습니다. 프롬프트가 `.../NeuralPlane/scripts$`로 끝나면 맞습니다.

시작한 뒤 첫 reward가 +38 근처면 이어받기가 된 것입니다. −300 이하로 나오면 끄고 알려주세요.


## 🧑 사용자  <sub>2026-11-13 10:51 UTC</sub>

```
tensor(2, device='cuda:0') reset target!
reset target!
tensor(1, device='cuda:0') reset target!
reset target!
tensor(4, device='cuda:0') reset target!
reset target!
tensor(1, device='cuda:0') reset target!
reset target!
tensor(2, device='cuda:0') reset target!
reset target!
tensor(2, device='cuda:0') reset target!
reset target!
tensor(2, device='cuda:0') reset target!
reset target!
tensor(2, device='cuda:0') reset target!
reset target!
tensor(2, device='cuda:0') reset target!
```

이번에는 몇초에 한 번 딱 결과 나오는 거 말고 현재 상황을 위와 같이 알려주는 데 맞지?


### 🤖 Claude  <sub>2026-11-13 10:51 UTC</sub>

네, 정상입니다. 학습이 `--model-dir episode_49` 옵션으로 잘 돌고 있습니다(19:50 시작). 다만 새로운 표시 방식은 아니고, 처음 학습 때와 같은 출력입니다.

**두 종류의 출력이 섞여 나옵니다.**

1. **`tensor(2) reset target!`**: 시뮬레이터가 한 번 계산될 때마다(0.02초 단위), 그 순간 목표에 도달한 비행기 수를 찍습니다. 2000대가 동시에 날고 있어서 거의 매 순간 몇 대씩 성공하니 줄이 쉬지 않고 올라갑니다. 진행률이나 성능 요약이 아니라, 성공 이벤트가 났다는 알림입니다. 바로 아래의 `reset target!`은 같은 내용이 한 번 더 찍힌 것입니다([unreach_posture.py:59-62](envs/termination_conditions/unreach_posture.py#L59-L62)).
2. **`average episode rewards is ...`**: 업데이트 한 번(600만 스텝)이 끝날 때마다 나오는 요약입니다. 약 3.7분마다 한 줄씩 나오고, 위 알림에 묻혀서 잘 안 보입니다. 아직 첫 업데이트 전이라 TensorBoard에도 값이 없습니다.

**지금 화면은 좋은 신호입니다.** 출력이 거의 다 `reset target!`(성공)이고 `unreach posture!`나 `extreme state!` 같은 실패 알림이 안 보입니다. 처음부터 다시 배우는 정책이었다면 실패 알림이 대부분이었을 것입니다. 가중치를 제대로 이어받은 것으로 보입니다.

**reward 확인:** 터미널에서 찾기 어려우면 TensorBoard에서 `realistic_v1_cont`로 필터하세요. 몇 분 뒤 첫 점이 찍히고, +38 근처면 확실하게 이어받은 것입니다.


## 🧑 사용자  <sub>2026-11-13 14:35 UTC</sub>

학습 얼마나 남았어? 최고 reward는 이론상 얼마나 받을 수 있어? 그리고 지금 어느정도 안정같기도 한데


### 🤖 Claude  <sub>2026-11-13 14:35 UTC</sub>

현재 진행 상황과 reward 계산 코드를 확인해서 이론상 최고값을 구하겠습니다.


### 🤖 Claude  <sub>2026-11-13 14:37 UTC</sub>

## 남은 시간: 약 25분, 자정쯤 끝납니다

지금 2.7억 / 3억 스텝까지 왔습니다(90%). 업데이트 한 번(600만 스텝)에 약 4.9분이 걸리고, 남은 업데이트는 5번입니다.

## 이론상 최고 reward: +200 바로 아래까지

reward는 두 부분으로 되어 있습니다([event_driven_reward.py](envs/reward_functions/event_driven_reward.py), [posture_reward.py](envs/reward_functions/posture_reward.py)).
- **결과 보상**: 목표에 도달하면 +200, 실패하면 −200
- **매 순간 오차 벌점**: −[(pitch 오차/π)² + (heading 오차/π)² + (속도 오차/340 m/s)²]. 0.02초마다 쌓입니다.

그래서 **수학적 최고값은 +200**입니다. 시작하자마자 목표에 도달해서 벌점이 0일 때입니다. 하지만 실제로는 불가능합니다. 예를 들어 heading 170° 선회는 F-16이라도 몇 초 이상 걸리고, 도는 동안 벌점이 계속 쌓입니다.

최신 체크포인트(이어받은 학습의 episode_40)로 점수가 어디서 깎이는지 나눠 봤습니다.

| 항목 | episode당 평균 |
|---|---|
| 성공률 | **97.3%** (ep49 90.4% → 더 올라감) |
| 평가 reward | **+144.7** |
| 성공한 비행 중 쌓인 오차 벌점 | −40.0 ← 가장 큼 |
| 실패에 따른 −200 손실 | −10.9 |
| 실패한 비행 중 쌓인 벌점 | −4.4 |

- **실패 때문에 깎이는 점수는 이제 15점 정도**뿐입니다. 성공률을 100%로 올려도 +160 정도가 됩니다.
- 나머지 40점은 목표까지 **날아가는 동안** 쌓이는 벌점입니다. 성공까지 평균 9.6초 걸립니다. 이 중 일부는 물리적으로 피할 수 없습니다. 빨리 갈수록 줄일 수 있지만, 얼마까지 줄일 수 있는지는 최적 제어 계산이 있어야 정확히 말할 수 있습니다.
- 그래서 **현실적인 상한은 대략 +160~175로 추정**합니다. 지금 +145는 상당히 가까운 수준입니다.

## "안정된 것 같다": 맞습니다, 거의 수렴 중입니다

학습 곡선은 이렇게 움직였습니다.
- 0~1.9억 스텝: +50에서 +100으로 올랐습니다.
- 그 뒤 8천만 스텝: **+100~108 사이에서 거의 평평**합니다.

평가 성공률도 97%로 남은 여지가 거의 없습니다. 이번 이어서 학습이 끝나면 이 과제에서는 **더 학습량을 늘려도 얻을 게 크지 않을** 가능성이 높습니다.

**참고: 학습 화면 reward(약 105)가 평가(+145)보다 낮은 이유.** 학습 중에는 탐험을 위해 일부러 무작위성을 섞어 행동하기 때문입니다. 아까 설명한 것과 같습니다.

## 끝난 뒤 추천

1. 최종 체크포인트로 체크포인트 비교 평가를 돌리고 궤적 GIF를 다시 만듭니다. 조종면 떨림이 여전한지도 확인합니다.
2. 성능이 수렴했으니, 다음 실험은 **조종면 떨림 패널티**입니다. 실기체 적용을 위해 가장 중요한 남은 문제입니다.

이번 분석에 쓴 스크립트는 [renders/realistic_v1/scripts/reward_breakdown.py](renders/realistic_v1/scripts/reward_breakdown.py)에 저장했습니다.


## 🧑 사용자  <sub>2026-11-13 14:39 UTC</sub>

우선 학습 끝날때까지 기다릴게


### 🤖 Claude  <sub>2026-11-13 14:39 UTC</sub>

네, 자정쯤 끝납니다.

끝나면 터미널 마지막 줄에 `total num timesteps 300000000/300000000`과 마지막 `average episode rewards`가 나옵니다. 그 화면을 보여 주시면 최종 평가와 궤적 GIF 작업을 시작하겠습니다.


## 🧑 사용자  <sub>2026-11-13 15:08 UTC</sub>

average episode rewards is 113.05023510083844
(Neuralplane) jaeho@jaeho:~/jaeho_ws/f16_combat/src/NeuralPlane/scripts$


### 🤖 Claude  <sub>2026-11-13 15:08 UTC</sub>

학습이 끝났습니다. 최종 reward는 113입니다. 이어서 학습하기 전 체크포인트(ep49)와 같은 조건으로 최종 평가를 돌리겠습니다.


### 🤖 Claude  <sub>2026-11-13 15:12 UTC</sub>

이어서 학습한 결과가 실제로 좋아졌습니다. 최종 성공률은 **97.3%**입니다. 학습 화면 reward는 113인데, 평가가 더 높은 이유는 학습 중에 일부러 무작위 행동을 섞어서입니다.

## 최종 평가 (GPU, 1000대 × 60초, 같은 조건)

| 체크포인트 | 총 학습량 | 성공률 | 급상승 목표(+30~+60°) | 50초 안에 도달 못함 |
|---|---|---|---|---|
| 처음 학습 끝(ep49) | 3억 | 90.4% | 71.4% | 9.0% |
| 이어서 ep20 | 약 4.3억 | 95.9% | 92.5% | 3.2% |
| **이어서 ep49 (최종)** | **6억** | **97.3%** | **96.9%** | **1.8%** |

- 약점이던 **급상승 목표가 71%에서 97%로** 올라, 이제 모든 pitch 구간이 96~99%입니다.
- 같은 60초 동안 끝난 비행 수가 3093개에서 4403개로 늘었습니다. 목표에 더 빨리 도달한다는 뜻입니다.
- 실패의 대부분이던 "50초 안에 도달 못함"이 1.8%로 줄었습니다. 남은 실패는 저고도 0.5% 등 아주 적습니다.
- 다만 ep20 이후 늘어난 성공률은 1.4%p뿐입니다. **이 과제에서는 거의 수렴했다**고 봐도 됩니다.

## 궤적 차트: 4대 모두 성공

[track_chart.png](renders/realistic_v1/figures/track_chart.png)와 GIF 4개([renders/realistic_v1/figures/](renders/realistic_v1/figures/))를 최종 정책으로 다시 만들었습니다. 이전 차트와 같은 비행 조건이라 직접 비교할 수 있습니다.
- **비행기 1, 3**: 1.5~3.8초 만에 세 목표에 동시에 도달합니다. 깔끔한 비행입니다.
- **비행기 2**: pitch를 25° 정도에서 잠깐 기다렸다가, 속도가 회복되자 마지막에 38°로 들어 올립니다. 위로 올라가면 속도가 떨어지는 것을 고려한 전략을 배운 것입니다.
- **비행기 4**: heading −138°로 크게 도는 동안 속도가 **700에서 440 ft/s까지 떨어졌다가** 다시 회복해 19.7초에 성공합니다. 선회 중 에너지를 많이 잃는 비효율적인 비행이고, 남은 오차 벌점의 대부분이 이런 비행에서 나옵니다.

## 그대로 남은 문제: 조종면 떨림

엘리베이터는 여전히 **초당 약 25번 방향을 바꿉니다**(25.1회/s → 25.6회/s). 차트의 pitch 곡선은 부드러워 보이지만, 기체가 무거워서 빠른 떨림이 걸러진 것일 뿐입니다. 조종면 자체는 계속 최대 속도로 위아래로 움직이고 있습니다.

말씀드린 대로 학습을 더 해도 이건 줄지 않았습니다. reward에 떨림 벌점이 없기 때문입니다.

## 다음 단계 제안

이제 성능은 거의 다 올렸으니, **조종면 떨림 패널티 실험**을 추천합니다.
- reward에 "조종면을 얼마나 급하게 움직였는지"에 비례한 작은 벌점을 추가합니다.
- 그다음 성공률이 얼마나 떨어지는지, 떨림이 얼마나 줄어드는지를 지금 결과(97.3%, 25회/s)와 비교합니다.

시작하기 전에 패널티 수식과 그 근거(실제 비행제어 설계에서 쓰는 방식)를 먼저 설명드리겠습니다. 진행할까요?


## 🧑 사용자  <sub>2026-11-13 15:19 UTC</sub>

조종면 떨림 같은 것은 내가 tacview로 직접 확인해야하는 내용이지?


### 🤖 Claude  <sub>2026-11-13 15:19 UTC</sub>

아니요, Tacview로는 확인할 수 없습니다. 숫자 그래프로 확인해야 합니다.

**이유 1: Tacview 파일에 조종면 정보가 없습니다.** 이 프로젝트가 Tacview 파일을 쓰는 코드([env_base.py:132-144](envs/env_base.py#L132-L144))는 비행기마다 **위치(경도·위도·고도)와 자세(roll·pitch·yaw)만** 기록합니다. 엘리베이터·에일러론·러더·추력 값은 파일에 들어가지 않으니 Tacview가 보여줄 수도 없습니다.

**이유 2: 기록하더라도 눈으로는 거의 안 보입니다.** 엘리베이터가 0.02초마다 ±1° 정도로 떨려도, 수 톤짜리 기체는 그렇게 빨리 반응하지 못해서 떨림이 걸러집니다. 그래서 Tacview의 기체 움직임이나 아까 차트의 pitch 곡선은 부드럽게 보입니다. 기체가 걸러주는 동안에도 실제 작동기는 계속 최대 속도로 왕복합니다. 그래서 마모, 유압 부하, 구조 진동 문제가 생기고, 보이지 않아서 더 위험합니다.

**그래서 측정은 숫자로 합니다.** 아까 "초당 25번 방향 전환"은 [final_eval.py](renders/realistic_v1/scripts/final_eval.py)가 시뮬레이터 안의 엘리베이터 값(`env.model.u`)을 매 순간 읽어서 센 값입니다. 실제 비행시험에서도 조종면 떨림은 영상이 아니라 작동기 위치 센서 데이터로 판단합니다.

**Tacview가 맞는 용도:** 궤적이 이상하지 않은지, 선회 방식이나 자세가 자연스러운지처럼 큰 움직임을 확인하는 데 씁니다.

직접 눈으로 확인하고 싶으면, 비행 하나를 골라 **엘리베이터 각도를 시간에 따라 그린 그래프**를 만들어 드릴 수 있습니다. 위에 pitch, 아래에 엘리베이터를 같이 그리면 "기체는 부드러운데 조종면은 떨리는" 모습이 바로 보입니다. 떨림 패널티 실험 전후를 비교하는 기준 그래프로도 쓸 수 있습니다. 만들까요?


## 🧑 사용자  <sub>2026-11-13 15:26 UTC</sub>

흔들리는 것은 택뷰로 보이는 거 아닌가?


### 🤖 Claude  <sub>2026-11-13 15:26 UTC</sub>

구분해야 할 점이 있습니다. **기체 자체가 흔들리면** Tacview로 보입니다. 자세(roll·pitch·yaw)는 기록되기 때문입니다. 지금 문제는 **조종면이 떨리는 것**인데, 그게 기체 흔들림으로 얼마나 이어지는지 직접 재 보겠습니다.


### 🤖 Claude  <sub>2026-11-13 15:26 UTC</sub>

반은 맞습니다. 측정해 보니 **pitch 흔들림은 거의 안 보이고, roll 흔들림은 Tacview에서 확대하면 보일 수도 있는 정도**입니다.

## 측정 결과

최종 정책으로 59대를 8초씩 비행시켰습니다. 0.2초보다 빠른 떨림만 골라낸 크기입니다.

| | 빠른 떨림의 폭 (최고-최저) | 엘리베이터 대비 |
|---|---|---|
| 엘리베이터 (조종면) | **4.7°** | 기준 |
| pitch (기체 자세) | **0.4°** | 약 1/10 |
| roll (기체 자세) | **1.8°** | 에일러론 떨림이 전달된 것으로 추정 |

- **pitch**: 조종면이 4.7°씩 흔들려도 기체는 0.4° 정도만 흔들립니다. 기체가 무거워서 빠른 떨림을 대부분 걸러냅니다. Tacview 화면에서 0.4°는 사실상 안 보입니다.
- **roll**: 1.8°는 Tacview에서 기체를 가까이 확대하면 **날개가 잘게 떨리는 모습**으로 보일 수 있습니다. 다만 이 숫자에는 빠르게 선회 자세로 들어가는 정상 동작도 일부 섞여 있어서, 실제 떨림은 이보다 작을 수 있습니다.

## 정리

Tacview는 떨림의 **결과(기체가 흔들리는지)를** 눈으로 확인하는 용도로는 쓸 수 있습니다. 하지만 **원인과 크기**는 알 수 없습니다.
- 기체가 부드러워 보여도 조종면은 4.7°씩 떨고 있을 수 있습니다. 지금 pitch가 바로 그런 경우입니다.
- 화면으로는 "초당 25번"이나 "4.7°" 같은 수치를 얻을 수 없어서, 패널티 전후를 비교하는 기준이 될 수 없습니다.

그래서 **숫자 측정이 기준이고, Tacview는 보조 확인 수단**입니다. 실제 비행시험에서도 작동기 센서 데이터로 판단하고, 영상은 참고로만 씁니다.

## Tacview로 직접 보려면 수정이 필요합니다

Tacview 파일을 만드는 [render_ppo.py:33](renders/render_ppo.py#L33)은 아직 **기존 정책(ep2499)을** 불러오도록 되어 있습니다. 최종 정책을 보려면 체크포인트 경로와 config를 `control_realistic`으로 바꿔야 합니다. 바꿔 드릴까요? 측정 스크립트는 [chatter_visibility.py](renders/realistic_v1/scripts/chatter_visibility.py)에 저장했습니다.


## 🧑 사용자  <sub>2026-11-13 15:26 UTC</sub>

아 그러면 여러 데이터 줘봐!! 내가 데이터 보고 뭐가 문제다라는 것을 알아차려보고 싶어


### 🤖 Claude  <sub>2026-11-13 15:27 UTC</sub>

데이터를 만들기 전에 시뮬레이터 상태 벡터에 어떤 값이 어떤 순서로 들어 있는지 확인하겠습니다.


### 🤖 Claude  <sub>2026-11-13 15:29 UTC</sub>

데이터를 만들었습니다. 이미 GIF로 보신 비행 4개를 0.02초 간격으로 모든 신호를 기록했습니다. 문제가 무엇인지는 말하지 않을 테니 직접 찾아보세요.

## 파일 ([renders/realistic_v1/data/](renders/realistic_v1/data/))

| 파일 | 내용 |
|---|---|
| [flight1~4.png](renders/realistic_v1/data/flight4.png) | 비행마다 그래프 14개: 자세·속도·고도·받음각·각속도·G·추력·조종면 3개·신경망 출력·reward |
| flight1~4.csv | 같은 데이터의 원본 숫자. 확대해서 보거나 직접 계산할 때 씁니다 |
| [README.md](renders/realistic_v1/data/README.md) | 각 열의 뜻과 단위, 시뮬레이터에 넣은 한계, **판단 기준이 될 실제 F-16 참고값** |

추천하는 비행은 **비행기 4**입니다. 큰 선회(−138°)로 19.7초를 날아서 가장 많은 것이 보입니다. 그다음은 비행기 2입니다.

## 보는 방법

1. **README의 "실제 F-16 참고값" 표를 먼저 보세요.** 실제 기체라면 어때야 하는지 알아야 문제를 알아볼 수 있습니다.
2. 그래프마다 **"실제 조종사나 실제 F-16이 이렇게 할까?"**라고 물어보세요.
3. 회색 점선은 물리적 한계입니다. 선에 붙어 있는 신호가 있는지 보세요.
4. 위쪽의 자세 그래프와 아래쪽의 조종면·신경망 출력 그래프를 비교해 보세요.

제가 본 문제는 **떨림 말고도 3~4가지** 더 있습니다. 찾은 것을 말씀해 주시면 맞는지, 왜 문제인지, 실기체 적용에 얼마나 중요한지 설명드리겠습니다. 막히면 "힌트"라고 해 주세요. 답 대신 어느 그래프를 보면 되는지만 알려드리겠습니다.


## 🧑 사용자  <sub>2026-11-13 15:42 UTC</sub>

보기 어렵다...


### 🤖 Claude  <sub>2026-11-13 15:42 UTC</sub>

14개 그래프를 한 장에 넣은 데다, 신경망 출력 4개가 겹쳐 있어서 보기 어려우셨을 것 같습니다. 더 보기 쉬운 웹 페이지로 다시 만들겠습니다.
- 주제별로 나눠 한 번에 몇 개씩만 보여줍니다.
- 마우스를 올리면 그 순간의 값이 모든 그래프에 함께 표시됩니다.
- 원하는 구간을 확대해 볼 수 있습니다.

먼저 페이지 작성 규칙을 확인하겠습니다.


### 🤖 Claude  <sub>2026-11-13 15:43 UTC</sub>

데이터를 웹 페이지에 올리기 쉽게 비행 4개를 파일 하나로 합치고, 비행별 요약표를 따로 만들겠습니다.


### 🤖 Claude  <sub>2026-11-13 15:44 UTC</sub>

이제 페이지를 작성합니다. 비행기 선택, 확대, 마우스를 올린 순간의 값이 모든 그래프에 함께 표시되는 기능을 넣습니다.


### 🤖 Claude  <sub>2026-11-13 15:47 UTC</sub>

페이지를 저장했습니다. 페이지가 오류 없이 도는지 확인하겠습니다.


### 🤖 Claude  <sub>2026-11-13 15:47 UTC</sub>

아직 페이지를 연 사람이 없어서 브라우저 확인 결과가 없습니다. 대신 스크립트 문법을 로컬에서 검사하겠습니다.


### 🤖 Claude  <sub>2026-11-13 15:48 UTC</sub>

다른 방식으로 만들었습니다. **웹 페이지로 열어서 보세요.**

**https://claude.ai/artifact/W5m4H5gedkPvbQWDVz6tSa**

## 바꾼 점

| 이전 PNG | 새 페이지 |
|---|---|
| 그래프 14개가 한 장에 빽빽함 | **질문 5개로 나눔**: ① 목표를 따라가나? ② 기체를 어떻게 다루나? ③ 엔진과 조종면을 어떻게 쓰나? ④ 신경망 명령 ⑤ reward |
| 신경망 출력 4개가 한 그래프에 겹침 | 명령마다 **그래프를 따로** 그림 |
| 값을 읽을 수 없음 | **마우스를 올리면 그 순간의 값이 모든 그래프에 동시에** 표시됨. 같은 순간에 자세, 조종면, 명령이 어땠는지 바로 비교할 수 있습니다 |
| 확대 불가 | **보기 범위**에서 5초/2초/1초 확대를 고르고, 슬라이더로 위치를 옮길 수 있음. 2초 이하에서는 0.02초 기록 점이 하나하나 찍힙니다 |
| 판단 기준이 README에 따로 있음 | **빨간 점선 = 실제 F-16 기준**(받음각 약 25°, 최대 +9 g, 옆미끄럼 0°), 회색 점선 = 시뮬레이터 한계를 그래프에 직접 그림 |

맨 위 표에서 비행기를 고를 수 있고, 처음에는 비행기 4가 열립니다. 조종 장치 막대는 스크롤해도 위에 붙어 있습니다.

## 보는 순서 추천

1. **②번**: 빨간 점선을 넘거나 붙어 있는 그래프가 있는지 보세요.
2. **③번과 ④번**: "1초 확대"로 바꾼 뒤 슬라이더를 움직이며 보세요.
3. **⑤번**: 제일 아래 질문의 답을 생각해 보세요.

## 알아둘 점

- 브라우저에서 아직 열어 보지 못해서, 화면에 잘 나오는지는 확인하지 못했습니다. 그래프가 안 나오거나 이상하면 알려 주세요. 열린 상태에서는 제가 오류 기록을 읽어 고칠 수 있습니다.
- 페이지는 지금 본인만 볼 수 있습니다. 공유하면 받은 사람도 올려 둔 CSV 2개를 내려받을 수 있습니다. 시뮬레이션 기록이라 민감한 정보는 없습니다.
- 다른 비행이나 다른 체크포인트(예: 처음 학습한 정책)와 비교하는 화면이 필요하면 말해 주세요.

찾은 문제를 말씀해 주시면 맞는지 함께 보겠습니다.


## 🧑 사용자  <sub>2026-11-13 15:57 UTC</sub>

다 봤어. 나는 4번 비행기를 봣는데, 봤을 때 그냥 아... 피치를 못 따라가네, 속도도 올리고 엘리베이터도 들어야지 왜 안 그랬을까? 라는 생각이 드는데?


### 🤖 Claude  <sub>2026-11-13 15:58 UTC</sub>

좋은 관찰입니다. 말씀하신 두 가지(속도를 올리고 엘리베이터를 당기기)를 비행기 4의 데이터로 직접 확인해 보겠습니다.


### 🤖 Claude  <sub>2026-11-13 15:58 UTC</sub>

"pitch를 늦게 맞춘다"는 관찰은 맞습니다. pitch는 19초 가까이 목표 띠 밖에 있었습니다. 그런데 원인을 데이터로 추적해 보면 "속도를 안 올리고 엘리베이터를 안 당겨서"가 아니었습니다. **두 가지 다 이미 최대로 하고 있었습니다.**

## 1. 속도: 이미 엔진을 최대로 쓰고 있었습니다

추력은 **1.7초부터 끝까지 최대(19,000 lbs)**였고, 비행 시간의 91%입니다. 더 올릴 수가 없었습니다. 그런데도 속도는 처음 3초 동안 696에서 498 ft/s로 떨어졌고, 6.8초에 435 ft/s까지 내려갔습니다. 엔진이 부족했던 게 아니라 **다른 무언가가 속도를 빼앗았습니다.**

## 2. 엘리베이터: 한계 가까이 당기고 있었습니다

이 모델에서는 엘리베이터 **음수가 "당김"(기수 들기)**입니다. 1.4초에 **−19.5°**로, 한계 −25°에 가깝게 당겼습니다. 그런데도 pitch가 안 오른 이유는 **그때 기체가 옆으로 73~86° 누워 있었기 때문**입니다(roll 그래프).

**핵심:** 기체가 거의 90° 누운 상태에서 엘리베이터를 당기면 기수는 위가 아니라 **옆(수평 방향)**으로 돌아갑니다. 조종사 기준의 "위"가 땅 기준으로는 옆이 된 것입니다. 그래서 당긴 힘이 전부 **heading을 돌리는 데** 쓰였고, pitch는 거의 안 움직였습니다. heading 오차가 3초 만에 127°에서 66°로 줄어든 게 그 결과입니다.

## 3. 그럼 진짜 문제는? 처음 3초의 과격한 선회

| 시간 | roll | 받음각 α | G | 속도 |
|---|---|---|---|---|
| 1.0초 | −68° | 30° | **7.8 g** | 660 |
| 2.0초 | −82° | **35°** | 5.6 g | 560 |
| 3.0초 | −86° | 31° | 4.1 g | 498 |

거의 90° 누워서 8 g 가까이, **받음각 35°**로 급선회했습니다. 받음각이 크면 공기저항이 급격히 커져서 3초 만에 속도 200 ft/s를 잃었습니다. 받음각 35°는 **실제 F-16 비행제어컴퓨터가 허용하지 않는 영역**입니다(약 25°에서 제한). 이것이 두 번째 문제입니다.

그 뒤의 행동은 오히려 합리적입니다. 435 ft/s로 느린 상태에서 23°로 기수를 들면, 중력이 속도를 계속 깎아서(약 12.6 ft/s²) 목표 속도 723에 영영 못 갑니다. 그래서 **기수를 낮게(5° 정도) 유지하며 가속하고, 속도가 거의 찬 마지막 3초에 기수를 들어** 세 목표를 동시에 맞췄습니다. 이 부분은 꽤 잘한 에너지 관리입니다.

## 4. 왜 처음에 그렇게 과격하게 돌았나: reward 때문입니다

시작 순간의 오차 벌점을 계산해 보면 이렇습니다.

| 항목 | 시작 오차 | 매 순간 벌점 |
|---|---|---|
| heading | 138° | **0.587** |
| pitch | 23° | 0.016 (heading의 1/36) |
| 속도 | 27 ft/s | 0.0006 (heading의 1/1000) |

벌점이 오차의 **제곱**이라 큰 오차가 압도적으로 크게 잡힙니다. 정책 입장에서는 **"heading부터 무조건 빨리 줄여라. 속도를 잃는 건 거의 공짜다"**라는 신호를 받은 것입니다. 실제로 가장 느렸을 때의 속도 벌점(0.067)도 heading 벌점보다 작았습니다.

**이것이 강화학습의 중요한 교훈입니다.** 에이전트는 **우리가 의도한 것이 아니라 우리가 적은 reward를** 최적화합니다. 실제 조종사라면 에너지를 아끼려고 상승하면서 완만하게 도는 선회를 했겠지만, 지금 reward에는 "에너지를 아껴라"나 "받음각 25°를 넘지 마라"가 없습니다.

## 정리: 비행기 4에서 찾은 것

1. ✅ (직접 찾음) 목표 pitch에 늦게 도달합니다. 원인은 처음의 과격한 선회로 에너지를 잃은 것입니다.
2. 받음각 35°, 8 g의 과격한 기동을 합니다. 실제 F-16에서는 비행제어컴퓨터가 막는 영역입니다.
3. 그 원인은 **reward 설계**입니다. heading 오차가 지나치게 중요하게 잡혀 있습니다.

아직 남은 것도 있습니다. ②번의 **옆미끄럼각 β**와 ③번의 **러더**를 보세요. 균형 선회라면 β가 0 근처여야 하는데, 러더가 −20°에 오래 머물러 있습니다. 그리고 "1초 확대"로 ③·④번을 다시 보세요. 다른 비행기(1·2번)도 같은 질문으로 봐도 좋습니다. 계속 찾아보시겠어요?


## 🧑 사용자  <sub>2026-11-13 15:58 UTC</sub>

받음각도 조금 늘리고! 이게 플랩이 아니라면, pitch를 높이는 거겠지 뭐


### 🤖 Claude  <sub>2026-11-13 15:59 UTC</sub>

아, 여기서 꼭 짚고 넘어가야 할 개념이 있습니다. **받음각(α)과 pitch는 다른 것입니다.** 비행에서 가장 많이 헷갈리는 부분입니다.

## 받음각 vs pitch

| | 무엇과 무엇 사이의 각도? |
|---|---|
| **pitch (θ)** | 기수와 **지평선** 사이 |
| **받음각 (α)** | 기수(날개)와 **기체가 실제로 날아가는 방향** 사이 |
| 비행경로각 (γ) | 날아가는 방향과 지평선 사이 |

날개가 수평일 때는 **pitch = 비행경로각 + 받음각**입니다.

```
        기수 방향
       /
      /  ← 받음각 α
     /_ _ _ _ 날아가는 방향
    /       ← 비행경로각 γ
   ────────────── 지평선
   (pitch θ = γ + α)
```

비유하자면 **받음각은 기체가 공기를 얼마나 "비스듬히 밀어내는지"**입니다. 기수를 날아가는 방향보다 더 들면 날개가 공기를 아래로 세게 밀어내고, 그 반작용으로 양력이 커집니다. 그 대가로 **공기저항도 크게 늘어납니다.**

## 비행기 4 데이터로 보면

| 시간 | pitch | 받음각 α | roll |
|---|---|---|---|
| 2.0초 | 12.7° | **34.6°** | −82° |
| 19.0초 | 15.5° | 8.4° | −12° |

- **2초**: 받음각(35°)이 pitch(13°)보다 큽니다. 기체가 82° 누워 있어서, 날개가 공기를 미는 방향이 "위"가 아니라 "옆"이기 때문입니다. 받음각은 크게 썼지만 그 힘이 전부 선회에 들어갔습니다.
- **19초**: 날개가 거의 수평입니다. pitch 15.5° = 비행경로 약 7° + 받음각 8.4°로, 위 식이 그대로 성립합니다.

그래서 **비행기 4는 받음각을 늘려야 했던 게 아니라, 오히려 너무 많이 썼습니다.** 35°는 실제 F-16 한계(약 25°)를 넘고, 이 큰 받음각 때문에 생긴 저항이 속도를 3초 만에 200 ft/s나 깎았습니다. 받음각을 덜 쓰고 덜 누워서 돌았다면 속도를 지키면서 pitch도 더 빨리 맞췄을 것입니다.

## 플랩 이야기도 맞는 방향입니다

실제 F-16에는 **앞전 플랩(LEF, leading-edge flap)**이 있습니다. 비행제어컴퓨터가 받음각에 맞춰 **자동으로** 내려서, 큰 받음각에서도 공기 흐름이 날개에서 떨어지지 않게 돕습니다. 플랩은 받음각과 별개로 날개 모양 자체를 바꿔서 양력 특성을 바꾸는 장치입니다.

**솔직하게 말씀드리면:** 제가 넣은 현실화 코드([F16_model.py](envs/models/F16_model.py)의 `_rate_limited_controls`)는 **LEF를 항상 0°로 고정**합니다. 실제 기체와 다른 단순화이고, 나중에 현실성을 높일 때 고칠 항목입니다.

## 다시 생각해 볼 질문

"받음각이 크다 → 양력도 크지만 저항도 크다"를 알고 나서 비행기 4의 처음 3초를 다시 보세요. 받음각, G, 속도 그래프를 같이 보면, 실제 조종사라면 어떻게 돌았을지 떠오를 것입니다.


## 🧑 사용자  <sub>2026-11-13 15:59 UTC</sub>

저건 나중에 상황에 따라 다르겠지만, 전투에서 피해야 하면 급기동을 하겠지만, 평상시에는 그러면 안되지


### 🤖 Claude  <sub>2026-11-13 16:00 UTC</sub>

맞습니다. 그게 정확히 실제 조종사의 판단 방식이고, 강화학습에서도 중요한 설계 포인트입니다. 다만 세 가지를 나눠서 봐야 합니다.

## 1. 어떤 상황에서도 넘으면 안 되는 선: 기체 한계

받음각 약 25°, 하중 +9 g 같은 한계는 **전투 중에도** 실제 F-16 비행제어컴퓨터가 막습니다. 조종사가 스틱을 끝까지 당겨도 컴퓨터가 그 이상은 허용하지 않습니다. 넘으면 실속·스핀이나 기체 구조 손상이 생기기 때문입니다.

비행기 4의 받음각 35°는 **평상시든 전투든 안 되는 동작**입니다. 그래서 이건 상황과 관계없이 항상 지키게 만들어야 합니다.

## 2. 상황에 따라 달라지는 것: 얼마나 과격하게 날 것인가

말씀하신 부분입니다. 한계 안에서도 상황마다 판단이 다릅니다.
- **미사일 회피**: 에너지를 잃더라도 지금 당장 최대로 꺾습니다.
- **평상시 기동**: 에너지와 연료를 아끼고, 기체 피로와 조종사 부담을 줄이며 부드럽게 납니다.

참고로 전투에서도 **에너지(속도와 고도)는 생명**입니다. 공중전 이론(에너지-기동성 이론)의 핵심이, 급기동으로 에너지를 다 써 버리면 그 뒤에 반격도 회피도 못 한다는 것입니다. 그래서 숙련된 조종사는 전투에서도 "꼭 필요한 순간에만" 에너지를 씁니다.

## 3. 강화학습에서는 어떻게 하나

지금 정책은 상황을 구분하지 못합니다. reward에 "급한 상황인지"라는 정보가 없고, 항상 "heading 오차를 최대한 빨리 줄여라"만 배웠기 때문입니다. 이를 해결하는 방법은 단계별로 이렇습니다.

| 단계 | 방법 | 실제 기체 대응 |
|---|---|---|
| ① 절대 한계 | 받음각·G 한계를 넘으면 큰 벌점 또는 실패 처리 | 비행제어컴퓨터의 한계 보호 |
| ② 평상시 습관 | 조종면 떨림, 과격한 기동, 에너지 손실에 작은 벌점 | 부드러운 조종 |
| ③ 상황 구분 | 정책에 "긴급도"를 입력으로 주고, 긴급도에 따라 벌점 크기를 바꿔 학습 | 조종사의 상황 판단 |

③은 연구 주제로도 다뤄지는 방식입니다(조건부 정책, 다목적 강화학습). 나중에 이 저장소의 공중전 과제(singlecombat)로 넘어가면 자연스럽게 필요해집니다.

## 추천: 다음 실험은 ① + ②

지금 과제는 "목표 자세로 가기"라는 평상시 비행이니, **①과 ②를 먼저** 넣는 게 맞습니다.
- 받음각 25° 초과와 9 g 초과에 벌점을 줍니다.
- 조종면 떨림에 벌점을 줍니다(엘리베이터 방향 전환 초당 25번 문제).
- 이전 결과(성공률 97.3%, 받음각 최대 35°, 떨림 25회/s)와 비교합니다.

벌점의 크기를 정하는 게 핵심입니다. 너무 크면 정책이 겁먹고 목표를 못 따라가고, 너무 작으면 무시합니다. 코드를 바꾸기 전에 **수식과 크기를 어떻게 정할지, 그 근거**부터 먼저 설명드릴까요?


## 🧑 사용자  <sub>2026-11-13 16:00 UTC</sub>

내일하자..! 데이터 및 한 것 그리고 대화 저장해둬! 나중에 보고서 쓸거야. 컴퓨터 끌게


### 🤖 Claude  <sub>2026-11-13 16:00 UTC</sub>

오늘 한 일을 정리해서 저장하겠습니다. 먼저 기존 실험 기록 형식과 대화 기록 파일을 확인합니다.
