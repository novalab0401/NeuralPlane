# 2v2 연구의 관측 기준과 정보 공유 비교

2026-12-17 · Q2 결정용 문헌 검토 · A 정보 공유의 가치와 B 자발적 협동을 주 연구로 둔다.

[Claude Code와의 2차 토론 및 수정 제안](CODEX_CLAUDE_DISCUSSION.md)에서 제어 기준과 자발적 협동의 검증 한계를 정리했다.

## 결론

Exp 0의 이름은 **전 적기 운동 상태 상시 관측**을 제안한다. 모든 생존 적기의 현재 위치·속도에서 계산한 상대 특징을 각 Actor가 매 결정마다 받는 조건이다. LAG의 다기체 관측 루프(B01)가 가장 가까운 공개 구현이다. 특징 목록과 물리 모델이 동일하다는 뜻은 아니다. 모든 시뮬레이터 내부 변수를 제공하거나 수학적 의미에서 마르코프성을 확보했다고 주장하지 않는다.

직접 비교 대상인 Jiang 외(B02)는 추적 여부에 따라 정보 정확도를 바꾼다. 우리 tracks는 마지막 관측에서 외삽하므로 추적 공백이 길어져도 등속 운동에서는 정확할 수 있다. 따라서 가시 여부, 정보 나이, 실제 추정 오차를 구분해야 한다. UAV 배치 연구(U01)는 관측 범위와 통신 연결을 별도 축으로 교차했다. 이 설계를 참고하되 해당 논문의 제한 통신 조건과 우리 무공유 조건을 동일시하지 않는다.

### 논문 서론에 사용할 수 있는 주장

공개 다기체 시뮬레이터에는 모든 기체의 상대 특징을 제공하는 구현(B01)이 있다. 다른 연구에서는 탐지 범위로 관측 대상을 한정하거나(B08), 추적 상태에 따라 정보의 정확도를 다르게 설정한다(B02). 본 연구에서는 같은 2v2 환경에서 적 상태의 갱신 범위와 아군 트랙 공유 여부를 구분하고, 팀 성과와 자발적 역할 분담을 각각 평가한다.

아래 표는 24개 비교 사례다. 공중전 단일 상대 3건, 다기체 10건, 군집 UAV 7건, 일반 MARL 4건이다. LAG의 두 과제를 각각 세므로 독립 논문 24편으로 인용하지 않는다. 다기체 사례 중 일부만 2v2 BVR이다. 조사한 자료로 분야의 다수 관행, 최초성, 성능 우열을 주장하지 않는다.

## 자료 선정과 읽는 법

2022–2026년 자료를 중심으로 이전 기반 연구와 공개 구현을 포함했다. 기존 저장소 문헌 메모에서 후보를 찾고 arXiv, 출판사 원문, GitHub, PettingZoo에서 air combat observation space, 2v2 BVR local observation, UAV swarm nearest neighbors, communication observability 등을 검색했다. 실행 관측, 관측 제한 또는 메시지 전달에 대한 단서를 확인할 수 있는 사례를 선별했다. 전수조사나 메타분석은 아니다.

본문은 해당 절이나 표를 확인했다는 의미다. arXiv 링크는 공개본이며 심사 여부나 최종 출판 연도를 보증하지 않는다. 코드는 링크된 구현의 해당 함수 기준이다. NR은 검토 범위에서 확인할 수 없었다는 뜻이다. 명시되지 않은 Critic 입력, 통신 손실, 잡음, 기여도 평가는 모두 NR로 읽는다. 각 행의 링크가 해당 행의 근거다.

|ID|자료|확인 범위|실행 관측 또는 환경 표현|공유·제약·해석 주의점|
|---|---|---|---|---|
|A01|[LAG 단일 기체 과제](https://raw.githubusercontent.com/liuqh16/LAG/master/envs/JSBSim/tasks/singlecombat_task.py)|코드 · SingleCombatTask.get_obs|상대 1기의 실제 상태에서 거리·고도차·속도차·각도 계산|해당 함수에 탐지 조건 없음|
|A02|[BVR Gym (2024)](https://arxiv.org/pdf/2403.17533)|본문 · PDF p.5 BT 상대 실험|상대 거리·방위와 양측 속도·고도 등을 상태로 정의|탐지 실패 처리 NR|
|A03|[An Imitative Reinforcement Learning Framework for Pursuit-Lock-Launch Missions](https://arxiv.org/pdf/2406.11562)|본문 · §4.2|상대 좌표차·자세·체력 등을 포함한 13개 상태 변수|락 상태와 상대 상태를 별도로 열거. 미탐지 처리 NR|
|B01|[LAG 다기체 과제](https://github.com/liuqh16/LAG/blob/master/envs/JSBSim/tasks/multiplecombat_task.py)|코드 · MultipleCombatTask.get_obs|모든 아군·적군의 상대 속도차·고도차·각도·거리·방향 부호|해당 루프에 탐지 조건 없음. Exp 0과 가장 가까운 공개 구현|
|B02|[Jiang 외 (2026) UAV Formation BVR](https://tnuaa.nuaa.edu.cn/njhkhten/article/html/202603005?st=article_issue)|본문 · §2.2|2v2 MAPPO. Actor 99차원, Critic 244차원. 아군·적·미사일·경보 포함|추적 불가 시 잡음 포함 상태, 레이더 락 시 실제 정보. 잡음 분포 NR|
|B03|[ACE-MAPPO (2026)](https://arxiv.org/pdf/2605.25091)|본문 · Observation Space, 표 I|2v2. 자기 8개, 최근접 적 6개, 위협 5개 특징|상대 블록은 최근접 1기. 선정 전 탐지 조건 NR|
|B04|[DRG-MAPPO (2026)](https://arxiv.org/pdf/2609.11155)|본문 · §4.1|자기·아군·탐지된 적·미사일 노드, 중앙 Critic|탐지된 적이라는 문구 확인. 구체적인 탐지 모델 NR. 역할 할당 구조가 있어 자발적 분담과 구분|
|B05|[BVR Sim (2026)](https://arxiv.org/pdf/2608.25419)|본문 · §5.2|기본 엔티티 표현은 양 팀 기체와 미사일 슬롯, 개체당 40개 특징|유효성 표시와 패딩 존재. 모든 슬롯의 항상 가시 여부 및 실험별 입력 NR|
|B06|[Hierarchical MARL for Air Combat Maneuvering (2023)](https://arxiv.org/pdf/2309.11247)|본문 · PDF p.3|하위 정책별 상대 선택. Fight는 최근접 1기, Escape는 2기|계층별 관측 범위가 다름. 통신 손실 NR|
|B07|[Coordinated Strategies in Realistic Air Combat (2025)](https://arxiv.org/pdf/2510.11474)|본문 · PDF p.3|상위 정책에 상대 집합과 최근접 아군, 하위 정책마다 관측 차이|상위·하위 입력 구분. 링크 모델 NR|
|B08|[Multi-UAV Confrontation (2024)](https://www.mdpi.com/2504-446X/8/8/382)|본문 · §3.1, 표 1|탐지 범위 안의 아군과 적군 상대 위치·방향·속도·유형|전역 상태는 각 UAV의 지역 관측을 모은 값. MADDPG|
|B09|[Multi-Agent Double-Soft Actor-Critic (2023)](https://www.mdpi.com/2226-4310/10/7/574)|본문 · §3.3.3|레이더로 상대 위치·속도, 통신으로 아군 위치·속도·행동 획득|정보 출처 구분. 확률적 단절 평가 NR|
|B10|[Sun 외 (2023) 2단계 그래프 주의집중](https://link.springer.com/article/10.1007/s00521-023-08784-7)|초록 · Abstract|개별 부분 관측에서 에이전트 간 통신 학습|메시지 연결과 가중치 학습. 물리적 패킷 손실 NR|
|U01|[Communication-Aware MARL for Decentralized Cooperative UAV Deployment (2026)](https://arxiv.org/pdf/2603.16141)|본문 · PDF pp.5–6|FO는 모든 지상 노드·UAV, PO는 감지 반경 안 개체|완전 연결과 신호대잡음비 기반 연결을 각각 FO·PO와 교차. 제한 연결도 무통신과 다름|
|U02|[Collision Avoidance and Navigation for a Quadrotor Swarm (2023)](https://arxiv.org/pdf/2309.13285)|본문 · 그림 5|최근접 K기와 거리 기반 이웃 관측 비교|이웃 수 제한과 공간 범위 제한을 구분|
|U03|[Multi-UAV Pursuit-Evasion with Online Planning (2024)](https://arxiv.org/pdf/2409.15866)|본문 · PDF p.4, 그림 3|자기·타 기체·장애물 표현에 과거 관측 기반 예측 포함|Actor와 Critic의 인코더 설명. 예측과 현재 실측을 구별|
|U04|[Multi-Target Pursuit by a Decentralized Heterogeneous UAV Swarm (2023)](https://arxiv.org/pdf/2303.01799)|본문 · PDF p.3|2차원 위치·속도와 이웃 간 대상 위치 전달 가정|통신망을 통한 전달, 손실 모델 NR|
|U05|[QuadSwarm (2023)](https://arxiv.org/pdf/2306.09537)|본문 · PDF p.3|관측에 센서 잡음을 추가하는 시뮬레이터|잡음과 가시 범위 분리. 실험별 이웃 범위 NR|
|U06|[Decentralized Control of Quadrotor Swarms (2021)](https://arxiv.org/pdf/2109.07735)|본문 · PDF p.6|이웃의 상대 거리와 상대 속도에 따른 주의 가중치 분석|상대 속도 입력 제거 비교. 성과 기여도의 직접 추정과 구분|
|U07|[Ourari 외 (2021) Nearest-Neighbor-based Collision Avoidance](https://arxiv.org/abs/2104.14912)|초록 · Abstract|가까운 이웃에 한정한 분산 관측|정보량 제한을 명시. 통신 손실 NR|
|M01|[MPE Simple Spread](https://pettingzoo.farama.org/1.22.3/environments/mpe/simple_spread/)|문서 · PettingZoo 1.22.3|자기 속도·위치, 랜드마크 및 다른 개체 상대 위치, 통신 필드|전 개체 위치 제공과 전체 내부 상태 제공을 구분|
|M02|[SMAC (2019)](https://arxiv.org/pdf/1902.04043)|본문 · PDF pp.5–6|시야 내 아군과 적군의 상대 위치 및 상태|훈련용 전역 상태와 실행 관측을 분리|
|M03|[SMACv2 (2022 프리프린트)](https://arxiv.org/abs/2212.07489)|초록 · Abstract|기존 부분 관측의 실질적 제약을 검토하고 EPO 제안|관측을 가린 뒤 실제로 정보 부족이 발생하는지 검사할 근거|
|M04|[VMAS Navigation](https://github.com/proroklab/VectorizedMultiAgentSimulator/blob/main/vmas/scenarios/navigation.py)|코드 · Scenario.observation|자기 위치·속도, 목표 상대 위치. 충돌 설정 시 센서 측정 포함|설정에 따라 입력이 다름. VMAS 전체로 일반화 금지|

## Exp 0–3 비교 설계 제안 당시의 기록

**후속 결정** — 최신 기준은 [작업 계획의 추가 결정](WORK_PLAN.md)이다. 아래 설계 중 제어 기준 통일은 채택하지 않았고, H3 링크 열화 학습은 핵심 실험에 포함했다. 아래 코드 진단은 변경 전 기준이며 현 설정은 ally_state와 ally_info 분리, rwr=false, obs_noise_std=0.0이다.

주 비교의 단위는 **Red Actor가 적 상태를 갱신할 수 있는 정보원**이다. 공유는 여기서 적 트랙 전달만 뜻한다. 아군 자기 상태의 송신까지 모두 끄는 실험은 별도의 묶음 비교로 표시한다.

|조건|적 운동 특징의 갱신|아군 트랙 수신|해석|
|---|---|---|---|
|Exp 0|모든 생존 적의 현시점 상태|사용 안 함|참조점. 성과 상한을 가정하지 않음|
|Exp 1|자체 관측, 공백은 마지막 값 외삽|없음|0과 비교해 자체 관측 제한 효과 추정|
|Exp 2|자체 또는 아군 관측, 공백은 동일 외삽|손실 없음|1과 비교해 공유의 추가 가치 추정|
|Exp 3|2와 같음|방향별·결정별 확률 손실|2에서 학습한 정책을 고정해 평가. 재학습은 따로 보고|

### 현재 구현에서 먼저 해결할 비교 문제

[환경](../../envs/bvr_team_env.py)과 [기본 설정](../../envs/configs/bvr_team.yaml)을 정적으로 검토했다. 아래는 제안이며 아직 실행한 실험이 아니다.

1. **정확도와 범위** — enemy_info=full은 추정 버퍼를 실제 상태로 갱신한다. 이후 _noisy가 일부 연속 특징에 표준편차 0.02의 잡음을 추가한다. 주 비교에서는 네 조건 모두 잡음을 0으로 고정하고 잡음 조건은 별도 분석한다.
2. **아군 정보** — ally_info는 아군 상태 표시와 트랙 공유를 함께 바꾼다. _obs의 아군 운동 특징은 아군 생존과 ally_info로 결정되므로 link_loss=1이어도 보인다. 아군 상태는 네 조건에서 고정하고 트랙 수신만 독립적으로 제어한다. 수신 가능 표시도 실험 정의와 일치시킨다.
3. **정책 외 경로** — _command도 _estimate를 방향 기준으로 쓰며 team 지원은 공유 트랙을 사용한다. 적 정보 설정은 상대 팀에도 적용된다. 주 비교에서는 상대의 정보 조건, 제어 기준, 지원 규칙과 실제 정보 입력을 고정할 수 있도록 경로를 분리한다. 분리 전 얻은 결과는 시스템 전체 효과로만 보고한다.
4. **부가 정보** — 초기 적 위치 제공, 적 생존, 상대 레이더 상태, 적별 비행 중인 미사일 수, 행동 가능 표시가 트랙 밖에서도 단서가 되는지 검사한다. Exp 1을 상대 정보가 전혀 없는 조건으로 표현하지 않는다.
5. **학습** — 실행 Actor의 65차원 구조와 Critic의 학습용 입력 정의를 각각 기록한다. 조건별 동일 학습 예산·초기화 시드 집합·보상·상대 정책으로 독립 학습한다. 초기 조건을 짝지은 평가에서 승률 차이(%p), 무승부와 학습 시드별 불확실성을 함께 제시한다. 고정 정책의 조건 교환 결과는 따로 보고한다.

### A와 B의 판정 기준

- A는 Exp 2와 1의 팀 결과 차이를 주 지표로 둔다. 조작 확인을 위해 자체 관측이 없는 구간의 정보 나이, 위치 오차, 아군만 관측한 비율도 기록한다. Exp 0과 1의 성과 차이가 작으면 회복률은 생략한다.
- B는 사전 역할 지정 없이 어떤 기체가 정보를 제공하고 받는지, 그 역할이 얼마나 지속되며 교환되는지 기록한다. 기체 ID와 시작 위치 교환, 관측 기회 차이를 통제한다. 기회가 있을 때 자동으로 전송되는 횟수만으로 협동을 판정하지 않는다. 같은 정책에서 수신 정보를 가렸을 때 행동이 달라지는지와 팀 결과가 달라지는지를 분리해 보고한다.
- 1차 검증은 동일한 고정 상태에서 자체 관측만 가능, 아군만 관측, 둘 다 미관측인 경우다. 적 운동 특징과 정보 출처 외의 입력, 상대 관측 및 비정책 경로가 의도대로 고정되는지 대조한다. 이 검사를 통과한 뒤 학습을 시작한다.

## 미결정 사항

Q2에서는 전 적기의 운동 특징 상시 갱신을 Exp 0으로 채택할지 정한다. 채택 시 Q3에서 정책 공유와 기체별 순환 상태, Critic 입력을 확정한다. 논문 제출 전에는 초록 근거의 B10·U07·M03 원문과 공개 코드의 커밋을 고정하고, 역할·기여도 관련 문헌은 별도 검토한다.
