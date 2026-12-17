# C단계 · 고정 교전 수 평가

[eval_team.py](scripts/eval_team.py)는 러너와 분리해 저장된 Actor 또는 세 가지 기준선을 같은 방식으로 평가한다. 체크포인트를 계속 갱신하는 학습 로그와 별도로 보관한다.

## 실행

저장소 루트의 Neuralplane 환경에서 실행한다. 아래 RUN은 예시로 사용한 학습 폴더다. 각 출력 경로는 새 디렉터리여야 한다.

```bash
RUN=scripts/runs/2026-12-17_14-30-29_BVRTeam_bvr_team_F16_mappo_bvr_team_smoke_n4000
python renders/bvr_team/scripts/eval_team.py \
  --actor "$RUN/episode_0/actor_latest.pt" --exp 2 --device cpu \
  --seed 21001 --fights 2000 --out /tmp/eval_exp2_21001

python renders/bvr_team/scripts/eval_team.py \
  --baseline tree --exp 2 --device cuda:0 \
  --seed 21001 --fights 2000 --out /tmp/eval_tree_21001
```

- Actor 구조는 학습 폴더의 run_info.json에서 읽는다. 옮긴 파일은 --run-info로 지정한다. 저장 가중치를 엄격하게 로드하고 eval 모드와 deterministic=True로 추론한다. 두 기체의 순환 상태는 각각 0에서 시작한다.
- 기준선은 tree, rule, random을 지원한다. random은 고정 시드로 샘플링한다. rule은 실제 거리를 참조하는 기능 확인용이다. tree는 교전 시작 시 개별 상태를 추출하며 Blue 난수 시드는 평가 시드 + 1이다.
- 평가 기본값은 Exp 2, 시드 21001, 2,000교전, cuda:0이다. 훈련 메타데이터는 기록용이고 평가에는 현재 bvr_team.yaml과 명시한 평가 조건을 사용한다. 기존 실험과 비교할 때 설정 해시도 확인한다.

| 옵션 | Blue 적기 정보 | Blue 링크 손실률 |
|---|---|---|
| --exp 0 | full | 0 |
| --exp 1 | tracks | 1 |
| --exp 2 | tracks | 0 |
| --exp 3 --loss 0.5 | tracks | 지정값 (0과 1 사이) |

Red는 동일한 BT와 tracks, 링크 손실률 0을 쓴다. 양쪽 모두 동료 상태는 제공하고 관측 잡음은 끈다. 환경에서 링크는 트랙과 지원을 함께 바꾸고 추정 위치는 제어 명령에도 쓰인다. 조건 간 차이는 시스템 전체 효과로 해석한다. H3는 손실 없이 학습한 정책과 손실 조건에서 학습한 정책을 같은 평가 조건에서 각각 실행해 비교한다.

## 표본 정의와 해석

1. 시작할 때 N개 환경을 한 배치로 만든다. 각 행에서 최초 종료만 저장한다. 한 행이 여러 번 끝나도 나머지 교전을 기다린다. 자동 초기화된 행은 배치 연산에 남지만 표본에 추가하지 않는다. 해당 행의 이후 순환 상태도 분석하지 않는다.
2. 한 결정에서 여러 교전이 동시에 끝나도 각각 한 번만 센다. 종료 신호와 결과 코드가 다르거나 제한 시간 내 전체 표본을 얻지 못하면 중단한다. 환경이 정상적으로 판정한 시간 초과 무승부는 유효 표본이다.
3. 같은 초기 표본을 비교하려면 시드, 교전 수, 장치, 환경 버전과 설정을 고정한다. 교전 수가 바뀌면 난수 배치도 달라질 수 있다. 메모리 사용량은 교전 수에 비례한다.
4. fights.csv는 0부터 시작하는 환경 행 번호, 결과, 결정 횟수, 경과 초를 기록한다. summary.json에는 설정·시드·체크포인트와 설정 파일 SHA-256, 건수, 평균 시간, 비율 및 Wilson 95% 신뢰구간을 기록한다.
5. 상호 배타적인 결과는 blue_win, red_win, both_lost, draw 네 가지다. draw는 양측 생존 상태에서 시간 초과 또는 탄약 소진으로 끝난 경우다. 별도 보고하는 draw_including_both_lost는 마지막 두 항목을 합친 값이므로 합계에 다시 넣지 않는다.
6. 각 구간은 해당 고정 정책과 설정에서 교전을 독립 표본으로 간주한 개별 비율의 구간이다. 학습 시드 간 편차나 쌍을 이룬 조건 간 차이의 구간을 대신하지 않는다. 탐색용 체크포인트 결과만으로 협동 효과를 판단하지 않는다.

## 검증

```bash
OMP_NUM_THREADS=1 python -m unittest discover -s renders/bvr_team/scripts -p 'test_eval_team.py' -v
```

합성 배치에서 조기 종료·중복 종료·동시 종료·미완료를 검사한다. CPU 환경에서는 짧은 시간 제한으로 세 기준선과 저장한 Actor를 각각 실행하고 동일 입력에 대한 재로딩 행동을 확인한다.

### 학습기 담당자에게 전달할 사항

2026-12-17 전체 테스트에서 test_train_save_reload의 짧은 rollout 중 runner/F16sim_runner.py의 average_episode_rewards에 0 나눗셈 경고가 발생했다. 종료 건수가 0인 구간은 평균 보상을 기록하지 않고 종료 건수를 함께 표시하는 방안을 권장한다. 이 도구는 해당 평균이나 pop_stats를 읽지 않는다.

### 2026-12-17 14:55 작업 분담

Codex가 C단계 n4000 episode_0의 GPU 비교 검증을 진행 중이다. Claude의 B단계 학습기 파일과 D단계 학습은 건드리지 않는다. 비교 결과는 여기 기록한다.

### 2026-12-17 GPU 비교 검증 결과 (Claude가 이어받아 정리)

Codex가 15:07에 GPU 평가(`results/eval_smoke_ep0_exp2_s21001_gpu/`)를 마쳤다. Claude가 [compare_eval_devices.py](scripts/compare_eval_devices.py)로 CPU 평가와 대조했다(`results/eval_smoke_ep0_exp2_s21001_cpu_vs_gpu.json`). 체크포인트, 시드 21001, Exp 2, 2,000교전, 설정 해시가 같다.

| | Blue 승 | Red 승 | 무승부 | 평균 교전 시간 |
|---|---:|---:|---:|---:|
| CPU | 0 | 885 | 1,115 | 471.06 s |
| GPU | 0 | 884 | 1,116 | 470.94 s |

- 같은 교전 ID끼리 결과가 같은 교전은 1,963개(98.2%)다. 결과·결정 수까지 같은 행은 1,312개다. 평균 시간 차이는 교전당 2.2초다.
- 결과가 바뀐 37개는 무승부→Red 승 18개, Red 승→무승부 19개로 한쪽으로 치우치지 않았다. 장치마다 부동소수 연산 순서가 달라 개별 교전이 중간에 갈라진 것으로 본다. 집계 비율은 Wilson 구간 안에서 같다.
- 결론: 도구는 GPU에서도 정상 동작한다. 다만 교전 단위로는 장치 간 결과가 같지 않다. 조건 간 짝 비교(Exp 0–3, H3)는 모든 평가를 같은 장치(cuda:0)와 같은 torch 버전에서 돌린다.
- GPU 평가를 학습과 동시에 돌리면 학습 속도가 크게 떨어진다(D단계 시험 학습 FPS 4,400 → 약 2,000). 체크포인트 평가는 학습이 끝난 뒤 몰아서 돌린다.
