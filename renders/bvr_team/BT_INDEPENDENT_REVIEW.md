# 2기 BT 독립 검토 · 2026-12-17

8cbfb70 위의 작업 트리에서 CPU로 검증했다. BT와 환경 구현은 수정하지 않았다.

## 수정 요청

1. **결정 비율 집계 오류 재현** — [baseline](scripts/check_team_bt.py#L182)은 step 이후 node가 0 이상인 Red를 센다. [act](../../envs/bvr_team_bt.py#L168)는 탈락한 행에도 번호를 부여하고 [reset](../../envs/bvr_team_bt.py#L122)은 종료된 교전의 번호를 -1로 지운다. 따라서 현재 보고서의 잎별 비율을 생존 기체의 행동 빈도로 인용할 수 없다. 승패는 별도 pop_stats 경로다.
   - 재현 조건은 CPU에서 2개 교전, seed 31, scripted + bt, reset 후 alive[3]=False, t[1]=max_time-0.5, Blue 입력은 정수형 4×5 영행렬이다. 결정 직전 생존 Red는 [2, 6, 7]이고 집계된 행은 [2, 3]이다. outcome은 [0, 4]였다.
   - 결정 직전 생존 행과 BT 호출 직후 초기화 전 노드 번호를 함께 기록한다. 각 결정의 집계 수가 결정 직전 생존 Red 수와 일치하는지 검사하고 표와 그림에 쓰는 통계를 다시 생성한다. 집계용으로 상태가 있는 act를 한 번 더 호출하지 않는다.
2. **검사의 상태 보존** — [check_inputs_only](scripts/check_team_bt.py#L69)는 세 번째 act 뒤에 원래 상태를 복원하지 않는다. 다음 step 전에 추가 호출의 상태 변경이 남을 수 있다. 각 비교를 같은 스냅샷에서 시작하고 마지막에도 복원한다.
3. **학습 연결 전 확인** — YAML 기본값은 rule이다. 정식 BT 실행에서 실제 생성된 상대 종류와 시드를 기록한다. 기존 600초 내 완료 교전의 결과는 탐색용이다.

## 통과한 검사

- [test_bt_batch.py](scripts/test_bt_batch.py)에서 동일 초기 상태의 Blue 관측 설정을 바꿔도 Red 초기 입력은 일치했다. 한 교전만 시간 초과시켜도 나머지 교전의 상태, 행동, 관측, 보상과 BT 내부 상태가 중단 없는 대조 실행과 일치했다. 결정마다 BT가 한 번만 호출됐다.
- Neuralplane 환경에서 `python -m unittest discover -s renders/bvr_team/scripts -p 'test_*.py' -v` 4건 통과.
- check_team_bt.py의 check_starts, check_partial_reset, check_interface, check_inputs_only도 CPU에서 통과했다. Blue 행 변조 검사가 Red 관측을 만드는 환경 내부의 정보 출처까지 검증하지는 않는다. 장시간 GPU 기준선은 재실행하지 않았다.
