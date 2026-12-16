# BVR 교전 리플레이 뷰어

Tacview처럼 마우스로 돌려 보는 1:1 BVR 교전 뷰어. 브라우저에서 돌아가고, 설치할 것은 없다 (three.js는 `vendor/`에 들어 있음).

## 보기

```bash
python renders/viewer/serve.py          # http://127.0.0.1:8765 이 브라우저에서 열린다
```

- 위 막대: 녹화 묶음, 결과로 거르기(무승부/승/패), 교전 고르기. `N`/`P` = 다음/이전 교전.
- 왼쪽: 두 기체의 고도·속도·하중·받음각, 남은 미사일, 경보/레이더/발사 가능 표시, 적 방향과 적 기수, 그 1초에 정책(또는 행동 트리)이 고른 행동.
- 오른쪽: 사건 목록(누르면 그 3초 전으로 감)과 **미사일 표**(발사 거리, 탐색기 켜진 거리, 표적이 등 돌린 시각, 최대/끝 Mach, 결과).
- 아래 그래프: 흰 선 = 두 기체 거리, 빨강/파랑 = 고도, 위쪽 막대 = 미사일 비행, 아래 띠 = 매초 고른 기수(접근·크랭크·빔·이탈). 누르면 그 시각으로 감.
- 카메라 `1`–`6`: 자유, RED/BLUE 따라가기, RED/BLUE 뒤에서 적 보기(padlock), 미사일. `T` 위에서, `F` 전체, `H` 도움말.
- 주소로 특정 순간 열기: `http://127.0.0.1:8765/#<묶음>%2Ffight_00.json&t=120&cam=padR&tab=ms`

## 새 교전 녹화

```bash
conda activate Neuralplane
python renders/viewer/record_fights.py --red bvr_r4_slfire_bt7/40 --blue bt --fights 24 --seed 23
```

- `--red` / `--blue`: `실험이름/에폭` (예 `bvr_attack_bt/49`), `bt`, `rule`.
- 결과는 `renders/viewer/fights/<red>_vs_<blue>_seed<seed>/`에 저장되고 `fights/index.json`이 다시 만들어진다. 뷰어를 새로고침하면 보인다.
- GPU에서 교전 수와 상관없이 약 3분 (300 초 교전을 20 Hz로 기록, 교전 하나에 0.3–0.8 MB).
- `record_default.sh` = 처음 만든 세 묶음 (R4/40 vs attack_bt/49, R4/40 거울전, R4/40 vs bt).
