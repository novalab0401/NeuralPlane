# Training opponents, robustness to unseen opponents, and team-size generalization in multi-agent air-combat RL

Scope: air-combat RL papers from 2019–2026 (most from 2022–2026) on (a) opponent curricula, self-play, league and population training and how robustness to unseen opponents is evaluated, and (b) generalization across team sizes using permutation-invariant, attention or graph policies. Research date: 2026-12-16.

Reliability legend:
- **[full]** I read the full text or extracted the PDF/XML text.
- **[abs]** I read only the abstract or landing page.
- **[snip]** I saw only search-engine snippets. Treat these as provisional.

Paywalled ScienceDirect, IEEE Xplore and Springer pages returned 403 errors or empty pages, so several entries are abstract- or snippet-level only.

---

## Q0. Per-paper comparison table (objective)

### Takeaway
Of the 21 air-combat entries found:
- **Opponent breadth.** Most train against a curriculum of static, random and scripted opponents followed by self-play or a self-play pool. Evaluation is almost always against the same opponent family used in training. Only one paper (Wang L. et al., 2026) reports an explicit cross-play table against held-out opponent types.
- **Elo.** No multi-aircraft paper reports Elo-based evaluation. LAG's 1v1 runner updates Elo internally to sample opponents. Its 2v2 runner leaves Elo as a TODO.
- **Team-size transfer.** The only clear train-small/test-large result with numbers is Selmonaj et al. (2025): train the commander at 3v3, evaluate at 5v5 and 10v10.

### Cited Findings

#### Per-paper table

Abbreviations: SP = self-play, FSP = fictitious self-play, PFSP = prioritized FSP, WR = win rate, CTDE = centralized training, decentralized execution, N = number of aircraft. "not stated" means the source I could access did not say.

| # | Paper (citation, URL) | 1) Aircraft count: train → test | 2) Flight model / simulator | 3) Weapons & sensors; partial observability (PO) | 4) Opponents: train / eval; unseen tested?; metric | 5) Communication | 6) Validation | 7) Scale | 8) Architecture; variable N? |
|---|---|---|---|---|---|---|---|---|---|
| A1 | Selmonaj, Del Rio, Schneider, Antonucci, "Coordinated Strategies in Realistic Air Combat by Hierarchical MARL," IEEE ICA 2025, [arXiv 2510.11474](https://arxiv.org/abs/2510.11474) **[full]** | Heterogeneous F-16 + A-4. Low-level policies trained 1v1; commander trained 3v3. Tested 3v3, 5v5 and 10v10 zero-shot (shared policies) | JSBSim 6-DOF in a custom 3D environment. Integration with VR-Forces over DIS shown, but "complete integration … left as future work" | Cannon only (WVR dogfight). "Missiles are excluded." PO: commander sees self, 2 closest enemies, 1 nearest friend | **Train:** L1 scripted random-waypoint, L2 scripted pursuer with cannon, L3 self-play, L4 "league-play" (each episode's opponents drawn at random from L3 policies). Commander trained against a fixed mix of L4 policies (attack 40 / engage 40 / defend 20 %). **Eval:** same mix, shifted to 70/20/10 %. Unseen: no (same policy family). **Metric:** W/D/L over 1,000 episodes | None explicit | In-sim. VR-Forces demo only | 32-core 3.6 GHz CPU. About 10 h per initial low-level level, up to 30 h per later level and per commander. About 30M samples in plots | MLP + attention module (size 200), PPO/SPO, CTDE. Variable N handled by fixed k-nearest observation + per-type parameter sharing |
| A2 | Selmonaj, Szehr, Del Rio, Antonucci, Schneider, Rüegsegger, "Hierarchical MARL for Air Combat Maneuvering," [arXiv 2309.11247](https://arxiv.org/abs/2309.11247) (ICMLA 2023 per ResearchGate; arXiv lists no venue) **[full]** | Heterogeneous AC1 + AC2. Low-level trained 2v2; commander trained 3v3. Evaluated 2v2 through 5v5 | 2D, constant altitude, "based on Dassault Rafale" dynamics. DOF class not stated | Cannon (both types) + rockets (AC1). WVR. PO: nearest-k entities | **Train:** L1 static, L2 random, L3 scripted (engage nearest, randomly escape), L4 previous-level policy, L5 random mix of L1–L4 ("fictitious self-play"). **Eval:** L5 agents vs L4 opponents. Unseen: no. **Metric:** W/D/L over 1,000 episodes (numbers only in figures) | None ("future work") | In-sim | Steps and wall-clock not stated. Ray RLlib | Self-attention (fight policy), GRU (commander), PPO, CTDE, parameter sharing. Variable N via nearest-k. Authors: commander "has difficulties … coordinating large team configurations" |
| A3 | Kong, Zhou, Du, Zhou, Zhao, "Hierarchical MARL for multi-aircraft close-range air combat," *IET Control Theory & Applications* 17(13):1840–1862, 2023, [doi:10.1049/cth2.12413](https://doi.org/10.1049/cth2.12413) **[snip]** | "Variable-size formation." Symmetric and asymmetric scenarios; exact N not stated | not stated | Close-range (WVR); details not stated | **Train:** recurrent SAC + "competitive self-play" for sub-strategies; HMARL high level selects targets and sub-strategies. **Eval:** not stated | not stated | In-sim | not stated | A2 describes it as using attention, self-play, and a DQN/QMIX high level. Handles variable N per abstract |
| A4 | Wang H. et al., "Enhancing multi-UAV air combat decision making via hierarchical RL," *Scientific Reports* 14:4458, 2024, [doi:10.1038/s41598-024-54938-5](https://www.nature.com/articles/s41598-024-54938-5) **[full]** | 4v4 and 8v8, trained separately. Disadvantaged tests at 5v8, 6v8, 7v8 | JSBSim | Missiles (6, range 0–1,200 m). Radar 0–1,800 m; undetected info zeroed (PO) | **Train/eval opponent policy: not clearly stated** in the text I read. "Final models trained using each algorithm for confrontation testing." Unseen: not stated. **Metric:** WR / loss rate over 100 rounds × 500 games. Ours 4v4 0.647, 8v8 0.829 (QMIX 0.588 / 0.818). About 50 % WR at 6v8 | not stated | In-sim | Xeon 4210R + RTX 3080. 600 s episodes, 1 s step | QMIX-based hierarchical (maneuver + attack-target layers) with experience decomposition. No team-size transfer |
| A5 | Huo, Wang, Han, "Autonomous air combat decision making via graph neural networks and RL (GraphZero-PPO)," *Scientific Reports* 15:16169, 2025, [doi:10.1038/s41598-025-00463-y](https://doi.org/10.1038/s41598-025-00463-y) **[full-text grep]** | 1v1 and 8v8 (separate experiments) | Text discusses a 6-DOF model. Simulator not identified in my extraction | Missiles; relative-state observations | Blue (opponent) policy type not identified in my extraction. "Against the same opponent … average win rate exceeding 80%." Unseen: not stated | Graph message passing (GraphSAGE) | In-sim | Tesla P100 | GraphSAGE + PPO + zero-order optimization. Graph is size-agnostic in principle, but no cross-size transfer reported |
| A6 | Wang L., Liu Y. et al., "A cognitive synergetic hierarchical framework for UAV swarm combat via speculative inference and role-decoupled RL," *Frontiers in Neurorobotics*, 2026, [doi:10.3389/fnbot.2026.1799054](https://doi.org/10.3389/fnbot.2026.1799054) **[full-text grep]** | 2v2, 4v4, 6v6, 8v8. Whether each size was retrained or zero-shot is **not stated** in my extraction | JSBSim F-16, nonlinear 6-DOF; 50 Hz physics, 10 Hz decisions | Missiles; radar 80 km lock, 150 km search; jammers mask radar within 20 km; 50 ms network delay | LLM "Strategic Brain" (DeepSeek-R1 distills) + MAPPO "Torso". **Eval:** 500 trials. **Cross-play in 6v6** vs expert system 79.0 %, RL-trained swarm 68.5 %, evolutionary swarm 65.2 % (MAT 52.0 / 38.5 / 35.2). Training opponents and whether these were held out: not stated | Shared intent from the LLM; network delay modeled | In-sim. Edge inference on Jetson AGX Orin | Dual RTX 3090 + Jetson Orin. "A million training steps" (Scenario B) | MAPPO with GAT critic. WR by size: ours 0.88 / 0.84 / 0.79 / 0.74; MAT 0.71 / 0.60 / 0.52 / 0.35 |
| A7 | Wang Yihuan, Ma Y. et al., "Multi-Agent Air Combat Decision-Making Based on Battlefield Attention Information," EasyChair Preprint 15393, Nov 2024, [link](https://easychair.org/publications/preprint/BHLH/open) **[full]** | Trained 2v2 → transferred to 5v5 **with further training** (not zero-shot) | 2D custom simulator | Short-range missiles (≤ 11 km, Pk 0.75) + cannon | **Train:** L1 static, L2 random, L3 scripted, L4 self-play. **Eval:** win rate vs curriculum opponents. Unseen: no | not stated | In-sim | not stated | Embedding + LSTM + multi-head attention. LSTM/Transformer weights reused; FC and embedding layers re-initialized for 5v5. **The preprint text literally reads "a win rate as high as [insert specific percentage here]"**, so it reports no transfer number |
| A8 | Sun Z., Wu H. et al., "Multi-agent air combat with two-stage graph-attention communication," *Neural Computing and Applications*, 2023, [doi:10.1007/s00521-023-08784-7](https://link.springer.com/article/10.1007/s00521-023-08784-7) **[snip]** | "Large numbers of UCAVs"; exact N not stated | not stated | not stated | not stated | **Yes**: learned graph-attention communication (stage 1 prunes edges, stage 2 weights them) | In-sim | not stated | GNN with two-stage graph attention + MAPPO |
| A9 | Zheng Z., Wei C., Duan H., "UAV swarm air combat maneuver decision-making method based on MARL and transferring," *Sci. China Inf. Sci.* 67(8), 2024, [doi:10.1007/s11432-023-4088-2](https://doi.org/10.1007/s11432-023-4088-2) **[snip]** | Transfer "from simple duels to complex" engagements, as described by [A6](https://doi.org/10.3389/fnbot.2026.1799054). Exact sizes not stated | not stated | not stated | not stated. A6 uses it as a baseline: WR 0.78 / 0.72 / 0.65 / 0.51 at 2v2 / 4v4 / 6v6 / 8v8 (A6's own runs) | not stated | In-sim | not stated | "Actor architecture with three subnetworks" for knowledge transfer (per A6) |
| A10 | Liu J., Gao Y. et al., "DRG-MAPPO: Hierarchical Dynamic Role-Graph MARL for Cooperative Air Combat," [arXiv 2609.11155](https://arxiv.org/abs/2609.11155), 2026 **[abs]** | not stated | not stated | not stated | not stated. Abstract: 87 % WR | not stated | In-sim (implied) | not stated | Graph attention over allies, enemies and threats; high-level role assignment (leader/supporter); target-priority auxiliary task |
| A11 | Li C., Gao Y. et al., "Evolutionary Enhanced MARL for Cooperative Air Combat (ACE-MAPPO)," [arXiv 2605.25091](https://arxiv.org/abs/2605.25091), 2026 **[abs]** | 2v2 BVR (per search snippet) | not stated | BVR; details not stated | Population with genetic soft update + "adversarial evolutionary curriculum." Opponent identity not stated | not stated | In-sim | not stated | MAPPO-based |
| A12 | Sun H., Tan M., "BVR Sim: An Open and High-Throughput Environment for Heterogeneous Air-Combat RL," [arXiv 2608.25419](https://arxiv.org/abs/2608.25419), 2026 **[abs]** | Environment runs up to 10v10. Policy trained on F-16; tested on "unseen aircraft" | JSBSim (F-15, F-16, F/A-18, F-22) with inner-loop controllers; tactical action interface | Configurable weapons and sensors; PO | Scripted opponents supported; training opponent not stated. **Unseen airframes:** mean WR 45.5 % | not stated | Sim-to-sim across airframes | C++ backend 104 sim-s per wall-s (1v1, 0.4 s decisions) | Entity-oriented observations; MAPPO/HAPPO adapters |
| A13 | "An evolutionary MARL algorithm for multi-UAV air combat (E-MATD3)," *Knowledge-Based Systems*, 2024, [link](https://www.sciencedirect.com/science/article/abs/pii/S0950705124006348) **[snip; page 403]** | Multi-UAV; N not stated | not stated | not stated | Population of UAV groups, each trained against opponents using different strategies, to address "the strategic cycle caused by self-play." Eval: not stated | not stated | In-sim | not stated | MATD3 + evolutionary algorithm |
| A14 | "Decision-making in close-range air combat based on RL and population game," *Acta Aeronautica et Astronautica Sinica*, 2023/24, [doi:10.7527/S1000-6893.2023.29446](https://hkxb.buaa.edu.cn/EN/10.7527/S1000-6893.2023.29446) **[snip; page 404]** | Close-range; N not stated (likely 1v1, unverified) | not stated | WVR | Population of agents with different reward weights to counter overfitting and strategy cycles. **Figures track Elo during population training** (per snippet) | not stated | In-sim | not stated | not stated |
| A15 | "A hierarchical RL framework for multi-UAV combat using leader–follower strategy," *Knowledge-Based Systems*, 2025, [link](https://www.sciencedirect.com/science/article/abs/pii/S0950705125004344) **[snip; page 403]** | Evaluated in 4v4 and 8v8 (train/test split not stated) | not stated | not stated | not stated | Leader–follower structure | In-sim | not stated | Hierarchical MAPPO |
| A16 | Liu Q., Jiang Y., Ma X., "Light Aircraft Game (LAG)," GitHub, 2022, [github.com/liuqh16/LAG](https://github.com/liuqh16/LAG) **[repo page + local code clone, commit ebd3a38, 2025-05-19]** | 1v1 (SingleCombat), 2v2 (MultiCombat). Fixed N per YAML | JSBSim 1.1.6, F-16 | Missiles (proportional navigation); gun not mentioned | **Train:** self-play with `sp`, `fsp`, and a `PFSP` class (Elo-softmax opponent sampling); the CLI help lists `["sp", "fsp"]`. Elo updated in the 1v1 self-play runner; the 2v2 runner has "TODO: use eval results to update elo". **Eval:** "vs-baseline" scripted agents. Unseen: no | none | In-sim | not stated | PPO/MAPPO (MLP+GRU in code). No variable N |
| A17 | Pope et al., "Hierarchical RL for Air Combat at DARPA's AlphaDogfight Trials," ICUAS 2021 / *IEEE Trans. AI* 4(6), 2023, [arXiv 2105.00990](https://arxiv.org/abs/2105.00990) **[abs]** | 1v1 (F-16) | not stated on the abstract page | Gun dogfight (ADT; not stated on that page) | Opponent training not described in the abstract. Beat human expert pilots; 2nd place in the ADT championship | n/a | In-sim (human-vs-AI in sim) | not stated | Hierarchical policy selector + specialized low-level policies (max-entropy off-policy) |
| A18 | Zhang L., Zhao J., Zhang Y., "Survival-aware self-play RL for partially observable BVR air combat," *Proc. IMechE Part G*, 2026, [doi:10.1177/09544100261497387](https://journals.sagepub.com/doi/10.1177/09544100261497387) **[snip]** | not stated | not stated | BVR, partially observable | Recurrent MAPPO-style protagonist; "opponents are sampled from frozen historical policy snapshots" (FSP-like). Eval: not stated | not stated | In-sim | not stated | Recurrent (MAPPO-style) |
| A19 | "H3E: Learning air combat with a three-level hierarchical framework embedding expert knowledge," *Expert Systems with Applications*, 2024, [link](https://www.sciencedirect.com/science/article/abs/pii/S0957417423035868) **[snip]** | 1v1 BVR | not stated | BVR | Top-level commander selects mid-level strategies via **PFSP** | n/a | In-sim | not stated | 3-level hierarchy |
| A20 | "Enhancing Neural Fictitious Self-Play for Symmetric Team Games: A Two-Stage Training Framework," IEEE (doc 11228411), 2025, [link](https://ieeexplore.ieee.org/document/11228411/) **[snip; page empty]** | 2v2 BVR | not stated | BVR | MARL + NFSP for adaptability to different opponents. Explicitly flags **non-transitivity** and reward sparsity as core difficulties | not stated | In-sim | not stated | not stated |
| A21 | Selmonaj et al., "Towards Human Engagement with Realistic AI Combat Pilots," [arXiv 2509.26002](https://arxiv.org/abs/2509.26002), 2025 **[snip]** | not stated (3D, JSBSim lineage of A1) | 3D sim | not stated | MA-PPO + curriculum + self-play; real-time human-vs-agent interaction | not stated | Human-in-the-loop in sim (not HIL hardware) | not stated | not stated |

Related but not tabulated (title known only from citations):
- Jiang et al. 2023, "Short-range air combat maneuver decision of UAV swarm based on multi-agent Transformer introducing virtual objects," cited as [7] in [A1](https://arxiv.org/abs/2510.11474).
- Selmonaj et al., "Explaining Strategic Decisions in MARL for Aerial Combat Tactics," [arXiv 2505.11311](https://arxiv.org/abs/2505.11311). A search snippet says it uses "a league-based self-play mechanism, which incorporates curriculum learning." The paper itself focuses on explainability.

### Inferences
- **Opponent design.** The dominant pattern is a hand-built curriculum (static → random → scripted → self-play or snapshot pool). Papers call this "fictitious self-play" or "league-play," but it is much narrower than AlphaStar's league: there are no exploiters and no payoff-based matchmaking.
- **Simulators.** JSBSim is the usual 6-DOF backbone (A1, A4, A6, A12, A16). Graph and attention architectures appear more often in papers with simplified or unspecified dynamics.
- **Missing dimensions.** Communication models and real or HIL validation are almost entirely absent. No paper found here goes beyond in-sim, sim-to-sim (A12 airframe transfer), or a VR-Forces demonstration (A1).

### Gaps
- Full texts were unavailable for A3, A8, A9, A13, A14, A15, A18, A19 and A20, so many cells are "not stated" because of access limits, not because the papers omit the information.
- For A6 I could not determine whether the 4v4–8v8 policies were retrained per size or transferred.
- A4 and A5 do not clearly name their opponent policy (scripted vs. learned) in the text I extracted.

---

## Q1. Which air-combat RL works use league or population training, and do they report non-transitivity or strategy cycling?

### Takeaway
"League" or "population" training appears in a handful of works: Selmonaj 2023/2025, E-MATD3 2024, the Acta Aeronautica population-game paper, LAG's FSP/PFSP, H3E's PFSP, the NFSP 2v2 BVR paper, and ACE-MAPPO. Non-transitivity or strategy cycling is invoked as **motivation**, never measured with a cross-play matrix or cycle analysis. No AlphaStar-style league (main agents + main exploiters + league exploiters) was found in an air-combat paper.

### Cited Findings
- **Selmonaj 2025 (A1).** The "league-play" stage is L4: "each control policy πc is trained against mixed opponent behaviors, i.e., in each episode, opponents are randomly assigned any πc from L3." The commander then faces a fixed mixture of L4 policies (40/40/20 %). There is no exploiter, Elo, or payoff matrix — [arXiv 2510.11474](https://arxiv.org/abs/2510.11474)
- **Selmonaj 2023 (A2).** Curriculum L1 static → L2 random → L3 scripted → L4 previous policy → L5 random mixture of L1–L4, described as fictitious self-play — [arXiv 2309.11247](https://arxiv.org/html/2309.11247)
- **E-MATD3 (A13).** Maintains a population of UAV groups "trained adversarially against opponents using different strategies" to address "the strategic cycle caused by self-play" (snippet; full text paywalled) — [KBS 2024](https://www.sciencedirect.com/science/article/abs/pii/S0950705124006348)
- **Population game (A14).** Uses a population with different reward weights against overfitting and "strategy cycles," with Elo values tracked during population training (snippet only; page returned 404) — [Acta Aeronautica et Astronautica Sinica](https://hkxb.buaa.edu.cn/EN/10.7527/S1000-6893.2023.29446)
- **NFSP 2v2 BVR (A20).** Names "reward sparsity and non-transitivity" as core difficulties of 2-v-2 BVR and uses NFSP to improve adaptability to different opponents (snippet) — [IEEE 11228411](https://ieeexplore.ieee.org/document/11228411/)
- **H3E (A19).** Top level selects mid-level strategies "based on the prioritized fictitious self-play (PFSP) mechanism" (1v1 BVR) — [ESWA](https://www.sciencedirect.com/science/article/abs/pii/S0957417423035868)
- **GraphZero-PPO (A5) related work.** Says that beyond 2v2, "strategy cycling in self-play" emerges, and cites E-MATD3 as addressing it — [Sci. Rep. 2025](https://doi.org/10.1038/s41598-025-00463-y)
- **LAG (A16).** The code contains `SP` (latest), `FSP` (uniform over history) and `PFSP` (softmax over Elo-based win probability) opponent samplers. The 1v1 self-play runner updates Elo. The 2v2 `share_jsbsim_runner.py` has "TODO: use eval results to update elo" — [LAG GitHub](https://github.com/liuqh16/LAG); verified in local clone `/home/jaeho/jaeho_ws/f16_combat/src/LAG/algorithms/utils/selfplay.py`
- **Survival-aware self-play BVR (A18).** Samples opponents "from frozen historical policy snapshots" — [Proc. IMechE G 2026](https://journals.sagepub.com/doi/10.1177/09544100261497387)
- **A6 related work.** Cites Han et al. 2025a, "Prioritized Population Play with Diversified Partners (P3DPs)," for UAV combat robustness via "prioritized historical sampling." I did not locate the primary source — [Front. Neurorobot. 2026](https://doi.org/10.3389/fnbot.2026.1799054)
- **Outside air combat.** FightLadder compares IPPO, FSP, PSRO and league training (main agent + league exploiters + main exploiter) using Elo — the evaluation protocol air-combat papers lack — [arXiv 2406.02081](https://arxiv.org/pdf/2406.02081)

### Inferences
- In air combat, "league" mostly means uniform sampling from a frozen pool of earlier or skill-specific policies. Proper PFSP-with-exploiters leagues, and quantitative non-transitivity evidence (cross-play payoff matrices, intransitive cycles, Nash-averaged ratings), are an open gap.
- The user's local `envs/bvr_league.py` and its PFSP config already sit closer to the AlphaStar recipe than most published air-combat work. This is an inference from file names only; I did not inspect those files.

### Gaps
- I could not access full texts of E-MATD3, the Acta Aeronautica population-game paper, or the NFSP 2v2 paper, so I cannot say whether they **show** cycling data or only assert it.
- I found no air-combat paper reporting a full cross-play payoff matrix among training-population members, or an exploitability estimate.

---

## Q2. How often is evaluation done only against the scripted or self-play opponent family used in training (a weak evaluation)?

### Takeaway
In nearly every paper whose evaluation protocol I could read (A1, A2, A4, A5, A7, A16), evaluation uses the same opponent family as training. The exception is A6 (Frontiers 2026), which reports a 6v6 cross-play table against three opponent types. Even there, the text I extracted does not say whether those opponents were held out from training.

### Cited Findings
- **A1.** Evaluation keeps the L4 mixed-policy opponents and only shifts the mixture to 70/20/10 % "to increase enemy aggressiveness." The horizon is 10× the training horizon — [arXiv 2510.11474](https://arxiv.org/abs/2510.11474)
- **A2.** The fight policy is evaluated with "L5 agents against L4 opponents" — both from its own curriculum — [arXiv 2309.11247](https://arxiv.org/html/2309.11247)
- **A7.** Reports win rate against its curriculum opponents (static, random, scripted, self-play). Its 5v5 transfer win rate is a literal placeholder: "[insert specific percentage here]" — [EasyChair 15393](https://easychair.org/publications/preprint/BHLH/open)
- **A4.** Reports win rate and loss rate over 100 rounds × 500 games, comparing its own method with QMIX, VDN and COMA. The opponent policy in the confrontation is not clearly identified in the text — [Sci. Rep. 2024](https://www.nature.com/articles/s41598-024-54938-5)
- **A5.** Reports ">80 %" average win rate "against the same opponent" — [Sci. Rep. 2025](https://doi.org/10.1038/s41598-025-00463-y)
- **A6.** Table 5, "Cross-play win rates (%) in 6v6 combat against diverse adversarial policies": vs expert system / RL-trained swarm / evolutionary swarm = 79.0 / 68.5 / 65.2 for the proposed method, and 52.0 / 38.5 / 35.2 for MAT — [Front. Neurorobot. 2026](https://doi.org/10.3389/fnbot.2026.1799054)
- **A16.** LAG provides "vs-baseline" evaluation against scripted agents per task, plus Elo among self-play snapshots in 1v1 — [LAG](https://github.com/liuqh16/LAG)
- **A12.** Its "unseen" test is about unseen **airframes**, not unseen opponents: 45.5 % mean WR — [arXiv 2608.25419](https://arxiv.org/abs/2608.25419)
- **Survey context.** The air-combat behavior-modeling survey by Gorton et al. is cited by A1 as [4] — [arXiv 2404.13954](https://arxiv.org/pdf/2404.13954). I did not re-read it for this question.

### Inferences
- Of the 7 papers whose evaluation opponent I could read (A1, A2, A4, A5, A6, A7, A16), 6 evaluate only within the training opponent family. That is roughly 6/7. This count is approximate and depends on how strictly "same family" is read.
- Typical gaps:
  - No held-out opponent sets.
  - No mutual cross-play between independently trained seeds or algorithms.
  - No Elo or Nash-averaged rating.
  - No exploiter or best-response (exploitability) test.
- This is a clear research gap for a student. A cheap but credible protocol is a held-out opponent zoo (rule-based, behavior-tree and independently seeded RL policies) plus a full cross-play matrix and an exploiter test.

### Gaps
- I could not verify evaluation protocols for the paywalled entries (A3, A8, A9, A13–A15, A18–A20).

---

## Q3. Which works show zero-shot transfer to larger team sizes, and how much performance is retained?

### Takeaway
The only clearly documented zero-shot train-small/test-large result with numbers is Selmonaj et al. 2025 (A1):
- The commander is trained at 3v3 and evaluated at 5v5 and 10v10 with shared, nearest-k-observation policies.
- MA-SPO win rate goes 90 % → 87 % → 83 %, so about 92 % of the 3v3 win rate is retained at 10v10.
- This is against the same opponent family it was trained with.

Other "scaling" results either retrain per size (A4, A5, apparently A6) or fine-tune after transfer (A7, number missing).

### Cited Findings
- **A1, Table I** (1,000 episodes per cell; eval horizon 10× training):

  | Team size | MA-SPO W/D/L (%) | MA-PPO W/D/L (%) |
  |---|---|---|
  | 3v3 | 90 / 3 / 7 | 88 / 3 / 9 |
  | 5v5 | 87 / 4 / 9 | 82 / 6 / 12 |
  | 10v10 | 83 / 6 / 11 | 80 / 7 / 13 |

  The fully connected non-hierarchical baseline (FC-SPO) gets 0 % at every size. "As combat size increases, MA-SPO tends to become more cautious." Low-level policies are trained 1v1 and the commander 3v3, so 5v5 and 10v10 are unseen sizes — [arXiv 2510.11474](https://arxiv.org/abs/2510.11474)
- **A1 mechanism.** Variable N is handled by fixed-size nearest-k observations (commander sees self, 2 closest opponents, 1 nearest friend) plus per-type parameter sharing — not by a set or graph encoder over all entities — [arXiv 2510.11474](https://arxiv.org/abs/2510.11474)
- **A2** (earlier 2D version, evaluated 2v2–5v5): "draws rise as team size grows." The commander helps small teams, but its win-loss ratio trends toward parity at larger sizes. In the authors' words, the commander "has difficulties in successfully coordinating larg[e] team configurations" — [arXiv 2309.11247](https://arxiv.org/html/2309.11247)
- **A6, Table 6** (win rate at 2v2 / 4v4 / 6v6 / 8v8):

  | Method | 2v2 | 4v4 | 6v6 | 8v8 |
  |---|---|---|---|---|
  | Proposed | 0.88 | 0.84 | 0.79 | 0.74 |
  | Zheng et al. 2024 | 0.78 | 0.72 | 0.65 | 0.51 |
  | MAT | 0.71 | 0.60 | 0.52 | 0.35 |

  The authors attribute MAT's decline to its global attention struggling with credit assignment in dense topologies. Whether these are zero-shot or retrained per size was **not stated** in the text I extracted — [Front. Neurorobot. 2026](https://doi.org/10.3389/fnbot.2026.1799054)
- **A7.** Transfers 2v2 → 5v5 by reusing LSTM/Transformer weights, re-initializing FC and embedding layers, and **continuing training**. It claims faster convergence but gives no numeric win rate — [EasyChair 15393](https://easychair.org/publications/preprint/BHLH/open)
- **A4.** Trains 4v4 and 8v8 separately. Tests numerical disadvantage (5v8, 6v8, 7v8), reaching about 50 % WR at 6v8. This is a robustness-to-force-ratio test, not a train-small/test-large test — [Sci. Rep. 2024](https://www.nature.com/articles/s41598-024-54938-5)
- **A5.** GraphSAGE-based. Runs 1v1 and 8v8 experiments but reports no cross-size transfer — [Sci. Rep. 2025](https://doi.org/10.1038/s41598-025-00463-y)
- **A9.** Zheng, Wei & Duan 2024 is described by A6 as transferring "from simple duels to complex" engagements. Details unverified — [SCIS 2024](https://doi.org/10.1007/s11432-023-4088-2)
- A search-result summary of a ResearchGate "comparative analysis" paper mentioned "trained in 2v2 … achieved an 80% win rate in 10-versus-10." This appears to paraphrase A1 (whose 10v10 is 80–83 % but trained at 3v3, not 2v2). **Do not cite it as independent evidence** — [ResearchGate](https://www.researchgate.net/publication/408124010_Comparative_Analysis_of_Artificial_Intelligence-Based_Learning_Systems_Used_in_Air_Combat_Simulation_Environments)

### Inferences
- **Open gap 1.** Zero-shot team-size generalization in **6-DOF BVR with missiles and radar** appears unstudied. A1 is WVR, cannon-only and excludes missiles; A2 is 2D.
- **Open gap 2.** No air-combat paper tests team-size transfer **against unseen opponents** at the same time. A1's retention figure is measured against the same mixed-policy opponents.
- **Open gap 3.** True entity-based set encoders (REFIL/UPDeT-style attention over all entities, with masking) are rarely combined with a zero-shot size sweep in air combat. Most papers use nearest-k truncation, which is cheap but caps situational awareness.

### Gaps
- I could not confirm whether A6's multi-size numbers are zero-shot.
- I found no paper reporting zero-shot 2v2 → 4v4 specifically on LAG/JSBSim BVR.

---

## Q4. Key general-MARL references (outside air combat)

### Takeaway
For team-size generalization, the canonical references are entity-based attention (REFIL, UPDeT) and sequence-model MARL (MAT). For opponent robustness, the canonical references are AlphaStar's league (with PFSP and exploiters) and PSRO. FightLadder is a recent benchmark comparing these under Elo.

### Cited Findings
Note: the four primary references below were not re-fetched in this session. The one-line descriptions come from their well-known abstracts. Verify before quoting.
- **REFIL** — Iqbal et al., "Randomized Entity-wise Factorization for Multi-Agent RL," ICML 2021. Entity-based attention value factorization with randomized sub-group imagined credit, aimed at generalizing across varying numbers and types of entities in StarCraft — [arXiv 2006.04222](https://arxiv.org/abs/2006.04222)
- **UPDeT** — Hu et al., "Universal Multi-agent RL via Policy Decoupling with Transformers," ICLR 2021. A transformer policy whose observation-entity tokens and decoupled action heads let one model transfer across tasks with different numbers of agents without retraining the architecture — [arXiv 2101.08001](https://arxiv.org/abs/2101.08001)
- **MAT** — Wen et al., "Multi-Agent Reinforcement Learning is a Sequence Modeling Problem," NeurIPS 2022. An encoder-decoder transformer that outputs agents' actions autoregressively. It reports few-shot/zero-shot transfer across agent counts on SMAC/MA-MuJoCo. In air combat, A6 reports MAT degrading from 0.71 to 0.35 WR between 2v2 and 8v8 — [arXiv 2205.14953](https://arxiv.org/abs/2205.14953); [A6](https://doi.org/10.3389/fnbot.2026.1799054)
- **AlphaStar** — Vinyals et al., "Grandmaster level in StarCraft II using multi-agent RL," Nature 2019. League training with main agents, main exploiters and league exploiters, plus PFSP matchmaking, to counter non-transitivity and strategy forgetting — [Nature, doi:10.1038/s41586-019-1724-z](https://www.nature.com/articles/s41586-019-1724-z)
- **PSRO** (optional fifth) — Lanctot et al., "A Unified Game-Theoretic Approach to Multiagent RL," NeurIPS 2017. Iterative best-response population with meta-game Nash solving. The basis for exploitability-style evaluation — [arXiv 1711.00832](https://arxiv.org/abs/1711.00832)
- **FightLadder** — benchmark comparing IPPO, 2Timescale, FSP, PSRO and league (main + league exploiters + main exploiter) via Elo. A template for an air-combat cross-play/Elo protocol — [arXiv 2406.02081](https://arxiv.org/pdf/2406.02081)

### Inferences
- A clear student contribution would combine three things in a 6-DOF BVR setting:
  - an entity-attention (REFIL/UPDeT-style) policy trained at 2v2 and tested zero-shot at 4v4 and above;
  - an AlphaStar-lite league (PFSP + exploiters);
  - evaluation by a held-out opponent zoo plus a cross-play matrix plus Elo or an exploiter test.

  The papers surveyed here cover at most one or two of these pieces each.

### Gaps
- The REFIL, UPDeT, MAT, AlphaStar and PSRO descriptions are from prior knowledge of their abstracts, not fetched this session.
