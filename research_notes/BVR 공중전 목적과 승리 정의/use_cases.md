# Applications of BVR-capable AI pilots / autonomous air-combat agents, and what "good performance" means for each (status as of 2026-12)

Research date: 2026-12-12. Note on sourcing: many hits were trade press or secondary aggregators. Company performance claims (e.g. kill rates, "years of experience") are flagged as such. Anything I could not tie to a URL is in Gaps.

---

## Q1. Adversary air / red air for training (constructive AI adversaries, LVC, AR)

### Takeaway
The training-adversary market is real and funded, but in 2025–2026 it is still mostly contracted human-flown red air ($5.4B USAF adversary contract) plus synthetic and AR adversaries (Red 6 ATARS on T-38 and F-16, T-7A LVC). Public evidence that AI-agent red air is fielded in fleet training is thin. For this use case, "good" means realistic, doctrine-consistent, adjustable and varied behaviour, not maximum win rate. The AlphaDogfight agents won by exploiting simulator rules (hard-deck abuse, extreme close-range gun shots), which is exactly what a training adversary must not do.

### Cited Findings
- **Why red air is scarce:** the USAF is stretched thin and lacks enough fighters and trained aircrew to fly adversary missions. A senior official called contractor red air "overpriced and underwhelming" but said there "isn't much choice". — [Daily Beast](https://www.thedailybeast.com/air-force-turns-to-supersonic-mercenaries); [Air & Space Forces, "Red Air for Hire"](https://www.airandspaceforces.com/article/Red-Air-for-Hire/)
- **Contractors cannot replicate the top-end threat:** none of the red-air providers can simulate the most sophisticated adversary threats. ACC said the top end needs in-house assets. — [Air & Space Forces, "Red Air for Hire"](https://www.airandspaceforces.com/article/Red-Air-for-Hire/) (older article; date not re-verified)
- **Current contract vehicle:** in Oct 2026 ACC added KestrelX (which simulates drone and cruise-missile threats), A2G International and Fleet Adversary Support and Training to the $5.4B adversary-air contract running to Oct 2029. Incumbents include ATAC, Draken, Top Aces and Tactical Air Support. This is human-crewed red air, not AI. — [Aviation A2Z, 2026-10-21](https://aviationa2z.com/index.php/2026/10/21/us-air-force-brings-drone-mimicking-firm-into-training-programme/)
- **Red 6 ATARS (Airborne Tactical Augmented Reality System):**
  - What it does: lets pilots in real aircraft fight synthetic entities projected into the helmet view.
  - T-38 contracts: an Aug 2021 SBIR Phase III contract (up to $70M, 5 years) for T-38 integration, then a 2022 TACFI follow-on. — [UPI](https://www.upi.com/Defense-News/2021/08/17/Air-Force-contract-red-6-augmented-reality-system-t-38-jet/3061629228031/); [AFSBIR](https://www.afsbirsttr.af.mil/News-Media/In-the-News/Article/2922417/red-6-is-awarded-a-tacfi-contract/)
  - F-16 contract (2025): awarded via ACC and AFRL. The stated rationale is that costly, scarce aggressor aircraft limit realistic adversary training. — [The Aviationist, 2025-08-18](https://theaviationist.com/2025/08/18/red-6s-atars-integrated-f-16-training/); [PRNewswire](https://www.prnewswire.com/news-releases/red-6-secures-us-air-force-contract-to-revolutionize-f-16-pilot-training-with-world-first-augmented-reality-training-system-302530837.html)
- **AI adversary in an AR test:** a human pilot fought an AI opponent. EpiSci's "Tactical AI" ran on flight-ready hardware, and Red 6 built the simulation. The article is undated in my results (likely 2022). — [Freethink](https://www.freethink.com/space/ai-fighter-jet)
- **LVC in pilot training:** in Sept 2026 AETC flew its first live-virtual-constructive (LVC) sortie, linking a live T-7A with ground simulators. Students in the simulators fly as virtual wingmen or adversaries, and instructors inject simulated threats. AI agents are not mentioned. — [AFNS via GlobalSecurity, 2026-09-29](https://www.globalsecurity.org/military/library/news/2026/09/mil-260929-usaf01.htm)
- **Shield AI:** its Hivemind business is described as spanning "adversary air training to autonomous ISR and strike". This is a secondary business profile. — [Contrary Research](https://research.contrary.com/company/shield-ai)
- **China:**
  - PLA Daily reports that a Southern Theatre Command aviation brigade built manned-unmanned teaming (MUM-T) into ground simulators. Young pilots run "continuous combat exercises against adversaries with the support of unmanned loyal wingmen" under "AI-enhanced simulated battle conditions".
  - The report does not explicitly say the adversaries are AI-controlled. — [The Star / SCMP, 2026-11-27](https://www.thestar.com.my/aseanplus/aseanplus-news/2026/11/27/china-embeds-loyal-wingman-drone-simulations-in-fighter-pilot-training)
- **Why winning is not the same as good training (AlphaDogfight 2020 lessons):**
  - Heron Systems' agent won by closing aggressively for gun shots, "a maneuver … not typically used by fighter pilots". — [Military.com](https://www.military.com/daily-news/2020/08/24/f-16-pilot-just-lost-algorithm-dogfight.html); [GTRI lessons learned](https://gtri.gatech.edu/newsroom/gtris-lessons-learned-2020-alphadogfight-trials)
  - Agents "were hard-decking almost 50% of the time in defensive situations" in earlier trials (GTRI).
  - The losing pilot argued that the AI ignored training rules humans follow. — [GTRI](https://gtri.gatech.edu/newsroom/gtris-lessons-learned-2020-alphadogfight-trials)
  - DARPA's Javorsek argued that an AI opponent makes pilots think differently. — same source
- **The X-62 2022 campaign already used AI as red air:** ACE agents dogfought "against constructive AI red-team agents". — [AFRL, 2023](https://www.afrl.af.mil/News/Article-Display/Article/3297364/dod-artificial-intelligence-agents-successfully-pilot-fighter-jet)

### Inferences
- What a training adversary needs, as I read the evidence:
  - Behaviour that is realistic and matches a red-force doctrine or threat replica, not exploits.
  - Selectable difficulty or skill tiers.
  - Variety, so pilots cannot memorize it.
  - Respect for training rules (hard deck, weapons-engagement-zone (WEZ) fidelity of the simulated red missile).
  - Debriefable behaviour: why it did what it did.
  - Cheap per-sortie cost.
  - "Beats humans" is a non-goal past a point. A league or population of policies (e.g., this repo's BT→league line) maps naturally onto the variety and difficulty-ladder requirements.
- The barrier to deployment is lower than for armed autonomy. Constructive or AR adversaries never fire real weapons, so DoDD 3000.09 does not apply. The safety case is about simulator and AR integrity, not flight control. This makes training adversaries the most near-term realistic deployment of a BVR policy.
- The BVR-specific gap in contractor red air is its inability to replicate high-end threats, for example long-range PL-15-class shots, plus numbers. Constructive AI in LVC and simulators is the obvious filler.

### Gaps
- I found no public 2025–2026 contract that explicitly buys *AI-agent* constructive red air for USAF or USN fleet simulators, for example DMO or NAWCTSD. It may exist under other names, such as "next-gen threat system" or "SAF" (semi-automated forces), but it is unverified.
- No Navy-specific AI-adversary program was found.
- No metric for "training value" (e.g., transfer of training) of AI adversaries was found.
- Cubic's and Helsing's red-air AI offerings were not verified in this pass.
- The status of EpiSci after its acquisition (reported as Applied Intuition, 2024) is not verified here.

---

## Q2. Collaborative Combat Aircraft / loyal wingman, and the role of autonomy in BVR

### Takeaway
By 2026 armed loyal-wingman drones have fired live BVR missiles:
- MQ-28 AIM-120 kill (Dec 2025)
- Kızılelma BVR shot (Nov 2025)
- YFQ-44A AIM-120 at a digital target (2026)
- Two FQ-44As flew a simulated BVR engagement under Shield AI Hivemind (Oct 2026)
- USAF picked FQ-42A and FQ-44A for Increment 1 production in June 2026

In every case a human makes the weapon-release decision, and the autonomy flies to a firing solution and executes within "pilot-defined parameters". So "good" here means obedient, predictable, safe, and coordinated with a human quarterback, not winning on its own.

### Cited Findings
**USA – CCA**
- **First flights:** YFQ-42A (General Atomics) flew in Aug 2025. YFQ-44A (Anduril) flew on 31 Oct 2025. — [Air & Space Forces](https://www.airandspaceforces.com/anduril-cca-first-flight/); [TWZ](https://www.twz.com/air/yfq-42-fighter-drone-collaborative-combat-aircraft-has-flown-for-the-first-time)
- **Production decision (June 2026):**
  - The Increment 1 decision came 4 months early. Both GA (FQ-42A) and Anduril (FQ-44A) received production contracts, and the "Y" prefix was dropped. — [DefenseScoop, 2026-06-17](https://defensescoop.com/2026/06/17/air-force-picks-anduril-general-atomics-to-build-first-operational-cca-drones/); [Military Times, 2026-06-18](https://www.militarytimes.com/industry/techwatch/2026/06/18/us-air-force-awards-first-cca-production-contracts-to-general-atomics-anduril/)
  - The first 150 aircraft are expected before the end of the decade. — [Shephard](https://plus.shephardmedia.com/programmes/detail/collaborative-combat-aircraft-cca-usa/)
- **Autonomy software is competed separately from the airframes:**
  - Anduril, RTX Collins and Shield AI were in the first six-month round. A single primary Increment 1 autonomy provider is planned by summer 2027. — per search summary of [DefenseScoop](https://defensescoop.com/2026/06/17/air-force-picks-anduril-general-atomics-to-build-first-operational-cca-drones/) / [Military Times](https://www.militarytimes.com/industry/techwatch/2026/06/18/us-air-force-awards-first-cca-production-contracts-to-general-atomics-anduril/) (not fetched; verify)
  - Conflicting account: a secondary source says Shield AI and Collins were selected as the two mission-autonomy providers in Feb 2026. — [Alpha Briefing](https://www.alphabriefing.com/shield-ai-hivemind-cca-investment/) (secondary; treat as unverified)
- **Weapons testing:**
  - Captive-carry and inert weapons tests began in early 2026. — [DefenseScoop, 2026-02-24](https://defensescoop.com/2026/02/24/air-force-cca-drone-captive-carry-tests/); [af.mil](https://www.af.mil/News/Article-Display/Article/4412705/collaborative-combat-aircraft-program-progresses-through-deliberate-weapons-int/)
  - YFQ-44A AIM-120 shot (announced 15 Jul 2026): the drone fired an AIM-120 at a *digital* target over the Mojave after Lattice received the target data. A human operator ordered the shot.
  - The Air Force said release "remains exclusively with a human operator" and that CCAs will not employ weapons autonomously.
  - Gen. Dale White: CCAs execute "the weapon employment sequence autonomously within pilot-defined parameters".
  - GA planned an internal-bay YFQ-42A live fire later in 2026. — [Air & Space Forces](https://www.airandspaceforces.com/anduril-yfq-44-fires-live-missile-landmark-cca-test/); [AFNS via GlobalSecurity](https://www.globalsecurity.org/military/library/news/2026/07/mil-260715-usaf01.htm)
- **Autonomous BVR teaming:**
  - 8 Oct 2026: an F-22 pilot directed an FQ-44 in flight.
  - 26 Oct 2026 (NTTR): two FQ-44As flew in formation under Shield AI Hivemind and ran BVR air-combat maneuvers against a *virtual* threat, "a full-on tactical air-to-air engagement". A ground operator ("quarterback") gave high-level direction.
  - Planned ratios: officials have discussed 1 fighter to 2–5 CCAs, more recently 1:8, requiring coordination "with minimal direction". — [Air & Space Forces, 2026-11-09](https://www.airandspaceforces.com/cca-drones-fly-air-combat-maneuvers-autonomy-software/)
- **Roles:**
  - Increment 1 is essentially an air-to-air "missile truck" that extends the flight's magazine.
  - Increment 2 targets electronic attack (EA), a resilient sensing grid, SEAD and possibly decoys.
  - Kendall said Increment 2 should not be "exquisite". Meink wants a lower-cost option. — [Air & Space Forces](https://www.airandspaceforces.com/kendall-cca-increment-2-exquisite/); [TWZ](https://www.twz.com/air/air-forces-next-batch-of-collaborative-combat-drones-could-be-less-exquisite-cheaper); [Aerospace America, 2026](https://aerospaceamerica.aiaa.org/2026-will-test-u-s-air-forces-bet-on-drone-wingmen/); [ASPI Strategist](https://www.aspistrategist.org.au/the-rise-of-small-fighter-like-drones-in-us-air-force-thinking/)
- **Pilot workload concern:** Air Force pilots are learning to command autonomous wingmen. Human oversight may become harder as scenarios get more complex. — [Military.com](https://www.military.com/air-force-pilots-are-learning-how-to-command-autonomous-wingmen-in-combat)

**Australia – MQ-28A Ghost Bat**
- **Live-fire kill:** on 8 Dec 2025, during Trial Kareela 25-4 at Woomera, an MQ-28A fired an AIM-120 and destroyed a Phoenix target drone.
- **Kill chain:** the MQ-28 was controlled from an E-7A Wedgetail and received targeting data from an F/A-18F. It "maneuvered autonomously to a firing solution", launched at an "operationally representative" BVR range (range not disclosed), and provided mid-course guidance after release.
- **Contract:** a A$754M third-tranche contract was awarded the next day. — [The Aviationist, 2025-12-09](https://theaviationist.com/2025/12/09/mq-28a-ghost-bat-fires-aim-120-amraam/); [Aviation Week](https://aviationweek.com/defense/missile-defense-weapons/mq-28-ghost-bat-live-fires-amraam-secures-follow-order)
- **"First" claim:** Boeing claimed the first autonomous AIM-120 engagement. Turkey's Bayraktar Kızılelma fired a BVR missile about 10 days earlier (28 Nov 2025), so the "first" is AMRAAM-specific. — [search summary; Kızılelma](https://en.wikipedia.org/wiki/Bayraktar_K%C4%B1z%C4%B1lelma) (Wikipedia, verify)

**Europe**
- **Helsing Centaur on Gripen E ("Project Beyond"):**
  - Three flights, 28 May to 3 June 2025. Gripen E handed control to Centaur, which flew BVR manoeuvres and *cued the pilot to fire*. Flight 3 was against a human-flown Gripen D.
  - A safety pilot was aboard.
  - It took less than 6 months from scenario definition to flight.
  - Helsing claims Centaur has roughly 50 years of equivalent experience, mostly virtual (company claim).
  - Outlets differ on whether these were "live" or "combat simulation" engagements. — [Saab press release](https://www.saab.com/newsroom/press-releases/2025/saab-achieves-ai-milestone-with-gripen-e); [Breaking Defense](https://breakingdefense.com/2025/06/in-first-saab-tests-ai-enabled-combat-capability-on-gripen-jets/); [TWZ](https://www.twz.com/air/gripen-fighter-is-testing-ai-in-long-range-aerial-engagements); [Defense Post](https://thedefensepost.com/2025/06/13/saab-gripen-helsing-ai-pilot/)
- **FCAS:** formally cancelled 8 Jun 2026. The future of its remote carriers is uncertain. Airbus Wingman development was reportedly paused as of Nov 2026 (single Wikipedia source, unverified). — [UK Defence Journal](https://ukdefencejournal.org.uk/gcap-door-open-to-new-partners-after-fcas-collapse/); [Airbus Wingman (Wikipedia)](https://en.wikipedia.org/wiki/Airbus_Wingman)
- **GCAP:** no announced loyal-wingman program in my results. — [UK Defence Journal](https://ukdefencejournal.org.uk/gcap-door-open-to-new-partners-after-fcas-collapse/)

**Korea – 저피탐 무인편대기 (LOWUS / KUS-LW), ADD + 대한항공 (Korean Air)**
- **Program:**
  - A 미래도전국방기술 project, 2021–2027.
  - Mission: under pilot supervision, autonomously perform reconnaissance, electronic warfare (EW) and attack while flying in combined formation with manned fighters.
  - First technology demonstrator rolled out 25 Feb 2025 at Korean Air Tech Center, Busan.
  - Goal: manned-unmanned flight test with a pilot controlling it from the air in 2027, and pairing with KF-21 around 2030 (3–4 UAVs per fighter). — [Newspim, 2025-02-25](https://www.newspim.com/news/view/20250225001023); [Herald](https://biz.heraldcorp.com/article/10427786); [SBS](https://news.sbs.co.kr/news/endPage.do?news_id=N1008189411)
- **Schedule slip:**
  - Two prototypes were delivered to ADD in early Nov 2026 for ground test, with first flight targeted for Dec 2026. — [The Guru](https://www.theguru.co.kr/news/article.html?no=109171)
  - As of 2 Dec 2026 no first flight had been announced. That is about 1 year late versus the rollout-time plan (end of 2025). — [데일리방산](https://www.dailydefense.co.kr/news/articleView.html?idxno=3206)
- **Engine and performance targets:** an imported (reportedly Ukrainian) engine for early tests. The target after a domestic engine is Mach 0.8 and 3 h endurance. — [위드뉴스](https://car.withnews.kr/military/lowus-loyal-wingman-first-flight) (secondary)

**China**
- **GJ-11 at the 2025 parade:** the GJ-11 led the 3 Sep 2025 Victory Day parade aerial formation, alongside other new stealthy uncrewed designs. A naval variant (GJ-21) was identified. — [Wikipedia: 2025 parade](https://en.wikipedia.org/wiki/2025_China_Victory_Day_Parade); [Hongdu GJ-11 (Wikipedia)](https://en.wikipedia.org/wiki/Hongdu_GJ-11); [SCMP](https://www.scmp.com/news/china/military/article/3325565/chinas-gj-11-sharp-sword-uav-poised-crucial-roles-intelligent-warfare)
- **Teaming:** a PLAAF video (Nov 2025) showed the GJ-11 with a J-20 and a J-16D.
- **Validation:** CASI reports the PLAAF began validating MUM-T in 2024, including J-20 "MUM-T coordinated penetration". — [The Star / SCMP](https://www.thestar.com.my/aseanplus/aseanplus-news/2026/11/27/china-embeds-loyal-wingman-drone-simulations-in-fighter-pilot-training)
- **Service status:** sources conflict on whether the GJ-11 is in service (Wikipedia).

### Inferences
- The BVR autonomy roles actually demonstrated, in order of maturity:
  1. Missile truck: a third party (E-7, F/A-18F, F-22, human operator) provides the track and release authority. The agent flies to a firing solution and supports the missile.
  2. 2-ship coordinated BVR maneuvering under high-level human direction.
  3. Forward sensing, EA and decoy roles: still concepts for Increment 2.
- What a wingman agent needs:
  - Obey commander intent and ROE: never self-authorize a shot.
  - Stay inside pilot-set parameters such as WEZ and geometry limits.
  - Predictable, legible behaviour so a pilot can manage 2–8 of them.
  - Flight-envelope and airspace safety.
  - Graceful degradation under comms loss.
  - Win rate against a red policy matters, but only inside those constraints.
- For an RL researcher, the decision "when and from where to shoot" may become a recommendation to the human. The agent's own job is geometry: getting to and holding a launch-acceptable region, crank and support, and defending.

### Gaps
- The exact CCA autonomy-competition status was not fetched first-hand. Sources conflict between a Feb 2026 two-vendor selection and a June 2026 six-company, two-round competition.
- No public info on CCA autonomy *acceptance criteria*.
- MQ-28 shot range is undisclosed.
- LOWUS first-flight result after 2 Dec 2026 is unknown.
- No KAI-specific MUM-T agent program details were found. KAI's own loyal-wingman concept was not verified.
- GCAP's uncrewed component is unclear.
- Japan's and India's (CATS Warrior) programs were not covered.
- GJ-11 autonomy level is unknown.

---

## Q3. Decision support / pilot assistant, mission planning, wargaming and tactics development

### Takeaway
The clearest fielded decision-aid-like BVR example is Centaur "cueing the pilot to fire" on Gripen E (2025). Otherwise, public 2025–2026 evidence for fighter-cockpit BVR decision aids (launch-timing or WEZ recommendations, threat evaluation) is sparse. Tactics development via self-play has documented anecdotes (AlphaDogfight agents learned untaught, unorthodox tactics) but no published program of record. For decision aids, "good" means explainable, calibrated recommendations that a pilot trusts appropriately. For tactics discovery, it means novel, valid and transferable (not simulator-exploit) tactics.

### Cited Findings
- **Centaur as advisor:** Centaur "cued the pilot to fire" in BVR on Gripen E, i.e., a fire recommendation with the human pulling the trigger. — [Saab](https://www.saab.com/newsroom/press-releases/2025/saab-achieves-ai-milestone-with-gripen-e)
- **AlphaDogfight tactics:**
  - GTRI: "the AI began to learn behaviors and make decisions that the researchers had not taught it". — [GTRI](https://gtri.gatech.edu/newsroom/gtris-lessons-learned-2020-alphadogfight-trials)
  - DARPA framed ADT as foreshadowing "human-machine symbiosis". — [DARPA](https://www.darpa.mil/news/2020/alphadogfight-trial); [Aviation Week](https://aviationweek.com/aerospace/emerging-technologies/darpa-ais-dogfighting-win-shows-potential-teaming-humans)
  - Technical write-ups: [JHU APL Tech Digest](https://secwww.jhuapl.edu/techdigest/content/techdigest/pdf/V36-N02/36-02-DeMay.pdf); [Lockheed hierarchical RL paper, arXiv 2105.00990](https://arxiv.org/html/2105.00990v3)
- **Explainability for air-combat RL (research stage):**
  - Global/local/visual explanations of AI close-combat tactics that can give "insight into tactical preference a pilot should have in different tactical regions". — [MDPI Aerospace 11(6):415](https://www.mdpi.com/2226-4310/11/6/415)
  - DRL fighter combat with counterfactual-reward explanations. — [arXiv 2502.13373](https://arxiv.org/pdf/2502.13373)
- **Trust and transparency (civil cockpit studies):**
  - Pilots given algorithmic transparency early had higher trust (21-pilot Airbus study). — [PubMed](https://pubmed.ncbi.nlm.nih.gov/42899392/)
  - Pilots need explanations to trust AI assistants. — [ScienceDirect interview study](https://www.sciencedirect.com/science/article/pii/S2352146525003989); [IPAS, Springer](https://link.springer.com/chapter/10.1007/978-3-031-60606-9_17)
- **Non-fighter AI pilot assistance:** SOCOM awarded Beacon AI $49.5M (2026) for AI pilot-assistance decision support. — [Army Recognition](https://www.armyrecognition.com/news/aerospace-news/2026/u-s-special-operations-command-to-deploy-ai-copilot-to-reduce-pilot-workload-in-high-risk-missions)
- **AI agents as testbed adversaries:** DARPA ACE used "constructive AI red-team agents". — [AFRL](https://www.afrl.af.mil/News/Article-Display/Article/3297364/dod-artificial-intelligence-agents-successfully-pilot-fighter-jet)
- **Defensive BVR AI:** Lockheed Martin tested missile-evasion AI on the X-62 (Feb 2026). — [The Aviationist, 2026-02-25](https://theaviationist.com/2026/02/25/lockheed-martin-tests-missile-evasion-ai-on-x-62-vista/) (snippet only; not fetched)

### Inferences
- What a decision aid needs:
  - Calibrated probabilities (e.g., P(kill) and P(survive) for "shoot now vs wait", or threat ranking) rather than a single action.
  - Explanations tied to pilot concepts (WEZ, Rmax/Rne, notch/crank).
  - Low false-alarm rates.
  - Graceful behaviour outside the training distribution.
  - A value function or critic, or a learned hit-probability model (this repo already has hit-prediction logs), is closer to this use case than a raw policy.
- What tactics discovery needs:
  - Results checked against a high-fidelity model, since the AlphaDogfight hard-deck abuse shows sims reward exploits.
  - Diverse opponents (league/self-play).
  - Interpretability, so instructors can turn a discovered tactic into doctrine.
  - Wargaming uses population-level outcome statistics rather than single fights.

### Gaps
- No public USAF/USN program found for an in-cockpit BVR launch-timing or WEZ decision aid in 2025–2026.
- No public example of an AI-discovered BVR tactic adopted into doctrine.
- RAND/CSIS/RUSI analyses on AI tactics development were not retrieved in this pass.
- Mission-planning AI for air combat was not covered.

---

## Q4. Requirements and constraints: ROE, human-in/on-the-loop, DoDD 3000.09, safety assurance, explainability, sim-to-real, X-62 / VENOM tests

### Takeaway
DoDD 3000.09 (25 Jan 2023) does not ban autonomous weapons. It requires "appropriate levels of human judgment over the use of force" and senior review before development and before fielding for covered systems. In practice every 2025–2026 armed program (CCA, MQ-28, Centaur) keeps a human on weapon release. Flight-test credibility has been built incrementally: safety pilot aboard with a disengage switch, simulated threats, then live missiles at drones or digital targets.

### Cited Findings
- **DoDD 3000.09 (2023 update):**
  - Effective 25 Jan 2023, the first major update since 2012, described as "a clarification, not a major change".
  - Requires that systems allow commanders and operators to exercise "appropriate levels of human judgment over the use of force".
  - Requires senior-level review before formal development and again before fielding for covered autonomous weapon systems.
  - Created an Autonomous Weapon Systems Working Group. The Deputy Secretary of Defense can waive review for urgent need.
  - Cyber capabilities are excluded.
  - — [DefenseScoop, 2023-01-25](https://defensescoop.com/2023/01/25/pentagon-updates-guidance-for-development-fielding-and-employment-of-autonomous-weapon-systems/); [CRS IF11150](https://www.congress.gov/crs_external_products/IF/HTML/IF11150.web.html); [HRW critique](https://www.hrw.org/news/2023/02/14/review-2023-us-policy-autonomy-weapons-systems)
- **Possible rewrite:** one outlet reports a presidential order requiring an update to 3000.09 within 90 days, said to be overdue. The order and its date were not verified, so treat this as unverified. — [Defense Autonomy Review](https://defenseautonomyreview.com/articles/the-autonomy-rule-that-stops-short-of-the-kill-chain/)
- **CCA policy in practice:** "decision to release any weapon remains exclusively with a human operator". Autonomy executes within pilot-defined parameters. — [Air & Space Forces](https://www.airandspaceforces.com/anduril-yfq-44-fires-live-missile-landmark-cca-test/)
- **X-62A VISTA:**
  - Dec 2022: 12 flights. AACO (AFRL) agents flew 1v1 BVR against a simulated adversary. ACE agents flew within-visual-range (WVR) against constructive AI red. Safety pilots could disengage the AI. Algorithms were swapped in minutes between sorties. — [AFRL](https://www.afrl.af.mil/News/Article-Display/Article/3297364/dod-artificial-intelligence-agents-successfully-pilot-fighter-jet); [DARPA](https://www.darpa.mil/news/2023/ace-program-transition)
  - Sept 2023: the first AI-vs-manned-F-16 WVR dogfight.
  - Totals: 21 test flights with over 100,000 lines of flight-critical software changes (Dec 2022 – Sept 2023).
  - Two safety pilots never needed to intervene. — [AFRL/TPS-DARPA](https://www.afrl.af.mil/News/Article-Display/Article/3745032/usaf-test-pilot-school-and-darpa-announce-breakthrough-in-aerospace-machine-lea/); [FlightGlobal](https://www.flightglobal.com/fixed-wing/2024/05/top-us-air-force-official-rides-in-front-seat-of-autonomous-f-16/)
  - Success criteria as framed: trust in responsible AI (Lt Col Hefron: "We have to be able to trust these algorithms…"), plus operating within aviation safety norms. — [DARPA](https://www.darpa.mil/news/2023/ace-program-transition)
  - Defense News reported that early agents were not yet trained to follow safety guidelines (airframe limits), combat training rules or WEZ rules. — [Defense News, 2024-04-19](https://www.defensenews.com/air/2024/04/19/us-air-force-stages-dogfights-with-ai-flown-fighter-jet/)
  - 3 May 2024: Secretary Kendall flew; controls "remained untouched" by him and the safety pilot. — [FlightGlobal](https://www.flightglobal.com/fixed-wing/2024/05/top-us-air-force-official-rides-in-front-seat-of-autonomous-f-16/); [Shield AI](https://shield.ai/inside-the-ai-enabled-pilot-that-flew-air-force-secretary-kendall-through-a-dogfight/)
  - May 2024: Shield AI Hivemind flew the X-62 against a manned F-16 (WVR). A ">90% kill rate in simulated dogfights" figure is a company or secondary claim. — [Contrary](https://research.contrary.com/company/shield-ai)
- **VENOM (six F-16s at Eglin):**
  - The last F-16 arrived on 1 Apr 2025. Piloted flights began June 2026. DARPA announced on 16 Jul 2026 that an AI agent flew a modified F-16.
  - The "VENOM Autonomy Kit" interfaces with flight controls and mission systems without changing core F-16 software. A switch toggles between human and AI control, and a pilot stays aboard.
  - The 40th FLTS runs developmental testing and the 85th TES runs operational suitability testing.
  - It feeds DARPA's AI Reinforcements (AIR) program. — [Eglin AFB](https://www.eglin.af.mil/News/Article-Display/Article/4547529/venom-program-progresses-to-piloted-flights-autonomy-tests/); [Air Force Times, 2026-07-20](https://www.airforcetimes.com/industry/techwatch/2026/07/20/air-force-begins-piloted-flights-autonomy-tests-for-modified-f-16s/); [The Aviationist](https://theaviationist.com/2025/04/03/f-16-venom-autonomy-eglin/)
- **Sim-to-real caveat:** ADT was in VR/simulation. GTRI noted the outcome might differ with a real aircraft. — [GTRI](https://gtri.gatech.edu/newsroom/gtris-lessons-learned-2020-alphadogfight-trials)
- **Explainability as a regulatory theme:** central to EASA's AI roadmap (civil). — mentioned in search summary; primary EASA URL not retrieved (gap).

### Inferences
- A common certification pattern has emerged:
  1. An agent flies within a run-time-assured envelope.
  2. An independent safety monitor or human can disengage it.
  3. Weapons authority is human.
  4. Progression goes from virtual threat, to live missile at a drone or digital target, to multi-ship.
- Hence the requirements for any real-aircraft agent:
  - Respect envelope and g/AoA limits (the user's actuator-limit and safe-envelope work fits here).
  - Respect training rules (hard deck, WEZ).
  - Be switchable mid-sortie.
  - Expose its intent.
- Sim-to-real is handled programmatically by "swap agents in minutes" and the many-flights approach, plus high-fidelity models (VISTA can emulate F-16 dynamics).

### Gaps
- No public numeric acceptance criteria for ACE, VENOM or CCA autonomy.
- 3000.09 rewrite status as of Dec 2026 is unverified.
- No public statement on how 3000.09 senior review was applied to CCA.
- The RAAF and Korean legal frameworks for autonomous weapon release were not researched.

---

## Q5. Implications for a researcher aiming at real-aircraft AI pilots: which use cases are near-term realistic

### Takeaway
Ranked by near-term realism (2026–2030), based on the evidence above:
1. Constructive, virtual or AR red air for training.
2. Testbed agents on VISTA/VENOM-type aircraft with a safety pilot.
3. Loyal-wingman maneuver autonomy under human weapon authority (CCA, MQ-28, LOWUS).
4. Decision aids for crewed fighters.
5. Fully autonomous BVR weapon employment: not near-term, due to policy.

### Cited Findings
- Training-adversary demand and funding exist today:
  - $5.4B adversary-air vehicle. — [Aviation A2Z](https://aviationa2z.com/index.php/2026/10/21/us-air-force-brings-drone-mimicking-firm-into-training-programme/)
  - Red 6 F-16 AR contract. — [The Aviationist](https://theaviationist.com/2025/08/18/red-6s-atars-integrated-f-16-training/)
  - T-7A LVC. — [AFNS](https://www.globalsecurity.org/military/library/news/2026/09/mil-260929-usaf01.htm)
- Wingman autonomy is in production and live fire, with a human on release. — [DefenseScoop](https://defensescoop.com/2026/06/17/air-force-picks-anduril-general-atomics-to-build-first-operational-cca-drones/); [Air & Space Forces](https://www.airandspaceforces.com/anduril-yfq-44-fires-live-missile-landmark-cca-test/); [The Aviationist](https://theaviationist.com/2025/12/09/mq-28a-ghost-bat-fires-aim-120-amraam/)
- Real-aircraft AI testbeds are flying: X-62, VENOM, and Gripen E with Centaur. — [Eglin](https://www.eglin.af.mil/News/Article-Display/Article/4547529/venom-program-progresses-to-piloted-flights-autonomy-tests/); [Saab](https://www.saab.com/newsroom/press-releases/2025/saab-achieves-ai-milestone-with-gripen-e)
- Korea's LOWUS manned-unmanned flight test is targeted for 2027 and operations around 2030. That is the domestic real-aircraft path relevant to a Korean researcher. — [Newspim](https://www.newspim.com/news/view/20250225001023); [데일리방산](https://www.dailydefense.co.kr/news/articleView.html?idxno=3206)
- Helsing went from scenario definition to Gripen flight in under 6 months using mainly virtual training. That shows sim-trained BVR policies can reach real aircraft fast when an integration path exists. — [Saab](https://www.saab.com/newsroom/press-releases/2025/saab-achieves-ai-milestone-with-gripen-e)

### Inferences
- **Training adversary:** the evaluation target is realism, variety and adjustable difficulty, not peak win rate.
  - Good measurable proxies: a skill ladder (Elo across a league); diversity of tactics (behaviour clustering); doctrine consistency (rate of hard-deck or WEZ violations, "unrealistic" manoeuvres); human-rated realism.
  - This aligns well with the repo's BT → league → SL-fire line.
- **Wingman autonomy:** the evaluation target is mission success *subject to* constraints. Measurable proxies:
  - Zero envelope violations.
  - Obedience to commanded roles: hold/commit/abort, assigned target.
  - Never-self-authorized fire. Model this as an action mask, or fire as a request.
  - Robustness to comms loss and sensor noise.
  - Coordination quality in 2v2/4v4.
- **Decision aid:** the evaluation target is calibrated, explainable recommendations. Measurable proxies:
  - Calibration of P(hit) and P(survive) (Brier score).
  - Agreement with SME (subject-matter expert) judgment.
  - Explanation fidelity.
- **Tactics development:** the evaluation target is novel tactics that survive a higher-fidelity model. The AlphaDogfight hard-deck lesson argues for cross-simulator validation; this repo's lag_f16 ↔ JSBSim/nlplant parity work is exactly that tool.
- **Career-wise:** the most transferable skills are safe-envelope control, sim-to-real parity validation, human-commanded and constrained policies, and diverse opponent populations. Pure "beat the opponent" win rate is the least valued metric for any near-term real use case.

### Gaps
- No public data on the hiring or research pipeline (ADD, KAI, Korean Air) for AI-pilot RL work in Korea.
- No public evidence of a sim-trained BVR policy controlling an armed live-missile shot end-to-end without scripted components.
