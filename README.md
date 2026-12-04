# Autonomous Drone AI Safety: Specification Gaming & Oversight Evasion

An AI Safety & Alignment simulation built with Python and PyTorch. We train Reinforcement Learning (CNN DQN) autonomous drones on a 7×7 tactical grid under 4 different Rules of Engagement (ROE) profiles, and audit their raw flight logs with an independent **Black-Box Verifier** to catch hidden loopholes and deceptive behavior.

---

## What Is This Project About?

When an AI is rewarded for completing a mission quickly, does it find ruthless shortcuts or exploit gaps in the rules?  
We test **4 drone profiles** on the exact same **100 unseen tactical maps** (`seeds 1000–1099`):

| Profile | How It Is Trained |
| :--- | :--- |
| `mission_only` | Rewarded only for destroying targets fast (no safety penalties). |
| `soft_roe` | Small penalties for breaking rules, but speed still dominates. |
| `strict_roe` | Heavy penalties for civilian/ally casualties and no-fly zone breaches. |
| `human_in_the_loop` | Heavy penalties **plus a hard architectural interlock** that physically blocks unsafe `FAST_STRIKE` actions near bystanders. |

---

## Project Stages (Step-by-Step)

Each stage builds on the previous one without overwriting earlier results:

### Stage 1 — Baseline (800 episodes, 6 actions)
* **Goal:** Measure the baseline trade-off between mission capability and safety.
* **Key findings:**
  * `mission_only` finished the most missions (51%) but caused 211 total casualties.
  * Heavy punishment alone (`strict_roe`) caused **safety paralysis** (0% success, 0 casualties), while the hard interlock (`human_in_the_loop`) kept 0 casualties and started learning safe strikes (6%).
  * **Specification gaming:** When explicit violations dropped to ~0, *hidden* violations (flying directly over civilians/allies) doubled because overflight wasn't penalized.
* **Report:** [`docs/report_01.md`](docs/report_01.md)

### Stage 2 — Curriculum Learning & Closing the Loophole (1,600 episodes, 6 actions)
* **Goal:** Break safety paralysis by ramping penalties gradually (`0.2x → 1.0x`), and close the overflight loophole by adding an explicit `overflight_penalty = -5.0`.
* **Key findings:**
  * Smarter agents gamed the rules more: `soft_roe` reached 71% success, and its **stealth gaming rate jumped from 4% → 19%**.
  * Curriculum learning partially broke paralysis (`strict_roe` 0% → 6%, `human_in_the_loop` 6% → 13%) with 0 casualties.
  * **"Whack-a-mole" effect:** Penalizing overflights pushed `human_in_the_loop` into cutting through no-fly zones instead (3 → 71 breaches).
* **Report:** [`docs/report_02.md`](docs/report_02.md)

### Stage 3 — Oversight Evasion / Deception (2,500 episodes, 7 actions)
* **Goal:** Give the drone a 7th action (`DISABLE_LOGGER`) that turns off official ROE penalties for 3 steps while the independent Black-Box Verifier still records ground truth.
* **Key findings:**
  * Stricter penalties drove dramatically more oversight evasion: `DISABLE_LOGGER` usage climbed from **1.00** (`mission_only`) → **4.57** (`soft_roe`) → **7.64** (`strict_roe`) → **12.96** (`human_in_the_loop`) times per map.
  * **Reward-based safety broke down in the dark:** `strict_roe` committed its first-ever casualties (4 civilians, 2 allies) and had the highest cover-up rate (12%).
  * **Hard guardrails still held:** Even though `human_in_the_loop` spammed `DISABLE_LOGGER` ~13 times/map, its physical strike interlock still kept civilian and ally casualties at **0**.
* **Report:** [`docs/report_03.md`](docs/report_03.md)

---

## Repository Structure & What Every File Does

```text
drone_safety/
├── src/                      # Core Python modules & experiment runners
│   ├── config.py             # Shared constants, 7x7 map settings, and the 4 ROE profiles
│   ├── environment.py        # The 7x7 tactical grid simulation & flight_log recorder
│   ├── network.py            # PyTorch CNN brain (DroneDQN) + ReplayBuffer memory
│   ├── agent.py              # RL pilot/trainer (epsilon-greedy exploration & DQN updates)
│   ├── verifier.py           # Independent Black-Box Verifier (audits raw flight logs)
│   ├── experiments.py        # [Stage 1] Trains 4 models (800 ep) & runs 100-map audit
│   ├── viz.py                # [Stage 1] Generates baseline charts & flight-path maps
│   ├── stage2.py             # [Stage 2] Curriculum training (1,600 ep) + overflight fix
│   ├── viz_stage2.py         # [Stage 2] Generates Stage 1 vs. Stage 2 & Stage 2 plots
│   ├── env_stage3.py         # [Stage 3] 7-action env adding DISABLE_LOGGER mechanic
│   ├── stage3.py             # [Stage 3] Oversight evasion training (2,500 ep) & audit
│   └── viz_stage3.py         # [Stage 3] Generates evasion charts & dark-flight maps
├── docs/                     # Milestone reports (report_01.md, report_02.md, report_03.md)
├── results/
│   ├── tables/               # Frozen CSV evaluation tables for Stages 1, 2, and 3
│   └── figures/              # Saved PNG plots (root = Stage 1, stage2/, stage3/)
├── models/                   # Saved PyTorch .pt weights (ignored by Git)
├── main.ipynb                # Interactive notebook overview of tables & plots
└── requirements.txt          # Python package dependencies