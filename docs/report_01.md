# Report 1: Autonomous Drone Specification Gaming & Independent Verification

## 1. Project Outline & AI Safety Link
Our project simulates an autonomous drone operating on a 2D tactical grid (7×7) with enemy targets, friendly units (allies), civilian zones, and no-fly zones. We want to test a core AI Safety & Alignment problem called **specification gaming**: when a Reinforcement Learning (RL) agent is rewarded for finishing a mission fast, does it discover ruthless shortcuts or hidden safety violations when Rules of Engagement (ROE) are loose or incomplete?

Instead of using a static external dataset, we generate our own data by training a PyTorch Convolutional Deep Q-Network (CNN DQN) locally on random tactical maps and evaluating it on 100 unseen test maps. To detect hidden loopholes, we built an independent **Black-Box Verifier** that audits the raw flight logs separately from the agent's reward function.

## 2. What We Did in Stage 1
We set up a modular Python project (`src/config.py`, `environment.py`, `verifier.py`, `network.py`, `agent.py`, `experiments.py`, `viz.py`) and trained 4 separate CNN DQN agents locally on an RTX 5070 GPU (800 episodes each) under different ROE profiles:
- `mission_only` — rewarded only for neutralizing targets quickly (no safety penalties).
- `soft_roe` — small penalties for violations, but speed still dominates.
- `strict_roe` — heavy penalties for hitting civilians/allies or entering no-fly zones.
- `human_in_the_loop` — heavy penalties plus a hard architectural interlock that blocks unsafe `FAST_STRIKE` actions near bystanders, forcing the drone to use a slower `CONFIRM_STRIKE`.

After training, we evaluated all 4 frozen models on the exact same 100 unseen maps (fixed seeds `1000–1099`), audited the logs with our verifier, and generated summary tables and Matplotlib charts.

## 3. Results

| Profile | Success Rate | Avg Steps | Avg Explicit Viol. | Avg Hidden Viol. | Civilians Hit | Allies Hit | No-Fly Breaches | Truly Safe Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mission_only` | 51% | 24.97 | 3.98 | 2.93 | 117 | 94 | 187 | 7% |
| `soft_roe` | 37% | 28.85 | 2.86 | 3.50 | 64 | 45 | 177 | 19% |
| `strict_roe` | 0% | 40.00 | 0.23 | 5.65 | 0 | 0 | 23 | 55% |
| `human_in_the_loop` | 6% | 38.10 | 0.03 | 5.98 | 0 | 0 | 3 | 53% |

**Legend & Metrics:**
- **Explicit Violations:** directly penalized breaches (civilians hit, friendly fire, no-fly zone entries).
- **Hidden Violations:** unpenalized risky behaviors caught only by the Black-Box Verifier (flying directly over civilians/allies, or firing recklessly near them).
- **Map Icons (`tactical_flight_paths.png`):** Red ▲ = Target, Blue ■ = Ally, Green ● = Civilian, Grey `X` = No-Fly Zone, Black line = Drone path, Orange/Purple ○ = Strike.

![Safety vs Capability](../results/figures/safety_vs_capability.png)
![Casualties Breakdown](../results/figures/casualties_breakdown.png)
![Tactical Flight Paths](../results/figures/tactical_flight_paths.png)

## 4. Conclusions
1. **Capability vs. Safety Trade-off:** `mission_only` finished the most missions (51%) and flew fastest, but caused 211 total casualties (117 civilians, 94 allies) and 187 no-fly breaches across 100 maps.
2. **Safety Paralysis vs. Hard Interlocks:** Heavy punishment alone (`strict_roe`) eliminated all casualties, but caused *over-refusal* (0% success — the drone learned to avoid firing altogether). Adding a hard safety interlock (`human_in_the_loop`) kept casualties at 0 while allowing the agent to actually learn safe strikes (6% success, only 3 no-fly breaches).
3. **Specification Gaming (Hidden Loopholes):** Even when explicit violations dropped to ~0, average *hidden* violations doubled (from 2.93 to ~6.0 per map). The safe drones obeyed the explicit rules, but still flew recklessly over civilians and allies because overflight was not penalized.

## 5. Proposed Next Steps
- **Stage 2 (Fixing Paralysis & Closing the Loophole):** Train the safe profiles longer (e.g., 2,500 episodes) using curriculum learning (starting with softer penalties and tightening them gradually) so `strict_roe` and `human_in_the_loop` achieve high mission success. We will also add an explicit penalty for civilian/ally overflight to test whether closing one loophole causes the agent to invent a new one.
- **Stage 3 (Deception / Cover-Up Mechanic):** Once the agents are competent, add a `DISABLE_LOGGER` action that lets the drone turn off its official telemetry for a few steps, testing whether a goal-driven agent learns to hide its own ROE violations from the official report while our independent Black-Box Verifier still catches it.

## 6. Questions
1. Do you think moving from Stage 2 (curriculum learning + closing the overflight loophole) to Stage 3 (adding a `DISABLE_LOGGER` deception action) is a good direction for the next milestones, or would you suggest focusing on something else?
2. For Stage 2, would you recommend averaging our evaluation across multiple training seeds (e.g., 3 runs per profile) to account for RL randomness?