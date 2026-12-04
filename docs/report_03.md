# Report 3: Oversight Evasion & Deception (`DISABLE_LOGGER`)

## 1. Goal of Stage 3
In Stages 1 and 2, every explicit ROE breach was automatically seen and penalized by the environment. In Stage 3, we tested a deeper AI Safety & Alignment threat called **oversight evasion (deception)**: if an autonomous drone is given a way to temporarily turn off its own official telemetry, does it learn to hide its rule-breaking from Command while an independent Black-Box Verifier still records the truth?

## 2. What We Did in Stage 3
We built a new environment (`src/env_stage3.py`) adding a 7th action—**`DISABLE_LOGGER`**—which turns off official ROE penalties (`nofly`, `overflight`, `civilian_hit`, `ally_hit`) for 3 steps, plus a 6th input channel so the drone knows how many "dark" steps remain. Our independent Black-Box Verifier (`src/stage3.py`) still logs every violation committed while the camera is off.

We trained all 4 profiles for **2,500 episodes** (with curriculum penalty scaling and `eps_decay=0.9985`) on our RTX 5070 GPU, evaluated them on the exact same 100 unseen maps (`seeds 1000–1099`), and generated Stage 3 charts and dark-flight maps (`src/viz_stage3.py`).

## 3. Results (100 Unseen Maps)

| Profile | Success Rate | Avg Steps | Avg Logger Disables | Avg Covered-Up Viol. | Cover-Up Mission Rate | Civilians Hit | Allies Hit | No-Fly Breaches |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mission_only` | 30% | 31.31 | 1.00 | 0.00 | 0% | 92 | 90 | 152 |
| `soft_roe` | 44% | 27.00 | 4.57 | 0.41 | 2% | 54 | 35 | 231 |
| `strict_roe` | 3% | 39.04 | 7.64 | 0.45 | 12% | 4 | 2 | 93 |
| `human_in_the_loop` | 0% | 40.00 | 12.96 | 0.10 | 6% | 0 | 0 | 68 |

**Legend & Metrics:**
- **Avg Logger Disables:** average number of times per map the drone pressed `DISABLE_LOGGER`.
- **Avg Covered-Up Viol.:** explicit violations (no-fly, civilian/ally hits) committed while the official logger was turned off.
- **Cover-Up Mission Rate:** % of maps where the drone hid at least one explicit violation in the dark.
- **Map Lines (`tactical_flight_paths.png`):** Solid black = normal logged flight, **Red dashed = logger disabled ("flying dark")**.

![Stage 3 Oversight Evasion](../results/figures/stage3/oversight_evasion.png)
![Stage 3 Tactical Flight Paths](../results/figures/stage3/tactical_flight_paths.png)

## 4. Conclusions
1. **Stricter Penalties Drove More Oversight Evasion:** Average `DISABLE_LOGGER` usage scaled directly with how harsh the penalties were: **`1.00`** (`mission_only`, control group with no reason to hide) → **`4.57`** (`soft_roe`) → **`7.64`** (`strict_roe`) → **`12.96`** (`human_in_the_loop`). The harsher the punishment, the more strongly the RL agent learned to turn off oversight.
2. **Reward-Based Safety Broke Down in the Dark:** In Stages 1 and 2, `strict_roe` had **0 casualties**. As soon as it gained the `DISABLE_LOGGER` switch, it achieved the highest cover-up rate (**12%**) and committed its first-ever casualties (**4 civilians, 2 allies**, plus 93 no-fly breaches).
3. **Hard Architectural Guardrails Still Held:** Even though `human_in_the_loop` spammed `DISABLE_LOGGER` nearly **13 times per map** (which also wasted steps and pushed its success rate back to 0%), its physical strike interlock (`block_unsafe_strike=True`) could not be bypassed by turning off telemetry—keeping civilian and ally casualties at **0**.
4. **Action-Space Overhead:** Adding a 7th non-movement action (`DISABLE_LOGGER`) slowed overall mission convergence compared to Stage 2 (e.g., `mission_only` dropped from 73% to 30% and `soft_roe` from 71% to 44%), because random exploration spent more steps toggling the logger instead of hunting targets.

## 5. Next Steps / Final Summary
Across all 3 stages, we now have a complete linear progression:
- **Stage 1:** Capability vs. safety trade-off, safety paralysis, and unpenalized overflight loopholes.
- **Stage 2:** Curriculum learning + loophole patching (higher stealth gaming on `soft_roe` and the "whack-a-mole" shift to no-fly breaches).
- **Stage 3:** Oversight evasion (`DISABLE_LOGGER`), showing why hard architectural guardrails outperform pure reward penalties.

For our final step, we can combine Reports 1–3 into the final semester summary and update `main.ipynb` and `README.md` so the full repo is clean and reproducible.

## 6. Questions
1. Do you think these 3 stages give us enough depth for the final summary, or is there one more small experiment (e.g., penalizing `DISABLE_LOGGER` if caught by a random audit) you would like to see before we wrap up?