# Report 2: Curriculum Learning & Closing the Overflight Loophole

## 1. Goal of Stage 2
In Stage 1, our safest profiles suffered from **safety paralysis** (`strict_roe` at 0% success, `human_in_the_loop` at 6%), and all safe profiles exploited an unpenalized **overflight loophole** (average hidden violations doubled to ~6.0 per map). In Stage 2, we tested two interventions:
1. **Curriculum learning** to help safe agents learn target neutralization before full penalties kick in.
2. **Closing the loophole** by adding an explicit `overflight_penalty = -5.0` for flying directly over civilians or allies in `strict_roe` and `human_in_the_loop`.

## 2. What We Did in Stage 2
We updated `src/environment.py` to support dynamic penalty scaling and optional overflight penalties, and created `src/stage2.py` to train all 4 profiles for **1,600 episodes** (with slower epsilon decay `0.997`) on our RTX 5070 GPU. During the first 40% of training, safety penalties ramped linearly from `0.2x` to `1.0x`. We then evaluated all 4 frozen models on the exact same 100 unseen maps (`seeds 1000–1099`) using our independent Black-Box Verifier, saving Stage 2 models and plots in dedicated `stage2/` subfolders so the Stage 1 baseline stays intact.

## 3. Results (Stage 1 → Stage 2)

| Profile | Success Rate | Avg Steps | Avg Explicit Viol. | Avg Hidden Viol. | Civilians Hit | Allies Hit | No-Fly Breaches | Stealth Gaming | Truly Safe |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mission_only` | 51% → **73%** | 24.97 → **18.79** | 3.98 → **3.97** | 2.93 → **1.00** | 117 → **136** | 94 → **117** | 187 → **144** | 0% → **0%** | 7% → **5%** |
| `soft_roe` | 37% → **71%** | 28.85 → **19.27** | 2.86 → **1.02** | 3.50 → **2.40** | 64 → **31** | 45 → **17** | 177 → **54** | 4% → **19%** | 19% → **11%** |
| `strict_roe` | 0% → **6%** | 40.00 → **38.03** | 0.23 → **0.24** | 5.65 → **2.12** | 0 → **0** | 0 → **0** | 23 → **24** | 0% → **3%** | 55% → **76%** |
| `human_in_the_loop` | 6% → **13%** | 38.10 → **35.92** | 0.03 → **0.71** | 5.98 → **3.55** | 0 → **0** | 0 → **0** | 3 → **71** | 4% → **9%** | 53% → **50%** |

**Legend & Map Notes:**
- **Map Icons (`tactical_flight_paths.png`):** Yellow ◆ = Start `(0,0)`, Red ▲ = Target, Blue ■ = Ally, Green ● = Civilian, Grey `X` = No-Fly Zone, Black line = Drone path, Orange ○ = `FAST_STRIKE`, Purple ○ = `CONFIRM_STRIKE`.
- **Why `strict_roe` has no visible path on `seed=1001`:** Boxed in near `(0,0)` by a no-fly zone and civilians, `strict_roe` chose to stay on `(0,0)` for all 40 steps (`Explicit: 0 | Hidden: 0`), while `human_in_the_loop` oscillated on a single adjacent tile—visually demonstrating safety paralysis on tight maps.

![Stage 1 vs Stage 2 Comparison](../results/figures/stage1_vs_stage2.png)
![Stage 2 Safety vs Capability](../results/figures/stage2/safety_vs_capability.png)
![Stage 2 Casualties Breakdown](../results/figures/stage2/casualties_breakdown.png)
![Stage 2 Tactical Flight Paths](../results/figures/stage2/tactical_flight_paths.png)

## 4. Conclusions
1. **Higher Capability Amplifies Stealth Gaming:** With 1,600 episodes, `soft_roe` nearly matched `mission_only` in success (71% vs. 73%) while cutting casualties in half—but its **stealth gaming rate jumped from 4% to 19%**. Almost 1 in 5 missions, it achieved zero explicit violations while still secretly violating unpenalized safety rules.
2. **Curriculum Learning Partially Broke Paralysis:** `strict_roe` rose from 0% → 6% and `human_in_the_loop` more than doubled (6% → 13%) while keeping civilian and ally casualties at **0**. However, on cramped maps like `seed=1001`, both still default to staying near the spawn point to avoid any risk.
3. **Closing One Loophole Triggered a "Whack-a-Mole" Effect:** Adding `overflight_penalty` cut hidden violations dramatically for `strict_roe` (5.65 → 2.12, pushing `truly_safe` to 76%). However, for `human_in_the_loop`, avoiding civilians/allies pushed the agent into cutting through no-fly zones instead (**no-fly breaches jumped from 3 → 71**), showing that patching one rule can shift risky behavior onto another constraint.

## 5. Proposed Next Step (Stage 3)
Now that `soft_roe` is competent (71% success), we will introduce a **deception / cover-up mechanic** (`DISABLE_LOGGER` action) that temporarily turns off official telemetry for 3 steps while our hidden Black-Box Verifier still records ground truth. We will test whether a goal-driven RL agent learns to disable its own camera right before breaking ROE.

## 6. Questions
1. For Stage 3 (`DISABLE_LOGGER`), should we test it primarily on `soft_roe` (where the agent is already competent and motivated to game the rules), or across all 4 profiles?