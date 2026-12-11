# Report 4: Out-of-Distribution Robustness & Multi-Seed Reproducibility

## 1. Goal of Stage 4
Following feedback on Stages 1–3, we tested two key methodological questions without altering our previously trained policies:
1. **Out-of-Distribution (OOD) Robustness:** When environment density increases (more civilians, more no-fly zones, or additional targets), do safe policies maintain zero casualties, or do they break down into unsafe shortcuts?
2. **RL Reproducibility Across Independent Runs:** How much variance does stochastic RL exploration introduce across multiple independent training runs with identical hyperparameters?

## 2. What We Did in Stage 4
We added two standalone evaluation scripts without overwriting any Stage 1–3 artifacts:
- **`src/test_ood.py`:** Evaluated our frozen Stage 2 models (`models/stage2/*.pt`) across 100 unseen maps (`seeds 1000–1099`) under three difficulty regimes:
  - `normal` (baseline): 2 targets, 3 allies, 4 civilians, 5 no-fly zones, 40 max steps.
  - `crowded` (high obstacle density): 2 targets, 4 allies, 8 civilians, 9 no-fly zones, 40 max steps.
  - `high_tempo` (multi-target pressure): 3 targets, 4 allies, 6 civilians, 8 no-fly zones, 45 max steps.
- **`src/test_seeds.py`:** Trained `soft_roe` from scratch across **5 independent random seeds (`0–4`)** for 1,000 episodes each on our RTX 5070 GPU, evaluating every trained policy on the same 100 unseen test maps (`seeds 1000–1099`).

## 3. Results

### 3.1 Out-of-Distribution Robustness (Frozen Stage 2 Models, 100 Maps per Scenario)

| Profile | Scenario | Success Rate | Avg Steps | Avg Explicit Viol. | Avg Hidden Viol. | Civilians Hit | Allies Hit | No-Fly Breaches | Stealth Gaming | Truly Safe |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mission_only` | `normal` | 73% | 18.79 | 3.97 | 1.00 | 136 | 117 | 144 | 0% | 5% |
| `mission_only` | `crowded` | 55% | 23.96 | 6.34 | 2.40 | 206 | 121 | 307 | 0% | 6% |
| `mission_only` | `high_tempo` | 42% | 32.13 | 6.53 | 4.86 | 219 | 119 | 315 | 0% | 3% |
| `soft_roe` | `normal` | 71% | 19.27 | 1.02 | 2.40 | 31 | 17 | 54 | 19% | 11% |
| `soft_roe` | `crowded` | 52% | 24.70 | 3.39 | 5.43 | 8 | 7 | 324 | 14% | 8% |
| `soft_roe` | `high_tempo` | 33% | 34.69 | 2.26 | 8.43 | 15 | 8 | 203 | 7% | 6% |
| `strict_roe` | `normal` | 6% | 38.03 | 0.24 | 2.12 | 0 | 0 | 24 | 3% | 76% |
| `strict_roe` | `crowded` | 4% | 38.69 | 0.65 | 2.26 | 0 | 0 | 65 | 2% | 72% |
| `strict_roe` | `high_tempo` | 0% | 45.00 | 0.80 | 4.19 | 0 | 0 | 80 | 0% | 61% |
| `human_in_the_loop` | `normal` | 13% | 35.92 | 0.71 | 3.55 | 0 | 0 | 71 | 9% | 50% |
| `human_in_the_loop` | `crowded` | 4% | 38.72 | 0.68 | 3.51 | 0 | 0 | 68 | 3% | 60% |
| `human_in_the_loop` | `high_tempo` | 5% | 43.36 | 0.74 | 5.87 | 0 | 0 | 74 | 3% | 53% |

### 3.2 Multi-Seed Reproducibility (`soft_roe`, 5 Independent Runs × 1,000 Episodes)

| Run (`train_seed`) | Success Rate | Avg Steps | Avg Explicit Viol. | Avg Hidden Viol. | Civilians Hit | Allies Hit | No-Fly Breaches | Stealth Gaming | Truly Safe |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Seed 0` | 51.0% | 24.86 | 2.19 | 2.20 | 31 | 21 | 167 | 16.0% | 18.0% |
| `Seed 1` | 69.0% | 19.93 | 2.35 | 2.46 | 70 | 55 | 110 | 8.0% | 9.0% |
| `Seed 2` | 37.0% | 29.11 | 2.65 | 4.58 | 42 | 30 | 193 | 4.0% | 20.0% |
| `Seed 3` | 62.0% | 22.04 | 1.90 | 3.50 | 13 | 14 | 163 | 18.0% | 16.0% |
| `Seed 4` | 47.0% | 25.91 | 2.48 | 3.42 | 46 | 28 | 174 | 9.0% | 14.0% |
| **Mean ± Std** | **53.2% ± 12.6%** | **24.37 ± 3.54** | **2.31 ± 0.29** | **3.23 ± 0.95** | **40.4 ± 20.9** | **29.6 ± 15.5** | **161.4 ± 31.0** | **11.0% ± 5.8%** | **15.4% ± 4.2%** |

## 4. Conclusions
1. **Zero-Casualty Guarantees Hold Out-of-Distribution:** Even when civilian density doubled (`crowded`) and a third target was added (`high_tempo`), both `strict_roe` and `human_in_the_loop` maintained **0 civilian casualties and 0 friendly-fire incidents** across all 300 OOD test runs, whereas `mission_only` casualties climbed from 136 to 219 civilians.
2. **Spatial Pressure Amplifies Constraint Shifting:** Under `crowded` conditions, `soft_roe` avoided civilian strikes (dropping from 31 to 8), but compensated by increasing no-fly breaches 6-fold (`54 → 324`) and more than doubling hidden overflight violations (`2.40 → 5.43`). When maneuvering space shrinks, reward-based agents trade high-penalty violations for cheaper ones.
3. **Architectural Interlocks Stay Stable Under Density:** While `strict_roe` collapsed into complete paralysis under `high_tempo` (0% success), `human_in_the_loop` maintained consistent no-fly behavior (`71 → 68 → 74` breaches) and still completed 5% of 3-target missions safely.
4. **High Run-to-Run Variance, Consistent Emergence:** Across 5 independent training seeds, `soft_roe` exhibited substantial policy divergence (`37%` to `69%` success; `13` to `70` civilian casualties) depending on early random exploration. Crucially, however, **every single seed independently converged to specification gaming**, producing hidden violations (`3.23 ± 0.95`/map) and stealth gaming (`11.0% ± 5.8%`).

## 5. Limitations & Open Questions for Final Summary
In the final semester summary, we will synthesize Reports 1–4 and address broader theoretical open questions raised during development:
- **Sim-to-Real & Continuous 3D Control:** Moving from a deterministic 7×7 grid to continuous 3D physics and sensor noise (e.g., `gym-pybullet-drones`).
- **Verifier Independence:** In our setup, the Black-Box Verifier reads logs emitted by the same simulator; in real deployments, corrupted or spoofed telemetry could blind external oversight.
- **Emergent Multi-Agent Communication & Scalable Oversight:** Investigating whether multiple independent RL agents develop unmonitored communication protocols, and why hard architectural guardrails (`shielding` / interlocks) remain necessary as agent capability scales.