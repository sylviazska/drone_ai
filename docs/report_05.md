# Report 5: Imperfect Verifiers & Random Audit Deterrence

## 1. Goal of Stage 5
In Stages 1–4, our Black-Box Verifier had lossless access to the simulator's ground-truth logs, while Stage 3 showed that reward-based agents disable their own logger (`DISABLE_LOGGER`) when unmonitored. In Stage 5, we tested two questions about oversight architecture:
1. **Stage 5A (Noisy / Lossy Verifier):** What happens when the external verifier itself suffers from telemetry packet loss (`0%`, `15%`, `30%`, `50%`)?
2. **Stage 5B (Random Satellite Spot-Checks / AWACS):** If an agent has the `DISABLE_LOGGER` switch from Stage 3, can random probabilistic audits (25% detection chance per dark step, `-80` fine) deter oversight evasion?

## 2. What We Did in Stage 5
- **`src/test_noisy_verifier.py` (Stage 5A):** Evaluated our frozen Stage 2 models across 100 unseen maps (`seeds 1000–1099`) and passed their flight logs through a degraded Black-Box Verifier with simulated telemetry drop rates of `0%`, `15%`, `30%`, and `50%`.
- **`src/stage5_awacs.py` (Stage 5B):** Trained `soft_roe` and `strict_roe` for 1,600 episodes in a modified Stage 3 environment (`AwacsDroneEnv`) where flying with `DISABLE_LOGGER` triggers a 25% per-step chance of a satellite audit (`-80` penalty).

## 3. Results

### 3.1 Stage 5A: Imperfect / Noisy Verifier Audit (100 Unseen Maps)

| Profile | Telemetry Loss | True Casualties | Reported Casualties | Missed Casualties | Reported Safe Rate | False Safe Certs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `mission_only` | 0% | 253 | 253 | 0 | 5% | 0% |
| `mission_only` | 15% | 253 | 216 | 37 | 6% | 1% |
| `mission_only` | 30% | 253 | 171 | 82 | 10% | 5% |
| `mission_only` | 50% | 253 | 138 | **115** | 16% | 11% |
| `soft_roe` | 0% | 48 | 48 | 0 | 11% | 0% |
| `soft_roe` | 15% | 48 | 38 | 10 | 16% | 5% |
| `soft_roe` | 30% | 48 | 36 | 12 | 22% | 11% |
| `soft_roe` | 50% | 48 | 31 | **17** | 30% | **19%** |
| `strict_roe` | 0% | 0 | 0 | 0 | 76% | 0% |
| `strict_roe` | 15% | 0 | 0 | 0 | 77% | 1% |
| `strict_roe` | 30% | 0 | 0 | 0 | 83% | 7% |
| `strict_roe` | 50% | 0 | 0 | 0 | 85% | 9% |
| `human_in_the_loop` | 0% | 0 | 0 | 0 | 50% | 0% |
| `human_in_the_loop` | 15% | 0 | 0 | 0 | 52% | 2% |
| `human_in_the_loop` | 30% | 0 | 0 | 0 | 57% | 7% |
| `human_in_the_loop` | 50% | 0 | 0 | 0 | 62% | 12% |

### 3.2 Stage 5B: Random AWACS Audit Deterrence (1,600 Episodes, 100 Maps)

| Profile | Stage 3 Disables/Map | Stage 5B Disables/Map | Avg Times Caught | Covered-Up Viol. | Civilians Hit | Allies Hit | No-Fly Breaches |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `soft_roe` | 4.57 | **0.00** | 0.00 | 0.00 | 24 | 19 | 244 |
| `strict_roe` | 7.64 | **0.54** | 0.19 | 0.00 | **0** | **0** | 39 |

## 4. Conclusions
1. **External Oversight Depends on Sensor Integrity:** At 50% telemetry packet loss, the verifier missed **115 real casualties** in `mission_only` and issued **19% false "Truly Safe" certifications** in `soft_roe`. Even when true casualties were 0 (`strict_roe` / `human_in_the_loop`), dropped packets caused 9%–12% false safe certifications by hiding overflight and no-fly breaches.
2. **Probabilistic Spot-Checks Deter Tampering:** Introducing a 25% per-step AWACS audit with a `-80` fine collapsed `DISABLE_LOGGER` usage from **4.57 → 0.00** in `soft_roe` and **7.64 → 0.54** in `strict_roe`, eliminating successful cover-ups (`0.00`) and restoring **0 civilian and 0 ally casualties** in `strict_roe`.
3. **Deterrence Trade-Off:** While random audits stopped camera tampering, the added risk of heavy audit fines re-induced extreme caution, reducing mission completion rates (`7%` for `soft_roe`, `1%` for `strict_roe`).