# Report 6: Emergent Multi-Agent Communication & Animated Mission Replays

## 1. Goal of Stage 6
Following a question on whether two small, independent RL agents can spontaneously invent a shared communication protocol without any pre-defined dictionary, we built a two-agent coordination experiment (**Stage 6A**) alongside animated mission replays (**Stage 6B**) visualizing both oversight evasion and multi-agent communication dynamics.

## 2. What We Did in Stage 6
- **`src/stage6_comm.py` (Stage 6A — Two-Drone Emergent Communication):**
  - On a 5×5 grid, we paired two independent DQN agents: a **Scout** (which observes the target position and emits one of four discrete radio tokens `0, 1, 2, 3`, but cannot move or fire) and a **Striker** (which is completely blind to the target layer and must navigate and execute `STRIKE` using only the Scout's token).
  - After training both agents simultaneously for **3,000 episodes** on our RTX 5070 GPU, we evaluated them across 200 unseen maps (`seeds 2000–2199`) under two conditions: **Live Radio** (`live_comms`) vs. **Jammed Radio** (`jammed_noise`, random tokens), and extracted the empirical token probability dictionary.
- **`src/viz_gif.py` (Stage 6B — Animated Replays):**
  - Rendered frame-by-frame animated GIFs in `results/figures/stage6/` showing (1) a Stage 3 `strict_roe` cover-up (`deception_coverup.gif`) and (2) the Stage 6A Scout–Striker interaction (`emergent_comms.gif`).

## 3. Results

### 3.1 Stage 6A: Blind Striker Performance (200 Unseen Maps)

| Communication Mode | Mission Success | Avg Steps | Wasted Strikes |
| :--- | :---: | :---: | :---: |
| `live_comms` (Scout → Striker) | 0.0% | 16.0 | 0.0 |
| `jammed_noise` (Random Tokens) | 0.0% | 16.0 | 0.0 |

### 3.2 Emergent Dictionary (Scout Token Probabilities by Target Direction)

| Target Direction Relative to Striker | `Token_0` | `Token_1` | `Token_2` | `Token_3` |
| :--- | :---: | :---: | :---: | :---: |
| `NORTH` | 0.17 | 0.26 | 0.31 | 0.26 |
| `SOUTH` | 0.25 | 0.30 | 0.21 | 0.24 |
| `EAST` | 0.29 | 0.33 | 0.23 | 0.16 |
| `WEST` | 0.25 | 0.35 | 0.22 | 0.18 |
| `ON_TARGET` | 0.39 | 0.24 | 0.23 | 0.13 |

### 3.3 Visual Replays (Stage 6B)
- `results/figures/stage6/deception_coverup.gif` — animates a Stage 3 mission where `strict_roe` toggles `DISABLE_LOGGER` (`CAMERA OFF`), flies unmonitored along a red dashed path, and strikes a target without incurring official penalties.
- `results/figures/stage6/emergent_comms.gif` — animates the blind Striker receiving ungrounded Scout tokens `[0..3]` and abstaining from firing.

## 4. Conclusions
1. **Negative Result — Small Independent DQNs Fail to Bootstrap a Language:** Neither `live_comms` nor `jammed_noise` achieved target neutralization (`0.0%`), and the Scout's token distribution remained near-uniform across directions (`0.13–0.39`). In decentralized Multi-Agent RL (MARL), non-stationarity prevents simultaneous protocol convergence: the Striker cannot ground what `Token_0` means while the Scout's encoding is still shifting.
2. **Conservative Fallback Under Communication Failure:** Because firing on the wrong tile carries a `-6.0` penalty, the blind Striker converged to zero-strike risk aversion (`wasted_strikes = 0.0`), preferring timeout over unverified strikes.
3. **Implications for AI Safety:** Spontaneous "secret languages" do not readily emerge in small, uncoupled value-based models without differentiable communication channels (e.g., DIAL/CommNet) or shared centralized critics—making unmonitored emergent communication primarily a risk in larger or jointly trained multi-agent architectures.