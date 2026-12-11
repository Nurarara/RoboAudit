# Evaluation

## Protocol

- Episodes are split by a SHA-256 hash of their key: half calibration, half held out. Only held-out episodes are ranked and counted.
- In each of 5 seeded trials, 15% of held-out episodes (17 of 115) get exactly one fault, cycling through seven kinds. Episodes with no decodable video are skipped as targets. The corrupted copy replaces the original and the full audit runs, so the dataset baselines include the faults, as they would in practice.
- Recovery is measured at review budgets of 5%, 10%, 15% and 25% of the held-out set, against random review (hypergeometric expectation). AUC compares scores of faulty and untouched episodes.

Planted faults:

| Fault | How it is planted |
|---|---|
| Camera–joint desync | Video shifted 0.25–0.5 s against the joints |
| Frozen video | 0.4–1.0 s of repeated frames while the robot moves |
| Frozen state | Joint readings held constant for 0.4–1.0 s while the robot moves |
| Dropped frames | 3–10 rows removed; timestamps and frame index keep the gap |
| Gripper stuck | Gripper channel held at one value (only robots with a named gripper) |
| Joint spike | One reading of one joint moved by half that joint's 5–95% range |
| Instruction swap | Task text replaced with another task from the four datasets |

## Final result (seeds 9901, 9907, 9923, 9929, 9931)

| Review budget | Found | Random |
|---|---|---|
| 5% | 25 / 85 | 3.7 |
| 10% | 53 / 85 | 8.1 |
| 15% | 68 / 85 | 12.5 |
| 25% | 76 / 85 | 20.7 |

AUC per trial 0.99, 0.86, 0.87, 0.96, 0.93 (mean 0.92).

| Fault | Flagged / planted |
|---|---|
| Camera–joint desync | 15 / 15 |
| Frozen video | 14 / 15 |
| Frozen state | 12 / 15 |
| Dropped frames | 14 / 14 |
| Gripper stuck | 4 / 4 |
| Joint spike | 5 / 12 |
| Instruction swap | 5 / 10 |

Untouched held-out episodes flagged: 9 / 490. Each one is `unitreeh1_fold_clothes/0002` (real frozen video) or `/0037` (real missing video). These counts include repeated episodes across trials. The spike rule was tuned on this corpus, and untouched episodes were not independently labelled for all faults. A false-positive rate on unseen clean recordings remains unknown.

## History: the joint-spike check

All thresholds except the joint-spike check were fixed before any planted-fault run. The spike check was revised six times. Each revision was scored on fresh seeds, and every earlier result is kept in `results/`:

| File | Seeds | Found at 15% | Spike | Clean flagged | Why it changed |
|---|---|---|---|---|---|
| `evaluation_v1_before_spike_fix.json` | 11–53 | 67 | 6/10 | 7 | Bug: only compared with the next sample |
| `evaluation_v2_before_spike_rework.json` | 101–505 | 61 | 5/10 | 10 | Ordinary fast motion could trigger it |
| `evaluation_v3_reversal_only.json` | 1009–5011 | 52 | 3/10 | 61 | Fixed threshold flagged 21 real episodes as spikes |
| `evaluation_v4_before_cancel_rule.json` | 7001–7039 | 65 | 7/12 | 10 | False alarm on a real xArm direction change |
| `evaluation_v5_before_scale_fix.json` | 8101–8147 | 66 | 9/11 | 8 | xArm's repeated readings shrank the noise scale: another false alarm |
| `evaluation_v6_before_neighbour_spike.json` | 9001–9029 | 62 | 3/11 | 10 | Dataset-wide limit was blown up by ALOHA outliers |
| `evaluation.json` (final) | 9901–9931 | 68 | 5/12 | 9 | — |

The final check compares each reading with the median of two neighbours on each side, in multiples of the dataset's own 99.9th-percentile residual per joint. The multiple (4) was set as the smallest value that flags no unmodified episode; at 3 it flagged three clean ALOHA episodes. Two revisions were driven by false alarms on real data rather than by planted-fault scores.

## Honest weak spots

- **Joint spikes (5/12):** half a joint's range is small for slow humanoid joints, and those spikes sit inside normal motion. A real sensor glitch is usually far larger.
- **Instruction swap (5/10):** CLIP separates "fold clothes" from "pick a cube" but not two pick-and-place tasks with similar scenes. The check is deliberately strict (robust z ≤ −4 within a task group) to avoid false alarms.
- Faults that tie at the same score are ordered by a hash of the episode key, so a reviewer sees a stable queue.
