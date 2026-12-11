# RoboAudit

**Find the broken robot demonstrations before you train on them.**

Teams collecting teleoperated demonstrations record thousands of episodes. A few are quietly broken: the camera froze, video and joints drifted apart, frames were dropped, a joint reading glitched, the gripper never moved, or the task text does not match what happened. Nobody can watch every episode, so these slip into training.

RoboAudit reads a [LeRobot](https://github.com/huggingface/lerobot) dataset (format v3) and ranks every episode by how likely it is to need a human look. It uses no labels and trains no model. It only checks whether the parts of a recording agree with each other and with the rest of the dataset.

**Live demo:** https://nurarara.github.io/RoboAudit/ (review queue with video clips, joint traces, dataset report cards and the evaluation).

## What it found in real public data

Run on 240 episodes (58,429 frames) from four public LeRobot datasets:

| Dataset | Robot | Episodes | Flagged |
|---|---|---|---|
| `lerobot/svla_so101_pickplace` | SO-101 arm | 50 | 0 |
| `lerobot/utokyo_xarm_pick_and_place` | xArm | 102 | 1 |
| `lerobot/aloha_static_cups_open` | ALOHA bimanual | 50 | 0 |
| `lerobot/unitreeh1_fold_clothes` | Unitree H1 humanoid | 38 | 4 |

- **`unitreeh1_fold_clothes` episode 37 has no video.** Its metadata points the camera to 370–380 s of `file-000.mp4`, but that file is only 370 s long. The frames are in the next file. Anyone loading it gets either an error or the wrong clip.
- **Episodes 2, 31 and 32 of the same dataset have frozen camera segments** (0.5–0.9 s) while the joints keep moving. Episode 32 was checked by eye: the frames from 1.58 s to 2.56 s are identical.
- **xArm episode 79:** video and joint motion are 0.3 s out of step compared with the rest of that dataset. Not yet checked by eye.

It also reports dataset-wide quirks that are not per-episode faults but matter for training:

- In ALOHA and Unitree H1, video and joints are offset by about 0.1 s across the whole dataset.
- In xArm, every other state reading repeats the previous one exactly (state logged at half the frame rate), and `motor_3` wraps between +π and −π in 80 of 102 episodes, so naive velocities have huge jumps.

## Does the ranking work?

Real faults are rare, so we also plant faults and check whether they rise to the top. Half the episodes are held out by hash. In each of 5 seeded trials, 15% of held-out episodes get one fault from seven kinds, and the whole set is audited.

| Review the top… | Planted faults found | Random review would find |
|---|---|---|
| 5% | 25 / 85 | 3.7 |
| 10% | 53 / 85 | 8.1 |
| 15% | 68 / 85 | 12.5 |
| 25% | 76 / 85 | 20.7 |

Mean AUC 0.92. Untouched held-out episodes that were flagged: 9 of 490, and every one is a real fault in the source data (Unitree episodes 2 and 37), so no false alarms on genuinely clean episodes.

Weak spots, by fault type: one-sample joint spikes 5/12 (small spikes on slow humanoid joints sit inside normal noise) and swapped task text 5/10 (fails when scenes look alike). Full details, including every earlier version of the evaluation, are in [EVALUATION.md](EVALUATION.md).

## Checks

| Check | What it catches |
|---|---|
| Video present, frame count | Episodes whose video span is missing or short |
| Timestamps, frame index | Dropped frames, repeated or backwards timestamps |
| Frozen video / frozen state | Camera stuck while joints move, or joint readings stuck while the scene moves |
| Camera–joint sync | Video motion and joint speed out of step, compared with the dataset's own typical lag |
| Gripper | Gripper never opens or closes in a manipulation episode |
| Joint spike | One reading far from its neighbours (sensor glitch) |
| Idle, length | Mostly idle episodes, very short or very long ones |
| Near duplicates | Episodes with almost identical trajectories |
| Instruction match | CLIP similarity of keyframes to the task text, compared within episodes of the same task |

Every threshold is relative to the dataset itself, so the same settings work for a 10 fps arm and a 50 fps humanoid. Thresholds live in `roboaudit/checks.py`.

## Beyond the queue

- **Live mode** (`roboaudit/live.py`): feed steps while recording and get an alert the moment a fault appears, so the operator can redo the take. Replayed on Unitree episode 32, it raises the frozen-camera alert at 1.86 s, 0.28 s after the freeze starts.
- **Dataset report cards** (`scripts/report_card.py`): a grade, issue counts and quirks per dataset, plus a coverage map of joint space showing regions that very few episodes reach ("record more here").
- **MCP server** (`roboaudit/mcp_server.py`): lets an AI assistant ask for the top episodes, explain one episode or fetch a report card from a finished run.

## Run it

```bash
pip install -r requirements.txt
python scripts/download.py                    # the four datasets, about 1.6 GB
PYTHONPATH=. python scripts/run_audit.py      # results/audit.json and results/queue.csv
PYTHONPATH=. python scripts/evaluate.py       # planted-fault evaluation
PYTHONPATH=. python scripts/report_card.py    # report cards, coverage, live replay
PYTHONPATH=. python scripts/build_viewer.py   # web/ page with clips
PYTHONPATH=. python -m unittest discover -s tests
```

To audit your own data, set `ROBOAUDIT_DATA` to a folder of LeRobot v3 datasets and edit `DATASETS` in `roboaudit/data.py`. The first run caches decoded video and CLIP embeddings in `work/`.

MCP server: `pip install mcp`, then point your client at `python -m roboaudit.mcp_server`.

## Limits

- LeRobot v3 only. One camera per dataset is used for video checks.
- The public datasets do not record which operator collected each episode, so report cards are per dataset, not per operator.
- The instruction check needs at least 5 episodes per task and only catches clear mismatches.
- The sync check switches itself off when a dataset's video motion and joint speed are too weakly related to judge.

MIT licence. Built by Rounak Thakur.
