# RoboAudit

**Find broken robot demonstrations before they reach training.**

[Open the interactive viewer](https://roboaudit.nurarara.chatgpt.site/) · [Watch the 24-second demo](https://roboaudit.nurarara.chatgpt.site/demo.mp4) · [MP4 on GitHub](web/demo.mp4) · [Evaluation](EVALUATION.md)

[![RoboAudit showing Unitree episode 32 with a camera freeze highlighted alongside synchronized joint traces](docs/review.jpg)](https://roboaudit.nurarara.chatgpt.site/demo.mp4)

**Try episode 0032.** Press play and watch the orange interval. The camera image stops changing for 0.90 seconds while the robot keeps moving. Choose **Compare frames** to see two images 0.84 seconds apart. Over that interval, the position of `motor_12` changed by 54.6% of its recorded range in the episode.

RoboAudit ranks [LeRobot v3](https://github.com/huggingface/lerobot) demonstrations for human review by checking whether video, timestamps, joint readings and task descriptions agree. It needs no labelled faults or model training. The instruction check uses a pretrained CLIP model.

## Review a recording

- Search all **240 episodes** by task, robot or ID. Select **Flagged** to inspect the five candidates. The static demo includes joint traces for the top 24 and playable previews for 23. Episode 0037 has no frames at its recorded video span.
- Press **Space** to play or pause, **← / →** to step through frames, **L** to loop and **J / K** to switch episodes. Press **?** for shortcuts.
- Confirm or dismiss a flag, copy an episode link, or export your decisions to CSV. Decisions stay in your browser. A shared link opens the same episode without sharing your verdict.

To run the prebuilt viewer locally, clone this repository and run `python -m http.server 8000 --directory web` from its root. Open [localhost:8000](http://localhost:8000). No dataset download is needed.

## What it found in real public data

Run on 240 episodes (58,429 frames) from four public LeRobot datasets:

| Dataset | Robot | Episodes | Flagged |
|---|---|---|---|
| `lerobot/svla_so101_pickplace` | SO-101 arm | 50 | 0 |
| `lerobot/utokyo_xarm_pick_and_place` | xArm | 102 | 1 |
| `lerobot/aloha_static_cups_open` | ALOHA bimanual | 50 | 0 |
| `lerobot/unitreeh1_fold_clothes` | Unitree H1 humanoid | 38 | 4 |

- **`unitreeh1_fold_clothes` episode 37 points outside its video file.** Its metadata points the camera to 370–380 s of `file-000.mp4`, but that file is only 370 s long. The frames are in the next file. A reader following the recorded span can miss the clip.
- **Episodes 2, 31 and 32 of the same dataset have frozen camera segments** (0.5–0.9 s) while the joints keep moving. Episode 32 was checked by eye: the frames from 1.58 s to 2.56 s are identical.
- **xArm episode 79:** video and joint motion are 0.3 s out of step compared with the rest of that dataset. This is a timing candidate requiring validation.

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

Mean AUC was 0.92. All nine flags among 490 unmodified trial entries came from Unitree episodes 2 and 37. The trials reuse episodes, and the spike threshold was adjusted using this corpus. These results measure recovery of planted faults and do not establish a false-positive rate on new datasets.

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

The checks combine fixed rules with dataset-specific baselines for signals such as joint noise and camera lag. Thresholds live in `roboaudit/checks.py`.

## Beyond the queue

- **Live mode** (`roboaudit/live.py`): feed steps while recording and get an alert the moment a fault appears, so the operator can redo the take. Replayed on Unitree episode 32, it raises the frozen-camera alert at 1.86 s, 0.28 s after the freeze starts.
- **Dataset report cards** (`scripts/report_card.py`): a grade, issue counts and quirks per dataset, plus a coverage map of joint space showing regions that very few episodes reach ("record more here").
- **MCP server** (`roboaudit/mcp_server.py`): lets an AI assistant ask for the top episodes, explain one episode or fetch a report card from a finished run.

## Reproduce the audit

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
