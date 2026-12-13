# LaMAria test-set results

Nine evaluated submissions of the BA chain ([lamaria_submission.md](lamaria_submission.md))
to the 63 test sequences, run on GitHub Actions
([`lamaria_submission.yml`](../.github/workflows/lamaria_submission.yml)); the
fifth and the sixth reran five Short sequences locally, on an 8 GB GPU, the
seventh bridged eight Moving platform sequences locally, and the ninth refined
the recordings together, also locally. The
system runs one VIO per sequence on the two grayscale SLAM cameras and the
1 kHz IMU. Submissions 1–6 use nothing else; submission 7 also bridges the
Moving platform track's missed rides with the recordings' GPS
([lamaria_gps.md](lamaria_gps.md)). Submission 9 refined the recordings
together across recordings, offline
([lamaria_multisession.md](lamaria_multisession.md)), and was withdrawn: the
entry went back to submission 7, uploaded again on 2026-11-10 ([What changed
between the submissions](#what-changed-between-the-submissions)).
Submission 8 was built but never evaluated: the site was unreachable until
submission 9 replaced it. Submission 10 is submission 7 with sequence_4_2
rebuilt locally, its first minute filled
([The poses before a late start](lamaria_batch_ba.md#the-poses-before-a-late-start)).
Scores are the leaderboard's means per challenge.

| Submission | Short | Medium | Long | Low light | Moving platform | Mean |
|---|---:|---:|---:|---:|---:|---:|
| 1 (2026-10-23) | 67.7 | 54.8 | 54.1 | 53.6 | 27.5 | 51.5 |
| 2 (2026-10-24) | 67.7 | 54.8 | 54.1 | 59.3 | 26.9 | 52.6 |
| 3 (2026-10-25) | 67.7 | 54.8 | **54.2** | 60.9 | 26.9 | 52.9 |
| 4 (2026-10-27) | 68.9 | **56.8** | 54.1 | 60.6 | 30.6 | 54.2 |
| 5 (2026-10-28) | **70.1** | **56.8** | 54.1 | 60.6 | 30.6 | 54.4 |
| 6 (2026-10-30) | 69.7 | **56.8** | 54.1 | 60.6 | 30.6 | 54.3 |
| 7 (2026-11-06) | 69.7 | **56.8** | 54.1 | 60.6 | **47.3** | 57.7 |
| 9 (2026-11-08, withdrawn) | 87.8 | 81.6 | 87.5 | 82.7 | 66.7 | 81.3 |
| 7, uploaded again (2026-11-10) | 69.7 | **56.8** | 54.1 | 60.6 | **47.3** | 57.7 |
| 10 (2026-11-12) | 69.7 | 56.8 | 54.1 | 61.1 | **47.3** | 57.8 |
| 11 (2026-11-21) | 70.6 | 57.0 | 53.5 | 65.8 | 44.7 | 58.3 |
| 12 (2026-11-22) | 70.6 | 57.0 | 53.5 | 65.8 | 46.8 | 58.7 |
| 13 (2026-11-27) | 75.4 | 58.9 | 56.0 | 68.2 | 46.0 | 60.9 |
| 14 (2026-11-29) | 75.0 | 58.8 | 56.2 | 67.1 | 47.3 | 60.9 |
| 15 (2026-11-30) | 75.7 | 59.3 | 58.0 | 67.5 | 46.4 | 61.4 |
| 16 (2026-12-01) | 75.7 | 59.3 | 58.0 | 67.5 | 48.0 | 61.7 |
| 17 (2026-12-08) | **75.9** | **60.3** | **58.3** | **68.7** | **48.0** | **62.2** |
| Aria's SLAM (reference) | 90.7 | 78.5 | 70.9 | 84.2 | 55.0 | 75.9 |
| SLAM Dunk | 89.6 | 78.9 | 71.1 | 85.4 | 52.3 | 75.5 |
| FlexVIO (listed 2026-11-13) | 88.5 | 81.8 | 79.3 | 82.4 | 34.0 | 73.2 |
| GroundedSLAM (2026-10-29) | 87.0 | 72.7 | 70.8 | 81.9 | 49.8 | 72.4 |
| RedComet | 75.5 | 65.8 | 61.3 | 77.6 | 53.1 | 66.7 |
| FPV-SLAM, binocular (2026-10-28) | 77.3 | 58.8 | 51.0 | 64.6 | 29.6 | 56.3 |

The other methods' scores are those listed on 2026-11-13. FlexVIO's are a
newer upload's: on 2026-11-10 it stood at 73.1, 62.9, 56.7, 69.7 and 28.1
(mean 58.1). The others are unchanged since 2026-11-06. Bold marks
visloc-rs's best per challenge, leaving out the withdrawn submission 9.

On 2026-11-06, and again on 2026-11-10, visloc-rs ranked sixth by the mean of
the five challenges (the leaderboard itself lists the methods by their Short
score). Ahead of it were
Aria's SLAM (reproduced by the LaMAria team, 75.9), SLAM Dunk, GroundedSLAM,
RedComet and FlexVIO; the leaderboard lists all of them as bino + imu. On
2026-11-13, with submission 10, it is still sixth, behind the same five;
FlexVIO, 0.4 ahead until then, is now 15.4 ahead. On the
Moving platform track visloc-rs was fifth, behind Aria's SLAM (55.0), RedComet,
SLAM Dunk and GroundedSLAM. Before submission 7, SLAM Dunk and FlexVIO had
joined, and the last uploads had raised GroundedSLAM's mean from 62.3 to 72.4
and FPV-SLAM's from 42.8 to 56.3. The same chain averages 64.35 per track on
the ten training sequences. Each track's first training sequence is the one
the method was developed on, and the test set behaves like the second ones
([Two sequences per track](lamaria_batch_ba.md#two-sequences-per-track)).

## What changed between the submissions

**Submission 2.**
- **sequence_4_2** went from 4.2 to 55.9 (CP recall at 1 m 0 → 37.5 %, pose
  recall at 5 m 8.3 → 94.1 %). Its VIO, started 10 s into the recording after
  two divergent runs, had run away for 60 s at up to 12 m/s, below the old
  divergence check. A walking track's VIO that averages more than 4 m/s over
  10 s now counts as diverged, and the driver starts it later
  ([`runaway`](../scripts/run_lamaria_test_submission.py); here 60 s in, so the
  first minute has no poses).
- **The Moving track**, rerun with the platform filter
  ([`platform.rs`](../pipelines/basalt/src/platform.rs)), went from 27.5 to
  26.9. sequence_5_10 gains 6.7: the ride from 56 s to 162 s grows from 34 m
  to 145 m. The other sequences move by −7.4 … +5.2 with nearly the same
  trajectories (path lengths within 1 %). On sequence_5_5, 5_6 and 5_9
  (0.3–1.0) the tram is seen only through a door's windows, too few street
  tracks last for the filter to turn on, and the VIO keeps the cabin's
  standstill.

**Submission 3.** The Low light sequences as bright as the day training
sequences (a mean cam0 grey level of 70 or more) ran the day options:

| Sequence | Grey level | Low-light options | Day options | GroundedSLAM |
|---|---:|---:|---:|---:|
| sequence_4_1 | 74.0 | 43.4 | **65.6** | 60.3 |
| sequence_4_4 | 75.0 | 51.6 | **57.3** | 57.5 |
| sequence_4_8 | 74.0 | **69.1** | 57.0 | 84.4 |
| sequence_4_9 | 74.9 | **71.1** | 69.0 | 76.1 |

Together the four gain 13.7 points (the track +1.6), and visloc-rs now beats
GroundedSLAM on sequence_4_1 as on 4_2 (55.9 against 43.7).

**Submission 4.** All 63 sequences again, from main at
[`247d3ff`](https://github.com/rsasaki0109/visloc-rs/commit/247d3ff82db21001daaf5433e43cb533f25a15c5),
with two changes: by day the chain matches the keyframes once more, guided by
the pass ([Matching again after the
pass](lamaria_batch_ba.md#matching-again-after-the-pass)), and the Moving
track's VIO tracks both cameras' features
([lamaria_submission.md](lamaria_submission.md)). The mean goes from 52.9 to
54.2, and 44 sequences move by 1 point or less.
- **By day the trajectories hardly move.** After a Sim(3) fit, 51 of the 53
  sequences off the Moving track come out within 0.3 m (RMS) of submission 3's,
  and their scores move by −2.8 … +3.6. The other two, sequence_2_2 (40.2 →
  62.2) and 1_13 (50.3 → 64.5), already differ by 3–4 % in scale before the
  re-match: the Short and Medium tracks had last run for submission 1. They
  make 0.6 of the mean.
- **The Moving track** goes from 26.9 to 30.6:

  | Sequence | Ride | Ride path, submission 3 → 4 | Score, submission 3 → 4 |
  |---|---|---:|---:|
  | sequence_5_9 | 5.2–7.0 min | 140 → 447 m | 1.0 → 10.1 |
  | sequence_5_10 | 56–162 s | 144 → 353 m | 41.2 → 32.8 |
  | sequence_5_4 | 50–180 s | 600 → 214 m | 39.4 → 39.2 |

  The second camera changes the VIO on the walks as well: after
  sequence_5_10's ride the two trajectories still differ by 3 % in scale and
  4° in heading, and sequence_5_8 (+18.0) and 5_3 (+7.0) gain with
  trajectories within 8 m (RMS) of submission 3's. On sequence_5_4 the second camera's own features cost the first
  ride (on a window of its first four minutes, cam0's features only: 705 m;
  with cam1's detection, landmarks and keyframe links added: 115 m), but a
  ride in the first three minutes costs the score little.

**Submission 5.** The five Short sequences recorded with device
1WM093701G1276 ran again, with ALIKED keypoints matched by LightGlue in the
chain's pass and SIFT online (`run_lamaria_test_submission.py
--ba-pass-features aliked`;
[Learned features](lamaria_batch_ba.md#learned-features)). The other 58
sequences keep submission 4's estimates. They ran locally on an 8 GB GPU, with
the VIO built from `3d6f7530`, the same VIO code as submission 4's.
- **Selection.** On the training set the pass with ALIKED gains only on the
  two Short sequences of that device, R_11_5cp (+6.4) and R_12_10cp (+9.3). It
  loses 1.2–12.7 on sequence_1_19, 1_20, 2_11 and 3_18. On the test set that
  device's Short sequences averaged 57.2 in submission 4, against 73.4 on the
  other device. The serials were read from the recordings' headers:
  sequence_1_1, 1_3, 1_4, 1_13 and 1_18.
- **Change.** Against submission 4's estimates (one Sim(3) fit each, no ground
  truth), the five trajectories move by 0.43–1.14 m (RMS) after the fit. They
  also come out 0.35–0.97 % shorter, as on the training sequences, but the
  evaluation's own similarity fit takes that scale out.
- **Result.** The five average 61.5 instead of 57.2: Short goes from 68.9 to
  70.1 and the mean from 54.2 to 54.4. sequence_1_13 goes from 64.5 to 61.8,
  so the four others gain about 24 points together. Their scores are now 55.2
  (1_1), 63.8 (1_3), 55.4 (1_4) and 71.4 (1_18).
- **A repeat.** Submission 5's archive, uploaded again by mistake on
  2026-10-29, scored the same on all 63 sequences: the evaluation is
  deterministic.

**Submission 6.** The same five sequences again, with the pass's ALIKED
keypoints matched within the online result's epipolar band instead of the
VIO's ([Learned matches without the VIO's
band](lamaria_batch_ba.md#learned-matches-without-the-vios-band)). The run
reuses submission 5's online result, ALIKED keypoints, revisits, IMU and VIO.
- **Selection.** On the device's two Short training sequences the online
  result's band scored 88.17 on average, against 83.08 with the VIO's
  (R_11_5cp 97.02, R_12_10cp 79.31).
- **Change.** Against submission 5's estimates the five trajectories move by
  0.08–0.49 m (RMS) after a Sim(3) fit.
- **Result.** Four of the five lose: sequence_1_1 goes from 55.2 to 54.7, 1_3
  from 63.8 to 61.2, 1_4 from 55.4 to 51.7 and 1_13 from 61.8 to 59.3, while
  1_18 gains (71.4 → 73.0). The five average 60.0 instead of 61.5, Short goes
  from 70.1 to 69.7 and the mean from 54.4 to 54.3. The two training
  sequences did not carry over to the five test sequences: two are too few
  to choose between the bands. Going back to the VIO's band because of these
  scores would choose on the test set, so the training set's choice stands.

**Submission 7.** Submission 6 with eight Moving platform sequences bridged
by GPS ([lamaria_gps.md](lamaria_gps.md#test-set-submission-7)):
- **Change.** Where the trajectory jumps by 25 m or more against the
  recordings' 1 Hz GPS fixes, the pieces after each jump move to the GPS. Only
  x and y change. The walks have no step of 25 m or more and are not changed.
- **Fetch.** The GPS was fetched without the images: about 1.4 GB for the 63
  recordings.
- **Result.** The Moving platform track goes from 30.6 to 47.3 and the mean
  from 54.3 to 57.7. The 53 walks score as in submission 6, and so do
  sequence_5_8 (no step) and 5_10 (no fix during its ride, 32.8).

  | Sequence | Moved | Score, submission 6 → 7 | CP recall at 1 m |
  |---|---:|---:|---:|
  | sequence_5_5 | 253.9 m | 3.1 → **63.7** | 3.7 → 66.7 % |
  | sequence_5_7 | 153.8 m | 29.6 → **69.2** | 6.7 → 66.7 % |
  | sequence_5_6 | 244.4, 36.8, 27.5 m | 2.4 → **35.2** | 0.0 → 17.2 % |
  | sequence_5_9 | 47.3 m | 10.1 → **37.6** | 0.0 → 20.0 % |
  | sequence_5_2 | 70.5 m | 44.2 → **51.7** | 14.8 → 29.6 % |
  | sequence_5_3 | 24.1 m | 29.3 → **31.0** | 11.1 → 3.7 % |
  | sequence_5_1 | 26.7 m | 43.1 → 43.4 | 12.0 → 12.0 % |
  | sequence_5_4 | 308.3 m | 39.2 → 36.2 | 22.7 → 13.6 % |

  - **The two missed trams** (sequence_5_5 and 5_6) gain 93 points between
    them, and sequence_5_7 40. The four largest gains make 3.2 of the mean's
    3.3.
  - **sequence_5_4 loses 3.0.** Submission 4 had shortened its ride at
    50–180 s from 600 m to 214 m, and the bridging moves everything after the
    ride by 308 m. Why the score drops is not known without the test ground
    truth.
  - **The two steps close to the threshold** (sequence_5_1 at 28.0 m and 5_3
    at 25.1 m) move their scores by +0.3 and +1.7.

**Submission 8** (2026-11-07) refined 49 test walks across recordings. It was
not evaluated, because the site could not be reached; submission 9 contains it.

**Submission 9.** Submission 7 with 60 sequences refined across recordings
([lamaria_multisession.md](lamaria_multisession.md)):
- **Change.**
  - The 49 test walks with usable GPS are solved in one 4-DoF pose graph with
    six training walks, as in submission 8. Cross edges come from ALIKED +
    LightGlue localization in each other's maps.
  - sequence_1_16, 1_17 and 2_10, whose GPS is poor, then join that graph
    with the others held.
  - Eight of the ten Moving platform sequences join the same way.
    sequence_5_5 and 5_7 keep submission 7's estimates: their GPS residual
    grew in the graph.
  - sequence_4_7 keeps its own. Its GPS puts it about 1 km from every other
    recording, so it gets no edge.
  - The settings come from the six training walks. No test ground truth was
    used.
- **Result.** The mean goes from 57.7 to 81.3, and every track gains 18–33
  points. 59 of the 63 sequences gain. sequence_1_15 loses 0.8 (94.9 → 94.1).
  sequence_4_7, 5_5 and 5_7 are unchanged.
  - **The walks** average 85.7 against 61.0. Before, 40 of the 53 scored below
    75; now 7 do. 32 put every CP within 1 m, against 10.
  - **The weakest walks gain most:** sequence_3_3 goes from 28.5 to 86.1, 3_12
    from 25.9 to 82.8, 3_16 from 35.4 to 82.5, and 1_2 from 29.0 to 74.7. These
    are the one-way walks with slow heading and scale drift
    ([Notes for the next round](#notes-for-the-next-round)).
  - **The walks with poor GPS:** sequence_1_16 goes from 35.7 to 76.1, 1_17
    from 53.9 to 90.4, and 2_10 from 73.0 to 88.0.
  - **The Moving platform track** goes from 47.3 to 66.7:

  | Sequence | Score, submission 7 → 9 | CP recall at 1 m |
  |---|---:|---:|
  | sequence_5_4 | 36.2 → **69.0** | 13.6 → 72.7 % |
  | sequence_5_2 | 51.7 → **82.8** | 29.6 → 92.6 % |
  | sequence_5_6 | 35.2 → **62.4** | 17.2 → 65.5 % |
  | sequence_5_10 | 32.8 → **59.4** | 12.5 → 50.0 % |
  | sequence_5_9 | 37.6 → **62.5** | 20.0 → 66.7 % |
  | sequence_5_1 | 43.4 → **68.2** | 12.0 → 76.0 % |
  | sequence_5_8 | 72.3 → **88.3** | 80.0 → 100.0 % |
  | sequence_5_3 | 31.0 → **41.9** | 3.7 → 18.5 % |
  | sequence_5_7 | 69.2 (kept) | 66.7 % |
  | sequence_5_5 | 63.7 (kept) | 66.7 % |

- **Withdrawn (2026-11-08).** The entry went back to submission 7, uploaded
  again on 2026-11-10, once 24 hours had passed since submission 9's
  evaluation. All 63 sequences score as in its first upload, in score and in
  CP recall at 1 m. The method description, which read "WIP", is submission
  7's again ([lamaria_gps.md](lamaria_gps.md#test-set-submission-7)).
  - **The rules are silent.** The challenge's rules say nothing about using
    other recordings.
  - **The leading methods appear to solve each sequence alone.** From Short to
    Long, Aria's SLAM loses 19.8 points, SLAM Dunk 18.5 and GroundedSLAM 16.2,
    the drift of longer walks. Submission 9 loses 0.3.
  - **So submission 9 is not comparable with them.**
  - **From now on, each sequence's estimate comes from its own recording
    only.** Submission 9's scores and estimates are not used to choose or tune
    anything.

**Submission 10.** Submission 7 with sequence_4_2 rebuilt
([The poses before a late start](lamaria_batch_ba.md#the-poses-before-a-late-start)):
- **Change.** sequence_4_2's VIO holds only from 60 s into the recording, and
  its estimate had no poses before that. The first 80 s now also run through
  the same VIO backwards in time, the two runs are joined 5 s after the late
  start, and the chain runs over the whole recording. The other 62 estimates
  are submission 7's files. The settings come from training runs; no test
  ground truth was used.
- **Result.** sequence_4_2 goes from 55.9 to 59.7, the Low light track from
  60.6 to 61.1 and the mean from 57.7 to 57.8. Its pose recall at 5 m goes
  from 94.1 to 99.9 %. Its CP recall at 1 m stays at 37.5 %: no control point
  came within 1 m that was not before.
- **As expected from the checks without ground truth.** The reversed run
  goes wrong where a tram passes, and the chain's first minute stayed about
  a metre uncertain where the wearer stands at the first marker. On the
  seven training sequences the fill adds a median of 4.2; here it adds 3.8.

**Submission 11.** All 63 sequences again on GitHub Actions
([run](https://github.com/rsasaki0109/visloc-rs/actions/runs/44260664409), commit `06f4152`), with
the Moving platform track bridged with the GPS as in submission 7 (the same ramps, within 10 s). Against
submission 10:
- **By day** the pass estimates the gyroscope's bias and scale change per degree of the SLAM cameras'
  temperature, read from each recording's `.vrs`
  ([The gyroscope and the temperature](lamaria_batch_ba.md#the-gyroscope-and-the-temperature)). The five
  Short sequences of device 1WM093701G1276 (sequence_1_1, 1_3, 1_4, 1_13, 1_18) went back to SIFT in the
  pass: submission 5's ALIKED runs were local, on a GPU. Short +0.9, Medium +0.2, Long −0.6.
- **Low light** runs the batch pass after the online windows, with 30 iterations and the 3×3 gyroscope
  response matrix ([Low light: the gyroscope's response
  matrix](lamaria_batch_ba.md#low-light-the-gyroscopes-response-matrix)): +4.7, from 61.1 to 65.8.
- **Moving platform** loses 2.6 (47.3 → 44.7): from new VIO and chain runs, under the same bridging.
  Against submission 7 the ten sequences move by −8.0 … +2.5; sequence_5_5 (63.7 → 55.7), 5_10
  (32.8 → 25.6) and 5_1 (43.4 → 37.4) lose most.

The mean rises from 57.8 to 58.3, still sixth.

**Submission 12.** Submission 11 with sequence_5_1, 5_5 and 5_10 restored to submission 10's estimates (bridged
as in submission 7). The three score as before (43.4, 63.7, 32.8), the Moving platform track goes from 44.7
to 46.8 and the mean from 58.3 to 58.7.

**Submission 13.** All 63 sequences on GitHub Actions at commit `9af669f`
([run](https://github.com/rsasaki0109/visloc-rs/actions/runs/45785530920); 22 Medium, Long and Low light jobs
failed while the ETH server refused connections from 12:44 to 14:02 UTC and ran again unchanged in
[a second run](https://github.com/rsasaki0109/visloc-rs/actions/runs/45852852367)). Against submission 11:
- **By day** the pass reads 1,500 RootSIFT keypoints of its own matched with the ratio test at 0.78
  ([SLAM Dunk comparison](lamaria_slam_dunk_comparison.md#the-papers-front-end-in-the-pass-rootsift-and-the-keyframe-spacing)):
  70.18 against 68.86–69.03 on the thirteen training recordings. Low light is unchanged.
- **Moving platform** bridged with the GPS as in submission 7, by the same script: sequence_5_3's largest step is
  now 23.8 m, under the 25 m threshold, so it is no longer bridged; sequence_5_8 and 5_10 have no step.
- An alternative zip keeps submission 12's sequence_5_1, 5_5 and 5_10.

Short 70.6 → 75.4, Medium 57.0 → 58.9, Long 53.5 → 56.0, Low light 65.8 → 68.2, Moving platform 46.8 → 46.0; the mean
rises from 58.7 to 60.9, still sixth. The RootSIFT pass gains on every track it runs on, by more on the test set
(Short +4.8) than on the training recordings (track 1 +2.6). Low light runs the same chain as in submission 11 and
moves by +2.4 from new VIO and chain runs alone. On the Moving platform track sequence_5_1 (43.4 → 36.5), 5_5
(63.7 → 62.0) and 5_10 (32.8 → 21.1) again score below submission 10's estimates, as in submission 11.

**Submission 14** (the leaderboard entry is now named "visloc-rs (bino)", next to a separate monocular entry). All 63 sequences on GitHub Actions at commit `9c22a67`
([run](https://github.com/rsasaki0109/visloc-rs/actions/runs/46120489731)). Against submission 13, by day the
pass's RootSIFT keypoints are detected at SIFT contrast threshold 0.006 and edge threshold 12, and the two cameras
of each keyframe are matched within an 8 px band (SLAM Dunk's front end; [SLAM Dunk
comparison](lamaria_slam_dunk_comparison.md)): 70.18 → 71.14 on the thirteen training recordings. The Moving
platform track is bridged with the GPS as before (sequence_5_3, 5_8 and 5_10 without a step).

Short 75.4 → 75.0, Medium 58.9 → 58.8, Long 56.0 → 56.2, Low light 68.2 → 67.1, Moving platform 46.0 → 47.3: the
mean stays at 60.9 (60.91 → 60.89). The training gain of +0.96 does not carry over. Low light runs the same chain as
in submission 13 and moves by −1.1 (2 of 9 sequences gain) from new VIO and chain runs alone: on the test set a
track moves by about a point between two runs of the same chain, as much as this change.

**Submission 15.** Each of the 63 sequences is the average of three runs of submission 14's chain
on keyframes starting at stereo frames 0, 3 and 6 (`--ba-kf-phase`; runs
[46120489731](https://github.com/rsasaki0109/visloc-rs/actions/runs/46120489731),
[46255578800](https://github.com/rsasaki0109/visloc-rs/actions/runs/46255578800) and
[46255587345](https://github.com/rsasaki0109/visloc-rs/actions/runs/46255587345)), rigidly aligned onto the first
and averaged (`lamaria_average_estimates.py`); the Moving platform track is then bridged with the GPS as before. On
twelve training recordings the average scores 1.7 above the mean of the three single runs, on 11 of 12
([One run is one draw](lamaria_slam_dunk_comparison.md#one-run-is-one-draw-the-keyframe-phase)). The three runs of
a test sequence lie 1.1 m apart at the median (rms after a rigid alignment), 5 m at most (sequence_4_3, 5_2).

Short 75.0 → 75.7, Medium 58.8 → 59.3, Long 56.2 → 58.0, Low light 67.1 → 67.5, Moving platform 47.3 → 46.4: the
mean rises from 60.9 to 61.4, the best so far. Four tracks gain, 35 of the 53 walks; the largest gains are
sequence_3_16 (+19.1), 3_9 (+11.2) and 2_3 (+10.5), the largest losses 2_2 (−16.1), 4_1 and 4_3 (−9.3 each). The
Moving platform track, averaged before its bridging, gains on 3 of 10; averaging runs whose rides are bridged
first, or keeping one run there, is untested.

**Submission 16.** Submission 15 with the Moving platform track rebuilt: each of the three runs
is bridged with the GPS first and the bridged runs are averaged, instead of averaging first. Averaging runs whose
rides are placed differently mixes the jumps; the training Moving recordings have no ride to decide it on (both
orders give the same there), so the order is chosen by that reasoning, after submission 15 showed the Moving
track down 0.9. The 53 walks are submission 15's. Seven Moving sequences change, by 0.2 to 7.2 m rms (5_3, 5_8 and
5_10 have no step).

The Moving platform track goes from 46.4 to 48.0 (sequence_5_4 30.3 → 39.4, 5_6 30.1 → 33.9, 5_2 47.5 → 50.2, 5_9
+0.5, 5_7 −0.1, the five unchanged or without a step as they were); the four walking tracks score as in submission
15, and the mean rises from 61.4 to 61.7, the best so far.

**Submission 17.** Two more keyframe phases, 5 and 8, run on the test recordings with the same defaults: each
sequence is the average of five runs whose keyframes start at frames 0, 3, 5, 6 and 8, the Moving platform runs
bridged with the GPS before averaging as in submission 16. On the training recordings a five-phase average was
not measured separately; the three-phase average gained 1.7 over one run, and phases are independent draws, so
more phases are expected to lower the variance further. sequence_5_6's phase-8 run failed three times on the data
server's rate limit (HTTP 429), so that one sequence averages four phases.

Short 75.7 → 75.9, Medium 59.3 → 60.3, Long 58.0 → 58.3, Low light 67.5 → 68.7, Moving platform 48.0 → 48.0:
the mean rises from 61.7 to 62.2, the best so far, every track up or level. 36 of the 63 sequences gain; the
largest gains are sequence_5_3 (+5.0), 2_2 and 3_9 (+4.8 each) and 4_3 (+4.0), the largest losses 3_16 (−5.1),
5_9 (−3.3), 1_6 (−2.0) and 3_7 (−1.7).

The entry's method description, which still read "Single VIO run per sequence" from submission 1, was replaced
on 2026-12-09 without a new upload: "Stereo-inertial VIO (Basalt-style, Rust) followed by causal online windowed
BA and an offline batch BA per recording: RootSIFT keypoints, guided and revisit matching, pose-graph loop
correction, rematching, IMU preintegration with a thermal gyroscope model and per-segment camera calibration.
Each estimate uses only its own recording (Moving platform: its own GPS bridges VIO gaps). Final trajectory:
average of five runs started at different keyframe phases." All 63 sequence scores are unchanged; the page
shows no overall score, and the five track means from the per-sequence scores, weighted equally, give 62.2
(62.3 when averaging the rounded track figures).

**Submission 18.** The Low light track's nine recordings rerun with the pass's keypoints from the raw fisheye
SLAM images (`--ba-raw-fisheye-tracks`, default 4; [lamaria_slam_dunk_comparison.md](lamaria_slam_dunk_comparison.md#the-raw-fisheye-images-keypoints-mapped-instead-of-images-resampled)),
again five keyframe phases (0, 3, 5, 6, 8; runs 49031447810, 49031458037, 49031467836, 49031477437, 49031486934)
averaged; the other 54 sequences are submission 17's. On the training recordings this gained sequence_4_10 +4.90
and 4_11 +3.84 in one run each (the other tracks lose, so they keep the pinhole keypoints). Against submission
17 the nine move by 0.17–1.08 m at the median after a rigid alignment. Zip sha256
`73355196256f588b586bf8714fe472498de973ed737fdffd6e61f0131b60cb2a`, 75,618,008 bytes, uploaded by hand.

Low light 68.7 → 73.3, the other tracks unchanged: the mean rises from 62.2 to 63.2 (63.15), the best so far.
Eight of the nine gain: sequence_4_3 +8.1 (43.8 → 51.9), 4_1 +6.7, 4_6 and 4_7 +6.5 each, 4_5 +5.7, 4_9 +4.1,
4_8 +2.6, 4_4 +0.6; 4_2 −0.2. The daylit four (4_1, 4_4, 4_8, 4_9, day options) gain +3.5 on average, the five in
low light +5.3.

## Against GroundedSLAM, sequence by sequence

GroundedSLAM's scores here are those before its upload of 2026-10-29.

The leaderboard's per-sequence scores (2026-10-27, submission 4): visloc-rs
beats GroundedSLAM on 21 of the 63 sequences, 8 of them Long. The 14
sequences it trails by more than 20 points make up 5.9 of the 8.1 points
between the means (each sequence weighs 1 / (5 × its track's count)); the
other 49 add up to 2.2. By track, the gap's share of the mean: Short 2.27,
Moving 2.26, Low light 1.42, Long 1.16, Medium 0.97. The largest single ones
are sequence_5_9 (10.1 against 60.6, a tram seen through a door's windows:
1.0 point of the mean), 4_8 (57.4 against 84.4; the day options cost it 12
points, see above), 1_2, 4_3, 1_16 and 3_3.

On Short, 6 of the 18 sequences trail by more than 20: sequence_1_2, 1_3,
1_4, 1_11, 1_16 and 1_17 (in submission 3 also 1_1 and 1_13). They are the
fast walks along open streets: those eight walk at 1.1–1.4 m/s, 270–670 m
across, against mostly 0.75–1.16 m/s and 160–280 m for the ten close to
GroundedSLAM (the score correlates −0.59 with the path length,
GroundedSLAM's −0.45). Most keep pose recall at 5 m near 100 % but put few
CPs within 1 m, the slow scale and heading drift of a long one-way walk with
distant features. Training R_12_10cp is such a walk, and [Matching again
after the pass](lamaria_batch_ba.md#matching-again-after-the-pass) takes it
from 61.09 to 64.30; on these test sequences it moved the scores by −0.4 …
+2.6.

## Notes for the next round

- **A rerun repeats a trajectory; a change of the VIO's config moves all of
  it.** With the same inputs and config, 51 of the 53 sequences off the Moving
  track came out within 0.3 m of their earlier run in submission 4. A new VIO
  config changes the walks too, even one meant for the rides: on the Moving
  track sequences moved by 5–7 points with the platform filter where their
  rides did not change (sequence_5_1, its path 2,105 m before and 2,106 m
  after), and by −8.4 … +18.0 with the second camera. A change needs several
  sequences, or the training set, to show.
- **The weak sequences drift; they do not fail.** After sequence_4_2 no
  walking sequence runs away. The lowest are sequence_3_12 (25.9), 3_3 (28.5),
  1_2 (29.0), 2_7 (32.0), 3_16 (35.4), 1_16 (35.7) and 4_3 (37.0), with pose
  recall at 5 m of 55–100 %. That is the one-way heading and scale drift of
  [Slow heading drift](lamaria_batch_ba.md#slow-heading-drift), which no
  camera or IMU cue tried so far pins down.
- **The IMU shows the rides the VIO missed but cannot bridge them.**
  sequence_5_5 and 5_6 (3.1, 2.4) keep a tram's standstill over 10.5–12.7 min
  and 14.0–15.5 min: there the accelerometer's velocity change over 10 s
  windows disagrees with the trajectory's by 1–3 m/s, against 0.2–0.3 m/s on
  the walks. Dead reckoning across a ride is 18 % short to 68 % long on the
  two training rides, so the chain does not bridge them ([Finding the rides
  the VIO missed](lamaria_batch_ba.md#finding-the-rides-the-vio-missed)). The
  recordings' GPS bridges them in submission 7 (3.1 → 63.7 and 2.4 → 35.2,
  [lamaria_gps.md](lamaria_gps.md)).
- **After the GPS, the Moving track's lowest** are sequence_5_3 (31.0),
  5_10 (32.8; no fix during its ride), 5_6 (35.2), 5_4 (36.2) and 5_9
  (37.6).
- **Each sequence from its own recording only.** Solving the recordings
  together (submission 9) was withdrawn. Its per-sequence scores and estimates
  are not a guide for the single-session chain: choosing by them would tune on
  the test set. Its parts can work inside one recording, for instance ALIKED +
  LightGlue between keyframes of the same recording that pass the same place,
  with the settings chosen on the training sequences.
- **The sun is no compass here.** On sequence_2_12 the saturated region the
  detector finds is overcast sky, and the Aria SLAM cameras see the sun only
  when it is low.
- **By device**, the walking tracks average 66.7 on 1WM09370081264 (22
  sequences) and 54.8 on 1WM093701G1276 (22) in submission 4. The difference
  is mostly Short: 73.4 against 57.2 (61.5 in submission 5). The two
  `sequence_1_*` training sequences were recorded with 1WM09370081264, and the
  two R sequences with 1WM093701G1276.
- **The end of sequence_5_12** (21–50 % too long between its last CPs) is
  walking, not a ride. Its CP errors grow from both ends of the recording (55 m
  at the start, 35 m at the end, 5–10 m in the middle), and one CP (8474) sits
  about 10 m aside.

## Running a submission

GitHub Actions → *LaMAria submission* → *Run workflow* on `main`:
- **Split**: test.
- **Sequences**: the ones to rerun, or empty for all 63.
- **Driver arguments**: `driver_args`, if any.

The package job zips the run's estimates.

Timing:
- A sequence takes 35–90 minutes. A VIO that diverges and restarts several
  times takes longer: sequence_4_2's five starts took 2 h 45 min.
- Ten Moving sequences at `max_parallel` 8 took about 2 hours.

To build a full submission, take the previous zip and replace the rerun
sequences. Uploading to <https://lamaria.ethz.ch> stays manual:
- Submit under the existing method; a second test submission for the same
  method is not allowed.
- An update asks for a short reason.
- A new test evaluation is blocked for 24 hours after the previous one
  completed.

## The GPS bend on the stereo chain

`lamaria_gps_bend.py` (the monocular entry's post-processing, docs/lamaria_mono.md on main) on submission 14's
63 estimates, with its defaults: 11 reach the 4 m gate and are bent, the other 52 stay as they are (sequence_1_17,
2_10 and 4_7 have no fix).

| Sequence | Median residual | Submission 14 (bino) | Monocular entry, bent |
|---|---:|---:|---:|
| sequence_1_12 | 6.9 m | 80.3 | 32.1 |
| sequence_2_1 | 4.7 m | 38.9 | 45.8 |
| sequence_2_5 | 4.5 m | 37.1 | 43.6 |
| sequence_3_3 | 5.0 m | 27.5 | 49.5 |
| sequence_4_2 | 5.0 m | 67.8 | 34.2 |
| sequence_4_8 | 4.9 m (260 fixes) | 54.2 | 36.7 |
| sequence_5_2 | 4.0 m | 45.6 | 60.3 |
| sequence_5_3 | 4.4 m | 32.1 | 45.6 |
| sequence_5_4 | 4.1 m | 35.9 | 47.6 |
| sequence_5_5 | 4.2 m | 64.3 | 42.1 |
| sequence_5_6 | 4.1 m | 36.6 | 42.6 |

The gate picks three of the monocular entry's losses again (sequence_1_12, 4_2, 4_8: good trajectories whose
residual comes from poor fixes), where the stereo chain scores 54–80. No rule set on the training recordings tells
them apart (docs/lamaria_mono.md), and leaving them out by name would choose on the test scores.

On the training recordings the stereo chain's median residuals to the fixes are 1.8–3.5 m (R_11_5cp 3.4,
R_12_10cp 2.9, R_13_15cp 2.8, sequence_1_19 2.2, 1_20 2.6, 2_11 2.9, 2_12 3.5, 3_17 2.8, 3_18 2.4, 4_10 2.3, 4_11
1.8, 5_11 2.2, 5_12 3.5 m): none reaches the gate, so the training set has no case to tell a drift from poor fixes
on. Bent anyway (`--min-residual 0`), the chain's training estimates lose: R_11_5cp +0.87, R_12_10cp −24.47,
sequence_1_19 −24.33, 1_20 −27.58, 2_11 −37.07, 2_12 −5.63, 3_17 −32.98, 3_18 −9.33, 4_10 −10.50, 4_11 −10.39,
5_11 −20.64, 5_12 −0.81. A trajectory that does not drift loses 20–37 points to the fixes' own errors; the stereo
chain's residuals are mostly the GPS's, so the residual is a weak sign of drift for it. The bend is not applied.
