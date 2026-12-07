# Experiment log

A record of the method and of every change to the robot, the world, the reward and the
training setup. Each entry says what was tried and what happened, and whether it was kept.
Nothing is deleted: replaced code stays in the source as commented-out blocks tagged
`[FAILED]`, `[REPLACED]` or `[ORIGINAL]`, next to the current version.

Status tags used here and in the code:
- **WORKS:** verified good in training
- **FAILED:** tried and caused a problem; kept for the record
- **NEW:** added but not yet verified
- **SUPERSEDED:** still works, but no longer the main approach

---

## Methodology

**Goal (Phase 1).** Train a healthy quadruped to walk with a natural, dog-like gait. Train it
until it can cross the obstacle course to the finish line. Save that policy. It is the starting
point for Phase 2 (adaptation) and the "no adaptation" baseline. Then measure how much worse it
does with an injured leg.

**Robot.** Unitree Go1 robot dog from MuJoCo Menagerie: 12 position-controlled motors, 3 per
leg (hip abduction, thigh, calf).

**World** (`obstacle_course/course.py`):
- a flat, walled **training ring** (8 m radius, 6 m lap track)
- a walled **obstacle course** lane: rubble, hurdles, ramp, stairs, slalom gates, goal pad. A
  difficulty setting from 0 to 1 scales every obstacle.

**Training stages:**
1. **Ring.** Learn to walk: natural trot, steady speed, steering, turning away from walls.
2. **Course.** Continue from the ring policy. A curriculum raises obstacle difficulty from 0 to 1
   whenever the robot reliably makes progress.

**Algorithm.** PPO (Stable-Baselines3) with about 30 parallel simulations per run on Amarel
(Rutgers HPC), about 8,800 steps/s per run. Observation and reward are normalised (VecNormalize).
Runs checkpoint every 1M steps and resume automatically after preemption. Each setting is run
with 3 seeds.

**How results are judged.** Every reward change is checked by measurements and by video, not
just by the return. RL finds loopholes ("reward hacking"), so a high return can hide a bad gait.

| Measure | What a natural trot looks like |
|---|---|
| speed | about the 0.6 m/s target |
| trot match (feet follow the diagonal-trot clock) | > 0.8 (0.5 = chance) |
| feet on the ground | about 2 (one diagonal pair) |
| body contact rate (shins, knees, belly) | about 0 |
| falls | about 0 % |
| wall contacts | about 0 |

Every checkpoint review also saves pictures and videos for the presentation:
- contact sheets for all seeds
- for the best seed, a walking video and a head-on wall video (mp4 and gif)

They go in `docs/media/review_<steps>M_<date>/`, and PROGRESS_REPORT.md embeds them.

Training writes these to `progress.json` in each run folder. Every 5M steps,
`tools/push_progress.py` pushes them and the latest policy to `progress/` on GitHub.

**Rules for changes:**
1. Change one idea at a time when possible. Log it here before launching.
2. Keep failed settings, commented out with the reason.
3. Archive failed runs instead of deleting them (`obstacle_course/runs_archive/` on Amarel).

---

## Experiments

### E1: Ant-v5, SAC, default reward (flat ground). SUPERSEDED
- **Date:** 2026-11-16
- **Setup:** Gymnasium Ant-v5 with the standard reward. SAC, 3 seeds, 3M steps on Amarel `main`.
- **Result:** started walking. Seed 2 had an eval return of about 2,050 at 0.5M steps; seeds
  varied a lot. Snapshots are in `progress/phase1_sac_seed1`, `seed2`.
- **Why stopped:** the group wanted a realistic robot dog, not the spider-like Ant.

### E2: Go1 flat ground, SAC, "move forward, don't fall" reward. FAILED (gait)
- **Date:** 2026-11-16
- **Setup:** Go1 in Ant-v5. Reward = 2 × forward speed + alive − small action, drift and tilt
  penalties.
- **Result:** walked fast early (0.73 m/s, no falls at 150k steps). Trot match stayed at 0.51,
  which is chance.
- **Lesson:** a speed reward alone does not give a natural gait. The policy needs an explicit
  gait signal (a clock) and a gait reward.
- **Where:** commented summary at the top of `Go1Control` history in `injury_wrapper.py`.

### E3: Go1 flat ground, SAC, trot-shaped reward (A: base, B: trot weight ×2). SUPERSEDED
- **Date:** 2026-11-16
- **Setup:**
  - Gait clock in the observation.
  - Rewards: track 0.8 m/s, trot match, swing foot clearance.
  - Penalties: slip, height, tilt, bounce, body contact, torque.
  - Two versions: A (3 seeds) and B with stronger trot and clearance weights (2 seeds).
- **Result:** cancelled early, at about 0.1–0.2M steps. SAC was too slow for the obstacle course:
  about 150 steps/s, so 50M+ steps would take about 4 days.
- **Lesson:** use PPO with many parallel simulations, which is the standard for legged robots.

### E4: World with the Go1 in the obstacle course, plus a training ring. WORKS
- **Date:** 2026-11-16
- **Change:** attached the Menagerie Go1 into the original course world. Added a walled flat ring
  beside the course and closed the course lane at both ends.
- **Ring size:**
  - First version: 4 m radius, 2.5 m track. **REPLACED:** a 16 m lap meant constant tight turning.
  - Now: 8 m radius, 6 m track (38 m lap).
- **Verified:** the Go1 stands still for a full 30 s episode on the course and in the ring. A
  paralysed front-right leg makes it fall in about 1.3 s.

### E5: Wall awareness. NEW
- **Date:** 2026-11-16
- **Change:**
  - Sensing: 9 horizontal range rays (−90° to +90°, 3 m) and a "touching a wall" flag in the
    observation.
  - Penalties: `wall_contact` −2 and `wall_proximity` −1 (inside 0.4 m).
  - Practice: 25 % of spawns face a random direction, often into a wall.
- **Verified in a unit test:** at 0.3 m from the wall the rays read 0.30–0.39 m, and driving the
  dog into the wall sets the flag and the penalty.
- **Still to verify:** that trained policies turn away and keep walking.

### E6: Ring v1, PPO. FAILED (reward hack: sprinting and bounding)
- **Media:** `docs/media/e6_ring_v1_sprinting/` (walk.gif / walk.mp4: the bounding gait)
- **Date:** 2026-11-16
- **Run:** Amarel job 63980991, 3 seeds. Archived on Amarel as
  `obstacle_course/runs_archive/ring_v1_sprinting_seed*`.
- **Reward:** the original course reward (progress 2.0 uncapped, velocity tracking 1.0 with
  σ² = 0.25), plus trot 1.0, foot clearance 0.5, collision −1, and a +10 bonus per lap.
- **Result at 7.4M steps (16 min):**

  | | Target | Measured |
  |---|---|---|
  | speed | 0.6 m/s | 2.2–3.0 m/s |
  | distance | — | 85–121 m per 30 s episode |
  | feet on the ground | ~2 | ~1.1 (bounding) |
  | trot match | > 0.8 | 0.52 |
  | shin contact | ~0 | ~30 % of steps (FR and RR calves) |
  | falls | ~0 % | 11–14 % |

  Video frames showed a hunched, bounding gallop.
- **Cause:**
  - Progress paid for every extra metre, so 3 m/s earned 5× the reward of 0.6 m/s.
  - The lap bonus could only be earned by sprinting: a lap takes about 63 s at 0.6 m/s, but
    episodes last 30 s.
  - Speed tracking (maximum 1.0 per second) was too weak to compete.
- **Lesson:** every distance-based reward must be capped at the target speed. Bonuses must be
  reachable at the intended pace.

### E7: Ring v2, PPO, capped progress and stronger trot. NEW (running)
- **Date:** 2026-11-16
- **Run:** Amarel job 63981178, 3 seeds, 40M steps (about 75 min).
- **Changes from E6:**

  | Setting | E6 | E7 |
  |---|---|---|
  | progress | uncapped | capped at 0.6 m/s |
  | lap bonus | +10 per lap | none (laps logged only) |
  | velocity tracking | weight 1.0, σ² = 0.25 | weight 2.0, σ² = 0.1 |
  | trot | 1.0 | 2.0 |
  | collision (shins, knees, belly) | −1 | −2 |

- **Expected reward per second:**
  - natural trot at 0.6 m/s: about 6.7
  - standing still: about 2
  - sprinting at 3 m/s: about 3
- **Interim result at 5M steps:** WORKS for gait.
  - Seeds 1 and 2: 0.51–0.55 m/s, trot match 0.84–0.87, about 2 feet down, no falls.
  - Still failing: shin contact 11–12 % and the wall test (0–17 %). The dog stops before the wall
    but does not turn.
  - Seed 0 is behind (0.12 m/s).
  - Details: PROGRESS_REPORT.md, report 1.
- **Result at 10–14M steps:** WORKS for natural walking on all 3 seeds.
  - 0.60–0.62 m/s, trot match 0.97–0.98, shin contact 0.2–0.3 %, no falls.
  - Walls: the dog never touches the wall (it stops about 1 m short). Turning away is emerging
    without reward changes (seed 2: 67 %; seeds 0 and 1: 33 % and 17 %, each favouring one turn
    direction).
  - Details: PROGRESS_REPORT.md, report 2.
- **Result at 16–21M steps:**
  - Walking near perfect: trot match 0.99–1.00, 2.0 feet down, 0.58–0.60 m/s, shin contact
    < 0.5 %, no falls.
  - Walls unstable: the per-seed pass rate swaps between checkpoints (seed 0 33→17 %, seed 1
    17→67 %, seed 2 67→17 %). It never touches the wall.
  - Details: PROGRESS_REPORT.md, report 3.
- **Result at 21–27M steps:**
  - Walking still perfect (trot 0.99–1.00).
  - Walls regressing: 17/0/17 %. The policies converged on "stop at the wall and trot in place".
  - Track error: seeds 0 and 1 at 1.0–1.1 m (off the line); seed 2 at 0.23 m.
  - Lesson: indirect rewards (heading +0.5) are not enough to learn turning around. A safe
    "wait" behaviour that keeps the dense trot and alive rewards beats it. E8 adds a direct
    turning payoff.
  - Details: PROGRESS_REPORT.md, report 4.
- **Result at 34–40M steps:**
  - **Seed 0 at 34M is the first all-goals policy.** Walls 83 %, turning both ways, never touching
    the wall; walking perfect; track error 1.21 m. Saved to
    `progress/milestones/e7_seed0_34M_all_six_goals/`.
  - Seed 1 final (40M): walking perfect, walls 17 %, track error 1.17 m.
  - Seed 2 final (40M): walking slipped (shin contact 10 %, 0.48 m/s); walls 17 %.
  - **Status: WORKS for walking. Walls inconsistent across seeds and checkpoints.**
  - Lessons:
    - Wall skill drifts in and out without a direct reward.
    - Long training can erode a good gait.
    - Keep milestone snapshots.

### E8: Ring continuation with an explicit turn reward. RUNNING (Amarel job 63982746, from E7 seed 1 final, 40M → 60M)
- **Final (60M):** walls 17–50 %, crab 12–15°, track error 0.07–0.10 m. SUPERSEDED by E9.
- **At 50M: FAILED for walls.**
  - Wall pass rate 0 % on every run. The dog freezes facing the wall.
  - Cause: the −1 side of `turn_to_route` punished the yaw wobble of trotting in place, so
    standing still became optimal.
  - Kept from E8: `track_following` WORKS (track error 0.08–0.11 m). Roll and pitch now pass
    (≤ 1.7°). Crab 25–27° (still fails).
  - Lesson: never penalise "turning the wrong way" with a signed rate. Use potential-based
    progress, where oscillation nets zero.
- **At 45M:**
  - **Track error fell from 1.2 m to 0.1–0.3 m:** `track_following` WORKS.
  - Walls 0–33 %, not improved yet.
  - Walking still perfect.
- **Why:** in E7 the wall turning is unstable. Turning is only rewarded indirectly (heading +0.5)
  and only practised in 25 % of episodes.
- **Change** (one idea plus more practice of it):
  - new `turn_to_route` reward, weight 1.0. When the dog faces more than 45° away from the route,
    it earns clip(yaw rate × sign(heading error), −1, 1): positive for turning toward the route,
    negative for turning away.
  - turn-practice spawns 25 % → 40 %.
  - new `track_following` reward, weight 1.0 (ring only): exp(−d² / 0.25), where d is the
    distance from the yellow track line. Added after the group noticed later policies walking
    off the line. Measured on the newest checkpoints: seeds 0 and 1 (18M, 23M) walk 1.1–1.4 m
    *outside* the line, while seed 2 (24M) stays within 0.4 m. Nothing in E7 rewarded staying
    on the line (steering aims at a point ahead on the line, but walking a slightly bigger circle
    costs nothing). This is a second idea in the same continuation; it is logged separately so
    its effect can be judged with the track-error metric.
- **How:** continue from the best E7 final policy (`train.py --init-from ... --reward-weights
  '{"turn_to_route": 1.0, "track_following": 1.0}' --turn-practice 0.4`). No restart from scratch.
- **Success:** wall pass rate ≥ 80 % with all walking goals still passing.

### H1: Hardware for RL training (CPU vs GPU on Amarel). DECIDED: keep 32 CPU cores
- **Date:** 2026-11-16
- **Question:** which Amarel node type trains fastest?
- **Setup:** the same 2M-step ring PPO run (`amarel/bench.slurm`) on different nodes.
- **Result:**

  | Setup | Speed | Time for 2M steps |
  |---|---|---|
  | 32 CPU cores, 2 update threads (current) | 8,924 steps/s | 227 s |
  | 64 CPU cores, 2 update threads | 8,905 steps/s | 228 s |

- **Finding:** doubling the cores gave no gain. The bottleneck is the PPO network-update phase
  (2 torch threads), not the physics simulation.
- **Not tested:** more update threads (16 or 32) and 1 GPU + 32 cores. These were cancelled and
  the setup left as is, at the group's request. The GPU environment `rlq-gpu` exists on Amarel
  if this is revisited.
- **Decision:** keep 32-core CPU nodes (`amarel/ring_ppo.slurm`). Training takes about 75–90 min
  per 40M-step run.

### E9: Natural posture + potential-based turning. WORKS (Amarel job 63983152, from E7 milestone 34M → 54M)
- **Result at 38–39M (4–5M steps in): every goal passes on all 3 seeds.**
  - crab 0.1–0.5° (from 31°), walls 83–100 %, roll 0.2–0.4°, pitch 3.1–3.3°
  - trot 0.97–0.98, 0.62–0.63 m/s, track error 0.28–0.50 m
  - Milestone 2: `progress/milestones/e9_seed2_39M_all_nine_goals/`.
  - **At 41–44M:** posture holds on all seeds (crab 0.2–0.3°). Walls drift: seed 0 100 → 67 %,
    seed 1 83 → 100 %, seed 2 100 → 0 %. Seed 2 turns away, then stands still. The wall skill
    is still not stable across checkpoints (same as E7). Candidate E10: wall-test-like spawns
    plus a "keep moving" term.
  - **At 46–50M:** walls 100 / 17 / 0 %, and seed 0 falls in 20 % of walking episodes. Posture
    still holds. This triggered E10.
  - **Finals (54M):** walls 67 % on all seeds, crab 0.1–0.7°, no falls. SUPERSEDED by E10.
  - What worked:
    - the alignment reward plus the lateral-velocity penalty (anti-crab)
    - potential-based heading progress (no freezing)
    - the closer look-ahead
    - starting from the wall-capable milestone
- **Updated plan:** E9 starts from the E7 milestone (walls 83 %), not from E8, which froze at
  walls. `turn_to_route` is replaced by `heading_progress` (potential-based, 0.5).
- **Date:** 2026-11-16
- **Why:** the group saw the walk looked slanted and unnatural.
- **Measured:** every E7 policy crabs about 30° (body turned away from the direction of travel,
  0.4 m/s sideways), with pitch up to 5–6°. This was present from the first walking policies.
- **Causes:**
  - no reward term on body direction
  - the ring steering target sits about 17° inward of travel, and the heading reward pulls the
    body toward it
  - the tilt penalty is too weak for small angles
- **New standing goals** (in `evaluate_policy.py`): crab ≤ 10°, roll ≤ 3°, pitch ≤ 4°.
- **Change:**
  - `body_alignment` +1.5: exp(−crab² / (2 × 10°²))
  - `lateral_velocity` −2.0: body-frame sideways speed²
  - `orientation` −1 → −30
  - `--ring-lookahead` 0.6 → 0.25 rad
  - keeps the E8 changes
- **How:** continue from the best E8 final policy (`amarel/ring_e9.slurm`), 3 seeds, to 80M.
- **Also fixed before E9:** continuation runs ignored `--seed` (E8 seeds 1 and 2 identical).
  `train.py` now re-seeds after loading.

### Note on E8 (bug)
E8 seeds 1 and 2 are identical runs: PPO.load restored the saved seed. E8 is effectively 2
independent runs, not 3. It was left running (no-restart rule).

### E10: Practise the exact wall situation. WORKS: STAGE 1 COMPLETE (Amarel job 63983457, from milestone 2 at 39M → 59M)
- **Date:** 2026-11-16
- **Why:** E9 walls drifted. At 46–50M: seed 0 100 %, seed 1 17 %, seed 2 0 %.
  - Trap: turning right at the wall leaves the dog facing backwards along the route, where it
    stands still.
  - The decision at the wall is rarely practised: turn-practice spawns face random directions.
- **Change (one idea):** `--wall-spawn 0.5`, so about 30 % of all episodes start 0.8–1.2 m from
  the ring wall, facing it within ±60°. All E9 rewards are unchanged.
- **Success:** walls ≥ 80 % on all seeds at consecutive reviews (stable), all other goals passing.
- **At 44–46M (first review):** all 3 seeds pass all 9 goals, with walls 100 % on every seed and
  crab 1.0–1.6°. Stability check pending at the next review.
- **At 50–52M (second review): STABLE. WORKS.**
  - All seeds still pass all 9 goals (walls 100 / 100 / 83 %).
  - **Stage 1 complete.** Final policy = milestone 3:
    `progress/milestones/e10_seed1_51M_stage1_final/`
    - walls 100 %, crab 0.1°, roll 0.3°, pitch 2.3°, trot 0.985, 0.59 m/s
    - shin contact 0.6 %, no falls, track error 0.14 m
- **Late check (56–59M):** seeds 1 and 2 still pass everything. Seed 0's final eroded (shin
  contact 18.6 %, 0.48 m/s). Lesson confirmed: select policies by evaluation (milestones), not by
  the last checkpoint.

### E11: Leg posture + uniform steps. RUNNING (Amarel job 63984256, milestone 3 at 51M → 66M)
- **Date:** 2026-11-16
- **Why:** the group saw slanted legs and uneven cadence.
- **Measured on milestone 3:**
  - stance feet 5–17 cm outside and 5–18 cm behind the hips
  - rear-left hip splayed 18°
  - step heights 15.5 / 10.0 / 9.3 / 6.5 cm, all steps timed exactly to the 0.5 s clock
- **New goals:** sideways foot offset ≤ 5 cm, fore-aft ≤ 8 cm, step-height spread ≤ 20 %.
  Milestone 3 scores 5.0 / 11.3 / 87 %.
- **Change** (E10 rewards plus three terms):
  - `foot_placement` −10 (stance feet vs the standing-pose position under the hip)
  - `hip_abduction` −2
  - `swing_shape` 1.0 (shared lift curve 8 cm × sin(π × swing progress))

- **E11 at 55–57M (4–6M in):** WEAK. fore-aft 8.2–10.2 cm, spread 66–78 %, FR still lifts
  14–15 cm. Walls 67–100 %, crab ≤ 0.7°. The terms are too small relative to the total reward.

### E12: Stronger leg-posture weights. RUNNING (Amarel job 63984516, milestone 3 at 51M → 66M, parallel to E11)
- **Change vs E11:** `foot_placement` −40, `hip_abduction` −6, `swing_shape` 3.0. Everything
  else is identical, so this is a clean comparison of the weights.

- **E12 at 55M (4M in):** WORKS for foot placement on 2 of 3 seeds (fore-aft 6.9–7.3 cm, sideways
  3.5–3.6 cm, walls 100 %). Step spread still 58–69 %: the FR leg alone lifts 13–15 cm.
  - Lesson: a bell-curve tracking reward has no gradient far from target. Pair it with a
    penalty that keeps growing.
- **E11 at 62–66M:** fore-aft 8.0–9.9 cm, spread 25–62 %. Seed 0's final falls 40 %.

### E13: Swing-overshoot penalty. RUNNING (Amarel job 63984883, from E12 seed 2 at 55M → 70M)
- **Change vs E12:** `swing_overshoot` −1000: sum of max(0, lift − 10 cm)² over the feet. It keeps
  growing (about 1.25/s at 15 cm) where `swing_shape` has no gradient.

- **E12 at 62–63M:** seeds 0 and 1 pass all 12 goals (fore-aft 5.1 cm, spread 11–13 %). The FR
  high-step faded with more training. Seed 2 falls 20 %.
- **E13 at 60–63M: WORKS.** Step spread 6–8 % on every seed. Seed 2 at 63M passes all 12 goals
  (fore-aft 4.3 cm, splay 2.2 cm, spread 6 %, walls 100 %, roll 0.8°, pitch 0.6°). Seed 1 falls
  40 %. Stability check pending.

- **Stability review (65–69M):** all 6 E12/E13 runs pass all 12 goals. **Milestone 4 = E12 seed 1
  final (66M)**, `progress/milestones/e12_seed1_66M_final_walking/` (passed at two consecutive
  reviews). **Walking stage COMPLETE.**

### C1: Stage 2, obstacle course (healthy robot). RUNNING (Amarel job 63985544, from milestone 4 at 66M → 126M)
- **First review (67–68M, difficulty 0):**
  - Clears rubble and hurdles (9.5 m) in most runs from the start (baseline 0.1 m).
  - Stops at x ≈ 9.2–9.5 m, before the ramp: turns 45° and stands. Not touching a wall.
  - Gait degraded on the course (roll/pitch 8–12°, shin contact 22–32 %).
  - Distance per episode 3.4 m (< 5 m threshold), difficulty 0.
  - Candidate tweak if it persists: pre-ramp and pre-stairs spawns.
- **At 70M (4–5M in):** still stuck at the ramp foot in every run. Rubble and hurdles reliable (no
  falls). Gait on the course: trot 0.66, shin contact 24 %, roll/pitch up to 8–9°.

### C2: Course with run-up spawns (bug fix). RUNNING (Amarel job 63985737, from C1 seed 1 at 70M → 130M)
- **Bug (original course code):** spawn = section start + 0.8 m put ramp and stairs spawns *on*
  the obstacle (10.0 vs ramp foot 9.6; 15.0 vs first step 14.6). Stepping onto them from flat
  ground was never trained.
- **Change (one idea):** `--spawn-offset 0.15`. All feet are on the flat run-up before each
  obstacle (verified). Rewards are unchanged from C1.
- **At 76–80M:** C1 and C2 all stop at x = 9.61–9.69 m (ramp foot). Spawns alone did not help.
  - Investigation (see PROGRESS_REPORT report 21) ruled out: ramp geometry, reward balance
    (walking 6.3/s vs stuck 2.5/s), determinism, observation saturation and action saturation.
  - **Root cause: exploration collapse** (log std about −2.8, i.e. ±0.06; `ent_coef` was 0).

### C3: Exploration reset. RUNNING (Amarel job 63986078, from C2 seed 1 at 86M → 140M)
- **Change:** `--reset-log-std -1.2` (noise about ±0.3) and `--ent-coef 0.002`. Everything else as C2.
- **Note:** the init file is named `c2s1_78M.zip` on Amarel but is the 86M checkpoint (the newest at
  copy time).
- **Lesson:** with `ent_coef = 0`, long PPO training makes the policy nearly deterministic. New
  skills in a later stage need exploration restored.
- **At 89M (3M in):**
  - Training falls 100 % → 18–27 % after the reset; goal reached in 12–14 % of training
    episodes.
  - Course from the start: 9.8–10.1 m. It now steps onto the ramp (C1/C2 stuck at 9.6–9.7).
  - log std about −1.28 (holding).
- **At 90M: FIRST COURSE COMPLETION.**
  - C3 seed 1 reaches the goal from the start 3/3 (44.7–55.5 s, no falls) at difficulty 0.
  - Milestone: `progress/milestones/c3_seed1_90M_first_course_completion/`.
  - Gait on the course: crab 2.4°, roll/pitch ≤ 1.5°, feet under hips ✅. Shin contact 46 % and
    step spread 93 % ❌.
  - Curriculum advanced to difficulty 0.2.
  - C1/C2 mostly still stuck (C2 seeds 1–2 reach 10.3–10.9 m).
  - **The exploration reset was decisive.**
- **At 100M:**
  - C3 curriculum at 0.3.
  - C3 seed 1: goal 1/3 at its difficulty; it falls at the first stair in 2/3.
  - Seeds 0 and 2 stall on the steeper ramp.
  - Shin contact rising to 49–62 %; training falls 18–30 %.
  - No change yet (curriculum dip). Candidate: course-gait tweak (obstacle swing height, or a
    shin-edge collision penalty).
- **At 111M:**
  - Difficulty 0.3–0.4. Seed 0 reaches the stairs 3/3 (14.9–17.3 m) but stalls or falls.
  - No completions; shin contact 46–66 %. This triggered C4.

### C4: Course gait for obstacles. RUNNING (Amarel job 63986196, from C3 seed 0 at 111M → 170M)
- **Changes:** `--swing-height 0.10` (8 → 10 cm) and `collision` −2 → −4. Ent 0.002 kept, no reset.
- **Note:** the curriculum restarted at 0 (job default); `DIFF` was added for future continuations.
- **At 115–124M:**
  - C4 re-climbed to difficulty 0.4. Evaluation stalls at the rubble end, the upper ramp or the
    first stair; random actions stall too (10.4–10.9 m).
  - Trace: the dog slides backwards on the 9° ramp (speed +0.45 / −0.65 m/s).

### BUG: Contact friction (affects E1–E13 and C1–C4)
- **Cause:** the E4 merge copied the course's pyramidal cone / impratio 1 into the Go1 spec,
  overriding the Menagerie elliptic / impratio 100.
- **Measured:** a Go1 standing on the 9° ramp slides 56 cm in 3 s (pyramidal) vs 3.5 cm then
  stable (elliptic). Same sim speed.
- **Fix:** `friction_model` option (course.py, env, train, evaluate); `elliptic` from C5 on.
  The default is kept as `pyramidal` so running jobs stay consistent. The old line is kept with a
  `[FAILED]` note in `course.py`.
- **Impact:** walking results are on flat ground and effectively unaffected. Course climbing was
  blocked by it.

### C5: Realistic friction. RUNNING (Amarel job 63987102, from C4 seed 1 at 124M → 190M)
- **Changes:** `--friction-model elliptic`, curriculum starting at `DIFF=0.4`. Otherwise as C4.
- **At 131–135M (about 7M in):** still stalls about 10.75 m (upper ramp). Shin contact 63–78 %,
  crab 19–26°. Pitch only 1.5–2.6° on a 9° ramp: the body is held level.

### C6: Terrain-relative body tilt. RUNNING (Amarel job 63987272, from C5 seed 1 at 135M → 195M)
- **Cause:** E9's `orientation` penalty (−30) is relative to gravity. On slopes it forces a
  horizontal body (front legs long, rear legs crouched), so rear shins hit the ramp and calf
  motors saturate.
- **Change (one idea):** `--terrain-relative-tilt`. Penalise roll² + (pitch − ground pitch)², with
  the ground pitch from heights ±0.3 m along the heading. Verified 0 for "parallel to ground" on
  up, flat and down slopes.
- Everything else as C5.
- **At 141–148M:** crab back under 10° (2–8°). Still stalls at 10.74–10.86 m (upper 9° ramp) like
  C3–C5.
  - Trace: rocking ±0.5 m/s per half-stride. Geometry, friction, motor load, reward balance and
    exploration all checked and fine.

### C7: Per-section curriculum. RUNNING (Amarel job 63987554, from C6 seed 1 at 149M → 209M)
- **Why:**
  - The global curriculum (+0.1 when mean distance > 5 m) stalled at 0.4 for 35M steps. The ramp
    alone froze every section.
  - 8° → 9° was too big a step.
- **Change:** `--section-curriculum`.
  - Separate difficulty per section; ±0.05 by clear rate over the last 100 attempts (≥ 60 % up,
    < 20 % down).
  - `course.course_xml` accepts a per-section dict.
  - The env reports `section_results` at episode end; evaluation accepts a JSON difficulty.
- Otherwise as C6.
- **At about 152–155M:**
  - Section levels: rubble/hurdles 0.6–0.75 ↑, slalom 0.45–0.5, ramp 0.05–0.2 ↓ (clear 0–13 %),
    stairs 0.15–0.25 ↓ (clear 0–5 %).
  - Trace: stalls 0.5 m below the crest even at 5.5°.

### FINDING: Wrong parent branch for C4–C7
- C4 continued from C3 seed 0 (chosen because it "reached the stairs" at the 111M review). It
  never mastered the ramp.
- C3 seed 1 final (140M) clears the ramp at 5/7/9° (2/2 each with slippery physics; with
  realistic friction 2/2, 2/2, 1/2). It reaches the goal at difficulty 0.3, and gets past the 15°
  ramp at difficulty 1.0 once.
- Lesson: choose continuation parents by targeted skill tests.

### C8: Climbing lineage + verified fixes. RUNNING (Amarel job 63987675, from C3 seed 1 final at 140M → 210M)
- **Fixes applied:** elliptic friction, terrain-relative tilt, section curriculum (start 0.3).
- **Not applied:** C4's swing 0.10 and collision −4.
- Ent 0.002, run-up spawns.
- **At about 148–152M (8–12M in): WORKS.**
  - Seed 0 levels: hurdles, ramp and slalom 1.0; rubble 0.75–0.85; stairs 0.5–0.55.
  - From the start at those levels: goal 1/3 in 55.2 s.
  - Milestone: `progress/milestones/c8_seed0_152M_full_ramp_hurdles_slalom/`.
  - Remaining issues: rubble-entrance stalls, stairs height, shin contact about 72 %.
- **At 161–169M:** rubble, hurdles and slalom 1.0 on all seeds. Ramp 0.25–0.7 (oscillating),
  stairs 0.15–0.45.
  - **Eval fix:** course test over 6 rubble layouts (one fixed layout was misleading: the same
    policy reached the goal on layout 3 and fell early on 0 and 2).
  - Reviews evaluate only active prefixes (`runs/_active_prefixes.json` = `["course_c8"]`).
- **At 160–171M (6-layout test):** seed 1 reaches the slalom 2/6 and the stairs 3/6, no falls.
  - With 120 s: rubble about 7 s, hurdles about 15 s, then the ramp takes 40–100 s or never
    crests (11.0 m). The ramp crest (11° at level 0.6) is the bottleneck.
  - Candidate C9: mid-ramp spawns.
- **At 165–182M:** the ramp level oscillates (e.g. seed 0: 0.3 → 1.0 → 0.45; seed 1: 0.7 → 0.2 →
  0.85). Course runs mostly stop at the crest. This triggered C9.

### C9: Mid-ramp spawns (crest practice). RUNNING (Amarel job 63988748, from C8 seed 1 at 182M → 242M)
- **Change (one idea):** `--ramp-spawn 0.25`, 25 % of spawns at x ∈ [10.0, 11.4] on the ramp,
  pitched to the slope. They are not counted as ramp attempts by the section curriculum.
- **Start levels:** C8 seed 1's {rubble 1, hurdles 1, ramp 0.85, stairs 0.55, slalom 1}.
- **Infra:** `--difficulty` accepts JSON; the job script quotes `$DIFF` (the first launch failed
  on word-splitting).
- **At about 186–191M:** ramp level 0.85 → 0.45–0.6. Benchmark 0.5: seed 2 0/6 (crest stalls). No
  benefit yet.

### METHOD FIX: Course evaluation at a fixed benchmark
- At the curriculum frontier each section clears about 60 %, so a whole-course run succeeds about
  8 % by design. Reviews now evaluate course runs at a fixed `COURSE_BENCH` (0.5) over 6 layouts.
- **Ramp diagnosis:**
  - C8 seed 1 clears 5/7/9/11° ramps 3/3 from the run-up, and 19/20 from off-centre or yawed
    starts.
  - Crest stalls were frontier/variance effects.
- **C8 seed 1 at 193M on the benchmark:** goal 2/6 (39.6 s, 49.7 s); rubble stalls 3/6.
  Milestone `progress/milestones/c8_seed1_193M_bench05_2of6/`.

### C9 result: no benefit
- At about 193–195M on the benchmark: 0/6 on all seeds, mostly stalling at the ramp crest.
- Mid-ramp spawns did not transfer to cresting from a full climb. FAILED (kept as an option).

### C10: Weighted section practice. RUNNING (Amarel job 63989189, from C8 seed 1 at 195M → 255M)
- **Why:** on the benchmark, C8 seed 1 stops at the stairs 3/6 and the rubble 1/6.
- **Change (one idea):** `--section-weights {"stairs": 3, "rubble": 2}` (verified about 35 % stairs,
  20 % rubble spawns).
- Start levels: C8 seed 1's {rubble 1, hurdles 1, ramp 0.65, stairs 0.55, slalom 1}.
- **At 200–206M (5–10M in): WORKS (best line).**
  - Benchmark: seed 1 2/6 (55.2, 56.8 s), seed 2 1/6 (34.7 s), seed 0 0/6 → 3/18. C8 and C9:
    0/36.
  - Milestone: `progress/milestones/c10_seed1_200M_bench05_2of6/`.
  - Note: C8 seed 1 final (210M) fell to 0/6 (late drift).
- **At 205–214M review:** 0/18 (checkpoint variance).
- **Sweep of 54 checkpoints (196–218M):** max 2/6 (6 checkpoints), 1/6 ×7, 0/6 ×41.
  - Goals on every layout.
  - Non-goal stops: ramp 127, stairs 106, rubble 48.
  - Best checkpoints stop at the stairs (15.15 m): rear feet stub into the riser.

### TOOL: Checkpoint sweep
- `tools/checkpoint_sweep.py` + `amarel/sweep.slurm`: parallel benchmark evaluation of every k-th
  checkpoint (32 cores, about 10 min for 54 checkpoints).
- Use it to pick final policies (late drift and checkpoint variance make single reviews
  unreliable).

### C11: Feet-stumble penalty. RUNNING (Amarel job 63989827, from C10 seed 0 at 198M → 258M)
- **Change (one idea):** `feet_stumble` −1.0 (feet with |F_xy| > 2 |F_z| and > 1 N).
- Unit test: 0 on flat ground, 2 when front feet are pushed into the riser.
- First version subtracted the number of feet without contact (bug); fixed before launch.
- **At 200–207M (2–4M in): WORKS.**
  - Levels: ramp 0.7–0.95, stairs 0.6–0.75 (C10: 0.3–0.65 / 0.3–0.55). Stairs clear 51–58 %.
    Goal rate 30–33 %.
  - Benchmark: seed 2 2/6 (32.8 s, 50.1 s). 6/18 C11 runs reach the slalom.
  - New bottleneck: the slalom (possible stage-1 "stop at walls" habit). Training falls up to
    38–46 %.
  - Milestone: `progress/milestones/c11_seed2_200M_bench05_2of6/`.
- **At 206–212M:**
  - Seed 0 **3/6** (43.3/46.7/54.3 s); seeds 1–2 1/6 each → 5/18. Stops: stairs ×8, rubble ×3,
    slalom ×1.
  - Training falls 16–33 %.
  - Milestone: `progress/milestones/c11_seed0_212M_bench05_3of6/`.
  - Slalom tweak (C12) deferred: C11 is still improving.
- **Sweep of 65 checkpoints (199–225M, benchmark 0.5, 6 layouts):** 5/6 ×2, 4/6 ×15, 3/6 ×11,
  ≤ 2 ×37.
  - All seeds peaked at about 202–214M; seeds 0 and 1 collapsed to 0/6 after about 212–214M.
- **Validation on 12 layouts:**
  - C11 seed 2 at 214M: 9/12 at 0.5, 1/12 at 0.75, 0/12 at 1.0.
  - C11 seed 0 at 207M: 8/12, 2/12, 0/12.
- **STAGE 2 BENCHMARK MET** (≥ 67 % at 0.5).
  - Milestone: `progress/milestones/STAGE2_c11_seed2_214M_bench05_9of12/` (fastest crossing
    31.1 s).
  - Full difficulty not met: stops at the full stairs and the 15° ramp.

### C12: Lower learning rate for the full-difficulty push. RUNNING (Amarel job 63990557, from the stage-2 milestone at 214M → 274M)
- **Change (one idea):** `--learning-rate 1e-4` (from 3e-4), against the post-peak collapse.
- Curriculum starts at the milestone's levels {ramp 1.0, stairs 0.75, others 1.0}. Otherwise as
  C11.
- **At 220–228M:** benchmark 5/18 then 4/18 (best seed 2: 3/6, then 2/6). No collapse so far.
  11/14 failures stop at the stairs (15.1 m).

### C13: Terrain-aware swing lift. RUNNING (Amarel job 63991604, from C12 seed 2 at 232M → 292M)
- **Why:** `swing_shape` measured lift above the ground under the foot. Near a riser the old reading
  was 11.5 cm, but relative to the next step it was only 2.5 cm (48 % under 3 cm), so the reward
  fought `feet_stumble`.
- **Change (one idea):** `--terrain-aware-swing`. Swing lift = foot height − max(ground under foot,
  ground 12 cm ahead along the heading).
- Learning rate 1e-4; otherwise as C12.
- **At 235–237M (3–5M in):**
  - Seed 0 **4/6** (31.9–51.3 s), seed 1 2/6, seed 2 0/6 (stairs ×4).
  - Milestone: `progress/milestones/c13_seed0_237M_bench05_4of6/`. Sweep at 0.5/0.75/1.0
    pending.
- **At 240–246M:**
  - Results: seed 0 2/6, seed 1 1/6, seed 2 1/6. 13 of 18 runs stopped at the first stairs
    steps (x ≈ 15.15).
  - Training stairs clear rate 0.26–0.31 at stairs difficulty 0.65–0.7.
  - Peak-then-drop again, so pick by sweep. Next lever if flat: stair-step spawns /
    terrain-relative body height.
- **At 253M:**
  - Seed 0 **5/6** (stairs 5/5; one rubble stall), seed 1 1/6, seed 2 0/6.
  - Milestone: `progress/milestones/c13_seed0_253M_bench05_5of6/`.
  - Validation at 0.5/0.75/1.0 (12 layouts) and a full C13 sweep:
    `amarel/validate_c13.slurm`, job 63992889.
- **Validation result (12 layouts):**
  - Best 5/12 at 0.5, ≤ 1/12 at 0.75, 0/12 at 1.0. The 253M "5/6" scored 3/12.
  - **FAILED to beat the stage-2 milestone (9/12).**
  - Single 6-layout reviews are too noisy to pick policies; use validation.

### C14: Motion-gated gait rewards + double progress. RUNNING (Amarel job 63993445, from the stage-2 milestone C11 seed 2 at 214M → 274M)
- **Why (diagnosis, `tools/stall_diagnosis.py`):** at full difficulty the policy trots in place
  halfway up the 15° ramp. That earns +0.053/step vs +0.013/step for walking over rough
  ground.
  - trot, heading, foot_clearance, swing_shape and feet_air_time were paid at zero speed.
  - Orientation and collision costs only apply when moving.
  - Not slipping, not torque-limited (4 % saturation).
  - Stalling at any hard obstacle was a stable local optimum. This explains the plateau since
    C8.
- **Change:**
  - `--motion-gate 0.5`: the five gait terms are scaled by
    `clip(v_fwd / (0.5·target_speed), 0, 1)`.
  - `progress` 2 → 4 (still capped at target speed). With the gate alone the stall still paid
    +0.007 vs +0.003 walking.
- **Unchanged:** as C13 (terrain-aware swing, lr 1e-4, section weights stairs 3 / rubble 2,
  ent_coef 0.002, start difficulty ramp 0.85 / stairs 0.65 / others 1.0).
- **Success test:** validation (12 layouts) beats 9/12 at 0.5, and > 0/12 at 0.75 and 1.0,
  with the trot and posture goals intact.
- **At 222–227M (8–13M in):**
  - The curriculum reached **ramp 1.0 and stairs 1.0 on all seeds** within ~2M steps (stuck
    at ramp ≤ 0.95 / stairs ≤ 0.75 since C8).
  - Training goal rate 0.39–0.53 (was 0.15–0.25); speed 0.30–0.35 m/s (was 0.13).
  - Costs: fall rate 0.38–0.49 (was 0.20), trot 0.72–0.73 (was 0.82).
  - Benchmark 0.5: 4/6, 2/6, 4/6.
  - **Stall fix CONFIRMED in training.** Validation job 63994608 (`amarel/validate.slurm`,
    0.5/0.75/1.0 × 12 layouts).
- **Validation (job 63994608, 12 layouts):**
  - Seed 0 222M: **11/12 · 9/12 · 7/12** at 0.5 · 0.75 · 1.0.
  - Seed 1 226M: 8 · 7 · **9/12**. Seed 2 228M: 10 · 9 · 7.
  - **First full-difficulty crossings of the project. SUCCESS.**
  - New stage-2 milestone: `progress/milestones/STAGE2b_c14_seed0_222M_full_course_7of12/`.
  - Remaining full-difficulty failures, all checkpoints: stairs 53, rubble 51, slalom 25,
    hurdles 19, ramp 9.
  - Gait on the course: trot 0.71, contact 0.50, fore-aft 11 cm. A quality pass is needed.
  - Lesson: **a reward paid at zero speed creates a stall attractor.** One diagnosis
    (`tools/stall_diagnosis.py`) beat ~100M steps of curriculum and spawn tweaks (C8–C13).
- **At 230–240M:**
  - Benchmark 0.5: 4/6, 5/6, 4/6.
  - Training at full difficulty: goal 0.58–0.65, falls 0.28–0.36 (falling), stairs 0.76–0.80.

### METRIC BUG: "body contact" counted foot-adjacent calf grazes (affects all E and C runs)
- **Found by** `tools/contact_audit.py`: the Menagerie Go1 lower calf capsule ends ~1 cm from
  the foot sphere, ~3 mm above the ground with the foot planted.
- **Grazes** (calf contact < 4 cm from a foot): rubble 0.96, other sections ~0.2, stage-1 policy
  on flat ground 0.11.
- **Real shin/thigh/torso hits:** hurdles 0.11, stairs 0.01, else 0. Overall 0.4 %.
- **Fix:**
  - metric `shin_contact_rate` replaces the `body_contact_rate` goal; the old metric is kept and
    commented
  - env option `foot_graze_radius` (default 0 = old behaviour) excludes grazes from the
    collision penalty
  - env info `shin_contacts`

### C15: Ignore foot-adjacent calf grazes in the collision penalty. RUNNING (Amarel job 63995150, from STAGE2b milestone C14 seed 0 at 222M → 282M)
- **Why:**
  - The collision penalty charged ~−2.6/s for unavoidable grazes in rubble, the largest single
    reward term while walking there.
  - Rubble is the #2 full-difficulty failure.
  - The long fore-aft stance (11 cm) may be graze avoidance.
- **Change (one idea):** `--foot-graze-radius 0.04`. Everything else as C14, curriculum starting
  at 1.0.
- **Success test:**
  - validation at 1.0 > 7/12, fewer rubble failures
  - trot ≥ 0.75, fore-aft ≤ 8 cm, shin contact ≤ 0.05

### C16: Course-adaptive reward (group request). RUNNING (Amarel job 63995822, from STAGE2b milestone C14 seed 0 at 222M → 282M)
- **Why:**
  - Group feedback: the crossing looks aimless.
  - `tools/path_audit.py` on the stage-2 policy at 1.0: rubble 30.7 s/run with 70 % hesitation,
    32 % backing up and a path 3.3× the forward distance.
  - Hurdles and stairs: about a third hesitating, a fifth backing up.
  - Hind-knee bend −80 to −84° on every section (no adaptation).
  - Friction ruled out: μ 0.8/1.0, elliptic; no sliding in the ramp trace.
- **Changes (a package, by group decision; C15 = graze-only control):**
  - `--obstacle-style 0.25`: trot, swing_shape, swing_overshoot, foot_placement, hip_abduction,
    base_height, lin_vel_z and ang_vel_xy at ¼ weight for 2.2 ≤ x < 18.7.
  - `alive` −0.5 (time cost).
  - New `backward` term −2.0.
  - `feet_stumble` −3, `wall_proximity` −2.
  - `--foot-graze-radius 0.04`.
  - Section weights rubble 3 / stairs 3 / hurdles 2; ent_coef 0.003.
  - Curriculum from 1.0.
- **Success test:**
  - path audit: rubble < 10 s; hesitation and backing < 15 % per section; path ratio < 1.3;
    hind-knee adaptation
  - validation at 1.0 ≥ 7/12; shin contact ≤ 0.05; trot ≥ 0.75 on flat sections
- **At 225–228M (3–6M in), path audit of seed 0 vs baseline:**
  - rubble 17.0 s vs 30.7 s; backing up 12 % vs 32 %; path ratio 1.39 vs 3.29
  - stairs 3.7 s vs 6.6 s
  - hind knee −90° on the ramp vs −82° on flat ground: first per-section adaptation
  - Worse: ramp time 6.9 s, hurdle hesitation 35 %, slalom wall touches 1.8 %, training falls
    0.40–0.49.
  - Benchmark 0.5: 3/6, 4/6, 1/6.
- **C15 at 227–235M:**
  - Seed 1 **5/6, trot 0.761** (the first course policy to pass the trot goal).
  - Rubble 18.7 s, path ratio 1.54; stairs worse (12.5 s).
- **Finals (282M) / latest, benchmark 0.5:**
  - C16: seed 1 **6/6**, seed 0 5/6, seed 2 2/6 at 273M.
  - C15: seeds 0/1/2 3/6, 4/6, 4/6.
  - Training falls: C15 0.27–0.28, C16 0.39–0.47.
  - Validation job 64000968 (`results/validate_c15_c16.json`).
- **Validation result:**
  - C16 s1 281M **9/10/9**; C15 s2 239M 9/8/**12**; C16 s1 266M 9/11/8; C15 s0 248M 10/8/9
    (of 12 at 0.5/0.75/1.0).
  - **New course policy: C16 seed 1 at 281M** (`progress/milestones/STAGE2c_c16_seed1_281M_full_9of12/`).
- **Path audit vs baseline (rubble):** 16.0 s vs 30.7 s; backing up 10 % vs 32 %; path ratio
  1.36 vs 3.29.
- **Not met:**
  - per-section posture (hind-knee range ≤ 7°)
  - hesitation on hurdles and stairs 30–40 %
  - course gait: trot 0.72, crab 10.3°
- **Conclusion:** relaxing the style terms reduced aimless shuffling (PARTIAL SUCCESS) but did
  not by itself produce section-specific gaits.

### METHOD: cross-platform non-determinism
- The same checkpoint, layouts and seeds give different outcomes on Amarel (x86) vs the Mac
  (ARM): C16 s1 281M 5/6 vs 2/6 on layouts 0–5.
- Chaotic contact dynamics amplify floating-point differences.
- **Rule:** success rates only from many episodes on Amarel; local runs for videos and path
  shape.

### C17a / C17b: slower, longer stride + foot-level sensing (+ robustness in C17b). RUNNING (Amarel jobs 64147223 / 64147224, from C16 seed 1 at 281M → 341M)
- **Why (group review 2026-11-22 + path audit with cadence/stub counts):**
  - 12–15 touchdowns/s vs 8 expected; strides 10–20 cm on obstacles.
  - Foot stubs: 27/s on stairs, 2.2/s at hurdles.
  - The body-centred height scan cannot locate the feet relative to edges.
  - Brittle outcomes (report 52); no domain randomization.
- **Changes:**
  - `--gait-period 0.7` (was 0.5), `--target-speed 0.5` (was 0.6).
  - `--foot-scan`: +16 obs; network expanded with zero-weight columns by `tools/expand_obs.py`,
    actions identical at start.
  - C17b adds `--randomize`: friction ×U(0.7, 1.3), torso payload U(−0.5, 1.5) kg, motor
    strength ×U(0.9, 1.1), 0.3 m/s shove every 150–300 steps.
  - Otherwise C16 settings.
- **Evaluation tools** now read `gait_period`, `target_speed` and `foot_scan` from the run config.
- **Success test:**
  - flat touchdowns ≤ 7/s; strides ≥ 30 cm on flat ground, ≥ 25 cm at hurdles
  - hurdle stubs < 0.5/s, stair stubs < 5/s; hesitation and backing < 15 %
  - validation at 1.0 ≥ 9/12

### C18: Soft, damped joints by schedule (+ all of C17b). RUNNING (Amarel job 64147596, from C16 seed 1 at 281M, foot-scan-expanded → 351M)
- **Why:**
  - The Menagerie Go1 actuators are kp 100, kd 0 (passive damping 1–2).
  - Gain test on the course policy: touchdowns 12.7/s at kp 100 vs 9.5 at kp 50 and 6.5 at
    kp 35, but the policy falls at kp ≤ 50 because it was trained stiff.
  - Real Go1 walking controllers use kp 20–40, kd 0.5–1.
- **Change:** `--pd-schedule 281e6,30e6,100,40,0,1.0`.
  - `PDScheduleCallback` calls `env.set_pd()` each rollout.
  - The gains survive model rebuilds.
  - Randomization multiplies them ×0.9–1.1.
- **Evaluation:** tools use `pd_for(cfg, checkpoint)` to apply the matching gains.
- **Success test:** the C17 tests, plus touchdowns ≤ 7/s and visibly smoother legs in the viewer.

### C17 / C18 result (training finished 2026-11-22, reviewed 2026-12-05)
- **Training (last progress row):**
  - C17a s0: falls 0.76, ramp/stairs curriculum fell back to 0.6/0.75.
  - C17b s0–s2: falls 0.59–0.71, ramp 0.5–0.65, stairs 0.6.
  - C18 s0–s2: falls 0.28–0.42, every section back at 1.0, trot match 0.72–0.73.
- **Validation of C18** (Amarel job 64844667, every 5th checkpoint from 335M, 12 layouts; `results/validate_c18.json` on Amarel):
  - best at 0.5: seed 1 350M (final) **7/12**; best at 0.75: seed 0 350M 7/12
  - full difficulty: **0–3/12** on every checkpoint (C16 seed 1 281M: 9/12)
- **Cadence:** drill-ring test of C18 seed 1 final (below): 7–9 touchdowns/s (C16: 12–15/s).
- **Conclusion:** the softer joints and slower cycle cut the tapping, as intended (PARTIAL
  SUCCESS). Full-difficulty crossings collapsed, because the obstacles come up too rarely in a
  course episode for the policy to relearn them with the new body. C17a/C17b
  without the soft joints were worse (SUPERSEDED by C18).

### D1: Obstacle drill rings (group request). DONE at 411M (Amarel job 64845535, from C18 seed 1 final at 351M). FAILED on the course (validation job 64849317)
- **Why (group review 2026-12-05):**
  - The robot crosses the course with quick, tiny, seemingly random steps and stumbles over
    obstacles. It does not read the terrain, pick the right steps or avoid walls by sensing.
  - Proposal: give every obstacle its own training ring outside the course, the way the walking
    ring taught walls (E10: practise the exact situation).
- **Diagnosis:**
  - On the course each obstacle type appears 1–3 times per 60 s episode, always at the same place
    and size (only the rubble layout varies).
  - The policy can memorise "the course" instead of reacting to what its sensors show.
  - Drill test of C18 s1 final, outside the course (4 episodes × 40 s, run-up spawns; `progress/audits/drill_eval_c18s1_351M_baseline.json`):

    | drill ring | level 0.7: passed / falls / stubs/s | level 1.0: passed / falls / stubs/s |
    |---|---|---|
    | rubble | 70 % / 0 of 4 / 1.6 | **20 %** / 1 of 4 / **10.1** (speed 0.11 m/s) |
    | hurdles | 92 % / 2 of 4 / 1.8 | 93 % / 0 of 4 / 2.4 |
    | ramp | 75 % / 1 of 4 / 0.6 | 73 % / 1 of 4 / 2.1 |
    | stairs | 64 % / 0 of 4 / 4.7 | 67 % / 1 of 4 / 3.8 |
    | slalom | 71 % / **4 of 4** / 3.1 | 60 % / 2 of 4 / 1.4 |

    ("passed" = share of obstacles reached that were crossed.) The course policy fails on
    obstacles it has not memorised. Slalom: it weaves past 2–4 barriers, then clips one and tips.
- **Drill rings** (`course.drill_xml`, `course.build_drill_model`; pictures in `docs/media/d1_drills/`):
  - Same 6 m track circle as the walking ring (38 m lap, counter-clockwise) plus an inner wall, so
    the lane is 3 m wide like the course and cannot be skipped by cutting across.
  - One obstacle type per ring, placed beside the course:
    - rubble: 3 m fields, 5–6 per lap
    - hurdles: single bars 1–3 m apart, ~16 per lap
    - ramp: up / plateau / down, 5 per lap
    - stairs: 2–4 steps up and down, 7 per lap
    - slalom: barriers from alternating walls 1.1–2 m apart, ~20 per lap
  - Each obstacle's size is drawn from 0.6–1.15 × the ring's level (course formulas). At level 1
    the drills include obstacles 15 % larger than the hardest course ones.
  - Each env builds a new random layout every 4 episodes. Drill layouts are seeded per training
    seed and env.
  - Spawns: 0.5–1.0 m run-up before a random obstacle, facing along the lane. 10 % face up to
    ±90° off the lane.
  - Steering target: a point 0.25 rad ahead on the track circle (E9 setting). It does not weave
    round slalom barriers, so the robot has to use its wall lidar to get past them.
  - Only the drill world is compiled for a drill env (no course, no walking ring), which keeps
    the ray casts fast: ~600 steps/s vs ~490 on the course.
- **Training (`amarel/drill_ppo.slurm`, `train.py --arena-mix`):**
  - The 30 parallel simulations are split: course 8, rubble 5, stairs 5, slalom 4, hurdles 4,
    ramp 4.
  - One policy learns every obstacle and keeps practising the full course.
  - Each drill ring has its own curriculum level (`drill_<kind>`, start 0.7): +0.05 when ≥ 80 % of
    the last 200 obstacle attempts were passed, −0.05 below 50 %.
  - An attempt is an obstacle crossed, or the one the episode ended on or within 1 m of. Running
    out of time on flat ground counts as neither.
  - Course sections keep the C7 rule.
  - New reward term: `obstacle_clear` +5 per drill obstacle passed (drill arenas only).
  - On and within 0.8 m of a drill obstacle, the C16 obstacle relaxation of the flat-ground style
    terms (×0.25) applies, as on the course sections.
  - Everything else unchanged from C18 seed 1: kp 40 / kd 1, 0.7 s cycle at 0.5 m/s, foot scan,
    randomization, C16 course rewards.
  - `progress.json` rows gain `by_arena` (distance, falls, goals, sections or obstacles per arena).
- **Checks before launch:**
  - Course and walking-ring environments are bit-identical to the previous code (1,800 steps,
    random actions, same seeds).
  - Every ring was checked by its surface profile along the track and the obstacle-clear counter
    by hand.
  - A 6-env local training run started cleanly from C18 (gains kp 40 / kd 1 restored).
- **New tools:**
  - `tools/drill_eval.py`: per drill ring and level: obstacles passed, pass rate, falls, speed,
    touchdowns/s, stubs/s; optional video.
  - `tools/drill_pictures.py`: the docs pictures.
  - `show_world.py --arena drill_<kind>` / `--drills`.
- **Review at ~375M (report 56, local, 4 episodes per cell):**
  - rubble better (pass rate 20 % → 57 / 43 / 20 % by seed), slalom slightly better
  - stairs flat or worse (67 % → 50 / 20 / 60 %), with stair stubs 7–19/s
  - Finding: rear feet lift only 5–6 cm (front 13–18 cm), less than a 9 cm riser.
- **Final review at 411M (report 57, local):**
  - level 1.0 pass rates vs C18: rubble 20 % → 56 / 43 / 33 %, slalom 60 % → 76 / 88 / 80 %,
    stairs 67 % → 43 / 50 / 20 % (two seeds fall in every episode), hurdles ~same, ramp slightly lower
  - ring curriculum: hurdles and slalom reached 1.0; rubble, stairs, ramp stayed at 0.65–0.75
    (80 % promotion rule never met)
  - course benchmark at 0.5: 2 / 2 / 1 of 6 goals (375M: 1 / 2 / 4)
  - rear feet still lift 5–6 cm
  - verdict: rings help rubble and slalom; stairs need a rear-foot lift signal, not just more practice
- **Amarel validation** (job 64849317, every 10M from 355M, 12 layouts; `progress/audits/validate_d1_amarel.json`):
  - difficulty 1.0: 0/12 for all seeds from 375M (C18 0–3/12, C16 9/12)
  - 0.75 declines on every seed (seed 1: 8 → 0); 0.5: seed 0 6–9, seed 1 10 → 2, seed 2 4–7
  - best: seed 1 355M (10 / 8 / 0 of 12 at 0.5 / 0.75 / 1.0)
  - conclusion: ring practice does not transfer to the course on its own, and moving 22 of 30
    envs off the course costs course skill
- **Success test:**
  - drill pass rate ≥ 90 % at level 1.0 on every ring, with falls ≤ 1 of 4
  - rubble stubs < 3/s, stair stubs < 2/s, touchdowns ≤ 8/s
  - course validation at 1.0 back to ≥ 9/12, with C18's softer, slower gait kept

- **Group instruction:** start at the beginning of the course and learn to reach the end
  checkpoint.
- **Baseline:** the ring policy at the course start (difficulty 0) moves 0.1 m and falls 3/3.
- **Prerequisite fixes:**
  - course episodes 60 s (`--max-steps 3000`)
  - course test in `evaluate_policy.py` (goal rate, progress, sections, video)
  - reviews evaluate course runs at their curriculum difficulty
- **Setup:**
  - `amarel/course_ppo.slurm`: curriculum from difficulty 0, +0.1 when mean distance > 5 m
  - random section-start spawns
  - gait rewards kept, `swing_shape` 0.5

---

## Open questions and ideas
- If the trot match stays low in E7, raise `trot` further or add a feet-down-count term (2 feet).
- Shin contact: if it persists, check the calf collision capsules against the ground clearance
  at the default pose.
- Course stage: start from the best ring policy. Watch whether the trot clock helps or hurts on
  stairs and hurdles; the gait period may need to vary.
- Phase 2: injured-leg evaluation on the course. Distance reached, finish rate and falls per
  injured leg.

### D2: Per-leg lift near edges + course kept in practice. FAILED on the course (Amarel job 64857502, from D1 seed 1 at 355M → 435M; validation job 64887150)
- **Why (report 57):**
  - D1's rings improved rubble and slalom, but the course got worse (0/12 at full difficulty) and
    stairs got worse.
  - The rear feet lift only 5–6 cm (front 12–17 cm), which is below a 9 cm riser.
  - `foot_clearance` averages over the swinging feet and caps at 1, so high front feet cover
    for low rear feet.
- **Changes:**
  - New reward term `lift_shortfall` (weight -2):
    - applies at mid-swing (swing progress 0.25–0.75)
    - per foot, adds (max(0, 8 cm − lift) / 8 cm)², summed over the four feet
    - ×3 when the ground 5–20 cm ahead of that foot rises more than 3 cm (an edge)
    - lift is measured against the step ahead (`--terrain-aware-swing`)
    - size on the D1 policy at weight -5: −3.7/s on the course, −6.2/s on stairs, so D2 uses -2
  - Simulation mix:
    - course 15 of 30 (D1: 8)
    - rings: stairs 6, rubble 5, ramp 2, hurdles 1, slalom 1
  - Drill curriculum (`--drill-promote 200,0.7,0.4`): step up at 70 % of 200 attempts, step down
    below 40 %. In D1 (80 % / 50 %), rubble, stairs and ramp never moved.
  - Start levels are where D1 ended: stairs ring 0.65, rubble 0.7, ramp 0.75, course stairs 0.85.
  - Starting point: D1 seed 1 at 355M, the best D1 course checkpoint (10 / 8 of 12 at 0.5 / 0.75).
- **Fix:** `--init-from ckpt_*.zip` used to look for the wrong normalization-stats file and
  silently started fresh stats. It now uses `ckpt_vecnormalize_*.pkl` and warns if that file is
  missing. D1 started from a `final.zip`, so it was not affected.
- **Success test:**
  - rear-foot lift ≥ 8 cm
  - stairs ring ≥ 80 % at level 1.0
  - Amarel course validation: ≥ 9/12 at 1.0, without losing rubble and slalom
- **Script:** `amarel/d2_ppo.slurm`.
- **Amarel validation** (every 10M from 365M, 12 layouts; `progress/audits/validate_d2_amarel.json`):
  - difficulty 1.0: **0/12** on every checkpoint of every seed
  - 0.75: 0–6/12; 0.5: 0–7/12, noisy, no trend
  - the start point (D1 s1 355M) had 10 / 8 / 0
- **Decision:** the gait-polishing line that started from C16 (C17 → C18 → D1 → D2) has not
  matched C16 on the course: C16 9/12 at 1.0, every later run 0–3/12. **C16 seed 1 at 281M stays
  the final Phase 1 policy** and the base for all of Phase 2. Healthy-gait runs are paused, so
  Amarel time goes to Phase 2 before the deadline.

---

## Phase 1 (last item) and Phase 2: injuries

Deadline note (2026-12-06): the presentation is on Monday 2026-12-07, so Phase 2 covers two
injuries, not all twelve: the **front-right leg at 30 % strength (weak)** and **limp (0 %)**.
- The front legs carry more weight and are the hardest case in the baseline below.
- The limp front-right leg is the outline's opening example (slide 2: the Go1 collapses in ~1.3 s).
- Healthy policy for all of Phase 2: **C16 seed 1 at 281M**, the best full-course policy (9/12 at
  1.0, outline slide 13). D1/D2 continue separately to improve the gait.

### P1: Injured-leg baseline (no adaptation). DONE (Amarel job 64862450)
- **Tool:** `tools/injury_eval.py`, `amarel/injury_eval.slurm`. Each leg at 0 / 0.3 / 0.6 strength;
  12 course layouts × difficulty 0.5 and 1.0; the injury is present from the start.
- **Injury model** (`quadruped_env._apply_injury`): that leg's 3 motors get strength × P gain,
  strength × force limit and max(strength, 0.2) × damping.
- **Result:** `progress/phase2/injury_baseline_c16s1_281M.json`. Full difficulty (1.0), goals out of
  12 (falls, mean distance):

  | Leg | 0 (limp) | 0.3 | 0.6 |
  |---|---|---|---|
  | healthy | 9 (1 fall, 20.1 m) | | |
  | front-right | 0 (12, 1.1 m) | 0 (12, 2.0 m) | 4 (6, 13.8 m) |
  | front-left | 0 (12, 1.1 m) | 0 (11, 2.5 m) | 2 (5, 12.0 m) |
  | rear-right | 0 (12, 1.4 m) | 0 (9, 8.1 m) | 6 (2, 14.7 m) |
  | rear-left | 0 (12, 0.9 m) | 0 (8, 7.8 m) | 4 (3, 11.8 m) |

  - A limp leg: the robot falls within about 1 m every time.
  - At 0.3 strength it collapses within 2–8 m. Front legs are worse (2 m) than rear legs (8 m).
  - At 0.6 it still finishes 2–6 of 12, so a 40 % strength loss is survivable without adaptation.

### P2: Adaptation, two methods from the research list. RUNNING (Amarel jobs 64862451, 64862452)
- **P2-FT, fine-tuning** (the outline's "fine-tune on the injured robot"):
  - one specialist policy per injury, started from C16 s1 281M
  - task 0: front-right leg 0.3; task 1: front-right leg 0.0
  - same rewards and course settings as C16; section curriculum restarts at 0.5
  - 281M → 341M
- **P2-RMA, teacher** (RMA paper 9; UP-OSI paper 10; hardware-conditioned policies paper 11):
  - one policy for every leg and strength
  - observation + the 4 leg strengths (C16 expanded 116 → 120 with zero weights, `tools/expand_obs.py --expose-injury`, so it starts as C16)
  - injuries `random_leg_full`: 20 % healthy, else a random leg at 0–80 % strength
  - 50 % of injuries start mid-walk, 1–10 s into the episode (`--injury-onset 0.5`). This is
    reset-free damage recovery (paper 3) and the outline's title: keep walking when a leg fails.
  - 2 seeds, 281M → 361M
- **P2-RMA, student / online injury estimator** (`tools/injury_estimator.py`):
  - an MLP on the last 0.5 s (25 steps) of proprioception and actions → the 4 leg strengths
  - as UP-OSI (paper 10), it regresses the physical parameters directly, not a latent as in RMA,
    so the estimate is readable and can be shown live
  - **[NEW] input feature, joint tracking error:** measured angle − commanded target, per joint. A
    weak motor misses its target under load. This is the self-model-mismatch idea (papers 2 and 15)
    turned into a feature.
  - trained with DAgger (RMA): round 2 runs the teacher on the estimator's own estimates
  - validation uses held-out whole episodes
  - pipeline test (16 episodes, untrained teacher): finds the injured leg 67–83 % of the time
- **Phase 3 plan:** for FR 0.3 and FR 0, compare
  - no adaptation (C16)
  - fine-tuned specialist
  - RMA teacher (told the injury)
  - RMA student (estimates it)
  - RMA blind (always told "healthy")
  Measures: goals, falls and distance over 12 layouts, plus a mid-walk leg-failure test (onset 5 s).

### P2 v1 result (Amarel evaluation jobs 64885317 / 64885318, 12 layouts)
- **P2-FT, front-right leg 0.3** (281M → 341M):
  - with the injury, at 1.0: **2/12 goals, 10.6 m** (no adaptation: 0/12, 2.0 m); at 0.5: 2/12, 14.2 m
  - healthy: 0/12 at 1.0 (7 falls). The specialist forgets the healthy course; expected for
    fine-tuning, and the reason for RMA.
- **P2-FT, front-right leg limp** (281M → 341M): **FAILED**. It learned to stand still (speed
  0.02 m/s, curriculum down to 0). All the gait terms asked the dead leg to trot and lift, and
  the tilt penalties punished three-legged balance.
- **P2-RMA teacher v1** (281M → 361M): **FAILED**.
  - healthy 0/12 (C16: 9/12)
  - FR 0 / 0.3 / 0.6 at 1.0: 0/12 each (2.6–6.8 m)
  - 80 % injured episodes on the full course, with the C16 gait rewards, wiped out the healthy skill.
- **Changes for v2 (P2-FT2 job 64882523, P2-RMA2 job 64882524):**
  - **[NEW] injury-aware reward** (`--injury-aware-reward`):
    - legs under 50 % strength are left out of every per-foot gait term (trot clock, foot lift,
      swing shape, lift shortfall, foot placement, hip splay)
    - tilt and body-height penalties ×0.3 while a leg is that weak
    - why: a dog with a lame leg limps; it does not trot
  - **[NEW] injury curriculum** (`--injury-schedule 0.7,281e6,25e6`): the fixed injury starts at
    70 % strength and weakens linearly to its target over 25M steps. This is the same idea as the
    obstacle curriculum: practise an easier version first.
  - FT2: 281M → 351M; RMA2: injury-aware reward, 281M → 371M.
- **P2-FT ring** (job 64888744, 2 seeds):
  - limp front-right leg on the flat walking ring, injury-aware reward and curriculum, 281M → 331M
  - fallback demo: three-legged walking without obstacles
  - `injury_eval.py --arena ring`: 60 s on the ring, metres along the track. C16 healthy: 67 m;
    C16 with the limp leg: 0.2 m, falls 2/2.

### P2 v2 result (Amarel, 12 layouts / 12 ring spawns; `progress/phase2/*.json`)
- **P2-FT ring, limp front-right leg** (job 64888744): **WORKS**.
  - 60 s on the ring: **42.8 m and 43.5 m, 0 falls in 12** (seeds 0 / 1)
  - C16 with the same injury: 0.2 m, 12/12 falls. C16 healthy: 68.6 m.
  - The robot carries the dead leg and hops on the working front leg, like a three-legged dog.
- **P2-FT2, front-right 0.3** (course, injury-aware reward + curriculum):
  - **5/12 goals at 0.5 (18.3 m)**, 1/12 at 1.0 (7.7 m)
  - FT v1 had 2/12 at 0.5 and 2/12 at 1.0; no adaptation has 0/12 at both
- **P2-FT2, limp front-right leg on the course:** no goals, but no longer frozen (3.7–5.3 m vs
  1.1 m; 1–3 falls in 12).
- **P2-RMA teacher v2 on the course** (injury-aware): **FAILED**.
  - healthy 0/12, about 6 m (it walks slowly and stalls; few falls)
  - every injury: 0/12
  - One policy for all injuries on the full obstacle course is too much for 90M steps here.
- **New runs (2026-12-06 16:00):**
  - **P2-course-limp** (job 64907664, 2 seeds): from the ring three-legged walker (p2ring_0,
    331M) to the course, limp front-right leg
    - 20 course + 10 ring envs (`--arena-mix`), so it keeps practising the walk
    - course sections start at difficulty 0 and climb by the section curriculum
    - 331M → 391M
  - **P2-ring-RMA** (job 64907665, 2 seeds): the RMA teacher on the flat ring
    - random leg 0–80 % or healthy, 50 % mid-walk onset, injury-aware reward, leg strengths
      in the observation
    - 281M → 341M
    - Then the estimator and the Phase 3 comparison on the ring: no adaptation / teacher /
      student / blind, plus a leg failing mid-walk.
  - **P2-FT3** (job 64907666): FT2 front-right 0.3 continued, 351M → 401M.
- **Ring test, more injuries (2026-12-06 evening, jobs 64910243/4, 12 starts, 60 s):**
  - C16 (no adaptation): FR 0.3 0.9 m, FL limp 0.3 m, RR limp 0.4 m, RL limp 0.3 m; 12/12 falls each.
  - Limp-FR specialist (p2ring_0): **FR 0.3 47.1 m, 0 falls**; FL/RR/RL limp 0.2–0.3 m, 12/12 falls.
    A specialist only helps the leg it was trained on.

### S1: slower stride, healthy and limp-leg (2026-12-06 19:30). DONE (limp: works; healthy: lost crossings, continued as S2)

- **Why:** user feedback: the steps are too quick; slow them down so the robot has more time
  per step to place each foot. Group review #2 asked the same (C17).
- **What changes:** only the gait clock and pace: `--gait-period 0.7 --target-speed 0.5`
  (was 0.5 s, 0.6 m/s). No new inputs, no soft joints: C17/C18 changed those at the same time and
  lost the full course (C18: 0–3/12 at 1.0), so this run changes the stride alone, fine-tuning
  policies that already work.
- **S1-healthy** (job 64910383, 2 seeds): from C16 seed 1 (281M) on the course, curriculum
  restarted at 0.75 per section, 281M → 341M.
- **S1-limp** (job 64910384, 2 seeds): from p2ring_0 (limp front-right leg, 331M) on the ring,
  injury-aware reward, 331M → 371M.
- **Test when done** (queued automatically): S1-healthy on the 12 course layouts at 0.5 / 0.75 /
  1.0; S1-limp on the ring (FR limp, FR 0.3, healthy). Keep C16 and p2ring as the presentation
  policies unless S1 matches them.

### P2 v3 result (Amarel, 2026-12-06 evening; `progress/phase2/*.json`)

Ring: 60 s, 12 spawns, metres walked / falls. Course: 12 layouts, goals / falls.

| Run | Healthy | FR limp | FR 30 % | FR 60 % | FL limp | RR limp | RL limp |
|---|---|---|---|---|---|---|---|
| Ring RMA teacher s0, true input | 38.5 / 0 | 0.3 / 12 | 19.9 / 6 | 39.0 / 0 | 0.4 / 12 | 0.6 / 10 | 0.1 / 12 |
| same, blind (told healthy) | 38.5 / 0 | 0.3 / 12 | 27.0 / 4 | 38.9 / 0 | 0.3 / 12 | 0.9 / 9 | 0.1 / 12 |
| same, estimator input | 38.1 / 0 | 0.3 / 12 | 28.2 / 4 | 38.9 / 0 | 0.3 / 12 | 0.7 / 10 | 0.1 / 12 |
| Ring RMA teacher s1, true input | 43.9 / 0 | 0.2 / 12 | 23.4 / 3 | 41.6 / 0 | 0.3 / 12 | 0.6 / 12 | 0.1 / 12 |
| same, blind | 43.9 / 0 | 0.2 / 12 | 24.5 / 0 | 41.5 / 0 | 0.3 / 12 | 0.6 / 12 | 0.1 / 12 |
| same, estimator input | 44.0 / 0 | 0.1 / 12 | 24.5 / 1 | 41.6 / 0 | 0.3 / 12 | 0.4 / 12 | 0.1 / 12 |

- **Ring RMA (FAILED as a limp-leg method):** one policy for every leg falls on every limp leg.
  True input, blind input and estimator input give nearly the same numbers, so the policy does not
  use the strength input; it learned one cautious gait that tolerates a weak leg. The ring
  estimators themselves are accurate on held-out episodes (seed 1: injured leg found 99.3 %,
  healthy read as healthy 98.8 %, MAE 0.008), so the gap is the teacher, not the estimator.
- **Mid-walk onset (estimator input, injury at 10 s):** FR 30 %: 23.0 / 18.4 m walked after the
  failure, 2–3 of 12 fell; FR or RL limp: under 0.7 m after the failure, all fell.
- **Course limp (p2climp, ring walker trained on course + ring):** FR limp at 0 / 0.5 / 1.0:
  s0 6.5 / 6.2 / 4.4 m, s1 9.3 / 3.9 / 5.0 m; 1 goal in 36 runs (s1 at difficulty 0). Up from
  1.1 m, still no crossings. Its healthy runs got worse (3–4 m, most fall). FAILED.
- **Weak leg, more training (p2ft3_0):** FR 30 % at 0.5 / 1.0: 0 / 0 goals (5.3 / 4.7 m). Worse
  than p2ft2 (5 / 1); the longer run overfit or drifted. Keep p2ft2 for the presentation.
- **S1-limp (slow stride, ring):** FR limp 36.1 m / 0 falls (s0), 35.7 m / 0 (s1); FR 30 %
  15.3 m / 11 (s0), 35.8 m / 2 (s1). Slower than p2ring (42.8 m) by design (0.5 vs 0.6 m/s
  target) and still no falls with the limp leg: the slow stride works for the limp leg. Healthy
  legs: 2–3 m, all fall (it no longer knows a four-legged gait; p2ring kept 44.8 m).
- **S1-healthy (slow stride, course):** goals at 0.5 / 0.75 / 1.0: s0 4 / 3 / 0, s1 3 / 1 / 0
  (C16: 9 / – / 9). 60M steps were not enough to relearn the course at the slower stride.

### S2: slow stride, healthy, longer fine-tune. FAILED: stands still (Amarel job 64912846, 2 seeds)

- **Why:** S1-healthy lost most crossings after 60M steps; the limp-leg version shows the slower
  stride itself is learnable. Give the healthy course policy more time.
- **What:** from S1-healthy seed 0 (341M), same settings (`--gait-period 0.7 --target-speed 0.5`,
  sections at 0.75), 341M → 461M.
- **Test:** 12 layouts at 0.5 / 0.75 / 1.0. Swap it into the presentation only if it reaches
  C16's 9/12.

### S3: slow stride, limp leg AND healthy in one policy. DONE: works (Amarel job 64914825, 2 seeds)

- **Why:** S1-limp walks 36 m/min on three legs but falls on four (all 12 healthy runs): it forgot
  the four-legged gait. A demo policy should do both.
- **What:** new injury mode `injury="FR_or_healthy"` (quadruped_env.py, [NEW, S3]): 60 % of
  episodes front-right leg limp, 40 % healthy. From S1-limp seed 1 (371M, the better FR-30 % seed),
  ring, injury-aware reward, `--gait-period 0.7 --target-speed 0.5`, 371M → 421M.
- **Test when done** (watcher): ring, healthy / FR limp / FR 30 %, 12 starts.

### S2 / S3 result (Amarel tests 64923363-66, 2026-12-07; `progress/phase2/slow2_*`, `slowboth_*`)

Tests were late: the watcher looped on `squeue -j` once the finished jobs aged out of Slurm
("Invalid job id" = nonzero exit, read as an SSH failure). Fixed by waiting for the result files
instead. Amarel was idle about 03:00-08:50.

- **S2 (healthy, slow stride, 341M → 461M): FAILED.** 0/12 at 0.5 / 0.75 / 1.0, 1.5 m (s0) and
  2.0 m (s1), 0 falls: it stands still. Training reward stayed near -95 to -104 the whole run, a
  stand-still local optimum. Best slow course result stays S1 (4/12 at half difficulty, 0/12 at full).
- **S3 (one slow policy, limp FR + healthy, ring): WORKS.** 60 s ring, 12 starts, 0 falls in every cell:

| Seed | Healthy | FR limp | FR 30 % |
|---|---|---|---|
| s0 | 33.4 m | 34.5 m | 34.6 m |
| s1 | 34.4 m | 35.7 m | 37.0 m |

  One policy, no injury input, slow stride, walks every case. Videos:
  `docs/media/phase2/ring_slowboth_limp.mp4`, `ring_slowboth_healthy.mp4` (s1, 30 s, ~18 m, no fall).

### M1: intermediate stride on the course. DONE: partial (Amarel job 64923367, 2 seeds)

- **Why:** the 0.7 s stride lost the course (S1 4/12, S2 stood still). Try halfway: 0.6 s, 0.55 m/s.
- **What:** from C16 seed 1 (281M), course, sections at 0.75, `--gait-period 0.6 --target-speed 0.55`,
  281M → 341M. Test: 12 layouts at 0.5 / 0.75 / 1.0.

### M1 result (Amarel tests 64927005/06; `progress/phase2/mid_*_eval.json`)

| Seed | 0.5 | 0.75 | 1.0 |
|---|---|---|---|
| s0 | 4/12 (11.0 m, 1 fell) | 3/12 | 0/12 (6 fell) |
| s1 | 5/12 (13.0 m, 0 fell) | 4/12 | 4/12 (12.6 m) |

- Better than the 0.7 s stride (S1: 4 / 0) but below C16 (9 / 9). The fast gait stays the course
  policy; deck slide 15 shows 0.6 s and 0.7 s next to it.

### M2: halfway stride, longer. FAILED: stands still (Amarel job 64927031, 2 seeds)

- From M1 seed 1 (341M), same settings (0.6 s, 0.55 m/s, sections at 0.75), 341M → 401M.
- Watch for the S2 failure (standing still): test on 12 layouts when done.

**Result (course, healthy, 12 layouts, 60 s):**

| Seed | Goals 0.5 / 0.75 / 1.0 | Mean distance | Falls (of 36) |
|---|---|---|---|
| M1 s1 (start point) | 5 / 4 / 4 | — | — |
| M2 s0 | 0 / 0 / 0 | 4.3 / 5.6 / 5.0 m | 13 |
| M2 s1 | 0 / 0 / 0 | 4.2 / 4.8 / 5.1 m | 1 |

- Same collapse as S2: more training at a slow stride ends in a policy that shuffles a few metres
  and waits out the 60 s (most runs end at 60 s without falling). Probably the stand-still optimum:
  no fall penalty and the survival reward outweigh the slow progress reward once the robot is
  slower than the fast gait's tuning assumed.
- Decision: M1 s1 stays the 0.6 s result on slide 15; C16 stays the course policy. Slide 15 notes
  now say the longer run collapsed too.

### Presentation: videos as looping GIFs (2026-12-07, user request "make the videos repeating gifs in the pptx")

- `movie()` in `presentation/final_v1/build_slides.py` now converts each mp4 (ffmpeg from
  imageio-ffmpeg) to an animated GIF that loops forever and places it as a picture: it plays by
  itself in PowerPoint, Keynote and Google Slides, with no click. The old mp4 embedding is kept
  commented ([REPLACED]).
- 320 px wide, 8 fps, 96-colour palette, cropped to each box's shape; the fall clips (~1.5 s) hold
  their last frame 1.5 s before repeating. Full clip length kept (10 to 40 s).
- 10 GIFs on slides 2, 5 (×3), 6, 7, 10, 15, 17 (×2); all `loop=0`. PPTX 26.1 MiB, under the 30 MiB phone/web attachment limit (32.6 MB at 360 px, 41 MB at
  400 px / 10 fps). Both deck checks pass.

### Presentation: more slides play video (2026-12-07, user request "include videos in presentation")

Still pictures replaced by embedded, playable videos (poster frame shows in the PDF):

| Slide | Was | Now (video) |
|---|---|---|
| 2 (the problem) | still of the limp-leg fall | `phase2/clean_ring_limp_noadapt.mp4` (same clip as the demo slide) |
| 5 (Phase 1 story) | 3 stills of the course | E6 sprint hack (`e6_ring_v1_sprinting/walk.mp4`), E12 trot and E12 wall turn (`review_65M_20261117_0046/ring_e12_seed0/`) |
| 7 (baseline grid) | still of C16 falling | `phase2/c16_noadapt_FR_0.mp4` |

Video now on slides 2, 5, 6, 7, 10, 15 and 17 (10 clips, 8 files). PPTX 13.8 MB; both deck checks pass.

### Presentation videos: cleanest run per demo (2026-12-07, user request)

`tools/pick_clean_demo.py` replays each policy's deterministic runs without rendering and keeps
the cleanest that does not fall (and, on the course, reaches the goal). Cleanness score: shin/thigh
contacts per second, mean body tilt, action jitter. Re-recorded with `record_injury.py` as
`docs/media/phase2/clean_*.mp4`:

| Demo (slide) | Policy | Picked from | Picked run |
|---|---|---|---|
| Healthy full-difficulty crossing (6) | C16 s1 281M | 7 crossings of 12 layouts | layout 0: 0.96 shin contacts/s (old video, layout 2: 1.85), goal at 38.6 s |
| Limp leg, adapted (1, 10, 17) | p2ring_0 | 48 starts, 2 seeds | start 11: 21.8 m in 30 s, tilt 5.2° |
| No adaptation (17) | C16 | same start 11 as the adapted video | falls at 0.4 s |
| One slow policy, limp leg (15) | slowboth_0 | 48 starts, 2 seeds | start 0: 17.4 m, tilt 7.0° (s1: 8.3°) |

### Final presentation (2026-12-07, presented from Google Slides)

User requests: looping GIFs ("make the videos repeating gifs"), clips at least 5 s with no pauses,
bulleted speaker notes covering the algorithm choice (SAC → PPO) and every fix after a failure,
"cite authors not papers", and slides "in order of how we conducted our work".

- `build_slides.py`: every video is a looping GIF (320 px, 8 fps); `ORDER` re-orders the slides
  chronologically (the "collapse with a limp leg" slide moves from 2 to 6, the side-by-side demo
  to 11, right after the three-legged walk); page numbers follow `ORDER`. Paper numbers on the
  slides replaced by author names. Title slide uses a side-view render (`frames/title_hero.png`).
- `speaker_notes.py` [NEW]: bulleted notes for all 18 slides, author citations, reference list.
  [REPLACED] user: "take out speaker notes, only have slides, code, and clips": the notes file
  is kept locally only (git-ignored) and the deck in the repo has empty notes.
- `tools/record_injury.py`: `--keep-going` (film past a fall) and `--no-hold` (no frozen last
  frame); falls re-filmed at 6 s. `tools/pick_clean_demo.py`: stall/back-up/tilt/shin scores.
- Limp leg on the course (slide 15): `clean_course_limp_9s.mp4`, p2climp seed 1, layout 1, d 0.0.
  On Amarel this run crossed in 31.2 s (the only limp crossing of 36); replayed on the Mac it
  walks the first ~5 m of rubble, then stalls (6.6 m in 34 s), so the slide shows the first 9 s
  and the notes say so.
- Keynote rejects the python-pptx file, so the deck was imported into Google Slides in parts
  (Drive's 10 MB upload limit). Both deck checks pass on the 18-slide PPTX.
