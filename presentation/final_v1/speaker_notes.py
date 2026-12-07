"""
speaker_notes.py - [NEW, 2026-12-07] comprehensive speaker notes for the final deck, in bullets.
User requests: "add comprehensive speaker notes", "speak about what RL algorithms we chose and why, and the
same for specific policies or adjustments after trial failures", "tie in the citations to the research
papers", "make speaker notes in bullet". build_slides.py writes NOTES[n] into slide n's notes.

[2026-12-07] user: "cite authors not papers" and "in order of how we conducted our work": citations are
author names; NOTES stay keyed by the build order, build_slides.ORDER re-orders the slides.
"""

NOTES = {
    1: """• Hi, we're Bhavisha and Shalika.
• Question: what happens to a learned walking controller when one leg fails, and can we teach it to keep walking?
• Robot: Unitree Go1, a 12-motor robot dog, simulated in MuJoCo.
• Method: deep reinforcement learning with PPO.
• What we did:
  – trained it to walk and to cross a 24 m obstacle course
  – broke one leg: 30% strength (weak) or 0% (limp)
  – measured how badly the healthy controller fails
  – trained adapted controllers that keep walking
• Photo: the adapted policy walking with its front-right leg limp.
→ Next: the three phases of the project.""",

    2: """• With the healthy walker done, we broke a leg and measured what happens: measured, not assumed.
• Our best healthy policy (C16) crosses the full-difficulty course 9 of 12 times.
• Make any one leg limp, or 30% strong: 0 of 12, on every leg.
• Flat ground: 68.6 m in a minute healthy vs 0.2 m with the front-right leg limp.
• Clip (loops, 6 s): healthy-trained policy with the front-right leg limp.
  – it trots as if all four legs worked
  – it is down within half a second and cannot get up
• Why it matters:
  – real robots get damaged: worn motors, broken joints, weak legs
  – an RL policy only knows the body it trained on, so it has no plan B
• Goal: measure the damage, then train a policy that keeps walking.
→ Next: the same test on the obstacle course, every leg.""",

    3: """• Phase 1, healthy baseline:
  – natural trot in a walled ring, then the 24 m obstacle course
  – 9 of 12 crossings at full difficulty
  – then an injury test on every leg
• Phase 2, adaptation, two injuries on the front-right leg:
  – weak (30%) and limp (0%)
  – tried: fine-tuning, our injury-aware reward, a policy told which leg is hurt, an estimator that works it out
• Phase 3, comparison:
  – no adaptation vs each adapted policy
  – same 12 layouts and starts; distance, falls, crossings
  – plus a leg that fails mid-walk
→ Next: the setup.""",

    4: """• Simulator: MuJoCo (Todorov et al., 2012); robot model: Unitree Go1 from MuJoCo Menagerie.
• 12 joint motors: hip, thigh, calf on each leg.
• Control at 50 Hz: one decision every 0.02 s.
• Action: small offsets from the standing pose (all zeros = stand still).
• Observation: height, tilt, joint angles and speeds, velocity, a gait clock for the trot rhythm, terrain and foot scans.
• Injury model: one leg's motor stiffness, force limit and damping scaled by its strength (1 healthy, 0.3 weak, 0 limp).
• RL ALGORITHM, WHY PPO:
  – we started with SAC (Haarnoja et al., 2018), an off-policy method, on flat ground (E1–E3)
  – SAC ran ~150 simulation steps/s; the course needs 50M+ steps, about 4 days per run
  – switched to PPO (Schulman et al., 2017), on-policy, which scales with many parallel simulations
  – 30 parallel simulations per 32-core node on Rutgers' Amarel cluster, ~60× faster in wall-clock time
  – PPO with parallel environments is also the standard for legged robots (e.g. RMA, Kumar et al., 2021)
• Images: the walled ring (flat walking) and the 24 m course: rubble, hurdles, 15° ramp, stairs, slalom, goal pad.
→ Next: getting a healthy walk took about 50 experiments.""",

    5: """• About 50 experiments for the healthy walker; three clips tell the story.
• Left clip, E6, a reward hack (failure on purpose):
  – reward paid for forward progress
  – the dog sprinted at 3 m/s, bounding, shins on the floor
  – earlier, E2 (SAC, speed reward) walked fast but its trot match stayed at chance
  – fix: cap progress at 0.6 m/s, double the trot and velocity-tracking weights, double the collision penalty (E7)
• Middle clip, E10–E12, natural trot:
  – gait clock in the observation plus a trot reward and foot-lift reward
  – smooth trot, 0% falls, 0.59 m/s
• Right clip, walls:
  – range sensors and practice starting face-on to a wall
  – it turns away and keeps walking: 6 of 6 wall tests
• Then the course, two failures fixed:
  – stuck at the ramp foot (C1–C2): exploration had collapsed (PPO entropy coefficient was 0, action noise ±0.06)
  – fix C3: reset the action noise to about ±0.3 and set the entropy coefficient to 0.002 → first course completion
  – physics bug: wrong friction model made the ramp nearly frictionless; fixed to elliptic friction (C5)
  – one global difficulty stalled at 0.4 for 35M steps; fix C7: a separate curriculum per obstacle
• R23: first full crossing (tiny obstacles); R52, policy C16: 9 of 12 at full difficulty.
→ Next: the final healthy result.""",

    6: """• Clip (loops): C16 crossing the full-difficulty course start to goal in 32 s; picked as the smoothest of 24 layouts (least stalling and backing up).
• Difficulty 1.0: 15° ramp, 9 cm stairs, 11 cm hurdles, full rubble, slalom.
• Table: each cell = 12 random rubble layouts, deterministic policy, run on Amarel.
  – C11: 9/12 easy, 0/12 full difficulty
  – C14: 7/12 at full difficulty
  – C16: 9, 10, 9 of 12
• Policy changes after failures:
  – C11 added a feet-stumble penalty (feet jammed into stair risers)
  – C14: the policy trotted in place halfway up the ramp because gait rewards paid even at zero speed; fix: gait rewards only count while moving, progress reward doubled
  – C16: the crossing looked aimless (70% hesitation, 32% backing up on rubble); fix: course-adaptive reward that relaxes trot style over obstacles
• C14 → C16: rubble crossing 30.7 → 16.0 s, backing up 32% → 10%.
• C16 seed 1 at 281M steps is the starting point for every injured test; same layouts and seeds throughout, so comparisons are fair.
• If asked why not 12/12: remaining layouts end in a fall or timeout on the hardest combinations; we moved on to the injury work.
→ Next: we break a leg.""",

    7: """• Phase 1 baseline: healthy policy, unchanged, full-difficulty course, one leg weakened.
• Each cell: crossings out of 12 · mean distance on the 24 m course.
• Healthy: 9/12, about 20 m.
• Limp or 30%: 0 crossings on every leg.
  – limp: falls within about 1 m
  – 30%: 2–8 m before falling
• 60% strength: still 2–6 of 12, so partly weak is survivable; very weak or limp is not.
• Front legs hurt most: they carry more weight and lead over every obstacle.
• Clip (loops, 6 s): healthy policy, front-right leg limp, on the course: it falls and cannot recover.
• Our choice for Phase 2: front-right leg at 30% (weak) and 0% (limp), the worst case.
→ Next: what we tried.""",

    8: """• Four ideas from the papers, three of our own.
• From the papers:
  – Fine-tuned specialist: keep training PPO from the healthy policy on the injured body; simplest baseline.
  – Policy told the injury (Kumar et al.; Yu et al.; Chen, Murali & Gupta): the RMA teacher (Kumar et al., RSS 2021, "RMA: Rapid Motor Adaptation for Legged Robots"); the 4 leg strengths are an input, like UP-OSI's universal policy (Yu et al., RSS 2017) and hardware-conditioned policies (Chen, Murali & Gupta, NeurIPS 2018).
  – Online injury estimator (Kumar et al.; Yu et al.): RMA's adaptation module / UP-OSI's online system identification; infer the strengths from 0.5 s of motion, because a real robot is not told which leg broke. Like UP-OSI, we regress the physical strengths directly, not a hidden latent as RMA does, so the output is easy to check.
  – Leg fails mid-walk (Chatzilygeroudis, Vassiliades & Mouret): from reset-free damage recovery (Chatzilygeroudis et al., 2018); half of our training injuries start 1–10 s into a run.
• Our own:
  – Injury-aware reward: stop rewarding the hurt leg for stepping like a healthy leg (next slide).
  – Strength curriculum: start the injured leg at 70% and anneal to the target.
  – Tracking-error feature (Bongard et al.; Kwiatkowski & Lipson): measured minus commanded joint angle; a weak motor lags its target. This is the self-modeling idea (Bongard, Zykov & Lipson, Science 2006; Kwiatkowski & Lipson, Science Robotics 2019): a robot detects damage when its body stops responding the way its model predicts.
→ Next: the reward fix that made the limp leg work.""",

    9: """• Fine-tune v1: plain PPO fine-tuning, limp front-right leg, same reward as the healthy dog.
• Result: the dog learned to stand still.
• Why:
  – the reward asks all four legs for a diagonal trot rhythm, an 8 cm foot lift and good foot placement
  – a limp leg physically cannot do this, so every step was penalised
  – standing still was the highest-reward option: a reward bug, not a learning bug
• Fine-tune v2 (our fix):
  – legs under 50% strength leave the per-foot gait terms: we stop asking them to step
  – tilt and height penalties ×0.3 while injured: a three-legged gait has to lean
  – strength curriculum 70% → target, so it is not thrown straight into the hardest case
• Result: 43 m a minute with the limp leg on the ring; 0 of 24 runs fell.
• Same lesson as the E6 reward hack: in RL the reward defines the behaviour, so a reward that does not fit the body gives the wrong behaviour.
→ Next: that walk.""",

    10: """• Ring test: 60 s on the flat walled ring, 12 starting positions.
• Chart:
  – healthy policy, four good legs: 68.6 m
  – healthy policy, front-right leg limp: 0.2 m, falls in under 0.5 s, 12 of 12 times
  – adapted policy, two seeds: 42.8 m and 43.5 m, 0 falls in 24 runs
• About 63% of the healthy distance, on three legs, no falls.
• Clip (loops, 30 s): adapted policy with the limp leg.
  – the front-right leg is not pushing; weight shifts to the other three; steady rhythm
  – picked as the smoothest of 96 runs: no stalls, no backing up, no shin contacts
• Seed 0 keeps a healthy walk too: leg back at full strength, 44.8 m, 0 falls, so adaptation did not destroy the normal gait.
→ Next: the same leg failure, side by side.""",

    11: """• Front-right leg at 30% strength, on the obstacle course.
• No adaptation: 0 crossings at every difficulty, about 2 m before falling.
• Injury-aware fine-tune:
  – half difficulty: mean distance 2.1 → 18.3 m on the 24 m course, 5 of 12 crossings
  – full difficulty: occasional crossings
• Where it still fails: stairs and the 15° ramp; climbing needs the front legs to push the body up.
• Trade-off: fine-tuning for the injury cost some healthy-leg course performance; a specialist is good at what it trained for.
• Adjustment we tried after this: more weak-leg training (FT3) made it worse (0/12), so we kept FT2.
→ Next: a real robot is not told which leg is weak; can it work that out?""",

    12: """• Estimator: which leg is hurt, and how badly, from what the robot senses itself.
• Input, the last 0.5 s (25 control steps):
  – joint angles and speeds, body tilt, turn rate, the actions it sent
  – plus our tracking-error feature: measured minus commanded angle for every joint (self-modeling idea: Bongard et al.; Kwiatkowski & Lipson)
• Model: small neural network, 256 → 128 → 4 leg strengths.
• Training, as RMA's student (Kumar et al., 2021):
  – round 1: rollouts of the teacher policy given the true strengths
  – round 2, DAgger (Ross, Gordon & Bagnell, 2011): the teacher acts on the estimator's own guesses, so the data covers what the deployed system actually sees
• Results on held-out episodes, two seeds:
  – ~80% of injured moments: names the right leg (chance 25%)
  – ~86% of healthy moments: reads all four legs as healthy
• Live test, ring, weak leg (30%): 28 m/min driven by the estimate vs 23 m/min on the true strengths, so the estimate is good enough to drive the policy.
→ Next: the full comparison.""",

    13: """• Phase 3 comparison on the ring: every policy, every injury, same 12 starts.
• Cell: metres in 60 s · runs that fell. Peach under 1 m, teal 45 m or more.
• Rows:
  – No adaptation: 68.6 m healthy; any limp leg under 1 m, falls every time.
  – Limp-FR specialist (our fine-tune): ~43–47 m on healthy, limp FR and weak FR, 0 falls; falls on the other three legs (it learned one injury).
  – Told the injury, RMA teacher (Kumar et al.; Yu et al.; Chen et al.): one policy for all legs, given the true strengths.
  – Blind: the same network told all legs are healthy.
  – Student: the same network driven by our estimator.
• Key finding: teacher, blind and student rows are almost identical:
  – the one-for-all policy is not really using the injury input
  – it falls on every limp leg; it helps a little on the weak leg (~20–28 m)
  – only the specialist walks on a limp leg
• Why the RMA-style policy failed (our reading): each limp leg needs a different three-legged gait, and one network did not learn all four within our training budget.
• Adjustment: learn each limp gait first (specialists), then combine them.
→ Next: the open problem, a limp leg on the course.""",

    14: """• The ring result does not yet transfer to the obstacle course.
• Limp front-right leg, half difficulty: mean distance 1.1 → 6.2 m, but 0 of 12 crossings.
• Why it is hard:
  – stairs and the ramp need both front legs to lift the body; the front-right corner is unsupported
  – falls end runs early, so the course curriculum never leaves its easiest level
  – the policy told the injury learned neither the course nor the limp
• Adjustments we tried after failures:
  – course-limp fine-tune (p2climp): 4–9 m, 1 goal in 36 runs
  – starting from the three-legged ring walker, training on course and ring together: 4–9 m; on the cluster it crossed once in 36 runs (smallest obstacles, 31 s)
• Clip (loops, 9 s): that policy with the front-right leg limp on the rubble.
  – it walks the first ~5 m on three legs
  – honest caveat: after the clip it stalls in the rubble; the one full crossing did not repeat on a laptop (small physics differences)
→ Next: would slower steps help it place its feet?""",

    15: """• Idea: give the robot more time to choose each foothold.
• Change: one step cycle 0.5 → 0.7 s, target speed 0.6 → 0.5 m/s, so each foot has ~40% more time in the air. Only the stride changed; fine-tuned from the working policies.
• Ring: it works.
  – first slow policy (limp only) walked 36 m with the limp leg but fell in every healthy run: it forgot four-legged walking
  – fix: train one slow policy on both cases (limp 60% of episodes, healthy 40%)
  – result: limp ~36 m, healthy ~34 m, weak (30%) 37 m; 0 falls in 36 runs
  – clip (loops, 30 s): that policy with the limp leg; smoothest of 96 runs
• Course: it costs.
  – 0.7 s stride: 4/12 at half difficulty, 0/12 at full
  – halfway 0.6 s stride: 5/12 at half, 4/12 at full
  – training either longer collapsed into standing still (same trap as fine-tune v1)
• Takeaway: slower steps make one policy robust to healthy, weak and limp on flat ground; the fast gait (9/12) stays our course policy.
→ Next: what did not work, and what it taught us.""",

    16: """• Looking back over the whole project: each failure cost a training run and changed the next one.
• Reward hack (E6): sprinted and bounded.
  – fix: reward the gait (trot clock, foot lift) and cap the speed at 0.6 m/s
• Fine-tune v1, limp leg: stood still.
  – fix: don't ask a limp leg to step → injury-aware reward
• One policy for every leg (RMA; Kumar et al.): falls on any limp leg; told or blind, same result.
  – fix: learn each limp gait first as a specialist
• Drill rings (D1, D2): practice tracks for single obstacles; the course fell to 0/12.
  – lesson: the course punishes any change to a working gait; keep the gait that works
• Also: SAC was too slow for our step budget (→ PPO); PPO's exploration collapsed (→ entropy bonus and noise reset); slow strides trained longer stood still.
→ Next: wrap-up.""",

    17: """• The headline ring result side by side: same leg failure, same starting spot; both clips loop.
• Left, no adaptation (6 s clip):
  – healthy-trained policy, front-right leg limp
  – tries its normal trot; on the ground in about half a second
• Right, adapted (30 s clip):
  – injury-aware PPO fine-tune, same injury, same start
  – 22 m in 30 s, no fall, no stalls
• Point at: the front-right leg hangs; the body leans onto the other three legs; the rhythm stays steady.
→ Next: the weak leg on the obstacle course.""",

    18: """• What we showed:
  – a healthy-trained policy does not survive a leg failure: limp leg, 0.2 m/min, falls every time
  – injury-aware PPO fine-tune: stable three-legged walk, 43 m/min, 0 falls
  – weak leg on the course: 0 → 5/12 crossings at half difficulty
  – the injured leg can be found from 0.5 s of motion, ~80% of the time
• Limits:
  – simulation only (MuJoCo, Go1 model)
  – one injured leg at a time
  – the limp leg does not yet clear the obstacle course
• Next:
  – limp leg on the course, starting from the ring walker
  – one policy for every leg, driven by the estimator, built from per-leg specialists
  – sim-to-real with dynamics randomization (Peng, Andrychowicz, Zaremba & Abbeel, 2018)
• Close: same leg failure, same ring: 0.2 m and a fall without adaptation, 43 m a minute on three legs with it. Thank you; questions?
• Likely questions:
  – Why PPO over SAC? SAC was ~150 steps/s on one simulation; PPO with 30 parallel simulations was ~60× faster, and our runs needed hundreds of millions of steps.
  – Training time? Healthy course policy: ~281M steps; each injury fine-tune: tens of millions.
  – Real robot? Not yet; needs dynamics randomization and real-motor testing.

REFERENCES (by author)
• Self-modeling: Bongard, Zykov & Lipson, "Resilient Machines Through Continuous Self-Modeling", Science 2006; Kwiatkowski & Lipson, "Task-agnostic self-modeling machines", Science Robotics 2019.
• Chatzilygeroudis, Vassiliades & Mouret, "Reset-free Trial-and-Error Learning for Robot Damage Recovery", Robotics and Autonomous Systems 2018.
• Kumar, Fu, Pathak & Malik, "RMA: Rapid Motor Adaptation for Legged Robots", RSS 2021.
• Yu, Tan, Liu & Turk, "Preparing for the Unknown: Learning a Universal Policy with Online System Identification" (UP-OSI), RSS 2017.
• Chen, Murali & Gupta, "Hardware Conditioned Policies for Multi-Robot Transfer Learning", NeurIPS 2018.
• Peng, Andrychowicz, Zaremba & Abbeel, "Sim-to-Real Transfer of Robotic Control with Dynamics Randomization", ICRA 2018.
• Algorithms: Schulman et al., "Proximal Policy Optimization Algorithms", 2017; Haarnoja et al., "Soft Actor-Critic", ICML 2018; Ross, Gordon & Bagnell, "DAgger", AISTATS 2011.
• Simulator: Todorov, Erez & Tassa, "MuJoCo", IROS 2012; MuJoCo Menagerie (Unitree Go1 model).""",
}
