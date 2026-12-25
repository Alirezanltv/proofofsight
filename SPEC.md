# ProofOfSight: hypothesis test plan (revision 2)

## Context

Before building ProofOfSight, we need to know whether the zones where a detector misses synthetic people pasted into fixed-camera footage are the same zones where it misses real people. This work tests only that, on public MEVA footage. An honest "no" is as useful as a "yes". No DeepStream, Docker, dashboard or API.

After approval, this file is saved as `SPEC.md`.

## What changed since revision 1

- All 11 of your changes are in, plus the leave-one-camera-out report and the colour check.
- **The camera split had to change.** My first split had three faults:
  - G339 keeps changing direction, so it is not a fixed camera. Removed.
  - G299 and G330 share a view, and so do G336, G341 and G436 (MEVA's own camera sets). The first split put such cameras on opposite sides.
  - Six cameras (G331, G336, G340, G341, G436, G638) moved between recording days. Their clips now come from one viewpoint each.
- **The download is now about 14.4 GB**, or 16.1 GB with the reserve cameras. This uses your new 20 GB cap.

## What I checked

| Item | Finding |
|---|---|
| Machine | Ubuntu 24.04, RTX 5070 12 GB, 31 GB RAM, 161 GB free, uv 0.13.13, ffmpeg 6.1. CodeFormer venv: torch 2.11.0+cu128, torchvision 0.26.0+cu128, CUDA works |
| Missing | `aws` command. Not needed: plain HTTPS works and can resume |
| Video | 3 clips probed: H.264 High, 30 fps, 1920x1080 or 1920x1072, about 4-5 Mbit/s, keyframe every 60 frames |
| Labels | 2,212 labelled clips in two KPF spellings; every geometry line parsed |
| Tracks | 72,279 raw; 49,039 after merging duplicates; 46,206 after linking; 43,805 with a usable keyframe in their assigned zone |
| Colour | All 14 chosen cameras and both reserves show colour in up to 10 sampled daytime clips each. The thermal cameras (G474, G475, G476, G479) are not used. Every chosen clip is checked again after download |
| Licences | MEVA: CC-BY-4.0 (repo `LICENSE`). RT-DETR and SAM 2.1: Apache-2.0 for code (GitHub `LICENSE`) and weights (Hugging Face model cards) |

## Cameras

| Role | Cameras (usable zones) | Zones | Clips per camera | Size |
|---|---|---|---|---|
| Held out | G299 (10), G330 (14), G336 (8), G341 (4), G436 (9), G421 (9), G331 (5), G638 (5) | **64** | 4 scored + 2 donor | 8.9 GB |
| Reserve, now held out | G505 (4), G506 (5) | 9 | 4 scored + 2 donor | 1.8 GB |
| Development | G419 (6), G420 (6), G423 (6), G424 (6), G340 (2), G328 (6) | 32 | 6 scored + 2 donor | 5.5 GB |

- Chosen from labels, viewpoint and view overlap only. No detector has been run.
- If the held-out count falls below 60 after the footage checks, both reserve cameras are added. Zones are never shrunk and the 20-track minimum never lowered. **If it is still below 45, I stop and tell you.**

## Verdicts (go into PREREGISTRATION.md)

Rules, all on held-out cameras:
1. Pooled Spearman correlation between synthetic and real zone recall >= 0.6, with the lower end of its 95% interval > 0.3.
2. Average within-camera Spearman (weighted by zone count, cameras with 5+ usable zones): 95% interval above 0.
3. Synthetic correlation minus height-only correlation: 95% interval above 0.
4. Placebo patches trigger at most 2 percentage points more detections than the same places in the re-encoded, unedited clip.
5. Identity paste agrees with the re-encoded, unedited clip at least 95% of the time.

Checked in this order:

| Verdict | Condition |
|---|---|
| **PASS** | Rules 1-5 all hold |
| **NO STATIC ADVANTAGE** | Rules 1, 2, 4 and 5 hold, rule 3 does not |
| **FAIL** | At least 30 usable zones, rules 4 and 5 hold, and the upper end of the pooled 95% interval is below 0.6 |
| **INCONCLUSIVE** | Everything else, including fewer than 30 usable zones or a failed control |

**Intervals:** resample zones within each camera; then whole real tracks within each zone, and synthetic results by donor. Donors are drawn once per camera and shared across its zones, because one donor can appear in several zones. 10,000 resamples, fixed seed, percentile interval.

## Chance of each verdict (all rules simulated together)

*Planning figures. The current ones are in "Chance of each verdict, with the real layout and development's values" below.*

Uses the actual 64 held-out zones and their track counts, 300 simulated experiments per row, so each figure is good to about +/- 6 points. **Main assumption: height correlates 0.5 with both real and synthetic recall.**

| True correlation | Height correlation | PASS | NO STATIC ADVANTAGE | FAIL | INCONCLUSIVE |
|---|---|---|---|---|---|
| 0.5 | **0.5** | 1% | 7% | 48% | 44% |
| 0.7 | **0.5** | 18% | 42% | 4% | 36% |
| 0.8 | **0.5** | 50% | 42% | 0% | 8% |
| 0.5 | 0.3 | 7% | 3% | 51% | 39% |
| 0.7 | 0.3 | 46% | 13% | 4% | 37% |
| 0.8 | 0.3 | 79% | 10% | 0% | 10% |
| 0.5 | 0.7 | 0% | 9% | 52% | 39% |
| 0.7 | 0.7 | 0% | 63% | 5% | 32% |
| 0.8 | 0.7 | 5% | 83% | 0% | 12% |

What this means:
- **Rule 3 decides most outcomes.** If height alone already predicts real misses well (0.7), PASS is nearly impossible even when the method works.
- A true correlation of 0.5 rarely passes, but comes out INCONCLUSIVE almost as often as FAIL.
- Adding the two reserve cameras changes these figures by only a few points.

Other assumptions: both controls hold; 10 donors per zone from 15 per camera, 3 placements each; 30% of the zone variation is between cameras; average recall around 70%. I rerun this at STOP 2 with values measured on development cameras.

## Defaults I picked

- **Detector:** RT-DETRv2 R18 (`PekingU/rtdetr_v2_r18vd`, revision pinned), person class, confidence 0.5, its standard input size. Never changed after seeing results.
- **Segmentation:** SAM 2.1 small, prompted with label boxes.
- **Zones:** 6x4 grid by foot point (bottom centre of the box). Usable with 20+ distinct tracks and 5+ suitable donors. Boxes cut off by the frame edge are excluded.
- **Merging duplicates:** same clip, median IoU >= 0.8 over the frames they share.
- **Linking consecutive tracks:** same clip, gap of at most 1 second, similar height (within about 25%), position overlap >= 0.5 after allowing for motion, and only one possible match on each side. Unclear cases stay separate.
- **Track to zone:** each track belongs to the zone where it spends most frames, and is scored only on keyframes whose foot point is inside that zone. Up to 5 keyframes per track, spread out.
- **Recall:** averaged per track, then per zone. IoU >= 0.5 for real and synthetic people.
- **Which footage:** real recall uses the original video, since that is what the hypothesis is about. Real recall on the re-encoded copy is also reported.
- **Synthetic people:** 30 placements per usable zone, from at least 10 donors where available, at foot points drawn from real labels in that zone.
- **Synthetic true box:** the full body of the pasted person, before occlusion, because that is how MEVA boxes are drawn. Placements hidden completely stay in and count as misses, as in MEVA. *(You decided this after step 4 showed that MEVA boxes include hidden parts. It replaces your change 7, visible pixels only.)*
- **Fixed-object masks:** drawn from the scene only (background images), never from detector output. An object hides a person if its base is lower in the image than the person's feet. The same masks and the same depth rule are used for real and synthetic people.
- **Height baseline:** zones ranked by median labelled person height in pixels.

## Steps and how each is verified

1. **Setup.** uv project (Python 3.11, same torch versions), `.claude/settings.json` as you gave it, `.gitignore`, short `CLAUDE.md`, `SPEC.md`.
   *Verify:* torch sees the GPU; CodeFormer venv unchanged; no video, weights or raw output tracked by git.
2. **Labels and manifest.** Parse, merge, link, and record each clip's role, split and viewpoint.
   *Verify:* tests for both spellings, merging and linking; counts match the tables above.
3. **Download.** Resumable, 4 at a time, size-checked, 20 GB cap enforced (later raised to 29 GB).
   *Verify:* interrupt and resume one download; every file decodes; every clip is colour and matches its camera's viewpoint.
4. **Look at labels.** Overlay boxes on real frames, plus a sample of merged and linked tracks.
   *Verify:* boxes line up in time and position; linked tracks really are one person; check how MEVA draws hidden people. *(Result: full estimated body, including hidden parts, on G419, G420, G424 and G340.)*
5. **Real recall, development cameras only.**
   *Verify:* recall varies between zones beyond chance (permutation test p < 0.05, and at least 10 points between the 25th and 75th percentile zones). **If not, I stop and tell you.**
6. **Real-data ceiling, development cameras.** Split each zone's tracks into random halves many times, correlate the halves, correct for the halved sample (Spearman-Brown), and take the square root. That is the highest correlation real recall allows. **Below 0.75, I tell you at STOP 2.**
7. **Compositor.**
   - Donors are chosen from labels in donor clips, never from detector hits, and are at least as tall as the target, so never enlarged. "Tall enough" compares the usual labelled height where the donor stood with the usual height at the target spot.
   - Paste a moving 2-second segment, scaled by foot position using labelled heights, with matched lighting and soft edges.
   - Hide the parts behind fixed foreground objects, using the fixed-object masks.
   - Labels are incomplete, so check that each spot is empty by background difference, not with the detector.
   - Re-encode with the source clip's codec settings.
   *Verify:* tests for scaling, full-body boxes and the depth rule; visual check for wrong scale, floating feet and visible edges.
8. **Controls, development cameras.** At least 1,000 placebo patches, identity pastes and the height baseline.
9. **Secondary test.** Apply two fixed blurs (Gaussian, sigma 2 and 8 px) and two fixed darkenings (brightness x 0.35 and x 0.06) to frames with real people and frames with synthetic people. Report the recall drop per zone for each. Never part of the verdict.
10. **Statistics, `verify` and report.** Raw detections are saved; every report number is recomputed from them.
    *Verify:* on simulated data with a known answer, check how often the intervals contain it. If that is far from 95%, I tell you before anything is frozen.
11. **Fresh subagent review** against SPEC.md: data leakage, statistical errors and missing requirements only. Fix real findings.
12. **STOP 2.** I show you the development result, the ceiling, the three controls, the updated verdict chances, 40 randomly chosen composites (seeded, development cameras), and **PREREGISTRATION.md as an uncommitted draft**.
13. **After you approve:** commit PREREGISTRATION.md, then score the held-out cameras in one run covering real people, synthetic people, placebo, identity and the secondary test. Then write the one-page REPORT.md.

Compositor fixes may respond only to visible defects or failed controls, never to the correlation. Each one is logged.

## Details fixed while building, before any synthetic person was scored

- **More donor clips.** With 2 donor clips per camera, 7 held-out zones had fewer than 5 people tall enough. `more_donors.py` added 29 donor clips (3.6 GB, about 18 GB in all) by a label-only rule. Scored clips did not change.
- **Placebo:** person-sized rectangles of scenery from the same camera's donor clips, pasted with the same blending and re-encoding. A patch counts as triggered when a confident person detection overlaps it with IoU 0.5 or more. The same frame of the unedited, re-encoded clip is the comparison.
- **Identity:** real people in scored clips who pass the donor rules. Each is cut out, replaced by the empty background, and pasted back in place. Agreement is the share of people whose hit or miss matches the unedited, re-encoded clip.
- **Whole people only.** Every cutout, development and held-out, must show one whole person, standing or walking, with nothing attached. Seated people are rejected because they would float without their seat.
- **Turns.** Donors take turns within a zone. One who fails at 20 spots, for example by walking out of the zone, loses that turn.
- **Placements.** 30 per zone, or as many as fit when a zone is almost never empty (G421 1,2 has 28, 2,2 has 13 and 3,2 has 23).
- **Usable zones are settled before scoring.** A zone whose placements come from fewer than 5 distinct donors is dropped and listed. After the changes below: 28 of 32 development zones (dropped: G419 2,2 and 3,2 and G420 4,2, nearly all closed door, and G423 3,3 with 4 donors) and **51 of 64 held-out zones**. Dropped held-out zones: all 4 of G341 (only 2 donors on the camera), all 5 of G638 (4 donors on the camera), G421 1,2 (4), 1,3 (2) and 2,2 (4), and G331 2,3 (1). **51 is below 60, so the rule above calls for the two reserve cameras.** You approved that, see "G505 and G506" below.

### Compositor changes, each for a visible defect

| Seen | Change |
|---|---|
| Two G420 cutouts were shredded or had lost their legs | Outline must be solid and have all four quarters of the body |
| Some development cutouts showed a car door, a wall fragment, dark blobs or a cyclist | Cutouts that do not show one whole person are rejected by eye, before any detection, and listed in `rejected_donors.json`. The same is done for held-out donors |
| Stray specks around a G419 cutout | Only the largest piece of each outline is kept |
| People standing on closed doors on G420, because real people were labelled through open doors | Closed doors and walls are marked "no standing" (G420, G421). Real people are scored as before |
| The review before STOP 2 found zones with as few as 5 placements: one donor who walks too far used up every attempt (G420, G341) | Donors take turns, see above. Busy G421 zones ran out of attempts, so the limit was raised. Both fixed before any synthetic person was scored |
| The identity control failed on development cameras: 94.7% agreement against 95%, with all 9 disagreements missed after pasting. Pasted people had lost a rim one pixel wide, which thins the limbs of small people | The outline is no longer trimmed; only the area that colours are taken from is. Placebo and identity were scored again. No synthetic person had been scored |
| Seated people without their seat on held-out G331; none on development cameras | Rejected by eye, see above |
| G423's table and coats moved between clips | Fixed-object marks now belong to a clip's own layout |

### Second mask pass, after the development results were seen

You asked me to explain two G424 zones (2,1 and 5,1) and to fix only visible defects or wrong masks. The pasting showed no defect. The masks had gaps, so they were redone. This came **after** the development correlation was known, so both development results are kept: `results/development_before_mask_fix.json` and `results/development.json`. Every gap found was fixed, whichever way it moved the numbers.

It took three rounds. In the first I looked at every camera in overview but zoomed in only where I suspected a gap, which is not one standard. In the second I looked at all 96 zones with enough real tracks (32 development, 64 held-out) up close, in every scored clip, under this standard:

- Mark every fixed object about 3 pixels wide or more that can stand in front of someone whose feet were labelled in that camera, in each clip where it stands.
- Its base is its lowest visible row. For something that hangs, such as a basketball hoop, the base is the front of the bleachers behind it.
- Read marks from background images only. People, moving cars and their ghosts are not marked.
- Doorways: only the fixed frame is marked, never a door that swings open. The frame's base is set at the back of the threshold, so that someone in the doorway counts as in front of it.
- Rows of chairs (G299, G330): the feet of most chairs are out of sight, so a visible bit of chair gets a base 0.7 of a chair height below it, but never below the front row's feet.
- Railing bars (G419, G420) are found by a filter, and light hid different bars in different clips. A bar now counts if at least two scored clips show it.

In the third, a fresh reviewer viewed all 96 zones, zoomed in on parts of 13 cameras (not G331), and found errors in the second: chair bases too high in G299 and G330, the G336 shelter drawn as a solid block, doors marked in G341 and G421, and smaller ones in six cameras. All were fixed, and the reviewer confirmed the fixes.

The table gives all mask changes up to now, including those of the next section, against the masks of the first development result. A zone counts as changed if the hidden share of at least one scored person, real or pasted, moved by more than 1 percentage point. The same object drawn for several clips counts once.

| Camera | Outlines added or redrawn | Outlines removed or replaced | Zones changed | What |
|---|---|---|---|---|
| G419 | 51 | 8 | 5 of 6: 2,3; 3,2; 3,3; 4,2; 4,3 | Stair wall, post, handrails and railing bars traced by hand; door posts |
| G420 | 72 | 9 | 6 of 6: 1,3; 2,2; 3,2; 3,3; 4,2; 4,3 | Railings as rails and bars instead of a block; door frames |
| G423 | 61 | 13 | 5 of 6: 2,1; 2,2; 2,3; 3,2; 3,3 | Tables with legs, bins, boxes, coats and chairs, for each clip |
| G424 | 43 | 4 | 4 of 6: 2,0; 4,0; 5,0; 5,1 | Lamp posts, bus shelter, booth, buses, parked cars, traffic cones |
| G340 | 39 | 5 | 2 of 2: 2,0; 3,0 | Two shelters with bins and bench, signs, trunks, parked cars |
| G328 | 50 | 5 | 4 of 6: 2,2; 3,2; 4,2; 4,3 | Lamp posts, shelters, spruce, cones, parked cars, for each clip |
| G299 | 229 | 76 | 9 of 10: 1,1; 1,2; 2,1; 3,1; 3,2; 4,1; 4,2; 5,1; 5,2 | Chair rows with the right base; tables, carts, hoop, rack |
| G330 | 435 | 131 | 14 of 14: 0,1; 0,2; 0,3; 1,1; 1,2; 1,3; 2,1; 2,2; 3,1; 3,2; 4,1; 4,2; 5,1; 5,2 | Platform rails, benches and chair rows; tables, hoop, speakers |
| G336 | 47 | 16 | 4 of 8: 2,1; 3,1; 3,2; 4,1 | Shelter as roof, posts and panels; lamp posts, cones, cars |
| G341 | 71 | 50 | 4 of 4: 3,1; 3,2; 4,1; 5,0 | Benches, columns, canopy, bins, tree edges, cars |
| G436 | 72 | 20 | 8 of 9: 0,0; 0,1; 1,0; 1,1; 2,0; 3,0; 4,0; 5,0 | Lamp posts for each day; saplings, fence, trunks, shrubs, cones |
| G421 | 407 | 86 | 9 of 9: 0,1; 1,1; 1,2; 1,3; 2,1; 2,2; 3,1; 3,2; 4,1 | Sofas, tables with legs, chairs, counters, door frames, plants, bags |
| G331 | 19 | 15 | 4 of 5: 1,1; 2,1; 3,1; 4,1 | All benches, partition wall, cash machine, sign, chairs |
| G638 | 37 | 25 | 4 of 5: 1,2; 2,1; 3,2; 5,2 | Steel tower, bins, bicycles, bushes, walls |

Cutouts were already chosen and checked, so donors stay the listed people at the listed frames whatever changes in the marks.

### Sizes, feet, doors and cutouts, after you found defects in the 40 composites

You saw people taller than the door beside them, feet above the floor and rough cutouts. I had looked at the same sheet and missed them. This again came after the development correlation was known, so the results before it are kept in `results/development_before_scale_fix.json`.

**Audit.** Every placement on all cameras was compared with real people who were labelled standing close by: at most 160 pixels (half a zone) to the side, and rows within 5% of the person's height, widened to 10% and 15% until 5 tracks were found. All three scored frames count and the worst one is kept. Labels only, no detector. A placement passes at 0.8 to 1.25 times the real height. Where fewer than 5 people were near, it is reported as "not checkable" instead of passed.

| Camera | Outside before | Outside after | Not checkable before | Not checkable after |
|---|---|---|---|---|
| G419 | 25 of 180 | 1 of 180 | 2 | 2 |
| G420 | 0 of 150 | 0 of 150 | 8 | 15 |
| G423 | 5 of 180 | 0 of 180 | 0 | 0 |
| G424 | 7 of 180 | 0 of 180 | 69 | 74 |
| G340 | 7 of 60 | 0 of 60 | 32 | 37 |
| G328 | 2 of 180 | 0 of 180 | 106 | 111 |
| G299 | 8 of 300 | 0 of 450 | 21 | 50 |
| G330 | 55 of 420 | 14 of 480 | 12 | 6 |
| G336 | 1 of 240 | 0 of 450 | 78 | 115 |
| G341 | 5 of 120 | 0 of 120 | 35 | 32 |
| G436 | 7 of 270 | 0 of 330 | 168 | 141 |
| G421 | 15 of 258 | 0 of 330 | 0 | 1 |
| G331 | 10 of 150 | 0 of 180 | 50 | 46 |
| G638 | 15 of 150 | 0 of 240 | 77 | 60 |
| G505 | added later | 0 of 180 | | 129 |
| G506 | added later | 0 of 150 | | 48 |
| **All** | **162 of 2838** | **15 of 3840** | 658 | 867 |

"After" is the final layout, so it has more placements than "before". The 15 that remain are listed in `audit_sizes.json`. 14 are on G330 zones 0,1 and 0,2, where a platform, steps and the gym floor meet, and one is on the G419 stairs. People at the same image spot stand at different depths there, so the comparison itself is unreliable. A fresh reviewer confirmed this on the earlier layout, where 13 were in the same two G330 zones. `python -m proofofsight.audit` repeats the audit.

Two earlier versions of the audit were too weak and are not used: the first looked 480 pixels to the side, which is another depth on the tilted G419, and the second counted seated people as standing. Both were replaced before any new detection.

| Seen | Cause | Change, the same on every camera |
|---|---|---|
| Pasted people too tall or too small, up to 1.5 times on G340 | Three parts. Size was taken from the median of the 15 nearest labelled people; where labels are few or lie to one side of the spot, that median belongs to another depth. How tall a donor looked against the people around them where they were filmed was carried into every paste. And seated people's labels counted as standing height | Height grows in a straight line with the foot row on flat ground, so a robust line is fitted through the 50 nearest people labelled standing (label at least 2.2 times as tall as wide) and read at the spot. It was chosen by predicting real heights with one track left out at a time: predictions of standing height outside the 0.8 to 1.25 range fell from 2.2% to 0.6% when seated people were left out. Every pasted person gets exactly that height |
| Feet slightly above the floor | Labels are drawn a little loose, and each donor hung by their own label | Soles are put where real soles usually are on that camera |
| People standing on closed doors and walls (G419, G423, G421, G638, G341) | Real people were labelled in the open doorway, or the marks stopped short of the wall's foot | Doors and walls are marked "no standing" along the line where they meet the floor, for each clip. The rule looks at the soles in all three scored frames |
| Legs in front of the bins at the G340 shelter, and other masks 5 to 10 pixels off | Objects missing from the masks or drawn loosely | Marks of all 14 cameras redrawn from the background images, see the table above |
| Three people pasted over a real seated person on G331 | Someone who stays all clip becomes part of the background image, so the "is it empty" check missed them | Such people are marked "occupied" and nobody is pasted over them |
| Someone in front of a slanted G331 bench drawn behind it | One base row for a bench that stands at an angle | A base can now follow the bench's front legs |
| People pasted inside parked cars on G424, G340 and G328 | Real people had stood there in clips without that car | Where a parked vehicle covers the soles, a real person must have been labelled there in the same clip |

Fresh reviewers looked for these faults on all 14 cameras without the detector, twice. The second time, sizes, feet, doors and staying people were clean, and the faults in the last two rows of the table were found and fixed. Known and left as they are: on G330 5 of 420 people on the platform are 15 to 20% too short; the lower panels of the G336 shelter let a faint shape through but hide pasted legs fully (12 of 30 in zone 4,1); some donors have a thin pale or blue rim.

**Standard for cutouts.** It judges the outline only. Every cutout, including those rejected before, was judged again in the three scored frames, brightened alike. Reject if in any of them:

1. *Missing:* a head, arm, hand, leg or foot that the original shows is cut off, or a hole or bite takes away more than about one hand of the person.
2. *Extra:* something that is not the person, or what they wear or carry, is included and is larger than about one hand. A thin rim of ground is allowed.
3. *Torn:* the edge breaks into spikes, strips or shreds longer than about one hand.
4. *Not one whole person standing or walking:* two people merged, someone seated, lying, crouching or riding (bicycle, skateboard), or no person.

Nobody is rejected for being dark, small, blurred, low in contrast or hard to see, or for clothes, pose or things carried. If the picture is too small or blurred to tell whether 1 to 3 happened, the cutout stays. Every rejection is logged with its reason in `rejected_donors.json`; the 221 donors in use are listed in `donors.json`, with the exact frames that were judged.

- **Identity on held-out cameras:** everyone whom the labels allow, at up to 2 moments per person at least 5 seconds apart, instead of 10 people per zone. This was your request for at least 500 pastes: with 171, chance alone could push a good result below 95%. One moment per person gave 473 when this was decided. With the final layout there are 1,370 pastes of 1,034 tracks.
- **Freeze:** `run freeze` writes `frozen.json` with the zones and a hash of each prepared input, including label tracks and background images. The held-out run stops if anything differs from it, or if PREREGISTRATION.md does not record the same hashes.

## G505 and G506, and the review before the second stop

You approved adding both reserve cameras. They were prepared like the others, without the detector: one more donor clip for G506 by the label-only rule (19.87 GB in all, under the 20 GB cap), 11 and 46 fixed-object marks, donors judged by the standard above, sizes audited. No pass rule changed.

**Usable held-out zones then: 60 of 73.** The larger layout below replaces this table: 90 of 97.

| Camera | Usable zones | Dropped, with fewer than 5 donors | Counts for rule 2 |
|---|---|---|---|
| G330 | 14 of 14 | | yes |
| G299 | 10 of 10 | | yes |
| G436 | 9 of 9 | | yes |
| G336 | 8 of 8 | | yes |
| G421 | 6 of 9 | 1,2; 1,3; 2,2 | yes |
| G506 | 5 of 5 | | yes |
| G505 | 4 of 4 | | no |
| G331 | 4 of 5 | 2,3 | no |
| G341 | 0 of 4 | all (2 donors on the camera) | no |
| G638 | 0 of 5 | all (4 donors on the camera) | no |

Six cameras with 52 zones have at least 5, which rule 2 needs. G506 2,1 and G421 3,2 have exactly 5 donors, so they have none to spare. G505 and G506 film the same bus station canopy from opposite ends, and both have a scored clip from 2018-03-07 17:30.

A fresh reviewer, without the detector, checked the slanted benches, the parked-vehicle rule and the two new cameras. The benches, the new marks and the sizes were right. These errors were real, and each fix is the same rule on all 16 cameras:

| Found | Change |
|---|---|
| Mine, before the review: two pasted people on G506 were miniatures, 8 and 14 pixels tall, at the top edge. Real people there are cut off by the picture, and their short labels were taken as full height | Labels that touch the top edge no longer count as heights. A pasted person's box ends at the top edge, as real labels do. Only G506 and G419 have such labels |
| 4 accepted cutouts broke the written standard (G505: 1, G506: 3) | Rejected. 2 more G506 cutouts had been left out without a log entry; both are now logged as rejected |
| 4 development people stood under parked vehicles: the drawn outline follows the body, so the gap beneath it counted as free ground | The ground under a vehicle now counts as covered |
| People beside vehicles parked at an angle were drawn behind them (2 clearly, about 11 slightly), because each vehicle had one base row | A vehicle's base now runs from wheel to wheel, found from the drawn outline. 4 vehicles partly hidden behind others keep a level base |
| One pasted person on G505 covered the head of an unlabelled real man | That placement went with the new plan. All 270 pastes on G505 and G506 were looked at again and none covers anyone |
| The hidden share of pasted people was worked out from a foot row a few pixels above the one used for drawing | Both use the same row. This reaches only figures outside the verdict |

Afterwards I looked at every pasted person near a vehicle on G328, G424, G340 and G436, and found none under or wrongly behind one. This last check was mine, not a fresh reviewer's.

Development was scored again. The result before is kept in `results/development_before_review_fix.json`.

| Development | Before | After |
|---|---|---|
| Pooled correlation | 0.81 (0.66 to 0.91) | 0.81 (0.64 to 0.90) |
| Within cameras | 0.44 (-0.05 to 0.77) | 0.40 (-0.07 to 0.75) |
| Better than height by | 0.30 (-0.05 to 0.69) | 0.29 (-0.07 to 0.68) |
| Average gap, pasted minus real | 19.4 points | 18.5 points |
| Verdict | INCONCLUSIVE | INCONCLUSIVE |

### Stronger blur and darkening

The first levels barely lower recall, so there was little to compare. `levels.py` tried 6 blurs and 7 darkenings on development cameras' real people only and took the one closest to a loss of 17.5 points, the middle of your 15 to 20. One darkening (x 0.06) was added after the first sweep, because its neighbours gave 14 and 24 points. All levels are in `results/levels.json`. Never part of the verdict.

The figures are the current ones, on 26 zones.

| Development | Real people lose | Pasted people lose | Correlation of the losses over zones |
|---|---|---|---|
| Blur, sigma 2 | 2 points | 2 points | -0.30 |
| **Blur, sigma 8 (new)** | 19 points | 31 points | 0.66 |
| Brightness x 0.35 | 1 point | 4 points | 0.33 |
| **Brightness x 0.06 (new)** | 21 points | 43 points | 0.60 |

### The gap is unexplained

Correcting the sizes did not reduce it. On the 26 development zones usable every time it was 15.9 points before the size correction, 20.9 right after it and 20.0 now. Counting only people who were alone, unhidden and upright on both sides leaves 20 points, against 22 without that filter (20 zones).

### Chance of each verdict, with the real layout and development's values

This replaces the table at the top, which used 64 zones and guesses. It uses the final 90 zones, their real track counts, the donor of every planned placement, and the recalls, spreads and noise measured on development. Each row is 1,000 simulated studies, good to about 3 points. Both controls are assumed to hold, and tracks are assumed independent, which is not true for all (see Known limits). `python -m proofofsight.chances` repeats it.

Development's numbers do not fit together: with 0.40 inside cameras and the spread between cameras seen there, the pooled correlation should be about 0.53, not 0.77. One of the three must be off, and five cameras cannot tell which. So each reading is shown.

| Reading | Within cameras | Pooled | Height alone | PASS | NO STATIC ADVANTAGE | FAIL | INCONCLUSIVE |
|---|---|---|---|---|---|---|---|
| spread as measured, pooled follows | 0.40 | 0.53 | 0.48, as measured | 6% | 20% | 22% | 52% |
| spread as measured, pooled follows | 0.39 | 0.53 | 0.33 | 17% | 7% | 21% | 54% |
| spread as measured, pooled follows | 0.41 | 0.54 | 0.64 | 1% | 27% | 19% | 53% |
| spread as measured, pooled follows | 0.44 | 0.57 | 0.48, as measured | 13% | 29% | 12% | 46% |
| spread as measured, pooled follows | 0.46 | 0.59 | 0.33 | 36% | 9% | 8% | 47% |
| spread as measured, pooled follows | 0.44 | 0.57 | 0.63 | 1% | 37% | 12% | 50% |
| pooled and spread as measured, within-camera follows | 0.72 | 0.77 | 0.49, as measured | 84% | 15% | 0% | 1% |
| pooled and spread as measured, within-camera follows | 0.72 | 0.77 | 0.34 | 98% | 2% | 0% | 1% |
| pooled and spread as measured, within-camera follows | 0.72 | 0.78 | 0.64 | 38% | 61% | 0% | 1% |
| pooled as measured, cameras differ more than measured | 0.39 | 0.77 | 0.48, as measured | 64% | 23% | 0% | 13% |
| pooled as measured, cameras differ more than measured | 0.40 | 0.77 | 0.32 | 82% | 7% | 0% | 11% |
| pooled as measured, cameras differ more than measured | 0.40 | 0.77 | 0.63 | 40% | 50% | 0% | 10% |
| pooled as measured, cameras differ more than measured | 0.45 | 0.77 | 0.47, as measured | 73% | 21% | 0% | 6% |
| pooled as measured, cameras differ more than measured | 0.44 | 0.77 | 0.33 | 85% | 8% | 0% | 7% |
| pooled as measured, cameras differ more than measured | 0.45 | 0.77 | 0.63 | 41% | 52% | 0% | 6% |

"Height alone" is the correlation of person height with real recall. "Within cameras" and "Pooled" are what the simulated studies show on average.

## Deviation: the larger held-out layout, after a missed planning gate

You asked for a larger held-out layout only if a simulation showed that INCONCLUSIVE drops by at least 10 points in both cases with a within-camera correlation of 0.40. In one case it dropped 28.4 points. **In the other it dropped 9.96: the gate was missed.** That is within the simulation's own error of about 1.4 points. You overrode the gate on 2026-12-24, before any held-out result was seen: no held-out clip had been given to a detector. **No pass rule changed.** This is the last layout change, whatever the development numbers show.

| If this holds on held-out cameras (60 zones, then about 87) | PASS | NO STATIC ADVANTAGE | FAIL | INCONCLUSIVE | Drop |
|---|---|---|---|---|---|
| **Within 0.40, pooled about 0.58 (gate)** | 9.0 to 13.2% | 28.6 to 32.3% | 7.5 to 9.7% | 54.9 to 44.9% | **9.96** |
| **Within 0.40, pooled 0.81 (gate)** | 43.6 to 69.6% | 15.3 to 17.6% | 0.1 to 0.1% | 41.1 to 12.7% | **28.4** |
| Within 0.45, pooled about 0.61 | 14.3 to 19.0% | 37.5 to 40.0% | 4.1 to 4.8% | 44.0 to 36.2% | 7.8 |
| Within 0.45, pooled 0.81 | 57.6 to 77.4% | 19.5 to 18.4% | 0.0 to 0.0% | 22.9 to 4.2% | 18.7 |
| Pooled 0.81, within about 0.75 | 79.7 to 90.5% | 19.7 to 9.3% | 0.0 to 0.0% | 0.6 to 0.2% | 0.4 |

**Found after the override, before the download:** the estimate had used another camera's heights for G638, which made its donors look taller than they were (6.9 usable zones expected there instead of 6.3). Corrected, the two gate cases drop 9.85 and 27.1 points. All figures are in `results/layout_gate.json`.

**What changed.** Nine held-out cameras go from 4 to 8 scored clips. G638, G331 and G505 also get 8, 3 and 1 more donor clips. G341 gets nothing, because only 2 of its 61 candidates passed the cutout standard. `larger.py` chooses the clips from labels only: the clips already chosen stay, and the extra scored clips follow the rule that chose the first ones. The download cap went from 20 to 29 GB; the clips now take 28.25 GB. The new clips were prepared like the others.

### The final layout

**Usable held-out zones: 90 of 97.** Every zone has 30 placements. All ten cameras were cut and planned again, without the detector.

| Camera | Scored clips | Usable zones | Dropped, with fewer than 5 donors | Donors in use | Marks before and after |
|---|---|---|---|---|---|
| G330 | 8 | 16 of 16 | | 21 | 596, 986 |
| G299 | 8 | 15 of 15 | | 17 | 361, 482 |
| G336 | 8 | 15 of 15 | | 17 | 99, 163 |
| G436 | 8 | 10 of 11 | 0,2 (2) | 18 | 238, 334 |
| G421 | 8 | 10 of 11 | 1,3 (2) | 13 | 577, 906 |
| G638 | 8 | 8 of 8 | | 15 | 113, 180 |
| G505 | 8 | 6 of 6 | | 10 | 11, 22 |
| G331 | 8 | 5 of 6 | 2,3 (1) | 14 | 84, 109 |
| G506 | 8 | 5 of 5 | | 12 | 46, 63 |
| G341 | 4 | 0 of 4 | all (1 or 2) | 2 | 186, 186 |

Nine cameras have at least 5 usable zones, so all 90 count for rule 2 (before: six cameras, 52 zones). Four zones have exactly 5 donors and none to spare: G421 1,2 and 2,2, G638 1,3 and G506 2,1. The controls cover all 97 zones: 1,746 placebo patches and 1,370 identity pastes. The marks of the development cameras did not change.

- **New donors:** 46 candidates were judged by the written standard. I kept 20, and 17 after the review below.
- **Headless G340 cutout:** rejected. The heads of all other cutouts, development and held-out, were looked at again and none is missing. G340 now has 4 donors, so its two zones are dropped and development has 26 usable zones on 5 cameras.
- **Hidden chair feet on G330:** in the new clips the base of a chair whose feet are out of sight comes from the measured height of the same kind of chair, not from the 0.7 rule above. It may be a few pixels off.

A fresh reviewer, without the detector, checked only the new clips, marks and cutouts. All 36 new scored clips have the right view and colour, and none is also a donor clip. All 26 rejections were justified. The errors found:

| Found | Change |
|---|---|
| Three cutouts I had accepted include a piece of ground or shadow larger than a hand (G505: 2, G638: 1) | Rejected. A fourth questioned cutout, G638, is at the limit of about one hand and stays |
| Two chair outlines on G330 reach too high in one clip | Trimmed |
| Mine, before the review: three gaps in the marks of older clips (a bag on G331, a hoop rope on G299, a backboard and rope on G330) | Marked |
| Objects that leave during a clip, such as chairs carried off on G330, stay marked for the whole clip | No change, because it cannot turn a hit into a miss or the reverse in any rule. See Known limits |

| Development | Before | After rejecting the G340 cutout |
|---|---|---|
| Usable zones | 28 | 26 |
| Pooled correlation | 0.81 (0.64 to 0.90) | 0.77 (0.56 to 0.89) |
| Within cameras | 0.40 (-0.07 to 0.75) | 0.40 (-0.07 to 0.75) |
| Height alone | 0.51 | 0.48 |
| Better than height by | 0.29 (-0.07 to 0.68) | 0.29 (-0.11 to 0.71) |
| Average gap, pasted minus real | 18.5 points | 20.0 points |
| Verdict | INCONCLUSIVE | INCONCLUSIVE |

The result before is kept in `results/development_before_head_fix.json`.

**The gain, simulated again on the zones that came out.** Same method, 2,000 studies per case, so a drop is good to about 3 points. Each cell goes from the old 60 zones to the final 90.

| Development values | Case | PASS | NO STATIC ADVANTAGE | FAIL | INCONCLUSIVE | Drop |
|---|---|---|---|---|---|---|
| now | within 0.40, pooled 0.54 (gate case) | 5.9 to 7.4% | 21.1 to 18.1% | 14.1 to 18.9% | 58.8 to 55.5% | 3.2 |
| now | within 0.39, pooled 0.77 (gate case) | 42.0 to 64.6% | 17.4 to 22.3% | 0.3 to 0.2% | 40.3 to 12.9% | 27.4 |
| now | within 0.44, pooled 0.57 | 8.9 to 12.2% | 29.1 to 28.5% | 8.2 to 11.5% | 53.7 to 47.8% | 5.9 |
| now | within 0.45, pooled 0.77 | 51.8 to 72.2% | 22.9 to 21.9% | 0.1 to 0.1% | 25.1 to 5.9% | 19.3 |
| now | within 0.72, pooled 0.77 | 69.0 to 84.8% | 29.5 to 14.4% | 0.0 to 0.0% | 1.5 to 0.8% | 0.7 |
| at the decision | within 0.40, pooled 0.58 (gate case) | 7.2 to 11.5% | 30.0 to 30.9% | 8.3 to 10.6% | 54.4 to 47.1% | 7.3 |
| at the decision | within 0.40, pooled 0.81 (gate case) | 45.1 to 71.8% | 17.0 to 18.8% | 0.1 to 0.1% | 37.8 to 9.4% | 28.4 |
| at the decision | within 0.45, pooled 0.62 | 14.3 to 19.2% | 38.8 to 41.4% | 3.9 to 3.9% | 43.0 to 35.5% | 7.5 |
| at the decision | within 0.45, pooled 0.80 | 55.1 to 77.3% | 20.3 to 19.1% | 0.1 to 0.0% | 24.4 to 3.6% | 20.9 |
| at the decision | within 0.74, pooled 0.80 | 78.0 to 89.6% | 21.3 to 10.2% | 0.0 to 0.0% | 0.7 to 0.2% | 0.5 |

**In the first gate case the larger layout gains less than the decision table shows:** about 7 points with the values used then, and about 3 with today's, because development's pooled correlation fell from 0.81 to 0.77. The other gate case still gains 27 to 28 points. This was known only after preparation. The layout stays, as decided. Figures: `results/layout_final_check.json`.

## Stricter check: nobody counted twice

You asked for this on 2026-12-24, before any held-out result. It is reported and never part of the verdict. Layout, pass rules and the verdict's intervals did not change; every earlier development number is the same as before.

**Places.** Cameras that can see the same people at the same time form one place. I checked this on frames of the same second. My earlier pairs were too narrow: G336 shows people beside the bus station that G341, G505 and G506 film up close, G331 is the inside of that building, and the glass doors in G421 open onto the entrance G638 films. The places are the gym (G299, G330), the bus station and its grounds (G336, G341, G436, G505, G506, G331) and the school entrance (G421, G638). Every other camera is a place of its own.

**What is drawn.** The zones are drawn exactly as for the verdict. Clips of one place that overlap in time at all form one time slot, and whole slots are drawn once for all cameras of the place. Pasted people are drawn once per place. `same_person.json` lists 28 people behind 75 donors, judged by eye from the clips at the same place on the same day; in doubt they count as the same. A zone where nobody is drawn is left out of that resample.

**Fragile.** If the verdict read from these intervals differs, the first lines of REPORT.md and every printed summary say that the result is fragile, and why. The code writes the sentence, and `verify` fails if REPORT.md lacks it.

| | Verdict's intervals | Nobody counted twice |
|---|---|---|
| Development, pooled 0.77 | 0.56 to 0.89 | 0.51 to 0.89 |
| Development, within cameras 0.40 | -0.07 to 0.75 | -0.15 to 0.82 |
| Development, better than height by 0.29 | -0.11 to 0.71 | -0.14 to 0.70 |
| Verdict | INCONCLUSIVE | INCONCLUSIVE, so not fragile |

No two development cameras form one place, so there the check only joins people within one camera (30 time slots; 75 donors are 66 people). Sharing between cameras is tested with made-up people whose answer is known (`tests/test_shared.py`): 40 people filmed by two cameras must give the certainty of 40, not of 80. That test caught an error in my first version, which drew tracks a second time inside the slots and so still treated a shared person as partly separate.

On the held-out layout, with made-up scores and no detector, the check runs through and its intervals are 5 to 13% wider on average. If people were truly independent, it would still call 3 to 11% of results fragile by chance (400 simulated studies per case, `results/shared_check_simulation.json`).

**Limits.** Who is the same person was judged by eye, on small figures in places. People who return in another time slot, on another day or at another place still count as separate. A zone filmed in only one to three slots (13 of 90) gets little spread of its own; it is left out when none of its slots is drawn.

## Also reported, never part of the verdict

- Pooled correlation with each held-out camera left out in turn, with G299 and G330 left out together, with G336, G341 and G436 left out together, and with G505 and G506 left out together.
- Distinct donors per camera, and any zone that lacked suitable donors. By label counts none does so far; that can change once masks are checked.
- Real recall at IoU 0.3, to show the effect of loose labels.
- Pooled correlation without heavily hidden people: anyone whose full-body box is more than half covered by the fixed-object masks is dropped, real and synthetic alike.
- The share of people dropped this way in each zone, for real and synthetic separately.
- The average gap between pasted and real recall over zones, and the "false reassurance" zones: pasted recall at least 60% and real recall at most 30%.
- Pasted and real recall when both count only people who were alone, unhidden and upright.
- The three intervals re-centred on the measured values. Simulations showed that the percentile intervals miss low when the true correlation is high (pooled coverage 0.89 at 0.68, 0.77 at 0.78, 0.30 at 0.89; within cameras lower still).

## Files

`src/proofofsight/`: `labels.py`, `manifest.py`, `download.py`, `zones.py`, `detect.py`, `composite.py`, `controls.py`, `stats.py`, `report.py`, `verify.py`, `run.py`, `levels.py`, `chances.py`, `larger.py`. Tests in `tests/`. Video, weights and raw detections go in the git-ignored `data/`.

## Safeguards

- The detector refuses held-out clips until PREREGISTRATION.md is committed after your approval. The run is logged with the commit and file hash, and a second run is refused. A run that was cut short may finish its missing stages, on the same commit, plan and cutouts only.
- Before that, held-out footage is used only for label overlays, colour and viewpoint checks, fixed-object marks and donor cutouts, never detection or tuning.
- Held-out fixed-object masks are finished and committed before the held-out run.
- `verify` exits non-zero if a number differs, a donor clip is also scored, a held-out camera was used in development, or PREREGISTRATION.md changed after scoring. All four verdicts still exit 0.

## End-to-end check

- `uv run pytest`
- `uv run python -m proofofsight.verify`, plus tests that break each of its four conditions and confirm it exits non-zero
- `uv run python -m proofofsight.run rebuild` rebuilds the held-out detections from the downloaded clips in a new folder and compares the numbers with the published report. Until the held-out run it would have replaced the frozen cutouts and plans; it now refuses to. `--into FOLDER` picks another new folder. In it, `identity/<camera>/chosen.json` stores the full path of each cutout, so that text differs from the published file; nothing else in it does.
- `uv run python -m proofofsight.manifest` fetches the labels of the published clips. It leaves `manifest.json` as it is, because choosing the clips again would undo the later layout.

## After the result

EXPLORATORY.md compares pasted people with starting recall and person height as predictors of the recall lost to blur and darkening. The user asked for it after seeing the result. It uses published figures only and is never part of the verdict. It is the last analysis of phase 1.

## Commit IDs

Before publication, the author name and email were replaced in the first 27 commits, which gave each a new ID. Their files, messages, order and dates did not change. `HELD_OUT_RUN.json` is left as it was written, so it names the preregistration commit by its old ID:

| | Old ID | New ID |
|---|---|---|
| Preregistration | `4ea45e8f8b54fb48f9e0e048273b5f7d71b1b84f` | `866b22a80aacd113ba586408d88c58f415af3508` |

`PREREGISTRATION.md` still has the SHA-256 hash recorded there, `9f0b4f202192056ca5431bff76980abdce88d70a3d47f95f419c70157f179dd2`.

## Known limits

- **Some people count more than once in the verdict's intervals.** 3,760 of 6,559 scored real tracks (57%) come from time slots that another camera of the same place also scores. This grew with the larger layout. (I first reported 35%, with places that were too narrow.) The 137 donors of the usable zones were judged to be 101 different people. Three usable zones have 5 or more donors but fewer than 5 different people: G421 2,2 (3), G421 3,2 (4) and G638 1,3 (4). They stay usable, because the rule counts labelled tracks and the layout is final. The verdict's intervals may be too narrow; see the stricter check.
- Labels identify tracks, not people. The same actors return in many clips.
- Fixed-object masks come from background images, so objects that move, such as opening doors and cars that drive off, are only partly covered. The reverse also happens: an object that leaves during a clip stays marked for the whole clip. Real recall does not use the marks, pasted people only stand where the scene still matches the background, and in the identity control such a mark can only leave a person out. Only two figures outside the verdict can be touched: at most 1.2% of 35,459 real frames on 16 cameras could change sides in "mostly hidden", and at most 3.5% in the gap check.
- **The gap between pasted and real recall is unexplained.** Pasted people stand where and when it is empty. Real people also bend, sit, stand in groups and hide behind each other. But counting only people who were alone, unhidden and upright (box at least 1.8 times as tall as wide) on both sides does not shrink the gap on development cameras, so these differences do not account for it. Correcting the size of pasted people did not reduce it either. The report gives both figures. The cause is not known.
- Viewpoint checks used up to 10 sampled clips per camera. Step 3 checks every chosen clip.
- The result covers these cameras, public footage and one detector. It does not show live performance.

## Needed from you

The git name and email to use for commits. Neither is set on this machine, and I will not guess them.
