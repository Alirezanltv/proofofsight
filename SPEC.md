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
| Reserve, held out | G505 (4), G506 (5) | 9 | 4 scored + 2 donor | 1.8 GB |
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
3. **Download.** Resumable, 4 at a time, size-checked, 20 GB cap enforced.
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
9. **Secondary test.** Apply one fixed blur (Gaussian, sigma 2 px) and one fixed darkening (brightness x 0.35) to frames with real people and frames with synthetic people. Report the recall drop per zone for each. Never part of the verdict.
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
- **Placements.** 30 per zone, or as many as fit when a zone is almost never empty (G421 2,2 has 22 and 3,2 has 26).
- **Usable zones are settled before scoring.** A zone whose placements come from fewer than 5 distinct donors is dropped and listed. After the changes below: 29 of 32 development zones (G419 2,2 and 3,2 and G420 4,2 are nearly all closed door) and **56 of 64 held-out zones**. Dropped held-out zones: G341 3,1, 3,2, 4,1 and 5,0 (3 donors), G638 1,3 (2) and 3,2 (4), G421 1,3 (2) and G331 2,3 (4). **56 is below 60, so the rule above calls for the two reserve cameras.** That is not done yet.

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

Counts are against the masks of the first development result. An object can have several outlines, and a field of chairs counts once.

| Camera | Outlines added or redrawn | Outlines removed or replaced | Zones where someone's hidden share changed | What |
|---|---|---|---|---|
| G419 | 3 | 2 | 5 of 6: 2,2; 3,2; 3,3; 4,2; 4,3 | Railing bars found in all light; the doors' fixed centre post |
| G420 | 6 | 1 | 4 of 6: 1,3; 2,2; 3,2; 4,2 | Door frames and the wall beside the door; railing bars |
| G423 | 8 | 3 | 5 of 6: 2,1; 2,2; 2,3; 3,2; 3,3 | Bins, coats on chairs and boxes, per clip; coats that were drawn in the wrong place |
| G424 | 31 | 0 | 3 of 6: 4,0; 5,0; 5,1 | Lamp posts, bus shelter with planters, parked cars, traffic cones, bench |
| G340 | 18 | 0 | 2 of 2: 2,0; 3,0 | Two shelters, signs, tree trunks, a parked car |
| G328 | 29 | 6 | 4 of 6: 2,2; 3,2; 4,2; 4,3 | Bus shelter, lamp post, sign, tree, picnic table; parked cars that were missing or drawn in part |
| G299 | 23 | 1 | 7 of 10: 1,1; 2,1; 3,1; 4,1; 4,2; 5,1; 5,2 | Chair rows given the right base; tables, carts, hoop, rack, bins |
| G330 | 31 | 13 | 12 of 14: 0,1; 0,2; 1,1; 1,2; 2,1; 2,2; 3,1; 3,2; 4,1; 4,2; 5,1; 5,2 | Chair rows given the right base; tables, hoop, speakers, bins; three marks that were not chairs removed |
| G336 | 20 | 2 | 3 of 8: 2,1; 3,1; 4,1 | Shelter redrawn as roof, posts and panels instead of a block; lamp post, cones, bins, a car |
| G341 | 11 | 2 | 4 of 4: 3,1; 3,2; 4,1; 5,0 | Benches, bins, tree and column edges; the double door opened |
| G436 | 43 | 6 | 8 of 9: 0,0; 0,1; 1,0; 1,1; 2,0; 3,0; 4,0; 5,0 | Lamp posts redrawn for each day; saplings, fence, tree trunks, shrubs, cones; a ghost car removed |
| G421 | 35 | 0 | 8 of 9: 0,1; 1,1; 1,2; 1,3; 2,1; 2,2; 3,1; 4,1 | Sofas, tables, counters, door frames, coats and bags |
| G331 | 5 | 1 | 1 of 5: 1,1 | One chair redrawn, because a seated person was included |
| G638 | 6 | 2 | 1 of 5: 5,2 | Dark faces of the steel tower, one edge that covered paving, the left face of a wall |

Donor clips keep their old marks, because their cutouts were already chosen and checked. Placements do not depend on these marks, so no zone or placement changed.

### Sizes, feet, doors and cutouts, after you found defects in the 40 composites

You saw people taller than the door beside them, feet above the floor and rough cutouts. I had looked at the same sheet and missed them. This again came after the development correlation was known, so the results before it are kept in `results/development_before_scale_fix.json`.

**Audit.** Every placement on all 14 cameras was compared with real labelled people whose feet were close by: at most 160 pixels (half a zone) to the side, and rows within 5% of the person's height, widened to 10% and 15% until 5 tracks were found. Where that gave fewer than 5, the fitted line below was used. Labels only, no detector. A placement passes at 0.8 to 1.25 times the real height. Before: 131 of 2,838 outside. After: 14 of 2,826, listed in `audit_sizes.json` with all 131. Nine of the 14 are on the G330 bleachers, where most neighbours sit. `python -m proofofsight.audit` repeats it.

The first version of the audit looked up to 480 pixels to the side. On G419, which is tilted, those people stand at another depth, so the reach was cut to 160 pixels for every camera. That was decided by looking at real people at the same spots, before any new detection.

| Seen | Cause | Change, the same on every camera |
|---|---|---|
| Pasted people too tall, up to 1.5 times on G340 | Two parts. Size was taken from the median of the 15 nearest labelled people; where labels are few or lie to one side of the spot, that median belongs to another depth. And how tall a donor looked against the people around them where they were filmed was carried into every paste, with any error in that median | Height grows in a straight line with the foot row on flat ground, so a robust line is fitted through the 50 nearest labelled people and read at the spot. It was chosen by predicting real heights with one track left out at a time: errors beyond the range fell from 5.1% to 3.1%. Every pasted person now gets exactly that height, whatever they looked like where they were filmed |
| Feet slightly above the floor | Labels are drawn a little loose, and each donor hung by their own label | Soles are put where real soles usually are on that camera |
| Someone standing on a closed door on G419 | Real people were labelled in the open doorway | The doors are marked "no standing", as on G420 and G421. The rule now looks at the soles in all three scored frames |
| Legs in front of the bins at the G340 shelter | The bins were missing from the masks | Bins, bench and centre post added |

**Standard for cutouts.** It judges the outline only. Every cutout, including those rejected before, was judged again in the three scored frames, brightened alike. Reject if in any of them:

1. *Missing:* a head, arm, hand, leg or foot that the original shows is cut off, or a hole or bite takes away more than about one hand of the person.
2. *Extra:* something that is not the person, or what they wear or carry, is included and is larger than about one hand. A thin rim of ground is allowed.
3. *Torn:* the edge breaks into spikes, strips or shreds longer than about one hand.
4. *Not one whole person standing or walking:* two people merged, someone seated, lying or riding, or no person.

Nobody is rejected for being dark, small, blurred, low in contrast or hard to see, or for clothes, pose or things carried. If the picture is too small or blurred to tell whether 1 to 3 happened, the cutout stays. Every rejection is logged with its reason in `rejected_donors.json`; the donors in use are listed in `donors.json`.

- **Identity on held-out cameras:** everyone whom the labels allow, at up to 2 moments per person at least 5 seconds apart, instead of 10 people per zone. This was your request for at least 500 pastes: with 171, chance alone could push a good result below 95%. One moment per person gives 473.
- **Freeze:** `run freeze` writes `frozen.json` with the zones and a hash of each prepared input, including label tracks and background images. The held-out run stops if anything differs from it, or if PREREGISTRATION.md does not record the same hashes.

## Also reported, never part of the verdict

- Pooled correlation with each held-out camera left out in turn, with G299 and G330 left out together, and with G336, G341 and G436 left out together.
- Distinct donors per camera, and any zone that lacked suitable donors. By label counts none does so far; that can change once masks are checked.
- Real recall at IoU 0.3, to show the effect of loose labels.
- Pooled correlation without heavily hidden people: anyone whose full-body box is more than half covered by the fixed-object masks is dropped, real and synthetic alike.
- The share of people dropped this way in each zone, for real and synthetic separately.
- The average gap between pasted and real recall over zones, and the "false reassurance" zones: pasted recall at least 60% and real recall at most 30%.
- Pasted and real recall when both count only people who were alone, unhidden and upright.
- The three intervals re-centred on the measured values. Simulations showed that the percentile intervals miss low when the true correlation is high (pooled coverage 0.89 at 0.68, 0.77 at 0.78, 0.30 at 0.89; within cameras lower still).

## Files

`src/proofofsight/`: `labels.py`, `manifest.py`, `download.py`, `zones.py`, `detect.py`, `composite.py`, `controls.py`, `stats.py`, `report.py`, `verify.py`, `run.py`. Tests in `tests/`. Video, weights and raw detections go in the git-ignored `data/`.

## Safeguards

- The detector refuses held-out clips until PREREGISTRATION.md is committed after your approval. The run is logged with the commit and file hash, and a second run is refused. A run that was cut short may finish its missing stages, on the same commit, plan and cutouts only.
- Before that, held-out footage is used only for label overlays, colour and viewpoint checks, fixed-object marks and donor cutouts, never detection or tuning.
- Held-out fixed-object masks are finished and committed before the held-out run.
- `verify` exits non-zero if a number differs, a donor clip is also scored, a held-out camera was used in development, or PREREGISTRATION.md changed after scoring. All four verdicts still exit 0.

## End-to-end check

- `uv run pytest`
- `uv run python -m proofofsight.verify`, plus tests that break each of its four conditions and confirm it exits non-zero
- `uv run python -m proofofsight.run rebuild` rebuilds the report from the downloaded clips

## Known limits

- G336, G341 and G436 film the same area, and some of their scored clips are from the same minutes (2018-03-07 17:30 all three, 2018-03-13 16:15 G336 and G341). Some real people are therefore counted in more than one camera, and the intervals treat them as independent. G299 and G330 also share an area, but none of their scored clips overlap in time.
- Labels identify tracks, not people. The same actors return in many clips.
- Fixed-object masks come from background images, so objects that move, such as opening doors and cars that drive off, are only partly covered.
- **The gap between pasted and real recall is unexplained.** Pasted people stand where and when it is empty. Real people also bend, sit, stand in groups and hide behind each other. But counting only people who were alone, unhidden and upright (box at least 1.8 times as tall as wide) on both sides does not shrink the gap on development cameras, so these differences do not account for it. The report gives both figures. The cause is not known.
- Viewpoint checks used up to 10 sampled clips per camera. Step 3 checks every chosen clip.
- The result covers these cameras, public footage and one detector. It does not show live performance.

## Needed from you

The git name and email to use for commits. Neither is set on this machine, and I will not guess them.
