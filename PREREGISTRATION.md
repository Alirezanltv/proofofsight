# Preregistration

Written before any held-out camera was scored and approved by the project owner on 2026-12-24. It is never edited after this commit.

## Hypothesis

If synthetic people are pasted into footage from a fixed security camera, the zones where a detector misses them are the zones where it misses real people.

## Data

- **Held-out cameras:** G299, G330, G336, G341, G436, G421, G331, G638, G505, G506 of the MEVA dataset (CC-BY-4.0). Eight scored clips per camera, four on G341; donors come from other clips.
- **Development cameras**, used for every fix and check: G419, G420, G423, G424, G340, G328.
- Clips, file hashes and roles: `manifest.json`. Fixed-object marks: `objects.json`. Donors in use: `donors.json`. Cutouts rejected for their outline, with reasons: `rejected_donors.json`.
- **Usable zones:** 90 of 97, settled before scoring: G330 16, G299 15, G336 15, G421 10, G436 10, G638 8, G505 6, G331 5, G506 5. Dropped because their placements use fewer than 5 different donors: all 4 zones of G341, G421 1,3, G436 0,2 and G331 2,3.
- **Deviation from the plan.** The layout first had 60 usable zones from four scored clips per camera. It was to be enlarged only if a simulation showed INCONCLUSIVE dropping by at least 10 points in two cases. One case gave 28.4, the other 9.96: the gate was missed, within the simulation's own error of about 1.4 points. The project owner overrode it before any held-out result was seen. An error in that estimate was found afterwards; corrected, the drops are 27.1 and 9.85. Simulated again on the 90 zones that came out, with the development values below, they are about 27 and 3. No pass rule changed, and this was the last layout change.
- **No held-out clip has been given to a detector.** They were used for labels, background images, object marks and cutting out donors.

## Fixed choices

| Item | Choice |
|---|---|
| Detector | RT-DETRv2 R18, `PekingU/rtdetr_v2_r18vd` at `5650961749fa93567c0d46fc7f43ea4f9e914107`, person class, confidence 0.5, 640 x 640 |
| Hit | Overlap (IoU) of at least 0.5 with the full-body box, for real and pasted people alike |
| Zones | 6 x 4 grid by foot point. Usable with 20 or more real tracks and pasted people from 5 or more donors |
| Real recall | Up to 5 labelled frames per track, inside its main zone; averaged per track, then per zone; original video |
| Pasted recall | 30 placements per zone, 3 frames each; averaged per placement, then per zone; re-encoded video |
| Pasted size | Height of real standing people at the same spot, from a robust line through the 50 nearest labels at least 2.2 times as tall as wide. Never enlarged |
| Where pasted people stand | At foot points of real people. Not on closed doors or walls, not over people who stay all clip, not inside parked vehicles |
| Placebo | 18 person-sized rectangles of scenery per zone (1,746 in all), pasted and re-encoded like people; one frame each. Triggered when a person detection overlaps the patch with IoU of at least 0.5 |
| Identity | Every labelled track that passes the donor rules, at up to 2 moments at least 5 seconds apart, cut out and pasted back in place; one frame each: 1,370 pastes of 1,034 tracks (the same person can have several tracks). Agrees when hit or miss equals that of the same frame re-encoded without edits |
| Correlation | Spearman, over zones |
| Intervals | 95% percentile bootstrap, 10,000 resamples, seed 20261223: zones within cameras, whole tracks within zones, donors within cameras |

## Rules

1. Pooled correlation at least 0.6, and the lower end of its interval above 0.3.
2. Within-camera correlation (cameras with 5 or more usable zones, weighted by zones): lower end above 0.
3. Pooled correlation minus the correlation of median person height with real recall: lower end above 0.
4. Placebo patches trigger at most 2 percentage points more detections than the same places in the re-encoded, unedited clip.
5. Identity pastes agree with the re-encoded, unedited clip at least 95% of the time.

Rules 4 and 5 use all 97 zones that had enough real tracks, not only the 90 usable ones. Rule 2 uses the nine cameras with 5 or more usable zones, which hold all 90 (every held-out camera except G341).

## Verdict, checked in this order

| Verdict | Condition |
|---|---|
| PASS | Rules 1 to 5 hold |
| NO STATIC ADVANTAGE | Rules 1, 2, 4 and 5 hold, rule 3 does not |
| FAIL | At least 30 usable zones, rules 4 and 5 hold, and the upper end of the pooled interval is below 0.6 |
| INCONCLUSIVE | Everything else, including fewer than 30 usable zones or a failed control |

## Stricter check: nobody counted twice

Reported, not part of the verdict. The rules, the usable zones and the intervals above do not change.

Cameras that can see the same people at the same time, even from afar or through a glass door, form one place: the gym (G299, G330), the bus station and its grounds (G336, G341, G436, G505, G506, G331) and the school entrance (G421, G638). The three intervals are computed again, with the same zone draws, but:

- **Real people:** clips of one place that overlap in time form one time slot. Whole slots are drawn, once for all cameras of the place, and everybody in a drawn slot comes along.
- **Pasted people:** people are drawn once per place, not once per camera. `same_person.json` lists donors judged by eye, before scoring, to be the same person. In doubt they count as the same.
- A zone where nobody is drawn is left out of that resample. As in rule 2, a camera counts inside cameras only while 5 zones are left.

The verdict is then read again from rules 1 to 5 with these intervals. **If it differs from the verdict above, the result is fragile. The first lines of REPORT.md and every summary must then say so, and why.** The code writes this, and `verify` fails if REPORT.md does not say it.

## Also reported, never part of the verdict

- **Average gap:** pasted recall minus real recall, averaged over zones.
- **False reassurance zones:** pasted recall at least 60% and real recall at most 30%, listed by name.
- **Gap check:** pasted and real recall when both count only people who were alone, unhidden and upright, on zones with 5 or more of each.
- Pooled correlation leaving out each camera, leaving out G299 and G330 together, leaving out G336, G341 and G436 together, and leaving out G505 and G506 together (the stricter check uses wider groups). G341 has no usable zone.
- The three intervals moved onto the measured values (re-centred). In simulations the percentile intervals run low when the true correlation is high, which works against PASS and slightly towards FAIL. The verdict still uses the percentile intervals.
- Pooled correlation without people whose full-body box is more than half hidden by fixed objects, and the share dropped per zone.
- Real recall at overlap 0.3, and on re-encoded video.
- Recall drops under two blurs (Gaussian, sigma 2 and 8 px) and two darkenings (brightness x 0.35 and x 0.06), for real and pasted people. The stronger ones were chosen on development cameras' real people, to cost them about 15 to 20 points.
- Donors per camera, and zones dropped for too few donors.

## Known before the run

- On development cameras pasted recall was higher than real recall by 20 points on average. Pasted people stand at empty places and moments; real people also bend, sit, stand in groups and hide behind each other. Counting only people who were alone, unhidden and upright on both sides leaves the gap at 20 points (79.2% pasted, 58.8% real) against 22 points without that filter, on the 20 zones where both can be counted. Correcting the size of pasted people did not reduce it: 15.9 points before, 20.9 right after, 20.0 now, on the same 26 zones. **The gap is unexplained.**
- The fixed-object masks, the size of pasted people, their foot placement and the choice of cutouts were corrected after development results were known, each for a visible defect and by one rule for all cameras. SPEC.md gives the rules and the changes. All five development results are kept. The last, on 26 zones: pooled 0.77 (interval 0.56 to 0.89), within cameras 0.40 (-0.07 to 0.75), better than height by 0.29 (-0.11 to 0.71), INCONCLUSIVE.
- Simulated with this layout, the chance of PASS runs from about 1% to 98%, depending on which development values hold. The table is in SPEC.md.
- **Some people count more than once in the intervals above.** 3,760 of 6,559 scored real tracks (57%) come from time slots that another camera of the same place also scores. The 137 donors of the usable zones were judged to be 101 different people. So three usable zones have 5 or more donors but fewer than 5 different people: G421 2,2 (3), G421 3,2 (4) and G638 1,3 (4). They stay, because the zone rule counts labelled tracks. The verdict's intervals may therefore be too narrow. The stricter check shows whether that matters.
- On development cameras the stricter check gives pooled 0.51 to 0.89, within cameras -0.15 to 0.82 and better than height -0.14 to 0.70. The verdict stays INCONCLUSIVE. No two development cameras form one place, so there it only joins people within one camera. Simulated on the held-out layout with independent people, the check calls 3 to 11% of results fragile by chance.
- Marks of objects that leave during a clip stay for the whole clip. This can shift only the "mostly hidden" figure and the gap check, by at most 1.2% and 3.5% of real frames.

## Frozen inputs

Recorded in `frozen.json`. The run refuses to start if any of them differs. All are for the held-out cameras, except the masks, the rejected list, the same-person list and the clip list, which cover all cameras.

| Input | SHA-256 |
|---|---|
| zones | `046c7cb37c2287329f2d807d45d1b947510b8daa93073ebe20338d33ad61a082` |
| donor list | `99175bb77e7ffdb4f71dc91e4ff8d92f1fd984420da75592950e83f811f48145` |
| donor cutouts | `1df2f5c8449d0b392f40b819e55e6da2d1ead6d9915df9b14a5e10dffa082412` |
| rejected donors | `f9bb44ae3b2f1af7b0a8fb676b85547bc2531cdf8ff3af106ee997e261b5e9b0` |
| same-person list | `74db43bb98cf5f704fbade56f92ddb25b7f5ee240d84f32f5c092b1bf44f0b32` |
| fixed-object masks | `e1dbce4a7e31bd7e067bb4fe32cbc8d3e65d21991e814b19df7d59359c3f60f4` |
| background images | `4d0acae7484c12dd82a2fad8a2f68ce4e33dffb69c81494b632c162501b1780e` |
| label tracks | `7518464a19cea9d3fd85c719c886801bf54ff8bbd70ad2dd9b6a4cc72b994696` |
| clips and roles | `68469a25b8d09f0777d88387cc548b3ad45d6a1169f45a1ab9fd012f0e25d582` |
| placements and placebo patches | `b69f88bffd97695e0117d339392cb6b0ba4cd692638d497eef7cd960bf89dbed` |
| identity people | `2c860a17fd9da2f8dc01b89f5b6e5fe5233f4c82a0f8592725e829aca6d523ab` |

Donors per camera: G299 17, G330 21, G336 17, G341 2, G436 18, G421 13, G331 14, G638 15, G505 10, G506 12.

## Run

Held-out cameras are scored once, with the code at the commit logged in `HELD_OUT_RUN.json`. If the run is cut short, only the missing stages run, on the same commit, plan and cutouts. It does not start with fewer than 45 usable zones. Results are published whatever the verdict.
