# Do pasted people reveal a camera's blind zones?

**Verdict: INCONCLUSIVE.** This test cannot settle the question either way.

Tested on 90 zones of 9 held-out cameras, scored once under the rules in [PREREGISTRATION.md](PREREGISTRATION.md). "Recall" is the share of labelled people the detector found.

| Rule | Result | Met |
|---|---|---|
| 1. Pooled correlation at least 0.6, 95% interval above 0.3 | 0.77 (interval 0.63 to 0.83) | yes |
| 2. Correlation inside cameras: interval above 0 | 0.75 (0.55 to 0.82) | yes |
| 3. Better than person height alone: interval above 0 | 0.77 against 0.67, difference +0.10 (0.00 to 0.19) | yes |
| 4. Placebo patches add at most 2 points of detections | +0.5 points (1,746 patches) | yes |
| 5. Cut-out-and-put-back people agree at least 95% | 94.1% (1370 pastes of 1034 labelled tracks) | **no** |

![Real and pasted recall on G330](results/heatmaps_held_out.png)

*Camera G330, the one with the most usable zones. Zones without a number had too few people to score.*

## Also measured, not part of the verdict

- **Leaving out one camera at a time:** pooled correlation 0.73 to 0.84. Without G299, G330, which film the same area: 0.74. Without G336, G341, G436, which film the same area: 0.67. Without G505, G506, which film the same area: 0.85.
- **Nobody counted twice** (time slots shared by all cameras on a place, and each pasted person, drawn together): pooled 0.56 to 0.82, inside cameras 0.48 to 0.83, against height -0.03 to 0.21. The verdict would be INCONCLUSIVE, the same. 3,760 of 6,559 real tracks come from slots that two or more cameras share; the 137 donors were judged by eye to be 101 different people.
- **Re-centred intervals** (the approved ones run low when correlations are high): pooled 0.65 to 0.86, inside cameras 0.59 to 0.86, against height 0.02 to 0.20.
- **Best correlation the real data allows:** 0.98.
- **Without mostly hidden people:** 0.77 over 90 zones. On average 2% of real and 3% of pasted people per zone were more than half hidden by fixed objects.
- **Gap:** pasted people were found 21 points more often than real people, averaged over zones.
- **False reassurance** (pasted recall at least 60%, real recall at most 30%): no zones.
- **Average real recall:** 46%, or 57% with looser box matching (overlap 0.3). Re-encoding alone moved it from 47% to 47% on 1800 people.
- **Blur and darkening** (points of recall lost by real / pasted people; correlation of the losses across zones): blur 4 / 1, 0.19; strong blur 18 / 24, 0.70; darkening 2 / 4, 0.43; strong darkening 20 / 27, 0.67.
- **Donors per camera:** G299 17, G330 21, G331 14, G336 17, G341 2, G421 13, G436 18, G505 10, G506 12, G638 15. Zones dropped for too few donors: G331/2,3, G341/3,1, G341/3,2, G341/4,1, G341/5,0, G421/1,3, G436/0,2.

Per-zone figures are in [results/held_out.json](results/held_out.json).

## Exploratory, calculated after the result

For mild blur, starting recall alone predicts the recall that real people lose about as well as pasted people do, and person height alone predicts it clearly better. For strong blur, mild darkening and strong darkening, pasted people predict the recall that real people lose clearly better than either starting recall or person height does ([details](EXPLORATORY.md)).

## Limits

- One detector (RT-DETRv2 R18), public daytime footage, 9 cameras at one site. This says nothing about live performance or other detectors.
- Labels cover only people in labelled activities, and count tracks, not individuals. The same actors return.
- Pasted people stand at empty spots and moments; real people also bend, sit, stand in groups and hide behind each other. Counting only people who were alone, unhidden and upright on both sides leaves a gap of 10 points instead of 23 (the 76 zones where this can be compared). **The gap is unexplained.** Correcting the size of pasted people did not reduce it: on the 26 development zones usable both times it was 15.9 points before and is 20.0 now.
- Several cameras film the same place at the same time, so some real people count in two or more cameras, and some donors are the same person filmed twice. The intervals in the table treat them all as separate, so they may be too narrow. "Nobody counted twice" above shows what is left without that.

Footage and labels: Multiview Extended Video with Activities (MEVA), mevadata.org, licensed CC-BY-4.0. Rebuild from the clips with `uv run python -m proofofsight.run rebuild`.
