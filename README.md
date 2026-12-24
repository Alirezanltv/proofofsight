# ProofOfSight: hypothesis test

**Question:** if you paste synthetic people into footage from a fixed security camera, are the zones where a detector misses them the same zones where it misses real people?

**Answer so far: INCONCLUSIVE.** Four of the five rules fixed in advance held on 90 zones of 9 cameras. One control on the pasting itself did not (94.1% agreement, 95% needed). Read [REPORT.md](REPORT.md) for the result and its limits, [PREREGISTRATION.md](PREREGISTRATION.md) for the rules, and [SPEC.md](SPEC.md) for the plan. [EXPLORATORY.md](EXPLORATORY.md) holds what was worked out after the result.

## Check the result

```
uv run pytest
uv run python -m proofofsight.verify
```

`verify` recomputes every published number from the saved detections in `data/`, which is not in git.

## Rebuild it from the video clips

```
uv run python -m proofofsight.run rebuild
```

- This cuts out the people, plans the pastes and runs the detector again on all held-out cameras. It then compares the numbers with the published report. It takes about three hours on an RTX 5070 graphics card.
- Everything goes to a new folder, `data/rebuilt-<time>`. Use `--into FOLDER` to choose another; it must not exist yet.
- Once the held-out run is finished, the code refuses to overwrite its cutouts, identity people, plans and detections.
- `identity/<camera>/chosen.json` stores the full path of each cutout, so that text differs from the published file. Nothing else in it does.
- It needs the clips, labels and background images already in `data/`. It does not rebuild those, or the hand-drawn masks.

## Sources

Footage and labels: Multiview Extended Video with Activities (MEVA), mevadata.org, licensed CC-BY-4.0. Detector: RT-DETRv2 R18. Outlines: SAM 2.1. Both are Apache-2.0.
