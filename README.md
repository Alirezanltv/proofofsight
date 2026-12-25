# ProofOfSight: do pasted people reveal a camera's blind zones?

No alerts from an AI camera can mean nothing happened, or that the camera stopped seeing.

**Question:** if you paste synthetic people into footage from a fixed security camera, does a detector miss them in the same zones where it misses real people?

**Verdict: INCONCLUSIVE.** Four of the five rules set in advance held, on 90 zones of 9 cameras in the MEVA dataset, with the RT-DETRv2 R18 detector. Across zones, detection of real and pasted people rose and fell together (correlation 0.77). But a control on the pasting failed: real people cut out and put back got the same answer 94.1% of the time, and 95% was needed.

![Two maps of the same gym camera, with the share of real people and of pasted people found in each zone](results/heatmaps_held_out.png)

## Limits

- Person height alone correlates 0.67 with real recall, against 0.77 for pasted people. That advantage passed its rule by only 0.003, and it fails the stricter check that counts nobody twice.
- One detector, one site, public daytime footage. This says nothing about live performance.
- Pasted people were found 21 points more often than real people. The reason is unknown.
- 57% of real tracks come from moments that more than one of these cameras filmed, so the intervals may be too narrow.
- The preregistration date comes from the author's own commits. No third party timestamped it. The run log names that commit `4ea45e8`; it is now `866b22a` ([why](SPEC.md#commit-ids)).
- The full 21 GB download and the full rebuild were not tested from a fresh clone.

More: [result](REPORT.md), [rules](PREREGISTRATION.md), [plan and log](SPEC.md), [later analysis](EXPLORATORY.md).

## Rerun it

You need Linux, [uv](https://docs.astral.sh/uv/), FFmpeg with x264, an NVIDIA graphics card and about 45 GB of disk.

```
uv sync                                                   # packages, 7 GB
uv run pytest                                             # needs no footage
uv run python -m proofofsight.manifest                    # labels, 0.3 GB
uv run python -m proofofsight.download --splits held_out  # video, 21 GB
uv run python -m proofofsight.footage --splits held_out   # background pictures
uv run python -m proofofsight.run rebuild                 # about 3 hours on an RTX 5070
```

The rebuild uses a new folder and compares every number with the published result. **A full rebuild matched exactly on one machine.** `proofofsight.verify` needs the original detections, which are too large for git, so it fails in a fresh clone.

## Credits

Built with [Claude Code](https://claude.com/claude-code). Code: [Apache-2.0](LICENSE). Footage and labels: [Multiview Extended Video with Activities (MEVA)](https://mevadata.org) by Kitware and IARPA, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), edited ([details](NOTICE)).
