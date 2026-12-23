# ProofOfSight hypothesis test

The approved plan is SPEC.md. Test the hypothesis; never tune towards a yes.

## Checks (run both before every commit)

- `uv run pytest`
- `uv run python -m proofofsight.verify`

## Rules

- No detection or tuning on held-out cameras until PREREGISTRATION.md is approved and committed.
- PREREGISTRATION.md stays an uncommitted draft until the user approves it at STOP 2.
- Never commit video, weights or raw detections; they live in `data/`.
- Never modify `~/ai/restore/CodeFormer/.venv` or system packages.

## Corrections from the user

- MEVA boxes cover the full body, including hidden parts. Synthetic boxes do the same.
- Fixed-object masks come from the scene only, never from detector output.
