# Exploratory: do blur and darkening hurt real and pasted people in the same zones?

**Calculated after the result was known.** None of this was preregistered as a test, and it does not count towards the verdict, which stays INCONCLUSIVE. See [REPORT.md](REPORT.md) for the result.

- For mild blur, starting recall alone predicts the recall that real people lose about as well as pasted people do, and person height alone predicts it clearly better.
- For strong blur, mild darkening and strong darkening, pasted people predict the recall that real people lose clearly better than either starting recall or person height does.

The drops and their correlations came with the one scoring run. Everything else here was worked out afterwards from the published figures in [results/held_out.json](results/held_out.json); nothing was scored again.

## Do the drops agree?

Points of recall lost, averaged over 90 zones. Agreement is the rank correlation of the two drops across zones, with a 95% interval.

| Change | Lost, real | Lost, pasted | Agreement | Agreement without low zones |
|---|---|---|---|---|
| Mild blur | 3.9 | 1.5 | 0.19 (-0.02 to 0.39) | 0.20 |
| Strong blur | 18.3 | 23.6 | 0.70 (0.57 to 0.79) | 0.70 |
| Mild darkening | 1.8 | 3.8 | 0.43 (0.28 to 0.58) | 0.49 |
| Strong darkening | 20.4 | 27.3 | 0.67 (0.56 to 0.76) | 0.64 |

**Caution:** zones that start near zero cannot lose much, whatever happens to the picture. That alone can make real and pasted drops look alike. The last column leaves out the 13 zones where real or pasted recall starts below 10%. The agreement hardly changes, so near-zero zones do not explain it.

## Is something simpler just as good?

Rank correlation of each predictor with the real loss, on the other 77 zones. For pasted people the predictor is their own loss. A minus sign means that zones with more of it lose less; it predicts just as well as a plus.

**Points of recall lost**

| Change | Pasted people | Starting recall, real | Starting recall, pasted | Person height |
|---|---|---|---|---|
| Mild blur | 0.20 | -0.21 | -0.34 | -0.52 |
| Strong blur | 0.70 | -0.02 | -0.34 | -0.47 |
| Mild darkening | 0.49 | 0.07 | -0.25 | -0.23 |
| Strong darkening | 0.64 | 0.08 | -0.28 | -0.28 |

**Relative loss** (points lost divided by starting recall)

| Change | Pasted people | Starting recall, real | Starting recall, pasted | Person height |
|---|---|---|---|---|
| Mild blur | 0.24 | -0.47 | -0.51 | -0.64 |
| Strong blur | 0.85 | -0.55 | -0.69 | -0.74 |
| Mild darkening | 0.49 | -0.07 | -0.31 | -0.26 |
| Strong darkening | 0.84 | -0.39 | -0.63 | -0.55 |

**Lead of pasted people:** 95% interval of the difference in strength, for points lost; for relative loss. Above 0, pasted people are ahead.

| Change | Over starting recall, real | Over starting recall, pasted | Over person height |
|---|---|---|---|
| Mild blur | -0.28 to 0.27; -0.50 to 0.07 | -0.39 to 0.14; -0.52 to 0.01 | -0.50 to -0.12; -0.60 to -0.19 |
| Strong blur | 0.40 to 0.76; 0.15 to 0.48 | 0.15 to 0.55; 0.04 to 0.28 | 0.05 to 0.41; 0.01 to 0.22 |
| Mild darkening | 0.12 to 0.58; 0.17 to 0.57 | 0.08 to 0.41; 0.02 to 0.36 | 0.05 to 0.46; 0.02 to 0.43 |
| Strong darkening | 0.30 to 0.69; 0.27 to 0.66 | 0.16 to 0.56; 0.10 to 0.36 | 0.16 to 0.54; 0.16 to 0.42 |

- "Clearly better" means that all intervals of the lead are above 0, on both kinds of loss. "Clearly worse" means both are below 0. For anything else this page says "about as well".
- Zones in the middle could lose the most, which a rank correlation would miss. So a curve was fitted too, and tested on zones it had not seen. Share of the variation in points lost that is explained, pasted people's loss against a curve through real starting recall (below 0% is worse than guessing the average): mild blur 7% against -2%; strong blur 42% against -3%; mild darkening 21% against -3%; strong darkening 36% against 0%.

## Limits

- All intervals redraw zones only, not people, so they are probably too narrow.
- Several comparisons were made on the same zones after seeing the result. Treat them as ideas to test on new cameras, not as findings.
- Mild blur is a Gaussian of 2 px and strong blur of 8 px. Mild darkening is brightness x 0.35 and strong darkening x 0.06. REPORT.md calls the mild ones just blur and darkening. They are applied to the whole picture; real bad weather or night footage was not tested.
