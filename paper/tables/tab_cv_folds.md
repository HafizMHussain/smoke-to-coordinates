**Table S5. [Caption to be written by the authors.]**

| Cross-validation | Fold | Held-out tower locations | Held-out HPWREN images | τ (tuned on validation) | Validation F1 | Held-out P | Held-out R | Held-out F1 | TP / FP / FN | Held-out F1 at τ 0.06 |
|---|---|---|---|---|---|---|---|---|---|---|
| date-blocked | 0 | – | 461 | 0.18 | 0.806 | 0.878 | 0.572 | 0.693 | 230 / 32 / 172 | 0.710 |
| date-blocked | 1 | – | 458 | 0.16 | 0.791 | 0.860 | 0.572 | 0.687 | 233 / 38 / 174 | 0.706 |
| date-blocked | 2 | – | 457 | 0.16 | 0.814 | 0.875 | 0.537 | 0.666 | 217 / 31 / 187 | 0.683 |
| date-blocked | 3 | – | 460 | 0.17 | 0.815 | 0.834 | 0.567 | 0.675 | 236 / 47 / 180 | 0.693 |
| date-blocked | 4 | – | 460 | 0.15 | 0.805 | 0.884 | 0.596 | 0.712 | 251 / 33 / 170 | 0.718 |
| location-blocked | 0 | ml+mlo, om, sjh, smertcs3, tp | 462 | 0.13 | 0.769 | 0.874 | 0.539 | 0.667 | 229 / 33 / 196 | 0.661 |
| location-blocked | 1 | bh, bm, dwpgm, lp, marconi | 459 | 0.18 | 0.800 | 0.791 | 0.562 | 0.657 | 239 / 63 / 186 | 0.632 |
| location-blocked | 2 | rm, sdsc, sm, so, sp, wilson | 457 | 0.10 | 0.788 | 0.826 | 0.541 | 0.654 | 218 / 46 / 185 | 0.644 |
| location-blocked | 3 | bl2, hp, mg, pi, vo | 456 | 0.15 | 0.813 | 0.772 | 0.532 | 0.630 | 210 / 62 / 185 | 0.635 |
| location-blocked | 4 | 69bravo, cp, lo, mw+wc, sclm, smertcs10+smertcs8+smertcs9, syp | 462 | 0.08 | 0.774 | 0.902 | 0.729 | 0.806 | 293 / 32 / 109 | 0.798 |

Facts for the caption: benchmark metric (IoU > 0.1, pooled); fold τ tuned on the 267 non-HPWREN validation images; date-blocked folds = Pacific-date blocks; location-blocked folds = tower locations (cameras <= 1 km apart merged).
