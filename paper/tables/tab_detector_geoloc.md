**Table 5. Geolocation from labelled vs out-of-fold detector boxes (HPWREN, 2016-21; 80 fires triangulated from labelled boxes)**

| boxes | threshold | rays with a bearing | rays on a labelled plume | bearing vs labelled ray, median (IQR) deg | fires | labelled fires found | fires within 3 km of a labelled fire | mislocated fires (> 3 km) | matched to a WFIGS incident (chance) | error vs origin, median (IQR) km | LOFO error uncal -> cal, median km | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| labelled boxes | - | 1877 | - | - | 80 | - | - | - | 58 (72%; 3%) | 5.9 (2.5-9.2) | 5.88 -> 2.69 (n=58) | 0.004 |
| detector boxes, date-blocked CV (out-of-fold) | fold (0.15-0.18) | 1209 | 1053 (87%) | 0.26 (0.10-0.84) | 73 | 54/80 (68%) | 55 (75%) | 18 (25%) | 48 (66%; 3%) | 6.1 (2.4-9.4) | 6.39 -> 2.85 (n=48) | 0.035 |
| detector boxes, date-blocked CV (out-of-fold) | 0.06 | 1616 | 1222 (76%) | 0.29 (0.11-0.86) | 98 | 55/80 (69%) | 56 (57%) | 42 (43%) | 57 (58%; 3%) | 5.8 (3.5-9.7) | 6.08 -> 3.93 (n=57) | 0.431 |
| detector boxes, location-blocked CV (out-of-fold, unseen towers) | fold (0.08-0.18) | 1264 | 1059 (84%) | 0.29 (0.11-0.89) | 75 | 56/80 (70%) | 56 (75%) | 18 (24%) | 51 (68%; 4%) | 5.5 (3.4-9.2) | 5.52 -> 3.15 (n=51) | 0.076 |
