**Table 3. Video: single-frame detector alone vs with the temporal CNN-LSTM filter, 31 HPWREN test videos (1 frame/min, about 40 frames before ignition)**

| False-alarm budget | Method | τ | False alarms before ignition (% of frames) | P | R | F1 | Fires detected | Time to detection, min: mean (median) | Repo macro F1 |
|---|---|---|---|---|---|---|---|---|---|
| ≤ 1% (val) | YOLO alone | 0.28 | 0.9 | 0.984 | 0.590 | 0.738 | 27 / 31 | 2.4 (1) | 0.750 |
| ≤ 1% (val) | YOLO + CNN-LSTM | 0.64 | 0.3 | 0.995 | 0.644 | 0.782 | 26 / 31 | 4.7 (3) | 0.853 |
| ≤ 2% (val) | YOLO alone | 0.23 | 2.0 | 0.970 | 0.666 | 0.789 | 27 / 31 | 1.6 (1) | 0.802 |
| ≤ 2% (val) | YOLO + CNN-LSTM | 0.44 | 1.7 | 0.976 | 0.702 | 0.817 | 28 / 31 | 5.2 (3) | 0.830 |
| ≤ 5% (val) | YOLO alone | 0.14 | 7.0 | 0.915 | 0.773 | 0.838 | 29 / 31 | 1.0 (0) | 0.834 |
| ≤ 5% (val) | YOLO + CNN-LSTM | 0.27 | 5.2 | 0.934 | 0.770 | 0.844 | 29 / 31 | 3.2 (2) | 0.848 |
| ≤ 10% (val) | YOLO alone | 0.09 | 14.2 | 0.849 | 0.822 | 0.836 | 30 / 31 | 0.8 (0) | 0.828 |
| ≤ 10% (val) | YOLO + CNN-LSTM | 0.15 | 9.9 | 0.889 | 0.816 | 0.851 | 31 / 31 | 3.4 (1) | 0.813 |
| repo default | YOLO alone | 0.2 | 3.1 | 0.957 | 0.710 | 0.815 | 28 / 31 | 1.5 (1) | 0.830 |
| repo default | YOLO + CNN-LSTM | 0.5 | 1.2 | 0.983 | 0.692 | 0.812 | 27 / 31 | 4.4 (3) | 0.853 |

A frame is detected if the detector has a box with confidence ≥ τ (YOLO alone) or if a detector box (confidence ≥ 0.01) has an LSTM probability ≥ τ (YOLO + CNN-LSTM). Detections before ignition are false alarms; ignition = the first frame with a labelled smoke box. Thresholds are chosen on the 31 HPWREN validation videos as the lowest τ whose false-alarm rate there stays within the budget, then applied unchanged to test; repo defaults: YOLO τ 0.20 (README), LSTM 0.5. P, R and F1 are pooled over frames. Time to detection: ignition to the first detected frame at or after ignition, over the fires detected. Repo macro F1: the benchmark's per-video average (videos without any detection are left out).
Benchmark paper (64 test videos, repo macro metric): YOLO alone P 0.805 / R 0.775 / F1 0.790, mean delay 1.76 min; YOLO + CNN-LSTM P 0.793 / R 0.853 / F1 0.822, 1.17 min.
