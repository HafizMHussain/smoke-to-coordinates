**Table S7. [Caption to be written by the authors.]**

| Model | Chosen (LOYO) | LOYO log score, nats/ignition | Test log score, nats/ignition | Test AUC | Test ignitions in top 10% of cells, % | Test ignitions in top 20% of cells, % | Top-10% share 2019, % | Top-10% share 2020, % | Top-10% share 2021, % |
|---|---|---|---|---|---|---|---|---|---|
| uniform |  | +0.000 | +0.000 | 0.5 | 10.0 | 20.0 | 10.0 | 10.0 | 10.0 |
| kernel density (h 2 km) |  | +0.481 | +0.273 | 0.7163 | 27.9 | 44.0 | 36.0 | 29.0 | 23.2 |
| boosted Poisson, covariates |  | +0.335 | +0.228 | 0.6929 | 29.6 | 46.4 | 32.7 | 30.3 | 27.5 |
| boosted Poisson, covariates + KDE | yes | +0.492 | +0.337 | 0.7302 | 31.0 | 48.6 | 37.3 | 31.3 | 27.8 |

Facts for the caption: 500 m land cells (44063); fitted on 334 ignitions 2016-2018, tested on 784 ignitions 2019-2021; LOYO = leave-one-year-out within 2016-2018; log score = mean of log(n_cells x p) at the ignitions' cells (0 = uniform); covariates: log1p housing within 1 km, log1p housing within 5 km, log distance to housing (km), elevation (km), slope (deg), northness.
