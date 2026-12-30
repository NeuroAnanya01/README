# Brain age from sleep

30 recordings from 30 people, ages 25-56. Both nights of a person are always in the same fold.

| Model | Mean absolute error (years) | 95% CI | r |
|---|---|---|---|
| predict the mean | 10.8 | 9.1 to 12.5 | - |
| ridge | 7.0 | 5.1 to 9.2 | 0.64 |
| random forest | 8.7 | 6.8 to 10.6 | 0.54 |

## What drives the forest's estimate
Error increase when a whole feature family is shuffled:

- spindles_per_min: +0.93 years
- arch: +0.62 years
- sigma: +0.56 years
- slow_wave_amp: +0.30 years
- alpha: +0.06 years
- beta: +0.04 years

Importance shows what the model uses, not what causes ageing. Models like this pull estimates toward the average age, so young people look older and old people younger. Do not read one person's gap as a health measure.
