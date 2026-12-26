# Project plan

**Title:** How much can the first 3 seconds tell us? Single-station earthquake magnitude estimation from the
vertical P-wave, and its transfer from STEAD to Kazakhstan's QZ network

**Status:** data processed, Gate 1 passed with a warning, split frozen, baselines and CNN trained and scored on validation, Gate 2 passed with a small margin; final test on STEAD and QZ done once. Models are closed: no more changes. Ablation, pick shift, QZ correction and error analysis done; comparison with a GRU and an attention network and training with weights for strong earthquakes done on validation; prediction intervals checked on STEAD test and QZ; learning curve done on validation; report in `report/` updated with all experiments, RMSE and ethics, not yet matched to a rubric. Numbers below come from checks run on
25 December 2026, unless marked *estimate*.

## 1. Questions and claims

| # | Question | How it is answered |
|---|---|---|
| Q1 | Does a small 1D-CNN beat classical P-wave features? | Same records, same windows, paired comparison |
| Q2 | How much does the error fall from 1 to 2 to 3 s? | Separate models for each window, 5 seeds |
| Q3 | How much accuracy is lost on QZ, and why? | Frozen models on QZ; breakdown by distance, station, scale |

A negative answer is a valid result. The project does **not** claim to decide when to issue an alert: only 8
usable QZ records are M5+.

## 2. What the checks showed

| Check | Result | Consequence |
|---|---|---|
| STEAD records after all filters (section 3) | 64,094 records, 28,523 events, 1,452 stations | Enough data |
| Repeated recordings in STEAD | 6,725 of 70,819 usable rows repeat an event and station already present, cut with another start | One is kept; a random split would leak |
| Magnitude distribution | 8,649 records are M4+, only 309 are M5+ | Results by magnitude bin; conclusions about M5+ will be weak |
| STEAD instrument sensitivity in public metadata | One plausible value for 83% of filtered records | The rest are dropped |
| STEAD spectrum (300 local records, M3+) | 0.2–0.5 Hz is about 20 dB below 1–2 Hz; 0.1–0.2 Hz about 49 dB below | Looks high-passed near 1 Hz: use the same band, starting at 1 Hz, for both datasets |
| P arrival inside STEAD records | Often only 4 s after the record starts | Noise window is at most 4 s |
| QZ records, M3+, 10–200 km, S at least 3.5 s after P | 555 records, 455 events; 483 and 419 without quarry blasts | One event listed twice in EMSC was merged |
| Quarry near 41.08°N 70.11°E | All 36 selected events within 30 km happened between 06 and 14 UTC, daytime there; all have type `m` | Removed (72 records); mb is not affected |
| QZ download | 527 files; 28 records are not in the archive, 1 is too short; no gaps, clipping or duplicate files | 526 complete records |
| **Final QZ set** (accepted P pick, at least 10 dB) | 407 records, 361 events; mb: 214 records, 187 events, 8 of them M5+ | mb is the primary QZ test |
| **Final STEAD set** (same 10 dB rule) | 59,496 records, 26,197 earthquakes, 1,445 stations at 1,407 sites | The same rule is applied to both datasets |
| Earthquakes listed twice in STEAD | 978 event ids of the downloaded set repeat an earthquake under another catalogue id | Merged by time and place before the split |
| Random split of records (simulation) | 74% of test records would share an earthquake with train | Shows why the split is by earthquake and site |
| Two catalogue magnitudes of one earthquake | Mean difference 0.12 (both ML, 524 pairs), 0.34 (ML against mb, 203 pairs) | Labels are not exact; scales must not be mixed |
| Noise before P | Rank correlation 0.19 with magnitude in train | Shortcut: models get the signal from P onwards only |
| P picker on 6,000 STEAD records with manual picks | Within 0.5 s in 97% above 20 dB, 92% at 10–20 dB, 38% below 10 dB | Records below 10 dB are not used |
| P picker on 52 QZ records with ISC analyst picks | Median difference 0.03 s; 79% within 0.5 s. In the 11 others the plot supports the automatic pick | Accepted |
| Station ZHTS | Noise about 70 times higher than at TLG; only 26 of 77 records pass 10 dB | Report by station |
| Predicted QZ P time | Rough automatic onset differs by −2.3 to +3.4 s in the middle 90% of records | Predicted P cannot define a 1–3 s window; real picks are required |
| Downloaded windows, all 64,094 | None empty, non-finite, zero-filled or duplicated; 307 of 307 shared records identical to the copy in the earlier project; 0.2% have P less than 3 dB above noise | Data can be used; checksums in `results/data_checksums.txt` |
| Physical sanity | Median peak velocity rises with every magnitude bin and falls with every distance bin | Units and P positions are plausible |
| Central Asian stations in STEAD (networks KR, KC, KZ) | 2,010 records, 1,424 events, 2006–2017, all but 2 of the region's records are mb. Peak velocity is 4–6 times lower than for other mb records of equal magnitude and distance | See below |
| Station KR.DRK | About 500 times too low; lowest noise of all stations with 5 or more records | Removed: its sensitivity is probably wrong |
| CNN with 47,000 parameters on this CPU | 14 s per epoch for 40,000 records | No GPU needed |

**Most important limitation.** Large earthquakes radiate much of their energy below 1 Hz, and STEAD has almost
none left. Underestimation of large magnitudes is therefore expected. Published Pd and tau_c formulas cannot be
applied to this band; the classical features must be refitted on our training set.

**Regional offset.** The three Central Asian networks differ from the rest of STEAD by a similar amount, and agree
with each other on shared events, so a single wrong instrument is an unlikely cause. The regional mb scale or wave
propagation could explain it; which one is not known. In a simple regression the gap equals about 0.7–0.9 magnitude
units (*estimate*), so a model trained on all of STEAD may underestimate magnitudes at QZ too. This is a hypothesis
to test, and it was found without looking at any QZ waveform.

**Gate 1 result.** mb records, first 3 s, compared with a regression on STEAD outside Central Asia
(`results/gate1_offsets.csv`, `results/figures/gate1_amplitudes.png`):

| Set | Records | Median offset, log10 | 95% interval (events) |
|---|---|---|---|
| STEAD, other regions | 13,405 | 0.01 | 0.00 to 0.03 |
| QZ | 214 | −0.41 | −0.48 to −0.35 |
| STEAD, Central Asia | 1,683 | −0.97 | −1.00 to −0.94 |

- QZ amplitude rises with magnitude in every bin, and more than 150 good mb records remain: both conditions hold.
- The level is not the same: QZ is about 2.6 times lower than the main part of STEAD. The gap shrinks as magnitude
  grows and is absent at M5+, although there are only 8 QZ records there. A wrong gain would not behave this way.
- Independent unit check: 20–50 s waves of distant earthquakes at TLG and at KNDC (another network, about 20 km away)
  have correlation 0.95–0.96 and amplitude ratio 0.76–0.78 (`results/qz_units_check.csv`). A gain error large enough
  to explain the gap is ruled out for TLG relative to KNDC.
- Likely reasons are the magnitude scale of small regional events, geology and catalogue selection. They cannot be
  separated with these data. Expect a biased prediction on QZ, probably towards lower magnitudes.
- The gate used all STEAD records and QZ labels as a data check only. No model setting was chosen from it.

### What the diploma project (SeismoAI) already showed

| Experiment there | Result | Meaning here |
|---|---|---|
| Pd at 3 s, fitted and scored on the same 60 events, distance known | error SD 0.76 | Optimistic reference |
| Ridge on 1–3 s QZ features, no distance, 53 training events | event MAE 0.312 / 0.320 / 0.321 at 1 / 2 / 3 s; constant 0.301 | Training on QZ alone did not beat a constant |
| Same models on Uqturpan M7.0 | estimated about 4.6–5.0 at 3 s | Large events are strongly underestimated |
| E3WS pretrained model, station TLG | MAE 0.485; constant 0.265 | A foreign model did not transfer directly |

Their conclusion was that a larger independent training set with held-out stations is needed. That is this project.
It also means **a negative QZ result is likely**, and the report must be built so that it is still informative.

## 3. Data

**STEAD (train, validation, test).** Vertical channel; HH and BH instruments; ML or mb label; M2.5+; distance
10–200 km; manual P pick at least 4 s into the record; S at least 3.5 s after P; one plausible sensitivity
value (10^7 to 2·10^10 counts per m/s); original rate at least 40 Hz; one recording per event and station.
Source: SeisBench mirror. License: CC BY 4.0, as recorded in the earlier project; recheck at download.

**QZ (external test only).** HHZ channel, 7 stations with suitable events, August 2022 to December 2026, M3+,
epicentral distance 10–200 km. Each file holds 40 s before and 40 s after the predicted P.
Waveforms and sensitivities from EarthScope, events from EMSC. Usage terms and citation still to be confirmed.

| QZ set | Role |
|---|---|
| mb (mostly M3.4–4.9) | Primary: agrees with USGS, mean difference 0.05, SD 0.14 on 1,640 regional events |
| `m` (mostly M3.0–3.9) | Secondary: 0.52 lower than USGS on 54 matched events, SD 0.50, so labels are noisy |
| ML | Descriptive only: 25 records |

**Processing, identical for both datasets**
1. Cut from 4 s before P to the end of the 1, 2 or 3 s window. Nothing later is ever read.
2. Remove the mean of the pre-P noise and divide by sensitivity to get ground velocity.
3. Apply a causal 1–15 Hz filter *after* cutting, so future samples cannot leak in. The upper limit is 15 Hz because
   some STEAD channels were recorded at 40 Hz and hold nothing useful near 20 Hz.
4. Keep a record only if the first second after P is at least 10 dB above noise.
5. Model input starts at P. CNN input: waveform divided by its peak, plus log10(peak) as a separate number.

**QZ P picks.** Automatic: first rise above noise near the predicted arrival, refined with the AIC criterion. All 443
accepted picks were viewed on plots by Claude; 6 were corrected (`annotations/qz_corrections.csv`, with reasons;
`results/figures/qz_doubtful_picks.png`). **A person still has to check these six.** Picks outside −10 to +8 s of the
prediction are rejected. Other quarry blasts outside the removed area may remain among type `m`.

## 4. Split

- 80/10/10 by **site** (stations closer than 1 km are one site), separately for Central Asia and the rest. Any
  earthquake present in test is removed from validation and train; any in validation is removed from train.
- Seed 117 was chosen from 200 candidates by the most even distribution of scale and magnitude. No model was used.
  The split is frozen in `splits/stead_split.csv`; tests check 0 shared earthquakes and 0 shared sites.

| Part | Records | Earthquakes | Sites | Central Asia | M5+ |
|---|---|---|---|---|---|
| Train | 29,988 | 18,663 | 996 | 977 | 149 |
| Validation | 3,904 | 3,468 | 124 | 107 | 28 |
| Test | 4,853 | 4,066 | 141 | 338 | 19 |
| Dropped | 20,751 | 5,473 | 977 | 262 | 102 |

- The constant prediction (training median per scale) has validation MAE 0.409, from 0.26 at M2.5–3 to 1.98 at M5+.
- QZ is not used for any choice. For the adaptation experiment only, QZ mb records are split by time:
  before 2025 (125) for adjustment, from 2025 (89) for testing.

## 5. Models

| Step | Model | Purpose |
|---|---|---|
| B0 | Training median, one per scale | Minimum to beat |
| B1 | Linear regression on log peak velocity, log peak displacement, dominant period; one per scale | Classical early warning, refitted |
| B2 | Gradient boosting on 8 features from the same window | Strong non-neural baseline |
| M1 | 1D-CNN, about 50,000 parameters: 4 convolution blocks, global pooling, dropout, plus log10(peak) | Main model |

- All models receive the same magnitude-scale flag (ML or mb) and never receive distance, which is unknown at
  3 s from one station.
- Huber loss, AdamW, early stopping. Tune the learning rate first, then regularisation: at most 12
  configurations on validation. B2 gets the same number of trials.
- 5 seeds for each window length.

**Baseline results on validation** (MAE; 95% interval over earthquakes)

| Model | 1 s | 2 s | 3 s | Mean of per-bin MAE, 3 s |
|---|---|---|---|---|
| B0 | 0.409 (0.395–0.421) | same | same | 0.782 |
| B1 | 0.336 (0.327–0.345) | 0.326 (0.317–0.335) | 0.323 (0.314–0.332) | 0.507 |
| B2 | 0.313 (0.303–0.322) | 0.301 (0.291–0.310) | 0.297 (0.286–0.306) | 0.409 |

- B2 settings were tuned on validation at 3 s (12 trials, all within 0.002 of each other), so its numbers are
  slightly optimistic. **B2 is the model the CNN has to beat.**
- Ten repeated splits inside the training part, mean ± SD at 3 s: B0 0.358 ± 0.021, B1 0.277 ± 0.016,
  B2 0.254 ± 0.016. B2 beats B1 in 29 of 30 comparisons over the three windows.
- Station IU.SNZO (New Zealand, many deep earthquakes) holds 344 of 3,904 validation records. B2 has MAE 0.818
  there and 0.246 elsewhere. The frozen split is not changed because of this; compare the CNN with and without it.
- With shuffled training magnitudes B2 has MAE 0.529, the same as one constant for everything (0.525): no sign of leakage.

**CNN results on validation** (MAE, mean ± SD over 5 seeds; difference is CNN minus B2, 95% interval over earthquakes)

| Window | CNN | B2 | Difference | Without IU.SNZO |
|---|---|---|---|---|
| 1 s | 0.310 ± 0.001 | 0.313 | −0.003 (−0.006 to −0.000) | −0.001 (−0.004 to +0.002) |
| 2 s | 0.296 ± 0.001 | 0.301 | −0.005 (−0.008 to −0.002) | −0.002 (−0.005 to +0.001) |
| 3 s | 0.289 ± 0.001 | 0.297 | −0.007 (−0.010 to −0.004) | −0.004 (−0.007 to −0.001) |

- Settings after 12 trials at 3 s: learning rate 0.003, no dropout, weight decay 0.0001, batch size 64. All trials
  gave 0.289–0.297.
- **Gate 2 passed at all three windows by the rule, but the gain is small.** When whole sites are resampled instead of
  earthquakes, the interval includes zero at 1 and 2 s and ends at −0.0006 at 3 s. This check was added after the result.
- Keeping the best epoch flatters the CNN: in the epochs next to it the MAE is 0.314, 0.304 and 0.296, no better than B2
  at 1 and 2 s and level with it at 3 s. **The advantage may disappear on the test part**; that would be a valid result.
- M5+ at 3 s: CNN 0.57, B2 0.65, only 28 records, paired interval −0.16 to +0.02.
- Settings are frozen from here. The next use of data is the single final test.

**Experiments, in priority order**
1. Main table: B0, B1, B2, M1 at 1, 2, 3 s on STEAD test.
2. The same frozen models on QZ.
3. Ablation: CNN without log10(peak), and with peak only.
4. P-pick shift of ±0.1, ±0.2, ±0.5 s.
5. Simple QZ adaptation: offset and slope only, fitted before 2025.
6. Reference on QZ: SeismoAI's Pd formula (`research/be03/magnitude.py`). It uses the known hypocentral distance and
   was fitted on 60 QZ events from January–February 2024, so those events are left out of this comparison and the
   result is labelled "distance known".
7. Central Asia as a bridge: report STEAD test error for KR, KC and KZ separately, and try the offset estimated from
   their training records on QZ. This adaptation uses no QZ labels. Gate 1 suggests it will overcorrect.
8. Learning curve: train on 10, 25, 50 and 100% of the training events, to show whether more data would help.
9. Optional: training weights by magnitude; adding Mw records for M5+ (846 more before sensitivity and repeat checks).

## 6. Evaluation

- **Primary metric:** MAE in magnitude units. Also RMSE, bias, and share within ±0.5.
- Always by magnitude bin, plus mean of per-bin MAE, because small events dominate.
- 95% intervals by bootstrap over **events**, paired when comparing two models; mean ± SD over seeds.
- QZ results by scale, station and distance. Report raw and offset-corrected error, since scale differences
  look like model error.
- On QZ mb, a constant median predictor fitted on QZ itself has MAE 0.36. Expected interval half-width is about
  0.04 (*estimate, simulated*), so differences smaller than that cannot be claimed.
- CPU time for one prediction.

**Rules of the final test**, written on 25 December 2026 before any model was scored on STEAD test or QZ:

- Models are those of the validation step: B0, B1 and B2 fitted on train with the chosen settings and tree counts, and
  the 15 saved CNNs. Nothing is refitted on validation. The run is done once, and predictions are saved to a file.
- Main comparison: CNN (mean error over 5 seeds) against B2 on all STEAD test records at 3 s. The CNN is called better
  only if the 95% intervals over earthquakes and over sites are both below zero. 1 and 2 s are secondary.
- Main QZ result: MAE and bias on the 214 mb records at 3 s, intervals over earthquakes. It is compared with B0 from STEAD
  and with the median of the QZ mb records themselves, which is a harder reference because it has seen the QZ labels.
- QZ records of type m, ml and mw get the ML flag, because the models know only ML and mb. They are reported separately
  and support no main claim, since the scale of type m is not stated.
- The error after removing the median error is also reported for QZ. It uses the QZ labels, so it describes the errors
  and is not a result the model could reach alone.

**Results of the final test** (MAE at 3 s, 95% interval over earthquakes)

| Model | STEAD test | QZ mb | Bias on QZ mb | QZ mb without median error |
|---|---|---|---|---|
| B0 | 0.377 (0.366–0.388) | 0.447 (0.403–0.494) | −0.30 | 0.355 |
| B1 | 0.277 (0.270–0.285) | 0.413 (0.380–0.448) | −0.36 | 0.249 |
| B2 | 0.259 (0.252–0.266) | 0.397 (0.364–0.431) | −0.35 | 0.235 |
| CNN | 0.260 (0.253–0.266) | 0.348 (0.318–0.380) | −0.30 | 0.228 |

- **CNN against B2 on STEAD at 3 s: equal** (difference 0.001, −0.002 to 0.003). The validation advantage did not repeat.
- CNN at 1, 2, 3 s on STEAD: 0.282, 0.262, 0.260. The third second adds almost nothing.
- QZ: raw errors are not better than the median of the QZ labels (0.355; CNN difference −0.007, −0.064 to 0.048).
  After removing the offset the CNN is better than that constant by 0.127 (0.093 to 0.162). The offset must be
  tested in the adaptation experiment, fitted before 2025.
- On QZ the CNN beats B2 by 0.049 only because it is less shifted; without the offset they are equal.
- M5+ on STEAD test: CNN bias −0.84, 19 records.

**Rules of the extra experiments**, written on 26 December 2026 after the final test and before these runs. They explain
the final models and change nothing in them.

- Ablation: the CNN is retrained at 3 s with 5 seeds and the same settings, without the peak, without the waveform shape,
  or without the scale flag. It is compared on validation, so that the test part is not used to choose a model.
- P-pick shift: the final models are applied to STEAD test and QZ mb with P moved by ±0.1, ±0.2 and ±0.5 s.
- QZ correction: fitted on mb records before 2025 (125), scored on those from 2025 (89), at 3 s. Two forms: offset (median
  error) and a straight line. Reference: the median magnitude of the same 125 records. Main question: does the CNN with an
  offset beat that constant? Also tried: the offset from Central Asian STEAD mb records of validation and test, which
  needs no QZ labels.

**Results of the extra experiments** (3 s; details in `notebooks/05_experiments.ipynb`)

- Ablation on validation, full CNN 0.289: without the peak 0.389, without the scale flag 0.329, without the shape 0.325.
- P-pick shift up to ±0.5 s: CNN and B2 at 3 s change by at most 0.007 on STEAD. B1 suffers from late picks (up to 0.302).
- QZ from 2025 on (89 records): constant 0.374, CNN raw 0.318, with offset 0.237, with a line 0.233. CNN with offset
  against the constant: −0.137 (−0.188 to −0.087). About 20 earlier earthquakes are enough on average (0.241). The
  Central Asian STEAD offset gives 0.285.
- The offset drifts: median CNN error −0.35 before 2025, −0.26 from 2025.
- CNN and B2 errors correlate at 0.96. Errors do not follow the sensitivity (rank correlation 0.01 and 0.05).
- Not done then: the Pd reference (item 6), the learning curve (item 8) and the weights of item 9. Items 8 and 9 (weights only) were
  done later, see below.

**Rules of the fine-tuning experiment**, written on 26 December 2026 before its first run. It was added after the final
test and after the offset had been scored on the same later QZ records, so it is **exploratory**. The final models and
their results do not change.

- Question: on QZ, is retraining the CNN better than adding one offset?
- Data: 3 s, mb records. Everything is fitted and chosen on the 125 records before 2025; the 89 from 2025 are scored once.
- Three versions start from the five final CNNs with the offset already added: only the last layer is trained (33
  parameters), the two dense layers (2,177), or the whole network. Batch normalisation keeps its STEAD statistics.
- Control: the same network trained from random weights on QZ alone. It shows whether the STEAD training helps.
- Learning rate and number of epochs are chosen for each version by cross-validation over five consecutive time blocks of
  earthquakes. Zero epochs is allowed and means the plain offset.
- Main comparison: the fine-tuned version with the lowest cross-validation error against the offset. It is called better only
  if the 95% interval of the paired MAE difference over earthquakes is below zero. The other versions are only reported.
- Changed after cross-validation and before scoring: the control was still improving at the highest learning rate and the
  60th epoch, so its search was extended to a rate of 0.01 and 200 epochs. A weak control would flatter the STEAD training.

**Results of the fine-tuning experiment** (89 QZ mb records from 2025 on; difference against the offset, 95% interval over
earthquakes; tables in `results/qz_fine_tuning_cv.csv` and `results/qz_fine_tuning_predictions.csv`)

| Version | Cross-validation MAE | MAE from 2025 | Difference |
|---|---|---|---|
| Offset only | 0.228 | 0.237 | |
| Last layer (chosen beforehand) | 0.222 | 0.229 | −0.008 (−0.023 to 0.006) |
| Dense layers | 0.223 | 0.226 | −0.012 (−0.030 to 0.006) |
| Whole network | 0.224 | 0.229 | −0.008 (−0.027 to 0.010) |
| From scratch, QZ only | 0.236 | 0.248 | +0.011 (−0.011 to 0.032) |

- **Fine-tuning is not better than one offset.** The offset stays the recommended correction.
- The network trained on QZ alone beats the constant (0.374) by 0.126 (0.073 to 0.182). With 125 local records an advantage
  of the STEAD training is not proven. Do not claim more than this in the report.
- The cross-validation errors are slightly optimistic, because the epoch was chosen on them.

**Rules of the few-earthquakes experiment**, written on 26 December 2026 before its run. It is exploratory for the same reason
as the fine-tuning: the later QZ records have been used before.

- Question: with few local earthquakes, does the CNN trained on STEAD plus an offset beat models trained on QZ alone?
- 5, 10, 20, 40 and 80 earthquakes are drawn at random from those before 2025, 30 times each. All models get the same draws and
  are scored on the 89 records from 2025.
- QZ-only models: the network from random weights, and a straight line from log peak velocity to magnitude. The line has two
  parameters and is the fairer rival, because a network cannot be expected to learn from 5 earthquakes. The median
  magnitude of the draw is shown as well.
- The network keeps the learning rate 0.003. Its number of training steps is chosen for each size on the earlier records outside
  the draw. This favours the network, because a real user would not have these extra labels.
- Main size: 20 earthquakes. The STEAD training is called helpful at a size only if the 95% interval of the paired MAE
  difference over the later earthquakes is below zero against both QZ-only models.

**Results of the few-earthquakes experiment** (MAE on 89 QZ mb records from 2025 on, mean of 30 draws; in brackets the CNN
minus the QZ-only model, 95% interval over earthquakes; errors in `results/qz_few_earthquakes_errors.csv`)

| Earthquakes | CNN from STEAD with offset | Line from peak velocity, QZ only | Network, QZ only | Median |
|---|---|---|---|---|
| 5 | 0.254 | 0.373 (−0.151 to −0.088) | 0.409 (−0.190 to −0.123) | 0.409 |
| 10 | 0.244 | 0.282 (−0.066 to −0.011) | 0.374 (−0.158 to −0.103) | 0.395 |
| 20 | 0.240 | 0.265 (−0.055 to 0.002) | 0.280 (−0.062 to −0.020) | 0.382 |
| 40 | 0.238 | 0.255 (−0.046 to 0.011) | 0.258 (−0.039 to −0.001) | 0.380 |
| 80 | 0.237 | 0.249 (−0.042 to 0.018) | 0.253 (−0.035 to 0.003) | 0.375 |

- By the rule the STEAD training helps at 5 and 10 earthquakes. **At the main size of 20 the rule is not met**, because the
  advantage over the line is not proven.
- Allowed claim: STEAD is worth it when there are about 10 or fewer local earthquakes. With more, a two-parameter line
  from local peak velocity is not provably worse.
- The network at 20 and 40 earthquakes was chosen close to the longest training allowed (950 of 1,000 steps). The line is
  the stronger rival at every size, so the conclusion does not depend on this.

**Rules of the model comparison**, written on 26 December 2026 before the first run. It was added after the final test and
**replaces the earlier decision not to try bigger networks**. The final models and their results do not change.

- Question: is the error at 3 s limited by the CNN or by the signal?
- Two new networks keep the inputs, the first three convolution blocks and the dense head of the CNN. Its fourth block and
  the average over time are replaced by two GRU layers (last state is used) or by two self-attention layers with learned
  positions (Transformer encoder, 4 heads, averaged over time).
- Same data, loss, optimiser, early stopping, 12 trials on the same grid and 5 seeds as the CNN. If the best learning rate is at
  the edge of the grid, one rate beyond it is added for that network, which can only favour the new network.
- **Validation only.** STEAD test and QZ are not scored, so this comparison cannot change the final result.
- Main comparison: new network minus CNN, paired difference of the MAE (each averaged over 5 seeds) with a 95% interval over
  earthquakes. A network is called better if the interval is below zero, and usefully better only if the
  difference is also at least 0.01. Smaller gains are within what the choice of the best epoch can produce.
- Also reported: difference against B2, results without IU.SNZO, M5+, number of parameters, training time, error correlation.
- If a network is usefully better, a wider CNN with as many parameters is trained as well before crediting the architecture.
- If neither is usefully better, that supports the signal as the limit but does not prove it: only two networks are tried.

**Results of the model comparison**, validation, 3 s, 5 seeds, 26 December 2026:

| Model | Parameters | MAE | SD over seeds | Minus CNN (95% interval) |
|---|---|---|---|---|
| B2 | – | 0.297 | – | 0.0071 (0.0042 to 0.0102) |
| CNN | 49,233 | 0.289 | 0.001 | – |
| CNN + GRU | 70,353 | 0.290 | 0.001 | 0.0002 (−0.0013 to 0.0018) |
| CNN + attention | 90,065 | 0.293 | 0.001 | 0.0034 (0.0015 to 0.0052) |

- Neither network is better, so the wider CNN was not trained. Without IU.SNZO the picture is the same (GRU 0.000, attention 0.005).
- One epoch took about 6 s for the CNN, 13 s for the GRU and 11 s for attention (3 CPU threads, batch 128).
- For both networks the best learning rate was 0.003, inside the grid, so no extra rate was needed.
- M5+ (28 records, 24 earthquakes): MAE 0.57 for the CNN, 0.66 for the GRU, 0.73 for attention, 0.65 for B2. All predict too low.

**Rules of the weighted training**, written on 26 December 2026 before the first run. Also added after the final test; the final
models and their results do not change.

- Question: does giving rare strong earthquakes more weight in the loss reduce their underestimation, and at what cost for the rest?
- Weights: training magnitudes are grouped in the bins of the evaluation (2.5–3, 3–3.5, 3.5–4, 4–4.5, 4.5–5, 5+). The weight of a
  record is (records in its bin)^−p, scaled to a mean of 1. p = 0 is the current CNN. **p = 0.5 is the main version**, p = 1
  (every bin counts the same) is the second one. Only the main version decides, so that the better one is not picked by its result.
- Only the loss changes: the settings of the final CNN, 5 seeds, 3 s, early stopping on the ordinary validation MAE. The settings are
  not tuned again, and early stopping favours typical magnitudes. Both can hide a part of the effect.
- **Validation only.** STEAD test and QZ are not scored.
- Weighting **helps** if the paired difference in MAE on M5+ (p = 0.5 minus CNN) has a 95% interval over earthquakes below zero.
- It is **worth its cost** only if also the MAE on all records grows by less than 0.01 and it beats the simple rival below.
- Simple rival without training: predictions of the final CNN above the training median of their scale are stretched away from it by one
  factor. The factor is the largest one, from 1 to 2, with which the MAE on all validation records is not above that of the weighted
  CNN. Weighting must have the lower M5+ error at this equal cost, with an interval below zero. The factor is chosen on
  validation, which favours the rival.
- Also reported: B2 with the same weights, results at 4.5–5 (more records) and without IU.SNZO, bias, and at a threshold of 5.0 how many
  M5+ records are found and how many weaker ones are wrongly called strong.
- Known limit: validation has 28 M5+ records from 24 earthquakes, and 32 of the 149 in training come from two stations. A missing
  difference would not prove that weighting is useless.

**Results of the weighted training**, validation, 3 s, 5 seeds, 26 December 2026:

| Model | MAE, all 3,904 | MAE, M5+ (28) | Bias, M5+ | M5+ minus unweighted (95% interval) |
|---|---|---|---|---|
| CNN | 0.289 | 0.571 | −0.56 | – |
| CNN, p = 0.5 (main) | 0.292 | 0.473 | −0.44 | −0.098 (−0.139 to −0.061) |
| CNN stretched by 1.18, same cost | 0.292 | 0.454 | −0.31 | −0.117 (−0.183 to −0.041) |
| CNN, p = 1 | 0.301 | 0.439 | −0.39 | −0.132 (−0.190 to −0.078) |
| CNN stretched by 1.34, same cost | 0.301 | 0.490 | −0.08 | −0.081 (−0.221 to 0.069) |
| B2 | 0.297 | 0.649 | −0.65 | – |
| B2, p = 0.5 | 0.300 | 0.496 | −0.48 | −0.153 (−0.197 to −0.103) |
| B2, p = 1 | 0.313 | 0.426 | −0.38 | −0.223 (−0.276 to −0.162) |

- **Weighting helps, but is not worth it by the rule.** p = 0.5 passes the first two conditions and fails the third: against the
  stretch its M5+ error is 0.019 higher (−0.039 to 0.073).
- p = 1 costs 0.012 on all records, above the limit of 0.01. At 4.5–5 it beats its stretch (−0.055, −0.081 to −0.028), but it was not
  the main version.
- Without IU.SNZO the picture is the same: M5+ 0.513 for the CNN, 0.409 with p = 0.5, 0.383 for the stretch.
- Threshold 5.0, mean over seeds: the CNN finds 9 of 28 M5+ records and wrongly calls 1.4 weaker ones strong; p = 0.5 13.2 and 3.0;
  its stretch 17.0 and 10.8; p = 1 16.0 and 10.2.

**Rules of the prediction intervals**, written on 26 December 2026 before any coverage was computed. Also added after the final test,
from the saved predictions of the final models. Nothing is trained or changed, and no model is chosen by the result.

- Question: how wide must an interval around the prediction be to contain the catalogue magnitude in 90% of cases, and does a width
  learned on STEAD validation still hold on unseen stations and in Kazakhstan?
- Method: split conformal prediction. **Main version:** prediction ± one width, the same for all records. The width is the
  k-th smallest absolute error on validation, k = ceil(0.9 × (n + 1)). Each CNN seed has its own width; results are means over seeds.
- Second version: separate margins below and above, for each magnitude scale (5% of validation errors outside on each side).
  It is only reported.
- STEAD: widths from validation, coverage on the 4,853 test records. The main window is 3 s; 1 and 2 s show how the interval shrinks with
  time. Coverage from 87% to 93% is called good. The 95% interval of the coverage is given over earthquakes and over sites.
- Usefulness: the CNN interval is compared in width with the intervals of B0 and B2 made in the same way.
- QZ mb with STEAD widths: 214 records. Less than 90% is expected, because the predictions are too low there.
- QZ after local correction: offset from the 125 records before 2025, coverage on the 89 records from 2025. **Main version:** width
  from the errors of the same 125 records after the offset. Also reported: the STEAD width around the corrected prediction. With 89
  records the coverage can only be called compatible or not compatible with 90%.
- Coverage is also given by magnitude bin and scale. 90% holds on average at best, not for every magnitude: strong earthquakes are
  expected to be covered less often.
- Known limits: validation was also used to choose settings and epochs, so its errors can be slightly too small. The method assumes that
  new records resemble the validation ones, which is not true for new stations or QZ. IU.SNZO (344 validation records with
  large errors) can make the widths too large, so the result without it is reported as well.

**Results of the prediction intervals**, CNN, 3 s, 26 December 2026 (one width, coverage with 95% interval over earthquakes):

| Data | Width from | Interval | Coverage |
|---|---|---|---|
| STEAD test, 4,853 | STEAD validation (main) | ±0.65 | 93.9% (93.3 to 94.6) |
| STEAD test, 4,853 | validation without IU.SNZO | ±0.52 | 87.8% (86.9 to 88.7) |
| QZ mb, 214 | STEAD validation | ±0.65 | 91.0% (87.1 to 94.4) |
| QZ mb, 214 | validation without IU.SNZO | ±0.52 | 78.1% (72.7 to 83.2) |
| QZ mb from 2025, 89 | offset, STEAD validation | ±0.65 | 98.2% (96.0 to 99.8) |
| QZ mb from 2025, 89 | offset and width from QZ before 2025 (main) | ±0.50 | 89.4% (82.5 to 95.4) |

- STEAD: above the 87–93% called good, so the interval is too wide. IU.SNZO causes 55% of the validation errors outside the interval.
- QZ with the STEAD width: the expected loss of coverage did not appear on average, because IU.SNZO makes the interval wide. All misses
  have the true magnitude above the interval; at M4.5–5 72% are covered.
- QZ after local correction: compatible with 90%.
- By magnitude on STEAD: 97% at M2.5–3, 82% at M4–4.5, 77% at M4.5–5, 27% at M5+ (19 records).
- Half-widths of B0 and B2 made in the same way: 0.90 and 0.69. CNN at 1, 2 and 3 s: 0.70, 0.66 and 0.65.
- Second version, margins by scale: 91.9% on STEAD test, 88.1% on QZ mb.

**Rules of the learning curve**, written on 26 December 2026 before the first run. Also added after the final test; the final models and
their results do not change.

- Question: is the error at 3 s limited by the amount of training data? Would more STEAD earthquakes help?
- Sizes: 10, 25, 50 and 100% of the training earthquakes. Whole earthquakes are drawn, so all records of a drawn earthquake are used.
  Each of the 5 seeds has its own draw, and its smaller sets lie inside its larger ones. 100% is the saved final CNN.
- The CNN keeps its settings. For the smaller sets one epoch goes through the data 10, 4 or 2 times, so that every size gets the
  same number of training steps between two checks of the validation error, and early stopping works in the same way.
- B1 and B2 are trained on the same draws. B2 keeps its settings, and its number of trees is chosen on validation for each set, as before.
- **Validation only.** STEAD test and QZ are not scored.
- Main comparison: CNN with 100% minus CNN with 50%, paired difference of the MAE with a 95% interval over earthquakes. More data
  **still helps** if the interval is below zero, and **usefully** only if the gain is also at least 0.01.
- Also reported: the training error (is the network overfitting?), CNN against B2 at each size, M5+, and the result without IU.SNZO.
- Known limits: drawing earthquakes keeps most of the stations, so the curve says nothing about new stations. The settings were
  tuned on 100%, which can make the small sets look worse. A curve cannot prove what happens beyond 100%.

**Results of the learning curve**, validation MAE at 3 s, mean over 5 draws, 26 December 2026:

| Training earthquakes | Records | M5+ records | B1 | B2 | CNN | CNN, training error | CNN on M5+ (28) |
|---|---|---|---|---|---|---|---|
| 1,866 (10%) | 3,029 | 14 | 0.324 | 0.307 | 0.310 | 0.235 | 0.79 |
| 4,666 (25%) | 7,556 | 43 | 0.323 | 0.302 | 0.300 | 0.239 | 0.79 |
| 9,332 (50%) | 15,008 | 80 | 0.323 | 0.298 | 0.294 | 0.244 | 0.66 |
| 18,663 (100%) | 29,988 | 149 | 0.323 | 0.297 | 0.289 | 0.245 | 0.57 |

- **Main result:** 100% minus 50% is −0.0044 (−0.0058 to −0.0030). More data still helps, but not usefully by the rule. Without IU.SNZO
  it is −0.0047 (−0.0062 to −0.0033).
- An interval that also resamples the seeds, added after the result, is −0.0073 to −0.0016.
- Without IU.SNZO the validation error of the full CNN is 0.243, about the same as its training error: little overfitting.
- Check added after the results: at 10% all CNN runs were best at their first check. With a check after every pass the MAE is 0.304, and
  CNN minus B2 is −0.003 (−0.006 to −0.000) instead of +0.004.
- M5+ from 50% to 100%: −0.090 (−0.123 to −0.056), or −0.174 to −0.018 with the seeds resampled. One seed makes a large part of it.

**Error analysis:** largest errors plotted and inspected; error against magnitude, distance, signal-to-noise and
station; test for shortcuts (does the error or prediction follow sensitivity or distance?).

## 7. Schedule (14 working days; adjust to the deadline)

| Days | Work | Done when |
|---|---|---|
| 0 | Instructor approves topic and gives the rubric | Every criterion mapped to a section |
| 1–2 | Repository, environment, STEAD subset download | Counts match section 2; checksums saved |
| 3–4 | Processing, QZ download, P picks reviewed | **Gate 1** |
| 5 | EDA and split | Overlap tests pass: 0 shared events, 0 shared stations |
| 6 | B0, B1, B2 | Baseline table on validation |
| 7–9 | CNN, tuning, 5 seeds | **Gate 2** |
| 10 | STEAD test and QZ, once, with frozen settings | Main tables saved to file |
| 11 | Ablation, pick shift, adaptation, error analysis | Figures saved |
| 12–13 | Report and README | Every number traced to a results file |
| 14 | Clean run from scratch, defence rehearsal | Both can explain every section |

**Gate 1, day 4.** On both datasets, log peak velocity must rise with magnitude at fixed distance, at a similar
level. Compare QZ with the Central Asian STEAD stations first: the rest of STEAD is known to sit higher. If QZ
differs strongly from them too, units are probably wrong: stop and fix. If fewer than 150 good QZ mb records remain,
QZ becomes a case study and STEAD the main result.

**Gate 2, day 9.** If the CNN does not beat B2 on validation, stop tuning and report that. Rule fixed on
25 December 2026, during tuning and before the 5-seed runs: the CNN beats B2 at a window length if the 95% interval of
the paired MAE difference (mean over 5 seeds minus B2) is below zero. Do not add bigger
models to rescue the result.

## 8. Risks

| Risk | Response |
|---|---|
| Rubric requires something else, for example deployment or generative models | Get it before day 1; this can change the plan |
| Model learns distance instead of magnitude (correlation 0.61 in all of STEAD, 0.15 after filtering) | Distance-stratified results, shortcut test |
| Wrong sensitivity | Gate 1 |
| STEAD's original filter may not be causal | Cannot be fixed; state as a limitation |
| ML and mb are different scales | Scale flag, separate reporting |
| Overlap with the Intro to Data Science project | Tell the instructor. New here: 1–3 s windows, physical units, CNN, QZ test |
| 12 GB of free disk | Only short windows are kept: 205 MB |

## 9. Link to the course

| Topic | Where used |
|---|---|
| Lecture 2: optimisation, bias and variance | Huber loss, underfitting and overfitting analysis |
| Lecture 3: CNN | Main model; "start with a simple baseline" |
| Lecture 4: regularisation | Dropout, weight decay, early stopping, learning curves, one final test |
| Lectures 5–7: CPU/GPU, autograd, nn.Module | Own PyTorch model and loop, latency |
| Lecture 8: evaluation | Baseline comparison, robustness, subgroup performance, stability |
| Lab 10: ensembles | Gradient boosting, mean ± SD, failure analysis, leakage control |

## 10. Repository

```
final/
  data/            not in git: raw windows, processed arrays, manifests
  src/             download, processing, split, features, models, training, evaluation
  notebooks/       01_data  02_baselines  03_cnn  04_final_evaluation
  tests/           split overlap, causal window, unit conversion
  results/         tables as CSV, figures
  report/
  requirements.txt  README.md
```

Commit after each finished step, from both accounts if this is a team project. The README states where AI tools
were used.

## 11. Open items

1. Rubric, deadline, defence format, report length.
2. Team or solo, and who does what.
3. Is reuse of STEAD from the earlier course allowed?
