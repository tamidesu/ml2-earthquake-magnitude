# Magnitude from the first 3 seconds of a P-wave

Machine Learning 2 final project. A small 1D-CNN and three simpler models estimate earthquake magnitude from the first
1, 2 and 3 seconds of the vertical P-wave at one station. They are trained on STEAD and tested on unseen STEAD stations and
on Kazakhstan's QZ network. The report is in [report/report.pdf](report/report.pdf), the plan with all decisions in
[PLAN.md](PLAN.md).

## Main results

Mean absolute error in magnitude units, first 3 seconds, final test:

| Model | STEAD test, 4,853 records | QZ mb, 214 records |
|---|---|---|
| B0: training median per magnitude scale | 0.377 | 0.447 |
| B1: linear regression on classical features | 0.277 | 0.413 |
| B2: gradient boosting on eight features | 0.259 | 0.397 |
| CNN, mean over 5 seeds | 0.260 | 0.348 |

- The CNN and gradient boosting are equally good on STEAD and make nearly the same mistakes. RMSE gives the same picture (0.342 and
  0.346).
- Two seconds of signal are almost as good as three.
- On QZ all models predict too low. An offset learned from QZ earthquakes before 2025 reduces the CNN error on later records
  from 0.318 to 0.237. A constant has 0.374.
- Fine-tuning the CNN on the same earlier QZ records is not better than the offset (0.229, the interval of the difference
  includes zero). A network trained on QZ alone reaches 0.248.
- Training on STEAD clearly helps on QZ when only 5 or 10 local earthquakes are available. From 20 on, a straight line from local
  peak velocity to magnitude is not provably worse.
- A GRU and a self-attention network, tuned in the same way, are not better than the CNN on validation (0.290 and 0.293 against
  0.289).
- Strong earthquakes are underestimated, and there are few of them in the test data.
- Giving rare strong earthquakes more weight in training lowers the M5+ error on validation from 0.571 to 0.473 (28 records), but a
  simple stretch of the predictions does as well at the same cost. The final CNN is therefore unchanged.
- More training data of the same kind would probably help little: going from half to all of the training earthquakes lowers the
  CNN error on validation from 0.294 to 0.289.
- A 90% prediction interval learned on STEAD validation is ±0.65. It covers 93.9% of the STEAD test records and 91.0% on QZ mb, but
  only 27% of the 19 M5+ records on STEAD. With an offset and a width learned from earlier QZ records, ±0.50 covers 89.4% on QZ
  from 2025 on (89 records).

## Demo

A web page and an API that estimate the magnitude and its 90% interval after 1, 2 and 3 seconds. The six example earthquakes
were not used in training. It needs no data download.

**Research demo, not for real warnings.** The limits are in [MODEL_CARD.md](MODEL_CARD.md).

With Docker:

```powershell
docker build -t magnitude-demo .
docker run --rm -p 8000:8000 magnitude-demo
```

Or with Python, after the setup below:

```powershell
python -m uvicorn api:app --app-dir src --port 8000
```

Then open http://localhost:8000. The API documentation is at http://localhost:8000/docs.

| Address | Answer |
|---|---|
| `POST /predict` | Magnitude and 90% interval for each window the signal covers, with warnings |
| `GET /examples` | The six example records |
| `GET /health` | Whether the service is ready |

The service uses the same processing code as the experiments, and a test compares its answers with the saved predictions. GitHub
runs all tests and builds and starts the Docker image for every pull request.

## Folders

| Folder | Content |
|---|---|
| `src/` | Download, processing, split, models, evaluation, demo service |
| `demo/` | Example records and interval widths for the demo |
| `notebooks/` | `01_data`, `02_baselines`, `03_cnn`, `04_final_evaluation`, `05_experiments` |
| `results/` | Tables, saved predictions, CNN weights and figures |
| `splits/` | The frozen split of STEAD |
| `annotations/` | P picks on QZ and their six manual corrections with reasons |
| `tests/` | Checks of the split, processing, features, models, tables and the demo |
| `report/` | Report as Word and PDF |
| `data/` | Raw and processed waveforms, about 0.7 GB, not part of the hand-in |

## Setup

Python 3.12. No GPU is needed.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pytest
```

The notebooks and tables can be read without the data. To run them again, build the data first.

## Reproducing the results

Run from the project folder in this order. The first step downloads the STEAD metadata (about 0.4 GB) if
`data/raw/stead_metadata.csv` does not exist.

```powershell
# Data
python src/select_stead.py      # filters the metadata and finds instrument sensitivities
python src/download_stead.py    # downloads 8 s vertical windows; can be interrupted and restarted
python src/select_qz.py         # pairs EMSC events with QZ stations and predicts P
python src/download_qz.py       # downloads 80 s vertical records
python src/pick_qz.py           # picks P and applies annotations/qz_corrections.csv
python src/check_amplitudes.py  # compares QZ and STEAD amplitudes
python src/split.py             # writes splits/stead_split.csv

# Models, on train and validation only
python src/baselines.py                 # B0, B1, B2
python src/repeated_splits.py           # the same models on 10 other station splits
python src/distance_reference.py        # B2 with the true distance, as a reference
python src/cnn_experiments.py prepare   # saves train and validation for the parallel runs
python src/cnn_experiments.py tune      # 12 trials, about 20 minutes on a laptop CPU
python src/cnn_experiments.py train     # 5 seeds for each window, about 20 minutes
python src/compare_cnn.py               # CNN against B2

# Final test and experiments with the frozen models
python src/final_test.py final          # scores STEAD test and QZ
python src/final_tables.py              # tables from the saved predictions
python src/ablation.py                  # retrains the CNN without parts of its input, about 30 minutes
python src/pick_shift.py                # final models with P moved by up to 0.5 s
python src/adapt_qz.py                  # correction for QZ fitted before 2025
python src/fine_tune_qz.py tune         # settings for retraining on QZ before 2025, about 20 minutes
python src/fine_tune_qz.py score        # retrained CNNs on QZ from 2025 on
python src/few_earthquakes_qz.py        # STEAD against QZ-only models with 5 to 80 earthquakes, about 10 minutes
python src/compare_networks.py tune GRU         # validation only; tuning and training take about an hour for each network
python src/compare_networks.py train GRU
python src/compare_networks.py tune attention
python src/compare_networks.py train attention
python src/compare_networks.py compare          # both networks against the CNN and B2
python src/weighted_training.py train           # validation only; more weight for strong earthquakes, about 20 minutes
python src/weighted_training.py compare
python src/learning_curve.py train              # validation only; 10, 25 and 50% of the training earthquakes, about 20 minutes
python src/learning_curve.py compare
python src/learning_curve.py finer              # the 10% size with more frequent validation checks
python src/prediction_intervals.py              # 90% intervals and their coverage, from the saved predictions
python src/prepare_demo.py                      # examples and interval widths for the demo

jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

`fine_tune_qz.py score` and `few_earthquakes_qz.py` stop if their results exist. `final_test.py` stops if `results/final_predictions_test.csv` or `results/final_predictions_qz.csv` exists, so that the test
data is not scored again by accident. Seeds are fixed. A CNN trained with another number of CPU threads can differ slightly.

## Data sources

- **STEAD:** Mousavi, S. M., Sheng, Y., Zhu, W., Beroza, G. C. (2019). STanford EArthquake Dataset (STEAD): A Global Data Set
  of Seismic Signals for AI. IEEE Access, 7. doi:10.1109/ACCESS.2019.2947848. Read from the SeisBench mirror.
- **QZ network:** Seismological Experience and Methodology Expedition CS MES RK (2003), doi:10.7914/SN/QZ. Waveforms from
  EarthScope, events from the EMSC event service.
- **Instrument sensitivities:** EarthScope, SCEDC and NCEDC station services.

## Use of AI tools

Claude Code (Anthropic) was used to plan the project, to write and run the code, to review the automatic P picks on QZ, to
build the demo and to draft the report.
