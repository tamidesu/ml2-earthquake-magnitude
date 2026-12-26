# Model card: the magnitude CNN in the demo

**Purpose.** Shows what the first 1, 2 and 3 seconds of a P-wave say about magnitude. It is a course project. It must not be used
for real warnings or safety decisions.

**Model.** One 1D-CNN with 49,233 parameters for each window. The demo uses seed 0 of the five trained networks. It is the
first one, not the best one.

**Input.** Raw counts of a vertical HH or BH channel at 100 Hz with at least 4 s before P and 1 s after it, the position of
P, the instrument sensitivity in counts per m/s and the magnitude scale (ML or mb). The demo does not find P itself.

**Training data.** STEAD: magnitude 2.5 and above, 10 to 200 km away, signal at least 10 dB above the noise, S at least 3.5 s
after P. Records outside these conditions were not tested.

## Results of the network in the demo

Error is prediction minus catalogue, in magnitude units. Coverage is the share of records inside the 90% interval.

| Data | Window | Records | MAE | Mean error | Coverage |
|---|---|---|---|---|---|
| STEAD test | 1 s | 4,853 | 0.280 | -0.03 | 93.4% |
| STEAD test | 2 s | 4,853 | 0.262 | 0.00 | 93.9% |
| STEAD test | 3 s | 4,853 | 0.264 | 0.00 | 93.2% |
| STEAD test, M5+ | 3 s | 19 | 0.755 | -0.75 | 42.1% |
| QZ mb | 3 s | 214 | 0.317 | -0.26 | 92.5% |
| QZ mb from 2025 on, with the QZ correction | 3 s | 89 | 0.229 | +0.10 | 89.9% |

The report gives means over five seeds, so its numbers differ slightly.

## Limits

- **Strong earthquakes are underestimated**, and the 90% interval misses more than half of the M5+ test records.
- On QZ the network predicts too low without the correction. The correction was learned from 125 records before 2025 at the seven
  stations of this project, for mb and 3 s only.
- A wrong P time or sensitivity gives a wrong magnitude. The demo warns only when the signal is weak or the amplitude is outside
  the range of the training data.
- The interval is right on average over many records, not for every magnitude, station or region.
