# Drift-aware anomaly detection for public-sector accounts payable

Code for the paper *Drift-Aware Anomaly Detection for Public-Sector Accounts Payable: A Prequential Evaluation on Three Years of Indiana State Vendor Payments* (Viraj Soni).

The pipeline turns three fiscal years of real Indiana state vendor payments into a labelled payment stream with documented anomaly drift, then replays the stream day by day to compare eight detectors under a daily review budget and delayed labels, with full or partial feedback. Every number, table and figure in the paper is produced by these scripts.

## Data

Download the twelve quarterly files for fiscal years 2024 to 2026 from the Indiana Data Hub, dataset "Vendors Data" (https://hub.mph.in.gov/dataset/vendors-data):

```
vendor_2024q1.csv ... vendor_2024q4.csv
vendor_2025q1.csv ... vendor_2025q4.csv
vendor_2026q1.csv ... vendor_2026q4.csv
```

Indiana's fiscal year runs from 1 July to 30 June, so `vendor_2024q1.csv` covers July to September 2023. Put the files in `raw/` (or point `M1_RAW` at their folder). The raw files are not included here because of their size (about 95 MB each).

## Requirements

Python 3.13 with the packages in `requirements.txt`. Building one stream needs about 3.6 GB of memory and evaluating it about 4.2 GB, so run the steps one at a time on a machine with 8 GB.

```
pip install -r requirements.txt
```

## Steps

```
export M1_BASE=$PWD          # folder with code/, data/, results/
export M1_RAW=$PWD/raw       # folder with the twelve CSV files

python3 code/build_vouchers.py            # lines -> 3,416,331 voucher payments (data/vouchers.parquet)
bash code/run_all.sh                      # streams 1-5: build, seven detectors; sensitivity runs on streams 1-3
bash code/run_v2.sh                       # 180-day-window detector (all settings) + partial-feedback runs
python3 code/merge_v2.py                  # add the window detector to the seven-detector result files

python3 code/aggregate.py --tag main --seeds 1 2 3 4 5
python3 code/aggregate.py --tag main --seeds 1 2 3 --suffix _s123
for t in b005 b02 d60 pf; do python3 code/aggregate.py --tag $t --seeds 1 2 3; done
python3 code/counts.py 1 2 3 4 5
python3 code/figures.py --tag main --seeds 1 2 3 4 5 --stream-seed 1   # Figures 2 and 3
python3 code/figures_extra.py                                         # Figures 1 and 4
```

Stream 0 was used only during development (feature design, rules baseline, code checks) and is not part of any reported result.

### Partial feedback

`evaluate.py --feedback partial --discover 0.2 --discover-delay 60` gives each detector labels only through its own holds: held payments get their true label after the label delay, 20% of the anomalies it did not hold are discovered and labelled 60 days after the payment date, and all other payments it did not hold are treated as legitimate. The discovery draw is fixed per stream, so every detector faces the same process.

## Files

| File | What it does |
|---|---|
| `code/build_vouchers.py` | Aggregates payment lines to vouchers (business unit + voucher ID), keeps positive totals, writes descriptive tables |
| `code/stream.py` | Drift schedule, anomaly injection (eight types) and leakage-free online features computed in time order |
| `code/evaluate.py` | Rules, isolation forest, static / monthly (all history or 180-day window) / online logistic regression, online LR + ADWIN, adaptive random forest; daily budget, label delay, full or partial feedback, metrics |
| `code/aggregate.py` | Means and standard deviations over streams, paired differences, drift-detection windows, cost sensitivity |
| `code/counts.py` | Injected anomaly counts by regime and type; repeat-payment statistics of legitimate payments |
| `code/figures.py` | Figure 2 (anomaly mix over time) and Figure 3 (recall over time) |
| `code/figures_extra.py` | Figure 1 (study design) and Figure 4 (F1 under full and partial feedback) |
| `code/run_all.sh` | Runs streams 1-5 and the sensitivity runs in sequence |
| `code/run_v2.sh`, `code/merge_v2.py` | Window-detector and partial-feedback runs; merge into the main result files |

## Notes

- The anomalies are synthetic and injected into real payments that are treated as legitimate. See Section 3 and the limitations in the paper.
- Results depend on the random seed of each stream; the paper reports means and standard deviations over streams 1 to 5.

## License

Code: MIT. The payment data are published by the State of Indiana under its own terms of use.
