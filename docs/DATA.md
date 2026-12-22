# Real datasets: sources and handling

Raw files are kept outside the repository in `BD24_DATA/raw` (default `~/bd24-data/raw`). The ordered CIC-IDS2017 table is cached in `BD24_DATA/prepared`. Checks: `results/step4_data_checks.md`.

## CIC-IDS2017, corrected (CNS2022 version)

- **Source:** https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/CICIDS2017_improved.zip (Last-Modified 27 April 2023, 343,549,013 bytes). It holds 5 CSV files, one per day, of flows with labels; no packet processing is needed.
- **SHA-256 of the zip:** 97fdb91d339e2d8cf5627f981b831e5e7e400b981c58181c451a38fd03c48883
- **Version:** the newer of the authors' two corrected versions: recreated flows with reverse-engineered, corrected labelling and UTC timestamps. The older WTMC2021 version is not used. The site states no version number and no licence.
- **Cite:**
  - L. Liu, G. Engelen, T. Lynar, D. Essam, W. Joosen. Error Prevalence in NIDS datasets: A Case Study on CIC-IDS-2017 and CSE-CIC-IDS-2018. IEEE Conference on Communications and Network Security (CNS), 2022, pp. 254-262.
  - G. Engelen, V. Rimmer, W. Joosen. Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study. IEEE Security and Privacy Workshops (SPW), 2021, pp. 7-12.
  - Original data: I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani. Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization. ICISSP 2018.
- **Label:** attack = 1, benign = 0. Flows labelled "X - Attempted" count as benign, as the authors advise; they must not be a separate class.
- **Order:** by flow start time (`Timestamp`), ties by day and file order. The files are not in time order themselves.
- **Removed from the features:** id, Flow ID, Src IP, Src Port, Dst IP, Dst Port, Timestamp, Label, Attempted Category. Dst Port is removed because each attack in this lab used fixed ports, so the port alone names the attack. Protocol is kept.

## Credit-card fraud (ULB), OpenML copy

- **Source:** OpenML dataset 1597 "creditcard", version 1: https://openml.org/data/v1/download/1673544/creditcard.arff. It is the same data as the Kaggle copy (284,807 rows, 492 frauds) and needs no login. OpenML lists the licence as "Public".
- **Checksums:** MD5 178bcf9bb1f31a3dfe12d0e577884add (matches OpenML); SHA-256 fdaf12730dc1fc426f318b71349f24f5c5fd00aa1152940be7e7509ae3d89d2a
- **Cite:** A. Dal Pozzolo, O. Caelen, R. A. Johnson, G. Bontempi. Calibrating Probability with Undersampling for Unbalanced Classification. IEEE Symposium on Computational Intelligence and Data Mining (CIDM), 2015.
- **Order:** by `Time` (whole seconds), ties in file order. Time is never a feature.
- **Limitation:** V1-V28 are PCA components made by the data's publishers, probably from all rows, which we cannot undo.

## Preparation, fitted on the warm-up only (`bd24/data/prepare.py`)

1. Drop columns that are constant in the warm-up.
2. Replace infinite and missing values by the warm-up median.
3. Apply a log: signed log1p of every CIC-IDS2017 column, log1p of Amount for credit card.
4. Standardise with warm-up means and standard deviations.

Duplicate rows and label conflicts are counted but kept: in a stream, identical flows or payments are separate events.
