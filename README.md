# CRE Loan Delinquency Prediction

CSCI 467 final project by Darryl Weng. The models rank multifamily loans by
their risk of becoming 60 or more days delinquent in the next 12 months.

## Run the experiment

Use Python 3.11 and allow about 5 GB of disk space. On macOS, run
`brew install libomp` for XGBoost.

### 1. Clone the repository

```sh
git clone https://github.com/DarrylWeng/cre-loan-delinquency.git
cd cre-loan-delinquency
mkdir -p data/raw/fannie_mae data/raw/fema
```

### 2. Download the Fannie Mae file

Get the **June 2026 Multifamily Loan Performance Data Main File** after
registering and accepting the data terms. [Fannie Mae Data Dynamics](https://datadynamics.fanniemae.com/data-dynamics/#/downloadLoanData/Multifamily) · [Dataset and access terms](https://capitalmarkets.fanniemae.com/credit-risk-transfer/multifamily-loan-performance-data)

Extract the CSV and put it here.

```text
data/raw/fannie_mae/FNMA_MF_Loan_Performance_Data_202606.csv
```

The repository includes the FEMA snapshot used for the report.

### 3. Run the commands

```sh
gzip -dc data/DisasterDeclarationsSummaries.csv.gz > data/raw/fema/DisasterDeclarationsSummaries.csv
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m scripts.prepare_data
.venv/bin/python -m scripts.train_models
```

Preparation makes the train, development, and test splits. Training runs on
CPU and writes the tables and figure to `results/`. To run the optional code
checks, use `.venv/bin/python -m unittest discover -s tests`.

## Results

| File | Contents |
| --- | --- |
| [metrics.csv](results/metrics.csv) | Average precision, quarterly top-10% precision and recall, and counts |
| [tuning_results.csv](results/tuning_results.csv) | Development average precision for each setting, with the selected settings marked |
| [precision_recall.png](results/precision_recall.png) | Development and test precision–recall curves |
| [data_summary.json](results/data_summary.json) | Dataset and split counts |
| [dev_error_groups.csv](results/dev_error_groups.csv) | Development error summary for the selected history model |
| [recall_by_status.csv](results/recall_by_status.csv) | Development and test recall counts by payment history |
| [history_ablation.csv](results/history_ablation.csv) | Late-status rule and fixed-setting comparisons of different history inputs |
| [recall_by_quarter.csv](results/recall_by_quarter.csv) | Quarterly positives and hits for the loan-only snapshot and history models |

Loan records and the two development review samples stay local. The bundled
OpenFEMA data was downloaded November 2, 2026 (Pacific time). The project is
independent of FEMA and DHS. [Disaster Declarations Summaries v2](https://www.fema.gov/openfema-data-page/disaster-declarations-summaries-v2)
