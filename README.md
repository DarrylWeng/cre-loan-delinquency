# CRE Loan Delinquency Prediction

CSCI 467 final project by Darryl Weng. The models rank active multifamily
loans each quarter by the risk of becoming 60 or more days delinquent in the
next 12 months. The experiments compare logistic regression and XGBoost,
then test whether prior loan history or state-level disaster data helps.

## Run the experiment

Use Python 3.11 and allow about 5 GB of disk space. On macOS, install the
XGBoost OpenMP runtime first with `brew install libomp`.

```sh
git clone https://github.com/DarrylWeng/cre-loan-delinquency.git
cd cre-loan-delinquency
mkdir -p data/raw/fannie_mae data/raw/fema
gzip -dc data/DisasterDeclarationsSummaries.csv.gz > data/raw/fema/DisasterDeclarationsSummaries.csv
```

Download the **June 2026 Multifamily Loan Performance Data Main File** from
[Fannie Mae Data Dynamics](https://datadynamics.fanniemae.com/data-dynamics/#/downloadLoanData/Multifamily)
and extract it to
`data/raw/fannie_mae/FNMA_MF_Loan_Performance_Data_202606.csv`. Data Dynamics
requires free registration and acceptance of Fannie Mae's terms. The source
has 5,481,005 data rows and is about 2.66 GB. The run uses the Main File only.
[Dataset description and access terms](https://capitalmarkets.fanniemae.com/credit-risk-transfer/multifamily-loan-performance-data)

The extracted Main File has SHA-256
`1975327f2903d39be317d8456772e0efd7b4e9d068d3dd7eb8a98c7d426d1803`.

The included FEMA file is the exact [Disaster Declarations Summaries v2](https://www.fema.gov/openfema-data-page/disaster-declarations-summaries-v2)
snapshot downloaded November 2, 2026 (Pacific time). The live endpoint can
change. This project uses OpenFEMA data and is independent of FEMA and DHS.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m scripts.prepare_data
.venv/bin/python -m scripts.train_models
```

The preparation script creates `data/processed/{train,dev,test}.csv`.
Training selects settings on the development set and evaluates all six
selected models on the test set. Both commands run on CPU.

## Results

| File | Contents |
| --- | --- |
| [metrics.csv](results/metrics.csv) | Average precision, quarterly top-10% precision and recall, and counts |
| [tuning_results.csv](results/tuning_results.csv) | Development average precision for each setting, with the selected settings marked |
| [precision_recall.png](results/precision_recall.png) | Development and test precision–recall curves |
| [data_summary.json](results/data_summary.json) | Dataset and split counts |
| [dev_error_groups.csv](results/dev_error_groups.csv) | Development error summary for the selected history model |
| [recall_by_status.csv](results/recall_by_status.csv) | Development and test recall counts by payment history |

The training run also writes two local development samples for error analysis
under `results/private/`. Fannie Mae loan records and row-level outputs stay
local under the source's redistribution terms.
