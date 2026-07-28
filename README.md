# Shinkansen Passenger Satisfaction

## 1st Place Hackathon Solution

![Winner certificate](assets/winner-certificate.jpg)

This repository presents the machine-learning pipeline behind my first-place finish in the Shinkansen Travel Experience hackathon hosted through the MIT IDSS AI program and Great Learning.

The task was to predict whether a passenger was satisfied with their overall experience on Japan's Shinkansen bullet train. My final submission achieved an accuracy of **0.959609**.

> This is a cleaned, portfolio-ready version of the original time-constrained hackathon notebook. The modeling strategy, validation design, ensemble logic, and decision rule are preserved. Changes focus on organization, naming, comments, portable file paths, and reproducibility checks.

## Result

| Result | Value |
|---|---:|
| Final rank | **1st place** |
| Leaderboard accuracy | **0.959609** |
| Team | MonoCore |
| Competition dates | October 2 to October 6, 2025 |
| Metric | Accuracy |

![Leaderboard showing first place](assets/leaderboard-proof.png)

## Problem

Passenger travel records and post-trip survey responses were supplied in separate files. The two sources had to be validated and joined by passenger `ID`. The target, `Overall_Experience`, is binary:

- `1`: satisfied
- `0`: not satisfied

The final submission required exactly 35,602 predictions with the columns `ID` and `Overall_Experience`.

## Winning approach

The final solution combines two complementary tabular models:

1. **FT-Transformer**
   - Treats every numeric and categorical feature as a token.
   - Uses learned numeric projections, categorical embeddings, self-attention, and a classification token.
   - Captures interactions among passenger attributes and service ratings.

2. **CatBoost**
   - Provides a strong gradient-boosted tree model for mixed tabular data.
   - Searches a compact parameter grid with early stopping.
   - Supplies direct feature importance for interpretation.

3. **Probability blending and threshold tuning**
   - Searches the CatBoost blend weight on the validation split.
   - Tunes the classification threshold directly for the competition metric.
   - Selects the blend only when it improves validation accuracy over CatBoost alone.

The selected blend used a CatBoost weight of `0.53`, an FT-Transformer weight of `0.47`, and a threshold of approximately `0.494`.

## Validation results

| Model | Validation accuracy | ROC AUC | Log loss |
|---|---:|---:|---:|
| FT-Transformer | 0.9588 at threshold 0.50 | 0.9939 | Not retained |
| CatBoost | 0.9575 | 0.9940 | 0.0986 |
| **Selected two-model blend** | **0.9609** | **0.9946** | **0.0919** |
| Optional three-model stack | 0.9608 | 0.9946 | 0.1077 |

The later LightGBM stacking experiment is retained in the notebook as an optional appendix. It was not selected as the final winning pipeline because it did not improve validation accuracy.

## Repository structure

```text
.
├── assets/
│   ├── leaderboard-proof.png
│   └── winner-certificate.jpg
├── data/
│   └── README.md
├── notebooks/
│   └── shinkansen_winning_solution.ipynb
├── results/
│   └── validation_metrics.csv
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Data setup

The competition data is not redistributed in this repository. Obtain the files through the original hackathon platform and place them in `data/` with these names:

```text
Traveldata_train.csv
Surveydata_train.csv
Traveldata_test.csv
Surveydata_test.csv
Sample_Submission.csv
```

The expected raw shapes are documented in [data/README.md](data/README.md).

## Run the notebook

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

jupyter lab
```

Open `notebooks/shinkansen_winning_solution.ipynb` and run the cells in order. Training the FT-Transformer is much faster with a CUDA-compatible GPU.

## Reproducibility and interpretation

- The train and validation split is stratified and uses a fixed random seed.
- Numeric medians, categorical mappings, and scaling parameters are learned from the training split only.
- Unknown validation or test categories map to a reserved index.
- Merge cardinality and submission schema are asserted before modeling and export.
- CatBoost feature importance is included to identify the strongest drivers of passenger satisfaction.

The validation split was also used for model selection, blend-weight search, and threshold tuning. Its reported accuracy is therefore a model-selection estimate. The held-out leaderboard score of `0.959609` is the stronger external performance result.

## License

The code is released under the [MIT License](LICENSE). The competition data is excluded and remains subject to the original provider's terms.

