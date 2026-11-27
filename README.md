# Upgrade Before the Cliff: Telecom Churn Prediction & Retention Proposal

A proof-of-concept business proposal for **Company A**, an anonymous US wireless carrier. The project predicts which subscribers will leave in the next 1–2 months and tests whether a targeted retention offer pays for itself.

Built as the final assignment for **GCI World 2026** (Matsuo-Iwasawa Lab, University of Tokyo).

---

## Key results

| | |
|---|---|
| **Key finding** | Churn jumps from **37.5% → 61.0%** once a customer's handset passes ~300 days, and peaks at **months 11–12** of tenure |
| **Best model** | LightGBM, **ROC-AUC 0.700** on a held-out test set (5-fold CV: 0.700 ± 0.004) |
| **Targeting power** | The riskiest 20% of customers churn at **74.5%** vs 49.6% on average (4.5× gap between top and bottom decile) |
| **Top churn driver** | Handset age (SHAP), which the company can act on |
| **Business impact** | Offering the top 20% a $60 upgrade/loyalty offer: **+$1.22M net revenue per campaign** (100K customers), vs +$0.49M if the same budget is spent at random |
| **Break-even** | The offer must keep at least **12.4%** of reached churners |

## Approach

1. **Market analysis:** a saturated US market (1.8 lines per person), falling revenue per line, and ~0.9% monthly postpaid churn at major carriers.
2. **EDA:** data-quality checks, missing values, churn by handset age, tenure, handset price and usage trend.
3. **Problem definition:** binary classification. The target is churn 31–60 days after the snapshot date, one row per customer.
4. **Feature engineering:** 13 new features covering device lifecycle, usage trends, service pain and bill structure. The ethnicity column was excluded for fairness.
5. **Experiments:** Logistic Regression, Random Forest, XGBoost and LightGBM, compared with stratified 70/30 split and 5-fold CV.
6. **Model insights:** lift by risk decile and SHAP feature importance.
7. **Business simulation:** net value by decile, break-even save rate, and sensitivity to offer cost and save rate.

### Model comparison (ROC-AUC)

| Model | CV AUC | Test AUC | Accuracy |
|---|---|---|---|
| Logistic Regression | 0.660 | 0.660 | 61.7% |
| Random Forest | 0.688 | 0.688 | 63.1% |
| XGBoost | 0.699 | 0.701 | 64.1% |
| **LightGBM** | **0.700** | **0.700** | **64.1%** |

## Repository structure

```
├── notebook.ipynb      # full reproducible analysis (EDA → model → business simulation)
├── slides.pdf          # 15-slide business proposal
├── references.txt      # external sources cited
└── README.md
```

## How to run

```bash
pip install pandas numpy scikit-learn lightgbm xgboost matplotlib
jupyter notebook notebook.ipynb
```

Put `Client.csv` and `Record.csv` in a `telecom/` folder next to the notebook. On Google Colab, the notebook mounts Drive and finds `MyDrive/Final Assignment/telecom` automatically. A full run takes about 18 minutes, mostly Random Forest cross-validation.

> **Data:** the Company A dataset was provided by the GCI course and is not included in this repository.

## Assumptions & limitations

- Offer cost ($60), save rate (25%) and a 12-month retained lifetime are assumptions, to be validated by an A/B pilot.
- The sample has 49.6% churn, far above real-world levels (~1%/month). The model's ranking still holds, but the dollar figures must be re-estimated on the full customer base.
- Handset age is correlated with churn. Only a randomised test can show that an upgrade offer causes customers to stay.
- Figures are revenue, not margin.

## Tech stack

Python · pandas · scikit-learn · LightGBM · XGBoost · SHAP (LightGBM built-in) · matplotlib

## Author

**Manahil Ahmad**, BS Artificial Intelligence, University of Management and Technology (UMT), Lahore · manahilahmad8600@gmail.com
