# Calibrated Credit Default Model with Expected-Loss Thresholding

Approve / review / deny revolving credit using **calibrated PD**, not raw classifier scores.

## What it does

1. UCI Credit Card Default load + expert features (utilization, delinquency, pay-to-bill)
2. Baseline balanced logistic regression and improved LightGBM
3. Platt scaling + isotonic calibration on a held-out calibrate split
4. Expected-loss / expected-profit threshold sweep under explicit LGD & margin assumptions
5. Streamlit underwriter console + model card

## Quick start

```bash
pip install -r requirements.txt
python scripts/run_mvp.py
streamlit run app/dashboard.py
pytest tests -q
```

## Key outputs

| File | Meaning |
|------|---------|
| `outputs/metrics.csv` | AUC / PR-AUC / Brier / ECE by model |
| `outputs/reliability_compare.csv` | Calibration curves |
| `outputs/threshold_sweep.csv` | Profit vs PD cutoff |
| `outputs/model_card.json` | Intended use, assumptions, limitations |
| `DECISION_MEMO.md` | Stakeholder memo |

## Limitations

- Demo LGD/margin are assumptions, not bank economics.
- UCI features are classic revolving-credit attributes, not a modern bureau stack.
- Not a production underwriting system.

## Live demo

[https://ds-calibrated-credit.streamlit.app/](https://ds-calibrated-credit.streamlit.app/)

## Sources

- Niculescu-Mizil & Caruana (2005). *Predicting Good Probabilities with Supervised Learning.* ICML.
- Ke et al. (2017). *LightGBM.* NeurIPS.
- Yeh & Lien (2009). UCI Default of Credit Card Clients dataset.
