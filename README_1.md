# Housing Price Prediction — My First ML Project

This is my first machine learning project. I built a model that predicts median house prices using the California Housing dataset. I learned about pipelines, preprocessing, cross-validation, and saving models using joblib.

---

## What I learned from this project

- How to do a proper train/test split (stratified, not just random)
- Why you shouldn't check performance only on training data
- How to handle missing values and categorical columns
- How to build a preprocessing pipeline so the same steps apply to new data
- The difference between Linear Regression and Random Forest
- What RMSE and MAE actually mean

---

## Dataset

The California Housing dataset — 20,640 rows, one row per block group. Features include location, number of rooms, population, median income, and ocean proximity.

Source: StatLib repository (also available via scikit-learn).

---

## How to run it

**Install dependencies:**
```
pip install -r requirements.txt
```

**Run everything (training + evaluation + plots):**
```
python main.py
```

That's it. The model gets saved to `models/` and the plots go to `outputs/`.

---

## Results

I tried two models:

| Model | CV RMSE |
|---|---|
| Linear Regression | $69,218 |
| Random Forest | $49,942 |

Random Forest was better so I used that as the final model.

**Test set performance:**
- RMSE: $47,198
- MAE: $30,929

The model is off by about $30–47k on average. Not perfect, but not bad for a first attempt with no hyperparameter tuning.

---

## Plots

Four plots are saved to `outputs/` after running:

| File | What it shows |
|---|---|
| `actual_vs_predicted.png` | How close predictions are to real prices |
| `model_comparison.png` | CV RMSE comparison between the two models |
| `feature_importance.png` | Which features the Random Forest relied on most |
| `income_vs_price.png` | Relationship between income and house prices |

---

## Project structure

```
housing-price-prediction/
├── data/
│   └── housing.csv
├── models/           ← saved after running main.py
├── outputs/          ← plots saved here
├── main.py           ← everything in one file
├── requirements.txt
└── README.md
```

---

## What I'd improve next time

- Try tuning the hyperparameters (n_estimators, max_depth etc.)
- Add more features like rooms per household
- Try Gradient Boosting
- Maybe build a small web app to make predictions

---

*Built while following along with the scikit-learn chapters and the ML steps PDF.*
