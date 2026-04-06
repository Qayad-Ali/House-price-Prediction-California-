import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error, mean_absolute_error

# file paths
MODEL_FILE = "models/model.pkl"
PIPELINE_FILE = "models/pipeline.pkl"
DATA_FILE = "data/housing.csv"

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# --- load the dataset ---
housing = pd.read_csv(DATA_FILE)
print("Dataset loaded!")
print(housing.head())
print(housing.info())
print(housing.describe())

# --- split the data into train and test sets ---
# i learned that random splitting can cause bias based on income
# so we use stratified split based on income category

housing["income_cat"] = pd.cut(
    housing["median_income"],
    bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
    labels=[1, 2, 3, 4, 5]
)

split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
for train_index, test_index in split.split(housing, housing["income_cat"]):
    train_set = housing.loc[train_index].drop("income_cat", axis=1)
    test_set  = housing.loc[test_index].drop("income_cat", axis=1)

print(f"\nTrain size: {len(train_set)}  |  Test size: {len(test_set)}")

# separate features and labels
housing_train = train_set.drop("median_house_value", axis=1)
housing_labels = train_set["median_house_value"].copy()

# --- build the preprocessing pipeline ---
# numerical columns go through imputer then scaler
# categorical column (ocean_proximity) gets one hot encoded

num_attribs = housing_train.drop("ocean_proximity", axis=1).columns.tolist()
cat_attribs = ["ocean_proximity"]

num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_pipeline = Pipeline([
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

full_pipeline = ColumnTransformer([
    ("num", num_pipeline, num_attribs),
    ("cat", cat_pipeline, cat_attribs)
])

housing_prepared = full_pipeline.fit_transform(housing_train)
print("\nPreprocessing done! Shape:", housing_prepared.shape)

# --- train a few models to compare ---
print("\nTraining models...")

lin_reg = LinearRegression()
lin_reg.fit(housing_prepared, housing_labels)

forest_reg = RandomForestRegressor(n_estimators=100, random_state=42)
forest_reg.fit(housing_prepared, housing_labels)

# quick check on training data
lin_preds    = lin_reg.predict(housing_prepared)
forest_preds = forest_reg.predict(housing_prepared)

print("Linear Regression  RMSE (train):", round(root_mean_squared_error(housing_labels, lin_preds)))
print("Random Forest      RMSE (train):", round(root_mean_squared_error(housing_labels, forest_preds)))

# --- cross validation to see real performance ---
# cross val is better than just checking training error
# because it tests on data the model hasnt seen

print("\nRunning cross validation (this takes a bit)...")

lin_scores = -cross_val_score(lin_reg, housing_prepared, housing_labels,
                               scoring="neg_root_mean_squared_error", cv=5)
forest_scores = -cross_val_score(forest_reg, housing_prepared, housing_labels,
                                  scoring="neg_root_mean_squared_error", cv=5)

print(f"Linear Regression  CV RMSE: {lin_scores.mean():.0f}  (std: {lin_scores.std():.0f})")
print(f"Random Forest      CV RMSE: {forest_scores.mean():.0f}  (std: {forest_scores.std():.0f})")

# random forest is much better so ill use that as the final model

# --- evaluate on the test set ---
test_features = test_set.drop("median_house_value", axis=1)
test_labels   = test_set["median_house_value"]
test_prepared = full_pipeline.transform(test_features)

final_preds = forest_reg.predict(test_prepared)
test_rmse = root_mean_squared_error(test_labels, final_preds)
test_mae  = mean_absolute_error(test_labels, final_preds)

print(f"\n--- Final Model (Random Forest) on Test Set ---")
print(f"RMSE : ${test_rmse:,.0f}")
print(f"MAE  : ${test_mae:,.0f}")

# --- save the model ---
joblib.dump(forest_reg, MODEL_FILE)
joblib.dump(full_pipeline, PIPELINE_FILE)
print("\nModel and pipeline saved!")

# --- plots ---
# 1. actual vs predicted
plt.figure(figsize=(7, 5))
plt.scatter(test_labels, final_preds, alpha=0.2, s=8, color="steelblue")
plt.plot([test_labels.min(), test_labels.max()],
         [test_labels.min(), test_labels.max()],
         color="black", linewidth=1, linestyle="--", label="perfect prediction")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted House Prices")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/actual_vs_predicted.png", dpi=130)
plt.close()

# 2. model comparison bar chart
plt.figure(figsize=(6, 4))
models = ["Linear Regression", "Random Forest"]
rmses  = [lin_scores.mean(), forest_scores.mean()]
plt.bar(models, rmses, color=["#aec6e8", "#5b9bd5"], edgecolor="white")
plt.ylabel("CV RMSE ($)")
plt.title("Model Comparison (5-fold CV)")
for i, v in enumerate(rmses):
    plt.text(i, v + 500, f"${v:,.0f}", ha="center", fontsize=9)
plt.tight_layout()
plt.savefig("outputs/model_comparison.png", dpi=130)
plt.close()

# 3. feature importance
feature_names = list(num_attribs) + list(
    full_pipeline.named_transformers_["cat"]["onehot"].get_feature_names_out(cat_attribs)
)
importances = forest_reg.feature_importances_
indices = np.argsort(importances)[::-1][:10]

plt.figure(figsize=(8, 5))
plt.bar(range(10), importances[indices], color="#5b9bd5", edgecolor="white")
plt.xticks(range(10), [feature_names[i] for i in indices], rotation=30, ha="right", fontsize=8)
plt.ylabel("Importance")
plt.title("Top 10 Feature Importances (Random Forest)")
plt.tight_layout()
plt.savefig("outputs/feature_importance.png", dpi=130)
plt.close()

# 4. income vs house value
plt.figure(figsize=(7, 5))
plt.scatter(housing["median_income"], housing["median_house_value"],
            alpha=0.1, s=6, color="steelblue")
plt.xlabel("Median Income")
plt.ylabel("Median House Value")
plt.title("Income vs House Value")
plt.tight_layout()
plt.savefig("outputs/income_vs_price.png", dpi=130)
plt.close()

print("\nPlots saved to outputs/")
print("\nDone!")
