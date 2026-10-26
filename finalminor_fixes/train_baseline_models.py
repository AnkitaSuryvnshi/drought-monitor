import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import shap
from ml_features import FEATURES, TARGET, CDI_LAGS, make_features

df = make_features(pd.read_csv("data/ml_ready_dataset.csv"))
df_model = df.dropna(subset=CDI_LAGS + [TARGET])

# Time-based split (not random): train on earlier years, test on later ones
train = df_model[df_model['year'] <= 2021]
test = df_model[df_model['year'] > 2021]

X_train, y_train = train[FEATURES], train[TARGET]
X_test, y_test = test[FEATURES], test[TARGET]
print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
if len(X_test) < 1000:
    print("WARNING: test set is small - R2 will not be reliable")

# --- Ridge (simple linear autoregression: the benchmark every ML model must beat) ---
ridge = Ridge(alpha=1.0).fit(X_train, y_train)
ridge_pred = ridge.predict(X_test)

# --- Random Forest ---
rf = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

# --- XGBoost ---
xgb_model = xgb.XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.05, random_state=42)
xgb_model.fit(X_train, y_train)
xgb_pred = xgb_model.predict(X_test)


def report(name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"{name:20s}  RMSE: {rmse:.4f}   MAE: {mae:.4f}   R²: {r2:.4f}")


print("\n--- Model Performance (test set, 2022-2023) ---")
report("Zero (climatology)", y_test, np.zeros(len(y_test)))
report("Persistence", y_test, test['CDI2'].fillna(0))          # next month = this month
report("Ridge (linear)", y_test, ridge_pred)
report("Random Forest", y_test, rf_pred)
report("XGBoost", y_test, xgb_pred)

# --- SHAP explainability (on XGBoost, sampled for speed) ---
print("\nComputing SHAP values...")
X_shap = X_test.sample(min(5000, len(X_test)), random_state=42)
explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_shap)

shap_importance = pd.DataFrame({
    'feature': FEATURES,
    'mean_abs_shap': np.abs(shap_values).mean(axis=0)
}).sort_values('mean_abs_shap', ascending=False)

print("\nFeature importance (SHAP):")
print(shap_importance)

metadata = [c for c in ['state', 'district', 'district_id', 'year', 'month'] if c in test.columns]
test_results = test[metadata + [TARGET]].copy()
test_results['persistence'] = test['CDI2'].fillna(0).values
test_results['ridge_pred'] = ridge_pred
test_results['rf_pred'] = rf_pred
test_results['xgb_pred'] = xgb_pred

test_results.to_csv("data/model_predictions.csv", index=False)
shap_importance.to_csv("data/shap_feature_importance.csv", index=False)

print("\nSaved predictions to data/model_predictions.csv")
print("Saved SHAP importance to data/shap_feature_importance.csv")
