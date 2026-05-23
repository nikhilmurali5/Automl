import xgboost as xgb
import shap
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, root_mean_squared_error
from sklearn.model_selection import train_test_split


class ModelTrainer:
    def __init__(self, mode):
        self.mode = mode
        self.best_model = None
        self.model_name = None

    def train(self, X, y):
        # 🔥 FIX 1: Proper train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        if self.mode == "classification":
            models = {
                "XGBoost": xgb.XGBClassifier(
                    n_estimators=100,
                    random_state=42,
                    use_label_encoder=False,
                    eval_metric="logloss"
                ),
                "RandomForest": RandomForestClassifier(
                    n_estimators=100,
                    random_state=42
                ),
                "Logistic": LogisticRegression(max_iter=1000)
            }

            metric_fn = lambda yt, yp: f1_score(yt, yp, average='macro')

        else:
            models = {
                "XGBoost": xgb.XGBRegressor(n_estimators=100, random_state=42),
                "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42),
                "Ridge": Ridge()
            }

            metric_fn = lambda yt, yp: -root_mean_squared_error(yt, yp)

        best_score = -float('inf')

        # 🔥 Train + Evaluate properly
        for name, model in models.items():
            model.fit(X_train, y_train)

            preds = model.predict(X_test)  # ✅ FIXED
            score = metric_fn(y_test, preds)

            if score > best_score:
                best_score = score
                self.best_model = model
                self.model_name = name

        return self.best_model, best_score

    def get_shap_values(self, X_transformed, feature_names):
        # 🔥 Sample for SHAP
        sample_size = min(100, X_transformed.shape[0])
        X_sample = X_transformed[:sample_size]

        # 🔥 Safe explainer selection
        try:
            explainer = shap.TreeExplainer(self.best_model)
            shap_values = explainer.shap_values(
                X_sample, check_additivity=False
            )
        except Exception:
            # fallback (for Logistic, Ridge etc.)
            explainer = shap.Explainer(self.best_model, X_sample)
            shap_values = explainer(X_sample)

        return shap_values, X_sample, feature_names