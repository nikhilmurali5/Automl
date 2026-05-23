import numpy as np
import pandas as pd
from .data_loader import DataLoader
from .preprocessing import get_preprocessor, encode_target
from .trainer import ModelTrainer
from .critic import Critic


class AutoMLController:
    def __init__(self, file, target_column=None):
        self.loader = DataLoader(file)
        self.target = target_column
        self.results = {}

    def execute_pipeline(self):
        # 1. Load
        df, is_large = self.loader.optimize_and_sample()

        # 🔥 FIX 1: Normalize dirty values
        df = df.replace(["?", "NA", "N/A", "", "None"], np.nan)

        if not self.target:
            self.target = df.columns[-1]

        # 2. Drop rows where target is missing
        df = df.dropna(subset=[self.target])

        # 3. Detect problem type
        mode = self.loader.detect_problem_type(self.target)

        X = df.drop(columns=[self.target])
        y = df[self.target]

        # 4. Encode target
        if mode == "classification":
            y, _ = encode_target(y)

        # 5. Preprocess
        preprocessor = get_preprocessor(X)
        X_transformed = preprocessor.fit_transform(X)

        try:
            feature_names = preprocessor.get_feature_names_out()
        except Exception:
            feature_names = [f"f_{i}" for i in range(X_transformed.shape[1])]

        # 6. Train
        trainer = ModelTrainer(mode)
        model, score = trainer.train(X_transformed, y)

        # 7. Critic
        critic = Critic()
        importances = model.feature_importances_

        is_valid, issues = critic.validate(
            score, mode, X_transformed, y, importances, feature_names
        )

        # 8. 🔁 AUTO-RETRAIN (Improved)
        retrain_note = None

        if not is_valid:


            top_idx = np.argmax(importances)
            dominant_feature = feature_names[top_idx]

            # 🔥 Detect missing-value based feature
            if "?" in dominant_feature or "nan" in dominant_feature.lower():
                retrain_note = f"Removed missing-driven feature: {dominant_feature}"
            else:
                retrain_note = f"Removed dominant feature: {dominant_feature}"

            original_col = dominant_feature.split("__")[-1]

            if original_col in X.columns:
                X = X.drop(columns=[original_col])

                # Re-preprocess
                preprocessor = get_preprocessor(X)
                X_transformed = preprocessor.fit_transform(X)

                try:
                    feature_names = preprocessor.get_feature_names_out()
                except Exception:
                    feature_names = [f"f_{i}" for i in range(X_transformed.shape[1])]

                # Retrain
                model, score = trainer.train(X_transformed, y)
                importances = model.feature_importances_

                # Re-evaluate
                is_valid, issues = critic.validate(
                    score, mode, X_transformed, y, importances, feature_names
                )

        # 9. Output
        self.results = {
            "mode": mode,
            "is_large": is_large,
            "score": score,
            "model_name": trainer.model_name,
            "is_valid": is_valid,
            "issues": issues,
            "feature_names": feature_names,
            "importances": importances,
            "X_transformed": X_transformed,
            "trainer_ref": trainer,
            "retrain_note": retrain_note
        }

        return self.results