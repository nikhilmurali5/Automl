import numpy as np


class Critic:
    def validate(self, score, mode, X, y, feature_importances, feature_names=None):
        issues = []
        is_valid = True

        # 🔥 1. PERFORMANCE CHECK
        if mode == "classification":
            if score < 0.5:
                issues.append(f"Low performance detected: F1 {score:.2f}")
                is_valid = False

            # 🚨 suspicious perfect score
            if score >= 0.99:
                issues.append("Suspiciously high score (possible overfitting or leakage)")
                is_valid = False

        # 🔥 2. FEATURE DOMINANCE CHECK (STRONGER)
        max_imp = np.max(feature_importances)

        if max_imp > 0.6:
            issues.append(f"Feature dominance detected (importance={max_imp:.2f})")
            is_valid = False

        # 🔥 3. MISSING-VALUE FEATURE DETECTION (CRITICAL FIX)
        if feature_names is not None:
            top_idx = np.argmax(feature_importances)
            top_feature = feature_names[top_idx].lower()

            if "?" in top_feature or "nan" in top_feature:
                issues.append("Model relies on missing-value category")
                is_valid = False

        # 🔥 4. NOISE FEATURE CHECK (optional but strong)
        if feature_names is not None:
            for i, name in enumerate(feature_names):
                if "random_noise" in name.lower() and feature_importances[i] > 0.2:
                    issues.append("Model is using noise feature (random_noise)")
                    is_valid = False
                    break

        # 🔥 FINAL DECISION
        if len(issues) == 0:
            return True, ["Model passed validation"]

        return False, issues