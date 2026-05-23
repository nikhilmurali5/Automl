import pandas as pd
import numpy as np


class DataLoader:
    def __init__(self, file):
        self.df = pd.read_csv(file)
        self.is_large = False

    def optimize_and_sample(self):
        # Memory optimization
        for col in self.df.select_dtypes(include=['float']).columns:
            self.df[col] = self.df[col].astype(np.float32)

        # Sampling logic for large datasets (>100MB approx)
        if self.df.memory_usage(deep=True).sum() > 100_000_000:
            self.is_large = True
            self.df = self.df.sample(frac=0.2, random_state=42)

        return self.df, self.is_large

    def detect_problem_type(self, target):
        unique_vals = self.df[target].nunique()
        if self.df[target].dtype == 'object' or unique_vals <= 10:
            return "classification"
        return "regression"