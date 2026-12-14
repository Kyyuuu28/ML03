# -*- coding: utf-8 -*-
"""Assignment 3 training and single-record inference interface."""
import os
import numpy as np
import pandas as pd
from model import Model


class Solution:
    def __init__(self):
        self.model = Model(inference_mode=os.environ.get("ML2026_INFERENCE_MODE", "compiled"))

    def fit(self, X_train: pd.DataFrame, y_train: np.ndarray) -> None:
        self.model.fit(X_train, y_train)

    def forward(self, sample: dict) -> dict:
        probability = float(self.model.predict_probability(sample))
        return {"prediction": int(probability >= 0.5), "probability": probability}