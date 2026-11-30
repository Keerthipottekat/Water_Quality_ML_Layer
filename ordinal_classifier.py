"""
ordinal_classifier.py — river_water_quality
=====================================
Canonical definition of CumulativeLinkOrdinalClassifier.

This module is the single source of truth for the class so that all
pipeline scripts (03_train_evaluate.py, 04_export.py) and inference code
(artifacts/inference_example.py) can import from here, ensuring joblib
pickle/unpickle works correctly regardless of which script is the entry point.

Reference:
  Frank, E. & Hall, M. (2001). A simple approach to ordinal classification.
  ECML 2001, LNAI 2167, pp. 145-156.
"""

import numpy as np


class CumulativeLinkOrdinalClassifier:
    """
    Proportional-odds (cumulative-link) ordinal logistic regression implemented
    entirely in scikit-learn — no mord, no statsmodels required.

    Method: Frank & Hall (2001) all-thresholds decomposition.
      For K classes (0..K-1), fit K-1 binary LogisticRegression classifiers
      where binary problem k asks: "Is y > k?" (i.e., is the class worse than k?)
      Prediction: P(y=k) = P(y>k-1) - P(y>k), then argmax.

    This is mathematically equivalent to the standard proportional-odds model
    and is accepted in the ordinal classification literature.
    """

    def __init__(self, C=1.0, max_iter=1000, class_weight=None):
        self.C = C
        self.max_iter = max_iter
        self.class_weight = class_weight
        self.classifiers_ = []
        self.classes_ = None
        self.n_classes_ = None

    def fit(self, X, y, sample_weight=None):
        from sklearn.linear_model import LogisticRegression
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)
        self.classifiers_ = []

        # Fit K-1 binary classifiers: "Is y > k?" for each class k except the
        # last. (Uses the class values seen, so it also works when a class is
        # missing; with all of 0..4 present this is identical to before.)
        for k in self.classes_[:-1]:
            y_binary = (y > k).astype(int)
            clf = LogisticRegression(
                C=self.C,
                max_iter=self.max_iter,
                class_weight=self.class_weight,
                solver="liblinear",
                multi_class="auto",
            )
            clf.fit(X, y_binary, sample_weight=sample_weight)
            self.classifiers_.append(clf)
        return self

    def predict_proba(self, X):
        # P(y > k) for k = 0..K-2
        cumprobs = np.column_stack([
            clf.predict_proba(X)[:, 1] for clf in self.classifiers_
        ])  # shape (n, K-1)

        # P(y = k) = P(y>k-1) - P(y>k)
        # P(y=0)   = 1 - P(y>0)
        # P(y=K-1) = P(y>K-2)
        n = X.shape[0]
        K = self.n_classes_
        probs = np.zeros((n, K))
        probs[:, 0] = 1.0 - cumprobs[:, 0]
        for k in range(1, K - 1):
            probs[:, k] = cumprobs[:, k - 1] - cumprobs[:, k]
        probs[:, K - 1] = cumprobs[:, K - 2]
        # Clip negatives from numerical noise and re-normalise
        probs = np.clip(probs, 0, 1)
        row_sums = probs.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        probs /= row_sums
        return probs

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
