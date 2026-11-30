"""
wqi_regressor.py -- WQI Spline-GAM classifier (recommended model)
================================================================
Single canonical definition so joblib can unpickle the model from any entry
point (training scripts, predict_server.py, river_station.py).

Idea
----
The Status label is just a banding of the continuous WQI column
(<10 Excellent, 10-20 Good, 20-30 Fair, 30-40 Poor, >=40 Very Poor), and WQI
is almost exactly a SUM of one smooth curve per sensor (an additive model fits
it with R^2 = 0.998). So instead of learning five classes from scratch we:

  1. regress WQI with a generalised additive model (GAM):
        WQI ~ base + f_DO(DO) + f_pH(pH) + f_ORP(ORP) + f_Cond(Cond) + f_Temp(Temp)
     each f is a cubic spline, fitted jointly by ridge regression;
  2. turn the predicted WQI into a class with the same fixed cut-offs.

Why this beats a plain classifier here
  * it uses the WQI number, which carries far more information than 5 labels,
    so the rare Excellent class (3 days of data) is just "low WQI", not a
    class the model must learn from a handful of examples;
  * the classes come out in order by construction (no Excellent<->Very Poor jumps);
  * outside the training range the curves continue as straight lines instead
    of going flat the way tree models do -- important for a new river;
  * every prediction splits exactly into per-sensor contributions, which the
    dashboard shows as the "why" bars.

Probabilities come from treating the WQI error as normal with the spread
measured on the validation split: P(class) = P(cut_lo <= WQI < cut_hi).
"""
import numpy as np


def _install_bspline_unpickle_compat():
    """Allow BSpline pickles from SciPy <1.18 (dict state) to unpickle in SciPy >=1.18."""
    try:
        from scipy.interpolate import BSpline
    except Exception:
        return
    orig_setstate = getattr(BSpline, "__setstate__", None)
    if orig_setstate is None or getattr(orig_setstate, "_wqi_compat", False):
        return

    def _compat_setstate(self, state):
        if isinstance(state, dict):
            self.__init__(
                state["t"],
                state["c"],
                state["k"],
                extrapolate=state.get("extrapolate", True),
                axis=state.get("axis", 0),
            )
        else:
            orig_setstate(self, state)

    _compat_setstate._wqi_compat = True
    BSpline.__setstate__ = _compat_setstate


_install_bspline_unpickle_compat()


class WQISplineClassifier:
    def __init__(self, n_knots=48, alpha=1.0, knots="quantile", cuts=(10.0, 20.0, 30.0, 40.0),
                 n_spline_features=5, feature_names=None):
        self.n_knots = n_knots
        self.alpha = alpha
        self.knots = knots
        self.cuts = list(cuts)
        self.n_spline_features = n_spline_features
        self.feature_names = feature_names

    def __setstate__(self, state):
        self.__dict__.update(state)
        # Models pickled on scikit-learn <1.7 lack SplineTransformer.handle_missing.
        if hasattr(self, "spline_") and not hasattr(self.spline_, "handle_missing"):
            self.spline_.handle_missing = "error"

    # -- design matrix: splines for the sensors, plain linear term for anything
    #    else (the binary Site flag in the with-site variant) ------------------
    def _design(self, X):
        X = np.asarray(X, dtype=float)
        k = self.n_spline_features
        B = self.spline_.transform(X[:, :k])
        return np.hstack([B, X[:, k:]]) if X.shape[1] > k else B

    def fit(self, X, wqi, X_val=None, wqi_val=None):
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import SplineTransformer

        X = np.asarray(X, dtype=float)
        wqi = np.asarray(wqi, dtype=float)
        self.n_spline_features = min(self.n_spline_features, X.shape[1])
        self.n_features_in_ = X.shape[1]
        if self.feature_names is None:
            self.feature_names = [f"x{i}" for i in range(X.shape[1])]
        self.spline_ = SplineTransformer(n_knots=self.n_knots, degree=3, knots=self.knots,
                                         extrapolation="linear").fit(X[:, :self.n_spline_features])
        self.ridge_ = Ridge(alpha=self.alpha).fit(self._design(X), wqi)
        self.n_basis_ = self.spline_.n_features_out_ // self.n_spline_features
        # centre each feature's curve on the training data, so a contribution
        # reads as "versus a typical training reading"
        self.term_means_ = self._terms(X).mean(axis=0)
        self.base_wqi_ = float(self.ridge_.intercept_ + self.term_means_.sum())
        if X_val is not None:
            res = np.asarray(wqi_val, dtype=float) - self.predict_wqi(X_val)
        else:
            res = wqi - self.predict_wqi(X)
        self.sigma_ = float(max(np.sqrt(np.mean(res ** 2)), 1e-3))
        self.classes_ = np.arange(len(self.cuts) + 1)
        self.n_classes_ = len(self.classes_)
        return self

    def _terms(self, X):
        """(n, n_features) raw additive term of each feature (before centring)."""
        D = self._design(X)
        nb, k = self.n_basis_, self.n_spline_features
        coef = self.ridge_.coef_
        cols = [D[:, j * nb:(j + 1) * nb] @ coef[j * nb:(j + 1) * nb] for j in range(k)]
        cols += [D[:, k * nb + j] * coef[k * nb + j] for j in range(D.shape[1] - k * nb)]
        return np.column_stack(cols)

    def predict_wqi(self, X):
        return self.ridge_.predict(self._design(X))

    def predict(self, X):
        return np.searchsorted(self.cuts, self.predict_wqi(X), side="right")

    def predict_proba(self, X):
        from scipy.special import ndtr
        mu = self.predict_wqi(X)[:, None]
        edges = np.array([-np.inf] + self.cuts + [np.inf])
        cdf = ndtr((edges[None, :] - mu) / self.sigma_)
        return np.diff(cdf, axis=1)

    def contributions(self, X):
        """Per-feature push on the predicted WQI, relative to a typical training
        reading. base_wqi_ + sum(contributions) == predict_wqi(X) exactly."""
        return self._terms(X) - self.term_means_
