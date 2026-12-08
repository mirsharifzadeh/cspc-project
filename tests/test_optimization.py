import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

import src.optimization as opt


def test_rate_of_change_and_cumulative_exposure():
    df = pd.DataFrame({
        "station": ["A", "A", "A", "B", "B"],
        "t": [0.0, 1.0, 2.0, 0.0, 2.0],
        "PM2.5": [10.0, 20.0, 40.0, 5.0, 15.0],
    })

    roc = opt.rate_of_change(df, col="PM2.5")
    assert pytest.approx(roc.iloc[0]) == 10.0
    assert pytest.approx(roc.iloc[1]) == 15.0
    assert pytest.approx(roc.iloc[2]) == 20.0
    assert pytest.approx(roc.iloc[3]) == 5.0
    assert pytest.approx(roc.iloc[4]) == 5.0

    cum_exp = opt.cumulative_exposure(df, col="PM2.5")
    assert pytest.approx(cum_exp.iloc[0]) == 0.0
    assert pytest.approx(cum_exp.iloc[1]) == 15.0 / 24.0
    assert pytest.approx(cum_exp.iloc[2]) == 45.0 / 24.0


def test_adjusted_r2_and_evaluate():
    assert pytest.approx(opt.adjusted_r2(r2=0.8, n=100, p=5)) == 1 - (1 - 0.8) * 99 / 94

    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    y_pred = np.array([12.0, 18.0, 33.0, 37.0])
    metrics = opt.evaluate(y_true, y_pred, p=2)
    assert set(metrics.keys()) == {"mse", "rmse", "mae", "r2", "adj_r2"}
    assert pytest.approx(metrics["mae"]) == 2.5
    assert pytest.approx(metrics["rmse"]) == np.sqrt(metrics["mse"])


def test_fit_models_and_fit_season_models_shapes():
    rng = np.random.default_rng(7)
    n = 120
    dates = pd.date_range("2014-06-01", periods=n, freq="7D")
    df = pd.DataFrame({
        "datetime": dates,
        "month": dates.month,
        "wd": ["NE"] * n,
        "TEMP": rng.uniform(15, 30, size=n),
        "PRES": rng.uniform(1000, 1025, size=n),
        "DEWP": rng.uniform(5, 20, size=n),
        "RAIN": np.zeros(n),
        "WSPM": rng.uniform(0.5, 5.0, size=n),
        "PM2.5": rng.uniform(10, 90, size=n),
    })
    df = opt.add_features(df)

    perf, coef = opt.fit_season_models(df)
    assert len(perf) == 6
    assert {r["split"] for r in perf} == {"random_80_20", "chronological_last_year"}
    assert {r["model"] for r in perf} == {"linear", "poly2_linear", "decision_tree"}
    assert len(coef) > 0


def test_predicted_mean_pm25_and_solve_abatement():
    features = opt.PRECURSORS + opt.MET_COLS
    X = pd.DataFrame(np.ones((30, len(features))) * 10.0, columns=features)
    X["SO2"] = np.linspace(20.0, 60.0, 30)
    X["NO2"] = np.linspace(30.0, 70.0, 30)
    X["CO"] = np.linspace(100.0, 300.0, 30)
    y = 10.0 + 1.5 * X["SO2"] + 1.0 * X["NO2"] + 0.2 * X["CO"]

    scaler = StandardScaler().fit(X)
    model = LinearRegression().fit(scaler.transform(X), y)

    baseline = opt.predicted_mean_pm25(np.zeros(3), X, model, scaler)
    target = baseline * 0.85
    res = opt.solve_abatement(X, model, scaler, target=target, max_cut=0.8)

    achieved = opt.predicted_mean_pm25(res.x, X, model, scaler)
    assert np.all(res.x >= 0.0) and np.all(res.x <= 0.8 + 1e-9)
    assert achieved <= target + 1e-4