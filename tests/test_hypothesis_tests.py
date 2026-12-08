from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scipy.stats import pearsonr, spearmanr

import src.hypothesis_tests as ht


def test_relative_humidity_bounds_and_physics():
    rh_dry = ht.relative_humidity(temp=30.0, dewp=5.0)
    rh_sat = ht.relative_humidity(temp=20.0, dewp=20.0)
    rh_clipped = ht.relative_humidity(temp=-50.0, dewp=50.0)

    assert 0.0 <= rh_dry < rh_sat
    assert pytest.approx(rh_sat, rel=1e-6) == 100.0
    assert 0.0 <= rh_clipped <= 100.0


def test_add_features_season_wind_and_rh():
    df = pd.DataFrame({
        "month": [1, 4, 7, 10],
        "wd": ["N", "E", "S", "W"],
        "TEMP": [15.0, 20.0, 25.0, 10.0],
        "DEWP": [10.0, 12.0, 15.0, 8.0],
    })
    out = ht.add_features(df)

    assert list(out["season"]) == ["Winter", "Spring", "Summer", "Autumn"]
    assert pytest.approx(out.loc[0, "wd_sin"], abs=1e-9) == 0.0
    assert pytest.approx(out.loc[0, "wd_cos"], abs=1e-9) == 1.0
    assert pytest.approx(out.loc[1, "wd_sin"], abs=1e-9) == 1.0
    assert pytest.approx(out.loc[1, "wd_cos"], abs=1e-9) == 0.0
    assert "RH" in out.columns


def test_summarize_and_compare_groups():
    a = np.array([10.0, 12.0, 14.0, 16.0, 18.0])
    b = np.array([50.0, 55.0, 60.0, 65.0, 70.0])

    s = ht.summarize(a)
    assert s["n"] == 5
    assert pytest.approx(s["median"]) == 14.0
    assert pytest.approx(s["iqr"]) == 4.0
    assert s["ci_low"] < s["mean"] < s["ci_high"]

    cmp = ht.compare_groups(a, b)
    assert cmp["n_a"] == 5 and cmp["n_b"] == 5
    assert cmp["median_a"] < cmp["median_b"]
    assert bool(cmp["significant"]) is True
    assert -1.0 <= cmp["rank_biserial"] <= 1.0


def test_safe_corr_handles_constant_series():
    const_x = pd.Series([5.0, 5.0, 5.0, 5.0])
    y = pd.Series([1.0, 2.0, 3.0, 4.0])
    stat_c, p_c = ht.safe_corr(pearsonr, const_x, y)
    assert np.isnan(stat_c) and np.isnan(p_c)

    x = pd.Series([1.0, 2.0, 3.0, 4.0])
    stat_v, p_v = ht.safe_corr(spearmanr, x, y)
    assert pytest.approx(stat_v) == 1.0
    assert not np.isnan(p_v)


def test_hypothesis_main_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    rng = np.random.default_rng(123)
    rows = []
    for station in ["S1", "S2"]:
        for month in [1, 4, 7, 10]:
            for i in range(15):
                rows.append({
                    "station": station,
                    "month": month,
                    "wd": "N" if i % 2 == 0 else "SW",
                    "TEMP": 5.0 + month + rng.normal(0, 1),
                    "PRES": 1015.0 + rng.normal(0, 2),
                    "DEWP": 2.0 + 0.5 * month + rng.normal(0, 1),
                    "RAIN": 0.0 if i % 3 != 0 else 1.2,
                    "WSPM": 1.0 if i % 2 == 0 else 3.5,
                    "PM2.5": (80.0 if month == 1 else 25.0) + rng.normal(0, 4),
                })

    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(results_dir / "cleaned_data.csv", index=False)

    monkeypatch.setattr(ht, "BASE_DIR", tmp_path)
    ht.main()

    assert (results_dir / "pm25_group_summary.csv").exists()
    assert (results_dir / "mannwhitney_tests.csv").exists()
    assert (results_dir / "stratified_correlation.csv").exists()
    assert (results_dir / "graphs" / "pm25_by_season.png").exists()
    assert (results_dir / "graphs" / "stratified_spearman_heatmap.png").exists()