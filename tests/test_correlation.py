import importlib
from pathlib import Path
import numpy as np
import pandas as pd
import pytest


def test_correlation_outputs_and_normality_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    rng = np.random.default_rng(42)
    n = 120
    results_dir = tmp_path / "results"
    (results_dir / "graphs").mkdir(parents=True, exist_ok=True)

    num_cols = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
    data = {col: rng.normal(loc=20.0, scale=3.0, size=n) for col in num_cols}
    data["PM10"] = data["PM2.5"] * 1.5 + rng.normal(0, 0.5, size=n)
    data["RAIN"] = rng.uniform(0.0, 2.0, size=n)

    pd.DataFrame(data).to_csv(results_dir / "cleaned_data.csv", index=False)

    import src.correlation as correlation
    fake_file = tmp_path / "src" / "correlation.py"
    fake_file.parent.mkdir(parents=True, exist_ok=True)
    real_file = Path(correlation.__file__).resolve()
    orig_resolve = Path.resolve

    def _resolve(self, *args, **kwargs):
        resolved = orig_resolve(self, *args, **kwargs)
        if resolved == real_file:
            return fake_file
        return resolved

    monkeypatch.setattr(Path, "resolve", _resolve)
    monkeypatch.setitem(correlation.__dict__, "__file__", str(fake_file))
    importlib.reload(correlation)

    norm_path = results_dir / "normality_tests.csv"
    spearman_path = results_dir / "correlation_spearman.csv"
    pearson_path = results_dir / "correlation_pearson.csv"
    heat_sprm = results_dir / "graphs" / "correlation_heatmap.png"
    heat_prs = results_dir / "graphs" / "correlation_heatmap_prs.png"

    assert norm_path.exists()
    assert spearman_path.exists()
    assert pearson_path.exists()
    assert heat_sprm.exists() and heat_sprm.stat().st_size > 0
    assert heat_prs.exists() and heat_prs.stat().st_size > 0

    norm_df = pd.read_csv(norm_path)
    assert list(norm_df["name"]) == num_cols
    assert {"stats", "p_val", "skewness", "is_normal"}.issubset(norm_df.columns)
    assert norm_df["is_normal"].dtype == bool

    sprm_df = pd.read_csv(spearman_path, index_col=0)
    assert sprm_df.shape == (len(num_cols), len(num_cols))
    assert sprm_df.loc["PM2.5", "PM10"] > 0.8