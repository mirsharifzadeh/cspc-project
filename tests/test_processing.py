import importlib
from pathlib import Path
import numpy as np
import pandas as pd
import pytest


def _reload_with_base_dir(mod, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fake_file = tmp_path / "src" / Path(mod.__file__).name
    fake_file.parent.mkdir(parents=True, exist_ok=True)
    real_file = Path(mod.__file__).resolve()
    orig_resolve = Path.resolve

    def _resolve(self, *args, **kwargs):
        resolved = orig_resolve(self, *args, **kwargs)
        if resolved == real_file:
            return fake_file
        return resolved

    monkeypatch.setattr(Path, "resolve", _resolve)
    monkeypatch.setitem(mod.__dict__, "__file__", str(fake_file))
    return importlib.reload(mod)


def test_filling_and_fillstr_interpolation_and_edge_values():
    import src.processing as processing

    s_num = pd.Series([10.0, np.nan, 30.0, np.nan])
    filled_num = processing.filling(s_num)
    assert filled_num.isna().sum() == 0
    assert pytest.approx(filled_num.iloc[1]) == 20.0
    assert pytest.approx(filled_num.iloc[3]) == 30.0

    s_leading_nan = pd.Series([np.nan, np.nan, 12.0])
    filled_lead = processing.filling(s_leading_nan)
    assert list(filled_lead) == [12.0, 12.0, 12.0]

    s_wd = pd.Series([None, "N", None, "SE", None])
    filled_wd = processing.fillstr(s_wd)
    assert list(filled_wd) == ["N", "N", "N", "SE", "SE"]


def test_processing_pipeline_sorts_drops_no_and_isolates_stations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        {"No": 2, "year": 2015, "month": 1, "day": 1, "hour": 2, "PM2.5": 50.0, "PM10": 80.0, "SO2": 10.0, "NO2": 20.0, "CO": 500.0, "O3": 40.0, "TEMP": 0.0, "PRES": 1020.0, "DEWP": -5.0, "RAIN": 0.0, "WSPM": 2.0, "wd": "N", "station": "StationA"},
        {"No": 1, "year": 2015, "month": 1, "day": 1, "hour": 1, "PM2.5": np.nan, "PM10": 60.0, "SO2": 8.0, "NO2": 18.0, "CO": 400.0, "O3": 45.0, "TEMP": -1.0, "PRES": 1021.0, "DEWP": -6.0, "RAIN": 0.0, "WSPM": 1.5, "wd": np.nan, "station": "StationA"},
        {"No": 3, "year": 2015, "month": 1, "day": 1, "hour": 1, "PM2.5": 200.0, "PM10": 250.0, "SO2": 30.0, "NO2": 60.0, "CO": 1200.0, "O3": 15.0, "TEMP": 5.0, "PRES": 1015.0, "DEWP": -2.0, "RAIN": 0.0, "WSPM": 3.0, "wd": "S", "station": "StationB"},
    ]
    pd.DataFrame(rows).to_csv(data_dir / "PRSA_Data_Test_20130301-20170228.csv", index=False)

    import src.processing as processing
    _reload_with_base_dir(processing, tmp_path, monkeypatch)

    out_file = tmp_path / "results" / "cleaned_data.csv"
    assert out_file.exists()

    cleaned = pd.read_csv(out_file)
    assert "No" not in cleaned.columns
    assert "datetime" in cleaned.columns
    assert cleaned.isna().sum().sum() == 0

    station_a = cleaned[cleaned["station"] == "StationA"].reset_index(drop=True)
    station_b = cleaned[cleaned["station"] == "StationB"].reset_index(drop=True)

    assert list(station_a["hour"]) == [1, 2]
    assert pytest.approx(station_a.loc[0, "PM2.5"]) == 50.0
    assert station_a.loc[0, "wd"] == "N"
    assert pytest.approx(station_b.loc[0, "PM2.5"]) == 200.0