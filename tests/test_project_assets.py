import joblib
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT / "deployment" / "model_registry" /
    "1.0.0" / "puridh_ai_model.pkl"
)

DATA_PATH = (
    ROOT / "data" / "raw" /
    "PURIDH_AI_Engine_Predictive_Maintenance.csv"
)

EXPECTED_FEATURES = [
    "Engine_RPM",
    "Lub_Oil_Pressure",
    "Fuel_Pressure",
    "Coolant_Pressure",
    "Lub_Oil_Temperature",
    "Coolant_Temperature"
]


def test_model_package_exists():
    assert MODEL_PATH.is_file()


def test_model_package_structure():
    package = joblib.load(MODEL_PATH)

    assert isinstance(package, dict)
    assert package["model_name"] == "XGBoost"
    assert package["model_version"] == "1.0.0"
    assert package["target"] == "Engine_Condition"
    assert package["features"] == EXPECTED_FEATURES
    assert package["model"] is not None


def test_dataset_structure():
    assert DATA_PATH.is_file()

    df = pd.read_csv(DATA_PATH)

    assert len(df) > 0
    assert set(EXPECTED_FEATURES + ["Engine_Condition"]).issubset(
        set(df.columns)
    )


def test_dataset_target_values():
    df = pd.read_csv(DATA_PATH)

    assert set(df["Engine_Condition"].dropna().unique()).issubset(
        {0, 1}
    )
