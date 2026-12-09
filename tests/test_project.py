import sys
import pytest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data_utils import load_data, validate_data, FEATURES, TARGET

def test_iris_dataset_schema():
    df = load_data()
    assert df.shape == (150, 5)
    assert set(FEATURES + [TARGET]).issubset(df.columns)

def test_data_quality():
    result = validate_data(load_data())
    assert result["valid"]
    assert result["missing_values"] == 0
    assert len(result["classes"]) == 3

def test_class_balance():
    counts = load_data()[TARGET].value_counts()
    assert counts.min() == counts.max() == 50



def test_data_quality_rejects_non_finite_measurements():
    df = load_data()
    df.loc[0, FEATURES[0]] = float("inf")
    result = validate_data(df)
    assert result["non_finite_values"] == 1
    assert not result["valid"]


def test_data_quality_rejects_non_positive_measurements():
    df = load_data()
    df.loc[0, FEATURES[0]] = 0
    result = validate_data(df)
    assert result["non_positive_values"] == 1
    assert not result["valid"]


def test_data_quality_rejects_unknown_species_label():
    df = load_data()
    df.loc[0, TARGET] = "unknown-species"
    result = validate_data(df)
    assert result["invalid_classes"] == 1
    assert not result["valid"]


def test_data_quality_rejects_duplicate_column_names():
    df = load_data()
    df.columns = [FEATURES[0], FEATURES[0], FEATURES[2], FEATURES[3], TARGET]
    with pytest.raises(ValueError, match="duplicate column names"):
        validate_data(df)


def test_data_quality_rejects_non_dataframe_input():
    with pytest.raises(TypeError, match="pandas DataFrame"):
        validate_data(None)

def test_data_quality_rejects_missing_target():
    df = load_data()
    df.loc[0, TARGET] = None
    result = validate_data(df)
    assert result["missing_values"] == 1
    assert result["invalid_classes"] == 1
    assert not result["valid"]


def test_data_quality_rejects_single_class_target():
    df = load_data()
    df[TARGET] = df[TARGET].iloc[0]
    result = validate_data(df)
    assert result["missing_classes"] == ["versicolor", "virginica"]
    assert not result["valid"]

def test_data_quality_rejects_non_numeric_features():
    df = load_data()
    df[FEATURES[0]] = df[FEATURES[0]].astype(object)
    df.loc[0, FEATURES[0]] = "not-a-number"
    result = validate_data(df)
    assert not result["valid"]
    assert result["numeric_features"] is False



def test_svm_candidate_uses_calibrated_probabilities_without_deprecated_svc_option():
    from sklearn.calibration import CalibratedClassifierCV
    from train import get_candidates

    estimator, parameter_grid = get_candidates()["Support Vector Machine"]
    calibrated = estimator.named_steps["model"]

    assert isinstance(calibrated, CalibratedClassifierCV)
    assert calibrated.estimator.probability in (False, "deprecated")
    assert callable(calibrated.predict_proba)
    assert calibrated.ensemble is False
    assert "model__estimator__C" in parameter_grid



def test_run_metadata_keeps_training_cv_separate_from_holdout_and_hashes_artifacts(tmp_path):
    import hashlib
    import json
    import pandas as pd

    from run_metadata import build_run_metadata, canonical_dataframe_sha256

    dataset = load_data()
    model_path = tmp_path / "best_iris_classifier.joblib"
    model_bytes = b"test-model-artifact"
    model_path.write_bytes(model_bytes)

    metadata = build_run_metadata(
        dataset=dataset,
        model_path=model_path,
        selected_model="Support Vector Machine",
        selected_parameters={
            "model__C": 0.1,
            "model__gamma": "scale",
            "model__kernel": "linear",
        },
        cv_accuracy=0.975,
        cv_accuracy_std=0.020412414523193135,
        test_metrics={
            "accuracy": 0.9333333333333333,
            "macro_precision": 0.9333333333333332,
            "macro_recall": 0.9333333333333332,
            "macro_f1": 0.9333333333333332,
        },
        roc_auc_ovr=0.99,
        random_state=42,
        test_fraction=0.2,
        cv_folds=5,
        training_rows=120,
        testing_rows=30,
        features=FEATURES,
        classes=["setosa", "versicolor", "virginica"],
    )

    assert metadata["cross_validation"]["mean"] == pytest.approx(0.975)
    assert metadata["cross_validation"]["standard_deviation"] == pytest.approx(0.020412414523193135)
    assert metadata["cross_validation"]["evaluation_scope"] == "training_partition_only"
    assert metadata["held_out_test"]["accuracy"] == pytest.approx(0.9333333333333333)
    assert metadata["held_out_test"]["samples"] == 30
    assert metadata["held_out_test"]["used_for_model_selection"] is False
    assert metadata["selected_parameters"]["model__C"] == 0.1
    assert metadata["dataset"]["canonical_csv_sha256"] == canonical_dataframe_sha256(dataset)
    assert metadata["model_artifact"]["sha256"] == hashlib.sha256(model_bytes).hexdigest()
    assert len(metadata["model_artifact"]["sha256"]) == 64


def test_run_metadata_rejects_training_holdout_row_mismatch(tmp_path):
    import pytest
    from run_metadata import build_run_metadata

    model_path = tmp_path / "model.joblib"
    model_path.write_bytes(b"model")
    with pytest.raises(ValueError, match="training_rows"):
        build_run_metadata(
            dataset=load_data(),
            model_path=model_path,
            selected_model="SVM",
            selected_parameters={},
            cv_accuracy=0.9,
            cv_accuracy_std=0.01,
            test_metrics={
                "accuracy": 0.9,
                "macro_precision": 0.9,
                "macro_recall": 0.9,
                "macro_f1": 0.9,
            },
            roc_auc_ovr=None,
            random_state=42,
            test_fraction=0.2,
            cv_folds=5,
            training_rows=119,
            testing_rows=30,
            features=FEATURES,
            classes=["setosa", "versicolor", "virginica"],
        )


def test_historical_metadata_cv_and_holdout_are_recovered_from_comparison_file():
    import csv
    import json

    root = Path(__file__).resolve().parents[1]
    metadata = json.loads((root / "outputs" / "run_metadata.json").read_text(encoding="utf-8"))
    with (root / "outputs" / "model_comparison.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    selected = next(row for row in rows if row["model"] == metadata["selected_model"])

    assert metadata["historical_reconstruction"]["source_file"] == "model_comparison.csv"
    assert metadata["cross_validation"]["mean"] == pytest.approx(float(selected["cv_accuracy"]))
    assert metadata["cross_validation"]["standard_deviation"] == pytest.approx(float(selected["cv_std"]))
    assert metadata["held_out_test"]["accuracy"] == pytest.approx(float(selected["test_accuracy"]))
    assert metadata["held_out_test"]["samples"] == 30
    assert metadata["dataset"]["canonical_csv_sha256"] is None
    assert metadata["model_artifact"]["sha256"] is None
