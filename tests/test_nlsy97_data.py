"""
Tests for the loading NLSY97 data (using synthetic fixture data)

"""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from dsm_project.config import ProjectConfig
from dsm_project.data import load_project_dataset
from dsm_project.data.nlsy97_columns import (
    COLUMN_NAMES,
    LIFESTYLE_COLUMN_NAMES,
)

# Define paths to fixture data
FIXTURE_PATH = "data/fixtures/nlsy97_synthetic_fixture.csv"
ADDITIONS_FIXTURE_PATH = "data/fixtures/nlsy97_synthetic_lifestyle_additions.csv"

# Test structure of the synthetic dataset
def test_fixture_structure():

    # Load the synthetic dataset
    df = pd.read_csv(FIXTURE_PATH)

    # Check that it has 10 rows and 23 columns
    assert df.shape == (10, 23)

    # Check that every respondent has a unique ID
    assert df["respondent_id"].is_unique

    # Check that target exists
    assert "chronic_pain_30d_2019" in df.columns


# Test that CSV adapter works
def test_nlsy97_adapter():

    # Create simple config for testing purposes
    config = ProjectConfig(
        path=Path("configs/student.toml"),
        project={},
        dataset={
            "adapter": "csv",
            "name": "Synthetic NLSY97",
            "path": FIXTURE_PATH,
            "identifier": "respondent_id",
            "observation_unit": "one synthetic respondent",
            "feature_columns": ["age_at_interview_2015"],
        },
        tasks={
            "classification": {
                "name": "Chronic pain",
                "target": "chronic_pain_30d_2019",
                "metric": "balanced_accuracy",
            }
        },
        split={
            "random_state": 438,
            "test_fraction": 0.25,
        },
    )

    # Load the fixture through the adapter
    dataset = load_project_dataset(config)

    # Check that the data loaded correctly
    assert dataset.observations.shape == (10, 23)


# Test duplicate respondants
def test_duplicate_respondent_ids():

    # Load data
    df = pd.read_csv(FIXTURE_PATH)

    # Create a duplicate respondent ID
    df.loc[1, "respondent_id"] = df.loc[0, "respondent_id"]

    # Verify that the duplicate is detected
    assert not df["respondent_id"].is_unique


# Expanded tests for the merged dataset

# Preparing the testing environment for new fixture
@pytest.fixture
def prepare_merge_script(tmp_path, monkeypatch):

    # Load existing synthetic datasets
    original = pd.read_csv(FIXTURE_PATH)
    additions = pd.read_csv(ADDITIONS_FIXTURE_PATH)

    # Convert names to raw reference numbers
    reverse_mapping = {
        v: k
        for k, v in (COLUMN_NAMES | LIFESTYLE_COLUMN_NAMES).items()
    }

    original = original.rename(columns=reverse_mapping)
    additions = additions.rename(columns=reverse_mapping)

    # Load the existing merge script
    script_path = (
        Path(__file__).resolve().parents[1]
        / "scripts/merge_nlsy97_datasets.py"
    )

    spec = importlib.util.spec_from_file_location(
        "merge_nlsy97_datasets", script_path
    )

    assert spec is not None and spec.loader is not None

    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    # Redirect the script to temporary files
    monkeypatch.setattr(script, "ORIGINAL_CSV", tmp_path / "original.csv")
    monkeypatch.setattr(script, "ADDITIONS_CSV", tmp_path / "additions.csv")
    monkeypatch.setattr(script, "OUTPUT_CSV", tmp_path / "expanded.csv")

    # Save temporary synthetic inputs
    original.to_csv(script.ORIGINAL_CSV, index=False)
    additions.to_csv(script.ADDITIONS_CSV, index=False)

    return script

# Verify structure of the expanded dataset
def test_expanded_dataset_structure(prepare_merge_script):

    prepare_merge_script.main()

    expanded = pd.read_csv(prepare_merge_script.OUTPUT_CSV)

    assert expanded.shape == (10, 55)
    assert expanded["respondent_id"].is_unique
    assert expanded["respondent_id"].notna().all()

# Test correct respondent matching
def test_merge_respondent_alignment(prepare_merge_script):

    prepare_merge_script.main()

    expanded = pd.read_csv(prepare_merge_script.OUTPUT_CSV)

    respondent = expanded[expanded["respondent_id"] == 90001]

    assert respondent["sleep_hours_weeknight_2015"].iloc[0] == 7
    assert respondent["computer_use_category_2015"].iloc[0] == 6

# Check that original values are preserved
def test_original_values_preserved(prepare_merge_script):

    prepare_merge_script.main()

    original = pd.read_csv(FIXTURE_PATH)
    expanded = pd.read_csv(prepare_merge_script.OUTPUT_CSV)

    pd.testing.assert_frame_equal(
        original,
        expanded[original.columns]
    )

# Test duplicate respondent IDs
def test_merge_duplicate_ids(prepare_merge_script):

    additions = pd.read_csv(prepare_merge_script.ADDITIONS_CSV)

    # Introduce a duplicate respondent ID
    additions.loc[1, "R0000100"] = additions.loc[0, "R0000100"]

    additions.to_csv(prepare_merge_script.ADDITIONS_CSV, index=False)

    # Check that the merge script raises an error
    with pytest.raises(ValueError, match="Duplicate respondent IDs"):
        prepare_merge_script.main()

# Test mismatched respondent IDs
def test_merge_mismatched_ids(prepare_merge_script):

    additions = pd.read_csv(prepare_merge_script.ADDITIONS_CSV)

    # Introduce an unmatched respondent ID
    additions.loc[0, "R0000100"] = 99999

    additions.to_csv(prepare_merge_script.ADDITIONS_CSV, index=False)

    with pytest.raises(ValueError, match="Respondent IDs don't match"):
        prepare_merge_script.main()