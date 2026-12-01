"""
Merge original NLSY97 extract with lifestyle additions

"""

from pathlib import Path

import pandas as pd

from dsm_project.data.nlsy97_columns import (
    COLUMN_NAMES,
    LIFESTYLE_COLUMN_NAMES,
)

# Defining file paths

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data/local"

ORIGINAL_CSV = (
    DATA_DIR / "nlsy97_raw_physical_activity_chronic_pain.csv"
)

ADDITIONS_CSV = (
    DATA_DIR / "nlsy97_raw_lifestyle_additions.csv"
)

OUTPUT_CSV = (
    DATA_DIR / "nlsy97_renamed_lifestyle_additions.csv"
)

ID_COL = "R0000100"


# Integrating the two datasets

def main():

    # Load both extracts 
    original = pd.read_csv(
        ORIGINAL_CSV, dtype=str, keep_default_na=False
    )

    additions = pd.read_csv(
        ADDITIONS_CSV, dtype=str, keep_default_na=False
    )

    # Check columns
    if set(original.columns) != set(COLUMN_NAMES):
        raise ValueError("Unexpected original dataset columns")

    expected_additions = set(LIFESTYLE_COLUMN_NAMES) | {ID_COL}

    if set(additions.columns) != expected_additions:
        raise ValueError("Unexpected lifestyle dataset columns")

    # Validate respondent IDs
    for df in (original, additions):

        if not df[ID_COL].str.fullmatch(r"[1-9][0-9]*").all():
            raise ValueError("Invalid/missing respondent IDs found")

        if not df[ID_COL].is_unique:
            raise ValueError("Duplicate respondent IDs found")

    # Verify that both contain the same respondents
    if set(original[ID_COL]) != set(additions[ID_COL]):
        raise ValueError("Respondent IDs don't match")

    # Merge the two datasets
    expanded = original.merge(
        additions,
        on=ID_COL,
        how="left",
        validate="one_to_one",
    )

    # Combine the column mappings
    expanded_mapping = COLUMN_NAMES | LIFESTYLE_COLUMN_NAMES

    # Rename columns
    expanded = expanded.rename(columns=expanded_mapping)

    # Validate merged dataset
    if expanded.shape != (len(original), len(expanded_mapping)):
        raise ValueError("Unexpected merged dataset dimensions")

    if not expanded.columns.is_unique:
        raise ValueError("Duplicate column names found")

    # Save the expanded dataset
    expanded.to_csv(OUTPUT_CSV, index=False)

    print(f"Original dataset: {original.shape}")
    print(f"Lifestyle additions: {additions.shape}")
    print(f"Expanded dataset: {expanded.shape}")
    print(f"Saved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
