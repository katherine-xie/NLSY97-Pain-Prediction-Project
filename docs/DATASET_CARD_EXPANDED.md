# Dataset Card — Expanded NLSY97 Lifestyle and Occupation Dataset Used for Notebook 02 and Notebook 03

**Note**: This dataset extends the original extract documented in [DATASET_CARD.md](DATASET_CARD.md) to use in Notebook 02, an unsupervised learning investigation of lifestyle patterns among office-oriented workers and workers in physically demanding occupations.

## Identity and Provenance

- **Dataset name:** The National Longitudinal Survey of Youth 1997 (NLSY97) — expanded lifestyle and occupation extract
- **Source owner:** U.S. Bureau of Labor Statistics (BLS), The National Longitudinal Surveys Program
- **Retrieval method and date:** The additional lifestyle and occupation extract was downloaded on November 30, 2026 via the NLS Investigator tool 
- **License or access agreement:** NLSY97 is public-use data and may be accessed through the NLS Investigator tool. Follow the official [NLS documentation](https://nlsinfo.org/) for citation, access, and redistribution guidance.
- **Immutable version, checksum, or query:** The new raw CSV extracts has the following SHA-256 checksum: 

    File name: `nlsy97_raw_lifestyle_additions.csv`

    ```text
    631f237856ac244219773778b18e1be22436708c214b9cb31c2552979a7f56b2
    ```

- **Data preparation:**
    - The original raw dataset is stored as `data/local/nlsy97_raw_physical_activity_chronic_pain.csv`
    - The additional extract is stored as `data/local/nlsy97_raw_lifestyle_additions.csv` 
    - The two uploaded extracts were verified to have unique, nonmissing, and identical respondent IDs in `scripts/merge_nlsy97_datasets.py`
    - The expanded data preparation procedure uses `scripts/merge_nlsy97_datasets.py` and the `COLUMN_NAMES` and `LIFESTYLE_COLUMN_NAMES` mappings in `src/dsm_project/data/nlsy97_columns.py` to rename the reference numbers of the variables into more descriptive column names
    - The output is `data/local/nlsy97_renamed_lifestyle_additions.csv`
    - You can reproduce it by running `uv run python scripts/merge_nlsy97_datasets.py` in the root directory
    - Note that the original extract and Notebook 01 pipeline remain unchanged.

## Observation and Sampling

The observation unit and original cohort are unchanged from the original extract. Notebook 02 focuses on employed Round 17 (2015–2016) respondents with usable occupational and lifestyle information. The analytical sample size and exclusions will be reported during the data preprocessing step in Notebook 02.

## Schema and Measurement

The expanded extract retains all 23 original columns and adds 7 new lifestyle fields and 25 new employment/occupation fields from Round 17. The definitions of the original variables are available in [DATASET_CARD.md](DATASET_CARD.md).

### 1. Screen Time (2015–2016)

| Column | Role | What It Represents | Values/Units |
| --- | --- | --- | --- |
| `computer_use_category_2015` | Clustering feature | Total computer use in a week | `1` = None; `2` = Less than 1 hour; `3` = 1–3 hours; `4` = 4–6 hours; `5` = 7–9 hours; `6` = 10 or more hours per week |
| `tv_viewing_category_2015` | Clustering feature | Television viewing in a week | `1` = Less than 2 hours; `2` = 3–10 hours; `3` = 11–20 hours; `4` = 21–30 hours; `5` = 31–40 hours; `6` = More than 40 hours per week |

### 2. Sleep (2015–2016)

| Column | Role | What It Represents | Values/Units |
| --- | --- | --- | --- |
| `sleep_hours_weeknight_2015` | Clustering feature | Usual sleep on a typical weeknight | Hours per night; observed nonnegative values range from `0` to `24` |

### 3. Dietary Habits (2015–2016)

#### A. Fruit and vegetable consumption

| Column | Role | What It Represents | Values/Units |
| --- | --- | --- | --- |
| `fruit_frequency_category_2015` | Clustering feature | Frequency of eating fruit during a typical week, excluding fruit juice | `1` = Does not typically eat fruit; `2` = 1–3 times per week; `3` = 4–6 times per week; `4` = Once per day; `5` = Twice per day; `6` = 3 times per day; `7` = 4 or more times per day |
| `vegetable_frequency_category_2015` | Clustering feature | Frequency of eating vegetables during a typical week, excluding french fries and potato chips | Same frequency categories as fruit consumption, except `1` = Does not typically eat vegetables |

#### B. Fast-food consumption

| Column | Role | What It Represents | Values/Units |
| --- | --- | --- | --- |
| `fast_food_frequency_2015` | Clustering feature input | Reported frequency of eating food from fast-food restaurants during the past seven days | Numerical count (interpret with frequency unit) |
| `fast_food_frequency_unit_2015` | Unit metadata | Time unit associated with the fast-food frequency | `1` = Per day; `2` = Per week |

### 4. Occupational Information (2015–2016)

NLSY97 organizes employment information using a job roster (a respondent can have multiple jobs during a survey round). Each employer/job is assigned a numbered roster position in `main_job_roster_index_2015`. 

There are a total of 25 occupational variables: 1 main job roster index, 12 occupation codes, and 12 current job flags.

| Column | Role | What It Represents | Values/Units |
| --- | --- | --- | --- |
| `main_job_roster_index_2015` | Job selection | Roster position of the respondent's current or most recent employer | Integer representing the roster position |
| `occupation_code_01_2015` through `occupation_code_12_2015` | Occupational classification | Occupation associated with each roster position | Four-digit code based on the 2002 Census Occupation Classification system |
| `current_job_flag_01_2015` through `current_job_flag_12_2015` | Sample eligibility | Whether the respondent still works for the employer at each roster position | `0` = No; `1` = Yes |

#### How the occupational variables work

The main job roster index identifies which occupation code and current job flag should be retrieved for each respondent. 

For example, consider a respondent with the following job roster:

| Roster Position | Occupation Code | Current Job Flag |
| --- | --- | --- |
| 1 | `4000` | `0` |
| 2 | `5700` | `1` |
| 3 | `4760` | `0` |
| 4–12 | `-4` | `-4` |

If `main_job_roster_index_2015` = `2`, the corresponding variables are:

- `occupation_code_02_2015` = `5700`: An occupation in the
  office and administrative support category
- `current_job_flag_02_2015` = `1`: The respondent currently
  works for this employer

The remaining roster positions are not used to determine the
selected occupation in this analysis. The current job flag is necessary because the main job roster index may refer to a former employer if the respondent is no longer employed.
Unused roster positions may contain valid skip codes (`-4`).

### Missing-Value Convention

The negative response codes documented in the original card remain unchanged.

### Availability Time and Data Leakage

Notebook 02 is a cross-sectional exploratory clustering investigation using Round 17 lifestyle information. There is no supervised prediction target.

To preserve the intended comparison:
- Do not use `respondent_id`, interview-year metadata, occupation codes, employment flags, or derived occupational groups as clustering features.
- Do not use `chronic_pain_30d_2019` or `interview_year_2019_round` to define clusters or filter eligible respondents.
- Document the selected lifestyle features, missing-value handling, ordinal encodings, frequency conversions, and scaling. For K-means, account for differing numerical scales and the limitations of treating ordinal codes as equally spaced.
- Select and evaluate the clustering approach using lifestyle information, then compare cluster membership across the occupational groups. Do not choose the clustering solution merely because it maximizes the desired occupational contrast.
- If a held-out evaluation is introduced, fit data-dependent preprocessing on the fitting subset only and apply it consistently to the held-out subset.

## Data Access and Privacy

The original dataset card's requirements also apply to the expanded extracts. Specifically, keep respondent-level data in the Git-ignored `data/local/` directory and use synthetic fixtures for integration tests (see `src/tests/`)

## Representativeness and Limitations

In addition to the limitations documented in the original card:

- **Selection effects:** Employment eligibility, missing lifestyle responses, and occupational exclusions can bias the sample. Unweighted results should not be treated as nationally representative.
- **Occupational measurement:** Occupation codes are not direct measures of sitting or exertion and the selected job may represent concurrent employment.
- **Lifestyle measurement:** Screen-time and fruit/vegetable categories have unequal intervals and open-ended upper categories. Computer use does not distinguish work from leisure; physical activity may include work activity. Dietary frequencies do not measure portion sizes; Sleep refers to typical weeknight hours rather than sleep quality.
- **Clustering:** Results depend on feature selection, encoding, scaling, missing-data handling, and the algorithm. Clustering is exploratory.
- **Causation:** Differences between occupational groups do not establish that occupation causes lifestyle behaviors.
