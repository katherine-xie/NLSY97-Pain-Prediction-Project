"""
Maps original reference numbers to descriptive names (NLSY97 dataset)

"""

# Map original reference numbers to more descriptive names
COLUMN_NAMES = {
    # Respondent information
    "R0000100": "respondent_id",
    "U0013202": "interview_year_2015_round",
    "U3450202": "interview_year_2019_round",
    # General health
    "U0001800": "age_at_interview_2015",
    "U1096500": "self_rated_health_2015",
    "U1100200": "health_limits_kind_of_work_2015",
    "U1100300": "health_limits_amount_of_work_2015",
    # Vigorous physical activity
    "U1098200": "vigorous_activity_status_2015",
    "U1098300": "vigorous_activity_frequency_2015",
    "U1098400": "vigorous_activity_frequency_unit_2015",
    "U1098500": "vigorous_activity_duration_2015",
    "U1098600": "vigorous_activity_duration_unit_2015",
    # Moderate physical activity
    "U1098700": "moderate_activity_status_2015",
    "U1098800": "moderate_activity_frequency_2015",
    "U1098900": "moderate_activity_frequency_unit_2015",
    "U1099000": "moderate_activity_duration_2015",
    "U1099100": "moderate_activity_duration_unit_2015",
    # Strength-building activity
    "U1099200": "strength_activity_status_2015",
    "U1099300": "strength_activity_frequency_2015",
    "U1099400": "strength_activity_frequency_unit_2015",
    "U1099500": "strength_activity_duration_2015",
    "U1099600": "strength_activity_duration_unit_2015",
    # Chronic pain target
    "U4368200": "chronic_pain_30d_2019",
}


# Additional variables for Notebook 02
LIFESTYLE_COLUMN_NAMES = {
    # Main job roster position
    "U0000100": "main_job_roster_index_2015",

    # Dietary habits
    "U1096600": "fruit_frequency_category_2015",
    "U1096700": "vegetable_frequency_category_2015",
    "U1096900": "fast_food_frequency_2015",
    "U1097000": "fast_food_frequency_unit_2015",

    # Screen time
    "U1099700": "computer_use_category_2015",
    "U1099800": "tv_viewing_category_2015",

    # Sleep
    "U1099900": "sleep_hours_weeknight_2015",

    # Occupation codes (2002 Census)
    "U1127100": "occupation_code_01_2015",
    "U1127200": "occupation_code_02_2015",
    "U1127300": "occupation_code_03_2015",
    "U1127400": "occupation_code_04_2015",
    "U1127500": "occupation_code_05_2015",
    "U1127600": "occupation_code_06_2015",
    "U1127700": "occupation_code_07_2015",
    "U1127800": "occupation_code_08_2015",
    "U1127900": "occupation_code_09_2015",
    "U1128000": "occupation_code_10_2015",
    "U1128100": "occupation_code_11_2015",
    "U1128200": "occupation_code_12_2015",

    # Current employment status for each roster position
    "U1341100": "current_job_flag_01_2015",
    "U1341200": "current_job_flag_02_2015",
    "U1341300": "current_job_flag_03_2015",
    "U1341400": "current_job_flag_04_2015",
    "U1341500": "current_job_flag_05_2015",
    "U1341600": "current_job_flag_06_2015",
    "U1341700": "current_job_flag_07_2015",
    "U1341800": "current_job_flag_08_2015",
    "U1341900": "current_job_flag_09_2015",
    "U1342000": "current_job_flag_10_2015",
    "U1342100": "current_job_flag_11_2015",
    "U1342200": "current_job_flag_12_2015",
}
