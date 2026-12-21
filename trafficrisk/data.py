"""Load the accident table and build the pre-crash feature set.

Excluded as post-crash / investigation outcomes (not known when assessing risk): casualty details, number of casualties,
cause of accident, collision type and vehicle movement. Target: Serious or Fatal injury (1) vs Slight (0).
"""
from __future__ import annotations

import pandas as pd

POST_CRASH = ["Casualty_class", "Sex_of_casualty", "Age_band_of_casualty", "Casualty_severity", "Work_of_casuality",
              "Fitness_of_casuality", "Pedestrian_movement", "Number_of_casualties", "Cause_of_accident",
              "Type_of_collision", "Vehicle_movement"]
TARGET = "Accident_severity"
CATEGORICAL = ["Day_of_week", "Age_band_of_driver", "Sex_of_driver", "Educational_level", "Vehicle_driver_relation",
               "Driving_experience", "Type_of_vehicle", "Owner_of_vehicle", "Service_year_of_vehicle", "Defect_of_vehicle",
               "Area_accident_occured", "Lanes_or_Medians", "Road_allignment", "Types_of_Junction", "Road_surface_type",
               "Road_surface_conditions", "Light_conditions", "Weather_conditions"]
NUMERIC = ["hour", "Number_of_vehicles_involved"]
FEATURES = CATEGORICAL + NUMERIC


def parse_hour(s: pd.Series) -> pd.Series:
    t = pd.to_datetime(s.astype(str), format="%H:%M:%S", errors="coerce")
    return t.dt.hour.astype("float")


def featurize(df: pd.DataFrame) -> pd.DataFrame:
    """Raw rows (Excel columns or API payload) -> model features; unknown/missing categories become 'Unknown'."""
    out = pd.DataFrame(index=df.index)
    for c in CATEGORICAL:
        out[c] = df[c].astype("object").where(df[c].notna(), "Unknown").astype(str).str.strip() if c in df else "Unknown"
    out["hour"] = df["hour"].astype(float) if "hour" in df else (parse_hour(df["Time"]) if "Time" in df else float("nan"))
    out["Number_of_vehicles_involved"] = pd.to_numeric(df.get("Number_of_vehicles_involved"), errors="coerce")
    return out[FEATURES]


def load_excel(path: str) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_excel(path).drop_duplicates()
    y = df[TARGET].isin(["Serious Injury", "Fatal injury"]).astype(int)
    return featurize(df), y
