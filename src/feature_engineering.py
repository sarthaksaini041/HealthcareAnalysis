import json

import pandas as pd
from sklearn.model_selection import train_test_split

from utils import ensure_parent_dir, load_params, setup_logger

logger = setup_logger("feature_engineering")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    engineered = df.copy()

    if {"cholesterol", "age"}.issubset(engineered.columns):
        safe_age = engineered["age"].replace(0, 1)
        engineered["cholesterol_age_ratio"] = engineered["cholesterol"] / safe_age

    if {"bp", "age"}.issubset(engineered.columns):
        safe_age = engineered["age"].replace(0, 1)
        engineered["bp_age_ratio"] = engineered["bp"] / safe_age

    if "st_depression" in engineered.columns:
        engineered["high_st_depression"] = (engineered["st_depression"] > 1.0).astype(int)

    if "max_hr" in engineered.columns:
        median_max_hr = engineered["max_hr"].median()
        engineered["low_max_hr"] = (engineered["max_hr"] < median_max_hr).astype(int)

    return engineered


def main() -> None:
    params = load_params()
    cleaned_path = params["data"]["cleaned_path"]
    train_path = params["data"]["train_path"]
    test_path = params["data"]["test_path"]
    target_col = params["data"]["target_col"]
    test_size = float(params["data"]["test_size"])
    random_state = int(params["data"]["random_state"])
    summary_path = params["feature_engineering"]["feature_summary_path"]

    df = pd.read_csv(cleaned_path)
    df = add_features(df)

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' missing after feature engineering.")

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[target_col],
    )

    ensure_parent_dir(train_path)
    ensure_parent_dir(test_path)
    ensure_parent_dir(summary_path)
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    feature_cols = [col for col in df.columns if col != target_col]
    summary = {
        "num_features": len(feature_cols),
        "feature_columns": feature_cols,
        "train_shape": list(train_df.shape),
        "test_shape": list(test_df.shape),
    }
    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    logger.info("Saved train data to %s and test data to %s", train_path, test_path)
    logger.info("Saved feature summary to %s", summary_path)


if __name__ == "__main__":
    main()
