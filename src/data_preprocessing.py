import pandas as pd

from utils import ensure_parent_dir, load_params, setup_logger, snake_case

logger = setup_logger("data_preprocessing")


def encode_target(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(int)

    mapping = {
        "presence": 1,
        "absence": 0,
        "yes": 1,
        "no": 0,
        "true": 1,
        "false": 0,
        "1": 1,
        "0": 0,
    }
    normalized = series.astype(str).str.strip().str.lower()
    encoded = normalized.map(mapping)

    if encoded.isna().any():
        bad_values = sorted(set(normalized[encoded.isna()].tolist()))
        raise ValueError(f"Unexpected target labels: {bad_values}")
    return encoded.astype(int)


def main() -> None:
    params = load_params()
    ingested_path = params["data"]["ingested_path"]
    cleaned_path = params["data"]["cleaned_path"]
    target_col = params["data"]["target_col"]
    categorical_cols = params["preprocessing"]["categorical_cols"]

    df = pd.read_csv(ingested_path)
    df.columns = [snake_case(col) for col in df.columns]

    if target_col not in df.columns:
        raise ValueError(f"Missing target column '{target_col}'. Available: {df.columns.tolist()}")

    df = df.drop_duplicates().reset_index(drop=True)
    df[target_col] = encode_target(df[target_col])

    feature_cols = [col for col in df.columns if col != target_col]
    for col in feature_cols:
        if df[col].isna().any():
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode(dropna=True)[0])

    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].astype(str)

    ensure_parent_dir(cleaned_path)
    df.to_csv(cleaned_path, index=False)
    logger.info("Saved cleaned data to %s with shape %s", cleaned_path, df.shape)


if __name__ == "__main__":
    main()
