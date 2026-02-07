import inspect

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from utils import ensure_parent_dir, load_params, setup_logger

logger = setup_logger("model_building")


def build_encoder() -> OneHotEncoder:
    kwargs = {"handle_unknown": "ignore"}
    signature = inspect.signature(OneHotEncoder).parameters
    if "sparse_output" in signature:
        kwargs["sparse_output"] = False
    else:
        kwargs["sparse"] = False
    return OneHotEncoder(**kwargs)


def main() -> None:
    params = load_params()
    train_path = params["data"]["train_path"]
    model_path = "models/model.pkl"
    target_col = params["data"]["target_col"]
    configured_cat_cols = params["preprocessing"]["categorical_cols"]
    rf_params = params["model"]["random_forest"]

    train_df = pd.read_csv(train_path)
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col].astype(int)

    categorical_cols = [col for col in configured_cat_cols if col in X_train.columns]
    numeric_cols = [col for col in X_train.columns if col not in categorical_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_cols),
            ("categorical", build_encoder(), categorical_cols),
        ]
    )

    model = RandomForestClassifier(
        n_estimators=int(rf_params["n_estimators"]),
        max_depth=int(rf_params["max_depth"]) if rf_params["max_depth"] is not None else None,
        min_samples_split=int(rf_params["min_samples_split"]),
        min_samples_leaf=int(rf_params["min_samples_leaf"]),
        random_state=int(rf_params["random_state"]),
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    pipeline.fit(X_train, y_train)

    ensure_parent_dir(model_path)
    joblib.dump(pipeline, model_path)
    logger.info("Saved trained model to %s", model_path)


if __name__ == "__main__":
    main()
