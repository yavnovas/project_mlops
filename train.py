import os
import pickle
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import boto3
import numpy as np
import pandas as pd
from botocore.exceptions import ClientError, NoCredentialsError
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder


RANDOM_STATE = 42
TEST_SIZE = 0.2
NUMERIC_COLUMNS = (
    "accommodates",
    "bedrooms",
    "beds",
    "bathrooms",
    "minimum_nights",
    "latitude",
    "longitude",
)
CATEGORICAL_COLUMNS = (
    "room_type",
    "property_type",
    "neighbourhood_cleansed",
    "neighbourhood_group_cleansed",
    "neighbourhood",
    "bathrooms_text",
    "instant_bookable",
)


def read_listings():
    bucket = os.getenv("S3_BUCKET", "mlops26-course-bucket")
    key = os.getenv("S3_KEY", "prepared/listings.csv")
    endpoint = os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net")
    region = os.getenv("AWS_DEFAULT_REGION", "ru-central1")
    source = f"s3://{bucket}/{key}"

    with closing(boto3.client("s3", endpoint_url=endpoint, region_name=region)) as s3:
        try:
            response = s3.get_object(Bucket=bucket, Key=key)
        except NoCredentialsError as exc:
            raise RuntimeError(
                "Задайте переменные перед запуском"
            ) from exc
        except ClientError as exc:
            error_code = exc.response["Error"]["Code"]
            raise RuntimeError(f"Ошибка чтения {source} ({error_code})") from exc

        with closing(response["Body"]) as body:
            listings = pd.read_csv(body, low_memory=False)

    print(f"Источник: {source}")
    print(f"Строк: {len(listings):,}. Столбцов: {listings.shape[1]}.")
    return listings


def prepare_training_data(listings):
    if "price" not in listings:
        raise ValueError("В CSV отсутствует целевой столбец 'price'")

    price_text = listings["price"].astype("string").str.replace(r"[£$,\s]", "", regex=True)
    price = pd.to_numeric(price_text, errors="coerce")
    valid_price = price.notna() & np.isfinite(price) & (price > 0)

    numeric_features = [name for name in NUMERIC_COLUMNS if name in listings]
    categorical_features = [name for name in CATEGORICAL_COLUMNS if name in listings]
    feature_names = numeric_features + categorical_features
    if not feature_names:
        raise ValueError("В CSV отсутствуют ожидаемые признаки объявлений Inside Airbnb")

    features = listings.loc[valid_price, feature_names]
    target = price.loc[valid_price].astype(float)
    if len(target) < 10:
        raise ValueError("Требуется не менее 10 строк с корректной ценой для оценки на тесте")
    return features, target, numeric_features, categorical_features


def build_pipeline(numeric_features, categorical_features):
    numeric_pipeline = Pipeline(
        [
            (
                "parse",
                FunctionTransformer(
                    pd.DataFrame.apply,
                    kw_args={"func": pd.to_numeric, "errors": "coerce"},
                ),
            ),
            (
                "replace_infinity",
                FunctionTransformer(
                    pd.DataFrame.replace,
                    kw_args={"to_replace": [np.inf, -np.inf], "value": np.nan},
                ),
            ),
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("as_text", FunctionTransformer(pd.DataFrame.astype, kw_args={"dtype": "string"})),
            (
                "strip",
                FunctionTransformer(
                    pd.DataFrame.replace,
                    kw_args={"to_replace": r"^\s+|\s+$", "value": "", "regex": True},
                ),
            ),
            (
                "empty_as_missing",
                FunctionTransformer(
                    pd.DataFrame.replace, kw_args={"to_replace": "", "value": pd.NA}
                ),
            ),
            (
                "impute",
                SimpleImputer(
                    missing_values=pd.NA,
                    strategy="constant",
                    fill_value="__missing__",
                    keep_empty_features=True,
                ),
            ),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )
    regressor = RandomForestRegressor(
        n_estimators=150,
        min_samples_leaf=4,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return Pipeline([("preprocess", preprocessor), ("regressor", regressor)])


def save_pipeline(pipeline, model_path):
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=model_path.parent) as temp_dir:
        temp_path = Path(temp_dir) / model_path.name
        with temp_path.open("wb") as file:
            pickle.dump(pipeline, file, protocol=pickle.HIGHEST_PROTOCOL)
        temp_path.replace(model_path)


def main():
    listings = read_listings()
    features, target, numeric_features, categorical_features = prepare_training_data(listings)
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"Train: {len(y_train):,} строк. Test: {len(y_test):,} строк")

    pipeline = build_pipeline(numeric_features, categorical_features)
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    print(f"MAE: {mean_absolute_error(y_test, predictions):.3f} GBP")
    print(f"RMSE: {np.sqrt(mean_squared_error(y_test, predictions)):.3f} GBP")
    print(f"R²: {r2_score(y_test, predictions):.3f}")

    model_path = Path(os.getenv("MODEL_PATH", "artifacts/model.pkl"))
    save_pipeline(pipeline, model_path)
    print(f"Модель сохранена: {model_path}")


if __name__ == "__main__":
    main()
