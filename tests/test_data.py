from io import BytesIO
from unittest.mock import Mock

import pandas as pd
import pytest

import train


def test_read_listings_from_mocked_s3(monkeypatch):
    for name in ("S3_BUCKET", "S3_KEY", "S3_ENDPOINT_URL", "AWS_DEFAULT_REGION"):
        monkeypatch.delenv(name, raising=False)

    body = BytesIO("accommodates,price\n2,£90\n4,£150\n".encode("utf-8"))
    s3 = Mock(spec_set=["get_object", "close"])
    s3.get_object.return_value = {"Body": body}
    make_client = Mock(return_value=s3)
    monkeypatch.setattr(train.boto3, "client", make_client)

    actual = train.read_listings()

    expected = pd.DataFrame({"accommodates": [2, 4], "price": ["£90", "£150"]})
    pd.testing.assert_frame_equal(actual, expected)
    make_client.assert_called_once_with(
        "s3", endpoint_url="https://storage.yandexcloud.net", region_name="ru-central1"
    )
    s3.get_object.assert_called_once_with(
        Bucket="mlops26-course-bucket", Key="prepared/listings.csv"
    )
    assert body.closed
    s3.close.assert_called_once_with()


def test_prepare_training_data_filters_prices_and_selects_features(listings):
    features, target, numeric, categorical = train.prepare_training_data(listings)

    assert numeric == ["accommodates"]
    assert categorical == ["room_type"]
    pd.testing.assert_frame_equal(features, listings.loc[:9, numeric + categorical])
    expected = pd.Series(
        [1250.50, 95.0, 110.0, 120.0, 140.0, 160.0, 180.0, 200.0, 240.0, 300.0],
        name="price",
    )
    pd.testing.assert_series_equal(target, expected)


def test_prepare_training_data_requires_price_column(listings):
    with pytest.raises(ValueError, match="price"):
        train.prepare_training_data(listings.drop(columns="price"))
