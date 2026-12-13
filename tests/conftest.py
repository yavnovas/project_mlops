import pandas as pd
import pytest

from train import build_pipeline, prepare_training_data, save_pipeline


def pytest_configure(config):
    temp_root = config.rootpath / "artifacts" / "pytest" / "tmp"
    temp_root.mkdir(parents=True, exist_ok=True)
    env = pytest.MonkeyPatch()
    env.setenv("PYTEST_DEBUG_TEMPROOT", str(temp_root))
    config.add_cleanup(env.undo)


@pytest.fixture(scope="session")
def listings():
    return pd.DataFrame(
        {
            "accommodates": [1, 2, 2, 3, 3, 4, 4, 5, 6, 8, 2, 2, 2, 2],
            "room_type": ["Private room", "Entire home/apt", None, " "] * 3
            + ["Private room", "Private room"],
            "price": [
                " £1,250.50 ", "$95", "110", "120", "140", "160", "180",
                "200", "240", "300", "not listed", "0", "inf", "-10",
            ],
            "listing_id": range(14),
        }
    )


@pytest.fixture(scope="session")
def fitted_pipeline(listings):
    features, target, numeric, categorical = prepare_training_data(listings)
    pipeline = build_pipeline(numeric, categorical)
    pipeline.set_params(regressor__n_estimators=5, regressor__n_jobs=1)
    return pipeline.fit(features, target)


@pytest.fixture
def prediction_rows():
    return pd.DataFrame(
        {
            "accommodates": ["7", None, "inf"],
            "room_type": ["  Private room  ", "Unseen category", None],
        }
    )


@pytest.fixture
def model_file(tmp_path, fitted_pipeline):
    path = tmp_path / "model.pkl"
    save_pipeline(fitted_pipeline, path)
    return path
