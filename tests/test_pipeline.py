import pickle

import numpy as np
from scipy.sparse import issparse


def test_preprocessing_applies_train_median_and_encodes_categories(
    fitted_pipeline, prediction_rows
):
    preprocessor = fitted_pipeline.named_steps["preprocess"]
    transformed = preprocessor.transform(prediction_rows)
    if issparse(transformed):
        transformed = transformed.toarray()

    np.testing.assert_allclose(transformed[:, 0], [7, 3.5, 3.5])
    np.testing.assert_array_equal(transformed[:, 1:].sum(axis=1), [1, 0, 1])
    assert not np.array_equal(transformed[0, 1:], transformed[2, 1:])


def test_pipeline_returns_one_finite_prediction_per_row(fitted_pipeline, prediction_rows):
    predictions = fitted_pipeline.predict(prediction_rows)

    assert predictions.shape == (len(prediction_rows),)
    assert np.isfinite(predictions).all()


def test_saved_pipeline_preserves_predictions(fitted_pipeline, prediction_rows, model_file):
    with model_file.open("rb") as stream:
        restored = pickle.load(stream)

    np.testing.assert_allclose(
        restored.predict(prediction_rows),
        fitted_pipeline.predict(prediction_rows),
        rtol=0,
        atol=1e-10,
    )
