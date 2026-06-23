import numpy as np
import pandas as pd
import pytest

from ordinal_lca import PreparedData, SurveyPreprocessor

LEVELS = ["Strongly disagree", "Disagree", "Neutral", "Agree", "Strongly agree"]


def _levels(*items: str) -> dict[str, list[str]]:
    return {item: LEVELS for item in items}


def test_five_point_item_encoding() -> None:
    data = pd.DataFrame(
        {
            "q1": ["Strongly disagree", "Neutral", "Strongly agree"],
            "q2": ["Agree", "Disagree", "Neutral"],
        }
    )
    preprocessor = SurveyPreprocessor(
        item_columns=["q1", "q2"],
        item_levels=_levels("q1", "q2"),
    )

    prepared = preprocessor.fit_transform(data)

    assert isinstance(prepared, PreparedData)
    np.testing.assert_array_equal(prepared.Y, np.array([[0, 3], [2, 1], [4, 2]]))
    assert prepared.Y.flags.c_contiguous
    assert prepared.X.shape == (3, 0)


def test_reverse_scoring() -> None:
    data = pd.DataFrame(
        {
            "q1": ["Strongly disagree", "Strongly agree"],
            "q2": ["Strongly disagree", "Strongly agree"],
        }
    )
    preprocessor = SurveyPreprocessor(
        item_columns=["q1", "q2"],
        item_levels=_levels("q1", "q2"),
        reverse_scored_items=["q2"],
    )

    prepared = preprocessor.fit_transform(data)

    np.testing.assert_array_equal(prepared.Y, np.array([[0, 4], [4, 0]]))


def test_missing_responses_are_encoded_and_all_missing_rows_flagged() -> None:
    data = pd.DataFrame(
        {
            "q1": ["Neutral", None, np.nan],
            "q2": [np.nan, None, "Agree"],
        },
        index=["a", "b", "c"],
    )
    preprocessor = SurveyPreprocessor(
        item_columns=["q1", "q2"],
        item_levels=_levels("q1", "q2"),
    )

    prepared = preprocessor.fit_transform(data)

    np.testing.assert_array_equal(prepared.Y, np.array([[2, -1], [-1, -1], [-1, 3]]))
    np.testing.assert_array_equal(
        prepared.all_items_missing, np.array([False, True, False])
    )
    assert any("all response items missing" in warning for warning in prepared.warnings)


def test_missing_covariates_are_imputed_and_dense() -> None:
    data = pd.DataFrame(
        {
            "q1": ["Neutral", "Agree", "Disagree"],
            "age": [10.0, np.nan, 30.0],
            "flag": [1.0, np.nan, 0.0],
            "group": ["a", None, "b"],
        }
    )
    preprocessor = SurveyPreprocessor(
        item_columns=["q1"],
        continuous_covariates=["age"],
        categorical_covariates=["group"],
        binary_covariates=["flag"],
        item_levels=_levels("q1"),
        dtype="float32",
    )

    prepared = preprocessor.fit_transform(data)

    assert prepared.X.dtype == np.float32
    assert prepared.X.flags.c_contiguous
    assert np.all(np.isfinite(prepared.X))
    assert prepared.feature_names == ("age", "flag", "group_b")
    assert prepared.covariate_transformer is preprocessor.covariate_transformer_


def test_unknown_categories_at_prediction_time_are_handled() -> None:
    train = pd.DataFrame(
        {
            "q1": ["Neutral", "Agree", "Disagree"],
            "group": ["a", "b", "a"],
        }
    )
    new = pd.DataFrame(
        {
            "q1": ["Agree", "Neutral"],
            "group": ["b", "new-category"],
        },
        index=["known", "unknown"],
    )
    preprocessor = SurveyPreprocessor(
        item_columns=["q1"],
        categorical_covariates=["group"],
        item_levels=_levels("q1"),
    )
    preprocessor.fit(train)

    prepared = preprocessor.transform(new)

    assert prepared.feature_names == ("group_b",)
    np.testing.assert_array_equal(
        prepared.row_ids, np.array(["known", "unknown"], dtype=object)
    )
    np.testing.assert_allclose(prepared.X, np.array([[1.0], [0.0]]))


def test_constant_covariates_are_removed_with_recorded_warning() -> None:
    data = pd.DataFrame(
        {
            "q1": ["Neutral", "Agree", "Disagree"],
            "age": [42.0, 42.0, 42.0],
            "flag": [1.0, 1.0, 1.0],
        }
    )
    preprocessor = SurveyPreprocessor(
        item_columns=["q1"],
        continuous_covariates=["age"],
        binary_covariates=["flag"],
        item_levels=_levels("q1"),
    )

    prepared = preprocessor.fit_transform(data)

    assert prepared.X.shape == (3, 0)
    assert set(prepared.removed_feature_names) == {"age", "flag"}
    assert any("constant" in warning for warning in prepared.warnings)


def test_duplicate_covariates_are_removed_with_recorded_warning() -> None:
    data = pd.DataFrame(
        {
            "q1": ["Neutral", "Agree", "Disagree"],
            "age": [10.0, 20.0, 30.0],
            "age_copy": [10.0, 20.0, 30.0],
        }
    )
    preprocessor = SurveyPreprocessor(
        item_columns=["q1"],
        continuous_covariates=["age", "age_copy"],
        item_levels=_levels("q1"),
    )

    prepared = preprocessor.fit_transform(data)

    assert prepared.feature_names == ("age",)
    assert prepared.removed_feature_names == ("age_copy",)
    assert any("duplicate" in warning for warning in prepared.warnings)


def test_invalid_item_values_are_rejected() -> None:
    data = pd.DataFrame({"q1": ["Neutral", "Not a declared level"]})
    preprocessor = SurveyPreprocessor(
        item_columns=["q1"],
        item_levels=_levels("q1"),
    )

    with pytest.raises(ValueError, match="outside declared levels"):
        preprocessor.fit_transform(data)


def test_dataframe_row_order_preservation() -> None:
    data = pd.DataFrame(
        {
            "q1": ["Agree", "Disagree", "Neutral"],
            "age": [30.0, 20.0, 10.0],
        },
        index=["third", "first", "second"],
    )
    preprocessor = SurveyPreprocessor(
        item_columns=["q1"],
        continuous_covariates=["age"],
        item_levels=_levels("q1"),
    )

    prepared = preprocessor.fit_transform(data)

    np.testing.assert_array_equal(
        prepared.row_ids,
        np.array(["third", "first", "second"], dtype=object),
    )
    np.testing.assert_array_equal(prepared.Y[:, 0], np.array([3, 1, 2]))
