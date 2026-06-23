"""Input validation and preprocessing utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Collection, Mapping, Sequence
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from ordinal_lca.types import FitConfig, IntArray, ModelDimensions


def _as_float_array(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)


@dataclass(frozen=True)
class PreparedData:
    """Prepared survey responses and covariates."""

    Y: IntArray
    X: np.ndarray
    row_ids: np.ndarray
    item_names: tuple[str, ...]
    feature_names: tuple[str, ...]
    covariate_transformer: ColumnTransformer | None
    all_items_missing: np.ndarray
    warnings: tuple[str, ...]
    removed_feature_names: tuple[str, ...]


class SurveyPreprocessor:
    """Prepare ordinal survey items and mixed covariates from a DataFrame."""

    def __init__(
        self,
        item_columns: Sequence[str],
        continuous_covariates: Sequence[str] | None = None,
        categorical_covariates: Sequence[str] | None = None,
        binary_covariates: Sequence[str] | None = None,
        item_levels: Mapping[str, Sequence[Any]] | None = None,
        reverse_scored_items: Collection[str] | None = None,
        *,
        dtype: str | np.dtype[Any] = "float64",
        drop_all_missing_items: bool = False,
    ) -> None:
        if item_levels is None:
            msg = "item_levels must be provided for every item"
            raise ValueError(msg)

        self.item_columns = tuple(item_columns)
        self.continuous_covariates = tuple(continuous_covariates or ())
        self.categorical_covariates = tuple(categorical_covariates or ())
        self.binary_covariates = tuple(binary_covariates or ())
        self.item_levels = {item: tuple(levels) for item, levels in item_levels.items()}
        self.reverse_scored_items = frozenset(reverse_scored_items or ())
        self.dtype = np.dtype(dtype)
        self.drop_all_missing_items = drop_all_missing_items

        self._validate_configuration()
        self.n_categories_ = len(self.item_levels[self.item_columns[0]])
        self.covariate_transformer_: ColumnTransformer | None = None
        self.feature_names_: tuple[str, ...] = ()
        self.raw_feature_names_: tuple[str, ...] = ()
        self.kept_feature_mask_: np.ndarray | None = None
        self.removed_feature_names_: tuple[str, ...] = ()
        self.warnings_: tuple[str, ...] = ()
        self.is_fitted_ = False

    def fit(self, data: pd.DataFrame) -> "SurveyPreprocessor":
        """Fit the covariate transformer and transformed-column pruning mask."""

        frame = self._require_dataframe(data)
        self._check_required_columns(frame)
        self._encode_items(frame)
        transformer = self._build_covariate_transformer()
        warnings: list[str] = []

        if transformer is None:
            raw_X = np.empty((len(frame), 0), dtype=self.dtype)
            raw_feature_names: tuple[str, ...] = ()
        else:
            raw_X = transformer.fit_transform(self._covariate_frame(frame))
            raw_X = self._as_dense_float_matrix(raw_X)
            raw_feature_names = tuple(transformer.get_feature_names_out())

        kept_mask, removed_names, pruning_warnings = self._feature_pruning_mask(
            raw_X,
            raw_feature_names,
        )
        warnings.extend(pruning_warnings)

        self.covariate_transformer_ = transformer
        self.raw_feature_names_ = raw_feature_names
        self.kept_feature_mask_ = kept_mask
        self.removed_feature_names_ = tuple(removed_names)
        self.feature_names_ = tuple(
            name for name, keep in zip(raw_feature_names, kept_mask) if keep
        )
        self.warnings_ = tuple(warnings)
        self.is_fitted_ = True
        return self

    def transform(self, data: pd.DataFrame) -> PreparedData:
        """Transform a DataFrame into model-ready arrays."""

        if not self.is_fitted_:
            msg = "SurveyPreprocessor must be fitted before transform"
            raise ValueError(msg)

        frame = self._require_dataframe(data)
        self._check_required_columns(frame)
        Y = self._encode_items(frame)
        raw_X = self._transform_covariates(frame)
        kept_mask = self._require_kept_feature_mask()
        X = np.ascontiguousarray(raw_X[:, kept_mask], dtype=self.dtype)
        all_items_missing = np.all(Y == -1, axis=1)
        row_ids = frame.index.to_numpy(copy=True)
        warnings = list(self.warnings_)

        if np.any(all_items_missing):
            count = int(np.sum(all_items_missing))
            warnings.append(
                f"{count} respondent(s) have all response items missing and "
                "provide no measurement likelihood."
            )

        if self.drop_all_missing_items and np.any(all_items_missing):
            keep_rows = ~all_items_missing
            Y = Y[keep_rows]
            X = X[keep_rows]
            row_ids = row_ids[keep_rows]
            all_items_missing = all_items_missing[keep_rows]

        return PreparedData(
            Y=np.ascontiguousarray(Y, dtype=np.int64),
            X=np.ascontiguousarray(X, dtype=self.dtype),
            row_ids=row_ids,
            item_names=self.item_columns,
            feature_names=self.feature_names_,
            covariate_transformer=self.covariate_transformer_,
            all_items_missing=np.ascontiguousarray(all_items_missing, dtype=bool),
            warnings=tuple(warnings),
            removed_feature_names=self.removed_feature_names_,
        )

    def fit_transform(self, data: pd.DataFrame) -> PreparedData:
        """Fit preprocessing on ``data`` and return prepared arrays."""

        return self.fit(data).transform(data)

    def _validate_configuration(self) -> None:
        if not self.item_columns:
            msg = "At least one item column is required"
            raise ValueError(msg)
        if self.dtype not in (np.dtype("float32"), np.dtype("float64")):
            msg = "dtype must be either float32 or float64"
            raise ValueError(msg)

        grouped_columns = (
            self.item_columns
            + self.continuous_covariates
            + self.categorical_covariates
            + self.binary_covariates
        )
        if len(set(grouped_columns)) != len(grouped_columns):
            msg = "Column names must not be duplicated across item or covariate roles"
            raise ValueError(msg)

        missing_levels = set(self.item_columns) - set(self.item_levels)
        if missing_levels:
            msg = f"Missing declared item levels for: {sorted(missing_levels)}"
            raise ValueError(msg)

        unknown_reverse_items = self.reverse_scored_items - set(self.item_columns)
        if unknown_reverse_items:
            msg = (
                "Reverse-scored items are not item columns: "
                f"{sorted(unknown_reverse_items)}"
            )
            raise ValueError(msg)

        category_counts = {len(self.item_levels[item]) for item in self.item_columns}
        if len(category_counts) != 1:
            msg = "All items must use the same number of response categories"
            raise ValueError(msg)
        n_categories = next(iter(category_counts))
        if n_categories < 2:
            msg = "Each item must declare at least two ordered levels"
            raise ValueError(msg)

        for item, levels in self.item_levels.items():
            if len(set(levels)) != len(levels):
                msg = f"Item levels for {item!r} contain duplicates"
                raise ValueError(msg)

    @staticmethod
    def _require_dataframe(data: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(data, pd.DataFrame):
            msg = "SurveyPreprocessor expects a pandas DataFrame"
            raise TypeError(msg)
        return data

    def _check_required_columns(self, data: pd.DataFrame) -> None:
        required = (
            set(self.item_columns)
            | set(self.continuous_covariates)
            | set(self.categorical_covariates)
            | set(self.binary_covariates)
        )
        missing = required - set(data.columns)
        if missing:
            msg = f"DataFrame is missing required columns: {sorted(missing)}"
            raise ValueError(msg)

    def _encode_items(self, data: pd.DataFrame) -> IntArray:
        encoded = np.empty((len(data), len(self.item_columns)), dtype=np.int64)

        for item_idx, item in enumerate(self.item_columns):
            levels = self.item_levels[item]
            level_to_code = {level: code for code, level in enumerate(levels)}
            series = data[item]
            missing = series.isna().to_numpy()
            mapped = series.map(level_to_code)
            invalid = (~missing) & mapped.isna().to_numpy()
            if np.any(invalid):
                bad_values = pd.unique(series.loc[invalid])
                msg = (
                    f"Item {item!r} contains values outside declared levels: "
                    f"{list(bad_values)!r}"
                )
                raise ValueError(msg)

            codes = mapped.fillna(-1).to_numpy(dtype=np.int64)
            if item in self.reverse_scored_items:
                observed = codes >= 0
                codes[observed] = self.n_categories_ - 1 - codes[observed]
            encoded[:, item_idx] = codes

        return np.ascontiguousarray(encoded, dtype=np.int64)

    def _build_covariate_transformer(self) -> ColumnTransformer | None:
        transformers = []
        if self.continuous_covariates:
            transformers.append(
                (
                    "continuous",
                    Pipeline(
                        [
                            (
                                "imputer",
                                SimpleImputer(
                                    strategy="median",
                                    keep_empty_features=True,
                                ),
                            ),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    list(self.continuous_covariates),
                )
            )
        if self.binary_covariates:
            transformers.append(
                (
                    "binary",
                    Pipeline(
                        [
                            (
                                "imputer",
                                SimpleImputer(
                                    strategy="most_frequent",
                                    keep_empty_features=True,
                                ),
                            ),
                            (
                                "to_float",
                                FunctionTransformer(
                                    _as_float_array,
                                    feature_names_out="one-to-one",
                                ),
                            ),
                        ]
                    ),
                    list(self.binary_covariates),
                )
            )
        if self.categorical_covariates:
            transformers.append(
                (
                    "categorical",
                    Pipeline(
                        [
                            (
                                "imputer",
                                SimpleImputer(
                                    strategy="most_frequent",
                                    keep_empty_features=True,
                                ),
                            ),
                            (
                                "onehot",
                                OneHotEncoder(
                                    drop="first",
                                    handle_unknown="ignore",
                                    sparse_output=False,
                                    dtype=self.dtype,
                                ),
                            ),
                        ]
                    ),
                    list(self.categorical_covariates),
                )
            )

        if not transformers:
            return None

        return ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            sparse_threshold=0.0,
            verbose_feature_names_out=False,
        )

    def _covariate_frame(self, data: pd.DataFrame) -> pd.DataFrame:
        columns = (
            self.continuous_covariates
            + self.binary_covariates
            + self.categorical_covariates
        )
        return data.loc[:, columns].where(pd.notna(data.loc[:, columns]), np.nan)

    def _transform_covariates(self, data: pd.DataFrame) -> np.ndarray:
        if self.covariate_transformer_ is None:
            return np.empty((len(data), 0), dtype=self.dtype)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Found unknown categories.*encoded as all zeros",
                category=UserWarning,
            )
            raw_X = self.covariate_transformer_.transform(self._covariate_frame(data))
        return self._as_dense_float_matrix(raw_X)

    def _as_dense_float_matrix(self, values: Any) -> np.ndarray:
        if hasattr(values, "toarray"):
            values = values.toarray()
        matrix = np.asarray(values, dtype=self.dtype)
        if matrix.ndim != 2:
            msg = "Covariate transformer must produce a two-dimensional matrix"
            raise ValueError(msg)
        if not np.all(np.isfinite(matrix)):
            msg = "Transformed covariates must be finite"
            raise ValueError(msg)
        return np.ascontiguousarray(matrix, dtype=self.dtype)

    def _feature_pruning_mask(
        self,
        X: np.ndarray,
        feature_names: tuple[str, ...],
    ) -> tuple[np.ndarray, tuple[str, ...], tuple[str, ...]]:
        if X.shape[1] == 0:
            return np.zeros(0, dtype=bool), (), ()

        keep = np.ones(X.shape[1], dtype=bool)
        removed: list[str] = []
        warnings: list[str] = []

        constant = np.all(X == X[0:1, :], axis=0)
        if np.any(constant):
            constant_names = tuple(
                name
                for name, is_constant in zip(feature_names, constant)
                if is_constant
            )
            keep[constant] = False
            removed.extend(constant_names)
            warnings.append(
                "Removed constant transformed covariate columns: "
                + ", ".join(constant_names)
            )

        seen: dict[tuple[Any, ...], str] = {}
        duplicate_names: list[str] = []
        for col_idx, name in enumerate(feature_names):
            if not keep[col_idx]:
                continue
            key = tuple(X[:, col_idx].tolist())
            if key in seen:
                keep[col_idx] = False
                duplicate_names.append(name)
                removed.append(name)
            else:
                seen[key] = name

        if duplicate_names:
            warnings.append(
                "Removed exact duplicate transformed covariate columns: "
                + ", ".join(duplicate_names)
            )

        return keep, tuple(removed), tuple(warnings)

    def _require_kept_feature_mask(self) -> np.ndarray:
        if self.kept_feature_mask_ is None:
            msg = "SurveyPreprocessor must be fitted before transform"
            raise ValueError(msg)
        return self.kept_feature_mask_


def as_2d_response_array(Y: Any, n_categories: int) -> IntArray:
    """Return ``Y`` as a validated two-dimensional integer response array."""

    array = np.asarray(Y)
    if array.ndim != 2:
        msg = "Y must be a two-dimensional array with shape (N, J)"
        raise ValueError(msg)
    if not np.issubdtype(array.dtype, np.integer):
        if not np.all(np.isfinite(array)):
            msg = "Y must contain only finite values"
            raise ValueError(msg)
        if not np.all(array == np.floor(array)):
            msg = "Y must contain integer-coded responses"
            raise ValueError(msg)
    response = array.astype(np.int64, copy=False)
    invalid = (response < -1) | (response >= n_categories)
    if np.any(invalid):
        msg = "Y values must be -1 for missing or 0,...,n_categories-1"
        raise ValueError(msg)
    return response


def as_2d_covariate_array(
    X: Any | None,
    n_samples: int,
    dtype: np.dtype[Any],
) -> np.ndarray:
    """Return ``X`` as a validated dense numeric covariate matrix."""

    if X is None:
        return np.empty((n_samples, 0), dtype=dtype)

    if isinstance(X, (pd.DataFrame, pd.Series)):
        array = X.to_numpy()
    else:
        array = np.asarray(X)

    if array.ndim != 2:
        msg = "X must be a two-dimensional array with shape (N, P)"
        raise ValueError(msg)
    if array.shape[0] != n_samples:
        msg = "X and Y must have the same number of rows"
        raise ValueError(msg)
    if not np.issubdtype(array.dtype, np.number):
        msg = "X must be numeric"
        raise ValueError(msg)

    covariates = array.astype(dtype, copy=False)
    if not np.all(np.isfinite(covariates)):
        msg = "X must contain only finite values"
        raise ValueError(msg)
    if covariates.ndim != 2:
        msg = "X must be dense and two-dimensional"
        raise ValueError(msg)
    if covariates.shape[1] and np.any(np.all(np.isclose(covariates, 1.0), axis=0)):
        msg = "X must not contain an intercept column"
        raise ValueError(msg)
    return covariates


def add_intercept(X: np.ndarray) -> np.ndarray:
    """Prepend an intercept column to a covariate matrix."""

    intercept = np.ones((X.shape[0], 1), dtype=X.dtype)
    return np.concatenate((intercept, X), axis=1)


def validate_data(
    Y: Any,
    X: Any | None,
    config: FitConfig,
) -> tuple[IntArray, np.ndarray, ModelDimensions]:
    """Validate observed arrays and return normalized arrays plus dimensions."""

    response = as_2d_response_array(Y, config.n_categories)
    covariates = as_2d_covariate_array(X, response.shape[0], config.dtype)
    dimensions = ModelDimensions(
        n_samples=response.shape[0],
        n_items=response.shape[1],
        n_covariates=covariates.shape[1],
        n_classes=config.n_classes,
        n_categories=config.n_categories,
    )
    return response, covariates, dimensions
