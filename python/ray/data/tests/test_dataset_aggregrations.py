import math
import random
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import ray
from ray.data.tests.conftest import *  # noqa
from ray.data.tests.conftest import (
    CoreExecutionMetrics,
    assert_core_execution_metrics_equals,
)
from ray.tests.conftest import *  # noqa


def test_count(ray_start_regular):
    ds = ray.data.range(100, override_num_blocks=10)
    # We do not kick off the read task by default.
    assert ds.count() == 100
    # Getting number of rows should not trigger execution of any read tasks
    # for ray.data.range(), as the number of rows is known beforehand.

    assert_core_execution_metrics_equals(CoreExecutionMetrics(task_count={}))


def test_count_edge_case(ray_start_regular):
    # Test this edge case: https://github.com/ray-project/ray/issues/44509.
    ds = ray.data.range(10)
    ds.count()

    actual_count = ds.filter(fn=lambda row: row["id"] % 2 == 0).count()

    assert actual_count == 5


def test_count_after_caching_after_execution(ray_start_regular):
    SCALE_FACTOR = 5
    FILE_ROW_COUNT = 150
    DS_ROW_COUNT = FILE_ROW_COUNT * SCALE_FACTOR
    paths = ["example://iris.csv"] * SCALE_FACTOR
    ds = ray.data.read_csv(paths)
    # Row count should be unknown before execution.
    assert "shape: (?," in str(ds)
    # After iterating over bundles and completing execution, row count should be known.
    list(ds.iter_internal_ref_bundles())
    assert ds.count() == DS_ROW_COUNT
    assert ds._cache._num_rows == DS_ROW_COUNT


@pytest.mark.parametrize("num_parts", [1, 30])
@pytest.mark.parametrize("ds_format", ["arrow", "pandas"])
def test_global_tabular_min(ray_start_regular_shared_2_cpus, ds_format, num_parts):
    seed = int(time.time())
    print(f"Seeding RNG for test_global_arrow_min with: {seed}")
    random.seed(seed)
    xs = list(range(100))
    random.shuffle(xs)

    def _to_pandas(ds):
        return ds.map_batches(lambda x: x, batch_size=None, batch_format="pandas")

    # Test built-in global min aggregation
    ds = ray.data.from_items([{"A": x} for x in xs]).repartition(num_parts)
    if ds_format == "pandas":
        ds = _to_pandas(ds)
    assert ds.min("A") == 0

    # Test empty dataset
    # Note: we explicitly set parallelism here to ensure there are no empty
    # input blocks.
    ds = ray.data.range(10, override_num_blocks=10)
    if ds_format == "pandas":
        ds = _to_pandas(ds)
    assert ds.filter(lambda r: r["id"] > 10).min("id") is None

    # Test built-in global min aggregation with nans
    nan_ds = ray.data.from_items([{"A": x} for x in xs] + [{"A": None}]).repartition(
        num_parts
    )
    if ds_format == "pandas":
        nan_ds = _to_pandas(nan_ds)
    assert nan_ds.min("A") == 0
    # Test ignore_nulls=False
    assert pd.isnull(nan_ds.min("A", ignore_nulls=False))
    # Test all nans
    nan_ds = ray.data.from_items([{"A": None}] * len(xs)).repartition(num_parts)
    if ds_format == "pandas":
        nan_ds = _to_pandas(nan_ds)
    assert pd.isnull(nan_ds.min("A"))
    assert pd.isnull(nan_ds.min("A", ignore_nulls=False))


@pytest.mark.parametrize("num_parts", [1, 30])
@pytest.mark.parametrize("ds_format", ["arrow", "pandas"])
def test_global_tabular_max(ray_start_regular_shared_2_cpus, ds_format, num_parts):
    seed = int(time.time())
    print(f"Seeding RNG for test_global_arrow_max with: {seed}")
    random.seed(seed)
    xs = list(range(100))
    random.shuffle(xs)

    def _to_pandas(ds):
        return ds.map_batches(lambda x: x, batch_size=None, batch_format="pandas")

    # Test built-in global max aggregation
    ds = ray.data.from_items([{"A": x} for x in xs]).repartition(num_parts)
    if ds_format == "pandas":
        ds = _to_pandas(ds)
    assert ds.max("A") == 99

    # Test empty dataset
    # Note: we explicitly set parallelism here to ensure there are no empty
    # input blocks.
    ds = ray.data.range(10, override_num_blocks=10)
    if ds_format == "pandas":
        ds = _to_pandas(ds)
    assert ds.filter(lambda r: r["id"] > 10).max("id") is None

    # Test built-in global max aggregation with nans
    nan_ds = ray.data.from_items([{"A": x} for x in xs] + [{"A": None}]).repartition(
        num_parts
    )
    if ds_format == "pandas":
        nan_ds = _to_pandas(nan_ds)
    assert nan_ds.max("A") == 99
    # Test ignore_nulls=False
    assert pd.isnull(nan_ds.max("A", ignore_nulls=False))
    # Test all nans
    nan_ds = ray.data.from_items([{"A": None}] * len(xs)).repartition(num_parts)
    if ds_format == "pandas":
        nan_ds = _to_pandas(nan_ds)
    assert pd.isnull(nan_ds.max("A"))
    assert pd.isnull(nan_ds.max("A", ignore_nulls=False))


@pytest.mark.parametrize("num_parts", [1, 30])
@pytest.mark.parametrize("ds_format", ["arrow", "pandas"])
def test_global_tabular_mean(ray_start_regular_shared_2_cpus, ds_format, num_parts):
    seed = int(time.time())
    print(f"Seeding RNG for test_global_arrow_mean with: {seed}")
    random.seed(seed)
    xs = list(range(100))
    random.shuffle(xs)

    def _to_pandas(ds):
        return ds.map_batches(lambda x: x, batch_size=None, batch_format="pandas")

    # Test built-in global mean aggregation
    ds = ray.data.from_items([{"A": x} for x in xs]).repartition(num_parts)
    if ds_format == "pandas":
        ds = _to_pandas(ds)
    assert ds.mean("A") == 49.5

    # Test empty dataset
    # Note: we explicitly set parallelism here to ensure there are no empty
    # input blocks.
    ds = ray.data.range(10, override_num_blocks=10)
    if ds_format == "pandas":
        ds = _to_pandas(ds)
    assert ds.filter(lambda r: r["id"] > 10).mean("id") is None

    # Test built-in global mean aggregation with nans
    nan_ds = ray.data.from_items([{"A": x} for x in xs] + [{"A": None}]).repartition(
        num_parts
    )
    if ds_format == "pandas":
        nan_ds = _to_pandas(nan_ds)
    assert nan_ds.mean("A") == 49.5
    # Test ignore_nulls=False
    assert pd.isnull(nan_ds.mean("A", ignore_nulls=False))
    # Test all nans
    nan_ds = ray.data.from_items([{"A": None}] * len(xs)).repartition(num_parts)
    if ds_format == "pandas":
        nan_ds = _to_pandas(nan_ds)
    assert pd.isnull(nan_ds.mean("A"))
    assert pd.isnull(nan_ds.mean("A", ignore_nulls=False))


@pytest.mark.parametrize("num_parts", [1, 30])
@pytest.mark.parametrize("ds_format", ["arrow", "pandas"])
def test_global_tabular_std(ray_start_regular_shared_2_cpus, ds_format, num_parts):
    # NOTE: Do not change the seed
    seed = 1740035705

    random.seed(seed)
    xs = list(range(100))
    random.shuffle(xs)

    def _to_arrow(ds):
        return ds.map_batches(lambda x: x, batch_size=None, batch_format="pyarrow")

    def _to_pandas(ds):
        return ds.map_batches(lambda x: x, batch_size=None, batch_format="pandas")

    # Test built-in global max aggregation
    df = pd.DataFrame({"A": xs})
    ds = ray.data.from_pandas(df).repartition(num_parts)
    if ds_format == "arrow":
        ds = _to_arrow(ds)
    assert math.isclose(ds.std("A"), df["A"].std())
    assert math.isclose(ds.std("A", ddof=0), df["A"].std(ddof=0))

    # Test empty dataset
    ds = ray.data.from_pandas(pd.DataFrame({"A": []}))
    if ds_format == "arrow":
        ds = _to_arrow(ds)
    assert pd.isnull(ds.std("A"))
    # Test edge cases
    ds = ray.data.from_pandas(pd.DataFrame({"A": [3]}))
    if ds_format == "arrow":
        ds = _to_arrow(ds)
    assert np.isnan(ds.std("A"))

    # Test built-in global std aggregation with nans
    nan_df = pd.DataFrame({"A": xs + [None]})
    nan_ds = ray.data.from_pandas(nan_df).repartition(num_parts)
    if ds_format == "arrow":
        nan_ds = _to_arrow(nan_ds)
    assert math.isclose(nan_ds.std("A"), nan_df["A"].std())
    # Test ignore_nulls=False
    assert pd.isnull(nan_ds.std("A", ignore_nulls=False))
    # Test all nans
    nan_ds = ray.data.from_items([{"A": None}] * len(xs)).repartition(num_parts)
    if ds_format == "pandas":
        nan_ds = _to_pandas(nan_ds)
    assert pd.isnull(nan_ds.std("A"))
    assert pd.isnull(nan_ds.std("A", ignore_nulls=False))


@pytest.mark.parametrize("dtype", [pa.int64(), pa.uint64()])
@pytest.mark.parametrize("num_blocks", [1, 2])
def test_std_large_integers(ray_start_regular_shared_2_cpus, dtype, num_blocks):
    # Integers beyond 2**53 cannot be cast to float64 with a checked cast.
    values = [2**53 + 2, 2**53 + 6]
    table = pa.table({"k": [0, 0], "A": pa.array(values, type=dtype)})
    ds = ray.data.from_arrow(table).repartition(num_blocks)
    expected = np.std(values, ddof=1)

    assert ds.std("A") == expected
    assert ds.groupby("k").std("A").take_all() == [{"k": 0, "std(A)": expected}]


def test_std_integer_sum_overflow(
    ray_start_regular_shared_2_cpus, configure_shuffle_method
):
    # Nanosecond timestamps: the int64 sum of six of them passes 2**63. Blocks
    # of different sizes keep the error in the block means from cancelling out.
    values = [1_700_000_000_000_000_000 + i * 10**9 for i in range(8)]
    ds = ray.data.from_arrow(
        [
            pa.table({"k": [0] * 6, "A": values[:6]}),
            pa.table({"k": [0] * 2, "A": values[6:]}),
        ]
    )
    expected = np.std(values, ddof=1)

    assert ds.std("A") == pytest.approx(expected)
    assert ds.groupby("k").std("A").take_all() == [
        {"k": 0, "std(A)": pytest.approx(expected)}
    ]


def test_global_aggregation_over_empty_dataset(ray_start_regular_shared_2_cpus):
    """A global aggregation over zero rows still has exactly one group.

    Unlike a keyed aggregation, which has no groups to report, a global one must
    emit its identity row -- ``count()`` of an empty dataset is 0, not "no answer".
    """
    from ray.data.aggregate import Count, Sum

    empty = ray.data.range(10).filter(lambda row: False)

    assert empty.aggregate(Count()) == {"count()": 0}
    assert empty.aggregate(Count(), Sum("id")) == {"count()": 0, "sum(id)": None}

    # A keyed aggregation over the same dataset has no groups, so it emits nothing.
    assert empty.groupby("id").count().take_all() == []


@pytest.mark.parametrize(
    "names,expected",
    [
        (["sum(a)", "min(a)", "max(b)"], ["sum(a)", "min(a)", "max(b)"]),
        (["a", "a", "a"], ["a", "a_2", "a_3"]),
        (["a", "b", "a", "b", "a"], ["a", "b", "a_2", "b_2", "a_3"]),
        # A suffixed name must not collide with one that is explicitly called that.
        (["a", "a_2", "a"], ["a", "a_2", "a_3"]),
    ],
)
def test_resolve_aggregated_column_names(names, expected):
    """Colliding aggregation names must each resolve to a distinct column."""
    from ray.data._internal.table_block import _resolve_aggregated_column_names

    resolved = _resolve_aggregated_column_names(names)

    assert resolved == expected
    assert len(set(resolved)) == len(resolved)


def test_repeated_aggregations_keep_every_result(ray_start_regular_shared_2_cpus):
    """Repeating an aggregation must not drop results to a name collision."""
    from ray.data.aggregate import Sum

    ds = ray.data.range(4)

    assert ds.aggregate(Sum("id"), Sum("id"), Sum("id")) == {
        "sum(id)": 6,
        "sum(id)_2": 6,
        "sum(id)_3": 6,
    }


def _dataset_with_one_nan(ds_format, num_blocks):
    """1000 float values with a single NaN, matching issue #69386."""
    values = np.arange(1000, dtype=float)
    values[5] = np.nan
    if ds_format == "pandas":
        return ray.data.from_pandas(pd.DataFrame({"x": values})).repartition(num_blocks)

    def add_nan(batch):
        x = batch["id"].astype(float)
        x[batch["id"] == 5] = np.nan
        return {"x": x}

    return ray.data.range(1000, override_num_blocks=num_blocks).map_batches(add_nan)


def _finite_values_with_one_nan():
    values = np.arange(1000, dtype=float)
    values[5] = np.nan
    return values[~np.isnan(values)]


@pytest.mark.parametrize("num_blocks", [1, 8])
@pytest.mark.parametrize("ds_format", ["arrow", "pandas"])
def test_global_sum_mean_std_skip_nan_in_block(
    ray_start_regular_shared_2_cpus, ds_format, num_blocks
):
    """A NaN is skipped like a null; the rest of the block still counts."""
    ds = _dataset_with_one_nan(ds_format, num_blocks)
    finite = _finite_values_with_one_nan()

    assert ds.sum("x") == finite.sum()
    assert ds.mean("x") == pytest.approx(finite.mean())
    assert ds.std("x") == pytest.approx(finite.std(ddof=1))


@pytest.mark.parametrize("ds_format", ["arrow", "pandas"])
def test_global_sum_mean_std_all_nan_returns_none(
    ray_start_regular_shared_2_cpus, ds_format
):
    if ds_format == "pandas":
        ds = ray.data.from_pandas(pd.DataFrame({"x": [np.nan, np.nan, np.nan]}))
    else:
        ds = ray.data.from_arrow(pa.table({"x": [np.nan, np.nan, np.nan]}))

    assert ds.sum("x") is None
    assert pd.isnull(ds.mean("x"))
    assert pd.isnull(ds.std("x"))


@pytest.mark.parametrize("ds_format", ["arrow", "pandas"])
def test_global_sum_mean_std_nan_ignore_nulls_false(
    ray_start_regular_shared_2_cpus, ds_format
):
    """ignore_nulls=False keeps NaN/null propagation: pandas yields null, Arrow NaN."""
    ds = _dataset_with_one_nan(ds_format, num_blocks=8)

    if ds_format == "pandas":
        assert ds.sum("x", ignore_nulls=False) is None
        assert ds.mean("x", ignore_nulls=False) is None
        assert ds.std("x", ignore_nulls=False) is None
    else:
        assert np.isnan(ds.sum("x", ignore_nulls=False))
        assert np.isnan(ds.mean("x", ignore_nulls=False))
        assert np.isnan(ds.std("x", ignore_nulls=False))


def test_grouped_sum_mean_std_nan_still_propagates(ray_start_regular_shared_2_cpus):
    """Grouped Arrow aggregations keep treating NaN as a value (#68471)."""

    def add_group_and_nan(batch):
        return {
            "k": (batch["id"] % 2).astype(int),
            "x": np.where(batch["id"] == 5, np.nan, batch["id"].astype(float)),
        }

    ds = ray.data.range(1000, override_num_blocks=8).map_batches(add_group_and_nan)
    even = np.arange(0, 1000, 2, dtype=float)

    sum_rows = {row["k"]: row["sum(x)"] for row in ds.groupby("k").sum("x").take_all()}
    mean_rows = {
        row["k"]: row["mean(x)"] for row in ds.groupby("k").mean("x").take_all()
    }
    std_rows = {row["k"]: row["std(x)"] for row in ds.groupby("k").std("x").take_all()}

    assert np.isnan(sum_rows[1])
    assert np.isnan(mean_rows[1])
    assert np.isnan(std_rows[1])
    assert sum_rows[0] == even.sum()
    assert mean_rows[0] == pytest.approx(even.mean())
    assert std_rows[0] == pytest.approx(even.std(ddof=1))


def test_standard_scaler_skips_nan_in_arrow_block(ray_start_regular_shared_2_cpus):
    from ray.data.preprocessors import StandardScaler

    ds = _dataset_with_one_nan("arrow", num_blocks=8)
    finite = _finite_values_with_one_nan()
    scaler = StandardScaler(columns=["x"]).fit(ds)

    assert scaler.stats_["mean(x)"] == pytest.approx(finite.mean())
    assert scaler.stats_["std(x)"] == pytest.approx(finite.std(ddof=0))


if __name__ == "__main__":
    sys.exit(pytest.main(["-v", __file__]))
