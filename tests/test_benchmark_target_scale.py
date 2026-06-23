import importlib.util
from pathlib import Path
import sys


def _load_benchmark_module():
    path = (
        Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark_target_scale.py"
    )
    spec = importlib.util.spec_from_file_location("benchmark_target_scale", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_benchmark_performance_audit_passes() -> None:
    benchmark = _load_benchmark_module()

    audit = benchmark.audit_core_performance_constraints()

    assert audit
    assert {item["status"] for item in audit} == {"pass"}


def test_benchmark_smoke_writes_json_and_markdown(tmp_path) -> None:
    benchmark = _load_benchmark_module()

    rc = benchmark.main(
        [
            "--smoke",
            "--devices",
            "cpu",
            "--output-dir",
            str(tmp_path),
            "--json-name",
            "smoke.json",
            "--markdown-name",
            "smoke.md",
        ]
    )

    assert rc == 0
    json_path = tmp_path / "smoke.json"
    markdown_path = tmp_path / "smoke.md"
    assert json_path.exists()
    assert markdown_path.exists()
    results = benchmark.json.loads(json_path.read_text(encoding="utf-8"))
    scenario = results["benchmarks"][0]
    assert scenario["shapes"]["Y"] == [24, 3]
    assert scenario["shapes"]["X"] == [24, 4]
    assert scenario["shapes"]["largest_core_temporary"]["response_accumulator"] == [
        24,
        2,
    ]
    assert scenario["shapes"]["largest_core_temporary"]["item_probabilities"] == [
        2,
        3,
        4,
    ]
    assert scenario["outputs"]["posterior_prediction_shape"] == [24, 2]
    assert scenario["outputs"]["posterior_row_sum_max_abs_error"] < 1e-6
    assert results["dtype_comparison"]["float32_nonfinite"] is False
    assert results["dtype_comparison"]["float64_nonfinite"] is False
    assert "Chunked Objective" in markdown_path.read_text(encoding="utf-8")
