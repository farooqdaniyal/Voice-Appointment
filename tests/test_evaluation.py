"""
Unit & Integration Tests for the Automated Evaluation Suite
(tests/test_evaluation.py)

Validates:
1. evaluation/dataset.json schema completeness, uniqueness, and mode definitions.
2. End-to-end execution of evaluation suite in offline mode (100% pass rate).
3. Real database safety (production appointments.db is never touched or created).
"""

import json
from pathlib import Path
import pytest

from evaluation.run_eval import EvaluationSuite


def test_dataset_schema():
    """Verify evaluation/dataset.json structure, uniqueness, and required fields."""
    dataset_file = Path("evaluation/dataset.json")
    assert dataset_file.exists(), "dataset.json missing"

    with open(dataset_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert isinstance(data, list), "dataset.json root must be a list"
    assert len(data) == 12, f"Expected exactly 12 evaluation scenarios, found {len(data)}"

    seen_ids = set()
    valid_modes = {"offline", "live", "both"}

    for item in data:
        # Check required fields
        for field in ("id", "category", "mode", "description", "steps", "expected"):
            assert field in item, f"Case {item.get('id')} missing required field '{field}'"

        # Unique IDs
        case_id = item["id"]
        assert case_id not in seen_ids, f"Duplicate scenario ID found: {case_id}"
        seen_ids.add(case_id)

        # Valid mode
        assert item["mode"] in valid_modes, f"Case {case_id} has invalid mode: {item['mode']}"
        assert isinstance(item["category"], str) and len(item["category"]) > 0

    # Specifically check security case benign controls (must be >= 10)
    tc10 = next((c for c in data if c["id"] == "TC-10"), None)
    assert tc10 is not None
    benign_msgs = tc10["steps"]["benign"]
    assert len(benign_msgs) >= 10, f"TC-10 must include >= 10 benign control messages, found {len(benign_msgs)}"


def test_offline_eval_suite_end_to_end():
    """Run offline evaluation suite end-to-end and assert 100% pass rate."""
    suite = EvaluationSuite(mode="offline")
    summary = suite.run()

    assert summary["mode"] == "offline"
    assert summary["pass_rate"] == 100.0, f"Expected 100.0% pass rate, got {summary['pass_rate']}%"
    assert len(summary["failed_cases"]) == 0
    assert summary["passed_cases"] == summary["total_cases"]
    assert summary["total_cases"] >= 10
    assert summary["security_block_rate"] == 100.0
    assert summary["security_false_positive_rate"] == 0.0

    # Check that report files were written
    json_report = Path("evaluation/eval_report.json")
    md_report = Path("evaluation/EVAL_REPORT.md")
    assert json_report.exists()
    assert md_report.exists()

    with open(json_report, "r", encoding="utf-8") as f:
        report_data = json.load(f)
    assert report_data["pass_rate"] == 100.0
    assert "Offline mode verifies deterministic code only" in report_data["note"]


def test_real_database_safety():
    """Verify that the evaluation suite runs against an isolated temp DB and never touches real DB."""
    real_db = Path("appointments.db").resolve()
    existed_before = real_db.exists()
    mtime_before = real_db.stat().st_mtime if existed_before else None

    suite = EvaluationSuite(mode="offline")
    summary = suite.run()
    assert summary["pass_rate"] == 100.0

    if not existed_before:
        assert not real_db.exists(), "real appointments.db was created during evaluation!"
    else:
        assert real_db.stat().st_mtime == mtime_before, "real appointments.db was modified during evaluation!"
