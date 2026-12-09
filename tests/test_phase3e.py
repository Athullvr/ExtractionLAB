"""Unit tests for Phase 3E heterogeneous workload construction and interleaving."""

from benchmarks.run_sglang_heterogeneous import (
    build_heterogeneous_workloads,
    classify_bucket,
    interleave_mixed,
)


def test_classify_bucket() -> None:
    assert classify_bucket(1000) == "short"
    assert classify_bucket(1500) == "medium"
    assert classify_bucket(2100) == "medium"
    assert classify_bucket(2500) == "long"
    assert classify_bucket(4500) is None


def test_interleave_mixed_deterministic() -> None:
    s = [{"record_id": f"s{i}", "bucket": "short"} for i in range(10)]
    m = [{"record_id": f"m{i}", "bucket": "medium"} for i in range(10)]
    l = [{"record_id": f"l{i}", "bucket": "long"} for i in range(10)]
    mixed = interleave_mixed(s, m, l, total=9)
    assert [x["record_id"] for x in mixed] == [
        "s0", "m0", "l0", "s1", "m1", "l1", "s2", "m2", "l2"
    ]


def test_build_heterogeneous_workloads() -> None:
    recs = (
        [{"record_id": f"s{i}", "in_tok": 1000, "msgs": []} for i in range(5)]
        + [{"record_id": f"m{i}", "in_tok": 1800, "msgs": []} for i in range(5)]
        + [{"record_id": f"l{i}", "in_tok": 2500, "msgs": []} for i in range(5)]
    )
    w = build_heterogeneous_workloads(recs, per_bucket=3)
    assert len(w["short"]) == 3
    assert len(w["medium"]) == 3
    assert len(w["long"]) == 3
    assert len(w["mixed"]) == 3
    assert [x["bucket"] for x in w["mixed"]] == ["short", "medium", "long"]
