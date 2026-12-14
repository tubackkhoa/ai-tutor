from __future__ import annotations

from pathlib import Path

import pytest

from scripts.compare_vi_stt import (
    ModelReport,
    UtteranceResult,
    decide,
    load_manifest,
    normalize_text,
    percentile,
    word_edit_distance,
)


def _report(name: str, edits: int, decode_ms: list[float]) -> ModelReport:
    results = tuple(
        UtteranceResult(
            wav=Path(f"{index}.wav"),
            reference="",
            hypothesis="",
            edits=edits if index == 0 else 0,
            reference_words=10,
            audio_seconds=2.0,
            decode_seconds=ms / 1000,
        )
        for index, ms in enumerate(decode_ms)
    )
    return ModelReport(
        name=name,
        model_dir=Path(name),
        load_seconds=0.0,
        peak_rss_mb=0.0,
        results=results,
    )


def test_normalize_keeps_vietnamese_diacritics_and_drops_punctuation() -> None:
    decomposed = "Xin cha\u0300o, Cô Giáo!"
    assert normalize_text(decomposed) == ["xin", "chào", "cô", "giáo"]


def test_word_edit_distance_counts_sub_ins_del() -> None:
    reference = ["hôm", "nay", "em", "học", "bài"]
    assert word_edit_distance(reference, reference) == 0
    assert word_edit_distance(reference, ["hôm", "nay", "anh", "học"]) == 2
    assert word_edit_distance([], ["a", "b"]) == 2


def test_percentile_interpolates() -> None:
    assert percentile([100, 200, 300, 400, 500], 0.5) == 300
    assert percentile([100, 200], 0.95) == pytest.approx(195)


def test_load_manifest_resolves_relative_paths_and_skips_comments(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "vi.tsv"
    manifest.write_text(
        "# device recordings\n\nclips/1.wav\txin chào\n/abs/2.wav\tem chào cô\n",
        encoding="utf-8",
    )
    utterances = load_manifest(manifest)
    assert [item.wav for item in utterances] == [
        tmp_path / "clips/1.wav",
        Path("/abs/2.wav"),
    ]
    assert utterances[1].reference == "em chào cô"


def test_load_manifest_rejects_missing_reference(tmp_path: Path) -> None:
    manifest = tmp_path / "vi.tsv"
    manifest.write_text("clips/1.wav\n", encoding="utf-8")
    with pytest.raises(ValueError, match="vi.tsv:1"):
        load_manifest(manifest)


def test_decide_switches_on_clear_gain_within_latency_budget() -> None:
    baseline = _report("base", edits=10, decode_ms=[300, 300])
    candidate = _report("cand", edits=5, decode_ms=[600, 700])
    verdict = decide(baseline, candidate, min_relative_wer_gain=0.1, max_p95_ms=800)
    assert verdict.switch


def test_decide_keeps_baseline_on_small_gain() -> None:
    baseline = _report("base", edits=10, decode_ms=[300, 300])
    candidate = _report("cand", edits=10, decode_ms=[300, 300])
    verdict = decide(baseline, candidate, min_relative_wer_gain=0.1, max_p95_ms=800)
    assert not verdict.switch


def test_decide_keeps_baseline_when_over_latency_budget() -> None:
    baseline = _report("base", edits=10, decode_ms=[300, 300])
    candidate = _report("cand", edits=2, decode_ms=[900, 1200])
    verdict = decide(baseline, candidate, min_relative_wer_gain=0.1, max_p95_ms=800)
    assert not verdict.switch


def test_decide_never_switches_without_latency_budget() -> None:
    baseline = _report("base", edits=10, decode_ms=[300, 300])
    candidate = _report("cand", edits=2, decode_ms=[300, 300])
    verdict = decide(baseline, candidate, min_relative_wer_gain=0.1, max_p95_ms=None)
    assert not verdict.switch
    assert any("--max-p95-ms" in reason for reason in verdict.reasons)
