"""Compare Vietnamese Sherpa transducer models on recorded device audio.

Each model runs in its own process through the production ``SherpaZipformerSTT``
adapter, so WER, decode latency, and peak RSS reflect the real runtime path.

Manifest format (UTF-8, tab-separated, paths relative to the manifest file)::

    # comments and blank lines are ignored
    clips/001.wav	xin chào cô giáo
    clips/002.wav	hôm nay em học bài số bảy

Write numbers in references as spoken words; WER normalization lowercases and
removes punctuation but does not convert digits.
"""

from __future__ import annotations

import argparse
import asyncio
import multiprocessing
import resource
import statistics
import sys
import time
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SAMPLE_RATE = 16_000
BYTES_PER_SAMPLE = 2


@dataclass(frozen=True)
class Utterance:
    wav: Path
    reference: str


@dataclass(frozen=True)
class UtteranceResult:
    wav: Path
    reference: str
    hypothesis: str
    edits: int
    reference_words: int
    audio_seconds: float
    decode_seconds: float


@dataclass(frozen=True)
class ModelReport:
    name: str
    model_dir: Path
    load_seconds: float
    peak_rss_mb: float
    results: tuple[UtteranceResult, ...]

    @property
    def wer(self) -> float:
        words = sum(item.reference_words for item in self.results)
        return sum(item.edits for item in self.results) / max(words, 1)

    @property
    def rtf(self) -> float:
        audio = sum(item.audio_seconds for item in self.results)
        return sum(item.decode_seconds for item in self.results) / max(audio, 1e-9)

    @property
    def p50_ms(self) -> float:
        return statistics.median(self._latencies_ms())

    @property
    def p95_ms(self) -> float:
        return percentile(self._latencies_ms(), 0.95)

    def _latencies_ms(self) -> list[float]:
        return [item.decode_seconds * 1000 for item in self.results]


@dataclass(frozen=True)
class Verdict:
    switch: bool
    reasons: tuple[str, ...]


def normalize_text(text: str) -> list[str]:
    """Lowercase, keep Vietnamese diacritics, and drop punctuation/symbols."""

    composed = unicodedata.normalize("NFC", text).lower()
    cleaned = "".join(
        " " if unicodedata.category(char)[0] in {"P", "S"} else char
        for char in composed
    )
    return cleaned.split()


def word_edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for row, ref_word in enumerate(reference, start=1):
        current = [row]
        for column, hyp_word in enumerate(hypothesis, start=1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (ref_word != hyp_word),
                )
            )
        previous = current
    return previous[-1]


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile requires at least one value")
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def load_manifest(path: Path) -> list[Utterance]:
    utterances: list[Utterance] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        wav_text, separator, reference = line.partition("\t")
        if not separator or not reference.strip():
            raise ValueError(f"{path}:{line_number}: expected '<wav>\\t<reference>'")
        wav = Path(wav_text.strip())
        if not wav.is_absolute():
            wav = path.parent / wav
        utterances.append(Utterance(wav=wav, reference=reference.strip()))
    if not utterances:
        raise ValueError(f"{path}: manifest has no utterances")
    return utterances


def decide(
    baseline: ModelReport,
    candidate: ModelReport,
    *,
    min_relative_wer_gain: float,
    max_p95_ms: float | None,
) -> Verdict:
    """Switch only on a clear WER gain with latency inside the device budget."""

    reasons: list[str] = []
    switch = True
    gain = (baseline.wer - candidate.wer) / baseline.wer if baseline.wer else 0.0
    if gain < min_relative_wer_gain:
        switch = False
        reasons.append(
            f"WER gain {gain:+.1%} is below the required {min_relative_wer_gain:.0%}"
        )
    else:
        reasons.append(f"WER gain {gain:+.1%} meets {min_relative_wer_gain:.0%}")

    if max_p95_ms is None:
        switch = False
        reasons.append("latency not judged: pass --max-p95-ms measured on the A53")
    elif candidate.p95_ms > max_p95_ms:
        switch = False
        reasons.append(
            f"p95 decode {candidate.p95_ms:.0f} ms exceeds {max_p95_ms:.0f} ms"
        )
    else:
        reasons.append(
            f"p95 decode {candidate.p95_ms:.0f} ms within {max_p95_ms:.0f} ms"
        )
    return Verdict(switch=switch, reasons=tuple(reasons))


def evaluate_model(
    name: str,
    model_dir: Path,
    utterances: list[Utterance],
    num_threads: int,
    warmup_runs: int,
) -> ModelReport:
    from tutor.adapters.stt.sherpa_zipformer import SherpaZipformerSTT
    from tutor.adapters.stt.wav import read_16khz_pcm16

    adapter = SherpaZipformerSTT(model_dir, num_threads=num_threads)
    started = time.perf_counter()
    adapter.warmup()
    load_seconds = time.perf_counter() - started

    async def run() -> list[UtteranceResult]:
        for _ in range(warmup_runs):
            await adapter.transcribe(utterances[0].wav)
        results: list[UtteranceResult] = []
        for utterance in utterances:
            audio_seconds = len(read_16khz_pcm16(utterance.wav)) / (
                SAMPLE_RATE * BYTES_PER_SAMPLE
            )
            began = time.perf_counter()
            hypothesis = await adapter.transcribe(utterance.wav)
            decode_seconds = time.perf_counter() - began
            reference_words = normalize_text(utterance.reference)
            results.append(
                UtteranceResult(
                    wav=utterance.wav,
                    reference=utterance.reference,
                    hypothesis=hypothesis,
                    edits=word_edit_distance(
                        reference_words, normalize_text(hypothesis)
                    ),
                    reference_words=len(reference_words),
                    audio_seconds=audio_seconds,
                    decode_seconds=decode_seconds,
                )
            )
        return results

    results = asyncio.run(run())
    return ModelReport(
        name=name,
        model_dir=model_dir,
        load_seconds=load_seconds,
        peak_rss_mb=_peak_rss_mb(),
        results=tuple(results),
    )


def _evaluate_isolated(
    name: str,
    model_dir: Path,
    utterances: list[Utterance],
    num_threads: int,
    warmup_runs: int,
) -> ModelReport:
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:
        return pool.submit(
            evaluate_model, name, model_dir, utterances, num_threads, warmup_runs
        ).result()


def _peak_rss_mb() -> float:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024 * 1024 if sys.platform == "darwin" else 1024
    return value / divisor


def _parse_model(value: str) -> tuple[str, Path]:
    name, separator, directory = value.partition("=")
    if not separator or not name or not directory:
        raise argparse.ArgumentTypeError("expected NAME=MODEL_DIR")
    return name, Path(directory)


def _print_reports(reports: list[ModelReport]) -> None:
    header = (
        f"{'model':<14}{'WER':>8}{'RTF':>8}{'p50 ms':>9}{'p95 ms':>9}"
        f"{'load s':>8}{'RSS MB':>8}"
    )
    print(header)
    print("-" * len(header))
    for report in reports:
        print(
            f"{report.name:<14}{report.wer:>8.2%}{report.rtf:>8.3f}"
            f"{report.p50_ms:>9.0f}{report.p95_ms:>9.0f}"
            f"{report.load_seconds:>8.2f}{report.peak_rss_mb:>8.0f}"
        )


def _write_details(path: Path, reports: list[ModelReport]) -> None:
    lines = ["model\twav\tedits\tref_words\tdecode_ms\treference\thypothesis"]
    for report in reports:
        for item in report.results:
            lines.append(
                f"{report.name}\t{item.wav}\t{item.edits}\t{item.reference_words}\t"
                f"{item.decode_seconds * 1000:.0f}\t{item.reference}\t{item.hypothesis}"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("manifest", type=Path, help="TSV of <wav>\\t<reference>")
    parser.add_argument(
        "--model",
        dest="models",
        action="append",
        type=_parse_model,
        required=True,
        help="NAME=MODEL_DIR; repeat. The first model is the baseline.",
    )
    parser.add_argument("--threads", type=int, default=2, help="SHERPA_NUM_THREADS")
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument(
        "--min-relative-wer-gain",
        type=float,
        default=0.10,
        help="Required relative WER reduction vs baseline (default 0.10 = 10%%).",
    )
    parser.add_argument(
        "--max-p95-ms",
        type=float,
        default=None,
        help="Latency budget for one Vietnamese utterance decode on the device.",
    )
    parser.add_argument("--details", type=Path, help="Write per-utterance TSV here.")
    args = parser.parse_args()

    if len(args.models) < 2:
        parser.error("pass a baseline and at least one candidate --model")
    utterances = load_manifest(args.manifest)
    reports = [
        _evaluate_isolated(name, directory, utterances, args.threads, args.warmup_runs)
        for name, directory in args.models
    ]

    print(f"utterances={len(utterances)} threads={args.threads}")
    _print_reports(reports)
    if args.details:
        _write_details(args.details, reports)
        print(f"details={args.details}")

    baseline = reports[0]
    any_switch = False
    for candidate in reports[1:]:
        verdict = decide(
            baseline,
            candidate,
            min_relative_wer_gain=args.min_relative_wer_gain,
            max_p95_ms=args.max_p95_ms,
        )
        any_switch = any_switch or verdict.switch
        decision = "SWITCH" if verdict.switch else "KEEP BASELINE"
        print(f"\n{candidate.name} vs {baseline.name}: {decision}")
        for reason in verdict.reasons:
            print(f"- {reason}")
    return 0 if any_switch else 2


if __name__ == "__main__":
    raise SystemExit(main())
