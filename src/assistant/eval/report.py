"""Render eval results to reports/report.md (human) and reports/results.json (machine)."""

from __future__ import annotations

from pathlib import Path

from .harness import EvalReport, EvalSummary


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _summary_rows(s: EvalSummary) -> list[tuple[str, str]]:
    return [
        ("Cases", str(s.n_cases)),
        ("Answer accuracy (LLM-judge, weighted)", _pct(s.accuracy)),
        ("Exactly-correct rate", _pct(s.correct_rate)),
        ("Retrieval@k (expected-source recall)", _pct(s.retrieval_at_k)),
        ("Retrieval hit rate (>=1 expected found)", _pct(s.retrieval_hit_rate)),
        ("Refusal accuracy (out-of-corpus)", _pct(s.refusal_accuracy)),
        ("Clarification accuracy (ambiguous)", _pct(s.clarification_accuracy)),
        ("Groundedness (answers citing sources)", _pct(s.groundedness)),
        ("Total cost", f"${s.total_cost_usd:.4f}"),
        ("Avg cost / query", f"${s.avg_cost_usd:.4f}"),
        ("Avg latency / query", f"{s.avg_latency_ms / 1000:.2f}s"),
        ("Total tokens", str(s.total_tokens)),
    ]


def _markdown(report: EvalReport) -> str:
    s = report.summary
    lines: list[str] = []
    lines.append("# Eval Report")
    lines.append("")
    lines.append(f"- Chat model: `{report.chat_model}`")
    lines.append(f"- Judge model: `{report.judge_model}`")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| --- | --- |")
    for label, value in _summary_rows(s):
        lines.append(f"| {label} | {value} |")
    lines.append("")

    lines.append("## Per-case detail")
    lines.append("")
    lines.append("| id | category | action | accuracy | retrieval@k | grounded | refused-ok |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for c in report.cases:
        acc = "n/a" if c.accuracy_score is None else f"{c.accuracy_score:.1f}"
        rec = "n/a" if c.retrieval_recall is None else f"{c.retrieval_recall:.2f}"
        grounded = "n/a" if c.grounded is None else ("yes" if c.grounded else "no")
        refused = "n/a" if c.refusal_correct is None else ("yes" if c.refusal_correct else "no")
        lines.append(
            f"| {c.id} | {c.category} | {c.action} | {acc} | {rec} | {grounded} | {refused} |"
        )
    lines.append("")

    lines.append("## Case notes")
    lines.append("")
    for c in report.cases:
        lines.append(f"### {c.id} — {c.category}")
        lines.append(f"- **Q:** {c.question}")
        lines.append(f"- **Answer:** {_truncate(c.answer)}")
        if c.citations:
            lines.append(f"- **Citations:** {', '.join(c.citations)}")
        if c.judge_verdict:
            lines.append(f"- **Judge:** {c.judge_verdict} — {c.judge_reason}")
        lines.append(
            f"- **Cost:** ${c.cost_usd:.4f} | **Latency:** {c.latency_ms / 1000:.2f}s "
            f"| **Steps:** {c.steps}"
        )
        lines.append("")
    return "\n".join(lines)


def _truncate(text: str, limit: int = 400) -> str:
    text = text.replace("\n", " ").strip()
    return text if len(text) <= limit else text[:limit] + "…"


def write_report(report: EvalReport, reports_dir: Path) -> tuple[Path, Path]:
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    md_path = reports_dir / "report.md"
    json_path = reports_dir / "results.json"
    md_path.write_text(_markdown(report), encoding="utf-8")
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return md_path, json_path


def print_summary(report: EvalReport) -> None:
    """Print a compact summary table to stdout."""
    print("\n=== Eval summary ===")
    width = max(len(label) for label, _ in _summary_rows(report.summary))
    for label, value in _summary_rows(report.summary):
        print(f"  {label.ljust(width)}  {value}")
