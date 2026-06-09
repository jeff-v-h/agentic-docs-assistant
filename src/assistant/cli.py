"""Command-line interface: `ingest`, `ask`, and `eval`.

    assistant ingest
    assistant ask "What is the default chunk size?"
    assistant eval

`ingest` is local-only (no API key). `ask` and `eval` call Claude and need
ANTHROPIC_API_KEY in the environment / .env.
"""

from __future__ import annotations

import argparse
import sys

from .agent import Agent, AgentResult
from .config import get_settings
from .ingest import run_ingest
from .llm import LLMClient
from .retrieval import Retriever


def _cmd_ingest(_args: argparse.Namespace) -> int:
    settings = get_settings()
    print(f"Ingesting corpus from {settings.corpus_dir} (backend={settings.store_backend}) ...")
    stats = run_ingest(settings)
    print(f"Done: {stats.docs} docs -> {stats.chunks} chunks indexed.")
    return 0


def _print_answer(result: AgentResult) -> None:
    if result.action == "clarify":
        print(f"[clarifying question] {result.clarifying_question}")
    elif result.action == "escalate":
        print(f"[escalated to human] {result.answer}")
    else:
        print(result.answer)
        if result.citations:
            print(f"\nSources: {', '.join(result.citations)}")
        elif result.retrieved_sources:
            print(f"\n(Retrieved but not cited: {', '.join(result.retrieved_sources)})")

    seconds = result.latency_ms / 1000.0
    print(
        f"\n[cost: ${result.cost_usd:.4f} | "
        f"{result.input_tokens} in / {result.output_tokens} out tokens | "
        f"{seconds:.2f}s | {result.steps} steps]"
    )


def _cmd_ask(args: argparse.Namespace) -> int:
    settings = get_settings()
    llm = LLMClient(settings)
    retriever = Retriever(settings)
    agent = Agent(settings, llm, retriever)
    result = agent.run(args.question)
    _print_answer(result)
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    # Imported lazily so `ingest` works without importing the eval package.
    from .eval.harness import run_eval

    settings = get_settings()
    run_eval(settings, limit=args.limit)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="assistant", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="(re)build the vector store from data/corpus/")
    p_ingest.set_defaults(func=_cmd_ingest)

    p_ask = sub.add_parser("ask", help="ask a single question (calls Claude)")
    p_ask.add_argument("question", help="the question to ask")
    p_ask.set_defaults(func=_cmd_ask)

    p_eval = sub.add_parser("eval", help="run the eval harness over the testset (calls Claude)")
    p_eval.add_argument("--limit", type=int, default=None, help="only run the first N test cases")
    p_eval.set_defaults(func=_cmd_eval)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
