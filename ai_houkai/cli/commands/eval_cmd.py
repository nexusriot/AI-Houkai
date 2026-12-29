"""Retrieval-quality evaluation against a gold set.

`ai_houkai.eval` has always been able to score a ranking config; until now it
was reachable from no surface at all, so the graph damping, the β=0.20 lexical
weight, the MMR defaults and the `graph` weight were all set by intuition with
no way to measure a change. This command is the ruler.

Gold sets are JSONL — one case per line — to keep the stdlib-only ethos::

    {"query": "how do we deploy", "relevant_ids": ["<uuid>"]}
    {"query": "test isolation", "relevant_ids": ["<uuid>", "<uuid>"], "k": 3}

    {"query": "deploy", "judgments": {"<uuid>": 3, "<uuid>": 1}, "tags": ["dev"]}
    {"query": "pizza topping", "expect_no_results": true, "min_cosine": 0.35}

Each case has exactly one of `relevant_ids`, `judgments` (graded 0..3) or
`expect_no_results`. Ids accept 8-char prefixes as well as full UUIDs, so a gold set can
be written by eye from `houkai list`.

`houkai eval harvest` writes one from the feedback given in daily use.
"""

from __future__ import annotations

import json as jsonlib
import time
from pathlib import Path
from typing import Any, List, Optional

import typer
from rich.console import Console
from rich.table import Table
from typer.core import TyperGroup

from ai_houkai.cli import output as out
from ai_houkai.eval import (EvalCase, calibrate_confidence, cases_from_feedback, cases_from_gaps,
                            check_baseline, evaluate, metrics_by_tag, signal_agreement)
from ai_houkai.memory_system import ExpandSpec, HybridWeights
from ai_houkai.memory_system.gaps import is_gap
from ai_houkai.sidecar import write_json
from ai_houkai.timeparse import parse_timestamp


class _RunByDefault(TyperGroup):
    """``houkai eval GOLDSET`` was there before the other command was."""

    def parse_args(self, ctx: Any, args: list[str]) -> list[str]:
        if not args or args[0] not in {*self.commands, "--help"}:
            args = ["run", *args]
        return super().parse_args(ctx, args)


eval_app = typer.Typer(
    name="eval", cls=_RunByDefault,
    help="Score retrieval quality against a gold set. Without a command: run.")


def load_goldset(path: Path, store=None) -> list[EvalCase]:
    """Parse a JSONL gold set into EvalCases.

    Blank lines and ``#`` comments are skipped. When *store* is given, id
    prefixes are resolved to full UUIDs — an unresolvable id is an error, not a
    silent zero score, because a typo would otherwise look like a ranking
    regression.
    """
    cases: list[EvalCase] = []
    for lineno, raw in enumerate(path.read_text().splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            obj = jsonlib.loads(line)
        except jsonlib.JSONDecodeError as e:
            raise ValueError(f"{path}:{lineno}: invalid JSON — {e}") from e
        if not isinstance(obj, dict):
            raise ValueError(f"{path}:{lineno}: expected a JSON object")
        try:
            case = EvalCase.from_dict(obj)
            if store is not None:
                case.relevant_ids = out.resolve_id_prefixes(store, case.relevant_ids)
                if case.judgments is not None:
                    case.judgments = dict(zip(
                        out.resolve_id_prefixes(store, list(case.judgments)),
                        case.judgments.values()))
        except ValueError as e:
            raise ValueError(f"{path}:{lineno}: {e}") from e
        cases.append(case)
    if not cases:
        raise ValueError(f"{path}: no evaluation cases found")
    return cases


def _config_name(mode: str, fusion: str, k: int, graph: float | None,
                 entity: float | None, utility: float | None,
                 diversity: float | None, dedup: float | None,
                 min_cosine: float | None, expand_rerank: bool,
                 tag: str | None, min_confidence: float | None = None,
                 preset: str | None = None) -> str:
    """Name a ranking configuration, so a baseline is only ever compared with
    a run of the same one. Defaults are left out: `semantic`, `hybrid+rrf`."""
    parts = [mode] if preset is None else [mode, preset]
    if fusion != "weighted":
        parts.append(fusion)
    for name, value in (("k", k if k != 5 else None), ("graph", graph),
                        ("entity", entity), ("utility", utility),
                        ("diversity", diversity), ("dedup", dedup),
                        ("min_cosine", min_cosine), ("min_confidence", min_confidence)):
        if value is not None:
            parts.append(f"{name}={value:g}")
    if expand_rerank:
        parts.append("expand_rerank")
    if tag is not None:
        parts.append(f"tag={tag}")
    return "+".join(parts)


def _read_baseline(path: Path) -> dict:
    doc = jsonlib.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or not isinstance(doc.get("configs", {}), dict):
        raise ValueError(f"{path}: not a baseline file")
    return doc


@eval_app.command("run")
def eval_cmd(
    ctx: typer.Context,
    goldset: Path = typer.Argument(..., help="JSONL gold set (see --help)"),
    k: int = typer.Option(5, "-k", help="Default top-k when a case omits it"),
    mode: str = typer.Option("hybrid", "--mode", help="semantic | hybrid"),
    fusion: str = typer.Option("weighted", "--fusion", help="weighted | rrf"),
    graph: Optional[float] = typer.Option(
        None, "--graph", help="Graph-proximity weight (hybrid only)"),
    entity_weight: Optional[float] = typer.Option(
        None, "--entity-weight", help="Shared-name weight (hybrid only)"),
    utility_weight: Optional[float] = typer.Option(
        None, "--utility-weight", help="Feedback weight (hybrid only)"),
    diversity: Optional[float] = typer.Option(
        None, "--diversity", help="MMR λ in [0,1]"),
    dedup_threshold: Optional[float] = typer.Option(
        None, "--dedup", help="Drop near-duplicates above this cosine"),
    min_cosine: Optional[float] = typer.Option(
        None, "--min-cosine", help="Absolute relevance floor"),
    min_confidence: Optional[float] = typer.Option(
        None, "--min-confidence",
        help="Return nothing when the results are less likely than this to answer"),
    preset: Optional[str] = typer.Option(
        None, "--preset", help="linked | confident; other options win over it"),
    expand_rerank: bool = typer.Option(
        False, "--expand-rerank",
        help="Merge graph-expanded nodes into the pool before top-k"),
    per_case: bool = typer.Option(
        False, "--per-case", help="Show a row per query"),
    tag: Optional[str] = typer.Option(
        None, "--tag", help="Evaluate only the cases carrying this tag"),
    by_tag: bool = typer.Option(
        False, "--by-tag",
        help="Also report the metrics over the cases of each tag, to see "
             "which kind of question the ranking is weak at"),
    check_against: Optional[Path] = typer.Option(
        None, "--check-baseline",
        help="Exit 1 if a gated metric fell below this baseline file"),
    tolerance: float = typer.Option(
        0.02, "--tolerance", min=0.0, help="Allowed drop for --check-baseline"),
    write_baseline: Optional[Path] = typer.Option(
        None, "--write-baseline",
        help="Record this run's metrics in a baseline file"),
    json: bool = typer.Option(False, "--json", help="Emit raw JSON"),
) -> None:
    """Score retrieval quality against a gold set (recall/precision/MRR/MAP/nDCG).

    Recall runs read-only (touch=False), so evaluating never perturbs
    access-count or recency. Pass ranking flags to A/B a config:

        houkai eval gold.jsonl --mode hybrid --fusion rrf
        houkai eval gold.jsonl --graph 0.15 --expand-rerank
        houkai eval gold.jsonl --preset linked
    """
    # The metrics slice retrieved[:k]; a negative k would score against
    # all-but-the-last hit and report a plausible number for it.
    out.non_negative(k, "-k")
    store = ctx.obj["store"]
    try:
        cases = load_goldset(goldset, store)
    except (OSError, ValueError) as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)

    if tag is not None:
        cases = [c for c in cases if tag in c.tags]
        if not cases:
            typer.echo(f"Error: no case in {goldset} is tagged {tag!r}", err=True)
            raise typer.Exit(1)

    kwargs: dict = {"fusion": fusion}
    if graph is not None or entity_weight is not None or utility_weight is not None:
        # Start from the defaults so a lone --graph does not zero the core
        # weights (HybridWeights rejects that outright).
        kwargs["weights"] = HybridWeights(graph=graph or 0.0, entity=entity_weight or 0.0,
                                          utility=utility_weight or 0.0)
    if diversity is not None:
        kwargs["diversity"] = diversity
    if dedup_threshold is not None:
        kwargs["dedup_threshold"] = dedup_threshold
    if min_cosine is not None:
        kwargs["min_cosine"] = min_cosine
    if min_confidence is not None:
        kwargs["min_confidence"] = min_confidence
    if preset is not None:
        kwargs["preset"] = preset
    if expand_rerank:
        kwargs["expand"] = ExpandSpec(rerank=True)

    try:
        result = evaluate(store, cases, default_k=k, default_mode=mode, **kwargs)
    except ValueError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)

    config = _config_name(mode, fusion, k, graph, entity_weight, utility_weight, diversity,
                          dedup_threshold, min_cosine, expand_rerank, tag, min_confidence, preset)
    failures: list[str] = []
    if check_against is not None:
        try:
            recorded = _read_baseline(check_against).get("configs", {}).get(config)
        except (OSError, ValueError) as e:
            typer.echo(f"Error: {e}", err=True)
            raise typer.Exit(1)
        if recorded is None:
            typer.echo(f"Error: {check_against} has no baseline for {config!r}",
                       err=True)
            raise typer.Exit(1)
        failures = check_baseline(result.metrics(), recorded, tolerance)
    if write_baseline is not None:
        try:
            doc = _read_baseline(write_baseline) if write_baseline.exists() else {}
        except (OSError, ValueError) as e:
            typer.echo(f"Error: {e}", err=True)
            raise typer.Exit(1)
        doc.setdefault("configs", {})[config] = result.metrics()
        doc.update(built_at=time.time(), embedder=store.embedder_name)
        write_json(write_baseline, doc, mode=0o644)

    if json:
        typer.echo(jsonlib.dumps({
            "n": result.n, "k": result.k,
            "recall_at_k": result.recall_at_k,
            "precision_at_k": result.precision_at_k,
            "mrr": result.mrr, "map": result.map,
            "ndcg_at_k": result.ndcg_at_k,
            "hit_rate_at_k": result.hit_rate_at_k,
            "no_result_accuracy": result.no_result_accuracy,
            "latency_ms": result.latency_ms,
            **({"baseline_failures": failures} if check_against else {}),
            **({"by_tag": metrics_by_tag(cases, result)} if by_tag else {}),
            "config": {"mode": mode, "fusion": fusion, "graph": graph,
                       "entity_weight": entity_weight, "utility_weight": utility_weight,
                       "diversity": diversity, "dedup_threshold": dedup_threshold,
                       "min_cosine": min_cosine, "min_confidence": min_confidence,
                       "preset": preset, "expand_rerank": expand_rerank},
            "per_case": result.per_case,
        }, indent=2))
        if failures:
            raise typer.Exit(1)
        return

    table = Table(title=f"Retrieval eval — {goldset.name} ({result.n} cases)")
    table.add_column("metric")
    table.add_column("value", justify="right")
    ks = "mixed" if result.k < 0 else str(result.k)
    for label, value in (
        (f"recall@{ks}", result.recall_at_k),
        (f"precision@{ks}", result.precision_at_k),
        ("MRR", result.mrr),
        ("MAP", result.map),
        (f"nDCG@{ks}", result.ndcg_at_k),
        (f"hit rate@{ks}", result.hit_rate_at_k),
        *([("no-result accuracy", result.no_result_accuracy)]
          if result.no_result_accuracy is not None else []),
    ):
        table.add_row(label, f"{value:.3f}")
    for name, ms in result.latency_ms.items():
        table.add_row(f"latency {name}", f"{ms:.1f} ms")
    Console().print(table)

    if by_tag:
        kinds = Table(title="By tag")
        for column in ("tag", "cases", f"hit rate@{ks}", f"recall@{ks}", "MRR", f"nDCG@{ks}",
                       "no-result"):
            kinds.add_column(column, justify="left" if column == "tag" else "right")
        for name, m in metrics_by_tag(cases, result).items():
            kinds.add_row(name, str(m["n"]), *(
                "—" if m[key] is None else f"{m[key]:.3f}"
                for key in ("hit_rate_at_k", "recall_at_k", "mrr", "ndcg_at_k",
                            "no_result_accuracy")))
        Console().print(kinds)

    if per_case:
        detail = Table(title="Per case")
        detail.add_column("query")
        detail.add_column("k", justify="right")
        detail.add_column("recall", justify="right")
        detail.add_column("RR", justify="right")
        detail.add_column("nDCG", justify="right")
        for case in result.per_case:
            if case.get("expect_no_results"):
                verdict = "empty" if case["correct"] else "NOT EMPTY"
                detail.add_row(case["query"][:50], str(case["k"]), verdict, "-", "-")
                continue
            detail.add_row(
                case["query"][:50], str(case["k"]),
                f"{case['recall_at_k']:.3f}", f"{case['rr']:.3f}",
                f"{case['ndcg_at_k']:.3f}",
            )
        Console().print(detail)

    if check_against is not None:
        for line in failures:
            typer.echo(f"REGRESSION {line}", err=True)
        if failures:
            raise typer.Exit(1)
        typer.echo(f"Baseline check passed ({config}, tolerance {tolerance:g}).",
                   err=True)


@eval_app.command("confidence")
def confidence_cmd(
    ctx: typer.Context,
    goldset: Path = typer.Argument(..., help="JSONL gold set with some expect_no_results cases"),
    k: int = typer.Option(5, "-k", help="Default top-k when a case omits it"),
    mode: str = typer.Option("hybrid", "--mode", help="semantic | hybrid"),
    tag: Optional[str] = typer.Option(None, "--tag", help="Only the cases carrying this tag"),
    json: bool = typer.Option(False, "--json", help="Emit raw JSON"),
) -> None:
    """Find the answer_threshold that suits this store's embedding model.

    Compares questions the gold set has an answer for with those it expects
    nothing for. Changes nothing.
    """
    store = ctx.obj["store"]
    try:
        cases = [c for c in load_goldset(goldset, store) if tag is None or tag in c.tags]
        found = calibrate_confidence(store, cases, default_k=k, default_mode=mode)
    except (OSError, ValueError) as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)
    if json:
        typer.echo(jsonlib.dumps(found, indent=2))
        return
    typer.echo(f"{found['answerable']} questions with an answer, "
               f"{found['unanswerable']} without")
    for name in ("current", "best"):
        row = found[name]
        typer.echo(f"{name:8} not set" if row is None else
                   f"{name:8} answer_threshold = {row['threshold']:.3f}: keeps {row['kept']:.0%}, "
                   f"declines {row['declined']:.0%}")


@eval_app.command("harvest")
def harvest_cmd(
    ctx: typer.Context,
    since: str = typer.Option("30d", "--since", help="How far back: 30d, 2w, or a date"),
    out_path: Optional[Path] = typer.Option(None, "--out", "-o", help="Write here, not to stdout"),
    gaps: bool = typer.Option(False, "--gaps", help="Also the gaps closed by hand, with their answers"),
    implicit: bool = typer.Option(
        False, "--implicit", help="Also feedback the store drew from use (implicit_feedback)"),
) -> None:
    """Make a gold set from the feedback given since then.

    Needs feedback that says what was asked: `feedback_log_queries = true` in
    config.toml (or AI_HOUKAI_FEEDBACK_LOG_QUERIES=1) while it was given.
    """
    store = ctx.obj["store"]
    try:
        start = parse_timestamp(since)
    except ValueError as e:
        raise typer.BadParameter(str(e), param_hint="--since")
    entries = list(store.journal.read(since=start, include_archives=True))
    alive = store.get_many({e.id for e in entries if e.op == "feedback"})
    cases = cases_from_feedback(entries, alive, implicit=implicit)
    if gaps:
        closings = [e for e in entries if e.op == "supersede"]
        answers = {str((e.meta or {}).get("new_id") or "") for e in closings} - {""}
        # A gap closed since then may have been opened before.
        older = {mid: mem.text for mid, mem in store.get_many({e.id for e in closings}).items()
                 if is_gap(mem)}
        cases += cases_from_gaps(entries, store.get_many(answers), older)
    text = "".join(jsonlib.dumps(c, ensure_ascii=False) + "\n" for c in cases)
    if out_path is None:
        typer.echo(text, nl=False)
    else:
        out_path.write_text(text, encoding="utf-8")
    typer.echo(f"{len(cases)} case(s)." if cases else
               "No case: that takes feedback marked helpful, with the question it was about "
               "(feedback_log_queries).", err=True)


@eval_app.command("signals")
def signals_cmd(
    ctx: typer.Context,
    since: str = typer.Option("30d", "--since", help="How far back: 30d, 2w, or a date"),
    json: bool = typer.Option(False, "--json", help="Emit raw JSON"),
) -> None:
    """Hold the feedback drawn from use against what was said outright.

    Experimental (implicit_feedback). For memories that have both, how often
    the two agree: the measure of whether learning from use can be trusted on
    this store.
    """
    store = ctx.obj["store"]
    try:
        start = parse_timestamp(since)
    except ValueError as e:
        raise typer.BadParameter(str(e), param_hint="--since")
    report = signal_agreement(store.journal.read(since=start, include_archives=True))
    if json:
        typer.echo(jsonlib.dumps(report, indent=2))
        return
    typer.echo(f"said outright: {report['explicit']}   drawn from use: {report['implicit']}")
    for how, row in report["by"].items():
        rate = "-" if row["rate"] is None else f"{row['rate']:.2f}"
        typer.echo(f"  {how:8} {row['signals']:5} signals, {row['compared']:4} comparable, "
                   f"agreement {rate}")
    if report["rate"] is None:
        typer.echo("Nothing to compare: that takes memories with feedback of both kinds.",
                   err=True)
    else:
        typer.echo(f"agreement {report['rate']:.2f} over {report['compared']}")


@eval_app.command("gaps")
def gaps_cmd(
    ctx: typer.Context,
    threshold: Optional[List[float]] = typer.Option(
        None, "--threshold", "-t", help="Similarity to try; repeat (default 0.5 0.6 0.7)"),
    since: Optional[str] = typer.Option(None, "--since", help="How far back: 30d, 2w, or a date"),
    json: bool = typer.Option(False, "--json", help="Emit raw JSON"),
) -> None:
    """Play the gaps closed by hand through automatic closing.

    Experimental (gap_resolve). For each similarity: how many of those gaps
    the store would have closed with the answer that was chosen (right), with
    another memory (wrong), or not at all (missed). Changes nothing.
    """
    store = ctx.obj["store"]
    try:
        start = parse_timestamp(since) if since else None
        rows = [store.gap_replay(threshold=t, since=start) for t in threshold or (0.5, 0.6, 0.7)]
    except ValueError as e:
        raise typer.BadParameter(str(e))
    if json:
        typer.echo(jsonlib.dumps(rows, indent=2))
        return
    typer.echo("threshold  gaps  right  wrong  missed  precision  recall")
    for row in rows:
        shown = ["-" if row[k] is None else f"{row[k]:.2f}" for k in ("precision", "recall")]
        typer.echo(f"{row['threshold']:9.2f} {row['gaps']:5} {row['right']:6} {row['wrong']:6} "
                   f"{row['missed']:7} {shown[0]:>10} {shown[1]:>7}")
    if not rows[0]["gaps"]:
        typer.echo("No gap closed by hand with an answer stored after it was opened.", err=True)
