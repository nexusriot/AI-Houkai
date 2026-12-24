"""A store's runtime metrics in the Prometheus text format (version 0.0.4).

Standard library only: the format is lines of text, and a client library would
bring a registry this process has no use for. :func:`render` takes what
``MemoryStore.metrics()`` returns, so anything that can reach those numbers
can expose them.
"""

from __future__ import annotations

from typing import Any, Mapping

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

_QUANTILES = (("p50", "0.5"), ("p95", "0.95"), ("p99", "0.99"))


def _number(value: float) -> str:
    return repr(float(value)) if isinstance(value, float) else str(int(value))


def _label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _seconds(ms: float) -> float:
    return float(ms) / 1000.0


class _Page:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def family(self, name: str, kind: str, text: str) -> None:
        self.lines += [f"# HELP {name} {text}", f"# TYPE {name} {kind}"]

    def sample(self, name: str, value: float, **labels: str) -> None:
        inside = ",".join(f'{key}="{_label(val)}"' for key, val in labels.items())
        self.lines.append(f"{name}{{{inside}}} {_number(value)}" if inside
                          else f"{name} {_number(value)}")


def render(metrics: Mapping[str, Any], *, quota: Mapping[str, Any] | None = None) -> str:
    """*metrics* (and a ``quota_status()``, when there is a cap) as one
    Prometheus scrape. Latencies are in seconds, as the format expects."""
    page = _Page()

    page.family("ai_houkai_uptime_seconds", "gauge",
                "Seconds since this process opened the store.")
    page.sample("ai_houkai_uptime_seconds", float(metrics.get("uptime_seconds", 0.0)))

    page.family("ai_houkai_memories", "gauge", "Memories in the collection.")
    page.sample("ai_houkai_memories", int(metrics.get("count", 0)))

    page.family("ai_houkai_calls_total", "counter",
                "Store operations since this process opened the store.")
    for op, count in sorted((metrics.get("calls") or {}).items()):
        page.sample("ai_houkai_calls_total", int(count), op=str(op))

    latency = metrics.get("recall_latency_ms") or {}
    page.family("ai_houkai_recall_latency_seconds", "summary",
                "Time taken by a recall; quantiles over the most recent ones.")
    for key, quantile in _QUANTILES:
        page.sample("ai_houkai_recall_latency_seconds", _seconds(latency.get(key, 0.0)),
                    quantile=quantile)
    page.sample("ai_houkai_recall_latency_seconds_sum", _seconds(latency.get("sum", 0.0)))
    page.sample("ai_houkai_recall_latency_seconds_count", int(latency.get("count", 0)))

    page.family("ai_houkai_recall_latency_max_seconds", "gauge",
                "The slowest recall since this process opened the store.")
    page.sample("ai_houkai_recall_latency_max_seconds", _seconds(latency.get("max", 0.0)))

    stages = metrics.get("recall_stage_ms") or {}
    page.family("ai_houkai_recall_stage_seconds", "summary",
                "Time a recall spent in one stage, over the recalls that reached it.")
    for stage, spent in sorted(stages.items()):
        page.sample("ai_houkai_recall_stage_seconds_sum", _seconds(spent.get("sum", 0.0)),
                    stage=str(stage))
        page.sample("ai_houkai_recall_stage_seconds_count", int(spent.get("count", 0)),
                    stage=str(stage))
    page.family("ai_houkai_recall_stage_max_seconds", "gauge",
                "The longest a recall spent in one stage.")
    for stage, spent in sorted(stages.items()):
        page.sample("ai_houkai_recall_stage_max_seconds", _seconds(spent.get("max", 0.0)),
                    stage=str(stage))

    if quota:
        page.family("ai_houkai_quota_max_memories", "gauge", "The cap on memories.")
        page.sample("ai_houkai_quota_max_memories", int(quota.get("max", 0)))
        page.family("ai_houkai_quota_used_memories", "gauge", "Memories counted against the cap.")
        page.sample("ai_houkai_quota_used_memories", int(quota.get("used", 0)))
        page.family("ai_houkai_quota_evicted_total", "counter",
                    "Memories removed to stay under the cap.")
        page.sample("ai_houkai_quota_evicted_total", int(quota.get("evicted_total", 0)))
        page.family("ai_houkai_quota_rejected_total", "counter",
                    "Writes refused because the cap was reached.")
        page.sample("ai_houkai_quota_rejected_total", int(quota.get("rejected_total", 0)))

    return "\n".join(page.lines) + "\n"
