"""Cost model: fine-tuned small service vs. an estimated frontier-LLM zero-shot call.

All inputs are ASSUMPTIONS (see api/configs/default.yaml). The UI prints them next
to every number and lets the reader change them. Pure Python.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

SECONDS_PER_MONTH = 30 * 24 * 3600


@dataclass
class CostAssumptions:
    frontier_input_usd_per_mtok: float = 3.00
    frontier_output_usd_per_mtok: float = 15.00
    prompt_overhead_tokens: int = 150
    output_tokens: int = 5
    chars_per_token: float = 4.0
    service_usd_per_month: float = 7.00
    max_utilization: float = 0.50

    def as_dict(self) -> dict:
        return asdict(self)


def frontier_cost_per_request(avg_chars: float, a: CostAssumptions) -> float:
    in_tok = a.prompt_overhead_tokens + avg_chars / a.chars_per_token
    return (in_tok * a.frontier_input_usd_per_mtok + a.output_tokens * a.frontier_output_usd_per_mtok) / 1e6


def required_utilization(requests_per_day: float, mean_latency_ms: float) -> float:
    """Fraction of one instance's time spent computing at this volume (single worker)."""
    busy_seconds = requests_per_day * 30 * mean_latency_ms / 1000.0
    return busy_seconds / SECONDS_PER_MONTH


def project(requests_per_day: float, avg_chars: float, mean_latency_ms: float, a: CostAssumptions) -> dict:
    """Monthly cost of each option at the customer's volume, plus a capacity check."""
    monthly_requests = requests_per_day * 30
    frontier_per_req = frontier_cost_per_request(avg_chars, a)
    util = required_utilization(requests_per_day, mean_latency_ms)
    instances = max(1, int(-(-util // a.max_utilization))) if a.max_utilization > 0 else 1
    service_monthly = instances * a.service_usd_per_month
    return {
        "monthly_requests": monthly_requests,
        "frontier_cost_per_1k": frontier_per_req * 1000,
        "frontier_monthly": frontier_per_req * monthly_requests,
        "service_cost_per_1k": service_monthly / monthly_requests * 1000 if monthly_requests else 0.0,
        "service_monthly": service_monthly,
        "instances_needed": instances,
        "utilization": util,
        "savings_monthly": frontier_per_req * monthly_requests - service_monthly,
    }
