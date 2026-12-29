"""Simulated inference time, charged to the sim clock.

Like Wen et al. (2025), time is a linear function of tokens, so runs are
repeatable and don't depend on whose GPU or API you used:
    latency_ms = prefill_ms_per_tok * input_tokens + decode_ms_per_tok * output_tokens + overhead_ms
Fit the three numbers per model from a few real timed calls before trusting them.
"""
from dataclasses import dataclass


@dataclass
class LatencyModel:
    prefill_ms_per_tok: float = 0.0
    decode_ms_per_tok: float = 0.0
    overhead_ms: float = 0.0

    def ms(self, in_tok=0, out_tok=0):
        return self.prefill_ms_per_tok * in_tok + self.decode_ms_per_tok * out_tok + self.overhead_ms
