"""
profiling.py — model/system cost stats for the ablation table.

Covers the "cost" columns that plain accuracy evaluation doesn't touch:
Params (M), Model Size (MB), FLOPs (G), Latency (ms), GPU Mem (MB), RAM (MB).

Each function is independent and defensive: if an optional dependency is
missing or a stat isn't measurable on the current device, it returns nan
with a printed warning rather than crashing the whole run.
"""
from __future__ import annotations

import io
import os
import time

import torch


def count_params_millions(model: torch.nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6


def model_size_mb(model: torch.nn.Module) -> float:
    """Serialized state_dict size (weights only, no optimizer state)."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes / (1024 ** 2)


def count_flops_g(model: torch.nn.Module, sample_x: torch.Tensor) -> float:
    """
    GFLOPs for one steady-state frame forward (call this AFTER priming the
    model's recurrent memory with at least one prior forward pass, so the
    profiled call reflects real deployment rather than the cold-start /
    zero-memory first frame).

    Requires `thop` (pip install thop --break-system-packages). Falls back
    to nan if unavailable so the rest of the table can still be produced.
    """
    try:
        from thop import profile
    except ImportError:
        print("[warn] `thop` not installed (pip install thop --break-system-packages); "
              "FLOPs reported as nan.")
        return float("nan")

    macs, _ = profile(model, inputs=(sample_x,), verbose=False)
    return macs * 2 / 1e9  # MACs -> FLOPs (1 MAC ~= 2 FLOPs), reported in GFLOPs


def measure_latency_ms(
    model: torch.nn.Module,
    sample_x: torch.Tensor,
    device: torch.device,
    n_warmup: int = 10,
    n_runs: int = 50,
) -> float:
    """Average wall-clock latency (ms) of a single frame forward, isolated
    from dataloader / Python-loop overhead, with proper device sync."""
    model.eval()

    def _sync():
        if device.type == "mps":
            try:
                torch.mps.synchronize()
            except AttributeError:
                pass
        elif device.type == "cuda":
            torch.cuda.synchronize()

    with torch.no_grad():
        for _ in range(n_warmup):
            model(sample_x)
        _sync()

        times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            model(sample_x)
            _sync()
            times.append(time.perf_counter() - t0)

    return (sum(times) / len(times)) * 1000.0


def measure_gpu_mem_mb(device: torch.device) -> float:
    """
    Peak allocator memory in MB. Reliable on CUDA (reset_peak_memory_stats +
    max_memory_allocated). MPS does not expose a peak-memory counter as of
    the torch versions this was written against, so this reports the
    *current* allocation as a best-effort proxy and prints a caveat -- treat
    the MPS number as approximate, not a true peak.
    """
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    if device.type == "mps":
        try:
            print("[warn] MPS has no peak-memory API; GPUMem_MB is current "
                  "allocation at measurement time, not a true peak.")
            return torch.mps.current_allocated_memory() / (1024 ** 2)
        except AttributeError:
            return float("nan")
    return float("nan")


def measure_ram_mb() -> float:
    """Resident set size (MB) of this python process."""
    try:
        import psutil
    except ImportError:
        print("[warn] `psutil` not installed (pip install psutil --break-system-packages); "
              "RAM reported as nan.")
        return float("nan")
    return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)
