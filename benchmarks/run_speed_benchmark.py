"""Cross-platform 4-tier ablation speed & memory benchmark (`mps` / `cuda` / `cpu`).

Measures:
  - Tier 1: Subprocess cold-start per document (models legacy L2SCA / CLI per-item invocation)
  - Tier 2: `flash-l2sca` CPU resident single-document loop
  - Tier 3: `flash-l2sca` Accelerator (`mps`/`cuda`) resident single-document loop
  - Tier 4: `flash-l2sca` Accelerator (`mps`/`cuda`) length-bucketed batch (per-device tuned batch size)
  - Batch-size sweep (`64, 128, 256, 512`) at `N=200` + peak accelerator memory footprint.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time

import stanza
import torch

from flash_l2sca import FlashL2SCA, resolve_device

ROOT_DIR = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT_DIR / "benchmarks" / "data" / "public_eval_corpus.jsonl"
RESULTS_DIR = ROOT_DIR / "benchmarks" / "results"


def detect_hardware_label(accel_device: str) -> dict[str, object]:
    info: dict[str, object] = {
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "stanza": stanza.__version__,
        "accelerator": accel_device,
    }
    if accel_device == "cuda" and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        info["hardware_name"] = gpu_name
        info["total_vram_gb"] = vram_gb
        slug = gpu_name.lower().replace(" ", "_").replace("-", "_")
        info["tag"] = f"cuda_{slug}"
    elif accel_device == "mps":
        chip = platform.processor() or "Apple Silicon"
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=3
            ).strip()
            if out:
                chip = out
        except Exception:
            pass
        info["hardware_name"] = f"{chip} (MPS)"
        info["tag"] = f"mps_{chip.lower().replace(' ', '_')}"
    else:
        info["hardware_name"] = f"CPU ({platform.machine()})"
        info["tag"] = "cpu_only"
    return info


def sync_device(device: str) -> None:
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def get_allocated_mb(device: str) -> dict[str, float | None]:
    if device == "cuda" and torch.cuda.is_available():
        return {
            "current_allocated_mb": round(torch.cuda.memory_allocated(0) / (1024**2), 2),
            "peak_allocated_mb": round(torch.cuda.max_memory_allocated(0) / (1024**2), 2),
        }
    if device == "mps" and hasattr(torch, "mps"):
        return {
            "current_allocated_mb": round(torch.mps.current_allocated_memory() / (1024**2), 2),
            "driver_allocated_mb": round(torch.mps.driver_allocated_memory() / (1024**2), 2),
        }
    return {"current_allocated_mb": None, "peak_allocated_mb": None}


def build_workload(n_docs: int, base_texts: list[str], seed: int = 42) -> list[str]:
    rng = random.Random(seed)
    pool = list(base_texts)
    rng.shuffle(pool)
    repeats = (n_docs + len(pool) - 1) // len(pool)
    expanded = (pool * repeats)[:n_docs]
    rng.shuffle(expanded)
    return expanded


def measure_subprocess_cold_start(sample_texts: list[str]) -> dict[str, object]:
    """Run real per-document fresh Python subprocesses on `sample_texts` (default 10 docs)."""
    latencies: list[float] = []
    inline_code = (
        "import sys; from flash_l2sca import FlashL2SCA; "
        "sca = FlashL2SCA(device='cpu', batch_size=1); "
        "res = sca.analyze_text(sys.argv[1]); "
        "assert res.status == 'ok'"
    )
    for txt in sample_texts:
        t0 = time.perf_counter()
        subprocess.run(
            [sys.executable, "-c", inline_code, txt],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        latencies.append(time.perf_counter() - t0)

    total_10 = sum(latencies)
    mean_sec = statistics.mean(latencies)
    sd_sec = statistics.pstdev(latencies)
    return {
        "measured_n": len(sample_texts),
        "per_doc_mean_sec": round(mean_sec, 4),
        "per_doc_sd_sec": round(sd_sec, 4),
        "docs_per_sec": round(len(sample_texts) / total_10, 4),
        "wall_sec_by_n": {
            "10": round(total_10, 3),
            "50": round(mean_sec * 50, 3),
            "200": round(mean_sec * 200, 3),
        },
        "note": "N=10 directly timed via 10 fresh subprocesses; N=50 and N=200 linearly projected from per-doc cold-start mean.",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[10, 50, 200])
    parser.add_argument("--cold-runs", type=int, default=10)
    parser.add_argument("--fast-update-tier4", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    records = [
        json.loads(line)
        for line in CORPUS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    base_texts = [r["text"] for r in records]
    workloads = {n: build_workload(n, base_texts, seed=42 + n) for n in args.sizes}

    accel = resolve_device()
    hw_info = detect_hardware_label(accel)
    print(f"=== Running 4-Tier Benchmark on: {hw_info['hardware_name']} (device={accel}) ===")

    existing_file = Path(args.output) if args.output else (RESULTS_DIR / f"speed_{hw_info['tag']}.json")
    if args.fast_update_tier4 and existing_file.is_file():
        prev = json.loads(existing_file.read_text(encoding="utf-8"))
        tier1 = prev["tiers"]["tier1_subprocess_cold"]
        tier2_by_n = prev["tiers"]["tier2_cpu_resident_single"]
        tier3_by_n = prev["tiers"]["tier3_accel_resident_single"]
        cpu_load_sec = prev["model_load_sec"]["cpu"]
    else:
        # Tier 1: Subprocess cold start
        print(f"[Tier 1] Timing {args.cold_runs} real subprocess cold-starts...")
        tier1 = measure_subprocess_cold_start(workloads[args.sizes[0]][: args.cold_runs])
        print(f"  -> {tier1['per_doc_mean_sec']:.3f}s/doc ({tier1['docs_per_sec']:.2f} docs/s)")

        # Tier 2: CPU Resident Single-Doc Serial
        print("[Tier 2] Timing CPU Resident Single-Doc Serial...")
        t_load_cpu0 = time.perf_counter()
        cpu_engine = FlashL2SCA(device="cpu", batch_size=1)
        cpu_load_sec = time.perf_counter() - t_load_cpu0
        _ = cpu_engine.analyze_text(base_texts[0])  # warmup

        tier2_by_n = {}
        for n in args.sizes:
            docs = workloads[n]
            t0 = time.perf_counter()
            for d in docs:
                _ = cpu_engine.analyze_text(d)
            elapsed = time.perf_counter() - t0
            tier2_by_n[str(n)] = {
                "wall_sec": round(elapsed, 4),
                "docs_per_sec": round(n / elapsed, 3),
            }
            print(f"  N={n:3d}: {elapsed:.3f}s ({n / elapsed:.2f} docs/s)")
        del cpu_engine
        tier3_by_n = {}
    tier4_by_n: dict[str, dict[str, float]] = {}
    batch_sweep: dict[str, dict[str, float]] = {}
    accel_load_sec = 0.0
    mem_after_load: dict[str, float | None] = {}
    mem_after_batch: dict[str, float | None] = {}

    if accel != "cpu":
        if accel == "cuda":
            torch.cuda.reset_peak_memory_stats(0)
        t_load_acc0 = time.perf_counter()
        acc_engine = FlashL2SCA(device=accel)  # per-device tuned default batch sizes
        sync_device(accel)
        accel_load_sec = time.perf_counter() - t_load_acc0
        _ = acc_engine.analyze_batch(base_texts[:4])  # shader / kernel warmup
        sync_device(accel)
        mem_after_load = get_allocated_mb(accel)

        if not tier3_by_n:
            print(f"[Tier 3] Timing {accel.upper()} Resident Single-Doc Serial...")
            for n in args.sizes:
                docs = workloads[n]
                sync_device(accel)
                t0 = time.perf_counter()
                for d in docs:
                    _ = acc_engine.pipeline(d)
                sync_device(accel)
                elapsed = time.perf_counter() - t0
                tier3_by_n[str(n)] = {
                    "wall_sec": round(elapsed, 4),
                    "docs_per_sec": round(n / elapsed, 3),
                }
                print(f"  N={n:3d}: {elapsed:.3f}s ({n / elapsed:.2f} docs/s)")

        print(
            f"[Tier 4] Timing {accel.upper()} Cross-Doc Bucketed Batch "
            f"(constituency bs={acc_engine.batch_size}, pos bs={acc_engine.pos_batch_size})..."
        )
        if accel == "cuda":
            torch.cuda.reset_peak_memory_stats(0)
        for n in args.sizes:
            docs = workloads[n]
            sync_device(accel)
            t0 = time.perf_counter()
            _ = acc_engine.analyze_batch(docs)
            sync_device(accel)
            elapsed = time.perf_counter() - t0
            tier4_by_n[str(n)] = {
                "wall_sec": round(elapsed, 4),
                "docs_per_sec": round(n / elapsed, 3),
            }
            print(f"  N={n:3d}: {elapsed:.3f}s ({n / elapsed:.2f} docs/s)")
        mem_after_batch = get_allocated_mb(accel)

        max_n = max(args.sizes)
        print(f"[Sweep] Batch-size sensitivity on N={max_n}...")
        for bs in (64, 128, 256, 512):
            acc_engine.set_batch_sizes(batch_size=bs)
            sync_device(accel)
            t0 = time.perf_counter()
            _ = acc_engine.analyze_batch(workloads[max_n])
            sync_device(accel)
            elapsed = time.perf_counter() - t0
            batch_sweep[str(bs)] = {
                "wall_sec": round(elapsed, 4),
                "docs_per_sec": round(max_n / elapsed, 3),
            }
            print(f"  batch_size={bs:3d}: {elapsed:.3f}s ({max_n / elapsed:.2f} docs/s)")

    max_key = str(max(args.sizes))
    speedup_vs_subproc = (
        round(tier1["wall_sec_by_n"][max_key] / tier4_by_n[max_key]["wall_sec"], 2)
        if tier4_by_n
        else None
    )
    speedup_vs_cpu_serial = (
        round(tier2_by_n[max_key]["wall_sec"] / tier4_by_n[max_key]["wall_sec"], 2)
        if tier4_by_n
        else None
    )

    report = {
        "hardware": hw_info,
        "model_load_sec": {
            "cpu": round(cpu_load_sec, 3),
            "accelerator": round(accel_load_sec, 3),
        },
        "memory_mb": {
            "after_model_load": mem_after_load,
            "after_n200_batch": mem_after_batch,
        },
        "tiers": {
            "tier1_subprocess_cold": tier1,
            "tier2_cpu_resident_single": tier2_by_n,
            "tier3_accel_resident_single": tier3_by_n,
            "tier4_accel_bucketed_batch64": tier4_by_n,
        },
        "batch_size_sweep_n200": batch_sweep,
        "headline_speedups_at_n200": {
            "vs_subprocess_cold_start": speedup_vs_subproc,
            "vs_cpu_resident_single": speedup_vs_cpu_serial,
        },
    }

    out_file = Path(args.output) if args.output else (RESULTS_DIR / f"speed_{hw_info['tag']}.json")
    out_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved speed report -> {out_file}")
    print(f"Headline N=200 Speedup vs Subprocess Cold-Start: {speedup_vs_subproc}x")
    print(f"Headline N=200 Speedup vs CPU Resident Single  : {speedup_vs_cpu_serial}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
