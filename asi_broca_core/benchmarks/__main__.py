"""Run recognized benchmarks plus a scored Broca architecture comparison.

**lm-eval host parity (Llama checkpoints):** the harness runs twice in-process:
first vanilla HF logits, then logits routed through an empty ``LlamaBrocaHost`` shell.
This writes ``lm_eval_pair.json`` and should stay near zero delta; it proves the
host wrapper does not corrupt ordinary leaderboard-style logits.

**Broca architecture eval:** we also load ``BrocaMind`` with ``backend=llama`` and
score bare language-host outputs against the full substrate + graft architecture.
That writes ``broca_architecture_eval.json`` with baseline, enhanced, and delta
metrics.

Smoke ``gpt2``: set ``--model gpt2`` only for offline quick checks without gated-model auth.
Examples:

  HF_TOKEN=… python -m asi_broca_core.benchmarks --preset quick
  BENCHMARK_MODEL=gpt2 python -m asi_broca_core.benchmarks --skip-architecture-eval --limit 16

Presets (``BENCHMARK_PRESET``):

  quick     — small limits; Winogrande, PIQA, ARC-Easy (popular MC benchmarks)
  standard  — BoolQ, ARC-Challenge, Winogrande, PIQA, ARC-Easy
  nlp       — includes HellaSwag (common LM-as-judge reading benchmark)

The harness reports accuracy / exact match as defined per task. Limit flags are
for faster iteration; unset ``BENCHMARK_LIMIT`` for full validation splits (slow).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
import tempfile
from pathlib import Path

from asi_broca_core.benchmarks.architecture_eval import run_broca_architecture_eval
from asi_broca_core.benchmarks.lm_eval_pair import run_paired_lm_eval
from asi_broca_core.device_utils import normalize_device_arg, pick_torch_device

DEFAULT_BENCHMARK_MODEL = "meta-llama/Llama-3.2-1B-Instruct"


PRESETS: dict[str, dict[str, str | None]] = {
    "quick": {
        "tasks": "winogrande,piqa,arc_easy",
        "limit": "80",
        "batch_size": "auto",
    },
    "standard": {
        "tasks": "winogrande,piqa,arc_easy,arc_challenge,boolq",
        "limit": "250",
        "batch_size": "auto",
    },
    "nlp": {
        "tasks": "hellaswag,winogrande,piqa,arc_challenge",
        "limit": "120",
        "batch_size": "auto",
    },
}


def hf_datasets_smoke(verbose: bool = True) -> None:
    """Verify canonical HF datasets used by common benchmarks load correctly."""

    from datasets import load_dataset

    smoke_runs: list[tuple[str, str]] = [
        ("GLUE SST-2 (sentiment)", "load_dataset('glue', 'sst2', split='validation[:4]')"),
        ("BoolQ (reading comprehension)", "load_dataset('boolq', split='validation[:4]')"),
        ("HellaSwag (commonsense)", "load_dataset('hellaswag', split='validation[:2]')"),
    ]
    if verbose:
        print("\n--- Hugging Face datasets (smoke load) ---")
    for label, _ in smoke_runs:
        if verbose:
            print(f"  loading {label} …", flush=True)

    # Execute after labels so output order matches intent
    slices = [
        load_dataset("glue", "sst2", split="validation[:4]"),
        load_dataset("boolq", split="validation[:4]"),
        load_dataset("hellaswag", split="validation[:2]"),
    ]
    for label, ds in zip([s[0] for s in smoke_runs], slices, strict=True):
        n = len(ds)
        if verbose:
            print(f"  ok  {label}: {n} row(s)")


def normalize_limit_override(limit_override: str | None) -> str | None:
    if limit_override is None:
        return None
    if isinstance(limit_override, str):
        stripped = limit_override.strip()
        return stripped if stripped else None
    return str(limit_override).strip() or None


def resolve_cli_device(device: str | None) -> tuple[str, str]:
    """Return (cli device string for lm-eval, coarse type for dtypes: cpu|mps|cuda)."""

    if device is None or str(device).strip() == "":
        dev_cli = str(pick_torch_device(os.environ.get("ASI_DEVICE")))
    else:
        dev_cli = str(device).strip()
    coarse = dev_cli.split(":")[0].lower()
    return dev_cli, coarse


def run_lm_eval_harness(
    *,
    model_id: str,
    preset: str,
    device: str | None,
    limit_override: str | None,
    output_dir: Path,
    num_fewshot: int = 0,
) -> tuple[int, Path | None]:
    """Run Eleuther ``simple_evaluate`` paired as a host-parity check."""

    try:
        import lm_eval  # noqa: F401
    except ImportError:
        print("Install benchmark deps: pip install -r requirements-benchmark.txt", file=sys.stderr)
        return 1, None

    cfg = PRESETS.get(preset)
    if cfg is None:
        print(f"Unknown preset {preset!r}. Choose: {', '.join(PRESETS)}", file=sys.stderr)
        return 2, None

    dev_s, coarse = resolve_cli_device(device)

    tasks = str(cfg["tasks"])
    lim = normalize_limit_override(limit_override)
    if lim is None:
        limit = cfg.get("limit")
    else:
        limit = lim

    out = output_dir / f"lm_eval_{preset}_{_dt.datetime.now(tz=_dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    out.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    print("\n--- EleutherAI LM Evaluation Harness (host parity check) ---", flush=True)
    print(f"preset={preset} tasks={tasks} limit={limit} device={dev_s} fewshot={num_fewshot}", flush=True)
    print(f"Artifacts -> {out / 'lm_eval_pair.json'}, {out / 'benchmark_summary.txt'}", flush=True)

    try:
        run_paired_lm_eval(
            model_id=model_id,
            preset_tasks=tasks,
            device_s=dev_s,
            coarse=coarse,
            limit=str(limit) if limit else None,
            out_dir=out,
            num_fewshot=num_fewshot,
        )
    except Exception as exc:
        print(f"lm-eval pair failed: {exc}", file=sys.stderr)
        return 3, None

    summary_path = out / "benchmark_summary.txt"
    lines = [
        f"preset={preset}",
        f"model={model_id}",
        f"device={dev_s}",
        f"tasks={tasks}",
        f"limit={limit}",
        f"fewshot={num_fewshot}",
        "kind=lm_eval_host_parity",
        "pair_artifact=lm_eval_pair.json",
    ]
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {summary_path}", flush=True)
    return 0, out


def run_broca_architecture_benchmark(
    *,
    llama_model_id: str,
    device: str | None,
    hf_token: str | bool | None,
    output_run_dir: Path,
) -> dict:
    """Score bare language host vs the active Broca architecture."""

    dev = device if (device and str(device).strip()) else str(pick_torch_device(os.environ.get("ASI_DEVICE")))
    path = output_run_dir / "broca_architecture_eval.json"

    with tempfile.TemporaryDirectory(prefix="broca_bench_mem_") as tmp:
        db_path = Path(tmp) / "benchmark.sqlite"
        try:
            result = run_broca_architecture_eval(
                seed=0,
                db_path=db_path,
                backend="llama",
                llama_model_id=llama_model_id,
                device=dev,
                hf_token=hf_token,
                output_path=path,
            )
        except Exception as exc:  # pragma: no cover
            result = {
                "kind": "broca_architecture_eval",
                "model_id": llama_model_id,
                "device": dev,
                "error": f"failed_to_load_broca_backend: {exc!r}",
            }
            path.write_text(json.dumps(result, indent=2), encoding="utf-8")
            summary_path = output_run_dir / "benchmark_summary.txt"
            with summary_path.open("a", encoding="utf-8") as f:
                f.write("architecture_eval_status=failed\n")
                f.write(f"architecture_eval_artifact={path.name}\n")
            print(f"Broca architecture eval: could not load Llama Broca stack ({exc})", file=sys.stderr)
            return result

        metrics = result["metrics"]
        base = metrics["baseline_bare_language_host"]["speech_exact_accuracy"]
        enhanced = metrics["enhanced_broca_architecture"]["speech_exact_accuracy"]
        delta = metrics["delta_enhanced_minus_baseline"]["speech_exact_accuracy"]
        summary_path = output_run_dir / "benchmark_summary.txt"
        with summary_path.open("a", encoding="utf-8") as f:
            f.write("architecture_eval_status=completed\n")
            f.write(f"architecture_eval_artifact={path.name}\n")
            f.write(f"architecture_baseline_speech_exact_accuracy={base:.6f}\n")
            f.write(f"architecture_enhanced_speech_exact_accuracy={enhanced:.6f}\n")
            f.write(f"architecture_delta_speech_exact_accuracy={delta:.6f}\n")
        print("\n--- Broca architecture eval (baseline vs enhanced) ---", flush=True)
        print(f"  speech_exact_accuracy: baseline={base:.3f} enhanced={enhanced:.3f} delta={delta:+.3f}", flush=True)
        print(f"  wrote {path}", flush=True)
        return result


def write_suite_manifest(run_dir: Path, *, lm_eval_status: str, architecture_eval: dict | None, model_id: str) -> None:
    broca_block = None
    if architecture_eval is not None:
        broca_block = {
            "artifact": "broca_architecture_eval.json",
            "loaded_ok": architecture_eval.get("error") is None,
            "description": (
                "Scored baseline-vs-enhanced comparison: bare frozen language host vs BrocaMind "
                "with SQLite memory, active inference, SCM, workspace frames, and graft-enabled Llama host"
            ),
        }
        if architecture_eval.get("error"):
            broca_block["error"] = architecture_eval["error"]
        else:
            broca_block["metrics"] = architecture_eval.get("metrics", {})

    manifest = {
        "model_checkpoint": model_id,
        "lm_eval_host_parity": {
            "description": (
                "Paired Eleuther runs: vanilla HFLM vs empty Broca-host forward; see lm_eval_pair.json "
                "for baseline, host parity, and delta_host_parity_minus_baseline"
            ),
            "path": str(run_dir.resolve()),
            "artifacts": ["benchmark_summary.txt", "lm_eval_pair.json", "benchmark_suite_manifest.json"],
        },
        "broca_architecture_eval": broca_block,
        "lm_eval_status": lm_eval_status,
    }
    p = run_dir / "benchmark_suite_manifest.json"
    p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {p}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="LM Harness parity + scored Broca architecture benchmark.")
    parser.add_argument(
        "--preset",
        default=os.environ.get("BENCHMARK_PRESET", "quick"),
        choices=sorted(PRESETS.keys()),
        help="Task bundle and default limits (override with BENCHMARK_PRESET).",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("BENCHMARK_MODEL", DEFAULT_BENCHMARK_MODEL),
        help=f"HF model id used for BOTH lm-eval parity and Broca architecture eval (default {DEFAULT_BENCHMARK_MODEL}). "
        "Set to gpt2 only for offline smoke checks without gated-checkpoint auth.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device (cpu, mps, cuda:0). Default: auto (MPS > CUDA > CPU).",
    )
    parser.add_argument(
        "--limit",
        default=None,
        help="Examples per task (overrides preset). Empty = no limit (full splits, very slow).",
    )
    parser.add_argument("--skip-smoke", action="store_true", help="Skip Hugging Face dataset smoke loads.")
    parser.add_argument(
        "--skip-lm-eval",
        action="store_true",
        help="Only run dataset smoke checks (no Eleuther harness).",
    )
    parser.add_argument(
        "--skip-architecture-eval",
        "--no-broca-probes",
        dest="skip_architecture_eval",
        action="store_true",
        help="Skip scored Broca architecture eval (only loads with Llama).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("BENCHMARK_OUTPUT_DIR", "runs/benchmarks")),
        help="Directory for lm-eval outputs.",
    )
    args = parser.parse_args()
    args.limit = normalize_limit_override(args.limit if args.limit is not None else os.environ.get("BENCHMARK_LIMIT"))

    bench_device = args.device if args.device is not None else normalize_device_arg(os.environ.get("BENCHMARK_DEVICE"))

    if not args.skip_smoke:
        hf_datasets_smoke(verbose=True)

    if args.skip_lm_eval:
        return

    hf_tok_raw = os.environ.get("HF_TOKEN")
    hf_token: str | bool | None = hf_tok_raw if hf_tok_raw and hf_tok_raw.strip() else None

    code, run_dir = run_lm_eval_harness(
        model_id=args.model,
        preset=args.preset,
        device=bench_device,
        limit_override=args.limit,
        output_dir=args.output_dir,
    )
    architecture_eval: dict | None = None
    if code != 0 or run_dir is None:
        sys.exit(code)

    model_l = args.model.strip().lower()
    if args.skip_architecture_eval:
        pass
    elif model_l.startswith("gpt2"):
        print(
            '\nSkipping Broca architecture eval (--model is gpt2). Use the Llama 3.2 Instruct id for baseline vs Broca.',
            flush=True,
        )
    else:
        architecture_eval = run_broca_architecture_benchmark(
            llama_model_id=args.model,
            device=bench_device,
            hf_token=hf_token,
            output_run_dir=run_dir,
        )

    write_suite_manifest(
        run_dir,
        lm_eval_status="completed",
        architecture_eval=architecture_eval,
        model_id=args.model,
    )
    sys.exit(0)


if __name__ == "__main__":
    main()
