import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from code.bigcodebench_dataset import sanitize_task_id


def parse_args():
    parser = argparse.ArgumentParser(
        "", formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--samples", required=True, help="Path to raw or sanitized BigCodeBench samples jsonl")
    parser.add_argument("--split", choices=["instruct", "complete"], default="instruct")
    parser.add_argument("--subset", choices=["full", "hard"], default="hard")
    parser.add_argument("--execution", choices=["local", "gradio", "e2b"], default="gradio")
    parser.add_argument("--task-ids", default="", help="Comma-separated task ids to evaluate, e.g. BigCodeBench/0,BigCodeBench/1")
    parser.add_argument("--retries", type=int, default=3, help="Retries per task on evaluator failure")
    parser.add_argument("--retry-sleep", type=float, default=5.0, help="Seconds to sleep between retries")
    parser.add_argument("--output-dir", default=os.path.join("results", "bigcodebench_eval_retry"))
    parser.add_argument("--pass-k", default="1,5,10")
    parser.add_argument("--parallel", type=int, default=-1)
    parser.add_argument("--min-time-limit", type=float, default=1.0)
    parser.add_argument("--sanitize", action="store_true", help="Force sanitize before evaluation")
    return parser.parse_args()


def resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else PROJECT_ROOT / path


def make_vendored_env() -> dict:
    env = dict(os.environ)
    vendored_root = str(PROJECT_ROOT / "third_party" / "bigcodebench")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = vendored_root if not existing else os.pathsep.join([vendored_root, existing])
    return env


def run_vendored_bigcodebench_module(module_name: str, args: list[str]) -> None:
    subprocess.run(
        [sys.executable, "-m", module_name, *args],
        check=True,
        env=make_vendored_env(),
    )


def ensure_sanitized(samples_path: Path, force_sanitize: bool) -> Path:
    if not force_sanitize and "-sanitized-calibrated" in samples_path.stem:
        return samples_path

    run_vendored_bigcodebench_module(
        "bigcodebench.sanitize",
        ["--samples", str(samples_path), "--calibrate"],
    )
    return samples_path.with_name(
        f"{samples_path.stem}-sanitized-calibrated{samples_path.suffix}"
    )


def load_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def parse_requested_task_ids(task_ids_value: str, available_task_ids: list[str]) -> list[str]:
    if not task_ids_value.strip():
        return available_task_ids

    requested = [item.strip() for item in task_ids_value.split(",") if item.strip()]
    available = set(available_task_ids)
    missing = [task_id for task_id in requested if task_id not in available]
    if missing:
        raise ValueError(f"Requested task ids not found in samples: {missing}")
    return requested


def build_selective_value(task_id: str, execution: str) -> str:
    prefix = "BigCodeBench/"
    if execution == "gradio":
        return task_id[len(prefix):] if task_id.startswith(prefix) else task_id
    return task_id


def write_task_samples(path: Path, samples: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample, ensure_ascii=False))
            handle.write("\n")


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_task_evaluation_status(task_dir: Path) -> tuple[str, dict]:
    pass_at_k_path = task_dir / "samples-sanitized-calibrated_pass_at_k.json"
    eval_results_path = task_dir / "samples-sanitized-calibrated_eval_results.json"

    details: dict = {}
    if pass_at_k_path.exists():
        pass_at_k = load_json(pass_at_k_path)
        details["pass_at_k_path"] = str(pass_at_k_path)
        details["pass_at_1"] = float(pass_at_k.get("pass@1", 0.0))
        if details["pass_at_1"] > 0.0:
            return "passed", details

    if eval_results_path.exists():
        eval_results = load_json(eval_results_path)
        details["eval_results_path"] = str(eval_results_path)
        details["eval"] = eval_results.get("eval", {})
        return "failed", details

    details["error"] = "Evaluator finished without producing pass@k or eval results files."
    return "failed", details


def evaluate_single_task(
    task_id: str,
    task_samples: list[dict],
    args,
    output_dir: Path,
) -> dict:
    task_dir = output_dir / sanitize_task_id(task_id)
    task_dir.mkdir(parents=True, exist_ok=True)

    samples_path = task_dir / "samples-sanitized-calibrated.jsonl"
    write_task_samples(samples_path, task_samples)

    selective_value = build_selective_value(task_id, args.execution)
    command_args = [
        "--split",
        args.split,
        "--subset",
        args.subset,
        "--execution",
        args.execution,
        "--samples",
        str(samples_path),
        f"--selective_evaluate={selective_value}",
        f"--pass_k={args.pass_k}",
        f"--parallel={args.parallel}",
        f"--min_time_limit={args.min_time_limit}",
    ]

    attempt = 0
    while attempt < args.retries:
        attempt += 1
        try:
            run_vendored_bigcodebench_module("bigcodebench.evaluate", command_args)
            status, eval_details = read_task_evaluation_status(task_dir)
            result = {
                "task_id": task_id,
                "status": status,
                "attempts": attempt,
                "task_dir": str(task_dir),
            }
            result.update(eval_details)
            return {
                **result,
            }
        except subprocess.CalledProcessError as exc:
            if attempt >= args.retries:
                return {
                    "task_id": task_id,
                    "status": "failed",
                    "attempts": attempt,
                    "task_dir": str(task_dir),
                    "error": str(exc),
                    "returncode": exc.returncode,
                }
            time.sleep(args.retry_sleep)

    raise RuntimeError(f"Unexpected retry state for {task_id}")


def main():
    args = parse_args()
    samples_path = resolve_path(args.samples)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sanitized_samples_path = ensure_sanitized(samples_path, force_sanitize=args.sanitize)
    samples = load_jsonl(sanitized_samples_path)

    grouped_samples: dict[str, list[dict]] = {}
    for sample in samples:
        grouped_samples.setdefault(str(sample["task_id"]), []).append(sample)

    task_ids = parse_requested_task_ids(args.task_ids, list(grouped_samples.keys()))
    summary: list[dict] = []

    for task_id in task_ids:
        summary.append(
            evaluate_single_task(
                task_id=task_id,
                task_samples=grouped_samples[task_id],
                args=args,
                output_dir=output_dir,
            )
        )

    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "samples": str(sanitized_samples_path),
                "split": args.split,
                "subset": args.subset,
                "execution": args.execution,
                "results": summary,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
