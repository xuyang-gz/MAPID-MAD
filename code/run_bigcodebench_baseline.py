import argparse
import json
import os
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        return iterable

from code.bigcodebench_dataset import load_bigcodebench_dataset, sanitize_task_id
from code.debate4tran import Debate, append_failure_log, log_step, read_api_key
from code.utils.usage_pricing import add_usage, empty_usage, estimate_usage_cost, resolve_price_config


def parse_args():
    parser = argparse.ArgumentParser("", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    default_output = os.path.join("results", "bigcodebench_instruct_hard")
    default_config = os.path.join("code", "utils", "config4bigcodebench.json")

    parser.add_argument("--dataset-name", type=str, default="bigcode/bigcodebench", help="Hugging Face dataset name")
    parser.add_argument("--dataset-revision", type=str, default="v0.1.4", help="Dataset revision passed to datasets.load_dataset")
    parser.add_argument("--dataset-local-path", type=str, default=None, help="Local dataset file or datasets.save_to_disk directory")
    parser.add_argument("--split", choices=["instruct", "complete"], default="instruct", help="Prompt split to use")
    parser.add_argument("--subset", choices=["full", "hard"], default="hard", help="Subset to run")
    parser.add_argument("--hard-task-ids-path", type=str, default=None, help="Optional local task-id list for hard subset filtering")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of tasks")
    parser.add_argument("--output-dir", type=str, default=default_output, help="Directory for per-task debate outputs")
    parser.add_argument("--config-path", type=str, default=default_config, help="Prompt config JSON for BigCodeBench")
    parser.add_argument("--samples-path", type=str, default=None, help="Optional explicit path for exported samples jsonl")
    parser.add_argument("--run-evaluator", action="store_true", help="Run bigcodebench sanitize + evaluate after generation")
    parser.add_argument("--execution", choices=["local", "gradio", "e2b"], default="local", help="Execution backend for bigcodebench.evaluate")
    parser.add_argument("-k", "--api-key", type=str, default=None, help="OpenAI or DeepSeek API key")
    parser.add_argument("-m", "--model-name", type=str, default="deepseek-chat", help="Model name")
    parser.add_argument("-t", "--temperature", type=float, default=0, help="Sampling temperature")
    parser.add_argument("--max-round", type=int, default=3, help="Maximum debate rounds")
    parser.add_argument("--min-round-before-stop", type=int, default=2, help="Minimum debate rounds before moderator can end the debate")
    parser.add_argument("--use-pid", action="store_true", help="Enable PID-based debate control")
    parser.add_argument("--pid-kp", type=float, default=0.2, help="PID proportional gain")
    parser.add_argument("--pid-ki", type=float, default=0.02, help="PID integral gain")
    parser.add_argument("--pid-kd", type=float, default=0.1, help="PID derivative gain")
    parser.add_argument("--pid-output-limit", type=float, default=1.2, help="Absolute cap of PID control output")
    parser.add_argument("--pid-integral-limit", type=float, default=4.0, help="Absolute cap of PID integral state")
    parser.add_argument("--pid-target-correctness", type=float, default=9.2, help="Target score for code correctness")
    parser.add_argument("--pid-target-executability", type=float, default=9.0, help="Target score for executability")
    parser.add_argument("--pid-target-spec-coverage", type=float, default=8.8, help="Target score for spec coverage")
    parser.add_argument("--pid-target-edge-case-handling", type=float, default=8.6, help="Target score for edge case handling")
    parser.add_argument("--pid-target-api-consistency", type=float, default=8.8, help="Target score for API consistency")
    parser.add_argument("--pid-target-code-clarity", type=float, default=8.0, help="Target score for code clarity")
    parser.add_argument("--resume", action="store_true", help="Skip items whose result JSON already exists")
    parser.add_argument("--prompt-price-per-1m", type=float, default=None, help="Override prompt token price per 1M tokens")
    parser.add_argument("--completion-price-per-1m", type=float, default=None, help="Override completion token price per 1M tokens")
    parser.add_argument("--cost-currency", type=str, default="USD", help="Currency label for estimated cost")

    return parser.parse_args()


def resolve_path(project_root: Path, path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else project_root / candidate


def load_prompt_template(config_path: Path) -> dict:
    return json.loads(config_path.read_text(encoding="utf-8"))


def export_samples(results_dir: Path, output_path: Path) -> Path:
    export_script = PROJECT_ROOT / "code" / "export_bigcodebench_samples.py"
    subprocess.run(
        [
            sys.executable,
            str(export_script),
            "--results-dir",
            str(results_dir),
            "--output-path",
            str(output_path),
        ],
        check=True,
    )
    return output_path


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


def run_bigcodebench_evaluator(samples_path: Path, split: str, subset: str, execution: str) -> None:
    run_vendored_bigcodebench_module("bigcodebench.sanitize", ["--samples", str(samples_path), "--calibrate"])

    sanitized_path = samples_path.with_name(f"{samples_path.stem}-sanitized-calibrated{samples_path.suffix}")
    evaluate_args = [
        "--split",
        split,
        "--subset",
        subset,
        "--samples",
        str(sanitized_path),
        "--execution",
        execution,
    ]
    run_vendored_bigcodebench_module("bigcodebench.evaluate", evaluate_args)


def get_eval_results_path(samples_path: Path) -> Path:
    sanitized_path = samples_path.with_name(f"{samples_path.stem}-sanitized-calibrated{samples_path.suffix}")
    return sanitized_path.with_name(f"{sanitized_path.stem}_eval_results.json")


def load_task_eval_status(eval_results_path: Path) -> dict[str, dict]:
    if not eval_results_path.exists():
        return {}
    payload = json.loads(eval_results_path.read_text(encoding="utf-8"))
    task_eval = payload.get("eval", {})
    result = {}
    for task_id, values in task_eval.items():
        if not values:
            continue
        first = values[0]
        result[task_id] = {
            "benchmark_status": first.get("status", ""),
            "benchmark_details": first.get("details", []),
        }
    return result


def write_task_eval_status(output_dir: Path, task_status: dict[str, dict]) -> tuple[int, int]:
    pass_count = 0
    fail_count = 0
    for result_path in sorted(output_dir.glob("*.json")):
        if result_path.name.endswith("-config.json") or result_path.name == "run_summary.json":
            continue
        record = json.loads(result_path.read_text(encoding="utf-8"))
        task_id = record.get("task_id")
        if task_id not in task_status:
            continue
        record.update(task_status[task_id])
        result_path.write_text(json.dumps(record, ensure_ascii=False, indent=4), encoding="utf-8")
        status = record.get("benchmark_status", "")
        if status == "pass":
            pass_count += 1
        elif status:
            fail_count += 1
    return pass_count, fail_count


def main():
    args = parse_args()
    log_step("Launching BigCodeBench baseline runner")

    if args.max_round < 1:
        raise ValueError("--max-round must be at least 1.")
    if args.min_round_before_stop > args.max_round:
        raise ValueError("--min-round-before-stop cannot be greater than --max-round.")

    api_key = args.api_key or os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        api_key = read_api_key()
    if not api_key:
        raise EnvironmentError("No API key provided. Set OPENAI_API_KEY or DEEPSEEK_API_KEY, pass -k/--api-key, or enter it when prompted.")

    output_dir = resolve_path(PROJECT_ROOT, args.output_dir)
    config_path = resolve_path(PROJECT_ROOT, args.config_path)
    samples_path = resolve_path(PROJECT_ROOT, args.samples_path) if args.samples_path else output_dir / "samples.jsonl"
    hard_task_ids_path = str(resolve_path(PROJECT_ROOT, args.hard_task_ids_path)) if args.hard_task_ids_path else None
    dataset_local_path = str(resolve_path(PROJECT_ROOT, args.dataset_local_path)) if args.dataset_local_path else None

    output_dir.mkdir(parents=True, exist_ok=True)
    prompt_template = load_prompt_template(config_path)

    if dataset_local_path:
        log_step(
            f"Loading local BigCodeBench dataset from {dataset_local_path} "
            f"split={args.split} subset={args.subset}"
        )
    else:
        log_step(
            f"Loading BigCodeBench dataset {args.dataset_name} revision={args.dataset_revision} "
            f"split={args.split} subset={args.subset}"
        )
    dataset = load_bigcodebench_dataset(
        dataset_name=args.dataset_name,
        revision=args.dataset_revision,
        prompt_split=args.split,
        subset=args.subset,
        limit=args.limit,
        hard_task_ids_path=hard_task_ids_path,
        local_path=dataset_local_path,
    )
    log_step(f"Loaded {len(dataset)} BigCodeBench task(s)")

    success_count = 0
    skipped_count = 0
    failed_count = 0
    run_usage = empty_usage()
    price_config = resolve_price_config(
        model_name=args.model_name,
        prompt_price_per_1m=args.prompt_price_per_1m,
        completion_price_per_1m=args.completion_price_per_1m,
        currency=args.cost_currency,
    )

    for index, record in enumerate(tqdm(dataset)):
        record_name = sanitize_task_id(record["task_id"])
        prompts_path = output_dir / f"{record_name}-config.json"
        result_path = output_dir / f"{record_name}.json"

        if args.resume and result_path.exists():
            skipped_count += 1
            log_step(f"Skipping task {record['task_id']} because {result_path} already exists")
            continue

        prompt_config = dict(prompt_template)
        prompt_config.update(record)
        prompts_path.write_text(json.dumps(prompt_config, ensure_ascii=False, indent=4), encoding="utf-8")

        try:
            debate = Debate(
                model_name=args.model_name,
                save_file_dir=str(output_dir),
                num_players=3,
                api_key=api_key,
                prompts_path=str(prompts_path),
                max_round=args.max_round,
                temperature=args.temperature,
                sleep_time=0,
                use_pid=args.use_pid,
                pid_config={
                    "kp": args.pid_kp,
                    "ki": args.pid_ki,
                    "kd": args.pid_kd,
                    "output_limit": args.pid_output_limit,
                    "integral_limit": args.pid_integral_limit,
                    "target_correctness": args.pid_target_correctness,
                    "target_executability": args.pid_target_executability,
                    "target_spec_coverage": args.pid_target_spec_coverage,
                    "target_edge_case_handling": args.pid_target_edge_case_handling,
                    "target_API_consistency": args.pid_target_api_consistency,
                    "target_code_clarity": args.pid_target_code_clarity,
                },
                min_round_before_stop=args.min_round_before_stop,
            )
            log_step(f"Running BigCodeBench debate for {record['task_id']} ({index + 1}/{len(dataset)})")
            debate.run()
            token_usage = debate.refresh_token_usage()
            debate.save_file_to_json(record_name)
            add_usage(run_usage, token_usage)
            item_cost = estimate_usage_cost(token_usage, price_config)
            log_step(
                f"Task {record['task_id']} token usage: total={token_usage['total_tokens']}, "
                f"prompt={token_usage['prompt_tokens']}, completion={token_usage['completion_tokens']}, "
                f"calls={token_usage['api_calls']}, "
                f"estimated_cost={item_cost['total_cost']:.6f} {item_cost['currency']}"
            )
            success_count += 1
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            failed_count += 1
            log_step(f"Task {record['task_id']} failed: {exc}")
            append_failure_log(
                str(output_dir),
                {
                    "task_id": record["task_id"],
                    "problem_id": record["problem_id"],
                    "entry_point": record.get("entry_point", ""),
                    "error_type": exc.__class__.__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                },
            )

    summary = {
        "dataset_name": args.dataset_name,
        "dataset_revision": args.dataset_revision,
        "dataset_local_path": dataset_local_path,
        "split": args.split,
        "subset": args.subset,
        "model_name": args.model_name,
        "success": success_count,
        "skipped": skipped_count,
        "failed": failed_count,
        "num_items": len(dataset),
        "samples_path": str(samples_path),
        "token_usage": run_usage,
        "pricing": price_config,
        "estimated_cost": estimate_usage_cost(run_usage, price_config),
    }
    (output_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=4), encoding="utf-8")
    run_cost = estimate_usage_cost(run_usage, price_config)
    log_step(
        f"Run token usage summary: total={run_usage['total_tokens']}, prompt={run_usage['prompt_tokens']}, "
        f"completion={run_usage['completion_tokens']}, calls={run_usage['api_calls']}, "
        f"estimated_cost={run_cost['total_cost']:.6f} {run_cost['currency']}"
    )
    export_samples(output_dir, samples_path)
    log_step(f"Exported BigCodeBench samples to {samples_path}")

    if args.run_evaluator:
        run_bigcodebench_evaluator(samples_path, args.split, args.subset, args.execution)
        eval_results_path = get_eval_results_path(samples_path)
        task_status = load_task_eval_status(eval_results_path)
        pass_count, fail_count = write_task_eval_status(output_dir, task_status)
        summary["eval_results_path"] = str(eval_results_path)
        summary["pass_count"] = pass_count
        summary["fail_count"] = fail_count
        summary["pass_rate"] = (pass_count / (pass_count + fail_count)) if (pass_count + fail_count) else 0.0
        (output_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=4), encoding="utf-8")
        log_step("BigCodeBench evaluator finished")
        log_step(f"Per-task evaluator status written back: pass={pass_count}, fail={fail_count}")
    else:
        log_step(
            "Generation finished. To evaluate locally, run:\n"
            f"{sys.executable} -m bigcodebench.sanitize --samples {samples_path} --calibrate\n"
            f"{sys.executable} -m bigcodebench.evaluate --split {args.split} --subset {args.subset} --execution {args.execution} --samples "
            f"{samples_path.with_name(f'{samples_path.stem}-sanitized-calibrated{samples_path.suffix}')}"
        )


if __name__ == "__main__":
    main()
