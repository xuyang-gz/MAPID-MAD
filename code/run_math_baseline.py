import argparse
import json
import os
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

from code.debate4tran import Debate, append_failure_log, log_step, read_api_key
from code.math_dataset import build_math_dataset, save_dataset_jsonl
from code.utils.usage_pricing import add_usage, empty_usage, estimate_usage_cost, resolve_price_config


def parse_args():
    parser = argparse.ArgumentParser("", formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    default_problems = os.path.join("data", "MATH", "problems.txt")
    default_solutions = os.path.join("data", "MATH", "solutions.txt")
    default_dataset = os.path.join("data", "MATH", "math_dataset.jsonl")
    default_output = os.path.join("results", "math_baseline")
    default_config = os.path.join("code", "utils", "config4math.json")

    parser.add_argument("--problems-file", type=str, default=default_problems, help="Path to problems.txt")
    parser.add_argument("--solutions-file", type=str, default=default_solutions, help="Path to solutions.txt")
    parser.add_argument("--dataset-file", type=str, default=default_dataset, help="Path to generated JSONL dataset")
    parser.add_argument("--output-dir", type=str, default=default_output, help="Output directory for debate results")
    parser.add_argument("--config-path", type=str, default=default_config, help="Prompt config JSON for MATH")
    parser.add_argument("-k", "--api-key", type=str, default=None, help="OpenAI or DeepSeek API key")
    parser.add_argument("-m", "--model-name", type=str, default="deepseek-reasoner", help="Model name")
    parser.add_argument("-t", "--temperature", type=float, default=0, help="Sampling temperature")
    parser.add_argument("--max-round", type=int, default=3, help="Maximum debate rounds")
    parser.add_argument("--use-pid", action="store_true", help="Enable PID-based debate control")
    parser.add_argument("--pid-kp", type=float, default=0.2, help="PID proportional gain")
    parser.add_argument("--pid-ki", type=float, default=0.02, help="PID integral gain")
    parser.add_argument("--pid-kd", type=float, default=0.1, help="PID derivative gain")
    parser.add_argument("--pid-output-limit", type=float, default=1.2, help="Absolute cap of PID control output")
    parser.add_argument("--pid-integral-limit", type=float, default=4.0, help="Absolute cap of PID integral state")
    parser.add_argument("--pid-target-reasoning-steps", type=float, default=9.0, help="Target score for reasoning steps")
    parser.add_argument("--pid-target-mathematical-symbol-accuracy", type=float, default=9.2, help="Target score for mathematical symbol accuracy")
    parser.add_argument("--pid-target-consensus-formation-threshold", type=float, default=8.8, help="Target score for consensus formation threshold")
    parser.add_argument("--pid-target-answer-completeness", type=float, default=8.8, help="Target score for answer completeness")
    parser.add_argument("--pid-target-domain-knowledge-activation-range", type=float, default=8.4, help="Target score for domain knowledge activation range")
    parser.add_argument("--pid-target-abstraction-level", type=float, default=8.2, help="Target score for abstraction level")
    parser.add_argument("--reasoning-step-target", type=int, default=5, help="Target number of explicit reasoning steps")
    parser.add_argument("--min-round-before-stop", type=int, default=3, help="Minimum debate rounds before moderator can end the debate")
    parser.add_argument("--resume", action="store_true", help="Skip items whose result JSON already exists")
    parser.add_argument("--prompt-price-per-1m", type=float, default=None, help="Override prompt token price per 1M tokens")
    parser.add_argument("--completion-price-per-1m", type=float, default=None, help="Override completion token price per 1M tokens")
    parser.add_argument("--cost-currency", type=str, default="USD", help="Currency label for estimated cost")

    return parser.parse_args()


def resolve_path(project_root: str, path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(project_root, path)


def load_prompt_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def main():
    args = parse_args()
    log_step("Launching MATH baseline runner")

    if args.max_round < 1:
        raise ValueError("--max-round must be at least 1.")
    if args.min_round_before_stop > args.max_round:
        raise ValueError("--min-round-before-stop cannot be greater than --max-round.")

    current_script_path = os.path.abspath(__file__)
    project_root = os.path.dirname(os.path.dirname(current_script_path))

    problems_file = resolve_path(project_root, args.problems_file)
    solutions_file = resolve_path(project_root, args.solutions_file)
    dataset_file = resolve_path(project_root, args.dataset_file)
    output_dir = resolve_path(project_root, args.output_dir)
    config_path = resolve_path(project_root, args.config_path)

    api_key = args.api_key or os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        api_key = read_api_key()
    if not api_key:
        raise EnvironmentError("No API key provided. Set OPENAI_API_KEY or DEEPSEEK_API_KEY, pass -k/--api-key, or enter it when prompted.")

    log_step(f"Parsing MATH data from {problems_file} and {solutions_file}")
    dataset = build_math_dataset(problems_file, solutions_file)
    save_dataset_jsonl(dataset, dataset_file)
    log_step(f"Saved parsed dataset to {dataset_file}")

    os.makedirs(output_dir, exist_ok=True)
    log_step(f"Using output directory {output_dir}")

    prompt_template = load_prompt_config(config_path)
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
        record_name = str(record["problem_id"])
        result_path = os.path.join(output_dir, f"{record_name}.json")
        prompts_path = os.path.join(output_dir, f"{record_name}-config.json")

        if args.resume and os.path.exists(result_path):
            skipped_count += 1
            log_step(f"Skipping problem {record_name} because {result_path} already exists")
            continue

        prompt_config = dict(prompt_template)
        prompt_config.update(
            {
                "source": record["problem"],
                "reference": record["gold_answer"],
                "reference_solution": record["solution"],
                "gold_answer": record["gold_answer"],
                "problem_id": record["problem_id"],
                "category": record["category"],
                "preview": record["preview"],
            }
        )

        with open(prompts_path, "w", encoding="utf-8") as handle:
            json.dump(prompt_config, handle, ensure_ascii=False, indent=4)

        try:
            debate = Debate(
                model_name=args.model_name,
                save_file_dir=output_dir,
                num_players=3,
                api_key=api_key,
                prompts_path=prompts_path,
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
                    "target_reasoning_steps": args.pid_target_reasoning_steps,
                    "target_mathematical_symbol_accuracy": args.pid_target_mathematical_symbol_accuracy,
                    "target_consensus_formation_threshold": args.pid_target_consensus_formation_threshold,
                    "target_answer_completeness": args.pid_target_answer_completeness,
                    "target_domain_knowledge_activation_range": args.pid_target_domain_knowledge_activation_range,
                    "target_abstraction_level": args.pid_target_abstraction_level,
                    "reasoning_step_target": args.reasoning_step_target,
                },
                min_round_before_stop=args.min_round_before_stop,
            )
            log_step(f"Running MATH debate for problem {record_name} ({index + 1}/{len(dataset)})")
            debate.run()
            token_usage = debate.refresh_token_usage()
            debate.save_file_to_json(record_name)
            add_usage(run_usage, token_usage)
            item_cost = estimate_usage_cost(token_usage, price_config)
            log_step(
                f"Problem {record_name} token usage: total={token_usage['total_tokens']}, "
                f"prompt={token_usage['prompt_tokens']}, completion={token_usage['completion_tokens']}, "
                f"calls={token_usage['api_calls']}, "
                f"estimated_cost={item_cost['total_cost']:.6f} {item_cost['currency']}"
            )
            success_count += 1
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            failed_count += 1
            log_step(f"Problem {record_name} failed: {exc}")
            append_failure_log(
                output_dir,
                {
                    "problem_id": record["problem_id"],
                    "category": record["category"],
                    "problem": record["problem"],
                    "gold_answer": record["gold_answer"],
                    "error_type": exc.__class__.__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                },
            )

    summary = {
        "model_name": args.model_name,
        "pid_enabled": args.use_pid,
        "max_round": args.max_round,
        "min_round_before_stop": args.min_round_before_stop,
        "reasoning_step_target": args.reasoning_step_target,
        "num_items": len(dataset),
        "success": success_count,
        "skipped": skipped_count,
        "failed": failed_count,
        "token_usage": run_usage,
        "pricing": price_config,
        "estimated_cost": estimate_usage_cost(run_usage, price_config),
    }
    summary_path = os.path.join(output_dir, "run_summary.json")
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=4)
    run_cost = estimate_usage_cost(run_usage, price_config)
    log_step(
        f"Run token usage summary: total={run_usage['total_tokens']}, prompt={run_usage['prompt_tokens']}, "
        f"completion={run_usage['completion_tokens']}, calls={run_usage['api_calls']}, "
        f"estimated_cost={run_cost['total_cost']:.6f} {run_cost['currency']}"
    )
    log_step(f"Saved run summary to {summary_path}")
    log_step(
        f"All MATH debate tasks completed: success={success_count}, skipped={skipped_count}, failed={failed_count}"
    )


if __name__ == "__main__":
    main()
