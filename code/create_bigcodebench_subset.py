import argparse
import ast
import json
import sys
from pathlib import Path

from datasets import load_from_disk

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from code.bigcodebench_dataset import resolve_hard_task_ids


def parse_args():
    parser = argparse.ArgumentParser(
        "", formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--dataset-local-path",
        default=str(Path("data") / "bigcodebench" / "v0.1.4"),
        help="Path to a local BigCodeBench dataset saved with datasets.save_to_disk()",
    )
    parser.add_argument(
        "--output-path",
        default=str(Path("data") / "bigcodebench" / "full_easy80_v0.1.4.jsonl"),
        help="Output JSONL path for the sampled subset",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=80,
        help="Number of tasks to keep",
    )
    return parser.parse_args()


def resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else Path.cwd() / path


def parse_lib_count(raw_libs: str) -> int:
    if not raw_libs:
        return 0
    try:
        value = ast.literal_eval(raw_libs)
    except (ValueError, SyntaxError):
        return 0
    if isinstance(value, list):
        return len(value)
    return 0


def complexity_score(record: dict) -> tuple:
    libs_count = parse_lib_count(str(record.get("libs", "")))
    prompt_words = len(str(record.get("instruct_prompt", "")).split())
    test_chars = len(str(record.get("test", "")))
    canonical_chars = len(str(record.get("canonical_solution", "")))
    score = (
        libs_count * 1000
        + prompt_words * 6
        + test_chars * 0.08
        + canonical_chars * 0.03
    )
    return (score, libs_count, prompt_words, test_chars, str(record["task_id"]))


def main():
    args = parse_args()
    dataset_path = resolve_path(args.dataset_local_path)
    output_path = resolve_path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dataset = load_from_disk(str(dataset_path))
    hard_task_ids = resolve_hard_task_ids()

    full_records = [dict(record) for record in dataset]
    non_hard_records = [record for record in full_records if str(record["task_id"]) not in hard_task_ids]
    ranked_records = sorted(non_hard_records, key=complexity_score)
    selected_records = ranked_records[: max(0, int(args.num_samples))]

    with output_path.open("w", encoding="utf-8") as handle:
        for record in selected_records:
            handle.write(json.dumps(record, ensure_ascii=False))
            handle.write("\n")

    summary = {
        "dataset_local_path": str(dataset_path),
        "output_path": str(output_path),
        "num_full_records": len(full_records),
        "num_non_hard_records": len(non_hard_records),
        "num_selected_records": len(selected_records),
        "selection_rule": (
            "Start from BigCodeBench full, exclude official hard tasks, "
            "rank by a lightweight complexity score using libs count, prompt length, "
            "test length, and canonical solution length, then keep the easiest records."
        ),
        "selected_task_ids": [str(record["task_id"]) for record in selected_records],
    }
    summary_path = output_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote {len(selected_records)} tasks to {output_path}")
    print(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
