import argparse
import json
import re
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser("", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--results-dir", type=str, required=True, help="Directory containing per-task debate JSON files")
    parser.add_argument("--output-path", type=str, required=True, help="Path to output BigCodeBench samples jsonl")
    return parser.parse_args()


def iter_result_files(results_dir: Path):
    for path in sorted(results_dir.glob("*.json")):
        if not path.name.endswith("-config.json") and path.name != "run_summary.json":
            yield path


def strip_code_fences(text: str) -> str:
    value = (text or "").strip()
    if value.startswith("```"):
        value = re.sub(r"^```[a-zA-Z0-9_+-]*\s*", "", value)
        value = re.sub(r"\s*```$", "", value)
    return value.strip()


def main():
    args = parse_args()
    results_dir = Path(args.results_dir)
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as handle:
        for path in iter_result_files(results_dir):
            record = json.loads(path.read_text(encoding="utf-8"))
            raw_solution = record.get("debate_translation", "") or record.get("base_translation", "")
            solution = strip_code_fences(raw_solution)
            sample = {
                "task_id": record["task_id"],
                "solution": solution,
                "raw_solution": raw_solution,
            }
            handle.write(json.dumps(sample, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
