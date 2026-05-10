import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from code.math_dataset import extract_prediction_answer, normalize_answer


def parse_args():
    parser = argparse.ArgumentParser("", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--results-dir", type=str, required=True, help="Directory containing MATH result JSON files")
    return parser.parse_args()


def iter_result_files(results_dir: Path):
    for path in sorted(results_dir.glob("*.json")):
        if not path.name.endswith("-config.json"):
            yield path


def main():
    args = parse_args()
    results_dir = Path(args.results_dir)
    if not results_dir.exists():
        raise FileNotFoundError(f"Results directory does not exist: {results_dir}")

    total = 0
    correct = 0
    missing_gold = 0

    for path in iter_result_files(results_dir):
        record = json.loads(path.read_text(encoding="utf-8"))
        gold_raw = record.get("gold_answer", "") or record.get("reference", "")
        pred_raw = extract_prediction_answer(record)
        gold = normalize_answer(gold_raw)
        pred = normalize_answer(pred_raw)

        if not gold:
            missing_gold += 1
            continue

        total += 1
        if pred == gold:
            correct += 1

    accuracy = 0.0 if total == 0 else correct / total
    print(json.dumps(
        {
            "results_dir": str(results_dir),
            "evaluated": total,
            "correct": correct,
            "accuracy": round(accuracy, 6),
            "missing_gold": missing_gold,
        },
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
