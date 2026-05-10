import json
import re
from pathlib import Path


SEPARATOR_PATTERN = re.compile(r"\n={20,}\n", re.MULTILINE)
HEADER_PATTERN = re.compile(r"题目\s*(\d+).*?题型:\s*(.+)$")
BOXED_PATTERN = re.compile(r"\\boxed\s*{")


def split_blocks(text: str) -> list[str]:
    return [block.strip() for block in SEPARATOR_PATTERN.split(text.strip()) if block.strip()]


def parse_header(header_line: str) -> tuple[int, str]:
    match = HEADER_PATTERN.search(header_line.strip())
    if not match:
        raise ValueError(f"Unrecognized MATH header: {header_line!r}")
    return int(match.group(1)), match.group(2).strip()


def parse_problems_file(path: str | Path) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8")
    records = []
    for block in split_blocks(text):
        lines = block.splitlines()
        header = lines[0].strip()
        problem_id, category = parse_header(header)
        problem = "\n".join(line.rstrip() for line in lines[1:]).strip()
        if not problem:
            raise ValueError(f"Problem {problem_id} is empty.")
        records.append(
            {
                "problem_id": problem_id,
                "category": category,
                "problem": problem,
            }
        )
    return records


def parse_solutions_file(path: str | Path) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8")
    records = []
    for block in split_blocks(text):
        lines = block.splitlines()
        header = lines[0].strip()
        problem_id, category = parse_header(header)

        solution_start = None
        preview = ""
        for index, line in enumerate(lines[1:], start=1):
            stripped = line.strip()
            if stripped.startswith("问题预览:"):
                preview = stripped.split(":", 1)[1].strip()
                continue
            if stripped == "答案:":
                solution_start = index + 1
                break

        if solution_start is None:
            raise ValueError(f"Solution block {problem_id} is missing an answer section.")

        solution = "\n".join(line.rstrip() for line in lines[solution_start:]).strip()
        if not solution:
            raise ValueError(f"Solution {problem_id} is empty.")

        records.append(
            {
                "problem_id": problem_id,
                "category": category,
                "preview": preview,
                "solution": solution,
                "gold_answer": extract_boxed_answer(solution),
            }
        )
    return records


def extract_boxed_answer(solution: str) -> str:
    matches = []
    for match in BOXED_PATTERN.finditer(solution):
        start = match.end()
        depth = 1
        cursor = start
        while cursor < len(solution) and depth > 0:
            char = solution[cursor]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
            cursor += 1
        if depth == 0:
            matches.append(solution[start:cursor - 1].strip())

    if matches:
        return matches[-1]

    lines = [line.strip() for line in solution.splitlines() if line.strip()]
    if not lines:
        return ""

    last_line = lines[-1]
    if "=" in last_line:
        return last_line.rsplit("=", 1)[-1].strip().strip(".")
    return last_line.strip(".")


def build_math_dataset(problems_path: str | Path, solutions_path: str | Path) -> list[dict]:
    problems = parse_problems_file(problems_path)
    solutions = parse_solutions_file(solutions_path)

    if len(problems) != len(solutions):
        raise ValueError(f"Problem count {len(problems)} does not match solution count {len(solutions)}.")

    dataset = []
    for problem, solution in zip(problems, solutions):
        if problem["problem_id"] != solution["problem_id"]:
            raise ValueError(
                f"Mismatched ids: problem {problem['problem_id']} vs solution {solution['problem_id']}."
            )
        dataset.append(
            {
                "problem_id": problem["problem_id"],
                "category": problem["category"],
                "problem": problem["problem"],
                "solution": solution["solution"],
                "gold_answer": solution["gold_answer"],
                "preview": solution["preview"],
            }
        )
    return dataset


def save_dataset_jsonl(dataset: list[dict], output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in dataset:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_dataset_jsonl(path: str | Path) -> list[dict]:
    records = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def unwrap_latex_text(text: str) -> str:
    text = re.sub(r"\\boxed\s*{", "{", text)
    text = re.sub(r"\\text\s*{([^{}]*)}", r"\1", text)
    text = text.replace("\\left", "").replace("\\right", "")
    text = text.replace("$", "")
    return text


def strip_outer_braces(text: str) -> str:
    value = text.strip()
    while value.startswith("{") and value.endswith("}"):
        inner = value[1:-1].strip()
        if inner.count("{") != inner.count("}"):
            break
        value = inner
    return value


def normalize_answer(text: str) -> str:
    value = unwrap_latex_text(text or "")
    value = strip_outer_braces(value)
    value = value.replace("\n", " ").strip().rstrip(".")
    value = re.sub(r"\s+", " ", value)
    return value.lower()


def extract_prediction_answer(result: dict) -> str:
    candidates = [
        result.get("debate_translation", ""),
        result.get("Reason", ""),
        result.get("base_translation", ""),
    ]
    for candidate in candidates:
        boxed = extract_boxed_answer(candidate)
        if boxed:
            return boxed

        match = re.search(r"final answer\s*[:：]\s*(.+)$", candidate, re.IGNORECASE | re.MULTILINE)
        if match:
            return match.group(1).strip()

        stripped = candidate.strip()
        if stripped:
            return stripped
    return ""
