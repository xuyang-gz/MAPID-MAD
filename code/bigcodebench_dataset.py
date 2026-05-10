import json
import os
from pathlib import Path

from datasets import load_dataset, load_from_disk


def sanitize_task_id(task_id: str) -> str:
    return str(task_id).replace("/", "__")


def load_bigcodebench_dataset(
    dataset_name: str | None,
    revision: str | None,
    prompt_split: str,
    subset: str,
    limit: int | None = None,
    hard_task_ids_path: str | None = None,
    local_path: str | None = None,
) -> list[dict]:
    dataset = load_local_or_remote_dataset(
        dataset_name=dataset_name,
        revision=revision,
        local_path=local_path,
    )
    records = [normalize_bigcodebench_record(record, prompt_split) for record in dataset]
    records = apply_subset_filter(records, subset, hard_task_ids_path)
    if limit is not None:
        records = records[: max(0, int(limit))]
    return records


def load_local_or_remote_dataset(
    dataset_name: str | None,
    revision: str | None,
    local_path: str | None = None,
):
    if local_path:
        return load_local_dataset(local_path)
    if not dataset_name or not revision:
        raise ValueError("dataset_name and revision are required when local_path is not provided.")
    return load_dataset(dataset_name, split=revision)


def load_local_dataset(local_path: str):
    path = Path(local_path)
    if not path.exists():
        raise FileNotFoundError(f"Local dataset path does not exist: {path}")

    if path.is_dir():
        try:
            return load_from_disk(str(path))
        except Exception as exc:
            raise ValueError(
                f"Unsupported local dataset directory: {path}. "
                "Expected a datasets.save_to_disk() directory."
            ) from exc

    suffix = path.suffix.lower()
    if suffix in {".jsonl", ".json"}:
        dataset_dict = load_dataset("json", data_files=str(path))
        return dataset_dict["train"]
    if suffix == ".parquet":
        dataset_dict = load_dataset("parquet", data_files=str(path))
        return dataset_dict["train"]
    if suffix == ".csv":
        dataset_dict = load_dataset("csv", data_files=str(path))
        return dataset_dict["train"]

    raise ValueError(
        f"Unsupported local dataset file type: {path}. "
        "Supported: .jsonl, .json, .parquet, .csv, or a datasets.save_to_disk() directory."
    )


def normalize_bigcodebench_record(record: dict, prompt_split: str) -> dict:
    prompt_key = "instruct_prompt" if prompt_split == "instruct" else "complete_prompt"
    return {
        "problem_id": str(record["task_id"]),
        "task_id": str(record["task_id"]),
        "source": record[prompt_key],
        "prompt_split": prompt_split,
        "complete_prompt": record.get("complete_prompt", ""),
        "instruct_prompt": record.get("instruct_prompt", ""),
        "code_prompt": record.get("code_prompt", ""),
        "entry_point": record.get("entry_point", ""),
        "test": record.get("test", ""),
        "canonical_solution": record.get("canonical_solution", ""),
        "reference": record.get("canonical_solution", ""),
        "doc_struct": record.get("doc_struct"),
        "libs": record.get("libs"),
        "subset": record.get("subset", ""),
        "difficulty": record.get("difficulty", ""),
        "split": record.get("split", ""),
        "base_translation": "",
        "src_lng": "BigCodeBench",
        "tgt_lng": "Python",
    }


def apply_subset_filter(records: list[dict], subset: str, hard_task_ids_path: str | None = None) -> list[dict]:
    if subset == "full":
        return records

    for field_name in ("subset", "difficulty", "split"):
        hard_records = [record for record in records if str(record.get(field_name, "")).lower() == "hard"]
        if hard_records:
            return hard_records

    hard_task_ids = resolve_hard_task_ids(hard_task_ids_path)
    if hard_task_ids:
        hard_records = [record for record in records if record["task_id"] in hard_task_ids]
        if hard_records:
            return hard_records

    raise ValueError(
        "Unable to resolve the official BigCodeBench hard subset from the loaded dataset. "
        "Pass --hard-task-ids-path explicitly or make sure the official hard-subset cache "
        "is available locally."
    )


def load_hard_task_ids(path: str) -> set[str]:
    raw_text = Path(path).read_text(encoding="utf-8").strip()
    if not raw_text:
        return set()

    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError:
        return {line.strip() for line in raw_text.splitlines() if line.strip()}

    if isinstance(payload, list):
        return {str(item) for item in payload}
    if isinstance(payload, dict):
        if "task_ids" in payload and isinstance(payload["task_ids"], list):
            return {str(item) for item in payload["task_ids"]}
        return {str(key) for key, value in payload.items() if value}
    raise ValueError(f"Unsupported hard-task id payload in {path}.")


def resolve_hard_task_ids(explicit_path: str | None = None) -> set[str]:
    if explicit_path:
        return load_hard_task_ids(explicit_path)

    for candidate in get_default_hard_task_id_sources():
        if candidate.exists():
            return load_hard_task_ids_from_jsonl(candidate)

    return set()


def get_default_hard_task_id_sources() -> list[Path]:
    candidates: list[Path] = []

    local_appdata = os.environ.get("LOCALAPPDATA")
    if local_appdata:
        candidates.append(
            Path(local_appdata) / "bigcodebench" / "bigcodebench" / "Cache" / "BigCodeBench-Hard-v0.1.4.jsonl"
        )

    user_profile = os.environ.get("USERPROFILE")
    if user_profile:
        hf_cache_root = (
            Path(user_profile)
            / ".cache"
            / "huggingface"
            / "hub"
            / "datasets--bigcode--bigcodebench-hard"
            / "snapshots"
        )
        if hf_cache_root.exists():
            for snapshot_dir in hf_cache_root.iterdir():
                if snapshot_dir.is_dir():
                    candidates.append(snapshot_dir / "data" / "v0.1.4-00000-of-00001.parquet")
                    candidates.append(snapshot_dir / "data" / "v0.1.4_hf-00000-of-00001.parquet")

    return candidates


def load_hard_task_ids_from_jsonl(path: Path) -> set[str]:
    if path.suffix.lower() == ".parquet":
        dataset_dict = load_dataset("parquet", data_files=str(path))
        return {str(record["task_id"]) for record in dataset_dict["train"]}

    task_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            task_id = payload.get("task_id")
            if task_id:
                task_ids.add(str(task_id))
    return task_ids
