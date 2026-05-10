DEFAULT_PRICE_PER_1M = {
    "deepseek-chat": {
        "prompt": 0.0,
        "completion": 0.0,
        "currency": "USD",
        "estimated": True,
    },
    "deepseek-reasoner": {
        "prompt": 0.0,
        "completion": 0.0,
        "currency": "USD",
        "estimated": True,
    },
    "gpt-4": {
        "prompt": 0.0,
        "completion": 0.0,
        "currency": "USD",
        "estimated": True,
    },
    "gpt-4-0314": {
        "prompt": 0.0,
        "completion": 0.0,
        "currency": "USD",
        "estimated": True,
    },
    "gpt-3.5-turbo": {
        "prompt": 0.0,
        "completion": 0.0,
        "currency": "USD",
        "estimated": True,
    },
}


def empty_usage() -> dict:
    return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "api_calls": 0}


def add_usage(total: dict, usage: dict) -> None:
    for key in total:
        total[key] += int(usage.get(key, 0) or 0)


def resolve_price_config(
    model_name: str,
    prompt_price_per_1m: float | None = None,
    completion_price_per_1m: float | None = None,
    currency: str = "USD",
) -> dict:
    base = DEFAULT_PRICE_PER_1M.get(
        model_name,
        {"prompt": 0.0, "completion": 0.0, "currency": currency, "estimated": True},
    )
    prompt_price = base["prompt"] if prompt_price_per_1m is None else float(prompt_price_per_1m)
    completion_price = base["completion"] if completion_price_per_1m is None else float(completion_price_per_1m)
    return {
        "prompt_price_per_1m": prompt_price,
        "completion_price_per_1m": completion_price,
        "currency": currency or base.get("currency", "USD"),
        "estimated": bool(base.get("estimated", True)),
    }


def estimate_usage_cost(usage: dict, price_config: dict) -> dict:
    prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(usage.get("completion_tokens", 0) or 0)
    prompt_cost = (prompt_tokens / 1_000_000.0) * float(price_config["prompt_price_per_1m"])
    completion_cost = (completion_tokens / 1_000_000.0) * float(price_config["completion_price_per_1m"])
    total_cost = prompt_cost + completion_cost
    return {
        "prompt_cost": prompt_cost,
        "completion_cost": completion_cost,
        "total_cost": total_cost,
        "currency": price_config["currency"],
        "estimated": bool(price_config.get("estimated", True)),
    }
