from copy import deepcopy


PROTOCOL_PRESETS = {
    "math": {
        "dimension_targets": {
            "reasoning_steps": 9.0,
            "mathematical_symbol_accuracy": 9.2,
            "consensus_formation_threshold": 8.8,
            "answer_completeness": 8.8,
            "domain_knowledge_activation_range": 8.4,
            "abstraction_level": 8.2,
        },
        "dimension_labels": {
            "reasoning_steps": "Reasoning Steps",
            "mathematical_symbol_accuracy": "Mathematical Symbol Accuracy",
            "consensus_formation_threshold": "Consensus Formation Threshold",
            "answer_completeness": "Answer Completeness",
            "domain_knowledge_activation_range": "Domain Knowledge Activation Range",
            "abstraction_level": "Abstraction Level",
        },
        "role_expectations": {
            "Affirmative side": (
                "Act as a committed advocate for your proposed mathematical answer. "
                "Defend it with explicit derivations and challenge the opponent's weak steps directly."
            ),
            "Negative side": (
                "Act as a critical challenger. Expose flaws in the opponent's derivation, "
                "offer a stronger alternative, and justify why your answer is preferable."
            ),
            "Moderator": (
                "Act as a neutral evaluator and synthesizer. Score both sides consistently, "
                "then deliver a mathematically grounded final assessment."
            ),
            "Judge": (
                "Act as a neutral evaluator and synthesizer. Resolve unresolved cases with a clear "
                "and mathematically grounded final assessment."
            ),
        },
        "default_profile": {
            "reasoning_steps": 5,
            "symbol_checks": 2,
            "consensus_threshold": "supermajority",
            "answer_completeness_mode": "derivation plus concise final answer",
            "domain_lenses": 2,
            "abstraction_mode": "balanced",
            "min_words": 120,
            "max_words": 220,
            "stance_requirement": "State your current final answer clearly.",
            "role_requirement": "",
            "revision_mode": "targeted revision",
            "math_requirements": [],
            "mandatory_rules": [],
        },
    },
    "translation": {
        "dimension_targets": {
            "argument_depth": 8.8,
            "evidence_density": 8.4,
            "stance_clarity": 9.0,
            "argument_coverage": 8.8,
            "length_discipline": 8.2,
            "role_consistency": 8.6,
        },
        "dimension_labels": {
            "argument_depth": "Argument Depth",
            "evidence_density": "Evidence Density",
            "stance_clarity": "Stance Clarity",
            "argument_coverage": "Argument Coverage",
            "length_discipline": "Length Discipline",
            "role_consistency": "Role Consistency",
        },
        "role_expectations": {
            "Affirmative side": (
                "Act as a committed advocate for your current translation candidate. "
                "Defend its semantics, register, and contextual fit explicitly."
            ),
            "Negative side": (
                "Act as a critical challenger. Identify the strongest translation risk, "
                "propose a better candidate, and justify the change concretely."
            ),
            "Moderator": (
                "Act as a neutral translation evaluator. Score both sides consistently, "
                "then decide whether one translation is already clearly preferable."
            ),
            "Judge": (
                "Act as a neutral translation evaluator. Resolve unresolved cases with one clear "
                "final translation and an explicit comparison of the competing arguments."
            ),
        },
        "default_profile": {
            "analysis_steps": 3,
            "evidence_items": 2,
            "coverage_items": 2,
            "length_mode": "balanced",
            "min_words": 90,
            "max_words": 180,
            "stance_requirement": "State one exact translation candidate clearly.",
            "role_requirement": "",
            "revision_mode": "targeted revision",
            "mandatory_rules": [],
        },
    },
    "code": {
        "dimension_targets": {
            "correctness": 9.2,
            "executability": 9.0,
            "spec_coverage": 8.8,
            "edge_case_handling": 8.6,
            "API_consistency": 8.8,
            "code_clarity": 8.0,
        },
        "dimension_labels": {
            "correctness": "Correctness",
            "executability": "Executability",
            "spec_coverage": "Spec Coverage",
            "edge_case_handling": "Edge Case Handling",
            "API_consistency": "API Consistency",
            "code_clarity": "Code Clarity",
        },
        "role_expectations": {
            "Affirmative side": (
                "Act as a committed advocate for your current code solution. "
                "Defend its correctness, interface choices, and implementation details explicitly."
            ),
            "Negative side": (
                "Act as a critical challenger. Identify concrete failure modes, missing requirements, "
                "or API mismatches, then propose a stronger solution."
            ),
            "Moderator": (
                "Act as a neutral code evaluator. Score both sides consistently, then decide whether "
                "one solution is clearly more likely to pass BigCodeBench."
            ),
            "Judge": (
                "Act as a neutral code evaluator. Resolve unresolved cases with one final Python solution "
                "and a concrete comparison of the competing implementations."
            ),
        },
            "default_profile": {
                "control_state": {
                    "critique_intensity": 0.22,
                    "revision_magnitude": 0.12,
                    "evidence_requirement": 0.82,
                    "consensus_threshold": 0.74,
                    "reasoning_budget": 0.24,
                    "risk_sensitivity": 0.86,
                },
                "review_points": 3,
                "coverage_points": 2,
                "edge_case_points": 1,
            "clarity_mode": "balanced",
            "min_words": 90,
            "max_words": 180,
            "stance_requirement": "State one final code strategy clearly.",
            "role_requirement": "",
            "revision_mode": "targeted code revision",
            "mandatory_rules": [],
        },
    },
}


def resolve_protocol_mode(payload: dict | None) -> str:
    if isinstance(payload, dict):
        explicit_mode = str(payload.get("protocol_mode", "") or "").strip().lower()
        if explicit_mode in PROTOCOL_PRESETS:
            return explicit_mode
        if payload.get("canonical_solution") or payload.get("code_prompt") or payload.get("test"):
            return "code"
        if payload.get("entry_point") or payload.get("test"):
            return "math"
        if payload.get("reference_solution") or payload.get("gold_answer"):
            return "math"
    return "translation"


def get_protocol_preset(mode: str) -> dict:
    resolved_mode = mode if mode in PROTOCOL_PRESETS else "translation"
    preset = PROTOCOL_PRESETS[resolved_mode]
    return {
        "mode": resolved_mode,
        "dimension_targets": dict(preset["dimension_targets"]),
        "dimension_labels": dict(preset["dimension_labels"]),
        "role_expectations": dict(preset["role_expectations"]),
        "default_profile": deepcopy(preset["default_profile"]),
    }


def default_dimension_scores(dimensions: dict | list | tuple) -> dict:
    if isinstance(dimensions, dict):
        keys = dimensions.keys()
    else:
        keys = dimensions
    return {key: 0.0 for key in keys}


def normalize_dimension_scores(raw_scores: dict | None, dimensions: dict | list | tuple) -> dict:
    scores = default_dimension_scores(dimensions)
    if isinstance(raw_scores, dict):
        for key in scores:
            value = raw_scores.get(key, 0.0)
            try:
                scores[key] = float(value)
            except (TypeError, ValueError):
                scores[key] = 0.0
    return scores


def mean_dimension_score(scores: dict) -> float:
    if not scores:
        return 0.0
    return sum(float(value) for value in scores.values()) / len(scores)


def default_protocol_profile(mode: str) -> dict:
    return get_protocol_preset(mode)["default_profile"]


def copy_protocol_profile(profile: dict) -> dict:
    return deepcopy(profile)
