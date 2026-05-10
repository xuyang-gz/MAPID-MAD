import argparse
import json
import math
import re
from difflib import SequenceMatcher
from pathlib import Path
from statistics import mean, pstdev


DIMENSIONS = [
    "reasoning_steps",
    "mathematical_symbol_accuracy",
    "consensus_formation_threshold",
    "answer_completeness",
    "domain_knowledge_activation_range",
    "abstraction_level",
]

DEFAULT_DIMENSION_TARGETS = {
    "reasoning_steps": 9.0,
    "mathematical_symbol_accuracy": 9.2,
    "consensus_formation_threshold": 8.8,
    "answer_completeness": 8.8,
    "domain_knowledge_activation_range": 8.4,
    "abstraction_level": 8.2,
    "correctness": 9.2,
    "executability": 9.0,
    "spec_coverage": 8.8,
    "edge_case_handling": 8.6,
    "API_consistency": 8.8,
    "code_clarity": 8.0,
}


def normalize_text(text: str) -> str:
    text = (text or "").strip().lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def text_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, normalize_text(a), normalize_text(b)).ratio()


def load_run_directory(directory: Path) -> dict:
    records = {}
    for path in sorted(directory.glob("*.json")):
        if path.name.endswith("-config.json"):
            continue
        with path.open("r", encoding="utf-8") as handle:
            records[path.stem] = json.load(handle)
    return records


def infer_dimensions(*record_groups: dict) -> list[str]:
    for group in record_groups:
        for record in group.values():
            dimensions = record.get("protocol_dimensions", [])
            if dimensions:
                return list(dimensions)
            round_metrics = record.get("round_metrics", [])
            if round_metrics:
                for key in ("affirmative_dimension_scores", "negative_dimension_scores"):
                    scores = round_metrics[0].get(key, {})
                    if scores:
                        return list(scores.keys())
    return list(DIMENSIONS)


def first_round_reaching_target(round_metrics: list, target_score: float) -> float:
    for metric in round_metrics:
        best_score = max(metric.get("affirmative_score", 0.0), metric.get("negative_score", 0.0))
        if best_score >= target_score:
            return float(metric.get("round", 0))
    return math.inf


def first_round_reaching_dimension_target(round_metrics: list, targets: dict, dimension: str) -> float:
    target = float(targets[dimension])
    for metric in round_metrics:
        aff_scores = metric.get("affirmative_dimension_scores", {})
        neg_scores = metric.get("negative_dimension_scores", {})
        best_score = max(float(aff_scores.get(dimension, 0.0)), float(neg_scores.get(dimension, 0.0)))
        if best_score >= target:
            return float(metric.get("round", 0))
    return math.inf


def confidence_stats(round_metrics: list) -> tuple[float, float]:
    trace = [float(metric.get("confidence", 0.0)) for metric in round_metrics]
    if len(trace) <= 1:
        return 0.0, 0.0
    deltas = [abs(curr - prev) for prev, curr in zip(trace, trace[1:])]
    return pstdev(trace), mean(deltas)


def score_gap_stats(round_metrics: list, target_score: float) -> tuple[float, float]:
    if not round_metrics:
        return 0.0, 0.0
    gaps = [
        abs(target_score - max(metric.get("affirmative_score", 0.0), metric.get("negative_score", 0.0)))
        for metric in round_metrics
    ]
    return mean(gaps), gaps[-1]


def dimension_gap_stats(round_metrics: list, targets: dict, dimensions: list[str]) -> dict:
    if not round_metrics:
        return {
            dimension: {"mean_gap": 0.0, "final_gap": 0.0}
            for dimension in dimensions
        }

    result = {}
    for dimension in dimensions:
        target = float(targets[dimension])
        gaps = []
        for metric in round_metrics:
            aff_scores = metric.get("affirmative_dimension_scores", {})
            neg_scores = metric.get("negative_dimension_scores", {})
            best_score = max(float(aff_scores.get(dimension, 0.0)), float(neg_scores.get(dimension, 0.0)))
            gaps.append(abs(target - best_score))
        result[dimension] = {
            "mean_gap": mean(gaps),
            "final_gap": gaps[-1],
        }
    return result


def dimension_stability_stats(round_metrics: list, dimensions: list[str]) -> dict:
    stats = {}
    for dimension in dimensions:
        trace = []
        for metric in round_metrics:
            aff_scores = metric.get("affirmative_dimension_scores", {})
            neg_scores = metric.get("negative_dimension_scores", {})
            trace.append(max(float(aff_scores.get(dimension, 0.0)), float(neg_scores.get(dimension, 0.0))))
        if len(trace) <= 1:
            stats[dimension] = {"std": 0.0, "step_delta": 0.0}
            continue
        deltas = [abs(curr - prev) for prev, curr in zip(trace, trace[1:])]
        stats[dimension] = {"std": pstdev(trace), "step_delta": mean(deltas)}
    return stats


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2 or len(ys) < 2:
        return 0.0
    mean_x = mean(xs)
    mean_y = mean(ys)
    std_x = math.sqrt(mean([(x - mean_x) ** 2 for x in xs]))
    std_y = math.sqrt(mean([(y - mean_y) ** 2 for y in ys]))
    if std_x == 0 or std_y == 0:
        return 0.0
    cov = mean([(x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)])
    return cov / (std_x * std_y)


def temperature_stats(round_metrics: list, target_score: float) -> tuple[float, float, float]:
    if not round_metrics:
        return 0.0, 0.0, 0.0
    avg_temps = [
        (float(metric.get("affirmative_temperature", 0.0)) + float(metric.get("negative_temperature", 0.0))) / 2
        for metric in round_metrics
    ]
    gaps = [
        abs(target_score - max(metric.get("affirmative_score", 0.0), metric.get("negative_score", 0.0)))
        for metric in round_metrics
    ]
    mean_delta = 0.0 if len(avg_temps) == 1 else mean(abs(curr - prev) for prev, curr in zip(avg_temps, avg_temps[1:]))
    temp_range = max(avg_temps) - min(avg_temps)
    responsiveness = pearson(gaps, avg_temps)
    return mean_delta, temp_range, responsiveness


def dimension_target_summary(round_metrics: list, targets: dict, dimensions: list[str]) -> dict:
    summary = {}
    for dimension in dimensions:
        reached_round = first_round_reaching_dimension_target(round_metrics, targets, dimension)
        summary[dimension] = {
            "reached": math.isfinite(reached_round),
            "round": reached_round if math.isfinite(reached_round) else None,
        }
    return summary


def protocol_output_stats(record: dict) -> dict:
    final_stance_statement = record.get("final_stance_statement", "") or record.get("Final Stance Statement", "")
    coverage_assessment = record.get("coverage_assessment", "") or record.get("Coverage Assessment", "")
    return {
        "has_final_stance_statement": bool(final_stance_statement.strip()),
        "has_coverage_assessment": bool(coverage_assessment.strip()),
        "stance_statement_similarity": text_similarity(final_stance_statement, record.get("debate_translation", "")),
        "coverage_mentions_both_sides": (
            ("affirmative" in final_stance_statement.lower() or "negative" in final_stance_statement.lower())
            or ("both sides" in coverage_assessment.lower())
            or ("affirmative" in coverage_assessment.lower() and "negative" in coverage_assessment.lower())
        ),
    }


def summarize_group(records: dict, target_score: float, dimension_targets: dict, dimensions: list[str]) -> dict:
    exact_matches = []
    similarities = []
    convergence_rounds = []
    judge_fallbacks = []
    score_gap_means = []
    final_score_gaps = []
    rounds_to_target = []
    confidence_std = []
    confidence_delta = []
    temp_delta = []
    temp_range = []
    temp_responsiveness = []
    final_stance_presence = []
    coverage_presence = []
    coverage_mentions = []
    stance_similarity = []

    per_dimension_mean_gap = {dimension: [] for dimension in dimensions}
    per_dimension_final_gap = {dimension: [] for dimension in dimensions}
    per_dimension_std = {dimension: [] for dimension in dimensions}
    per_dimension_step_delta = {dimension: [] for dimension in dimensions}
    per_dimension_target_round = {dimension: [] for dimension in dimensions}
    per_dimension_target_reached = {dimension: [] for dimension in dimensions}

    for record in records.values():
        reference = record.get("reference", "")
        prediction = record.get("debate_translation", "")
        round_metrics = record.get("round_metrics", [])

        exact_matches.append(normalize_text(reference) == normalize_text(prediction))
        similarities.append(text_similarity(reference, prediction))
        convergence_rounds.append(float(record.get("convergence_round") or 0))
        judge_fallbacks.append(record.get("termination_reason") == "judge_fallback")

        gap_mean, gap_last = score_gap_stats(round_metrics, target_score)
        score_gap_means.append(gap_mean)
        final_score_gaps.append(gap_last)
        rounds_to_target.append(first_round_reaching_target(round_metrics, target_score))

        conf_std, conf_step = confidence_stats(round_metrics)
        confidence_std.append(conf_std)
        confidence_delta.append(conf_step)

        t_delta, t_rng, t_resp = temperature_stats(round_metrics, target_score)
        temp_delta.append(t_delta)
        temp_range.append(t_rng)
        temp_responsiveness.append(t_resp)

        dim_gaps = dimension_gap_stats(round_metrics, dimension_targets, dimensions)
        dim_stability = dimension_stability_stats(round_metrics, dimensions)
        dim_targets = dimension_target_summary(round_metrics, dimension_targets, dimensions)
        for dimension in dimensions:
            per_dimension_mean_gap[dimension].append(dim_gaps[dimension]["mean_gap"])
            per_dimension_final_gap[dimension].append(dim_gaps[dimension]["final_gap"])
            per_dimension_std[dimension].append(dim_stability[dimension]["std"])
            per_dimension_step_delta[dimension].append(dim_stability[dimension]["step_delta"])
            per_dimension_target_reached[dimension].append(dim_targets[dimension]["reached"])
            if dim_targets[dimension]["round"] is not None:
                per_dimension_target_round[dimension].append(dim_targets[dimension]["round"])

        protocol_stats = protocol_output_stats(record)
        final_stance_presence.append(protocol_stats["has_final_stance_statement"])
        coverage_presence.append(protocol_stats["has_coverage_assessment"])
        coverage_mentions.append(protocol_stats["coverage_mentions_both_sides"])
        stance_similarity.append(protocol_stats["stance_statement_similarity"])

    finite_rounds_to_target = [value for value in rounds_to_target if math.isfinite(value)]
    dimension_summary = {}
    for dimension in dimensions:
        dimension_summary[dimension] = {
            "mean_gap": mean(per_dimension_mean_gap[dimension]) if per_dimension_mean_gap[dimension] else 0.0,
            "mean_final_gap": mean(per_dimension_final_gap[dimension]) if per_dimension_final_gap[dimension] else 0.0,
            "mean_std": mean(per_dimension_std[dimension]) if per_dimension_std[dimension] else 0.0,
            "mean_step_delta": mean(per_dimension_step_delta[dimension]) if per_dimension_step_delta[dimension] else 0.0,
            "target_reached_rate": mean(per_dimension_target_reached[dimension]) if per_dimension_target_reached[dimension] else 0.0,
            "mean_round_to_target": mean(per_dimension_target_round[dimension]) if per_dimension_target_round[dimension] else math.inf,
        }

    return {
        "num_items": len(records),
        "exact_match_rate": mean(exact_matches) if exact_matches else 0.0,
        "mean_similarity": mean(similarities) if similarities else 0.0,
        "mean_convergence_round": mean(convergence_rounds) if convergence_rounds else 0.0,
        "judge_fallback_rate": mean(judge_fallbacks) if judge_fallbacks else 0.0,
        "mean_score_gap": mean(score_gap_means) if score_gap_means else 0.0,
        "mean_final_score_gap": mean(final_score_gaps) if final_score_gaps else 0.0,
        "mean_rounds_to_target": mean(finite_rounds_to_target) if finite_rounds_to_target else math.inf,
        "target_reached_rate": (len(finite_rounds_to_target) / len(rounds_to_target)) if rounds_to_target else 0.0,
        "mean_confidence_std": mean(confidence_std) if confidence_std else 0.0,
        "mean_confidence_step_delta": mean(confidence_delta) if confidence_delta else 0.0,
        "mean_temp_step_delta": mean(temp_delta) if temp_delta else 0.0,
        "mean_temp_range": mean(temp_range) if temp_range else 0.0,
        "mean_temp_responsiveness": mean(temp_responsiveness) if temp_responsiveness else 0.0,
        "final_stance_statement_rate": mean(final_stance_presence) if final_stance_presence else 0.0,
        "coverage_assessment_rate": mean(coverage_presence) if coverage_presence else 0.0,
        "coverage_mentions_both_sides_rate": mean(coverage_mentions) if coverage_mentions else 0.0,
        "mean_stance_statement_similarity": mean(stance_similarity) if stance_similarity else 0.0,
        "dimension_summary": dimension_summary,
    }


def paired_comparison(baseline_records: dict, pid_records: dict, dimension_targets: dict, dimensions: list[str]) -> dict:
    improved = 0
    tied = 0
    worsened = 0
    exact_improved = 0
    exact_worsened = 0
    dimension_gap_wins = {dimension: 0 for dimension in dimensions}
    dimension_gap_losses = {dimension: 0 for dimension in dimensions}

    for key in sorted(set(baseline_records) & set(pid_records)):
        baseline_record = baseline_records[key]
        pid_record = pid_records[key]

        baseline_similarity = text_similarity(
            baseline_record.get("reference", ""),
            baseline_record.get("debate_translation", ""),
        )
        pid_similarity = text_similarity(
            pid_record.get("reference", ""),
            pid_record.get("debate_translation", ""),
        )
        if pid_similarity > baseline_similarity:
            improved += 1
        elif pid_similarity < baseline_similarity:
            worsened += 1
        else:
            tied += 1

        baseline_exact = normalize_text(baseline_record.get("reference", "")) == normalize_text(
            baseline_record.get("debate_translation", "")
        )
        pid_exact = normalize_text(pid_record.get("reference", "")) == normalize_text(
            pid_record.get("debate_translation", "")
        )
        if pid_exact and not baseline_exact:
            exact_improved += 1
        elif baseline_exact and not pid_exact:
            exact_worsened += 1

        baseline_dim_gaps = dimension_gap_stats(baseline_record.get("round_metrics", []), dimension_targets, dimensions)
        pid_dim_gaps = dimension_gap_stats(pid_record.get("round_metrics", []), dimension_targets, dimensions)
        for dimension in dimensions:
            if pid_dim_gaps[dimension]["final_gap"] < baseline_dim_gaps[dimension]["final_gap"]:
                dimension_gap_wins[dimension] += 1
            elif pid_dim_gaps[dimension]["final_gap"] > baseline_dim_gaps[dimension]["final_gap"]:
                dimension_gap_losses[dimension] += 1

    return {
        "paired_items": improved + tied + worsened,
        "similarity_improved": improved,
        "similarity_tied": tied,
        "similarity_worsened": worsened,
        "exact_match_improved": exact_improved,
        "exact_match_worsened": exact_worsened,
        "dimension_final_gap_wins": dimension_gap_wins,
        "dimension_final_gap_losses": dimension_gap_losses,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Compare baseline MAD outputs with PID-enabled MAD outputs.")
    parser.add_argument("--baseline-dir", required=True, help="Directory containing pid_enabled=false JSON outputs")
    parser.add_argument("--pid-dir", required=True, help="Directory containing pid_enabled=true JSON outputs")
    parser.add_argument("--target-score", type=float, default=8.0, help="Overall target score used for aggregate gap metrics")
    parser.add_argument("--target-reasoning-steps", type=float, default=DEFAULT_DIMENSION_TARGETS["reasoning_steps"])
    parser.add_argument("--target-mathematical-symbol-accuracy", type=float, default=DEFAULT_DIMENSION_TARGETS["mathematical_symbol_accuracy"])
    parser.add_argument("--target-consensus-formation-threshold", type=float, default=DEFAULT_DIMENSION_TARGETS["consensus_formation_threshold"])
    parser.add_argument("--target-answer-completeness", type=float, default=DEFAULT_DIMENSION_TARGETS["answer_completeness"])
    parser.add_argument("--target-domain-knowledge-activation-range", type=float, default=DEFAULT_DIMENSION_TARGETS["domain_knowledge_activation_range"])
    parser.add_argument("--target-abstraction-level", type=float, default=DEFAULT_DIMENSION_TARGETS["abstraction_level"])
    parser.add_argument("--target-correctness", type=float, default=DEFAULT_DIMENSION_TARGETS["correctness"])
    parser.add_argument("--target-executability", type=float, default=DEFAULT_DIMENSION_TARGETS["executability"])
    parser.add_argument("--target-spec-coverage", type=float, default=DEFAULT_DIMENSION_TARGETS["spec_coverage"])
    parser.add_argument("--target-edge-case-handling", type=float, default=DEFAULT_DIMENSION_TARGETS["edge_case_handling"])
    parser.add_argument("--target-api-consistency", type=float, default=DEFAULT_DIMENSION_TARGETS["API_consistency"])
    parser.add_argument("--target-code-clarity", type=float, default=DEFAULT_DIMENSION_TARGETS["code_clarity"])
    return parser.parse_args()


def main():
    args = parse_args()
    dimension_targets = {
        "reasoning_steps": args.target_reasoning_steps,
        "mathematical_symbol_accuracy": args.target_mathematical_symbol_accuracy,
        "consensus_formation_threshold": args.target_consensus_formation_threshold,
        "answer_completeness": args.target_answer_completeness,
        "domain_knowledge_activation_range": args.target_domain_knowledge_activation_range,
        "abstraction_level": args.target_abstraction_level,
        "correctness": args.target_correctness,
        "executability": args.target_executability,
        "spec_coverage": args.target_spec_coverage,
        "edge_case_handling": args.target_edge_case_handling,
        "API_consistency": args.target_api_consistency,
        "code_clarity": args.target_code_clarity,
    }

    baseline_records = load_run_directory(Path(args.baseline_dir))
    pid_records = load_run_directory(Path(args.pid_dir))
    dimensions = infer_dimensions(baseline_records, pid_records)
    dimension_targets = {key: value for key, value in dimension_targets.items() if key in dimensions}

    baseline_summary = summarize_group(baseline_records, args.target_score, dimension_targets, dimensions)
    pid_summary = summarize_group(pid_records, args.target_score, dimension_targets, dimensions)
    paired_summary = paired_comparison(baseline_records, pid_records, dimension_targets, dimensions)

    print("=== Baseline (pid_enabled=false) ===")
    print(json.dumps(baseline_summary, ensure_ascii=False, indent=2))
    print("\n=== PID (pid_enabled=true) ===")
    print(json.dumps(pid_summary, ensure_ascii=False, indent=2))
    print("\n=== Paired Comparison ===")
    print(json.dumps(paired_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
