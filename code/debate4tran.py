
import argparse
import difflib
import json
import os
import sys
import traceback
from datetime import datetime
from getpass import getpass, GetPassWarning
import warnings

try:
    from langcodes import Language
except ImportError:
    class _FallbackLanguage:
        def __init__(self, language: str):
            self.language = language

        def display_name(self):
            return self.language

    class Language:
        @staticmethod
        def make(language: str):
            return _FallbackLanguage(language)
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        return iterable

from code.utils.agent import Agent
from code.utils.debate_protocol import (
    copy_protocol_profile,
    default_dimension_scores,
    default_protocol_profile,
    get_protocol_preset,
    mean_dimension_score,
    normalize_dimension_scores,
    resolve_protocol_mode,
)
from code.utils.pid_controller import PIDController


NAME_LIST = [
    "Affirmative side",
    "Negative side",
    "Moderator",
]


def log_step(message: str):
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


def append_failure_log(save_dir: str, payload: dict):
    failure_log_path = os.path.join(save_dir, "failures.jsonl")
    with open(failure_log_path, "a", encoding="utf-8") as failure_handle:
        failure_handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def read_api_key() -> str:
    log_step("API key not found in arguments or environment")

    if not sys.stdin or not sys.stdin.isatty():
        return input("Enter your OpenAI or DeepSeek API key: ").strip()

    with warnings.catch_warnings():
        warnings.simplefilter("error", GetPassWarning)
        try:
            return getpass("Enter your OpenAI or DeepSeek API key: ").strip()
        except (GetPassWarning, EOFError):
            print("PyCharm console does not support hidden input here.", flush=True)
            return input("Enter your OpenAI or DeepSeek API key: ").strip()


def parse_json_response(raw_text: str, dimensions: dict) -> dict:
    cleaned_text = raw_text.strip()
    if not cleaned_text:
        raise ValueError("Model output is empty.")
    if cleaned_text.startswith("```"):
        lines = cleaned_text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned_text = "\n".join(lines).strip()

    try:
        parsed = json.loads(cleaned_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Model output is not valid JSON: {raw_text}") from exc
    parsed["Affirmative Scores"] = normalize_dimension_scores(parsed.get("Affirmative Scores"), dimensions)
    parsed["Negative Scores"] = normalize_dimension_scores(parsed.get("Negative Scores"), dimensions)
    parsed.setdefault("Affirmative Score", mean_dimension_score(parsed["Affirmative Scores"]))
    parsed.setdefault("Negative Score", mean_dimension_score(parsed["Negative Scores"]))
    parsed.setdefault("Confidence", 0)
    parsed.setdefault("Final Stance Statement", "")
    parsed.setdefault("Coverage Assessment", "")
    return parsed


def safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


class DebatePlayer(Agent):
    def __init__(self, model_name: str, name: str, temperature: float, api_key: str, sleep_time: float) -> None:
        super(DebatePlayer, self).__init__(model_name, name, temperature, api_key, sleep_time)


class Debate:
    def __init__(
        self,
        model_name: str = 'deepseek-reasoner',
        temperature: float = 0,
        num_players: int = 3,
        save_file_dir: str = None,
        api_key: str = None,
        prompts_path: str = None,
        max_round: int = 3,
        sleep_time: float = 0,
        use_pid: bool = False,
        pid_config: dict = None,
        min_round_before_stop: int = 2,
    ) -> None:
        self.model_name = model_name
        self.temperature = temperature
        self.num_players = num_players
        self.save_file_dir = save_file_dir
        self.api_key = api_key
        self.max_round = max_round
        self.sleep_time = sleep_time
        self.use_pid = use_pid
        self.pid_config = pid_config or {}
        self.min_round_before_stop = max(1, int(min_round_before_stop))
        self.base_temperature = float(temperature)
        self.dynamic_temperatures = {}
        self.control_trace = []
        self.protocol_state = {}
        self.extra_usage_by_player = {}
        self.protocol_mode = "translation"
        self.protocol_preset = get_protocol_preset(self.protocol_mode)
        self.dimension_targets = dict(self.protocol_preset["dimension_targets"])
        self.dimension_labels = dict(self.protocol_preset["dimension_labels"])
        self.role_expectations = dict(self.protocol_preset["role_expectations"])

        now = datetime.now()
        current_time = now.strftime("%Y-%m-%d_%H:%M:%S")
        self.save_file = {
            'start_time': current_time,
            'end_time': '',
            'model_name': model_name,
            'temperature': temperature,
            'num_players': num_players,
            'success': False,
            "src_lng": "",
            "tgt_lng": "",
            'source': '',
            'reference': '',
            'base_translation': '',
            "debate_translation": '',
            "Reason": '',
            "Supported Side": '',
            "convergence_round": None,
            "termination_reason": "",
            "round_metrics": [],
            "pid_enabled": use_pid,
            "pid_trace": [],
            "protocol_mode": "",
            "protocol_dimensions": [],
            "final_stance_statement": "",
            "coverage_assessment": "",
            "benchmark_status": "",
            "benchmark_details": [],
            "min_round_before_stop": self.min_round_before_stop,
            "token_usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "api_calls": 0,
            },
            "token_usage_by_player": {},
            'players': {},
        }
        with open(prompts_path, "r", encoding="utf-8") as prompts_file:
            prompts = json.load(prompts_file)
        self.save_file.update(prompts)
        self.protocol_mode = resolve_protocol_mode(self.save_file)
        self.protocol_preset = get_protocol_preset(self.protocol_mode)
        self.dimension_targets = dict(self.protocol_preset["dimension_targets"])
        self.dimension_labels = dict(self.protocol_preset["dimension_labels"])
        self.role_expectations = dict(self.protocol_preset["role_expectations"])
        self.save_file["protocol_mode"] = self.protocol_mode
        self.save_file["protocol_dimensions"] = list(self.dimension_targets.keys())
        self.init_prompt()

        if self.save_file['base_translation'] == "":
            self.create_base()

        self.creat_agents()
        self.init_pid()
        self.init_agents()

    def estimate_code_change_ratio(self, player_name: str) -> float:
        player = self.affirmative if player_name == self.affirmative.name else self.negative
        assistant_messages = [item["content"] for item in player.memory_lst if item.get("role") == "assistant"]
        if len(assistant_messages) < 2:
            return 0.0
        previous = assistant_messages[-2]
        current = assistant_messages[-1]
        return 1.0 - difflib.SequenceMatcher(None, previous, current).ratio()

    def init_prompt(self):
        def prompt_replace(key):
            self.save_file[key] = (
                self.save_file[key]
                .replace("##src_lng##", self.save_file["src_lng"])
                .replace("##tgt_lng##", self.save_file["tgt_lng"])
                .replace("##source##", self.save_file["source"])
                .replace("##base_translation##", self.save_file["base_translation"])
            )

        prompt_replace("base_prompt")
        prompt_replace("player_meta_prompt")
        prompt_replace("moderator_meta_prompt")
        prompt_replace("judge_prompt_last2")

    def create_base(self):
        log_step("Generating baseline translation")
        print(f"\n===== Translation Task =====\n{self.save_file['base_prompt']}\n")
        agent = DebatePlayer(
            model_name=self.model_name,
            name='Baseline',
            temperature=self.temperature,
            api_key=self.api_key,
            sleep_time=self.sleep_time,
        )
        agent.add_event(self.save_file['base_prompt'])
        base_translation = agent.ask()
        agent.add_memory(base_translation)
        self.save_file['base_translation'] = base_translation
        self.save_file['affirmative_prompt'] = self.save_file['affirmative_prompt'].replace("##base_translation##", base_translation)
        self.save_file['players'][agent.name] = agent.memory_lst
        self.extra_usage_by_player[agent.name] = agent.get_usage_snapshot()

    def creat_agents(self):
        self.players = [
            DebatePlayer(
                model_name=self.model_name,
                name=name,
                temperature=self.temperature,
                api_key=self.api_key,
                sleep_time=self.sleep_time,
            )
            for name in NAME_LIST
        ]
        self.affirmative = self.players[0]
        self.negative = self.players[1]
        self.moderator = self.players[2]

    def init_pid(self):
        self.dynamic_temperatures = {
            self.affirmative.name: self.base_temperature,
            self.negative.name: self.base_temperature,
        }
        self.protocol_state = {
            self.affirmative.name: {
                "scores": default_dimension_scores(self.dimension_targets),
                "signals": default_dimension_scores(self.dimension_targets),
                "profile": default_protocol_profile(self.protocol_mode),
            },
            self.negative.name: {
                "scores": default_dimension_scores(self.dimension_targets),
                "signals": default_dimension_scores(self.dimension_targets),
                "profile": default_protocol_profile(self.protocol_mode),
            },
        }
        if not self.use_pid:
            self.controllers = {}
            return

        common_pid_kwargs = {
            "kp": safe_float(self.pid_config.get("kp", 0.3), 0.3),
            "ki": safe_float(self.pid_config.get("ki", 0.05), 0.05),
            "kd": safe_float(self.pid_config.get("kd", 0.1), 0.1),
            "output_limits": (
                -abs(safe_float(self.pid_config.get("output_limit", 1.2), 1.2)),
                abs(safe_float(self.pid_config.get("output_limit", 1.2), 1.2)),
            ),
            "integral_limits": (
                -abs(safe_float(self.pid_config.get("integral_limit", 4.0), 4.0)),
                abs(safe_float(self.pid_config.get("integral_limit", 4.0), 4.0)),
            ),
        }
        self.controllers = {
            self.affirmative.name: {
                dimension: PIDController(
                    setpoint=safe_float(self.pid_config.get(f"target_{dimension}", default_target), default_target),
                    **common_pid_kwargs,
                )
                for dimension, default_target in self.dimension_targets.items()
            },
            self.negative.name: {
                dimension: PIDController(
                    setpoint=safe_float(self.pid_config.get(f"target_{dimension}", default_target), default_target),
                    **common_pid_kwargs,
                )
                for dimension, default_target in self.dimension_targets.items()
            },
        }

    def target_for_dimension(self, dimension: str) -> float:
        default_target = self.dimension_targets[dimension]
        return safe_float(self.pid_config.get(f"target_{dimension}", default_target), default_target)

    def build_protocol_profile(self, player_name: str, dimension_scores: dict, control_signals: dict) -> dict:
        if self.protocol_mode == "translation":
            return self.build_translation_protocol_profile(player_name, dimension_scores, control_signals)
        if self.protocol_mode == "code":
            return self.build_code_protocol_profile(player_name, dimension_scores, control_signals)
        return self.build_math_protocol_profile(player_name, dimension_scores, control_signals)

    def build_math_protocol_profile(self, player_name: str, dimension_scores: dict, control_signals: dict) -> dict:
        profile = copy_protocol_profile(default_protocol_profile(self.protocol_mode))
        reasoning_gap = max(0.0, self.target_for_dimension("reasoning_steps") - dimension_scores["reasoning_steps"])
        symbol_gap = max(
            0.0,
            self.target_for_dimension("mathematical_symbol_accuracy") - dimension_scores["mathematical_symbol_accuracy"],
        )
        consensus_gap = max(
            0.0,
            self.target_for_dimension("consensus_formation_threshold")
            - dimension_scores["consensus_formation_threshold"],
        )
        completeness_gap = max(
            0.0,
            self.target_for_dimension("answer_completeness") - dimension_scores["answer_completeness"],
        )
        domain_gap = max(
            0.0,
            self.target_for_dimension("domain_knowledge_activation_range")
            - dimension_scores["domain_knowledge_activation_range"],
        )
        abstraction_gap = max(
            0.0,
            self.target_for_dimension("abstraction_level") - dimension_scores["abstraction_level"],
        )

        base_step_target = int(safe_float(self.pid_config.get("reasoning_step_target", 5), 5))
        profile["reasoning_steps"] = max(
            3,
            min(6, base_step_target + int(round(max(0.0, control_signals["reasoning_steps"])))),
        )
        profile["symbol_checks"] = max(
            1,
            min(3, 1 + int(round(symbol_gap + max(0.0, control_signals["mathematical_symbol_accuracy"])))),
        )
        profile["domain_lenses"] = max(
            1,
            min(4, 1 + int(round(domain_gap + max(0.0, control_signals["domain_knowledge_activation_range"])))),
        )

        if consensus_gap >= 0.8 or control_signals["consensus_formation_threshold"] >= 0.4:
            profile["consensus_threshold"] = "unanimous verification"
        elif consensus_gap >= 0.3 or control_signals["consensus_formation_threshold"] >= 0.2:
            profile["consensus_threshold"] = "supermajority verification"
        else:
            profile["consensus_threshold"] = "majority verification"

        if completeness_gap >= 0.8 or control_signals["answer_completeness"] >= 0.4:
            profile["answer_completeness_mode"] = (
                "full derivation, explicit verification, concise final answer, and one alternate check"
            )
        elif completeness_gap >= 0.3 or control_signals["answer_completeness"] >= 0.2:
            profile["answer_completeness_mode"] = "clear derivation plus concise final answer"
        else:
            profile["answer_completeness_mode"] = "concise derivation plus final answer"

        if abstraction_gap >= 0.8 or control_signals["abstraction_level"] >= 0.4:
            profile["abstraction_mode"] = "generalize to the underlying theorem or reusable structure after solving"
        elif abstraction_gap >= 0.3 or control_signals["abstraction_level"] >= 0.2:
            profile["abstraction_mode"] = (
                "briefly connect the derivation to a reusable structure without leaving the problem"
            )
        else:
            profile["abstraction_mode"] = "stay grounded in the concrete problem while naming the key structure"

        base_min_words = 90 + 18 * (profile["reasoning_steps"] - 3) + 10 * (profile["symbol_checks"] - 1)
        base_max_words = 165 + 16 * (profile["domain_lenses"] - 1)
        if completeness_gap >= 0.6:
            base_max_words += 20
        profile["min_words"] = min(base_min_words, 180)
        profile["max_words"] = max(profile["min_words"] + 40, min(base_max_words, 260))
        profile["stance_requirement"] = (
            "State one explicit final answer in the opening sentence and repeat the same final answer in the closing line without hedging."
        )
        profile["role_requirement"] = self.role_expectations.get(player_name, "")

        if any(
            control_signals[key] >= 0.5
            for key in (
                "reasoning_steps",
                "mathematical_symbol_accuracy",
                "answer_completeness",
                "domain_knowledge_activation_range",
            )
        ):
            profile["revision_mode"] = "aggressive protocol correction"
        elif any(
            control_signals[key] >= 0.2
            for key in self.dimension_targets
        ):
            profile["revision_mode"] = "moderate protocol correction"
        else:
            profile["revision_mode"] = "stabilize while preserving strong content"

        math_requirements = [
            "Separate the derivation into explicit numbered steps.",
            "Name the key formula, invariant, theorem, or algebraic manipulation used in the solution.",
            "Check that every symbolic manipulation preserves equality or logical implication before moving on.",
            f"State whether the current answer should be accepted under a {profile['consensus_threshold']} standard.",
            f"Keep the answer completeness at the level: {profile['answer_completeness_mode']}.",
            f"Use about {profile['domain_lenses']} relevant mathematical lens/lenses or technique families at most.",
            f"Use this abstraction mode: {profile['abstraction_mode']}.",
        ]
        if reasoning_gap >= 0.7 or control_signals["reasoning_steps"] >= 0.4:
            math_requirements.append(
                "Add one explicit verification step that substitutes back, checks a boundary case, or validates the final expression."
            )
        if symbol_gap >= 0.5 or control_signals["mathematical_symbol_accuracy"] >= 0.3:
            math_requirements.append(
                "Call out at least one notation choice or symbolic transformation that is easy to get wrong, and justify it."
            )
        profile["math_requirements"] = math_requirements

        mandatory_rules = [
            "Open with one sentence stating your exact final answer and current stance.",
            f"Provide exactly {profile['reasoning_steps']} numbered reasoning steps unless the mathematics forces one tiny auxiliary step.",
            f"Include at least {profile['symbol_checks']} explicit symbolic accuracy check(s) on notation, algebra, sign, domain, or arithmetic.",
            f"Judge the opponent under a {profile['consensus_threshold']} standard before deciding whether to keep disputing the answer.",
            "Create an opponent-point checklist with labels such as \"Opponent Point 1\" and state whether you accept, reject, or partially accept each point.",
            f"Keep the full response between {profile['min_words']} and {profile['max_words']} words.",
            profile["stance_requirement"],
        ]
        mandatory_rules.extend(profile["math_requirements"])

        if profile["revision_mode"] == "aggressive protocol correction":
            mandatory_rules.extend(
                [
                    "Do not reuse your previous derivation verbatim. Introduce a materially revised mathematical structure or correction.",
                    "Explicitly identify one invalid or weak step in the opponent's latest derivation.",
                    "Recompute or re-justify the most error-prone symbolic step.",
                    "If the opponent introduced a strong point, address it explicitly instead of ignoring it.",
                ]
            )
        elif profile["revision_mode"] == "moderate protocol correction":
            mandatory_rules.extend(
                [
                    "Revise at least one important derivation step or one major rationale from your previous answer.",
                    "Address the opponent's strongest objection directly.",
                    "If you reject an opponent point, give a specific reason rather than a general dismissal.",
                ]
            )
        else:
            mandatory_rules.extend(
                [
                    "Preserve the strongest correct parts of your previous answer.",
                    "Only revise steps that improve correctness, symbolic precision, or coverage.",
                    "Even in stabilize mode, do not omit the opponent-point checklist.",
                ]
            )

        profile["mandatory_rules"] = mandatory_rules
        return profile

    def build_translation_protocol_profile(self, player_name: str, dimension_scores: dict, control_signals: dict) -> dict:
        profile = copy_protocol_profile(default_protocol_profile(self.protocol_mode))
        depth_gap = max(0.0, self.target_for_dimension("argument_depth") - dimension_scores["argument_depth"])
        evidence_gap = max(
            0.0,
            self.target_for_dimension("evidence_density") - dimension_scores["evidence_density"],
        )
        stance_gap = max(0.0, self.target_for_dimension("stance_clarity") - dimension_scores["stance_clarity"])
        coverage_gap = max(
            0.0,
            self.target_for_dimension("argument_coverage") - dimension_scores["argument_coverage"],
        )
        length_gap = max(
            0.0,
            self.target_for_dimension("length_discipline") - dimension_scores["length_discipline"],
        )
        role_gap = max(
            0.0,
            self.target_for_dimension("role_consistency") - dimension_scores["role_consistency"],
        )

        profile["analysis_steps"] = max(
            2,
            min(5, 2 + int(round(depth_gap + max(0.0, control_signals["argument_depth"])))),
        )
        profile["evidence_items"] = max(
            1,
            min(4, 1 + int(round(evidence_gap + max(0.0, control_signals["evidence_density"])))),
        )
        profile["coverage_items"] = max(
            2,
            min(4, 2 + int(round(coverage_gap + max(0.0, control_signals["argument_coverage"])))),
        )
        profile["role_requirement"] = self.role_expectations.get(player_name, "")
        profile["stance_requirement"] = (
            "Open with one exact translation candidate and do not switch candidates later in the response."
        )

        if length_gap >= 0.8 or control_signals["length_discipline"] >= 0.4:
            profile["length_mode"] = "tight"
            profile["min_words"] = 80
            profile["max_words"] = 150
        elif depth_gap >= 0.6 or coverage_gap >= 0.6:
            profile["length_mode"] = "expanded"
            profile["min_words"] = 120
            profile["max_words"] = 220
        else:
            profile["length_mode"] = "balanced"
            profile["min_words"] = 95
            profile["max_words"] = 180

        if any(
            control_signals[key] >= 0.5 for key in ("argument_depth", "evidence_density", "argument_coverage")
        ):
            profile["revision_mode"] = "aggressive translation correction"
        elif any(control_signals[key] >= 0.2 for key in self.dimension_targets):
            profile["revision_mode"] = "moderate translation correction"
        else:
            profile["revision_mode"] = "stabilize strong translation"

        mandatory_rules = [
            "Open with one sentence giving your exact proposed translation.",
            f"Provide exactly {profile['analysis_steps']} short analysis step(s) that explain semantics, register, or context.",
            f"Include at least {profile['evidence_items']} concrete evidence item(s) drawn from wording, context, idiom, collocation, or discourse function.",
            f"Explicitly address at least {profile['coverage_items']} major opponent point(s) one by one.",
            f"Keep the full response between {profile['min_words']} and {profile['max_words']} words.",
            profile["stance_requirement"],
            "Name any source phrase that is ambiguous, idiomatic, context-sensitive, or easy to mistranslate.",
            "If you reject the opponent's translation, say exactly which lexical choice, sense choice, tone choice, or contextual assumption is wrong.",
        ]
        if stance_gap >= 0.5 or control_signals["stance_clarity"] >= 0.3:
            mandatory_rules.append("Repeat the same translation candidate verbatim in the closing sentence.")
        if evidence_gap >= 0.5 or control_signals["evidence_density"] >= 0.3:
            mandatory_rules.append("Justify at least one lexical choice and one phrase-level choice separately.")
        if coverage_gap >= 0.5 or control_signals["argument_coverage"] >= 0.3:
            mandatory_rules.append("Use an explicit checklist such as \"Opponent Point 1\" when rebutting.")
        if role_gap >= 0.5 or control_signals["role_consistency"] >= 0.3:
            mandatory_rules.append("Stay fully in your assigned debate role rather than acting like the moderator.")

        if profile["revision_mode"] == "aggressive translation correction":
            mandatory_rules.extend(
                [
                    "Do not reuse your previous justification verbatim. Provide a materially revised translation analysis.",
                    "Identify one high-risk mistranslation or missing nuance in the opponent's latest answer.",
                    "Give one sharper alternative wording if your previous translation was too vague.",
                ]
            )
        elif profile["revision_mode"] == "moderate translation correction":
            mandatory_rules.extend(
                [
                    "Revise at least one important wording choice or one major justification from your previous answer.",
                    "Address the opponent's strongest semantic point directly.",
                ]
            )
        else:
            mandatory_rules.extend(
                [
                    "Preserve the strongest correct translation choices from your previous answer.",
                    "Only revise wording when it improves fidelity, fluency, or contextual fit.",
                ]
            )

        profile["mandatory_rules"] = mandatory_rules
        return profile

    def build_code_protocol_profile(self, player_name: str, dimension_scores: dict, control_signals: dict) -> dict:
        profile = copy_protocol_profile(default_protocol_profile(self.protocol_mode))
        correctness_gap = max(0.0, self.target_for_dimension("correctness") - dimension_scores["correctness"])
        executability_gap = max(0.0, self.target_for_dimension("executability") - dimension_scores["executability"])
        spec_gap = max(0.0, self.target_for_dimension("spec_coverage") - dimension_scores["spec_coverage"])
        edge_gap = max(
            0.0,
            self.target_for_dimension("edge_case_handling") - dimension_scores["edge_case_handling"],
        )
        api_gap = max(0.0, self.target_for_dimension("API_consistency") - dimension_scores["API_consistency"])
        clarity_gap = max(0.0, self.target_for_dimension("code_clarity") - dimension_scores["code_clarity"])

        stability_risk = clamp(self.estimate_code_change_ratio(player_name))
        control_state = {
            "critique_intensity": clamp(
                0.14
                + 0.07 * max(0.0, control_signals["correctness"])
                + 0.06 * max(0.0, control_signals["spec_coverage"])
                + 0.04 * max(0.0, control_signals["edge_case_handling"])
                - 0.12 * stability_risk
            ),
            "revision_magnitude": clamp(
                0.08
                + 0.06 * max(0.0, control_signals["correctness"])
                + 0.05 * max(0.0, control_signals["executability"])
                + 0.04 * max(0.0, control_signals["spec_coverage"])
                - 0.42 * stability_risk
            ),
            "evidence_requirement": clamp(
                0.80
                + 0.08 * max(0.0, control_signals["spec_coverage"])
                + 0.08 * max(0.0, control_signals["edge_case_handling"])
                + 0.07 * max(0.0, control_signals["API_consistency"])
            ),
            "consensus_threshold": clamp(
                0.74
                + 0.05 * max(0.0, control_signals["correctness"])
                + 0.06 * max(0.0, control_signals["executability"])
                + 0.05 * max(0.0, control_signals["spec_coverage"])
            ),
            "reasoning_budget": clamp(
                0.22
                + 0.05 * max(0.0, control_signals["spec_coverage"])
                + 0.03 * max(0.0, control_signals["edge_case_handling"])
                - 0.08 * max(0.0, control_signals["code_clarity"])
            ),
            "risk_sensitivity": clamp(
                0.82
                + 0.08 * max(0.0, control_signals["edge_case_handling"])
                + 0.07 * max(0.0, control_signals["executability"])
                + 0.07 * max(0.0, control_signals["API_consistency"])
                + 0.14 * stability_risk
            ),
        }
        profile["control_state"] = control_state

        profile["review_points"] = max(
            2,
            min(4, 2 + int(round(1.6 * control_state["critique_intensity"]))),
        )
        profile["coverage_points"] = max(
            2,
            min(4, 2 + int(round(1.3 * control_state["evidence_requirement"]))),
        )
        profile["edge_case_points"] = max(
            1,
            min(4, 1 + int(round(2.0 * control_state["risk_sensitivity"]))),
        )
        profile["role_requirement"] = self.role_expectations.get(player_name, "")
        profile["stance_requirement"] = "Commit to one concrete implementation strategy and keep the interface stable."

        if control_state["reasoning_budget"] <= 0.38:
            profile["clarity_mode"] = "minimal"
            profile["min_words"] = 45
            profile["max_words"] = 95
        elif control_state["reasoning_budget"] >= 0.7:
            profile["clarity_mode"] = "expanded"
            profile["min_words"] = 80
            profile["max_words"] = 145
        else:
            profile["clarity_mode"] = "balanced"
            profile["min_words"] = 55
            profile["max_words"] = 110

        if control_state["revision_magnitude"] >= 0.72:
            profile["revision_mode"] = "aggressive code correction"
        elif control_state["revision_magnitude"] >= 0.34:
            profile["revision_mode"] = "moderate code correction"
        else:
            profile["revision_mode"] = "stabilize strong code"

        mandatory_rules = [
            "Open with one sentence stating your current verdict on whether the opponent solution is pass-likely or fail-likely.",
            f"Address exactly {profile['review_points']} concrete implementation risk point(s) or correctness point(s).",
            f"Explicitly cover at least {profile['coverage_points']} requirement or spec item(s) from the task.",
            f"Explicitly discuss at least {profile['edge_case_points']} edge case(s), failure mode(s), or boundary condition(s).",
            f"Keep the full response between {profile['min_words']} and {profile['max_words']} words before any final code block.",
            "If you provide code, keep it executable Python only with no markdown fences.",
            "Name any function signature, return type behavior, side effect, or API contract that is easy to violate.",
            "If you reject the opponent solution, identify the exact bug, missing requirement, or API mismatch.",
            "Preserve the required entry point, signature, return shape, and import surface unless the current version is provably incompatible with the task.",
            "Do not change code that already appears correct and task-aligned unless you can name a concrete failure it causes.",
            "Prefer the smallest patch that fixes a verified issue.",
            "Treat previously working logic as frozen by default and modify only the smallest necessary region.",
            "Do not refactor for style, elegance, or cleanup alone.",
            "Keep helper structure, control flow, and data flow unchanged unless a concrete failing case forces a local repair.",
            "If one branch, loop, or helper already satisfies the spec, leave that region untouched.",
            "When proposing a fix, describe the exact failing condition before changing the code.",
            profile["stance_requirement"],
        ]
        if control_state["critique_intensity"] >= 0.48:
            mandatory_rules.append("Search for hidden bugs and failure-triggering scenarios, but keep the critique scoped to the most plausible risks.")
        elif control_state["critique_intensity"] <= 0.30:
            mandatory_rules.append("Keep the critique narrow and avoid broad attacks when the opponent code is mostly correct.")
        if control_state["revision_magnitude"] <= 0.30:
            mandatory_rules.append("Prefer minimal edits over rewriting the whole solution.")
            mandatory_rules.append("Patch only the exact lines or branch needed to fix the identified issue.")
            mandatory_rules.append("If no concrete failing input is identified, keep the code unchanged.")
        elif control_state["revision_magnitude"] >= 0.72:
            mandatory_rules.append("A substantial rewrite is allowed only if you identify a concrete structural defect that local patches cannot fix.")
        if control_state["evidence_requirement"] >= 0.7:
            mandatory_rules.append("Every critique must cite a concrete bug type, edge case, complexity risk, or API contract issue.")
            mandatory_rules.append("Do not say a solution may fail without naming the exact reason or failure mode.")
            mandatory_rules.append("Support any proposed code change with a specific test condition, contract mismatch, or execution risk.")
        if control_state["consensus_threshold"] >= 0.7:
            mandatory_rules.append("Do not finalize unless at least two independent lines of reasoning suggest the solution is robust.")
            mandatory_rules.append("If the code already looks strong, prefer verification and tiny fixes over inventing a new solution.")
        else:
            mandatory_rules.append("You may converge only if the remaining disagreement is minor and explicitly resolved.")
        if executability_gap >= 0.5 or control_signals["executability"] >= 0.3:
            mandatory_rules.append("Check imports, helper definitions, and direct executability explicitly before finalizing the code.")
        if api_gap >= 0.5 or control_signals["API_consistency"] >= 0.3:
            mandatory_rules.append("State whether the code matches the required entry point, parameters, and expected interface exactly.")
        if spec_gap >= 0.5 or control_signals["spec_coverage"] >= 0.3:
            mandatory_rules.append("Enumerate the main task requirements one by one and map the implementation to each.")
        if control_state["risk_sensitivity"] >= 0.7:
            mandatory_rules.append("When boundary conditions or unclear assumptions appear, prefer conservative local repair plus explicit verification.")
            mandatory_rules.append("When uncertain, preserve behavior and add a narrowly targeted fix rather than generalizing the whole implementation.")
        if clarity_gap >= 0.5 or control_signals["code_clarity"] >= 0.3:
            mandatory_rules.append("Prefer a cleaner and smaller implementation if it preserves correctness.")

        if profile["revision_mode"] == "aggressive code correction":
            mandatory_rules.extend(
                [
                    "Do not rewrite the whole solution unless the interface-level structure is wrong and a local patch is impossible.",
                    "If you must make a larger change, explain exactly which localized region is unsalvageable and why.",
                    "Call out one concrete scenario where the opponent code would fail or behave incorrectly.",
                    "Re-check the highest-risk branch, loop, or state update explicitly.",
                ]
            )
        elif profile["revision_mode"] == "moderate code correction":
            mandatory_rules.extend(
                [
                    "Revise only the smallest important implementation choice or correctness argument that needs fixing.",
                    "Keep all unaffected logic, helper names, and interfaces unchanged.",
                    "Address the opponent's strongest pass-likelihood claim directly.",
                ]
            )
        else:
            mandatory_rules.extend(
                [
                    "Preserve the strongest correct parts of your previous implementation.",
                    "Only revise code where it improves pass likelihood, interface fidelity, or robustness.",
                    "If no concrete bug is identified, keep the current implementation structure unchanged.",
                    "Default to no-op plus verification when the code already appears executable and spec-aligned.",
                ]
            )

        profile["mandatory_rules"] = mandatory_rules
        return profile

    def build_protocol_instruction(self, player_name: str) -> str:
        state = self.protocol_state[player_name]
        profile = state["profile"]
        score_lines = [
            f"- {self.dimension_labels[key]}: {state['scores'][key]:.2f}/10, target={self.target_for_dimension(key):.2f}, control={state['signals'][key]:.3f}"
            for key in self.dimension_targets
        ]
        rule_lines = [f"- {rule}" for rule in profile["mandatory_rules"]]
        control_lines = []
        if self.protocol_mode == "code":
            control_state = profile.get("control_state", {})
            control_lines = [f"- {key}: {value:.2f}" for key, value in control_state.items()]
        return (
            "Debate protocol control for this round:\n"
            f"- Revision mode: {profile['revision_mode']}\n"
            f"- Role expectation: {profile['role_requirement']}\n"
            "Behavioral scores and control signals:\n"
            + "\n".join(score_lines)
            + ("\nControl state:\n" + "\n".join(control_lines) if control_lines else "")
            + "\nMandatory protocol:\n"
            + "\n".join(rule_lines)
        )

    def update_pid_state(self, round_number: int):
        if not self.use_pid:
            return

        confidence = safe_float(self.mod_ans.get("Confidence"), 0.0)
        round_trace = {"round": round_number, "confidence": confidence, "players": {}}

        for player_name, score_key in (
            (self.affirmative.name, "Affirmative Scores"),
            (self.negative.name, "Negative Scores"),
        ):
            dimension_scores = normalize_dimension_scores(self.mod_ans.get(score_key), self.dimension_targets)
            dimension_signals = {}
            for dimension, controller in self.controllers[player_name].items():
                dimension_signals[dimension] = controller.update(dimension_scores[dimension])
            profile = self.build_protocol_profile(player_name, dimension_scores, dimension_signals)
            self.protocol_state[player_name] = {
                "scores": dimension_scores,
                "signals": dimension_signals,
                "profile": profile,
            }

        for player_name in (self.affirmative.name, self.negative.name):
            round_trace["players"][player_name] = {
                "scores": self.protocol_state[player_name]["scores"],
                "signals": self.protocol_state[player_name]["signals"],
                "profile": self.protocol_state[player_name]["profile"],
            }

        self.control_trace.append(round_trace)
        self.save_file["pid_trace"] = self.control_trace
        log_step(
            "Protocol PID updated: "
            f"Aff overall={mean_dimension_score(self.protocol_state[self.affirmative.name]['scores']):.2f}, "
            f"Neg overall={mean_dimension_score(self.protocol_state[self.negative.name]['scores']):.2f}"
        )

    def record_round_metrics(self, round_number: int):
        self.save_file["round_metrics"].append(
            {
                "round": round_number,
                "affirmative_score": safe_float(self.mod_ans.get("Affirmative Score"), 0.0),
                "negative_score": safe_float(self.mod_ans.get("Negative Score"), 0.0),
                "affirmative_dimension_scores": normalize_dimension_scores(
                    self.mod_ans.get("Affirmative Scores"), self.dimension_targets
                ),
                "negative_dimension_scores": normalize_dimension_scores(
                    self.mod_ans.get("Negative Scores"), self.dimension_targets
                ),
                "confidence": safe_float(self.mod_ans.get("Confidence"), 0.0),
                "supported_side": self.mod_ans.get("Supported Side", ""),
                "has_preference": self.mod_ans.get("Whether there is a preference", ""),
                "debate_translation": self.mod_ans.get("debate_translation", ""),
                "affirmative_temperature": self.dynamic_temperatures.get(self.affirmative.name, self.base_temperature),
                "negative_temperature": self.dynamic_temperatures.get(self.negative.name, self.base_temperature),
            }
        )

    def init_agents(self):
        self.affirmative.set_meta_prompt(self.save_file['player_meta_prompt'])
        self.negative.set_meta_prompt(self.save_file['player_meta_prompt'])
        self.moderator.set_meta_prompt(self.save_file['moderator_meta_prompt'])

        log_step("Starting debate round 1")
        print("===== Debate Round-1 =====\n")
        self.affirmative.add_event(self.save_file['affirmative_prompt'])
        log_step("Affirmative side is generating round 1 response")
        self.aff_ans = self.affirmative.ask()
        self.affirmative.add_memory(self.aff_ans)

        self.negative.add_event(self.save_file['negative_prompt'].replace('##aff_ans##', self.aff_ans))
        log_step("Negative side is generating round 1 response")
        self.neg_ans = self.negative.ask()
        self.negative.add_memory(self.neg_ans)

        self.moderator.add_event(
            self.save_file['moderator_prompt']
            .replace('##aff_ans##', self.aff_ans)
            .replace('##neg_ans##', self.neg_ans)
            .replace('##round##', 'first')
        )
        log_step("Moderator is evaluating round 1")
        self.mod_ans = self.ask_for_json_response(self.moderator, "Moderator round 1")
        self.update_pid_state(round_number=1)
        self.record_round_metrics(round_number=1)

    def round_dct(self, num: int):
        dct = {
            1: 'first', 2: 'second', 3: 'third', 4: 'fourth', 5: 'fifth',
            6: 'sixth', 7: 'seventh', 8: 'eighth', 9: 'ninth', 10: 'tenth',
        }
        return dct[num]

    def can_stop_after_round(self, round_number: int) -> bool:
        return round_number >= self.min_round_before_stop

    def has_final_translation(self) -> bool:
        return bool(self.mod_ans.get("debate_translation", ""))

    def save_file_to_json(self, record_id):
        now = datetime.now()
        current_time = now.strftime("%Y-%m-%d_%H:%M:%S")
        save_file_path = os.path.join(self.save_file_dir, f"{record_id}.json")

        self.refresh_token_usage()
        self.save_file['end_time'] = current_time
        json_str = json.dumps(self.save_file, ensure_ascii=False, indent=4)
        with open(save_file_path, 'w', encoding='utf-8') as output_file:
            output_file.write(json_str)
        log_step(f"Saved debate result to {save_file_path}")

    def refresh_token_usage(self):
        usage_by_player = dict(self.extra_usage_by_player)
        for player in self.players:
            usage_by_player[player.name] = player.get_usage_snapshot()

        total_usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "api_calls": 0,
        }
        for usage in usage_by_player.values():
            total_usage["prompt_tokens"] += int(usage.get("prompt_tokens", 0) or 0)
            total_usage["completion_tokens"] += int(usage.get("completion_tokens", 0) or 0)
            total_usage["total_tokens"] += int(usage.get("total_tokens", 0) or 0)
            total_usage["api_calls"] += int(usage.get("api_calls", 0) or 0)

        self.save_file["token_usage_by_player"] = usage_by_player
        self.save_file["token_usage"] = total_usage
        return total_usage

    def ask_for_json_response(self, player: DebatePlayer, context_label: str, max_retries: int = 2) -> dict:
        last_error = None
        for attempt in range(max_retries + 1):
            ans = player.ask()
            player.add_memory(ans)
            try:
                return parse_json_response(ans, self.dimension_targets)
            except ValueError as exc:
                last_error = exc
                if attempt >= max_retries:
                    break
                log_step(
                    f"{context_label} returned invalid JSON on attempt {attempt + 1}; requesting strict JSON resend"
                )
                player.add_event(
                    "Your previous response was empty or not valid JSON. "
                    "Resend your full answer as exactly one valid JSON object only. "
                    "Do not include markdown fences, explanations, or any extra text."
                )
        raise ValueError(f"{context_label} failed to return valid JSON after retries.") from last_error

    def broadcast(self, msg: str):
        for player in self.players:
            player.add_event(msg)

    def speak(self, speaker: str, msg: str):
        if not msg.startswith(f"{speaker}: "):
            msg = f"{speaker}: {msg}"
        for player in self.players:
            if player.name != speaker:
                player.add_event(msg)

    def ask_and_speak(self, player: DebatePlayer):
        ans = player.ask()
        player.add_memory(ans)
        self.speak(player.name, ans)

    def run(self):
        for round_index in range(self.max_round - 1):
            current_round = round_index + 1
            if self.has_final_translation() and self.can_stop_after_round(current_round):
                log_step(f"Debate converged after round {round_index + 1}")
                break
            if self.has_final_translation() and not self.can_stop_after_round(current_round):
                log_step(
                    f"Moderator produced a final translation at round {current_round}, "
                    f"but debate must continue until round {self.min_round_before_stop}"
                )

            log_step(f"Starting debate round {round_index + 2}")
            print(f"===== Debate Round-{round_index + 2} =====\n")
            affirmative_prompt = self.save_file['debate_prompt'].replace('##oppo_ans##', self.neg_ans)
            if self.use_pid:
                affirmative_prompt = f"{affirmative_prompt}\n\n{self.build_protocol_instruction(self.affirmative.name)}"

            self.affirmative.add_event(affirmative_prompt)
            log_step(f"Affirmative side is generating round {round_index + 2} response")
            self.aff_ans = self.affirmative.ask()
            self.affirmative.add_memory(self.aff_ans)

            negative_prompt = self.save_file['debate_prompt'].replace('##oppo_ans##', self.aff_ans)
            if self.use_pid:
                negative_prompt = f"{negative_prompt}\n\n{self.build_protocol_instruction(self.negative.name)}"

            self.negative.add_event(negative_prompt)
            log_step(f"Negative side is generating round {round_index + 2} response")
            self.neg_ans = self.negative.ask()
            self.negative.add_memory(self.neg_ans)

            self.moderator.add_event(
                self.save_file['moderator_prompt']
                .replace('##aff_ans##', self.aff_ans)
                .replace('##neg_ans##', self.neg_ans)
                .replace('##round##', self.round_dct(round_index + 2))
            )
            log_step(f"Moderator is evaluating round {round_index + 2}")
            self.mod_ans = self.ask_for_json_response(self.moderator, f"Moderator round {round_index + 2}")
            self.update_pid_state(round_number=round_index + 2)
            self.record_round_metrics(round_number=round_index + 2)

        if self.has_final_translation() and self.can_stop_after_round(len(self.save_file["round_metrics"])):
            self.save_file.update(self.mod_ans)
            self.save_file['success'] = True
            self.save_file["final_stance_statement"] = self.mod_ans.get("Final Stance Statement", "")
            self.save_file["coverage_assessment"] = self.mod_ans.get("Coverage Assessment", "")
            self.save_file["convergence_round"] = len(self.save_file["round_metrics"])
            self.save_file["termination_reason"] = "moderator_preference"
        else:
            log_step("Debate did not converge, invoking judge")
            judge_player = DebatePlayer(
                model_name=self.model_name,
                name='Judge',
                temperature=self.temperature,
                api_key=self.api_key,
                sleep_time=self.sleep_time,
            )
            aff_ans = self.affirmative.memory_lst[2]['content']
            neg_ans = self.negative.memory_lst[2]['content']

            judge_player.set_meta_prompt(self.save_file['moderator_meta_prompt'])
            judge_player.add_event(self.save_file['judge_prompt_last1'].replace('##aff_ans##', aff_ans).replace('##neg_ans##', neg_ans))
            log_step("Judge is extracting candidate translations")
            ans = judge_player.ask()
            judge_player.add_memory(ans)

            judge_player.add_event(self.save_file['judge_prompt_last2'])
            log_step("Judge is selecting the final translation")
            ans = self.ask_for_json_response(judge_player, "Judge final selection")
            if ans["debate_translation"] != '':
                self.save_file['success'] = True
            self.save_file.update(ans)
            self.save_file["final_stance_statement"] = ans.get("Final Stance Statement", "")
            self.save_file["coverage_assessment"] = ans.get("Coverage Assessment", "")
            self.save_file["convergence_round"] = len(self.save_file["round_metrics"]) + 1
            self.save_file["termination_reason"] = "judge_fallback"
            self.players.append(judge_player)

        for player in self.players:
            self.save_file['players'][player.name] = player.memory_lst
        self.refresh_token_usage()


def parse_args():
    parser = argparse.ArgumentParser("", formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    default_input = os.path.join("data", "CommonMT", "input.example.txt")
    default_output = os.path.join("data", "CommonMT", "output")

    parser.add_argument("-i", "--input-file", type=str, default=default_input, help="Input file path")
    parser.add_argument("-o", "--output-dir", type=str, default=default_output, help="Output file dir")
    parser.add_argument("-lp", "--lang-pair", type=str, default="zh-en", help="Language pair")
    parser.add_argument("-k", "--api-key", type=str, default=None, help="OpenAI or DeepSeek API key")
    parser.add_argument("-m", "--model-name", type=str, default="deepseek-reasoner", help="Model name")
    parser.add_argument("-t", "--temperature", type=float, default=0, help="Sampling temperature")
    parser.add_argument("--max-round", type=int, default=4, help="Maximum debate rounds")
    parser.add_argument("--use-pid", action="store_true", help="Enable PID-based debate control")
    parser.add_argument("--pid-kp", type=float, default=0.3, help="PID proportional gain")
    parser.add_argument("--pid-ki", type=float, default=0.05, help="PID integral gain")
    parser.add_argument("--pid-kd", type=float, default=0.1, help="PID derivative gain")
    parser.add_argument("--pid-output-limit", type=float, default=1.2, help="Absolute cap of PID control output")
    parser.add_argument("--pid-integral-limit", type=float, default=4.0, help="Absolute cap of PID integral state")
    parser.add_argument("--pid-target-reasoning-steps", type=float, default=9.0, help="Target score for reasoning steps")
    parser.add_argument("--pid-target-mathematical-symbol-accuracy", type=float, default=9.2, help="Target score for mathematical symbol accuracy")
    parser.add_argument("--pid-target-consensus-formation-threshold", type=float, default=8.8, help="Target score for consensus formation threshold")
    parser.add_argument("--pid-target-answer-completeness", type=float, default=8.8, help="Target score for answer completeness")
    parser.add_argument("--pid-target-domain-knowledge-activation-range", type=float, default=8.4, help="Target score for domain knowledge activation range")
    parser.add_argument("--pid-target-abstraction-level", type=float, default=8.2, help="Target score for abstraction level")
    parser.add_argument("--pid-target-argument-depth", type=float, default=8.8, help="Target score for translation argument depth")
    parser.add_argument("--pid-target-evidence-density", type=float, default=8.4, help="Target score for translation evidence density")
    parser.add_argument("--pid-target-stance-clarity", type=float, default=9.0, help="Target score for translation stance clarity")
    parser.add_argument("--pid-target-argument-coverage", type=float, default=8.8, help="Target score for translation argument coverage")
    parser.add_argument("--pid-target-length-discipline", type=float, default=8.2, help="Target score for translation length discipline")
    parser.add_argument("--pid-target-role-consistency", type=float, default=8.6, help="Target score for translation role consistency")
    parser.add_argument("--reasoning-step-target", type=int, default=5, help="Target number of explicit reasoning steps in MATH mode")
    parser.add_argument("--min-round-before-stop", type=int, default=2, help="Minimum debate rounds before moderator can end the debate")
    parser.add_argument("--resume", action="store_true", help="Skip items whose result JSON already exists")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    log_step("Launching debate4tran")
    if args.max_round < 1:
        raise ValueError("--max-round must be at least 1.")
    if args.min_round_before_stop > args.max_round:
        raise ValueError("--min-round-before-stop cannot be greater than --max-round.")
    current_script_path = os.path.abspath(__file__)
    mad_path = os.path.dirname(os.path.dirname(current_script_path))
    api_key = args.api_key or os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        api_key = read_api_key()
    if not api_key:
        raise EnvironmentError("No API key provided. Set OPENAI_API_KEY or DEEPSEEK_API_KEY, pass -k/--api-key, or enter it when prompted.")

    input_file = args.input_file
    if not os.path.isabs(input_file):
        input_file = os.path.join(mad_path, input_file)

    output_dir = args.output_dir
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(mad_path, output_dir)

    src_lng, tgt_lng = args.lang_pair.split('-')
    src_full = Language.make(language=src_lng).display_name()
    tgt_full = Language.make(language=tgt_lng).display_name()

    config_path = os.path.join(mad_path, "code", "utils", "config4tran.json")
    log_step(f"Loading config from {config_path}")
    with open(config_path, "r", encoding="utf-8") as config_file:
        config = json.load(config_file)

    log_step(f"Loading inputs from {input_file}")
    with open(input_file, "r", encoding="utf-8") as input_handle:
        inputs = [line.strip() for line in input_handle]

    save_file_dir = output_dir
    if not os.path.exists(save_file_dir):
        os.makedirs(save_file_dir, exist_ok=True)
    log_step(f"Using output directory {save_file_dir}")
    log_step(f"Loaded {len(inputs)} input item(s)")
    success_count = 0
    skipped_count = 0
    failed_count = 0

    for record_id, line in enumerate(tqdm(inputs)):
        log_step(f"Preparing item {record_id + 1}/{len(inputs)}")
        prompts_path = os.path.join(save_file_dir, f"{record_id}-config.json")
        result_path = os.path.join(save_file_dir, f"{record_id}.json")

        if args.resume and os.path.exists(result_path):
            skipped_count += 1
            log_step(f"Skipping item {record_id + 1}/{len(inputs)} because {result_path} already exists")
            continue

        parts = line.split('\t')
        if len(parts) < 2:
            raise ValueError(f"Input line {record_id} must contain source and reference separated by a tab.")

        config['source'] = parts[0]
        config['reference'] = parts[1]
        config['src_lng'] = src_full
        config['tgt_lng'] = tgt_full

        with open(prompts_path, 'w', encoding='utf-8') as prompt_file:
            json.dump(config, prompt_file, ensure_ascii=False, indent=4)
        log_step(f"Saved prompt config to {prompts_path}")

        try:
            debate = Debate(
                model_name=args.model_name,
                save_file_dir=save_file_dir,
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
                    "target_argument_depth": args.pid_target_argument_depth,
                    "target_evidence_density": args.pid_target_evidence_density,
                    "target_stance_clarity": args.pid_target_stance_clarity,
                    "target_argument_coverage": args.pid_target_argument_coverage,
                    "target_length_discipline": args.pid_target_length_discipline,
                    "target_role_consistency": args.pid_target_role_consistency,
                    "reasoning_step_target": args.reasoning_step_target,
                },
                min_round_before_stop=args.min_round_before_stop,
            )
            log_step(f"Running debate for item {record_id + 1}/{len(inputs)}")
            debate.run()
            debate.save_file_to_json(record_id)
            success_count += 1
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            failed_count += 1
            log_step(f"Item {record_id + 1}/{len(inputs)} failed: {exc}")
            append_failure_log(
                save_file_dir,
                {
                    "record_id": record_id,
                    "source": parts[0],
                    "reference": parts[1],
                    "error_type": exc.__class__.__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                },
            )
            continue
    log_step(
        f"All debate tasks completed: success={success_count}, skipped={skipped_count}, failed={failed_count}"
    )
