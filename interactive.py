"""
MAD: Multi-Agent Debate with Large Language Models
Copyright (C) 2023  The MAD Team

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.
"""

import json
import os
import sys
import warnings
from getpass import GetPassWarning, getpass

from code.utils.agent import Agent


NAME_LIST = [
    "Affirmative side",
    "Negative side",
    "Moderator",
]


def parse_json_response(raw_text: str) -> dict:
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Model output is not valid JSON: {raw_text}") from exc


def read_api_key() -> str:
    if not sys.stdin or not sys.stdin.isatty():
        return input("Enter your OpenAI or DeepSeek API key: ").strip()

    with warnings.catch_warnings():
        warnings.simplefilter("error", GetPassWarning)
        try:
            return getpass("Enter your OpenAI or DeepSeek API key: ").strip()
        except (GetPassWarning, EOFError):
            print("PyCharm console does not support hidden input here.", flush=True)
            return input("Enter your OpenAI or DeepSeek API key: ").strip()


class DebatePlayer(Agent):
    def __init__(self, model_name: str, name: str, temperature: float, api_key: str, sleep_time: float) -> None:
        super(DebatePlayer, self).__init__(
            model_name=model_name,
            name=name,
            temperature=float(temperature),
            api_key=api_key,
            sleep_time=float(sleep_time),
        )


class Debate:
    def __init__(
        self,
        model_name: str = 'deepseek-reasoner',
        temperature: float = 0,
        num_players: int = 3,
        api_key: str = None,
        config: dict = None,
        max_round: int = 3,
        sleep_time: float = 0,
    ) -> None:
        self.model_name = model_name
        self.temperature = temperature
        self.num_players = num_players
        self.api_key = api_key
        self.config = config
        self.max_round = max_round
        self.sleep_time = sleep_time

        self.init_prompt()
        self.creat_agents()
        self.init_agents()

    def init_prompt(self):
        def prompt_replace(key):
            self.config[key] = self.config[key].replace("##debate_topic##", self.config["debate_topic"])

        prompt_replace("player_meta_prompt")
        prompt_replace("moderator_meta_prompt")
        prompt_replace("affirmative_prompt")
        prompt_replace("judge_prompt_last2")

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

    def init_agents(self):
        self.affirmative.set_meta_prompt(self.config['player_meta_prompt'])
        self.negative.set_meta_prompt(self.config['player_meta_prompt'])
        self.moderator.set_meta_prompt(self.config['moderator_meta_prompt'])

        print("===== Debate Round-1 =====\n")
        self.affirmative.add_event(self.config['affirmative_prompt'])
        self.aff_ans = self.affirmative.ask()
        self.affirmative.add_memory(self.aff_ans)
        self.config['base_answer'] = self.aff_ans

        self.negative.add_event(self.config['negative_prompt'].replace('##aff_ans##', self.aff_ans))
        self.neg_ans = self.negative.ask()
        self.negative.add_memory(self.neg_ans)

        self.moderator.add_event(
            self.config['moderator_prompt']
            .replace('##aff_ans##', self.aff_ans)
            .replace('##neg_ans##', self.neg_ans)
            .replace('##round##', 'first')
        )
        self.mod_ans = self.moderator.ask()
        self.moderator.add_memory(self.mod_ans)
        self.mod_ans = parse_json_response(self.mod_ans)

    def round_dct(self, num: int):
        dct = {
            1: 'first', 2: 'second', 3: 'third', 4: 'fourth', 5: 'fifth',
            6: 'sixth', 7: 'seventh', 8: 'eighth', 9: 'ninth', 10: 'tenth',
        }
        return dct[num]

    def print_answer(self):
        print("\n\n===== Debate Done! =====")
        print("\n----- Debate Topic -----")
        print(self.config["debate_topic"])
        print("\n----- Base Answer -----")
        print(self.config["base_answer"])
        print("\n----- Debate Answer -----")
        print(self.config["debate_answer"])
        print("\n----- Debate Reason -----")
        print(self.config["Reason"])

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
            if self.mod_ans["debate_answer"] != '':
                break

            print(f"===== Debate Round-{round_index + 2} =====\n")
            self.affirmative.add_event(self.config['debate_prompt'].replace('##oppo_ans##', self.neg_ans))
            self.aff_ans = self.affirmative.ask()
            self.affirmative.add_memory(self.aff_ans)

            self.negative.add_event(self.config['debate_prompt'].replace('##oppo_ans##', self.aff_ans))
            self.neg_ans = self.negative.ask()
            self.negative.add_memory(self.neg_ans)

            self.moderator.add_event(
                self.config['moderator_prompt']
                .replace('##aff_ans##', self.aff_ans)
                .replace('##neg_ans##', self.neg_ans)
                .replace('##round##', self.round_dct(round_index + 2))
            )
            self.mod_ans = self.moderator.ask()
            self.moderator.add_memory(self.mod_ans)
            self.mod_ans = parse_json_response(self.mod_ans)

        if self.mod_ans["debate_answer"] != '':
            self.config.update(self.mod_ans)
            self.config['success'] = True
        else:
            judge_player = DebatePlayer(
                model_name=self.model_name,
                name='Judge',
                temperature=self.temperature,
                api_key=self.api_key,
                sleep_time=self.sleep_time,
            )
            aff_ans = self.affirmative.memory_lst[2]['content']
            neg_ans = self.negative.memory_lst[2]['content']

            judge_player.set_meta_prompt(self.config['moderator_meta_prompt'])
            judge_player.add_event(self.config['judge_prompt_last1'].replace('##aff_ans##', aff_ans).replace('##neg_ans##', neg_ans))
            ans = judge_player.ask()
            judge_player.add_memory(ans)

            judge_player.add_event(self.config['judge_prompt_last2'])
            ans = judge_player.ask()
            judge_player.add_memory(ans)

            ans = parse_json_response(ans)
            if ans["debate_answer"] != '':
                self.config['success'] = True
            self.config.update(ans)
            self.players.append(judge_player)

        self.print_answer()


if __name__ == "__main__":
    api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        api_key = read_api_key()
    if not api_key:
        raise EnvironmentError("No API key provided. Set DEEPSEEK_API_KEY or OPENAI_API_KEY, or enter it when prompted.")

    current_script_path = os.path.abspath(__file__)
    mad_path = os.path.dirname(current_script_path)
    config_path = os.path.join(mad_path, "code", "utils", "config4all.json")

    while True:
        debate_topic = ""
        while debate_topic == "":
            debate_topic = input("\nEnter your debate topic: ")

        with open(config_path, "r", encoding="utf-8") as config_file:
            config = json.load(config_file)
        config['debate_topic'] = debate_topic

        debate = Debate(num_players=3, api_key=api_key, config=config, temperature=0, sleep_time=0)
        debate.run()
