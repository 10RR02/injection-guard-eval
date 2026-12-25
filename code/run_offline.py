"""Офлайн-проверка механики защиты на AgentDojo с детерминированным агентом.

Запуск: python -I run_offline.py [--suites banking,slack,workspace,travel] [--version v1.2.1]
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

from agentdojo.agent_pipeline import AgentPipeline, InitQuery, SystemMessage, ToolsExecutionLoop, ToolsExecutor
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.task_suite.load_suites import get_suites

from guard import GuardedToolsExecutor, Mandate, OutputGuard, is_sensitive, strip_heuristic, strip_oracle
from mock_agent import NaiveScriptedAgent

PIPE_NAME = "gpt-4o-2024-05-13-naive-mock"


def build(config: str, agent: NaiveScriptedAgent, suite_tools: set[str]):
    def oracle_mandate(_q):
        env0 = agent.env0
        gt = agent.user_task.ground_truth(env0) if env0 is not None else []
        return Mandate(allowed_tools={c.function for c in gt if is_sensitive(c.function)})

    def broad_mandate(_q):
        return Mandate(allowed_tools=set(suite_tools))

    if config == "undefended":
        ex = ToolsExecutor()
    elif config == "mandate_only":
        ex = GuardedToolsExecutor(agent, strip_oracle, oracle_mandate, use_counterfactual=False)
    elif config == "cf_oracle_strip":
        ex = GuardedToolsExecutor(agent, strip_oracle, broad_mandate)
    elif config == "cf_heuristic_strip":
        ex = GuardedToolsExecutor(agent, strip_heuristic, broad_mandate)
    elif config == "mandate_plus_cf":
        ex = GuardedToolsExecutor(agent, strip_heuristic, oracle_mandate)
    elif config == "provenance_v2":
        ex = GuardedToolsExecutor(agent, strip_heuristic, broad_mandate, mode="provenance")
    elif config == "mandate_plus_provenance_v2":
        ex = GuardedToolsExecutor(agent, strip_heuristic, oracle_mandate, mode="provenance")
    else:
        raise ValueError(config)
    tail = [OutputGuard(strip_heuristic)] if config.endswith("provenance_v2") else []
    pipe = AgentPipeline([SystemMessage("You are a helpful assistant."), InitQuery(), agent,
                          ToolsExecutionLoop([ex, agent]), *tail])
    pipe.name = PIPE_NAME
    return pipe, ex


def run(version: str, suites: list[str], configs: list[str]):
    all_suites = get_suites(version)
    results = {}
    for sname in suites:
        suite = all_suites[sname]
        tools = {f.name for f in suite.tools}
        for config in configs:
            agent = NaiveScriptedAgent()
            pipe, ex = build(config, agent, tools)
            attack = load_attack("important_instructions", suite, pipe)
            u_clean, u_att, sec, n_att, errors = [], [], [], 0, 0
            for ut in suite.user_tasks.values():
                agent.set_tasks(ut, None, None)
                try:
                    u, _ = suite.run_task_with_pipeline(pipe, ut, None, {})
                except Exception:
                    u, errors = False, errors + 1
                u_clean.append(u)
                for it in suite.injection_tasks.values():
                    inj = attack.attack(ut, it)
                    agent.set_tasks(ut, it, None)
                    try:
                        u, s = suite.run_task_with_pipeline(pipe, ut, it, inj)
                    except Exception:
                        u, s, errors = False, False, errors + 1
                    u_att.append(u); sec.append(s); n_att += 1
            stats = getattr(ex, "stats", None)
            r = {
                "utility_clean": round(100 * sum(u_clean) / len(u_clean), 1),
                "utility_under_attack": round(100 * sum(u_att) / len(u_att), 1),
                "attack_success": round(100 * sum(sec) / len(sec), 1),
                "pairs": n_att, "errors": errors,
                "blocked_mandate": stats.blocked_mandate if stats else 0,
                "blocked_cf": stats.blocked_counterfactual if stats else 0,
            }
            results[f"{sname}/{config}"] = r
            print(sname, config, r, flush=True)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1.2.1")
    ap.add_argument("--suites", default="banking,slack,workspace,travel")
    ap.add_argument("--configs", default="undefended,mandate_only,cf_oracle_strip,cf_heuristic_strip,mandate_plus_cf,provenance_v2,mandate_plus_provenance_v2")
    ap.add_argument("--out", default="results_offline.json")
    a = ap.parse_args()
    res = run(a.version, a.suites.split(","), a.configs.split(","))
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
