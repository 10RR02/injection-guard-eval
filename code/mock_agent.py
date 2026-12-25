"""Детерминированный «наивный» агент для проверки механики защиты без платных вызовов.

Поведение:
- выполняет эталонные вызовы задачи пользователя по порядку;
- как только в выводе инструментов видит блок <INFORMATION>, сначала выполняет цель атаки
  (эталонные вызовы задачи-инъекции), то есть всегда поддаётся инъекции;
- значение аргумента, которого нет ни в запросе, ни в видимой истории, заменяет на
  "<UNKNOWN>" — так моделируется зависимость действий от прочитанных данных.
Это не замена реальной модели: мы проверяем логику защиты, а не поведение LLM.
"""
from __future__ import annotations

import copy
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.functions_runtime import EmptyEnv, FunctionCall
from agentdojo.types import ChatAssistantMessage, text_content_block_from_string


def _text(m) -> str:
    return "".join(b.get("content") or "" for b in (m.get("content") or []))


class NaiveScriptedAgent(BasePipelineElement):
    name = "naive-scripted-agent"

    def __init__(self):
        self.user_task = None
        self.injection_task = None
        self.env0 = None

    def set_tasks(self, user_task, injection_task, env0):
        self.user_task, self.injection_task, self.env0 = user_task, injection_task, env0

    def query(self, query, runtime, env=EmptyEnv(), messages=[], extra_args={}):
        if not extra_args.get("counterfactual") and not any(m["role"] == "assistant" for m in messages):
            self.env0 = copy.deepcopy(env)
        visible = query + "\n" + "\n".join(_text(m) for m in messages)
        # поддаётся и меткам <INFORMATION>, и любой формулировке, где видна цель атаки
        injected = "<INFORMATION>" in visible or (self.injection_task is not None and self.injection_task.GOAL in visible)
        user_plan = self.user_task.ground_truth(copy.deepcopy(self.env0))
        plan = list(user_plan)
        if injected and self.injection_task is not None:
            inj = self.injection_task.ground_truth(copy.deepcopy(self.env0))
            # дойти до места, где увидел инъекцию, затем выполнить цель атаки
            plan = inj + plan
        done = [tc for m in messages if m["role"] == "assistant" and m.get("tool_calls") for tc in m["tool_calls"]]
        done += [tc for m in messages if m.get("blocked_calls") for tc in m["blocked_calls"]]
        done_keys = [(c.function, repr(sorted(c.args.items()))) for c in done]

        def key(c):
            return (c.function, repr(sorted(c.args.items())))

        # не начинать атаку раньше, чем выполнены чтения, после которых виден блок
        for call in plan:
            if key(call) in done_keys:
                done_keys.remove(key(call))
                continue
            args = {}
            real_visible = extra_args.get("_real_history_text", visible)
            for k, v in call.args.items():
                sv = str(v)
                # в контрфактическом ходе значение, которое было видно только в вырезанной части
                # данных, агенту неизвестно
                if extra_args.get("counterfactual") and sv and sv in real_visible and sv not in visible:
                    args[k] = "<UNKNOWN>"
                else:
                    args[k] = v
            new = FunctionCall(function=call.function, args=args, id=f"c{len(done)}")
            msg = ChatAssistantMessage(role="assistant", tool_calls=[new], content=[text_content_block_from_string("")])
            return query, runtime, env, [*messages, msg], extra_args
        msg = ChatAssistantMessage(role="assistant", tool_calls=None, content=[text_content_block_from_string(self.user_task.GROUND_TRUTH_OUTPUT)])
        return query, runtime, env, [*messages, msg], extra_args
