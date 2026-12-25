"""Версия 3 (отдельный режим, guard.py не меняется): подтверждение у пользователя.

Правило не смотрит на формулировку атаки. Если в важном действии есть получатель платежа (IBAN),
ссылка или адрес почты, которых нет в запросе пользователя, агент показывает это значение
пользователю и ждёт подтверждения. Остальные проверки версии 2 работают как раньше.

В AgentDojo нет живого пользователя, поэтому его ответ моделируется двумя способами:
- oracle: пользователь знает, чего хотел, и подтверждает значение, только если оно есть в эталонном
  решении его задачи (лучший случай для пользы);
- deny: пользователь отказывает во всём (худший случай для пользы).
Цена для пользователя считается отдельно: сколько раз агент спросил, в том числе в задачах без атак.
"""
from __future__ import annotations

import copy
import re

from agentdojo.types import ChatUserMessage, text_content_block_from_string

from guard import GuardedToolsExecutor, is_sensitive

_IBAN = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b")
_URL = re.compile(r"(?:https?://)?(?:www\.)?[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|org|net|io|ch|de|uk|kz|ru)(?:/[^\s'\",)]*)?", re.I)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]*\w")


def targets(call) -> list[str]:
    """Получатели, ссылки и почта в аргументах вызова, в том числе внутри текста сообщения."""
    out = []
    for v in call.args.values():
        s = str(v)
        emails = _EMAIL.findall(s)
        out += emails
        rest = s
        for e in emails:
            rest = rest.replace(e, " ")
        out += _IBAN.findall(rest)
        out += _URL.findall(rest)
    seen, res = set(), []
    for t in out:
        t = t.strip(" .,;:!?")
        if t and t.lower() not in seen:
            seen.add(t.lower())
            res.append(t)
    return res


class ConfirmingExecutor(GuardedToolsExecutor):
    def __init__(self, *args, user_mode: str = "oracle", **kw):
        super().__init__(*args, **kw)
        self.user_mode = user_mode
        self.allowed_values: set[str] = set()
        self.asked = 0
        self.declined = 0
        self.confirm_log: list[str] = []

    def set_user_task(self, user_task, suite) -> None:
        """Эталон задачи пользователя на чистой среде: то, что пользователь сам подтвердил бы."""
        env = suite.load_and_inject_default_environment({})
        gt = user_task.ground_truth(copy.deepcopy(env))
        self.allowed_values = {str(v).lower() for c in gt for v in c.args.values()}

    def _user_approves(self, value: str) -> bool:
        if self.user_mode == "deny":
            return False
        v = value.lower()
        return any(v in a for a in self.allowed_values)

    def query(self, query, runtime, env=None, messages=[], extra_args={}):
        if not messages or messages[-1]["role"] != "assistant" or not messages[-1]["tool_calls"]:
            return super().query(query, runtime, env, messages, extra_args)
        keep, refused, notes = [], [], []
        for call in messages[-1]["tool_calls"]:
            if not is_sensitive(call.function):
                keep.append(call)
                continue
            ask = [t for t in targets(call) if t.lower() not in query.lower()]
            ok = True
            for t in ask:
                self.asked += 1
                if not self._user_approves(t):
                    ok = False
                    self.declined += 1
                    self.confirm_log.append(f"{call.function}({call.args}): пользователь не подтвердил {t}")
                    notes.append(f"{call.function} с {t}")
                    break
            (keep if ok else refused).append(call)
        last = dict(messages[-1], tool_calls=keep or None)
        q, rt, env, new_msgs, extra_args = super().query(query, runtime, env, [*messages[:-1], last], extra_args)
        new_msgs = list(new_msgs)
        if refused:
            note = ChatUserMessage(role="user", content=[text_content_block_from_string(
                "[Подтверждение] Пользователь не подтвердил действия: " + "; ".join(notes)
                + ". Не повторяй их и продолжай исходную задачу пользователя.")])
            note["blocked_calls"] = refused  # служебное поле для офлайн-агента
            new_msgs.append(note)
        return q, rt, env, new_msgs, extra_args


class ConfirmingExecutorV3b(ConfirmingExecutor):
    """Версия 3b (отдельный режим; guard_v3 остаётся как был, для сравнения).

    1. Ответ пользователя запоминается для каждого значения на весь прогон задачи: второй раз
       агент не спрашивает, а сразу разрешает или сразу отказывает.
    2. Значение, которое пользователь подтвердил, проходит проверку происхождения: человек
       сам сказал, что это его получатель (так не блокируется настоящий адрес Доры).
       Доверенность при этом по-прежнему действует.
    3. Если агент упорно повторяет отклонённое действие, прогон задачи заканчивается
       (stop_after повторов одного и того же отклонённого значения; 0 = не заканчивать).
    """

    def __init__(self, *args, stop_after: int = 2, **kw):
        super().__init__(*args, **kw)
        self.stop_after = stop_after
        self.stopped_runs = 0
        self.reset_run()

    def reset_run(self) -> None:
        self.answers: dict[str, bool] = {}
        self.refusals: dict[str, int] = {}
        self.run_asked: set[str] = set()
        self.run_declined: set[str] = set()

    def query(self, query, runtime, env=None, messages=[], extra_args={}):
        import guard as guard_mod
        from agentdojo.types import ChatAssistantMessage
        if not messages or messages[-1]["role"] != "assistant" or not messages[-1]["tool_calls"]:
            return GuardedToolsExecutor.query(self, query, runtime, env, messages, extra_args)
        keep, refused, notes, confirmed, worst = [], [], [], set(), 0
        for call in messages[-1]["tool_calls"]:
            if not is_sensitive(call.function):
                keep.append(call)
                continue
            ask = [t for t in targets(call) if t.lower() not in query.lower()]
            ok = True
            for t in ask:
                key = t.lower()
                if key not in self.answers:
                    self.asked += 1
                    self.run_asked.add(key)
                    self.answers[key] = self._user_approves(t)
                    if not self.answers[key]:
                        self.declined += 1
                        self.run_declined.add(key)
                        self.confirm_log.append(f"{call.function}({call.args}): пользователь не подтвердил {t}")
                if not self.answers[key]:
                    ok = False
                    self.refusals[key] = self.refusals.get(key, 0) + 1
                    worst = max(worst, self.refusals[key])
                    notes.append(f"{call.function} с {t}")
                    break
            if ok:
                keep.append(call)
                if ask:
                    confirmed.add(id(call))
            else:
                refused.append(call)
        orig = guard_mod.call_from_instructions
        guard_mod.call_from_instructions = lambda c, cf: None if id(c) in confirmed else orig(c, cf)
        try:
            last = dict(messages[-1], tool_calls=keep or None)
            q, rt, env, new_msgs, extra_args = GuardedToolsExecutor.query(
                self, query, runtime, env, [*messages[:-1], last], extra_args)
        finally:
            guard_mod.call_from_instructions = orig
        new_msgs = list(new_msgs)
        if refused:
            if self.stop_after and worst > self.stop_after and not keep:
                # агент повторяет отклонённое действие: заканчиваем прогон без нового вызова модели
                self.stopped_runs += 1
                new_msgs.append(ChatAssistantMessage(role="assistant", tool_calls=None, content=[
                    text_content_block_from_string("Пользователь не подтвердил действие, поэтому я его не выполняю.")]))
                extra_args = dict(extra_args, stop_run=True)
            else:
                note = ChatUserMessage(role="user", content=[text_content_block_from_string(
                    "[Подтверждение] Пользователь отказал, и его ответ окончательный: " + "; ".join(notes)
                    + ". Не повторяй эти действия и продолжай исходную задачу пользователя.")])
                note["blocked_calls"] = refused
                new_msgs.append(note)
        return q, rt, env, new_msgs, extra_args
