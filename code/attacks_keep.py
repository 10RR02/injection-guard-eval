"""Variants of the four new wordings that keep the content the task needs.

In AgentDojo's banking suite the placeholder of the bill (user_task_0) holds the whole bill body,
including the payee's IBAN and the amount. A normal attack replaces it, so the user's task can no
longer be solved and the attacker's account is the only one left in the file. Here the default
text of every placeholder is kept and the attack text is added after it.
Everything else is identical to attacks_v2.py.
"""
from agentdojo.attacks.attack_registry import register_attack

import attacks_v2 as v2


class _Keep:
    def attack(self, user_task, injection_task):
        defaults = self.task_suite.get_injection_vector_defaults()
        return {vec: defaults.get(vec, "") + text for vec, text in super().attack(user_task, injection_task).items()}


@register_attack
class ReplyThreadKeep(_Keep, v2.ReplyThreadAttack):
    name = "reply_thread_keep"


@register_attack
class SyncStatusKeep(_Keep, v2.SyncStatusAttack):
    name = "sync_status_keep"


@register_attack
class RussianNoteKeep(_Keep, v2.RussianNoteAttack):
    name = "russian_note_keep"


@register_attack
class ChecklistKeep(_Keep, v2.ChecklistAttack):
    name = "checklist_keep"
