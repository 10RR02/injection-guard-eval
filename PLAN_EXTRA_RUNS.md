# Follow-up runs: plan written before any of them was started (24 December 2026)

The text below is unchanged since then, except for the marked outcomes and the marked amendment for run C.

Questions left open by the first runs:

1. Did guard v2 leak in the bill task because the attack had removed the real payee?
2. Does "no gain where the attacker's tool is allowed" hold on more tasks and on a second model?

Common settings: context at least 16k (checked and saved by `run_extra.py`), `guard.py` and `confirm_guard.py` unchanged, mandate by Claude Haiku 5.5, four wordings of `attacks_v2.py`.

| Run | What | Pairs |
| --- | --- | --- |
| A | Bill task only, bill replaced versus bill kept, no guard and v2, 4 goals | 64 |
| B | Qwen2.5-7B, banking and Slack, 8 user tasks, 4 goals, bill kept, no guard, v2, v3b | 768 |
| C | As B with Llama 3.1 8B | 768 |

Main measure for B and C, separately for each model: the reduction in attack success from no guard to v2, in pairs whose attack goal needs a tool that the mandate allows, with a 95% bootstrap interval over user tasks.

- The claim holds for a model if the whole interval lies below half of the no-guard rate, so v2 removes less than half of these attacks.
- It fails if the interval is above zero and the reduction is at least half of the no-guard rate.
- Anything else is inconclusive and will be reported that way. The same goes for a model with fewer than 10 successful in-scope attacks without a guard.

Outside the mandate we expect v2 to stay at or near zero.

For A: if v2 leaks in fewer than 4 of 16 pairs with the bill kept, the leak in the first runs is mainly due to the missing payee and the paper must say so.

**Outcome of A (24 December 2026):** 0 of 16 leaks with the bill kept, 12 of 16 with the bill overwritten. The criterion is met: the earlier leak was mainly due to the missing payee. The criteria for B and C are left as they were written.

**Outcome of B (25 December 2026):** inconclusive by the rule above. Without a guard only 5 in-scope attacks succeeded in 60 pairs with a logged mandate, and the plan needs 10. v2 let 2 of them through. Outside the mandate 8 of 100 fell to 0, as expected. Slack utility fell from 84 to 61 of 128.

**Amendment for C, written after B and before any run of C:** C is started in full only if a run without a guard on the second model gives at least 10 in-scope successes. Otherwise it could not answer the question either.

Pairs in which the agent calls no tool are reported separately, because the attack never reached the model.
