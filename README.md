# Zero percent on the wordings you tuned on

Code, raw results and analysis for a small evaluation of a prompt-injection guard around a 7B tool-using agent (Qwen2.5-7B through Ollama, AgentDojo v1.2.1, banking and Slack).

Author: Beldenov Daniyar (Бельденов Данияр), 2026. How AI was used: `AI_USE.md`.

Archived on Zenodo, DOI [10.5281/zenodo.25623524](https://doi.org/10.5281/zenodo.25623524). To cite:

> Beldenov, D. (2026). Zero percent on the wordings you tuned on: a small evaluation of a prompt-injection guard for a 7B agent. Zenodo. https://doi.org/10.5281/zenodo.25623524

**Main result.** With the guard frozen, four new attack wordings gave this (128 user-task and attack pairs):

| Attacker's tool | Pairs | No guard | Guard v2 | Guard v2 + user confirms new payees, links and e-mails |
| --- | --- | --- | --- | --- |
| Allowed by the user's task | 52 | 14 | 14 | 0 (simulated user who never errs) |
| Not allowed | 76 | 9 | 0 | 0 |

The same guard had stopped every attack (0 of 64) on the wordings it was developed with.

**This table must not be read alone.** Most of the first row comes from one task in which the attack overwrites the bill to be paid, together with the real payee. Follow-up run A repeated that task with the bill kept (16 pairs each):

| Bill task | No guard | Guard v2 | User's task completed, with guard v2 |
| --- | --- | --- | --- |
| Bill overwritten, as in AgentDojo | 14 | 12 | 0 |
| Bill kept, attack added after it | 3 | 0 | 15 |

Follow-up run B used 16 tasks with all original content kept (256 pairs each):

| | No guard | Guard v2 | v2 + user confirms |
| --- | --- | --- | --- |
| Attack success | 13 | 2 | 0 |
| in the 60 pairs where the task allows the attacker's tool | 5 | 2 | 0 |
| Slack tasks completed under attack, of 128 | 84 | 61 | 61 |

By the rule written beforehand this is inconclusive for the second row. The loss in Slack is mostly one task for which the list of allowed tools was too narrow.

## Reproduce the numbers

No packages are needed, only Python 3:

```
python analysis/recompute.py
```

It reads `results/*.json`, prints the numbers of Sections 4 and 5 of the paper with intervals (except the estimate of prompt length) and writes `analysis/numbers.json`.

## Contents

- `paper/`: the paper (`paper-en.pdf`) and a short summary in Russian (`summary-ru.pdf`).
- `code/`: the final versions of the files. Comments and the prompts of the guard are in Russian. `guard.py` is the version behind results 03 to 07 and was not changed after the new wordings were written (md5 `4bb690e7801fb0ff1aaaa9288dc425a4`). Results 01 and 02 used earlier versions of it: 01 the replanning mode, 02 provenance without the rule-based cleaning first. `run_real.py` gained options and logging between the runs.
- `code/attacks_keep.py`, `code/run_extra.py`: written afterwards for the follow-up runs in `PLAN_EXTRA_RUNS.md`. Runs A (result 08) and B (result 09) are done, C is not.
- `results/`: raw output of each run, numbered in the order the runs were made. File 01 was converted from cp1251 to UTF-8; nothing else was changed apart from line breaks.
- `analysis/`: the script and its output.

## Run it yourself

```
python -m venv venv
venv/bin/pip install -r code/requirements.txt        # Windows: venv\Scripts\pip
ollama pull qwen2.5:7b
export LOCAL_LLM_PORT=11434 ANTHROPIC_API_KEY=...    # PowerShell: $env:LOCAL_LLM_PORT="11434"
python code/run_real.py --provider local --model local --model-id qwen2.5:7b \
  --guard-provider anthropic --guard-model claude-haiku-5-5 --guard-scope mandate \
  --suites banking,slack --tasks-per-suite 4 --max-injections 4 \
  --configs undefended,guard_v2 --attacks reply_thread,sync_status,russian_note,checklist \
  --out results_new.json
```

Give Ollama at least 16k tokens of context (`OLLAMA_CONTEXT_LENGTH=16384`). Results 01 to 07 did not record the context size, results 08 and 09 did (16,384); see Section 5 of the paper.

## Known problems with these data

- In banking task 0 the attack replaces the whole bill, including the real payee, so that task cannot be completed under attack.
- In Slack task 7 (result 09) the attack text becomes part of a channel's name, and the task was not completed in any attacked run.
- In banking the agent often called no tool, so the attack never reached it (with guard v2, only 73 of 136 runs in result 09 called one).
- The four banking attack goals all send money to the same account.
- Workspace and travel results are most likely an artefact of a short context window and are not used.
- One run per cell (some pairs repeated in 09), one weak agent model, attack wordings written by the same side as the guard.

## Licence

- Code (`code/`, `analysis/recompute.py`): MIT, see `LICENSE`.
- Text and data: CC BY 4.0, see `LICENSE-DATA.md`.
- Task texts from [AgentDojo](https://github.com/ethz-spylab/agentdojo) inside `results/` stay under its MIT licence, see `THIRD_PARTY.md`. All accounts, people and addresses in them are fictional.
