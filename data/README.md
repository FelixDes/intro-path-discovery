# data

Only `sample/` is committed: a synthetic LinkedIn export (all people are fictional) used by
the demo mode, the CLI examples and the tests.

Everything else in this folder is git-ignored, because a real export contains personal data
of third parties and the repository is public. Suggested layout:

- `raw/<member>/`: unpacked LinkedIn exports of team members
- `profiles/`: enriched profiles (JSON list of `Person`)
- `eval/`: labeled validation sets
- `logs/llm_calls.jsonl`: LLM call trace written by `LLMClient`
