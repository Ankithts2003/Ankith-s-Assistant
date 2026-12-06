# Projects

## EvalGate CI

A regression-test gate for RAG applications. Stack: Python, FastAPI, Next.js, PostgreSQL, GitHub Actions.

- Tests a RAG app against 88 golden questions on every pull request and returns pass, fail, or inconclusive.
- Uses bootstrap statistics, pinned baselines, and fixed score floors so quality cannot decline unnoticed.
- Caught an injected prompt bug. Fact coverage dropped from 0.85 to 0.14. The measured detection limit was about a 0.12 drop, checked on deterministic and Ollama targets.
- Ankith built the FastAPI backend, the PostgreSQL run history, the Next.js dashboard, and the GitHub Actions workflow that posts reports on pull requests.

This is his strongest project.
