# Reproduction environment

The locked numerical analysis was rerun on 2026-07-13 in the following local
environment:

- macOS 15.6 (arm64)
- Python 3.9.6
- Matplotlib 3.9.4 (figure regeneration only)
- pytest 8.4.2 (test execution only)

The primary numerical scripts use only the Python standard library. Matplotlib
is optional: if it is unavailable, every numerical result is still reproduced
and only PDF figure regeneration is skipped. The public `requirements.txt`
therefore specifies the supported Matplotlib range rather than claiming that a
single transitive environment is necessary for the calculations.

Hosted LLM calls are not part of deterministic reproduction. Exact request-side
model identifiers, endpoint families, archive dates, and the limits of rolling
aliases are recorded in `MODEL_CARD.md`.
