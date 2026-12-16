# Dependency maintenance

SCAN supports Python 3.11–3.13. The [project manifest](../pyproject.toml) pins CrewAI,
and [`uv.lock`](../uv.lock) records the full dependency tree. Install it with
`uv sync --locked` to catch any mismatch between the two files.

## Compatibility bounds

CrewAI still requires OpenAI <3 and Pydantic <2.13. Its instructor dependency
requires Rich <15. Dependabot excludes only those incompatible version ranges;
updates within the supported ranges remain enabled. Reevaluate and remove each
exclusion when upgrading CrewAI or instructor to a version that supports it.
The `mypy*` group pattern includes `mypy[faster-cache]` in development updates.

## ChromaDB advisory history

[Issue #128](https://github.com/iLevyTate/SCAN/issues/128) closed on 9 December 2026.
CrewAI 1.15.51 and 1.15.52 list ChromaDB as an optional extra. SCAN uses the base
package, so the lockfile contains no ChromaDB package. [Crew memory is disabled](../scan/main.py).
Recheck the dependency tree and advisories before enabling that extra.

The October 2026 update to CrewAI 1.15.30 allowed MCP 1.30.0 and uv 0.13.5, along
with patched versions of Pillow and filelock. At that time, CrewAI still required
`chromadb~=1.5.9`. The audit identified four distinct server advisories with no listed fix.

- GHSA-f4j7-r4q5-qw2c: server code injection through remote model loading.
- GHSA-36p7-vc44-83pf: server code injection during collection updates.
- GHSA-xph7-9rjv-w5fr: authorization scope enforcement.
- GHSA-2wm9-hf6c-p5cr: collection authorization validation.

## Verification

- `uv lock --check` and `uv sync --locked`
- Ruff lint/format, mypy, and the existing pytest coverage gate
- CI tests Python 3.11, 3.12, and 3.13.
- Export the locked production requirements and run `pip-audit` to reassess
  advisories; retain the Python marker-specific versions in the export.
