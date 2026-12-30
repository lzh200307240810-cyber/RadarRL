# Repository Guidelines

## Project Structure

This project is an initial scaffold. Use the existing directories to organize new work.

- Keep simulation code in `engine/`. Place shared world definitions in `engine/core/world.h` and component logic in `entities/`, `physics/`, `sensors/`, or `channel/` under `engine/`. Keep language bindings in `engine/bindings/`.
- Put policy code in `python/agent/`, environment logic in `python/env/`, and observation processing in `python/perception/`.
- Store simulation scenarios in `scenes/` and Unity assets in `visulization/unity_project/`. Preserve the existing spelling of `visulization` in paths.
- Place automated tests in `tests/`.

## Local Development

Run commands from the repository root. Both Python entry points are empty, so these commands currently exit without producing results.

- `python python/train.py` runs the training entry point.
- `python python/evaluate.py` runs the evaluation entry point.

No engine build system or dependency manifest is configured. When introducing either, document the prerequisites and exact setup and build commands here.

## Coding Style and Naming

No formatter or linter is configured. Use these conventions for new code.

- Follow PEP 8 for Python. Use four spaces per indentation level, `snake_case` for modules and functions, and `PascalCase` for classes.
- For C++ files, use four spaces, lowercase filenames such as `world.h`, and matching header and source names.

## Testing

Use Python's standard-library `unittest` for initial Python tests. Name files `test_*.py` and methods `test_*`. For example, add `test_reset_clears_state` in `tests/test_env.py` when implementing environment reset.

Run `python -m unittest discover -s tests -p "test_*.py"`. The suite is currently empty. Check the reported test count before claiming a pass. No coverage threshold is configured.

## Commits and Pull Requests

This workspace has no Git history to establish a commit convention. Use short, imperative subjects such as `Add environment reset tests`.

Describe the behavior change, link relevant issues, and list verification commands and results. Include a screenshot for visible Unity changes.
