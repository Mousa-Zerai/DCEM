# Contributing to DCEM

Thank you for helping. Bug reports, data for validation and code are all welcome.

## Reporting a problem
Open an issue with the *Bug report* template: the command or code you ran, what you expected,
what happened, and the output of `dcem --version` and `python --version`.

## Proposing a change
1. Fork the repository and create a branch from `main` (e.g. `fix/heat-pump-cop`).
2. Install for development:
   ```bash
   pip install -e ".[dev]"
   pre-commit install          # optional: runs ruff on every commit
   ```
3. Make the change, with a test in `tests/` that fails without it.
4. Check locally:
   ```bash
   ruff check .
   pytest -m "not network"     # offline tests (fast)
   pytest -m network           # downloads a little ERA5 data
   ```
5. Add a line to `CHANGELOG.md` and open a pull request. CI runs the tests on macOS, Windows
   and Linux with Python 3.10, 3.12 and 3.13.

## Model changes
Changes to defaults or equations must say what evidence supports them. If a change affects
the calibrated presets, re-run `validation/validate_demand_ukpn.py` and report the
test-year scores before and after in the pull request.

## Validation data
Raw datasets are not committed (`data/raw/` is ignored). Add a download link, licence and
download date to `validation/README.md` instead; commit only aggregated results.
