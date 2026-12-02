# Contributing to splitaudit

Thanks for taking the time to help. Bug reports, fixes, new checks, docs and
examples are all welcome.

## Before you start

For anything bigger than a typo, please open an issue first so we can agree on
the approach before you put time into it. Every change to `main` goes through a
pull request that links to an issue.

## Setting up

```bash
git clone https://github.com/<your-username>/splitaudit.git
cd splitaudit
python -m venv .venv
source .venv/bin/activate      # on Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m pytest
```

## Making a change

1. Create a branch from `main`, for example `fix/123-index-handling`.
2. Write a test that fails without your change, then make it pass.
3. Run the whole suite with `python -m pytest`. It should pass on Python 3.10
   and newer.
4. Add a line under `[Unreleased]` in `CHANGELOG.md`.
5. Open a pull request, describe what changed and why, and link the issue
   (`Fixes #123`).

CI runs the tests on Linux and Windows for every pull request.

## Code guidelines

- Keep runtime dependencies to numpy and pandas. Optional extras are fine for
  examples and benchmarks but not for the package itself.
- New public parameters should be keyword arguments with defaults that keep
  existing behaviour unchanged.
- Public functions need a docstring that explains the parameters and what is
  returned.
- Split functions return a `SplitResult` or `CVResult`. Indices are row
  positions (0 to n-1), never index labels.
- Follow PEP 8 and keep comments short and useful.

## Adding a split strategy

1. Add a private `_<name>_split()` function in `splitaudit/split.py` that
   returns a `SplitResult` with useful metadata.
2. Dispatch to it from `split()` and validate the new arguments there.
3. Add `tests/test_split_<name>.py`, including a test that the result passes
   `audit()`.

## Adding an audit check

1. Add a private `_check_<name>()` function in `splitaudit/audit.py` that
   appends `Finding` objects to the report. Use a stable `id`, a severity of
   `error`, `warn` or `info`, and put the numbers behind the finding in
   `evidence`.
2. Call it from `audit()` behind an opt-in keyword argument.
3. Add a weight for the new finding in `splitaudit/score.py` if it should
   affect the score.
4. Add tests for a clean case, a leaky case and bad input.

## Reporting bugs and asking questions

See [SUPPORT.md](SUPPORT.md).

## Code of conduct

Everyone taking part is expected to follow the
[code of conduct](CODE_OF_CONDUCT.md).

## License

By contributing you agree that your contributions are licensed under the MIT
License.
