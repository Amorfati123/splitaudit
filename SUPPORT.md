# Getting help

## Questions and bug reports

Please use the [issue tracker](https://github.com/Amorfati123/splitaudit/issues).
There are templates for bug reports, feature requests and questions.

A good bug report includes:

- the splitaudit, Python, numpy and pandas versions
  (`python -c "import splitaudit, numpy, pandas, sys; print(splitaudit.__version__, sys.version, numpy.__version__, pandas.__version__)"`)
- a small, self-contained example that shows the problem, using made-up data
- what you expected and what happened, with the full traceback if there is one

Please do not post real patient data or anything else you are not allowed to
share. A few synthetic rows with the same column types are almost always enough.

## Response times

splitaudit is maintained by one person alongside research work. I aim to reply
to new issues within a week. Bugs that give wrong results are fixed first.

## Security issues

If you find a problem that should not be discussed in public, use GitHub's
private vulnerability reporting on the repository's Security tab.

## Supported versions

Fixes go into the latest release. The package supports Python 3.10 and newer and
the numpy and pandas versions listed in `pyproject.toml`.
