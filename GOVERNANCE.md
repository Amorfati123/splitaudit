# Governance

## Maintainer

splitaudit is maintained by Shikhar Shukla (University of Kentucky), who
reviews and merges pull requests, plans releases and makes final decisions on
scope and design.

## How decisions are made

Changes are discussed in public issues. Anyone can propose a change by opening
an issue or a pull request. The maintainer decides based on whether the change
fits the scope below, keeps the package correct and easy to use, and does not
add runtime dependencies. Reasons for declining a proposal are given in the
issue.

Contributors who make several substantial contributions will be invited to
become maintainers with merge rights. With more than one maintainer, decisions
are made by consensus in the issue tracker, and the original maintainer breaks
ties.

## Scope

splitaudit covers making splits and cross-validation folds for tabular data and
checking them for leakage. Model training, feature engineering and general data
validation are out of scope.

## Releases and versioning

The project follows semantic versioning. Before 1.0.0, minor releases may
contain breaking changes, which are always listed in `CHANGELOG.md`. Each
release is tagged on GitHub.

## Code of conduct

All project spaces follow the [code of conduct](CODE_OF_CONDUCT.md). Reports go
to the maintainer and are handled privately.
