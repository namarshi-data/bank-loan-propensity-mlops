# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- Model selection is now honest: the model, its settings and the decision
  threshold are all chosen with stratified 5-fold cross-validation on the 80%
  training customers, and the 996-customer test set is scored once, at the end.
  v1.0.0 chose the model and the threshold on the same holdout it reported.
- 37 candidates are compared (the seven v1.0.0 model families, with small
  settings grids for decision tree, random forest and gradient boosting), ranked
  by PR-AUC. The champion is gradient boosting with 200 trees, learning rate 0.1
  and depth 4 (v1.0.0: 100 trees, depth 3).
- The decision threshold is chosen on out-of-fold training predictions: 0.56
  (v1.0.0: 0.49 as documented, chosen on the holdout).
- Reported results, old and new (`reports/results.json`,
  `reports/baseline_v1.0.0_pipeline_output.txt`):

  | | Precision | Recall | F1 | ROC-AUC | PR-AUC |
  |---|---:|---:|---:|---:|---:|
  | v1.0.0 holdout | 0.9495 | 0.9792 | 0.9641 | 0.9991 | not reported |
  | Test set, scored once | 0.9789 | 0.9688 | 0.9738 | 0.9993 | 0.9946 |
  | 5-fold CV mean | 0.9716 | 0.8777 | 0.9217 | 0.9976 | 0.9810 |
  | 5-fold CV std | 0.0120 | 0.0332 | 0.0157 | 0.0008 | 0.0067 |

- README, model card and results summary now report these figures, explain how
  to read them, why the data separates so easily, the limitations and next
  steps. The feature importance chart is redrawn from the new model.

### Added

- `src/model_selection.py`: cross-validated model and threshold selection, and
  a single test-set scoring function.
- `src/separability.py`: acceptance rates by the strongest attributes and the
  cross-validated score of a two-question rule, from training customers only.
- `reports/`: committed CV, test, threshold-scan, separability and baseline
  outputs, so every README figure traces to a file.
- Tests for the stratified split, the training-only spend median, and that
  flipping every test label changes neither the chosen model nor the threshold.
- `CLAUDE.md` with the rules for working in this repository.

### Fixed

- The monthly spend median behind `ValueSegmentScore` is now learned from
  training customers only (v1.0.0 used all customers, test set included). The
  value is 1.5 either way on this data, so no feature changes.

## [1.0.0] - 2026-12-01

Baseline as published before the honest-evaluation fix.

[Unreleased]: https://github.com/namarshi-data/bank-loan-propensity-mlops/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/namarshi-data/bank-loan-propensity-mlops/releases/tag/v1.0.0
