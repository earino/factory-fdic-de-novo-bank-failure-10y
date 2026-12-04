---
license: other
license_name: upstream-terms-preserved
license_link: LICENSE.md
task_categories:
- tabular-classification
configs:
- config_name: default
  data_files:
  - split: train
    path: extract/public/train.csv
  - split: validation
    path: extract/public/eval.csv
  - split: test
    path: extract/private/holdout.csv
---

<!-- dataset-factory:links -->
**Dataset Factory · v-d76d516eaf95888d**

[Dataset website](https://earino.github.io/factory-fdic-de-novo-bank-failure-10y/versions/v-d76d516eaf95888d/) · [GitHub release](https://github.com/earino/factory-fdic-de-novo-bank-failure-10y/releases/tag/v-d76d516eaf95888d) · [Hugging Face](https://huggingface.co/datasets/earino/factory-fdic-de-novo-bank-failure-10y/tree/v-d76d516eaf95888d) · [Catalogue](https://earino.github.io/dataset-factory-site/)

Artifact: 5d22b455d77f500ae51f91e206e8a4c60cf59bd0aaa92dfedd0a09a674e0799f
<!-- /dataset-factory:links -->

# Ten-year failure of newly chartered FDIC-insured banks from first year-end Call Report conditions

Will a newly chartered FDIC-insured bank fail within ten years of its first year-end Call Report?

Derived from Federal Deposit Insurance Corporation (FDIC). This is not its official product.

Prediction time: At the first year-end Call Report date (REPDTE, December 31) after establishment; only that report's fields are used.

Evaluation scope: `retrospective_research`. Public validation is development data. The downloadable labeled holdout is public; it is not cryptographically sealed. No final holdout benchmark score is claimed.

## Measured baseline

The existing runner was used unchanged on public validation. See `evaluation.json` for rows, controls, per-year results and limitations.

```json
{
  "full_model": {
    "auc": 0.5776962168266517,
    "brier": 0.11568607093115253
  },
  "majority_prior": {
    "auc": 0.5,
    "brier": 0.11772231608405523
  },
  "calendar_identity": {
    "auc": 0.5,
    "brier": 0.11772231608405523
  }
}
```

## Limitations

- Left truncation: banks that fail before their first year-end Call Report are excluded, so the cohort is survivor-conditioned.
- De novo identification relies on establishment date and predecessor fields; some recharters, conversions, or holding-company charters may be misclassified.
- Failure is rare and the de novo subset is smaller than all FDIC failures; class imbalance and limited holdout events constrain inference.
- One row per bank and no within-bank history: the model cannot use deterioration after the first report; this is deliberate to avoid cross-row leakage.
- Ten-year label windows overlap calendar time across cohorts; cohorts are bank-disjoint but share macro shocks (1990s, 2008-2012), so performance is regime-dependent.
- Call Report forms and accounting definitions changed over 1990-2009; not all fields are comparable across the full window.
- FDIC data are current-vintage and may be revised; they do not prove what was operationally available at each historical decision instant.
- The target uses only RESTYPE=FAILURE; the FAILED flag includes assisted mergers and payoffs and is not used as the label.
- Only FDIC-insured banks and savings institutions are covered; credit unions, foreign bank branches, and nonbank lenders are excluded.
- The data.gov designation is U.S. government public domain, not a worldwide dedication; bank names, logos, and trademarks remain third-party rights, and FDIC endorsement must not be implied.
- API pagination and rate limits, plus missing early-year fields, require explicit handling; no metrics are reported here.
- Current-vintage FDIC BankFind data may be revised and do not prove what was operationally available at each historical decision instant.
- Annual December snapshots only; the first downloaded December report can be left-truncated for establishments before 1990.
- De novo identification uses ESTYMD and NEWCERT successor links; recharters, conversions or holding-company charters may be misclassified.
- Failure is rare; class imbalance and limited holdout events constrain inference.
- Ten-year windows overlap calendar time across cohorts and share macro shocks.
- Call Report forms and accounting definitions changed over 1990-2009.
- Failure data completeness is assumed; rows whose ten-year window extends beyond the latest observed failure date are excluded and counted so an unobserved failure cannot become a negative label.
- Only FDIC-insured banks and savings institutions are covered.
- Missing optional financial features are retained as missing, not imputed as zero.
- No full row-level availability ledger; training_label_timing is unverified.
- Every bank in a given cohort shares one December 31 report date, so a day-level cluster key built from the prediction instant would collapse an entire vintage into one cluster. The shipped establishment date is used as the row entry date for independence bookkeeping; it is a pre-outcome institution fact, not a feature of the failure process.
- No uncertainty interval; observed differences do not establish universal headroom

## Loading and reproduction

Verify all downloaded files with `verify_dataset.py`. CSV splits live under `extract/`; `meta.json` declares the target and identifiers. `MANIFEST.json` binds data, source snapshot, code and measured evidence.

To reconstruct without network source drift, extract `source-snapshot.tar.gz` into a new cache directory, install `reproduction/requirements.txt` in an isolated Python environment, then run `python reproduction/dataset_run.py --output NEW_EMPTY_DIRECTORY --source-cache CACHE_DIRECTORY`. Compare the qualification artifact digest with this manifest. This performs full validation and baseline evaluation and may need worker resources.

See `LICENSE.md` for source terms and preserved attribution.
