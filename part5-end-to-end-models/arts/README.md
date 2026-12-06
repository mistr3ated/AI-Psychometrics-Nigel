# ArTS Implementation

Reimplementation of Do, Kim, and Lee (2024), "Autoregressive Score Generation for Multi-trait Essay Scoring".

This share folder contains the runnable notebook, project notes, and optimization/result artifacts. Raw data and label-level prediction-pair files are intentionally excluded because the ASAP/ASAP++ data should not be redistributed here.

## Included

- `arts_replication.ipynb` - cleared-output notebook for reproducing the pipeline.
- `results/per_prompt_qwk.csv` - corrected per-fold, per-prompt QWK results.
- `results/fold_*_epoch_log.csv` - training/validation optimization logs.
- `results/replication_fidelity.jpg` - result comparison figure.

## Not Included

Place these files next to `arts_replication.ipynb` locally before running the notebook:

- `training_set_rel3.tsv`
- `Prompt-1.csv` through `Prompt-6.csv`

## Figure Notes

`results/replication_fidelity.jpg` compares the Psychometrics.ai implementation against the paper using two
equal-scale dumbbell panels. The y-axis is ordered by `Psychometrics.ai QWK - paper QWK`,
so the largest shortfalls appear at the top and the largest gains at the bottom.

Color key:

- Pink - paper
- Green - Psychometrics.ai higher
- Amber - Psychometrics.ai lower

The final figure uses the title "Psychometrics.ai implementation of Do et al. (2024)",
a white background, centered title/panel headings, larger axis/key fonts, and y-axis
labels for `Trait` and `Prompt`.
