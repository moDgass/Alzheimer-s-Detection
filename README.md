# Five-group Alzheimer's research benchmark

[Results notebook](Alzheimers%20Detection.ipynb) · [Aggregate report](results.json) · [Evaluation code](study.py)

How much does performance change when the model is given cognitive assessment scores? I compared five existing labels in a coursework dataset with 1,737 distinct participants. The analysis is cross-sectional. It cannot predict progression or support a clinical decision.

| Feature set | Accuracy | Balanced accuracy | Macro F1 |
|---|---:|---:|---:|
| Training majority | 35.16% | 20.00% | .1041 |
| Age and seven structural measurements | 41.79% | 39.75% | .3791 |
| Same inputs plus eight cognitive scores | 66.57% | 60.46% | .5941 |

The cognitive model identifies 54 of 62 AD records but only 3 of 16 SMC records. Small groups make estimates unstable. Cognitive tests may be part of the diagnostic process itself. Treat the second model as a sensitivity check on label overlap. There is no independent clinical validation and the coursework data has been explored previously.

## Who changed groups?

On the same 347 held-out participants, adding cognitive scores corrected **103** errors and introduced **17**. Balanced accuracy increased by **20.71 percentage points** (95% paired bootstrap interval **14.32–26.93**). Results differed by group. For SMC, one record moved from wrong to correct and two moved the other way.

The [aggregate report](results.json) includes gains, losses and changes in recall for all five groups. Each of 5,000 seeded draws resamples the paired correctness differences within each group. Group counts stay fixed and each group carries equal weight. This measures test-sample variation with the models held fixed. The interval does not account for training variation or possible overlap between cognitive tests and the labels.

## Evaluation

The workbook supplies 1,390 training records and 347 evaluation records through Test_data. One record per participant is required in every sheet. The script checks exact ID sets and matching partition flags before a one-to-one join. Its explicit feature lists exclude RID, split flags, diagnosis, FDG_PET and unreviewed columns.

Five stratified training folds select logistic regression regularization by mean balanced accuracy. Median imputation, scaling and class weighting are refit inside each fold. The report includes the full search, class recalls and confusion matrices in CN, SMC, EMCI, LMCI, AD order. No records or fitted models are written.

## Run

Read the checked-in results without the workbook. To regenerate them, use an authorized local copy of the original workbook with the Diagnosis target, Cognitive score and Data sheets. Column names and positions are defined in [study.py](study.py). Use Python 3.13 or 3.14.

```sh
python -m pip install -r requirements.txt
python -m unittest
python study.py --workbook path/to/workbook.xlsx
```

The notebook uses the saved results unless the original workbook is present. Tests use synthetic tables. Keep individual-level data out of new commits. No permission to redistribute the underlying data is implied.
