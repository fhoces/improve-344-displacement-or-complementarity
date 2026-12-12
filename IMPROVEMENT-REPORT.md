# Improvement report: Displacement or Complementarity? The Labor Market Impact of Generative AI

| | |
|---|---|
| Study | Displacement or Complementarity? The Labor Market Impact of Generative AI |
| Authors | Wilbur Xinyuan Chen, Suraj Srinivasan and Saleh Zakerinia, 2024 |
| Version used | Harvard Business School Working Paper 25-039, December 2024, 45 pages |
| Census score before | 3 of 7: method described in detail; no code or data published |
| Census score after | 4 of 7: code written from the paper; mark "our code" |
| Date | 11 December 2026 |
| Done by | Claude Opus 5.5 (search, plan and code) and Claude Opus 5.5 (coordination and checks), under the census project's improvement protocol |
| Cost | About 8 dollars at list prices (search, plan and code 6.73; coordination and filing about 1.5) |

## 1. Summary

The paper estimates that job postings fell about 17 percent for occupations most exposed to automation by
generative AI, but the authors published no code, the job postings are commercial and the task labels were never
published. This repository adds code, written from the paper, for every step from the O*NET task list to the
estimate of Table 7, column 2, with every step the paper leaves open as a named switch. The new score of 4 means the
whole calculation now exists as code; it cannot be run to the paper's number without the postings and the labels.

## 2. What the authors published

The working paper and a conference version. No code, no data and no task labels. The places searched on 11 December
2026 and what each returned are in `original/README.md`.

## 3. What was improved

`improved/code/01_onet.py` builds the O*NET task list with importance weights. `02_labels.py` builds the labelling
prompt around the authors' rubric and parses the answers; it calls no model unless a key is given. `03_scores.py`
turns labels into the automation and augmentation scores and their quartiles. `04_panel.py` turns postings into a firm
by quartile by quarter panel, 2019 to mid 2024. `05_sdid.py` and `sdid.py` estimate the synthetic
difference-in-differences with a bootstrap standard error. `06_poisson.py` and `ppml.py` estimate the weighted Poisson
model of Table 7, column 2. `run_all.py` runs them in order.

## 4. How it was checked

21 tests, all passed, run by the code agent and again from a fresh copy by the coordinating agent. On public data:
the O*NET task and occupation counts; the synthetic difference-in-differences on the California Proposition 99
panel, which matches R synthdid to nine decimals (-15.603827873) and the published -15.6, with unit and time weights
within 6e-16 of R's; and the whole chain end to end on the real O*NET task list with made-up labels and postings.
On made-up files: planted effects come back, and the Poisson routine matches statsmodels with unit dummies and R
fixest (estimate and clustered standard error). No number from made-up files is kept. The code has never run on
the real postings, so there is no comparison with Table 7.

## 5. What it does not do

It does not reproduce the paper's estimates. It holds no postings and no task labels, and it does not make the labels
(that takes paid calls to another company's model). The optional time weights in the Poisson model are recorded as a
switch but not written. The code follows the December 2024 version; a later revision may have changed Table 7.

## 6. Choices the paper does not state

Nineteen, each a switch with a default, in `improved/out/choices.tsv` with the paper line it rests on. The main ones:
the O*NET release (the paper says 25.1, but its counts of 19,265 tasks and 923 occupations match release 27.2
exactly, so 27.2 is the default); equal weights for the 1,312 tasks with no importance rating; how a posting is
matched to an occupation; which firm by quartile units enter; the bootstrap unit; and the weights in the Poisson model.

## 7. How to get the data

Job postings: Lightcast, by licence. Task labels: from the authors on request, or made again with a paid OpenAI key.
O*NET: public, addresses and hashes in `improved/inputs/SOURCES.tsv`. The repository holds no data.

## 8. How to run it

Python 3 with pandas, numpy and statsmodels. From `improved/code/`:
`python3 run_all.py --labels LABELS.csv --postings POSTINGS.csv --work ../out/run`. The tests, from `improved/test/`,
after adding the two files named in `improved/README.md`: `python3 run_tests.py --reps 200`.

## 9. Files

`original/`: a README on what the authors published and where we searched. `improved/`: `code/` (the scripts, the
prompt file), `test/` (tests, made-up data generator, R oracle scripts, last result), `out/` (choices, checks and
O*NET counts), `inputs/` (addresses and hashes of the public O*NET files, not the files), and `README.md`.
