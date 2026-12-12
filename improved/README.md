# Row 344: code written from the paper (no data)

"Displacement or Complementarity? The Labor Market Impact of Generative AI", Wilbur Xinyuan Chen, Suraj Srinivasan
and Saleh Zakerinia, Harvard Business School Working Paper 25-039 (December 2024). The authors published no code and
no data. This folder holds code written from the working paper for the chain of its main output, Table 7 column 2
(Poisson estimate -0.169, s.e. 0.0882, for occupations in the top quartile of automation exposure after the release
of ChatGPT). Written 2026-12-11 by an Opus 5.5 agent of the census project, under the census project's improvement protocol.


The chain cannot be run here: the job postings are Lightcast's (commercial) and the authors' task labels (GPT-4o
calls) are not published. The code is tested on a public benchmark and on tiny made-up files (test/RESULT.txt).

## Scripts (code/)

| Script | What it does |
|---|---|
| 01_onet.py | O*NET task list with importance weights (IM scale); prints task and occupation counts; optional cross-check of the task set against Eloundou et al.'s file |
| 02_labels.py | Task labels E0 to E3: builds the prompt (prompt_task_exposure.txt around the Appendix A rubric, rubric_appendix_A.txt), sends it to a client, parses the answer. Clients: a stub (tests), OpenAI (written, never called here), or a labels file |
| 03_scores.py | Automation score (E1 1, E2 0.5, E0 and E3 0, importance-weighted) and augmentation score (1 minus the sum of squared shares of exposed and non-exposed tasks); quartiles, 1 = top |
| 04_panel.py | Postings to a balanced firm by quartile by quarter panel, 2019Q1 to 2024Q2; treated = quartile 1, controls = quartiles 3 and 4 |
| 05_sdid.py, sdid.py | Synthetic difference-in-differences (numpy, the defaults of R synthdid 0.0.9) with a bootstrap standard error; writes the unit weights |
| 06_poisson.py, ppml.py | Poisson with unit and quarter fixed effects (unit effects concentrated out), SDID unit weights on controls, standard errors clustered by firm: Table 7 column 2 |
| run_all.py | Runs 01 to 06 in order with the switches |

## Inputs and their layout

- O*NET task statements and task ratings, public (CC BY 4.0), from https://www.onetcenter.org/dl_files/database/ :
  inputs/onet27_2/ (default) and inputs/onet25_1/, with addresses, dates and sha256 in inputs/SOURCES.tsv. The paper
  says O*NET 25.1, but its counts (19,265 tasks, 923 occupations) match 27.2 exactly, not 25.1 (releases in between not tested; out/checks.txt).
- Task labels (not here): CSV with columns soc, task_id, label (E0, E1, E2 or E3), one line per task. From the
  authors on request, or made with `02_labels.py --client openai` (needs the openai package and a paid key; about
  19,265 calls).
- Job postings (not here): CSV with columns posting_id, firm_id, date (YYYY-MM-DD), occ (an O*NET-SOC code such as
  15-1252.00, or a six-digit SOC code with --occ-match soc6). Lightcast job postings, by licence from Lightcast.
- inputs/eloundou_full_labelset.tsv: the task file of Eloundou et al.'s public package, used only to cross-check
  the task set (its GPT-4 labels are not the authors' labels and are not used).

## How to run

    cd code
    python3 run_all.py --labels LABELS.csv --postings POSTINGS.csv --work ../out/run
    # Table 7 column 2: ../out/run/poisson.tsv ; column 1: ../out/run/sdid_estimate.tsv
    # augmentation (columns 3 and 4): add --score augmentation

Switches (each choice and its reason in out/choices.tsv): --onet-dir (O*NET release), --missing-im (01),
--weights and --quartile-weights (03), --score, --occ-match, --units (04), --reps and --boot-unit (05),
--treated-weight (06). Python 3 with pandas, numpy and statsmodels. With about 3,500 units, 1,000 bootstrap
replications of the SDID take long in numpy; try --reps 50 first.

## Tests

    cd test && python3 run_tests.py --reps 200

Checks the scores on a hand example, the prompt and parser, the whole chain on made-up files with a planted effect,
the SDID against R synthdid (estimate, weights, bootstrap standard error) on the made-up matrix and on the public
California Proposition 99 panel, and the Poisson routine against statsmodels with unit dummies and R fixest::fepois, and run_all.py end to end on the O*NET 27.2 task list with made-up labels and postings.
R with synthdid and fixest serves only as a test oracle. Made-up files are written to test/tmp and deleted; only
verdicts are kept (test/RESULT.txt).

## Results kept

out/checks.txt (real public data only), out/choices.tsv, out/tasks.csv (the O*NET 27.2 task list with weights),
out/onet25_1_counts.tsv and out/onet27_2_counts.tsv, out/checks_prop99.tsv, test/RESULT.txt.

## Two files not in the public repository

- `code/rubric_appendix_A.txt`: the authors' labelling rubric, Appendix A of Harvard Business School Working Paper
  25-039 (PDF pages 43 and 44). It is the authors' text and the working paper may not be reproduced without their
  permission, so it is not included. Copy the rubric from the working paper into this file before using
  `02_labels.py` or running the tests.
- `test/oracle/*.csv`: the California Proposition 99 panel and R's weights, which the tests compare against. Make them
  with `Rscript test/oracle_prop99.R` (R with the synthdid package, which bundles the panel).
