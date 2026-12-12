# Improvement of "Displacement or Complementarity? The Labor Market Impact of Generative AI" (Chen, Srinivasan and Zakerinia)

Wilbur Xinyuan Chen, Suraj Srinivasan and Saleh Zakerinia, "Displacement or Complementarity? The Labor Market Impact
of Generative AI", Harvard Business School Working Paper 25-039, December 2024 (also AMCIS 2025 Proceedings).

**What was improved, and how it was checked: see the report, [IMPROVEMENT-REPORT.md](IMPROVEMENT-REPORT.md).**

This repository holds the code of one improvement made by the census of quantitative analyses of AI and the US economy.
It was carried out on 11 December 2026. It holds code, notes and tests only. It holds no data, real or made up.

## What is original and what is improved

| Folder | What it holds | Who wrote it |
|---|---|---|
| `original/` | A README: the authors published no code or data, and where we looked | (nothing of the authors' to copy) |
| `improved/` | Python code for the chain to Table 7 (O*NET task scores, task labels, the firm by quartile postings panel, synthetic difference-in-differences, weighted Poisson), every unstated choice a switch, and tests | the census project |

## How to get the data

None of the data is in this repository, and none of the private data was obtained in the improvement.

- **Job postings**: Lightcast (formerly Burning Glass), commercial, by licence from Lightcast; also offered to some
  universities by institutional subscription.
- **Task labels** (each O*NET task rated E0 to E3 by GPT-4o with the authors' rubric): not published. From the authors
  on request, or made again with `improved/code/02_labels.py` and a paid OpenAI key (about 19,265 calls).
- **O*NET task statements and ratings**: public (CC BY 4.0), https://www.onetcenter.org/dl_files/database/ ;
  addresses and hashes in `improved/inputs/SOURCES.tsv`.

## Running

Python 3 with pandas, numpy and statsmodels; R with synthdid and fixest only for the test oracles. See
`improved/README.md` for the commands, the switches, and two files to add before running (the authors' rubric and the
test oracle files).
