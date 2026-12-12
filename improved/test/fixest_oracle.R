# Test oracle only: fixest::fepois on a MADE UP panel written by run_tests.py. Writes tau and se to a file that
# run_tests.py compares and then deletes. Usage: Rscript fixest_oracle.R panel_with_w.csv out.tsv
suppressMessages(library(fixest))
a = commandArgs(trailingOnly = TRUE)
d = read.csv(a[1])
m = fepois(y ~ D | unit + t, data = d, weights = ~w, cluster = ~firm_id, ssc = ssc(adj = FALSE, cluster.adj = TRUE))
cat(sprintf("tau\t%.12f\nse\t%.12f\nnobs\t%d\n", coef(m)["D"], se(m)["D"], nobs(m)), file = a[2])
