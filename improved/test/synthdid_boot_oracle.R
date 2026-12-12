# Test oracle only: R synthdid estimate and bootstrap se on a MADE UP matrix written by run_tests.py.
# Usage: Rscript synthdid_boot_oracle.R Y.csv N0 T0 reps out.tsv
suppressMessages(library(synthdid))
a = commandArgs(trailingOnly = TRUE)
Y = as.matrix(read.csv(a[1], header = FALSE))
est = synthdid_estimate(Y, as.integer(a[2]), as.integer(a[3]))
set.seed(1)
se = sqrt(vcov(est, method = "bootstrap", replications = as.integer(a[4])))
cat(sprintf("tau\t%.12f\nse\t%.12f\n", as.numeric(est), se), file = a[5])
