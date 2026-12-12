# Test oracle only (not part of the chain): R synthdid on california_prop99, bundled with the package.
suppressMessages(library(synthdid))
data(california_prop99)
setup = panel.matrices(california_prop99)
est = synthdid_estimate(setup$Y, setup$N0, setup$T0)
w = attr(est, "weights")
out = commandArgs(trailingOnly = TRUE)[1]
write.csv(setup$Y, file.path(out, "prop99_Y.csv"))
write.csv(data.frame(omega = w$omega), file.path(out, "prop99_omega.csv"), row.names = FALSE)
write.csv(data.frame(lambda = w$lambda), file.path(out, "prop99_lambda.csv"), row.names = FALSE)
cat(sprintf("tau\t%.12f\nN0\t%d\nT0\t%d\n", as.numeric(est), setup$N0, setup$T0), file = file.path(out, "prop99_r.tsv"))
cat(sprintf("synthdid_version\t%s\n", as.character(packageVersion("synthdid"))), file = file.path(out, "prop99_r.tsv"), append = TRUE)
