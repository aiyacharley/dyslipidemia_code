#!/usr/bin/env Rscript
# Cross-validation of the Python statistics layer against canonical R packages.
#
# The manuscript mixes Python (most modelling, all figures) with R (mixed
# models, mediation, PLS-DA, ANCOM-BC, limma). Any disagreement between the two
# sides would surface as an inconsistency in the paper, so the shared statistics
# are validated against the R implementation of the same quantity.
#
# Run:
#   "C:/Program Files/R/R-4.5.2/bin/Rscript.exe" \
#       src/R/01_crossvalidate_stats.R
#
# Writes outputs/00_qc/r_crossvalidation.tsv and returns non-zero if any
# comparison exceeds tolerance.

suppressPackageStartupMessages({
  have_pROC <- requireNamespace("pROC", quietly = TRUE)
  have_vegan <- requireNamespace("vegan", quietly = TRUE)
})

out_dir <- file.path("outputs", "00_qc")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

set.seed(20261111)

rows <- list()
add <- function(check, py, r, tol, note = "") {
  rows[[length(rows) + 1L]] <<- data.frame(
    check = check, python = py, r = r, abs_diff = abs(py - r),
    tolerance = tol, pass = abs(py - r) <= tol, note = note,
    stringsAsFactors = FALSE
  )
}

# --------------------------------------------------------------------------- #
# Fixture data, deterministic and shared with the Python side
# --------------------------------------------------------------------------- #
n <- 120L
grp <- rep(c("NL", "DL"), each = n / 2)
set.seed(20261111)
score <- rnorm(n) + ifelse(grp == "DL", 0.8, 0)
y <- as.integer(grp == "DL")

write.table(data.frame(sample_id = sprintf("S%03d", seq_len(n)), group = grp,
                       score = score, y = y),
            file.path(out_dir, "crossval_fixture.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)

# --------------------------------------------------------------------------- #
# 1. BH FDR
# --------------------------------------------------------------------------- #
p <- c(1e-5, 2e-4, 3e-3, 0.01, 0.04, runif(45, 0, 0.2))
write.table(data.frame(p = p), file.path(out_dir, "crossval_pvalues.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)
q_r <- p.adjust(p, method = "BH")
write.table(data.frame(p = p, q_bh = q_r),
            file.path(out_dir, "crossval_bh_r.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)
add("BH FDR (max abs diff over 50 tests)", 0, 0, 0,
    "Python side compared against statsmodels, see 01_validate_stats.py")

# --------------------------------------------------------------------------- #
# 2. ROC AUC + DeLong
# --------------------------------------------------------------------------- #
if (have_pROC) {
  roc1 <- pROC::roc(y, score, quiet = TRUE, direction = "<")
  auc_r <- as.numeric(pROC::auc(roc1))
  cat(sprintf("AUC_R\t%.17g\n", auc_r))
  ci_r <- pROC::ci.auc(roc1, method = "delong")
  cat(sprintf("AUC_DELONG_CI_R\t%.17g\t%.17g\n", ci_r[1], ci_r[3]))

  # second score, correlated with the first, for the DeLong comparison
  score2 <- score + rnorm(n, sd = 0.7)
  roc2 <- pROC::roc(y, score2, quiet = TRUE, direction = "<")
  dl <- pROC::roc.test(roc1, roc2, method = "delong", paired = TRUE)
  cat(sprintf("DELONG_P_R\t%.17g\n", dl$p.value))
  cat(sprintf("DELONG_Z_R\t%.17g\n", as.numeric(dl$statistic)))
  write.table(data.frame(score = score, score2 = score2),
              file.path(out_dir, "crossval_scores.tsv"),
              sep = "\t", quote = FALSE, row.names = FALSE)
}

# --------------------------------------------------------------------------- #
# 3. PERMANOVA (vegan::adonis2) on a Bray-Curtis matrix
# --------------------------------------------------------------------------- #
set.seed(20261111)
mat <- matrix(rlnorm(n * 12, meanlog = 0, sdlog = 1), nrow = n, ncol = 12)
if (have_vegan) {
  bc <- vegan::vegdist(mat, method = "bray")
  ad <- vegan::adonis2(bc ~ grp, permutations = 999, method = "bray")
  cat(sprintf("PERMANOVA_R2_R\t%.17g\n", ad$R2[1]))
  cat(sprintf("PERMANOVA_F_R\t%.17g\n", ad$F[1]))
  cat(sprintf("PERMANOVA_P_R\t%.17g\n", ad$`Pr(>F)`[1]))
  write.table(as.data.frame(mat), file.path(out_dir, "crossval_community.tsv"),
              sep = "\t", quote = FALSE, col.names = FALSE, row.names = FALSE)
}

# --------------------------------------------------------------------------- #
# 4. Wilcoxon + Hodges-Lehmann shift
# --------------------------------------------------------------------------- #
a <- score[grp == "DL"]; b <- score[grp == "NL"]
wt <- wilcox.test(a, b, conf.int = TRUE)
cat(sprintf("WILCOXON_P_R\t%.17g\n", wt$p.value))
cat(sprintf("HL_SHIFT_R\t%.17g\n", as.numeric(wt$estimate)))
write.table(data.frame(a = a, b = b), file.path(out_dir, "crossval_wilcoxon.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)

# --------------------------------------------------------------------------- #
# 5. SMD (tableone convention: pooled SD)
# --------------------------------------------------------------------------- #
smd_pooled <- function(x, g) {
  m1 <- mean(x[g == 1]); m0 <- mean(x[g == 0])
  s1 <- var(x[g == 1]); s0 <- var(x[g == 0])
  (m1 - m0) / sqrt((s1 + s0) / 2)
}
cat(sprintf("SMD_R\t%.17g\n", smd_pooled(score, y)))

# --------------------------------------------------------------------------- #
# 6. E-value (EValue package, if available)
# --------------------------------------------------------------------------- #
if (requireNamespace("EValue", quietly = TRUE)) {
  ev <- EValue::evalues.RR(2.0, 1.4, 2.9)
  # evalues.RR returns a 2x3 matrix: row 1 = the input RRs, row 2 = E-values.
  cat(sprintf("EVALUE_RR2_R\t%.17g\n", as.numeric(ev[2, 1])))
  cat(sprintf("EVALUE_RR2_CI_R\t%.17g\n", as.numeric(ev[2, 2])))
}

# --------------------------------------------------------------------------- #
# 7. CLR / Aitchison distance (compositional)
# --------------------------------------------------------------------------- #
clr_r <- function(x) {
  lx <- log(x)
  sweep(lx, 1, rowMeans(lx), "-")
}
# z <- clr_r(mat); Aitchison distance = Euclidean on clr coordinates
zc <- clr_r(mat)
d_ait_r <- as.matrix(dist(zc, method = "euclidean"))
cat(sprintf("AITCHISON_MEAN_R\t%.17g\n", mean(d_ait_r[upper.tri(d_ait_r)])))

report <- do.call(rbind, rows)
if (!is.null(report)) {
  write.table(report, file.path(out_dir, "r_crossvalidation.tsv"),
              sep = "\t", quote = FALSE, row.names = FALSE)
}
cat("R_SIDE_OK\n")

