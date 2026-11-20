#!/usr/bin/env Rscript
# t17 step 6 -- is the DL-vs-NL "separation" anything other than sex?
#
# Constraint C12 says gender is the first confounder of the metabolome layer and
# the lead's recomputation shows the whole unadjusted negative-mode signal
# collapses once Gender enters the model.  A reviewer will therefore ask the
# obvious question: if you run PLS-DA on sex alone, do you get the same degree
# of "separation" you got for the lipid groups?  If yes, the lipid PLS-DA was a
# sex axis and nothing else.
#
# This script puts three label vectors through the *identical* PLS-DA pipeline
# (same matrix, same transform, same scaling, same 7-fold CV, same permutation
# count):
#     Group1 (NL/DL), Group2 (ND/DPN), Gender (F/M)
# and additionally a random label vector as a negative control.  The comparison
# is only meaningful because every knob is held fixed -- a different permI or a
# different scaleC would make the R2Y/Q2 numbers incomparable.
#
# Second deliverable: a VIP null distribution.  ropls reports point VIPs but no
# null, so "VIP > 1" is an arbitrary cut with no error control.  For each
# feature we permute the label N_PERM_VIP times, refit, and record the VIP.  A
# feature's permutation p-value is the fraction of null fits whose VIP for that
# feature reaches the observed VIP; the family-wise variant uses the maximum
# VIP across features per permutation.  This is the correction the reviewer
# asked for, and it costs ~N_PERM_VIP full PLS fits per mode.
#
# Usage  : Rscript 37_sex_plsda_control.R
# Inputs : outputs/03_metabolomics/eda/unsupervised/export_{MODE}_clr.tsv
#          .../export_design.tsv
# Outputs: outputs/03_metabolomics/eda/plsda/sex_control_summary.tsv
#          .../sex_control_vip_null_{MODE}.tsv
#          .../sex_control_vip_observed_{MODE}.tsv
#          .../sex_control_summary.json

suppressPackageStartupMessages({
  library(ropls)
})

args <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args, value = TRUE)
script_path <- if (length(file_arg)) sub("^--file=", "", file_arg[1]) else "."
root <- normalizePath(file.path(dirname(script_path), "..", ".."), mustWork = FALSE)
if (!dir.exists(file.path(root, "outputs"))) root <- normalizePath(getwd())

base_in <- file.path(root, "outputs", "03_metabolomics", "eda", "unsupervised")
out_dir <- file.path(root, "outputs", "03_metabolomics", "eda", "plsda")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

N_PERM <- 999        # permutation test reported by ropls (R2Y/Q2)
N_PERM_VIP <- 199    # permutations for the VIP null; 199 gives p resolution 0.005
SEED <- 20261111
MODES <- c("POS", "NEG")
set.seed(SEED)

design <- read.delim(file.path(base_in, "export_design.tsv"),
                     check.names = FALSE, stringsAsFactors = FALSE)
rownames(design) <- design$SampleID
design$Group1 <- factor(design$Group1, levels = c("NL", "DL"))
design$Group2 <- factor(design$Group2, levels = c("ND", "DPN"))
design$Gender_f <- factor(ifelse(design$Gender == 1, "M", "F"), levels = c("F", "M"))

read_matrix <- function(mode) {
  f <- file.path(base_in, sprintf("export_%s_clr.tsv", mode))
  m <- as.matrix(read.delim(f, check.names = FALSE, row.names = 1,
                            stringsAsFactors = FALSE))
  stopifnot(setequal(rownames(m), rownames(design)))
  m[rownames(design), , drop = FALSE]
}

# One label set per row of the comparison.  `random` is a negative control: it
# must land on Q2 ~ 0 with pQ2 ~ 1, and if it does not, the pipeline itself is
# overfitting and no other row in the table can be believed.
LABELS <- list(
  list(name = "Group1_DL_vs_NL", y = design$Group1),
  list(name = "Group2_DPN_vs_ND", y = design$Group2),
  list(name = "Gender_M_vs_F", y = design$Gender_f)
)

fit_pls <- function(m, y) {
  ok <- !is.na(y) & complete.cases(m)
  mm <- m[ok, , drop = FALSE]
  yy <- droplevels(y[ok])
  fit <- try(opls(mm, yy, predI = 1, orthoI = 0, crossvalI = 7, permI = N_PERM,
                  scaleC = "standard", info.txtC = "none", fig.pdfC = "none"),
             silent = TRUE)
  if (inherits(fit, "try-error")) return(NULL)
  list(fit = fit, m = mm, y = yy)
}

rows <- list()
json_blocks <- list()

for (mode in MODES) {
  m <- read_matrix(mode)

  # ---------------- observed fits, one per label vector -------------------
  for (lab in LABELS) {
    r <- fit_pls(m, lab$y)
    if (is.null(r)) {
      rows[[length(rows) + 1]] <- data.frame(
        mode = mode, label = lab$name, n = NA_integer_, n_features = ncol(m),
        n_class = NA_integer_, R2Y = NA_real_, Q2 = NA_real_,
        pR2Y = NA_real_, pQ2 = NA_real_, status = "failed",
        stringsAsFactors = FALSE)
      next
    }
    s <- getSummaryDF(r$fit)
    rows[[length(rows) + 1]] <- data.frame(
      mode = mode, label = lab$name, n = length(r$y),
      n_features = ncol(r$m), n_class = nlevels(r$y),
      R2Y = s[["R2Y(cum)"]], Q2 = s[["Q2(cum)"]],
      pR2Y = s[["pR2Y"]], pQ2 = s[["pQ2"]], status = "ok",
      stringsAsFactors = FALSE)
  }

  # random-label negative control (fixed seed so it is reproducible)
  set.seed(SEED + 7)
  y_rand <- factor(sample(c("A", "B"), nrow(m), replace = TRUE))
  r <- fit_pls(m, y_rand)
  if (!is.null(r)) {
    s <- getSummaryDF(r$fit)
    rows[[length(rows) + 1]] <- data.frame(
      mode = mode, label = "random_labels_control", n = length(r$y),
      n_features = ncol(r$m), n_class = 2L,
      R2Y = s[["R2Y(cum)"]], Q2 = s[["Q2(cum)"]],
      pR2Y = s[["pR2Y"]], pQ2 = s[["pQ2"]], status = "ok",
      stringsAsFactors = FALSE)
  }

  # ---------------- VIP null distribution ---------------------------------
  # Fitted on Group1, the label the previous round built its story on.  The
  # null is built by permuting the same label, so the null keeps the class
  # sizes and therefore the same chance level.
  y_obs <- design$Group1
  ok <- !is.na(y_obs) & complete.cases(m)
  mm <- m[ok, , drop = FALSE]
  yo <- droplevels(y_obs[ok])
  fit_obs <- opls(mm, yo, predI = 1, orthoI = 0, crossvalI = 7, permI = 0,
                  scaleC = "standard", info.txtC = "none", fig.pdfC = "none")
  vip_obs <- getVipVn(fit_obs)

  null_mat <- matrix(NA_real_, nrow = N_PERM_VIP, ncol = ncol(mm),
                     dimnames = list(NULL, colnames(mm)))
  set.seed(SEED + 11)
  for (b in seq_len(N_PERM_VIP)) {
    yb <- sample(yo)
    fb <- try(opls(mm, yb, predI = 1, orthoI = 0, crossvalI = 7, permI = 0,
                   scaleC = "standard", info.txtC = "none", fig.pdfC = "none"),
              silent = TRUE)
    if (!inherits(fb, "try-error")) null_mat[b, ] <- getVipVn(fb)
    if (b %% 50 == 0) cat(sprintf("  [%s] VIP null %d/%d\n", mode, b, N_PERM_VIP))
  }
  max_null <- apply(null_mat, 1, max, na.rm = TRUE)
  n_ok <- sum(!is.na(max_null))

  vip_tab <- data.frame(
    feature_id = colnames(mm),
    vip_observed = as.numeric(vip_obs),
    vip_null_mean = colMeans(null_mat, na.rm = TRUE),
    vip_null_sd = apply(null_mat, 2, sd, na.rm = TRUE),
    # per-feature p: how often a permuted label gave this feature a VIP at
    # least as large
    p_perm_feature = vapply(seq_len(ncol(mm)), function(j) {
      (sum(null_mat[, j] >= vip_obs[j], na.rm = TRUE) + 1) / (n_ok + 1)
    }, numeric(1)),
    stringsAsFactors = FALSE)
  # family-wise p: compare the observed VIP against the null of the *maximum*
  # VIP, which controls the probability that any feature looks important
  vip_tab$p_perm_fwer <- vapply(vip_tab$vip_observed, function(v) {
    (sum(max_null >= v) + 1) / (n_ok + 1)
  }, numeric(1))
  vip_tab$z_vs_null <- (vip_tab$vip_observed - vip_tab$vip_null_mean) /
    vip_tab$vip_null_sd
  vip_tab$mode <- mode
  vip_tab <- vip_tab[order(-vip_tab$vip_observed), ]

  write.table(vip_tab, file.path(out_dir, sprintf("sex_control_vip_null_%s.tsv", mode)),
              sep = "\t", quote = FALSE, row.names = FALSE)
  write.table(data.frame(feature_id = names(vip_obs), vip = as.numeric(vip_obs),
                         mode = mode, stringsAsFactors = FALSE),
              file.path(out_dir, sprintf("sex_control_vip_observed_%s.tsv", mode)),
              sep = "\t", quote = FALSE, row.names = FALSE)

  json_blocks[[mode]] <- list(
    mode = mode,
    n_features = ncol(mm),
    n_samples = nrow(mm),
    n_perm_vip = N_PERM_VIP,
    n_perm_vip_ok = n_ok,
    vip_max_observed = max(vip_obs),
    vip_null_max_median = median(max_null, na.rm = TRUE),
    n_vip_gt1 = sum(vip_obs > 1),
    n_vip_gt1_fwer05 = sum(vip_tab$p_perm_fwer < 0.05),
    n_vip_gt1_feature_p05 = sum(vip_tab$p_perm_feature < 0.05),
    n_feature_p05_at_vip_gt1 = sum(vip_tab$p_perm_feature < 0.05 &
                                     vip_tab$vip_observed > 1))
}

obs <- do.call(rbind, rows)
write.table(obs, file.path(out_dir, "sex_control_summary.tsv"), sep = "\t",
            quote = FALSE, row.names = FALSE)
cat("\n=== PLS-DA by label vector (identical pipeline) ===\n")
print(obs)

# The comparison the reviewer will read: is the Group1 Q2 inside the range that
# sex alone produces?
cat("\n=== Q2 by label, per mode ===\n")
for (md in MODES) {
  sub <- obs[obs$mode == md, ]
  cat(sprintf("\n%s\n", md))
  for (i in seq_len(nrow(sub))) {
    cat(sprintf("  %-24s R2Y=%6.3f Q2=%7.3f pQ2=%.4f\n",
                sub$label[i], sub$R2Y[i], sub$Q2[i], sub$pQ2[i]))
  }
}

jsonlite_ok <- requireNamespace("jsonlite", quietly = TRUE)
if (jsonlite_ok) {
  jsonlite::write_json(list(
    generated_by = "src/03_metabolomics/37_sex_plsda_control.R",
    seed = SEED, n_perm_ropls = N_PERM, n_perm_vip = N_PERM_VIP,
    interpretation = paste(
      "PLS-DA is run with every knob held fixed across the labels Group1,",
      "Group2 and Gender, plus a random-label negative control. A Q2 for the",
      "lipid contrast that sits inside the range produced by sex alone means",
      "the lipid separation is not distinguishable from a sex axis."),
    per_mode = json_blocks,
    summary_table = obs
  ), file.path(out_dir, "sex_control_summary.json"), auto_unbox = TRUE, digits = 6)
}
cat("\ndone\n")
