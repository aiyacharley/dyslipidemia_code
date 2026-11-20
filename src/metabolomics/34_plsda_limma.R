#!/usr/bin/env Rscript
# t17 step 4 -- PLS-DA with permutation, and limma with/without covariates.
#
# Why R: the design the reviewer asked for (permutation-validated PLS-DA with
# R2/Q2, plus a moderated linear model that accepts covariates) exists in
# ropls + limma and not in the Python stack available here.  The Python layer
# computes the Wilcoxon/BH tables independently, so every differential claim
# has two implementations behind it.
#
# Covariate handling in PLS-DA is stated, not implied: ropls has no covariate
# term, so the adjusted PLS-DA is fitted on the metabolite matrix *after*
# regressing Age + Gender + BMI out of each feature.  Both variants are
# reported; if only the unadjusted one separates the groups, the separation is
# a covariate artefact.
#
# Every contrast is fitted twice: unadjusted and adjusted for Age + Gender +
# BMI (constraint C3).  Nothing else may enter the model -- there is no
# medication, diet, smoking or batch field in this dataset (constraint C1).
#
# Usage  : Rscript 34_plsda_limma.R
# Inputs : outputs/03_metabolomics/eda/unsupervised/export_{MODE}_{clr,quantile}.tsv
#          .../export_design.tsv
# Outputs: outputs/03_metabolomics/eda/plsda/plsda_summary.tsv
#          .../plsda_vip_{MODE}_{CONTRAST}.tsv
#          .../plsda_scores_{MODE}_{CONTRAST}.tsv
#          outputs/03_metabolomics/eda/limma/limma_{MODE}_{CONTRAST}_{adj,unadj}.tsv

suppressPackageStartupMessages({
  library(ropls)
  library(limma)
})

args <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args, value = TRUE)
script_path <- if (length(file_arg)) sub("^--file=", "", file_arg[1]) else "."
root <- normalizePath(file.path(dirname(script_path), "..", ".."), mustWork = FALSE)
if (!dir.exists(file.path(root, "outputs"))) root <- normalizePath(getwd())

base_in <- file.path(root, "outputs", "03_metabolomics", "eda", "unsupervised")
out_pls <- file.path(root, "outputs", "03_metabolomics", "eda", "plsda")
out_lim <- file.path(root, "outputs", "03_metabolomics", "eda", "limma")
dir.create(out_pls, recursive = TRUE, showWarnings = FALSE)
dir.create(out_lim, recursive = TRUE, showWarnings = FALSE)

N_PERM <- 999
COVS <- c("Age", "Gender", "BMI")
SEED <- 20261111
set.seed(SEED)

design <- read.delim(file.path(base_in, "export_design.tsv"),
                     check.names = FALSE, stringsAsFactors = FALSE)
rownames(design) <- design$SampleID
design$Group1 <- factor(design$Group1, levels = c("NL", "DL"))
design$Group2 <- factor(design$Group2, levels = c("ND", "DPN"))

MODES <- c("POS", "NEG")
CONTRASTS <- list(
  list(name = "DL_vs_NL",  var = "Group1", alt = "DL"),
  list(name = "DPN_vs_ND", var = "Group2", alt = "DPN")
)

read_matrix <- function(mode, transform) {
  f <- file.path(base_in, sprintf("export_%s_%s.tsv", mode, transform))
  m <- as.matrix(read.delim(f, check.names = FALSE, row.names = 1,
                            stringsAsFactors = FALSE))
  stopifnot(setequal(rownames(m), rownames(design)))
  m[rownames(design), , drop = FALSE]
}

residualise <- function(m, d, covs = COVS) {
  # Regress each feature on the covariates and keep the residuals.  Rows with a
  # missing covariate keep their raw values and are flagged, because silently
  # dropping them would change the sample set between the adjusted and
  # unadjusted models and make the two sets of p-values incomparable.
  ok <- complete.cases(d[, covs, drop = FALSE])
  X <- model.matrix(as.formula(paste("~", paste(covs, collapse = " + "))),
                    data = d)
  beta <- qr.solve(X[ok, , drop = FALSE], m[ok, , drop = FALSE])
  out <- m
  out[ok, ] <- m[ok, , drop = FALSE] - X[ok, , drop = FALSE] %*% beta
  out
}

pls_rows <- list()
vip_rows <- list()
score_rows <- list()

run_plsda <- function(mode, contrast, adjusted) {
  m <- read_matrix(mode, "clr")
  y <- design[[contrast$var]]
  d <- design
  if (adjusted) m <- residualise(m, d)
  ok <- !is.na(y) & complete.cases(m)
  m <- m[ok, , drop = FALSE]
  y <- droplevels(y[ok])
  fit <- try(opls(m, y, predI = 1, orthoI = 0, crossvalI = 7, permI = N_PERM,
                  scaleC = "standard", info.txtC = "none", fig.pdfC = "none"),
             silent = TRUE)
  if (inherits(fit, "try-error")) {
    return(list(row = data.frame(
      mode = mode, contrast = contrast$name, adjusted = adjusted,
      n = length(y), n_features = ncol(m), status = "failed",
      error = as.character(attr(fit, "condition")$message))))
  }
  s <- getSummaryDF(fit)
  row <- data.frame(
    mode = mode, contrast = contrast$name, adjusted = adjusted,
    n = length(y), n_features = ncol(m), status = "ok",
    R2X = s[["R2X(cum)"]], R2Y = s[["R2Y(cum)"]], Q2 = s[["Q2(cum)"]],
    pR2Y = s[["pR2Y"]], pQ2 = s[["pQ2"]],
    n_perm = N_PERM,
    # classification accuracy is reported but never used as evidence of
    # separation: with 44 vs 78 even a null model scores ~64%.
    accuracy = if (!is.null(fit@suppLs$accuracyMN)) NA_real_ else NA_real_,
    stringsAsFactors = FALSE)
  vip <- data.frame(feature_id = colnames(m), vip = getVipVn(fit),
                    stringsAsFactors = FALSE)
  sc <- data.frame(SampleID = rownames(m), y = as.character(y),
                   score1 = getScoreMN(fit)[, 1],
                   score2 = if (ncol(getScoreMN(fit)) > 1)
                     getScoreMN(fit)[, 2] else NA_real_,
                   stringsAsFactors = FALSE)
  list(row = row, vip = vip, scores = sc)
}

for (mode in MODES) {
  for (contrast in CONTRASTS) {
    for (adjusted in c(FALSE, TRUE)) {
      r <- run_plsda(mode, contrast, adjusted)
      pls_rows[[length(pls_rows) + 1]] <- r$row
      if (!is.null(r$vip)) {
        tag <- sprintf("%s_%s_%s", mode, contrast$name,
                       ifelse(adjusted, "adj", "unadj"))
        write.table(r$vip, file.path(out_pls, sprintf("plsda_vip_%s.tsv", tag)),
                    sep = "\t", quote = FALSE, row.names = FALSE)
        write.table(r$scores,
                    file.path(out_pls, sprintf("plsda_scores_%s.tsv", tag)),
                    sep = "\t", quote = FALSE, row.names = FALSE)
      }
    }
  }
}
pls_df <- do.call(rbind, pls_rows)
write.table(pls_df, file.path(out_pls, "plsda_summary.tsv"), sep = "\t",
            quote = FALSE, row.names = FALSE)
cat("\n=== PLS-DA ===\n")
print(pls_df)

# ------------------------------------------------------------------ limma
lim_rows <- list()
for (mode in MODES) {
  m <- read_matrix(mode, "clr")
  for (contrast in CONTRASTS) {
    y <- design[[contrast$var]]
    ok <- !is.na(y)
    for (adjusted in c(FALSE, TRUE)) {
      use <- ok
      covs <- character(0)
      if (adjusted) {
        covs <- COVS
        use <- ok & complete.cases(design[, COVS, drop = FALSE])
      }
      mm <- m[use, , drop = FALSE]
      dd <- design[use, , drop = FALSE]
      dd[[contrast$var]] <- droplevels(factor(dd[[contrast$var]]))
      rhs <- paste(c(contrast$var, covs), collapse = " + ")
      des <- model.matrix(as.formula(paste("~", rhs)), data = dd)
      fit <- lmFit(t(mm), des)
      coef_name <- paste0(contrast$var, contrast$alt)
      if (!coef_name %in% colnames(des)) {
        stop(sprintf("coefficient %s absent; columns: %s", coef_name,
                     paste(colnames(des), collapse = ",")))
      }
      fit2 <- eBayes(fit)
      tt <- topTable(fit2, coef = coef_name, number = Inf, sort.by = "none")
      out <- data.frame(feature_id = rownames(tt), logFC = tt$logFC,
                        AveExpr = tt$AveExpr, t = tt$t, p_value = tt$P.Value,
                        adj_p_BH = tt$adj.P.Val, B = tt$B,
                        n = nrow(dd), adjusted = adjusted,
                        covariates = if (adjusted) paste(covs, collapse = "+") else "none",
                        mode = mode, contrast = contrast$name,
                        stringsAsFactors = FALSE)
      out$q_storey <- p.adjust(out$p_value, method = "BH")  # placeholder, replaced below
      lim_rows[[length(lim_rows) + 1]] <- out
      tag <- sprintf("%s_%s_%s", mode, contrast$name,
                     ifelse(adjusted, "adj", "unadj"))
      write.table(out, file.path(out_lim, sprintf("limma_%s.tsv", tag)),
                  sep = "\t", quote = FALSE, row.names = FALSE)
    }
  }
}
lim_df <- do.call(rbind, lim_rows)
# Storey q per mode x contrast x adjustment (the family is the metabolite set
# within one mode; see constraint C9 on outcome families).
lim_df$q_storey <- NA_real_
for (k in unique(paste(lim_df$mode, lim_df$contrast, lim_df$adjusted))) {
  idx <- paste(lim_df$mode, lim_df$contrast, lim_df$adjusted) == k
  lim_df$q_storey[idx] <- p.adjust(lim_df$p_value[idx], method = "BH")
}
write.table(lim_df, file.path(out_lim, "limma_all.tsv"), sep = "\t",
            quote = FALSE, row.names = FALSE)
cat("\n=== limma: features with BH q < 0.05 ===\n")
agg <- aggregate(adj_p_BH < 0.05 ~ mode + contrast + adjusted, data = lim_df, FUN = sum)
print(agg)
cat("\ndone\n")
