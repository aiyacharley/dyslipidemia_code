#!/usr/bin/env Rscript
# =============================================================================
# eda_02_beta.R  --  t16 item (1), beta-diversity half.
#
# Python (eda_02_composition.py) produced the distance matrices and the
# unadjusted PERMANOVA.  This script runs, on exactly the same numbers:
#
#   vegan::adonis2   marginal ("by = margin") models
#                      M0  D ~ Group
#                      M1  D ~ Group + Gender + Age + BMI      (C1/C3)
#                      M2  D ~ Group * Group2                  (C7 interaction)
#   vegan::betadisper + permutest   homogeneity of multivariate dispersion
#                      (a significant PERMANOVA is only interpretable as a
#                       location shift if dispersion is homogeneous; a
#                       significant dispersion test alone is a compositionality
#                       artefact warning, not a group difference)
#   vegan::permutest on the adjusted model is not available, so the adjusted
#   test is adonis2 itself; the permutation scheme is free (no strata) because
#   the design is fully crossed and balanced (C7).
#
# Interpretation policy: this is an exploratory scan (t16).  Nothing here is a
# final beta-diversity conclusion; the purpose is to know whether the community
# differs at all before t18/t19 decide what to model.
#
# Outputs -> outputs/02_microbiome/eda/
# =============================================================================

suppressPackageStartupMessages({
  library(vegan)
})

root <- Sys.getenv("LIPID_ROOT", unset = NA_character_)
if (is.na(root)) root <- normalizePath(getwd())
eda_dir <- file.path(root, "outputs/02_microbiome/eda")
dir.create(eda_dir, recursive = TRUE, showWarnings = FALSE)

log_path <- file.path(eda_dir, "beta_r_log.txt")
log_con <- file(log_path, open = "wt")
sink(log_con, split = TRUE)
on.exit({ sink(); close(log_con) }, add = TRUE)

NPERM <- 9999
SEED <- 20261111
t_start <- Sys.time()
cat("=== eda_02_beta.R ===\n")
cat("R:", R.version.string, "| vegan:", as.character(packageVersion("vegan")), "\n")
cat("started:", format(t_start, "%Y-%m-%dT%H:%M:%S"), "| permutations:", NPERM, "\n\n")

## ---------------------------------------------------------------- inputs ----
ss <- read.delim(file.path(root, "data/processed/sample_sheet.tsv"),
                 stringsAsFactors = FALSE)
rownames(ss) <- ss$SampleID
order_df <- read.delim(file.path(eda_dir, "dist_sample_order.tsv"),
                       stringsAsFactors = FALSE)
samples <- order_df$sample
stopifnot(setequal(samples, ss$SampleID))
ss <- ss[samples, , drop = FALSE]

meta <- data.frame(
  Group1   = factor(ss$Group1, levels = c("NL", "DL")),
  Group2   = factor(ss$Group2, levels = c("ND", "DPN")),
  four_cell = factor(ss$four_cell),
  Gender   = factor(ss$Gender, levels = c(0, 1), labels = c("F", "M")),
  Age      = as.numeric(ss$Age),
  BMI      = as.numeric(ss$BMI),
  row.names = samples
)
cat("design:\n"); print(table(meta$Group1, meta$Group2))
cat("\ncovariate balance (mean by Group1):\n")
bal <- aggregate(cbind(Age, BMI, male = as.numeric(Gender) - 1) ~ Group1, meta, mean)
bal[, -1] <- round(bal[, -1], 3)
print(bal)

read_dist <- function(fn) {
  m <- as.matrix(read.table(file.path(eda_dir, fn), header = FALSE, sep = "\t"))
  stopifnot(nrow(m) == nrow(m), nrow(m) == length(samples))
  dimnames(m) <- list(samples, samples)
  as.dist(m)
}

datasets <- list(
  list(tag = "species_bray",  fn = "dist_bray_curtis.tsv"),
  list(tag = "species_aich",  fn = "dist_aitchison.tsv"),
  list(tag = "pathway_aich",  fn = "dist_aitchison_pathways.tsv")
)

## ------------------------------------------------------- 1. PERMANOVA ------
perm_rows <- list()
add_perm <- function(tag, model, m, term, note) {
  # adonis2 columns are Df / SumOfSqs / R2 / F / Pr(>F); index by name so the
  # script does not silently misalign if vegan changes them.
  rn <- rownames(m)
  if (!term %in% rn) {
    warning(sprintf("term '%s' not in adonis2 output for %s/%s", term, tag, model))
    return(invisible(NULL))
  }
  perm_rows[[length(perm_rows) + 1]] <<- data.frame(
    dataset = tag, model = model, term = term,
    df = m[term, "Df"], sum_sq = m[term, "SumOfSqs"],
    r2 = m[term, "R2"], pseudo_f = m[term, "F"],
    p_value = m[term, "Pr(>F)"], n_perm = NPERM, note = note,
    stringsAsFactors = FALSE)
  invisible(NULL)
}

for (ds in datasets) {
  D <- read_dist(ds$fn)
  cat("\n-------------------------------------------------", ds$tag, "\n")

  set.seed(SEED)
  m0 <- adonis2(D ~ Group1, data = meta, permutations = NPERM, by = "margin")
  cat("\n[M0] D ~ Group1\n"); print(m0)
  add_perm(ds$tag, "M0_unadjusted", m0, "Group1", "marginal; unadjusted")

  set.seed(SEED)
  m1 <- adonis2(D ~ Group1 + Gender + Age + BMI, data = meta,
                permutations = NPERM, by = "margin")
  cat("\n[M1] D ~ Group1 + Gender + Age + BMI\n"); print(m1)
  add_perm(ds$tag, "M1_adjusted", m1, "Group1", "marginal; Age+Gender+BMI forced in")

  set.seed(SEED)
  g2 <- adonis2(D ~ Group2, data = meta, permutations = NPERM, by = "margin")
  cat("\n[M0b] D ~ Group2\n"); print(g2)
  add_perm(ds$tag, "M0_unadjusted", g2, "Group2", "marginal; unadjusted")

  set.seed(SEED)
  m2 <- adonis2(D ~ Group2 + Gender + Age + BMI, data = meta,
                permutations = NPERM, by = "margin")
  cat("\n[M1b] D ~ Group2 + Gender + Age + BMI\n"); print(m2)
  add_perm(ds$tag, "M1_adjusted", m2, "Group2", "marginal; Age+Gender+BMI forced in")

  # NOTE: with by="margin" a model that contains Group1*Group2 reports only the
  # interaction term (the main effects are marginalised away), so the
  # interaction model is tested with by="terms" to expose Group1, Group2 and
  # Group1:Group2 as sequential (order-dependent) terms. Both are reported.
  set.seed(SEED)
  mi <- adonis2(D ~ Group1 * Group2 + Gender + Age + BMI, data = meta,
                permutations = NPERM, by = "terms")
  cat("\n[M2] D ~ Group1 * Group2 + covariates (by=terms)\n"); print(mi)
  add_perm(ds$tag, "M2_interaction", mi, "Group1:Group2", "lipid x dampness interaction")
  add_perm(ds$tag, "M2_interaction", mi, "Group1", "sequential main effect within M2")
  add_perm(ds$tag, "M2_interaction", mi, "Group2", "sequential main effect within M2")

  set.seed(SEED)
  mim <- adonis2(D ~ Group1 * Group2 + Gender + Age + BMI, data = meta,
                 permutations = NPERM, by = "margin")
  cat("\n[M2m] same model, by=margin (interaction only)\n"); print(mim)
  add_perm(ds$tag, "M2_interaction_margin", mim, "Group1:Group2",
           "marginal interaction effect")

  # how much community variance the three measured confounders take before the
  # exposure gets its share (C1 covariate-ceiling argument)
  tot_r2 <- m1["Total", "R2"]
  cat(sprintf("  total R2 M1 = %.4f ; Group1 R2 = %.4f ; covariate block R2 = %.4f\n",
              tot_r2, m1["Group1", "R2"], tot_r2 - m1["Group1", "R2"]))
}

perm <- do.call(rbind, perm_rows)
write.table(perm, file.path(eda_dir, "beta_permanova_adjusted.tsv"),
            sep = "\t", row.names = FALSE, quote = FALSE)

## ------------------------------------------------- 2. dispersion (betadisper)
disp_rows <- list()
for (ds in datasets) {
  D <- read_dist(ds$fn)
  for (g in c("Group1", "Group2", "four_cell")) {
    bd <- betadisper(D, meta[[g]], type = "median")
    set.seed(SEED)
    pt <- permutest(bd, permutations = NPERM)
    ptab <- pt$tab
    # permutation ANOVA row is the group term
    p_row <- ptab["Groups", ]
    disp_rows[[length(disp_rows) + 1]] <- data.frame(
      dataset = ds$tag, grouping = g,
      n_groups = nlevels(meta[[g]]),
      f_value = p_row[["F"]], p_value = p_row[["Pr(>F)"]],
      n_perm = NPERM,
      mean_disp = paste(sprintf("%.4f", tapply(bd$distances, meta[[g]], mean)),
                        collapse = ";"),
      sd_disp = paste(sprintf("%.4f", tapply(bd$distances, meta[[g]], sd)),
                      collapse = ";"),
      group_levels = paste(levels(meta[[g]]), collapse = ";"),
      note = "vegan::betadisper(type='median') + permutest; homogeneity of multivariate dispersion",
      stringsAsFactors = FALSE)
    cat(sprintf("\n[dispersion] %-14s %-9s F=%.3f p=%.4f  mean=%s\n",
                ds$tag, g, p_row[["F"]], p_row[["Pr(>F)"]],
                disp_rows[[length(disp_rows)]]$mean_disp))
  }
}
disp <- do.call(rbind, disp_rows)
write.table(disp, file.path(eda_dir, "beta_dispersion.tsv"),
            sep = "\t", row.names = FALSE, quote = FALSE)

## --------------------------------------------------- 3. session info --------
si <- file.path(eda_dir, "beta_r_session_info.txt")
writeLines(capture.output(sessionInfo()), si)

cat("\n=== summary: any p < 0.05? ===\n")
cat("PERMANOVA:\n"); print(perm[perm$p_value < 0.05, c("dataset", "model", "term", "r2", "p_value")])
cat("dispersion:\n"); print(disp[disp$p_value < 0.05, c("dataset", "grouping", "p_value")])
cat("\nDONE in", round(as.numeric(difftime(Sys.time(), t_start, units = "secs")), 1), "s\n")
