#!/usr/bin/env Rscript
# =============================================================================
# eda_04_covariate_decomposition.R  --  t16 item (2), covariate sensitivity.
#
# Why
#   Group1 (DL vs NL) is imbalanced on sex (male 23/44 = 52.3 % vs 11/78 =
#   14.1 %, |SMD| = 0.878) while Group2 (DPN vs ND) is balanced on all three
#   measured covariates (|SMD| <= 0.145).  A single "adjusted" column cannot
#   show whether a null result is robust or is produced by the adjustment, so
#   the exposure effect is estimated under five nested covariate sets:
#
#       none | +Age | +Male | +BMI | +Age+Male+BMI
#
#   and for both feature layers (156 species, 402 unstratified pathways) by two
#   independent method families (ANCOM-BC2 with bias correction and structural-
#   zero sensitivity; Maaslin2 TSS+LOG+LM).  The question each row answers is:
#   does the count of p < 0.05 features ever exceed the false-positive
#   expectation n_features * 0.05, and does any q survive?
#
# Note on C5: pathway layer = NON-STRATIFIED table only (closed composition,
# per-sample sum 1.000).  The stratified table is never used here; it is not a
# composition (per-sample total 0.29-0.66) and must not take log-ratio
# transforms.  Species and pathway layers are modelled on the raw relative
# abundance scale that each method prescribes (ANCOM-BC2: percent x 1e4 with
# pseudo = 1; Maaslin2: TSS + log).
#
# Outputs -> outputs/02_microbiome/eda/
#   da_covariate_decomposition.tsv   long: layer x method x contrast x covset x feature
#   da_covariate_summary.tsv         per cell: n features, n p<.05, expected, n q<.05, min q
# =============================================================================

suppressPackageStartupMessages({
  library(ANCOMBC); library(Maaslin2)
})

root <- Sys.getenv("LIPID_ROOT", unset = NA_character_)
if (is.na(root)) root <- normalizePath(getwd())
eda_dir <- file.path(root, "outputs/02_microbiome/eda")
dir.create(eda_dir, recursive = TRUE, showWarnings = FALSE)
sink(file(file.path(eda_dir, "da_covariate_decomposition_log.txt"), open = "wt"),
     split = TRUE)
on.exit(sink(), add = TRUE)

t_start <- Sys.time()
cat("=== eda_04_covariate_decomposition.R ===\n")
cat("R:", R.version.string, "| ANCOMBC", as.character(packageVersion("ANCOMBC")),
    "| Maaslin2", as.character(packageVersion("Maaslin2")), "\n")
cat("started:", format(t_start, "%Y-%m-%dT%H:%M:%S"), "\n\n")

SCALE <- 1e4; PSEUDO <- 1; PREV <- 0.10

ss <- read.delim(file.path(root, "data/processed/sample_sheet.tsv"),
                 stringsAsFactors = FALSE)
rownames(ss) <- ss$SampleID
sp <- read.delim(file.path(root, "data/processed/features_species.tsv"),
                 row.names = 1, check.names = FALSE)
pw <- read.delim(file.path(root, "data/processed/features_pathways_unstratified.tsv"),
                 row.names = 1, check.names = FALSE)
stopifnot(identical(rownames(sp), ss$SampleID), identical(rownames(pw), ss$SampleID))
sp <- sp[, colMeans(sp > 0) > PREV, drop = FALSE]
pw <- pw[, colMeans(pw > 0) > PREV, drop = FALSE]
cat("species:", ncol(sp), " pathways (non-stratified):", ncol(pw), "\n")
cat("pathway per-sample sum range:",
    sprintf("%.4f .. %.4f", min(rowSums(pw)), max(rowSums(pw))), "\n")

meta <- data.frame(
  Group1 = factor(ss$Group1, levels = c("DL", "NL")),
  Group2 = factor(ss$Group2, levels = c("ND", "DPN")),
  Gender = ss$Gender, Age = ss$Age, BMI = ss$BMI,
  row.names = ss$SampleID)

COVSETS <- list(
  list(id = "none",           terms = character(0), label = "unadjusted"),
  list(id = "age",            terms = "Age",        label = "+ Age"),
  list(id = "male",           terms = "Gender",     label = "+ Male"),
  list(id = "bmi",            terms = "BMI",        label = "+ BMI"),
  list(id = "age_male_bmi",   terms = c("Age", "Gender", "BMI"),
       label = "+ Age + Male + BMI"))

EXPOS <- list(list(col = "Group1", lab = "G1", txt = "DL_vs_NL"),
              list(col = "Group2", lab = "G2", txt = "DPN_vs_ND"))

as_ancombc <- function(df) t(as.matrix(df)) * SCALE

run_ancombc1 <- function(df, tag, expo, covset) {
  form <- paste(c(expo$col, covset$terms), collapse = " + ")
  a <- ancombc2(data = as_ancombc(df), taxa_are_rows = TRUE, meta_data = meta,
                fix_formula = form, p_adj_method = "BH", prv_cut = 0, lib_cut = 0,
                group = expo$col, struc_zero = FALSE, neg_lb = FALSE, alpha = 0.05,
                verbose = FALSE, global = FALSE,
                pseudo = PSEUDO, pseudo_sens = TRUE)
  r <- a$res
  # Do not guess the term name: ancombc2 names the effect column
  # "lfc_<exposure><non-reference level>", and the non-reference level depends on
  # the factor's level order (Group1: DL/NL -> "Group1NL"; Group2: ND/DPN ->
  # "Group2DPN").  Select it by pattern so a level reordering cannot silently
  # pick up the (Intercept) column or the wrong contrast.
  cand <- grep(paste0("^lfc_", expo$col), names(r), value = TRUE)
  if (length(cand) != 1) {
    stop(sprintf("expected exactly one lfc column for %s, found %d: %s",
                 expo$col, length(cand), paste(cand, collapse = ", ")))
  }
  tm <- cand
  s <- sub("^lfc_", "", tm)
  data.frame(feature = r$taxon, method = "ancombc2", feature_set = tag,
             contrast = expo$txt, covset = covset$id, covset_label = covset$label,
             formula = form, effect = r[[tm]], se = r[[paste0("se_", s)]],
             p = r[[paste0("p_", s)]], q = r[[paste0("q_", s)]],
             passed_ss = r[[paste0("passed_ss_", s)]],
             stringsAsFactors = FALSE)
}

run_maaslin1 <- function(df, tag, expo, covset) {
  feat <- as.data.frame(t(df))
  md <- meta[colnames(feat), c("Group1", "Group2", "Gender", "Age", "BMI"), drop = FALSE]
  md$SampleID <- rownames(md)
  fixed <- c(expo$col, setdiff(covset$terms, "Gender"))
  if ("Gender" %in% covset$terms) fixed <- c(fixed, "Gender")
  od <- file.path(tempdir(), paste0("cd_", tag, "_", expo$lab, "_", covset$id,
                                    "_", sample.int(1e6, 1)))
  unlink(od, recursive = TRUE)
  mm <- Maaslin2(input_data = feat, input_metadata = md, output = od,
                 fixed_effects = fixed, normalization = "TSS", transform = "LOG",
                 analysis_method = "LM", max_significance = 0.05, correction = "BH",
                 standardize = FALSE, plot_heatmap = FALSE, plot_scatter = FALSE,
                 cores = 4)
  r <- mm$results
  r <- r[r$metadata == expo$col, , drop = FALSE]
  data.frame(feature = r$feature, method = "maaslin2", feature_set = tag,
             contrast = expo$txt, covset = covset$id, covset_label = covset$label,
             formula = paste(fixed, collapse = " + "),
             effect = r$coef, se = r$stderr, p = r$pval, q = r$qval,
             passed_ss = NA, stringsAsFactors = FALSE)
}

rows <- list()
for (tag in c("species", "pathway")) {
  df <- if (tag == "species") sp else pw
  for (expo in EXPOS) {
    for (cs in COVSETS) {
      t0 <- Sys.time()
      a <- run_ancombc1(df, tag, expo, cs)
      m <- run_maaslin1(df, tag, expo, cs)
      rows[[length(rows) + 1]] <- a
      rows[[length(rows) + 1]] <- m
      cat(sprintf("  %-7s %-9s %-12s ancombc q<.05=%d minq=%.3f | maaslin q<.05=%d minq=%.3f  [%.1fs]\n",
                  tag, expo$txt, cs$id,
                  sum(a$q < 0.05, na.rm = TRUE), min(a$q, na.rm = TRUE),
                  sum(m$q < 0.05, na.rm = TRUE), min(m$q, na.rm = TRUE),
                  as.numeric(difftime(Sys.time(), t0, units = "secs"))))
      flush(stdout())
    }
  }
}
all <- do.call(rbind, rows)
write.table(all, file.path(eda_dir, "da_covariate_decomposition.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)

## --------------------------------------------------------------- summary ----
key <- unique(all[, c("method", "feature_set", "contrast", "covset", "covset_label",
                      "formula")])
summ <- do.call(rbind, lapply(seq_len(nrow(key)), function(i) {
  k <- key[i, ]
  d <- all[all$method == k$method & all$feature_set == k$feature_set &
             all$contrast == k$contrast & all$covset == k$covset, ]
  n <- nrow(d)
  data.frame(k, n_features = n,
             n_p_lt_0.05 = sum(d$p < 0.05, na.rm = TRUE),
             expected_false_positives = round(n * 0.05, 2),
             ratio_observed_expected = round(sum(d$p < 0.05, na.rm = TRUE) / (n * 0.05), 3),
             n_q_lt_0.05 = sum(d$q < 0.05, na.rm = TRUE),
             min_q = round(min(d$q, na.rm = TRUE), 4),
             min_p = round(min(d$p, na.rm = TRUE), 5),
             n_passed_ss = if (all(is.na(d$passed_ss))) NA else sum(d$passed_ss, na.rm = TRUE),
             stringsAsFactors = FALSE)
}))
summ <- summ[order(summ$feature_set, summ$method, summ$contrast, summ$covset), ]
write.table(summ, file.path(eda_dir, "da_covariate_summary.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)

cat("\n=== covariate decomposition summary ===\n")
print(summ[, c("method", "feature_set", "contrast", "covset", "n_features",
               "n_p_lt_0.05", "expected_false_positives", "n_q_lt_0.05", "min_q")],
      row.names = FALSE)

cat("\nany q < 0.05 anywhere? ", sum(summ$n_q_lt_0.05 > 0), " cells\n")
cat("max observed/expected p<.05 ratio: ",
    max(summ$ratio_observed_expected, na.rm = TRUE), "\n")

writeLines(capture.output(sessionInfo()),
           file.path(eda_dir, "da_covariate_session_info.txt"))
cat("\nDONE in", round(as.numeric(difftime(Sys.time(), t_start, units = "secs")), 1), "s\n")
