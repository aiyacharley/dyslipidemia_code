#!/usr/bin/env Rscript
# =============================================================================
# eda_01_da.R  --  t16 item (2): differential abundance, three R methods in
#                  parallel, for species and for unstratified pathways.
#
# Methods
#   ANCOMBC::ancombc2   (analysis of compositions of microbiomes with bias
#                        correction; Lin & Peddada 2020, 2024)
#   Maaslin2            (TSS + LOG + LM, BH)  -- multivariable linear model
#   ALDEx2              (Welch t + BH, plus effect size / overlap)
#
# Contrasts (each requested adjusted and, where meaningful, unadjusted)
#   G1      Group1 (DL vs NL)                 -- definition-contaminated by C6
#   G2      Group2 (DPN vs ND)                -- clean w.r.t. C6b
#   G1xG2   Group1 * Group2                   -- lipid x dampness interaction
#
# Covariates forced in per C1/C3: Gender + Age + BMI (no selection).
#
# Scale / pseudo-count policy (see memo): ANCOM-BC2 is fitted on the percent
# scale multiplied by 1e4, so every sample sums to ~1e6 and the pseudo-count
# of 1 is 1e-6 of the library -- i.e. negligible. Fitting on proportions
# (library ~1) with the package default pseudo = 1 would add one whole library
# to every taxon; that mistake produces ~69 spurious "significant" species and
# is explicitly guarded against below by an invariance check.
#
# Outputs -> outputs/02_microbiome/eda/
# =============================================================================

suppressPackageStartupMessages({
  library(ANCOMBC); library(Maaslin2); library(ALDEx2)
})

root <- Sys.getenv("LIPID_ROOT", unset = NA_character_)
if (is.na(root)) root <- normalizePath(getwd())
eda_dir <- file.path(root, "outputs/02_microbiome/eda")
dir.create(eda_dir, recursive = TRUE, showWarnings = FALSE)
log_path <- file.path(eda_dir, "da_r_log.txt")
log_con <- file(log_path, open = "wt")
sink(log_con, split = TRUE)
on.exit({ sink(); close(log_con) }, add = TRUE)

t_start <- Sys.time()
cat("=== eda_01_da.R ===\n")
cat("R:", R.version.string, "\n")
cat("started:", format(t_start, "%Y-%m-%dT%H:%M:%S"), "\n\n")

## ---------------------------------------------------------------- inputs ----
ss <- read.delim(file.path(root, "data/processed/sample_sheet.tsv"),
                 stringsAsFactors = FALSE)
rownames(ss) <- ss$SampleID
sp <- read.delim(file.path(root, "data/processed/features_species.tsv"),
                 row.names = 1, check.names = FALSE)
pw <- read.delim(file.path(root, "data/processed/features_pathways_unstratified.tsv"),
                 row.names = 1, check.names = FALSE)
stopifnot(identical(rownames(sp), ss$SampleID), identical(rownames(pw), ss$SampleID))

PREV <- 0.10
sp <- sp[, colMeans(sp > 0) > PREV, drop = FALSE]
pw <- pw[, colMeans(pw > 0) > PREV, drop = FALSE]
cat("species after prevalence filter (>", PREV, "):", ncol(sp), "\n")
cat("pathways after prevalence filter (>", PREV, "):", ncol(pw), "\n")

meta <- data.frame(
  Group1    = factor(ss$Group1, levels = c("DL", "NL")),
  Group2    = factor(ss$Group2, levels = c("ND", "DPN")),
  four_cell = factor(ss$four_cell, levels = c("NLND", "NLDPN", "DLND", "DLDPN")),
  Gender    = ss$Gender, Age = ss$Age, BMI = ss$BMI,
  row.names = ss$SampleID
)

## ANCOM-BC2 scale: percent * 1e4 -> library ~1e6, pseudo 1 is 1e-6 relative
SCALE <- 1e4
PSEUDO <- 1
as_ancombc <- function(df) t(as.matrix(df)) * SCALE   # taxa x samples
as_aldex <- function(df) {                            # integer counts, same scale
  m <- t(as.matrix(df)) * SCALE
  m <- round(m); m[m < 1] <- 0; m
}

## ------------------------------------------------------- 0. invariance check --
cat("\n--- scale/pseudo invariance check (guards the pseudo-count trap) ---\n")
m_a <- as_ancombc(sp); m_b <- m_a * 10
inv <- ancombc2(data = m_a, taxa_are_rows = TRUE, meta_data = meta,
                fix_formula = "Group1 + Gender + Age + BMI", p_adj_method = "BH",
                prv_cut = 0, lib_cut = 0, group = "Group1", struc_zero = FALSE,
                neg_lb = FALSE, alpha = 0.05, verbose = FALSE, global = FALSE,
                pseudo = 1, pseudo_sens = FALSE)
invb <- ancombc2(data = m_b, taxa_are_rows = TRUE, meta_data = meta,
                 fix_formula = "Group1 + Gender + Age + BMI", p_adj_method = "BH",
                 prv_cut = 0, lib_cut = 0, group = "Group1", struc_zero = FALSE,
                 neg_lb = FALSE, alpha = 0.05, verbose = FALSE, global = FALSE,
                 pseudo = 10, pseudo_sens = FALSE)
d_lfc <- max(abs(inv$res$lfc_Group1NL - invb$res$lfc_Group1NL))
d_se  <- max(abs(inv$res$se_Group1NL  - invb$res$se_Group1NL))
cat(sprintf("  (x1e4, pseudo=1) vs (x1e5, pseudo=10):  max|dLFC| = %.3e  max|dSE| = %.3e\n", d_lfc, d_se))
cat(sprintf("  => inference depends on pseudo/library ratio, not on scale: %s\n",
            ifelse(d_lfc < 1e-8 && d_se < 1e-8, "PASS", "FAIL")))
cat(sprintf("  library size per sample: %.4g (min) .. %.4g (max); pseudo/library = %.2e\n",
            min(colSums(m_a)), max(colSums(m_a)), PSEUDO / mean(colSums(m_a))))
write.table(data.frame(check = c("max_abs_delta_lfc", "max_abs_delta_se",
                                 "library_min", "library_max", "pseudo_over_library"),
                       value = c(d_lfc, d_se, min(colSums(m_a)), max(colSums(m_a)),
                                 PSEUDO / mean(colSums(m_a)))),
            file.path(eda_dir, "da_ancombc_invariance.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)

## ------------------------------------------------------------- ANCOM-BC2 ----
run_ancombc <- function(df, tag, formula, grp, label) {
  t0 <- Sys.time()
  a <- ancombc2(data = as_ancombc(df), taxa_are_rows = TRUE, meta_data = meta,
                fix_formula = formula, p_adj_method = "BH", prv_cut = 0,
                lib_cut = 0, group = grp, struc_zero = FALSE, neg_lb = FALSE,
                alpha = 0.05, verbose = FALSE, global = FALSE,
                pseudo = PSEUDO, pseudo_sens = TRUE)
  el <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  r <- a$res
  terms <- setdiff(names(r)[grepl("^lfc_", names(r))], "lfc_(Intercept)")
  out <- do.call(rbind, lapply(terms, function(tm) {
    s <- sub("^lfc_", "", tm)
    data.frame(feature = r$taxon, contrast = label, term = s,
               lfc = r[[tm]], se = r[[paste0("se_", s)]],
               W = r[[paste0("W_", s)]], p = r[[paste0("p_", s)]],
               q = r[[paste0("q_", s)]],
               passed_ss = r[[paste0("passed_ss_", s)]],
               diff_robust = r[[paste0("diff_robust_", s)]],
               stringsAsFactors = FALSE)
  }))
  cat(sprintf("  ANCOMBC2 %-22s %-28s %5.1fs  terms: %s\n", tag, label, el,
              paste(terms, collapse = ";")))
  out$feature_set <- tag
  out
}

cat("\n--- ANCOM-BC2 (adjusted: Gender + Age + BMI) ---\n")
ac <- list(
  run_ancombc(sp, "species",  "Group1 + Gender + Age + BMI", "Group1", "G1_adj"),
  run_ancombc(sp, "species",  "Group1",                      "Group1", "G1_unadj"),
  run_ancombc(sp, "species",  "Group2 + Gender + Age + BMI", "Group2", "G2_adj"),
  run_ancombc(sp, "species",  "Group2",                      "Group2", "G2_unadj"),
  run_ancombc(sp, "species",  "Group1 * Group2 + Gender + Age + BMI", "Group1", "G1xG2_adj"),
  run_ancombc(pw, "pathway",  "Group1 + Gender + Age + BMI", "Group1", "G1_adj"),
  run_ancombc(pw, "pathway",  "Group1",                      "Group1", "G1_unadj"),
  run_ancombc(pw, "pathway",  "Group2 + Gender + Age + BMI", "Group2", "G2_adj"),
  run_ancombc(pw, "pathway",  "Group2",                      "Group2", "G2_unadj"),
  run_ancombc(pw, "pathway",  "Group1 * Group2 + Gender + Age + BMI", "Group1", "G1xG2_adj")
)
ac <- do.call(rbind, ac)
write.table(ac, file.path(eda_dir, "da_ancombc.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)
cat("  rows:", nrow(ac), "\n")

## ------------------------------------------------------------- Maaslin2 -----
# TSS + LOG + LM is Maaslin2's standard pipeline; the log link makes it a
# log-ratio-style model and therefore addresses the compositional objection.
run_maaslin <- function(df, tag, fixed, label) {
  t0 <- Sys.time()
  feat <- as.data.frame(t(df))                       # features x samples
  md <- meta[colnames(feat), c("Group1", "Group2", "Gender", "Age", "BMI"), drop = FALSE]
  md$SampleID <- rownames(md)
  od <- file.path(tempdir(), paste0("maaslin_", tag, "_", label))
  unlink(od, recursive = TRUE)
  mm <- Maaslin2(input_data = feat, input_metadata = md, output = od,
                 fixed_effects = fixed,
                 normalization = "TSS", transform = "LOG", analysis_method = "LM",
                 max_significance = 0.05, correction = "BH", standardize = FALSE,
                 plot_heatmap = FALSE, plot_scatter = FALSE, cores = 4)
  el <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  r <- mm$results
  keep <- !(r$metadata %in% c("Gender", "Age", "BMI"))
  r <- r[keep, , drop = FALSE]
  cat(sprintf("  Maaslin2 %-10s %-10s %5.1fs  rows: %d\n", tag, label, el, nrow(r)))
  data.frame(feature = r$feature, contrast = label, term = r$metadata,
             coef = r$coef, stderr = r$stderr, p = r$pval, q = r$qval,
             N = r$N, N_not_zero = r$N.not.zero,
             feature_set = tag, stringsAsFactors = FALSE)
}

cat("\n--- Maaslin2 (TSS + LOG + LM, BH) ---\n")
ma <- list(
  run_maaslin(sp, "species", c("Group1", "Gender", "Age", "BMI"), "G1_adj"),
  run_maaslin(sp, "species", c("Group1"),                         "G1_unadj"),
  run_maaslin(sp, "species", c("Group2", "Gender", "Age", "BMI"), "G2_adj"),
  run_maaslin(sp, "species", c("Group2"),                         "G2_unadj"),
  run_maaslin(pw, "pathway", c("Group1", "Gender", "Age", "BMI"), "G1_adj"),
  run_maaslin(pw, "pathway", c("Group1"),                         "G1_unadj"),
  run_maaslin(pw, "pathway", c("Group2", "Gender", "Age", "BMI"), "G2_adj"),
  run_maaslin(pw, "pathway", c("Group2"),                         "G2_unadj")
)
ma <- do.call(rbind, ma)
write.table(ma, file.path(eda_dir, "da_maaslin.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)
cat("  rows:", nrow(ma), "\n")

## --------------------------------------------------------------- ALDEx2 -----
# ALDEx2 is scale-invariant in principle but needs a count matrix; we use the
# same 1e6-per-sample scale. Absolute depths are unavailable (relative
# abundance only) so the Dirichlet prior carries no absolute information --
# stated as a limitation in the memo.
# rab.win.* column names depend on the group labels present in `cond`
run_aldex2 <- function(df, tag, cond, label) {
  t0 <- Sys.time()
  cnt <- as_aldex(df)
  x <- aldex.clr(cnt, conds = as.character(cond), mc.samples = 128,
                 denom = "all", verbose = FALSE)
  tt <- aldex.ttest(x, paired.test = FALSE, verbose = FALSE)
  ef <- aldex.effect(x, verbose = FALSE)
  el <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  rabcols <- grep("^rab\\.win\\.", names(ef), value = TRUE)
  out <- data.frame(feature = rownames(tt), contrast = label,
                    we_p = tt$we.ep, we_q = tt$we.eBH,
                    wi_p = tt$wi.ep, wi_q = tt$wi.eBH,
                    effect = ef$effect, overlap = ef$overlap,
                    diff_btw = ef$diff.btw, diff_win = ef$diff.win,
                    feature_set = tag, stringsAsFactors = FALSE)
  out$rab_A <- ef[[rabcols[1]]]; out$rab_B <- ef[[rabcols[2]]]
  out$rab_A_name <- sub("^rab\\.win\\.", "", rabcols[1])
  out$rab_B_name <- sub("^rab\\.win\\.", "", rabcols[2])
  cat(sprintf("  ALDEx2 %-8s %-8s %5.1fs  n q<.05: %d  (A=%s, B=%s)\n", tag, label, el,
              sum(out$we_q < 0.05, na.rm = TRUE), out$rab_A_name[1], out$rab_B_name[1]))
  out
}

cat("\n--- ALDEx2 (Welch t + BH, effect size) ---\n")
al <- list(
  run_aldex2(sp, "species", meta$Group1, "G1"),
  run_aldex2(sp, "species", meta$Group2, "G2"),
  run_aldex2(pw, "pathway", meta$Group1, "G1"),
  run_aldex2(pw, "pathway", meta$Group2, "G2")
)
al <- do.call(rbind, al)
write.table(al, file.path(eda_dir, "da_aldex.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)
cat("  rows:", nrow(al), "\n")

## ---------------------------------------------------------------- session ---
si <- capture.output(sessionInfo())
writeLines(c(paste("R:", R.version.string),
             paste("elapsed_s:", round(as.numeric(difftime(Sys.time(), t_start, units = "secs")), 1)),
             "", si), file.path(eda_dir, "da_r_session_info.txt"))
cat("\nDONE in", round(as.numeric(difftime(Sys.time(), t_start, units = "secs")), 1), "s\n")
cat("packages: ANCOMBC", as.character(packageVersion("ANCOMBC")),
    "| Maaslin2", as.character(packageVersion("Maaslin2")),
    "| ALDEx2", as.character(packageVersion("ALDEx2")), "\n")
