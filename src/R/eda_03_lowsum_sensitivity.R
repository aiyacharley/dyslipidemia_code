#!/usr/bin/env Rscript
# =============================================================================
# eda_03_lowsum_sensitivity.R  --  t16 QC sensitivity analysis.
#
# Problem this answers
#   The MetaPhlAn table as delivered is closed to within rounding: per-sample
#   totals are 98.79-100.00 % and NO sample falls below 95 %.  The deficit that
#   matters is produced by our own preprocessing: dropping species below 10 %
#   prevalence removes a median of 0.33 % of community mass, but in 12/122
#   samples (9.8 %) it removes 5-25 % (worst FCTJ_XML4992: 74.91 % retained,
#   4 samples < 80 %).  In those samples a large share of the community sits in
#   rare taxa, so the prevalence filter does more than denoise.
#   A reviewer will ask whether that could have masked or manufactured a signal.
#   We therefore (a) re-close every sample to 100 % before analysis and
#   (b) re-run the entire differential-abundance and beta-diversity stack with
#   the 12 most-affected samples removed (n = 110), putting the full-sample and
#   subset results side by side.
#
#   Note on closure and DA: ANCOM-BC2 (sample-wise bias correction), Maaslin2
#   (TSS) and ALDEx2 (CLR) are all per-sample rescaling invariant, so for those
#   three methods re-closing is a numerical no-op.  Bray-Curtis distance is NOT
#   scale invariant, so the beta-diversity arm genuinely depends on it -- which
#   is why both the full and the subset matrix are recomputed here from the
#   re-closed table and cross-checked against the Python matrices.
#
# Scope
#   * three method families (ANCOM-BC2, Maaslin2, ALDEx2), species and
#     unstratified pathways, Group1 (DL vs NL) and Group2 (DPN vs ND),
#     adjusted (Gender+Age+BMI) and unadjusted;
#   * beta diversity: Bray-Curtis and Aitchison, PERMANOVA (adonis2) and
#     betadisper, unadjusted and covariate-adjusted.
#   Distances are recomputed in R for BOTH the full and the subset sample so the
#   two columns of the comparison are produced by one implementation; the R
#   full-sample Bray-Curtis matrix is cross-checked against the Python matrix in
#   dist_bray_curtis.tsv.
#
# Outputs -> outputs/02_microbiome/eda/
#   qc_lowsum_samples.tsv        the 12 samples and their attributes
#   qc_lowsum_sensitivity.tsv    long table: metric x contrast x full vs subset
#   qc_lowsum_da_full.tsv        per-feature DA results, full sample
#   qc_lowsum_da_subset.tsv      per-feature DA results, n = 110
#   qc_lowsum_log.txt
# =============================================================================

suppressPackageStartupMessages({
  library(ANCOMBC); library(Maaslin2); library(ALDEx2); library(vegan)
})

root <- Sys.getenv("LIPID_ROOT", unset = NA_character_)
if (is.na(root)) root <- normalizePath(getwd())
eda_dir <- file.path(root, "outputs/02_microbiome/eda")
dir.create(eda_dir, recursive = TRUE, showWarnings = FALSE)
log_con <- file(file.path(eda_dir, "qc_lowsum_log.txt"), open = "wt")
sink(log_con, split = TRUE)
on.exit({ sink(); close(log_con) }, add = TRUE)

t_start <- Sys.time()
cat("=== eda_03_lowsum_sensitivity.R ===\n")
cat("R:", R.version.string, "\n")
cat("started:", format(t_start, "%Y-%m-%dT%H:%M:%S"), "\n\n")

NPERM <- 9999
SEED <- 20261111
SCALE <- 1e4
PSEUDO <- 1
PREV <- 0.10
SUM_CUT <- 95

fmt_p <- function(p) if (is.na(p)) "NA" else sprintf("%.4f", p)

## ---------------------------------------------------------------- inputs ----
ss <- read.delim(file.path(root, "data/processed/sample_sheet.tsv"),
                 stringsAsFactors = FALSE)
rownames(ss) <- ss$SampleID
sp_all <- read.delim(file.path(root, "data/processed/features_species.tsv"),
                     row.names = 1, check.names = FALSE)
pw_all <- read.delim(file.path(root, "data/processed/features_pathways_unstratified.tsv"),
                     row.names = 1, check.names = FALSE)
stopifnot(identical(rownames(sp_all), ss$SampleID), identical(rownames(pw_all), ss$SampleID))

## The source table is closed; the deficit is introduced by the prevalence
## filter, so closure must be judged AFTER filtering (this is the bug that made
## the first version of this script fail: it tested the raw table, found zero
## samples below the cut, and Fisher's exact test choked on a 1 x 2 table).
src_sum <- rowSums(sp_all)
filt_mask <- colMeans(sp_all > 0) > PREV
sp_filt <- sp_all[, filt_mask, drop = FALSE]
filt_sum <- rowSums(sp_filt)
cat("source species-table column sums: median", round(median(src_sum), 2),
    "min", round(min(src_sum), 2), "max", round(max(src_sum), 2),
    " n<", SUM_CUT, "%: ", sum(src_sum < SUM_CUT), "\n")
cat("after", PREV * 100, "% prevalence filter:", ncol(sp_filt), "of", ncol(sp_all),
    "species; sums median", round(median(filt_sum), 2),
    "min", round(min(filt_sum), 2), "max", round(max(filt_sum), 2), "\n")
low <- names(filt_sum)[filt_sum < SUM_CUT]
cat("samples with post-filter sum <", SUM_CUT, "%:", length(low), "of",
    nrow(sp_filt), sprintf("(%.1f%%)", 100 * length(low) / nrow(sp_filt)), "\n")
print(round(sort(filt_sum[filt_sum < SUM_CUT]), 2))

low_df <- data.frame(SampleID = low,
                     source_sum_percent = round(src_sum[low], 3),
                     filtered_sum_percent = round(filt_sum[low], 3),
                     lost_percent = round(src_sum[low] - filt_sum[low], 3),
                     detected_source = rowSums(sp_all[low, ] > 0),
                     detected_analysed = rowSums(sp_filt[low, ] > 0),
                     Group1 = ss[low, "Group1"], Group2 = ss[low, "Group2"],
                     Gender = ss[low, "Gender"], Age = ss[low, "Age"],
                     BMI = ss[low, "BMI"], Shi_score = ss[low, "Shi_score"],
                     row.names = NULL, stringsAsFactors = FALSE)
low_df <- low_df[order(low_df$filtered_sum_percent), ]
write.table(low_df, file.path(eda_dir, "qc_lowsum_samples.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)

## confirm the samples are not confounded by group / sex / age / BMI
cat("\n-- is the post-filter mass deficit associated with any label? --\n")
lowflag <- rownames(sp_all) %in% low
## guard: if the flag were constant (all TRUE or all FALSE) table() is 1 x 2 and
## fisher.test() errors out.  Same for a degenerate 2 x 2 with a zero margin.
safe_fisher <- function(a, b, what) {
  tb <- table(a, b)
  if (any(dim(tb) < 2)) {
    cat(sprintf("  %-8s Fisher: degenerate table (%s), flag constant -> NA\n",
                what, paste(dim(tb), collapse = " x ")))
    return(NA_real_)
  }
  fisher.test(tb)$p.value
}
f1 <- safe_fisher(lowflag, ss$Group1, "Group1")
f2 <- safe_fisher(lowflag, ss$Group2, "Group2")
f3 <- safe_fisher(lowflag, ss$Gender, "Gender")
cat(sprintf("  Group1 Fisher p = %s  (DL %d/%d, NL %d/%d)\n", fmt_p(f1),
            sum(lowflag & ss$Group1 == "DL"), sum(ss$Group1 == "DL"),
            sum(lowflag & ss$Group1 == "NL"), sum(ss$Group1 == "NL")))
cat(sprintf("  Group2 Fisher p = %s\n", fmt_p(f2)))
cat(sprintf("  Gender Fisher p = %s\n", fmt_p(f3)))
wt <- wilcox.test(ss$BMI ~ lowflag); wa <- wilcox.test(ss$Age ~ lowflag)
ws <- wilcox.test(ss$Shi_score ~ lowflag)
cat(sprintf("  BMI  MWU p = %.4f  (affected median %.2f vs rest %.2f)\n", wt$p.value,
            median(ss$BMI[lowflag]), median(ss$BMI[!lowflag])))
cat(sprintf("  Age  MWU p = %.4f\n", wa$p.value))
cat(sprintf("  Shi  MWU p = %.4f\n", ws$p.value))
cat(sprintf("  lost-mass fraction: median %.2f %%  max %.2f %%\n",
            median(low_df$lost_percent), max(low_df$lost_percent)))

## ------------------------------------------------------- helper functions ---
reclose <- function(df, label, target = 100) {
  s <- rowSums(df)
  out <- df / s * target
  cat(sprintf("  re-close %-8s: pre %.2f-%.2f (median %.2f) -> %g\n",
              label, min(s), max(s), median(s), target))
  out
}

as_ancombc <- function(df) t(as.matrix(df)) * SCALE
as_aldex <- function(df) { m <- round(t(as.matrix(df)) * SCALE); m[m < 1] <- 0; m }

run_ancombc <- function(df, meta, tag, formula, grp, label) {
  a <- ancombc2(data = as_ancombc(df), taxa_are_rows = TRUE, meta_data = meta,
                fix_formula = formula, p_adj_method = "BH", prv_cut = 0,
                lib_cut = 0, group = grp, struc_zero = FALSE, neg_lb = FALSE,
                alpha = 0.05, verbose = FALSE, global = FALSE,
                pseudo = PSEUDO, pseudo_sens = TRUE)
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
               feature_set = tag, method = "ancombc2", stringsAsFactors = FALSE)
  }))
  out
}

run_maaslin <- function(df, meta, tag, fixed, label) {
  feat <- as.data.frame(t(df))
  md <- meta[colnames(feat), c("Group1", "Group2", "Gender", "Age", "BMI"), drop = FALSE]
  md$SampleID <- rownames(md)
  od <- file.path(tempdir(), paste0("ls_", tag, "_", label, "_", sample.int(1e6, 1)))
  unlink(od, recursive = TRUE)
  mm <- Maaslin2(input_data = feat, input_metadata = md, output = od,
                 fixed_effects = fixed, normalization = "TSS", transform = "LOG",
                 analysis_method = "LM", max_significance = 0.05, correction = "BH",
                 standardize = FALSE, plot_heatmap = FALSE, plot_scatter = FALSE,
                 cores = 4)
  r <- mm$results
  r <- r[!(r$metadata %in% c("Gender", "Age", "BMI")), , drop = FALSE]
  data.frame(feature = r$feature, contrast = label, term = r$metadata,
             coef = r$coef, stderr = r$stderr, p = r$pval, q = r$qval,
             N = r$N, N_not_zero = r$N.not.zero,
             feature_set = tag, method = "maaslin2", stringsAsFactors = FALSE)
}

run_aldex2 <- function(df, meta, tag, cond, label) {
  x <- aldex.clr(as_aldex(df), conds = as.character(cond), mc.samples = 128,
                 denom = "all", verbose = FALSE)
  tt <- aldex.ttest(x, paired.test = FALSE, verbose = FALSE)
  ef <- aldex.effect(x, verbose = FALSE)
  data.frame(feature = rownames(tt), contrast = label, term = "group",
             p = tt$we.ep, q = tt$we.eBH, wi_p = tt$wi.ep, wi_q = tt$wi.eBH,
             effect = ef$effect, overlap = ef$overlap,
             feature_set = tag, method = "aldex2", stringsAsFactors = FALSE)
}

## rbind over frames that do not share the same columns (the three DA methods
## each return a different native schema -- ANCOM-BC2 has W/passed_ss, Maaslin2
## has coef/N, ALDEx2 has effect/overlap).  A plain do.call(rbind, ...) fails
## with "numbers of columns of arguments do not match", so pad with NA.
rbind_fill <- function(frames) {
  frames <- Filter(Negate(is.null), frames)
  if (!length(frames)) return(NULL)
  cols <- unique(unlist(lapply(frames, names)))
  frames <- lapply(frames, function(d) {
    for (cc in setdiff(cols, names(d))) d[[cc]] <- NA
    d[, cols, drop = FALSE]
  })
  do.call(rbind, frames)
}

## distance machinery (one implementation for both sample sets)
multiplicative_replacement <- function(m) {
  m <- as.matrix(m)
  delta <- (0.65 / ncol(m))^2
  nz <- m == 0
  m[nz] <- delta
  m <- sweep(m, 1, 1 - rowSums(nz) * delta, "*")
  m
}
clr_mat <- function(m) {
  m <- multiplicative_replacement(m)
  lm <- log(m)
  sweep(lm, 1, rowMeans(lm), "-")
}
dist_bray <- function(m) vegdist(as.matrix(m), method = "bray")
dist_aich <- function(m) dist(clr_mat(m))

run_beta <- function(df, meta, tag, prefix) {
  Ds <- list(bray_curtis = dist_bray(df), aitchison = dist_aich(df))
  rows <- list()
  for (dn in names(Ds)) {
    D <- Ds[[dn]]
    for (g in c("Group1", "Group2")) {
      ## adonis2 evaluates the formula inside `data`, so the grouping variable
      ## must be a real column there: `D ~ meta[[g]] + ...` fails with
      ## "object 'g' not found".  Copy it in under a fixed name.
      md <- meta
      md$grp <- factor(meta[[g]])
      set.seed(SEED)
      m1 <- adonis2(D ~ grp + Gender + Age + BMI, data = md,
                    permutations = NPERM, by = "margin")
      set.seed(SEED)
      m0 <- adonis2(D ~ grp, data = md, permutations = NPERM, by = "margin")
      for (lab in c("unadjusted", "adjusted")) {
        mm <- if (lab == "unadjusted") m0 else m1
        ## by="margin" with an interaction-free model reports every term; the
        ## exposure is the row named "grp".
        if (!"grp" %in% rownames(mm)) {
          warning(sprintf("term 'grp' absent for %s/%s/%s", tag, dn, g))
          next
        }
        rows[[length(rows) + 1]] <- data.frame(
          sample_set = prefix, method = "adonis2", feature_set = tag,
          distance = dn, contrast = g, adjustment = lab,
          metric = "r2", value = mm["grp", "R2"], p_value = mm["grp", "Pr(>F)"],
          n = nrow(meta), stringsAsFactors = FALSE)
        rows[[length(rows) + 1]] <- data.frame(
          sample_set = prefix, method = "adonis2", feature_set = tag,
          distance = dn, contrast = g, adjustment = lab,
          metric = "pseudo_f", value = mm["grp", "F"],
          p_value = mm["grp", "Pr(>F)"],
          n = nrow(meta), stringsAsFactors = FALSE)
      }
    }
    for (g in c("Group1", "Group2")) {
      bd <- betadisper(D, meta[[g]], type = "median")
      set.seed(SEED)
      pt <- permutest(bd, permutations = NPERM)
      rows[[length(rows) + 1]] <- data.frame(
        sample_set = prefix, method = "betadisper", feature_set = tag,
        distance = dn, contrast = g, adjustment = "unadjusted",
        metric = "dispersion_f", value = pt$tab["Groups", "F"],
        p_value = pt$tab["Groups", "Pr(>F)"], n = nrow(meta),
        stringsAsFactors = FALSE)
    }
  }
  list(rows = rbind_fill(rows), dists = Ds)
}

## ------------------------------------------------------ 1. full vs subset ---
summ_rows <- list()
da_all <- list()

for (setname in c("full", "lowsum_removed")) {
  keep <- if (setname == "full") rep(TRUE, nrow(ss)) else !lowflag
  ssk <- ss[keep, , drop = FALSE]
  sp <- sp_all[keep, , drop = FALSE]
  pw <- pw_all[keep, , drop = FALSE]
  sp <- sp[, colMeans(sp > 0) > PREV, drop = FALSE]
  pw <- pw[, colMeans(pw > 0) > PREV, drop = FALSE]
  ## re-close after the prevalence filter (see header): the filter removes real
  ## mass in a minority of samples, so the filtered table is re-opened.
  sp <- reclose(sp, paste0("species/", setname), 100)
  pw <- reclose(pw, paste0("pathway/", setname), 1)
  meta <- data.frame(
    Group1 = factor(ssk$Group1, levels = c("DL", "NL")),
    Group2 = factor(ssk$Group2, levels = c("ND", "DPN")),
    Gender = ssk$Gender, Age = ssk$Age, BMI = ssk$BMI,
    row.names = ssk$SampleID)
  cat(sprintf("\n########## sample set: %-15s n = %3d  species = %d  pathways = %d\n",
              setname, nrow(ssk), ncol(sp), ncol(pw)))

  ## --- DA: three methods x two feature sets x two contrasts ----------------
  res <- list()
  for (tag in c("species", "pathway")) {
    df <- if (tag == "species") sp else pw
    res[[length(res) + 1]] <- run_ancombc(df, meta, tag, "Group1 + Gender + Age + BMI",
                                          "Group1", "G1_adj")
    res[[length(res) + 1]] <- run_ancombc(df, meta, tag, "Group1", "Group1", "G1_unadj")
    res[[length(res) + 1]] <- run_ancombc(df, meta, tag, "Group2 + Gender + Age + BMI",
                                          "Group2", "G2_adj")
    res[[length(res) + 1]] <- run_ancombc(df, meta, tag, "Group2", "Group2", "G2_unadj")
    res[[length(res) + 1]] <- run_maaslin(df, meta, tag,
                                          c("Group1", "Gender", "Age", "BMI"), "G1_adj")
    res[[length(res) + 1]] <- run_maaslin(df, meta, tag, c("Group1"), "G1_unadj")
    res[[length(res) + 1]] <- run_maaslin(df, meta, tag,
                                          c("Group2", "Gender", "Age", "BMI"), "G2_adj")
    res[[length(res) + 1]] <- run_maaslin(df, meta, tag, c("Group2"), "G2_unadj")
    res[[length(res) + 1]] <- run_aldex2(df, meta, tag, meta$Group1, "G1")
    res[[length(res) + 1]] <- run_aldex2(df, meta, tag, meta$Group2, "G2")
  }
  da <- rbind_fill(res)
  da$sample_set <- setname
  da_all[[setname]] <- da

  ## --- beta ---------------------------------------------------------------
  bt <- run_beta(sp, meta, "species", setname)
  bp <- run_beta(pw, meta, "pathway", setname)
  beta <- rbind(bt$rows, bp$rows)
  summ_rows[[length(summ_rows) + 1]] <- beta

  ## --- cross-check R Bray-Curtis against the Python matrix ---------------
  if (setname == "full") {
    py <- as.matrix(read.table(file.path(eda_dir, "dist_bray_curtis.tsv"),
                               header = FALSE, sep = "\t"))
    r_bc <- as.matrix(bt$dists$bray_curtis)
    cat(sprintf("  cross-check R vs Python Bray-Curtis: max|diff| = %.3e\n",
                max(abs(py - r_bc))))
    py_a <- as.matrix(read.table(file.path(eda_dir, "dist_aitchison.tsv"),
                                 header = FALSE, sep = "\t"))
    cat(sprintf("  cross-check R vs Python Aitchison  : max|diff| = %.3e\n",
                max(abs(py_a - as.matrix(bt$dists$aitchison)))))
  }

  ## --- compact summaries per method block --------------------------------
  for (tag in c("species", "pathway")) {
    for (md in c("ancombc2", "maaslin2", "aldex2")) {
      for (ct in if (md == "aldex2") c("G1", "G2") else
        c("G1_adj", "G1_unadj", "G2_adj", "G2_unadj")) {
        d <- da[da$feature_set == tag & da$method == md & da$contrast == ct, ]
        if (nrow(d) == 0) next
        summ_rows[[length(summ_rows) + 1]] <- data.frame(
          sample_set = setname, method = md, feature_set = tag,
          distance = NA, contrast = ct, adjustment = ct,
          metric = "n_features_q_lt_0.05", value = sum(d$q < 0.05, na.rm = TRUE),
          p_value = NA, n = nrow(meta), stringsAsFactors = FALSE)
        summ_rows[[length(summ_rows) + 1]] <- data.frame(
          sample_set = setname, method = md, feature_set = tag,
          distance = NA, contrast = ct, adjustment = ct,
          metric = "n_features_p_lt_0.05", value = sum(d$p < 0.05, na.rm = TRUE),
          p_value = NA, n = nrow(meta), stringsAsFactors = FALSE)
        summ_rows[[length(summ_rows) + 1]] <- data.frame(
          sample_set = setname, method = md, feature_set = tag,
          distance = NA, contrast = ct, adjustment = ct,
          metric = "min_q", value = min(d$q, na.rm = TRUE),
          p_value = NA, n = nrow(meta), stringsAsFactors = FALSE)
        summ_rows[[length(summ_rows) + 1]] <- data.frame(
          sample_set = setname, method = md, feature_set = tag,
          distance = NA, contrast = ct, adjustment = ct,
          metric = "n_features", value = nrow(d),
          p_value = NA, n = nrow(meta), stringsAsFactors = FALSE)
      }
    }
  }
}

da_both <- rbind_fill(da_all)
write.table(da_both, file.path(eda_dir, "qc_lowsum_da_both.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)
summ <- rbind_fill(summ_rows)
write.table(summ, file.path(eda_dir, "qc_lowsum_sensitivity.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)

## ------------------------------------------------------------- 2. report ----
cat("\n\n=== sensitivity summary: q<0.05 counts, full (n=122) vs subset (n=110) ===\n")
w <- reshape(summ[summ$metric %in% c("n_features_q_lt_0.05", "min_q"),
                  c("sample_set", "method", "feature_set", "contrast", "metric", "value")],
             idvar = c("method", "feature_set", "contrast", "metric"),
             timevar = "sample_set", direction = "wide")
print(w, row.names = FALSE)
cat("\n=== beta diversity p-values, full vs subset ===\n")
wb <- reshape(summ[summ$method %in% c("adonis2", "betadisper") &
                     summ$metric %in% c("r2", "dispersion_f"),
                   c("sample_set", "method", "feature_set", "distance", "contrast",
                     "adjustment", "metric", "p_value")],
              idvar = c("method", "feature_set", "distance", "contrast", "adjustment", "metric"),
              timevar = "sample_set", direction = "wide")
print(wb, row.names = FALSE)

writeLines(capture.output(sessionInfo()),
           file.path(eda_dir, "qc_lowsum_session_info.txt"))
cat("\nDONE in", round(as.numeric(difftime(Sys.time(), t_start, units = "secs")), 1), "s\n")
