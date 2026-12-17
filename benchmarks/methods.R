# The R side of benchmarks/methods.py: Rscript methods.R METHOD FOLDER CORES. Each method reads the inputs methods.py
# wrote to FOLDER and writes beta.bin, one effect per fitted record and unit of dosage. An individual-level fit also
# writes intercept.bin: the intercept and the covariates' effects.
arguments <- commandArgs(trailingOnly = TRUE)
method <- arguments[1]; folder <- arguments[2]; cores <- as.integer(arguments[3])
path <- function(name) file.path(folder, name)
numbers <- function(name, what = "double", size = 8) readBin(path(name), what, n = file.size(path(name)) / size, size = size, endian = "little")
save_effects <- function(values, name = "beta.bin") writeBin(as.double(values), path(name), size = 8, endian = "little")
set.seed(1)

if (method %in% c("ldpred2", "lassosum2")) {
  # The band holds too many correlations for one dgCMatrix, so the compact SFBM is built a block of columns at a time. It
  # stays in the folder for the next method.
  suppressPackageStartupMessages({library(bigstatsr); library(bigsnpr); library(Matrix)})
  meta <- scan(path("meta.txt"), quiet = TRUE); p <- meta[1]; n <- meta[2]; chunk <- meta[3]
  statistics <- matrix(numbers("sumstats.bin"), ncol = 2, byrow = TRUE)
  frame <- data.frame(beta = statistics[, 1], beta_se = statistics[, 2], n_eff = n)
  if (file.exists(path("sfbm.rds"))) correlation <- readRDS(path("sfbm.rds")) else {
    lo <- numbers("ld_lo.bin", "integer", 4); hi <- numbers("ld_hi.bin", "integer", 4)
    values <- file(path("ld_values.bin"), "rb"); correlation <- NULL
    for (first in seq(1, p, by = chunk)) {
      columns <- first:min(first + chunk - 1, p); counts <- hi[columns] - lo[columns]; offset <- lo[first]
      block <- new("dgCMatrix", i = as.integer(sequence(counts, from = lo[columns] - offset)), p = as.integer(c(0, cumsum(counts))),
                   Dim = as.integer(c(hi[max(columns)] - offset, length(columns))), x = readBin(values, "double", n = sum(counts), size = 4, endian = "little"))
      if (is.null(correlation)) correlation <- as_SFBM(block, path("sfbm"), compact = TRUE) else correlation$add_columns(block, offset)
    }
    close(values); file.remove(path("ld_values.bin")); saveRDS(correlation, path("sfbm.rds"))
  }
}

if (method == "ldpred2") {
  # The bigsnpr tutorial's LDpred2-auto (privefl.github.io/bigsnpr/articles/LDpred2.html)
  scores <- numbers("ld_scores.bin")
  regression <- with(frame, snp_ldsc(scores, p, chi2 = (beta / beta_se)^2, sample_size = n_eff, blocks = NULL))
  chains <- snp_ldpred2_auto(correlation, frame, h2_init = max(regression[["h2"]], 0.001), vec_p_init = seq_log(1e-4, 0.2, length.out = 30),
                             ncores = cores, allow_jump_sign = FALSE, shrink_corr = 0.95, use_MLE = FALSE)
  spread <- vapply(chains, function(chain) diff(range(chain$corr_est)), numeric(1))
  keep <- which(spread > 0.95 * quantile(spread, 0.95, na.rm = TRUE))
  if (length(keep) == 0) stop("no LDpred2-auto chain passed the tutorial's filter")
  cat("ldpred2: h2", median(vapply(chains[keep], function(chain) chain$h2_est, numeric(1))), "p", median(vapply(chains[keep], function(chain) chain$p_est, numeric(1))),
      "chains kept", length(keep), "of", length(chains), "\n")
  save_effects(rowMeans(sapply(chains[keep], function(chain) chain$beta_est)))
} else if (method == "lassosum2") {
  # bigsnpr's default grid, a column of effects for each of its settings
  fitted <- snp_lassosum2(correlation, frame, ncores = cores)
  save_effects(fitted)
  write.table(attr(fitted, "grid_param")[, c("lambda", "delta")], path("grid.tsv"), sep = "\t", row.names = FALSE, quote = FALSE)
} else if (method == "sbayesrc") {
  # The package's own steps: each block's eigen decomposition, the merge, the sampler and its tuning. Only the starting
  # shares of the mixture are not its defaults, which are meant for millions of records (CONTEST.md).
  suppressPackageStartupMessages(library(SBayesRC))
  ld <- path("ld")
  for (index in seq_len(nrow(data.table::fread(file.path(ld, "ldm.info"))))) {
    LDstep3(outDir = ld, blockIndex = index)
    file.remove(file.path(ld, paste0("b", index, ".ldm.full.bin")))
  }
  LDstep4(outDir = ld)
  sample_effects <- function(name, ...) {
    sbayesrc(mafile = path("gwas.ma"), LDdir = ld, outPrefix = path(name), startPi = c(0.9, 0.05, 0.03, 0.01, 0.01), annot = if (file.exists(path("annotations.txt"))) path("annotations.txt") else "", ...)
    data.table::fread(path(paste0(name, ".txt")))
  }
  fitted <- tryCatch(sample_effects("tuned"), error = function(problem) {
    advice <- conditionMessage(problem)
    if (grepl("bTune=FALSE", advice, fixed = TRUE)) {
      cat("sbayesrc: no valid tuning, fitted without it\n")
      sample_effects("untuned", bTune = FALSE)
    } else if (grepl("expand the tuning grid", advice, fixed = TRUE)) {
      cat("sbayesrc: the lowest threshold was the best, tuned again with lower ones\n")
      sample_effects("lower", tuneStep = c(0.995, 0.9, 0.8, 0.7, 0.6))
    } else stop(problem)
  })
  if (!any(fitted$BETA != 0)) stop("SBayesRC's sampler dropped every record and took none up again")
  save_effects(fitted$BETA[match(data.table::fread(path("gwas.ma"))$SNP, fitted$SNP)])
} else if (method == "lasso") {
  # The authors' penalized regression for polygenic scores (Prive, Aschard and Blum 2019, Genetics): cross-model
  # selection and averaging over the elastic net's mixing values, the covariates unpenalized.
  suppressPackageStartupMessages(library(bigstatsr))
  meta <- scan(path("meta.txt"), quiet = TRUE); n <- meta[1]; p <- meta[2]
  genotypes <- FBM.code256(n, p, code = c(0:254 / 127, NA), backingfile = path("codes"), create_bk = FALSE)
  covariates <- matrix(numbers("covariates.bin"), nrow = n); outcome <- numbers("outcome.bin")
  regression <- if (meta[3] == 1) big_spLogReg else big_spLinReg
  fitted <- regression(genotypes, outcome, covar.train = covariates, pf.covar = rep(0, ncol(covariates)), alphas = c(1, 0.01, 1e-4), K = 10, ncores = cores)
  best <- summary(fitted, best.only = TRUE)
  effects <- best$beta[[1]]; kept <- attr(fitted, "ind.col"); records <- length(kept)
  cat("lasso: alpha", best$alpha, "records with an effect", best$nb_var, "message", unlist(best$message), "\n")
  beta <- numeric(p); beta[kept] <- effects[seq_len(records)]
  save_effects(beta)
  save_effects(c(best$intercept, effects[-seq_len(records)]), "intercept.bin")
} else stop("unknown method ", method)
