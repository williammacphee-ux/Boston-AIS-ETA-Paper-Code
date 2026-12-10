#!/usr/bin/env Rscript

# Plot final, once-scored Q4 2025 holdout metrics by actual lead-time band.
# Values and voyage-bootstrap intervals are extracted from the frozen
# evaluation report and stored in the companion CSV; nothing is refit here.

args <- commandArgs(trailingOnly = TRUE)
project <- if (length(args) >= 1) args[[1]] else "."
metrics <- read.csv(file.path(project, "reports/q4_2025_lead_band_accuracy.csv"),
                    stringsAsFactors = FALSE)
out_dir <- file.path(project, "figures")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

bands <- metrics$lead_band_h
band_labels <- paste0(bands, " h\n(n = ", metrics$voyages, ")")
values <- list(
  baseline = metrics$baseline_voyage_mae_h,
  model = metrics$model_voyage_mae_h
)
intervals <- list(
  baseline = as.matrix(metrics[, c("baseline_ci_low_h", "baseline_ci_high_h")]),
  model = as.matrix(metrics[, c("model_ci_low_h", "model_ci_high_h")])
)

col_baseline <- "#3d718b"
col_model <- "#153b57"
grid <- "#d1dfe5"
axis_col <- "#526874"

draw_figure <- function() {
  op <- par(no.readonly = TRUE)
  on.exit(par(op))
  par(mar = c(5.6, 5.2, 3.2, 1.2), oma = c(2.3, 0.2, 0.2, 0.2),
      family = "Helvetica", cex = 1.0)

  x <- seq_along(bands)
  offsets <- c(-0.13, 0.13)
  ymax <- 20
  plot(NA, xlim = c(0.55, 4.45), ylim = c(0, ymax), axes = FALSE,
       xlab = "Actual time before arrival",
       ylab = "Voyage-average mean absolute error (hours)",
       main = "ETA accuracy by lead time | Held-out Q4 2025",
       col.lab = "#273746", col.main = "#183247", cex.main = 1.05,
       xaxs = "i", yaxs = "i", bty = "o")
  abline(h = seq(0, ymax, by = 2), col = grid, lty = 3, lwd = 0.8)
  axis(1, at = x, labels = band_labels, tick = FALSE, line = 0.35,
       cex.axis = 0.82, col.axis = "#344955")
  axis(2, at = seq(0, ymax, by = 2), las = 1,
       cex.axis = 0.78, col.axis = "#344955", col = axis_col, tck = -0.018)
  box(col = "#9aabb3", lwd = 0.8)

  series <- list(baseline = list(color = col_baseline, pch = 21),
                 model = list(color = col_model, pch = 22))
  for (j in seq_along(series)) {
    name <- names(series)[j]
    xx <- x + offsets[j]
    yy <- values[[name]]
    ci <- intervals[[name]]
    arrows(xx, ci[, 1], xx, ci[, 2], angle = 90, code = 3,
           length = 0.055, lwd = 1.4, col = series[[name]]$color)
    points(xx, yy, pch = series[[name]]$pch, cex = 1.15,
           bg = series[[name]]$color, col = "white", lwd = 0.8)
  }
  legend("topleft", inset = 0.025,
         legend = c("Distance/speed baseline", "Frozen gradient boosting"),
         pch = c(21, 22), pt.bg = c(col_baseline, col_model),
         col = c(col_baseline, col_model), pt.cex = 1.05,
         bty = "n", bg = "white", box.col = NA,
         cex = 0.78, y.intersp = 1.1)
  mtext("Points show voyage-average MAE; whiskers show 95% voyage-bootstrap confidence intervals.",
        side = 1, outer = TRUE, line = 0.15, cex = 0.74, col = "#637984")
  mtext("The 18-30 h estimate is based on 11 voyages; interpret that band cautiously.",
        side = 1, outer = TRUE, line = 1.05, cex = 0.74, col = "#405563")
}

png(file.path(out_dir, "lead_time_accuracy.png"), width = 3600, height = 2100,
    res = 300, type = "quartz", bg = "white")
draw_figure()
dev.off()
pdf(file.path(out_dir, "lead_time_accuracy.pdf"), width = 12, height = 7,
    family = "Helvetica", useDingbats = FALSE)
draw_figure()
dev.off()
cat("Holdout period: 2025-10-01 through 2025-12-31\n")
cat("Strong-label arrivals:", max(metrics$voyages), "\n")
cat("Written figures to", out_dir, "\n")
