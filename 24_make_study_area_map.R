#!/usr/bin/env Rscript

# Rebuild the two-panel Boston study-area map. Land polygons use Natural Earth
# 1:10m data, clipped to the plotted region. The target polygon comes from the
# project's NOAA ENC GeoJSON.

args <- commandArgs(trailingOnly = TRUE)
project <- if (length(args) >= 1) args[[1]] else "."
out_dir <- file.path(project, "figures")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

features <- read.csv(file.path(project, "data/processed/features_training_2022_2026_jun.csv"),
                     stringsAsFactors = FALSE)
arrivals <- read.csv(file.path(project, "reports/arrivals_training_2022_2026_jun_audited.csv"),
                     stringsAsFactors = FALSE)
strong_ids <- arrivals$voyage_id[arrivals$prearrival_heading_status == "direction_confirmed_by_course_and_track"]
features <- features[features$voyage_id %in% strong_ids, c("lat", "lon")]
features <- features[is.finite(features$lat) & is.finite(features$lon), ]
land <- read.csv(file.path(out_dir, "land_mask_runs_from_natural_earth.csv"))

# Parse the local one-feature GeoJSON boundary without external R packages.
geo <- paste(readLines(file.path(project, "data/reference/boston_precautionary_area_noaa_enc.geojson"),
                       warn = FALSE), collapse = "")
start <- regexpr("\\\"coordinates\\\"[[:space:]]*:[[:space:]]*\\[\\[", geo, perl = TRUE)
if (start[[1]] < 0) stop("Could not find the NOAA boundary coordinates.")
tail <- substring(geo, start[[1]] + attr(start, "match.length"))
end <- regexpr("\\]\\]", tail, perl = TRUE)
if (end[[1]] < 0) stop("Could not find the end of the NOAA boundary ring.")
ring_text <- substring(tail, 1, end[[1]] - 1)
pair_matches <- regmatches(ring_text, gregexpr("-?[0-9]+\\.?[0-9]*[[:space:]]*,[[:space:]]*-?[0-9]+\\.?[0-9]*", ring_text, perl = TRUE))[[1]]
boundary <- do.call(rbind, lapply(pair_matches, function(pair)
  as.numeric(strsplit(gsub("[[:space:]]", "", pair), ",", fixed = TRUE)[[1]])))
colnames(boundary) <- c("lon", "lat")

mid_lat <- 41.5
lon_scale <- cos(mid_lat * pi / 180)
xx <- function(lon) lon * lon_scale
lon_ticks <- function(x) x / lon_scale
water <- "#edf5f8"
land_color <- "#dbe4d7"
regional_xlim <- xx(c(-72.0, -64.4))
regional_ylim <- c(38.3, 44.2)
detail_xlim <- xx(c(-71.50, -70.30))
detail_ylim <- c(42.00, 42.88)

draw_panel <- function(xlim, ylim, title, detail = FALSE) {
  plot(NA, xlim = xlim, ylim = ylim, asp = 1, axes = FALSE,
       xlab = "Longitude (W)", ylab = "Latitude (N)",
       main = title, xaxs = "i", yaxs = "i", cex.main = 1.05,
       col.lab = "#273746", col.main = "#183247", col.axis = "#273746",
       bty = "o")
  # asp = 1 expands the plotted user limits to preserve geographic scale;
  # paint the full plotting region so those expanded margins remain water.
  usr <- par("usr")
  rect(usr[1], usr[3], usr[2], usr[4], col = water, border = NA)
  # Coast mask: narrow geographic strips derived from the user-supplied map.
  rect(xx(land$lon_min), land$lat_min, xx(land$lon_max), land$lat_max,
       col = land_color, border = NA)
  lons <- if (detail) seq(-71.5, -70.3, by = 0.2) else seq(-72, -64, by = 1)
  lats <- if (detail) seq(42.0, 42.8, by = 0.2) else seq(39, 44, by = 1)
  abline(v = xx(lons), h = lats, col = "#d1dfe5", lty = 3, lwd = 0.7)
  if (!detail) {
    points(xx(features$lon), features$lat, pch = 16, cex = 0.24,
           col = grDevices::adjustcolor("#3d718b", alpha.f = 0.16))
  } else {
    local <- features[features$lon >= -71.50 & features$lon <= -70.30 &
                        features$lat >= 42.00 & features$lat <= 42.88, ]
    points(xx(local$lon), local$lat, pch = 16, cex = 0.32,
           col = grDevices::adjustcolor("#3d718b", alpha.f = 0.22))
  }
  polygon(xx(boundary[, "lon"]), boundary[, "lat"],
          col = grDevices::adjustcolor("#d9534f", alpha.f = 0.18),
          border = "#bd3531", lwd = 1.5)
  boston <- c(lon = -71.0589, lat = 42.3601)
  points(xx(boston["lon"]), boston["lat"], pch = 21, bg = "#153b57",
         col = "white", cex = 1.15, lwd = 0.8)
  text(xx(boston["lon"]), boston["lat"], labels = "Boston", pos = 2,
       cex = if (detail) 0.82 else 0.75, col = "#153b57", font = 2, xpd = NA)
  axis(1, at = xx(lons), labels = sprintf("%.1f\u00b0W", abs(lons)),
       cex.axis = 0.72, col = "#627782", col.axis = "#344955", tck = -0.018)
  axis(2, at = lats, labels = sprintf("%.1f\u00b0N", lats), las = 1,
       cex.axis = 0.72, col = "#627782", col.axis = "#344955", tck = -0.018)
  box(col = "#9aabb3", lwd = 0.8)
  if (!detail) {
    rect(detail_xlim[1], detail_ylim[1], detail_xlim[2], detail_ylim[2],
         border = "#bd3531", lty = 2, lwd = 1.2)
    legend("bottomright", inset = 0.02,
           legend = c("Strong-arrival AIS snapshots", "Boston", "Buoy B target boundary", "Panel B detail extent"),
           pch = c(16, 21, NA, NA),
           lty = c(NA, NA, 1, 2),
           col = c("#3d718b", "#153b57", "#bd3531", "#bd3531"),
           pt.bg = c(NA, "#153b57", NA, NA),
           lwd = c(NA, NA, 1.5, 1.2), bty = "n", cex = 0.68, y.intersp = 0.95)
    mtext("Regional view", side = 3, line = 0.15, adj = 0, cex = 0.72, col = "#526874")
  } else {
    mtext("Boundary detail", side = 3, line = 0.15, adj = 0, cex = 0.72, col = "#526874")
  }
}

draw_figure <- function() {
  op <- par(no.readonly = TRUE)
  on.exit(par(op))
  layout(matrix(c(1, 2), nrow = 1), widths = c(1.12, 1))
  par(mar = c(4.0, 4.2, 3.0, 1.0), oma = c(2.7, 0.2, 1.0, 0.2),
      family = "Helvetica", cex = 0.95)
  draw_panel(regional_xlim, regional_ylim, "A. Regional AIS coverage", detail = FALSE)
  par(mar = c(4.0, 4.2, 3.0, 1.0))
  draw_panel(detail_xlim, detail_ylim, "B. Boston Buoy B area", detail = TRUE)
  mtext(paste0("Each point is a feature snapshot from a strong course-and-track-supported voyage; n = ",
               format(nrow(features), big.mark = ","),
               ". Point cloud shows model-development snapshots, not the full raw AIS archive."),
        side = 1, outer = TRUE, line = 1.0, cex = 0.78, col = "#405563")
  mtext("Target polygon: NOAA ENC precautionary-area geometry (WGS 84).",
        side = 1, outer = TRUE, line = 0.05, cex = 0.72, col = "#637984")
}

png(file.path(out_dir, "study_area_map.png"), width = 3600, height = 2100,
    res = 300, type = "quartz", bg = "white")
draw_figure()
dev.off()
pdf(file.path(out_dir, "study_area_map.pdf"), width = 12, height = 7,
    family = "Helvetica", useDingbats = FALSE)
draw_figure()
dev.off()
cat("Strong voyages:", length(strong_ids), "\n")
cat("AIS snapshots plotted:", nrow(features), "\n")
cat("Land mask strips:", nrow(land), "\n")
cat("Boundary vertices:", nrow(boundary), "\n")
