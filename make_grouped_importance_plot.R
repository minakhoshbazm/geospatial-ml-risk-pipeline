# Matplotlib-like grouped permutation importance plot for manuscript
input <- "results/permutation_importance_full_dynamic_xgboost.csv"
out1 <- "results/plots/grouped_permutation_importance_full_dynamic_xgboost.png"
out2 <- "manuscript/grouped_permutation_importance_full_dynamic_xgboost.png"

df <- read.csv(input, stringsAsFactors = FALSE)
df$feature_group[grepl("^Wild bird .* lags$", df$feature_group)] <- "Wild bird observation lags"
agg <- aggregate(importance_mean ~ feature_group, data = df, FUN = sum)
name_map <- c(
  "NDVI dynamics" = "Recent NDVI\nchanges",
  "Dynamic satellite land-cover" = "Recent land-cover\nchanges",
  "Static poultry density/diversity" = "Poultry density\nand diversity",
  "Built infrastructure" = "Built-up area\n/infrastructure",
  "Road accessibility" = "Road access",
  "Recent outbreak distance" = "Distance to\nrecent outbreaks",
  "Wild bird observation lags" = "Wild-bird observations\n(lagged)",
  "Static water/wetland proximity" = "Long-term water/\nwetland proximity",
  "Weather windows" = "Recent weather\nconditions"
)
agg$label <- ifelse(agg$feature_group %in% names(name_map), name_map[agg$feature_group], agg$feature_group)
agg <- agg[order(agg$importance_mean), ]
cols <- rep("#2ca02c", nrow(agg))
cols[agg$importance_mean < 0] <- "#7f7f7f"

make_plot <- function(path) {
  png(path, width = 3600, height = 2000, res = 300)
  par(mar = c(5.2, 12.6, 3.2, 1.2), family = "sans", bg = "white")
  bp <- barplot(
    agg$importance_mean,
    names.arg = agg$label,
    horiz = TRUE,
    las = 1,
    col = cols,
    border = NA,
    xlim = c(min(-0.006, min(agg$importance_mean) * 1.2), max(agg$importance_mean) * 1.08),
    cex.names = 0.78,
    cex.axis = 0.95,
    xlab = "AP decrease after shuffling each predictor group",
    main = "Predictor Group Importance on Time-Based Test Set",
    cex.main = 1.15,
    cex.lab = 1.0
  )
  abline(v = 0, col = "black", lwd = 1)
  box(col = "black", lwd = 1.2)
  vals <- sprintf("%.3f", agg$importance_mean)
  offset <- max(agg$importance_mean) * 0.01
  for (i in seq_along(bp)) {
    x <- agg$importance_mean[i]
    if (x >= 0) {
      text(x + offset, bp[i], vals[i], pos = 4, cex = 0.78, col = "black")
    } else {
      text(x - offset, bp[i], vals[i], pos = 2, cex = 0.78, col = "black")
    }
  }
  dev.off()
}

make_plot(out1)
make_plot(out2)
print(agg[, c("feature_group", "label", "importance_mean")])
