# Run with grf 2.5.0 and the accompanying gss-counts.csv.
library(grf)
cells <- read.csv("gss-counts.csv")
d <- cells[rep(seq_len(nrow(cells)), cells$n), ]
stopifnot(nrow(d) == 27895)
X <- as.matrix(d[c("year", "ideology")])
forest <- causal_forest(
  X, d$Y, d$W, W.hat = 0.5, num.trees = 400,
  min.node.size = 75, seed = 4728, num.threads = 1
)
x <- cbind(year = 2000, ideology = 1:7)
p <- predict(forest, x, estimate.variance = TRUE)
se <- sqrt(p$variance.estimates)
print(data.frame(ideology = 1:7, effect_pp = 100 * p$predictions,
                lower_pp = 100 * (p$predictions - 1.96 * se),
                upper_pp = 100 * (p$predictions + 1.96 * se)))

# Reconstruct package predictions by solving the weighted local R regressions.
a <- get_forest_weights(forest, x)
u <- d$Y - drop(forest$Y.hat)
v <- d$W - 0.5
slopes <- vapply(1:7, function(j) {
  unname(coef(lm(u ~ v, weights = as.numeric(as.matrix(a[j, , drop = FALSE]))))[2])
}, numeric(1))
stopifnot(max(abs(slopes - as.numeric(p$predictions))) < 1e-8)
print(100 * tapply(d$Y, d$W, mean))
# The binary response Y is 1 for "too much". W = 1 denotes "welfare".
# A constant R-loss minimizer by ideological group, pooling the survey waves.
for (ids in list(d$ideology <= 3, d$ideology >= 5)) {
  print(100 * sum(u[ids] * v[ids]) / sum(v[ids]^2))
}
