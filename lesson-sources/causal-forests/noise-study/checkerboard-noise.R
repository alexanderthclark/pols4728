# Reproduce the native GRF 2.5.0 noise-column experiment in R.
# Run from this directory. Native exports use the same unmodified GRF core.
library(grf)

uniforms <- function(n, seed) {
  state <- as.double(seed)
  u <- numeric(n)
  for (i in seq_len(n)) {
    state <- (16807 * state) %% 2147483647
    u[i] <- state / 2147483647
  }
  u
}

make_data <- function(n, seed, noise_columns) {
  u <- matrix(uniforms(4L * n, seed), ncol = 4L, byrow = TRUE)
  x1 <- u[, 1L]
  x2 <- u[, 2L]
  W <- as.numeric(u[, 3L] < 0.5)
  tau <- as.numeric(pmax(x1, x2) < 0.5 | pmin(x1, x2) > 0.5)
  Y <- 4 + x1 + W * tau + u[, 4L] - 0.5
  Z <- matrix(uniforms(n * noise_columns, 100000 + seed), nrow = n)
  list(X = cbind(x1, x2, Z), Y = Y, W = W)
}

n <- 2400L
side <- 40L
centers <- (seq_len(side) - 0.5) / side
grid <- as.matrix(expand.grid(x1 = centers, x2 = centers))
truth <- as.numeric(pmax(grid[, 1L], grid[, 2L]) < 0.5 |
  pmin(grid[, 1L], grid[, 2L]) > 0.5)
seeds <- 4728L + 0:19
results <- list()
for (q in c(0L, 2L, 10L, 50L, 100L)) {
  for (seed in seeds) {
    d <- make_data(n, seed, q)
    query_noise <- matrix(uniforms(nrow(grid) * q, 200000 + seed),
      nrow = nrow(grid))
    queries <- cbind(grid, query_noise)
    p <- ncol(d$X)
    mtry <- min(ceiling(sqrt(p) + 20), p)
    forest <- causal_forest(
      d$X, d$Y, d$W, Y.hat = 0, W.hat = 0.5,
      num.trees = 400, mtry = mtry, min.node.size = 5,
      sample.fraction = 0.5, honesty = TRUE, honesty.fraction = 0.5,
      honesty.prune.leaves = TRUE, alpha = 0.05,
      imbalance.penalty = 0, stabilize.splits = TRUE, ci.group.size = 2,
      seed = seed, num.threads = 1
    )
    prediction <- drop(predict(forest, queries)$predictions)
    stopifnot(all(is.finite(prediction)))
    error <- prediction - truth
    results[[length(results) + 1L]] <- data.frame(
      noise_columns = q, total_predictors = p, mtry = mtry, seed = seed,
      rmse = sqrt(mean(error^2)), mae = mean(abs(error))
    )
    ix <- side %/% 8L + (0:3) * (side %/% 4L) + 1L
    checks <- as.vector(outer(ix, ix - 1L, function(x, y) x + side * y))
    alpha <- get_forest_weights(forest, queries[checks, , drop = FALSE])
    treated <- drop(alpha %*% (d$W * d$Y)) / drop(alpha %*% d$W)
    control <- drop(alpha %*% ((1 - d$W) * d$Y)) / drop(alpha %*% (1 - d$W))
    stopifnot(max(abs(treated - control - prediction[checks])) < 1e-10)
    if (seed == seeds[1L]) {
      write.csv(data.frame(queries, truth, prediction),
        sprintf("r-noise-%d-grid.csv", q), row.names = FALSE)
    }
    cat("noise columns:", q, "seed:", seed, "RMSE:", sqrt(mean(error^2)), "\n")
  }
}
results <- do.call(rbind, results)
write.csv(results, "r-noise-replicates.csv", row.names = FALSE)
print(aggregate(rmse ~ noise_columns + total_predictors + mtry, results, mean))
