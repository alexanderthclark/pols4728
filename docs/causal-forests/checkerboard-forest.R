# Checkerboard CATE: fit GRF without supplying a first split or an interaction.
# Published simulation: grf 2.5.0 native core, 20 independent data/forest seeds.
# This R script reproduces the design and exports per-replication metrics plus
# the preselected first replication's prediction grids. Run beside this file.
library(grf)

# This generator matches checkerboard-fit.cpp, including the order of draws.
# All integer products stay below 2^53, so R double arithmetic is exact here.
make_data <- function(n, seed) {
  state <- as.double(seed)
  u <- numeric(4L * n)
  for (i in seq_along(u)) {
    state <- (16807 * state) %% 2147483647
    u[i] <- state / 2147483647
  }
  u <- matrix(u, ncol = 4L, byrow = TRUE)
  x1 <- u[, 1L]
  x2 <- u[, 2L]
  W <- as.numeric(u[, 3L] < 0.5)
  tau <- as.numeric(pmax(x1, x2) < 0.5 | pmin(x1, x2) > 0.5)
  Y <- 4 + x1 + W * tau + u[, 4L] - 0.5
  list(X = cbind(x1 = x1, x2 = x2), W = W, Y = Y)
}

side <- 40L
centers <- (seq_len(side) - 0.5) / side
# x1 changes fastest, matching native ix + side * iy order.
grid <- as.matrix(expand.grid(x1 = centers, x2 = centers))
truth <- as.numeric(pmax(grid[, 1L], grid[, 2L]) < 0.5 |
  pmin(grid[, 1L], grid[, 2L]) > 0.5)
quadrant <- 1L + as.integer(grid[, 1L] >= 0.5) +
  2L * as.integer(grid[, 2L] >= 0.5)
seeds <- 4728L + 0:19
results <- list()

for (n in c(2400L, 10000L)) {
  for (min_node_size in c(75L, 5L)) {
    for (seed in seeds) {
      d <- make_data(n, seed)
      forest <- causal_forest(
        d$X, d$Y, d$W, Y.hat = 0, W.hat = 0.5,
        num.trees = 400, mtry = 2, min.node.size = min_node_size,
        sample.fraction = 0.5, honesty = TRUE, honesty.fraction = 0.5,
        honesty.prune.leaves = TRUE, alpha = 0.05,
        imbalance.penalty = 0, stabilize.splits = TRUE, ci.group.size = 2,
        seed = seed, num.threads = 1
      )
      prediction <- drop(predict(forest, grid)$predictions)
      stopifnot(all(is.finite(prediction)))
      error <- prediction - truth
      quad <- vapply(1:4, function(q) mean(prediction[quadrant == q]), numeric(1))
      results[[length(results) + 1L]] <- data.frame(
        n = n, min_node_size = min_node_size, seed = seed,
        rmse = sqrt(mean(error^2)), mae = mean(abs(error)),
        low_low = quad[1L], high_low = quad[2L],
        low_high = quad[3L], high_high = quad[4L]
      )
      if (seed == seeds[1L]) {
        write.csv(data.frame(grid, truth, prediction),
          sprintf("checkerboard-grid-n%d-leaf%d.csv", n, min_node_size),
          row.names = FALSE)
        # Validate the observation-weight interpretation at 16 grid points.
        ix <- side %/% 8L + (0:3) * (side %/% 4L) + 1L
        checks <- as.vector(outer(ix, ix - 1L, function(x, y) x + side * y))
        alpha <- get_forest_weights(forest, grid[checks, , drop = FALSE])
        treated_mean <- drop(alpha %*% (d$W * d$Y)) / drop(alpha %*% d$W)
        control_mean <- drop(alpha %*% ((1 - d$W) * d$Y)) /
          drop(alpha %*% (1 - d$W))
        stopifnot(max(abs(treated_mean - control_mean - prediction[checks])) < 1e-10)
      }
      cat("n =", n, "min.node.size =", min_node_size, "seed =", seed,
          "RMSE =", sqrt(mean(error^2)), "\n")
    }
  }
}

results <- do.call(rbind, results)
write.csv(results, "checkerboard-replicates.csv", row.names = FALSE)
print(aggregate(rmse ~ n + min_node_size, results, mean))
cat("Constant CATE = 0.5 baseline grid RMSE:", sqrt(mean((truth - 0.5)^2)), "\n")

# The 20 datasets are independent across seeds; configurations share the same
# seed and data, and n=2400 is a prefix of n=10000 for the matching seed.
# RMSE is evaluated against known CATE on an equally weighted midpoint grid,
# not against noisy individual outcomes and not on the training observations.
# min.node.size is a splitting constraint. With stabilize.splits=TRUE, GRF's
# causal split rule requires that many observations in each treatment arm of
# each splitting child. Honest estimation leaves may have different counts.
