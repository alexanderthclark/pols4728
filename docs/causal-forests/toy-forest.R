# Run in the directory containing toy-data.csv.
# The published teaching export uses grf 2.5.0, seed 4728 and one thread.
library(grf)

d <- read.csv("toy-data.csv")
X <- as.matrix(d[c("x1", "x2")])

# X1: voter ideology; X2: ideology of a canvasser assigned before treatment.
# W: randomized canvassing; Y: simulated intention-to-vote score.
# The known CATE falls from 2 to 1 to 0 as ideology moves left to right.
truth <- function(x1) 2 - as.numeric(x1 >= 1 / 3) - as.numeric(x1 >= 2 / 3)

# For this randomized teaching example, deliberately omit outcome adjustment.
# W.hat is the known assignment probability. With an intercept, subtracting
# this constant from W leaves the treatment-effect slope unchanged.
forest <- causal_forest(
  X, d$Y, d$W, Y.hat = 0, W.hat = 0.5,
  num.trees = 400, mtry = 2, min.node.size = 75,
  sample.fraction = 0.5, honesty = TRUE, honesty.fraction = 0.5,
  honesty.prune.leaves = TRUE, alpha = 0.05, imbalance.penalty = 0,
  stabilize.splits = TRUE, ci.group.size = 2,
  seed = 4728, num.threads = 1
)

# Examine a real tree, its honest estimation sample, and the target's leaf.
target <- matrix(c(0.72, 0.25), nrow = 1, dimnames = list(NULL, colnames(X)))
tree <- get_tree(forest, 1)
leaf <- get_leaf_node(tree, target)
neighbors <- tree$nodes[[leaf]]$samples
print(tree$nodes)
cat("Target's leaf contains", length(neighbors), "estimation observations.\n")

# Recover each of the first three trees' weights, indexed by training row.
tree_weights <- vapply(seq_len(3), function(b) {
  single <- get_tree(forest, b)
  leaf_id <- get_leaf_node(single, target)
  ids <- single$nodes[[leaf_id]]$samples
  weights <- numeric(nrow(X))
  weights[ids] <- 1 / length(ids)
  weights
}, numeric(nrow(X)))
stopifnot(max(abs(colSums(tree_weights) - 1)) < 1e-12)
three_tree_weights <- rowMeans(tree_weights)

# Each leaf's slope is exactly its treated-minus-control mean outcome.
leaf_effects <- lapply(tree$nodes, function(node) {
  ids <- node$samples
  if (length(ids) == 0) return(NULL)
  rows <- d[ids, ]
  treated_mean <- mean(rows$Y[rows$W == 1])
  control_mean <- mean(rows$Y[rows$W == 0])
  c(treated_mean = treated_mean, control_mean = control_mean,
    difference = treated_mean - control_mean)
})
print(leaf_effects)

# The complete forest averages OBSERVATION weights, then computes one weighted
# treated-minus-control difference. It does not average tree-specific CATEs.
weighted_difference <- function(weights) {
  treated <- d$W == 1
  treated_mean <- weighted.mean(d$Y[treated], weights[treated])
  control_mean <- weighted.mean(d$Y[!treated], weights[!treated])
  c(treated_mean = treated_mean, control_mean = control_mean,
    difference = treated_mean - control_mean)
}
alpha <- as.numeric(get_forest_weights(forest, target, num.threads = 1))
comparison <- weighted_difference(alpha)
local <- lm(Y ~ W, data = d, weights = alpha)
native <- as.numeric(predict(forest, target)$predictions)
reconstructed <- unname(comparison["difference"])
stopifnot(abs(sum(alpha) - 1) < 1e-10,
          abs(native - reconstructed) < 1e-8,
          abs(unname(coef(local)["W"]) - reconstructed) < 1e-8)
print(comparison)
print(c(native = native, reconstructed = reconstructed, truth = truth(target[1, 1])))

# Move the target along X1 while holding X2 fixed.
grid <- cbind(x1 = seq(0, 1, length.out = 41), x2 = 0.25)
predictions <- as.numeric(predict(forest, grid)$predictions)
plot(grid[, 1], predictions, type = "l", ylim = c(-0.1, 2.1),
     xlab = "Voter ideology", ylab = "CATE (score points)")
lines(grid[, 1], truth(grid[, 1]), type = "s", lty = 2)
legend("topright", c("Fitted forest", "Known CATE"), lty = c(1, 2), bty = "n")

# The second teaching example is analytic: it shows population split gains,
# not the behavior of a fitted finite-sample forest.
checkerboard <- function(x1, x2) as.numeric((x1 < 0.5) == (x2 < 0.5))
continuous <- function(x1, x2) 0.5 + 0.5 * (2 * x1 - 1) * (2 * x2 - 1)
# For independent uniform covariates, both functions average to 0.5 conditional
# on either covariate. Boundaries at 0.5 have probability zero.

# Optional extension, introduced after tree-to-forest averaging in the lesson.
# Outcome adjustment is useful even when treatment is randomized: m(X) need
# not be constant. The usual adjusted fit computes residuals BEFORE growing
# its trees; this is a new fit, not a postprocessing change to the first forest.
run_adjusted_example <- FALSE
if (run_adjusted_example) {
  outcome_forest <- regression_forest(
    X, d$Y, num.trees = 100, seed = 4728, num.threads = 1
  )
  # No newdata: these are out-of-bag predictions for the training observations.
  m_hat <- as.numeric(predict(outcome_forest)$predictions)
  adjusted_forest <- causal_forest(
    X, d$Y, d$W, Y.hat = m_hat, W.hat = 0.5,
    num.trees = 400, mtry = 2, min.node.size = 75,
    sample.fraction = 0.5, honesty = TRUE, honesty.fraction = 0.5,
    honesty.prune.leaves = TRUE, alpha = 0.05, imbalance.penalty = 0,
    stabilize.splits = TRUE, ci.group.size = 2,
    seed = 4728, num.threads = 1
  )
  adjusted_weights <- as.numeric(get_forest_weights(adjusted_forest, target))
  residual_y <- d$Y - m_hat
  residual_w <- d$W - 0.5
  adjusted_local <- lm(residual_y ~ residual_w, weights = adjusted_weights)
  adjusted_native <- as.numeric(predict(adjusted_forest, target)$predictions)
  stopifnot(abs(adjusted_native - unname(coef(adjusted_local)["residual_w"])) < 1e-8)
  print(c(unadjusted = native, adjusted = adjusted_native))
}
