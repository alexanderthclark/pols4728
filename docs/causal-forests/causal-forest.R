# Place precincts.csv in the working directory. The figures used grf 2.5.0.
# Run install.packages("grf") once if needed.
library(grf)
d <- read.csv("precincts.csv")
X <- as.matrix(d[c("prior", "movers")])
forest <- causal_forest(
  X, d$Y, d$W, W.hat = 0.5,
  num.trees = 400, min.node.size = 8,
  seed = 4728, num.threads = 1
)

# predict() takes new precincts in the training column order.
grid <- cbind(prior = 55, movers = 10:70)
cate <- drop(predict(forest, grid)$predictions)
truth <- 1.2 + 7.6 * plogis((grid[, "movers"] - 43) / 6)
plot(grid[, "movers"], cate, type = "l", col = "#234e70",
     xlab = "Recent movers (%)", ylab = "Turnout effect (pp)")
lines(grid[, "movers"], truth, col = "#a54f32", lty = 2)
legend("topleft", c("Forest estimate", "Simulation truth"),
       col = c("#234e70", "#a54f32"), lty = c(1, 2), bty = "n")

# One forest-weighted regression at a new precinct.
x <- cbind(prior = 55, movers = 40)
alpha <- as.numeric(as.matrix(get_forest_weights(forest, x)))
u <- d$Y - drop(forest$Y.hat)
v <- d$W - 0.5
local_fit <- lm(u ~ v, weights = alpha)
print(c(weighted_slope = unname(coef(local_fit)["v"]),
        forest_prediction = as.numeric(predict(forest, x)$predictions)))
stopifnot(abs(sum(alpha) - 1) < 1e-8,
          abs(coef(local_fit)["v"] - predict(forest, x)$predictions[1]) < 1e-8)

# The R-loss for a constant candidate effect within one subgroup.
low <- d$movers <= 30
r_loss <- function(t) mean((u[low] - v[low] * t)^2)
print(optimize(r_loss, interval = c(-2, 12)))

# The CSV contains one synthetic trial. Past turnout was uniform on [30,80],
# mover share was independently uniform on [5,75], and W was Bernoulli(0.5).
# Y = 24 + 0.62*prior - 0.03*movers + W*tau(movers) + noise,
# tau(movers) = 1.2 + 7.6*plogis((movers - 43)/6), noise ~ Normal(0, 1.8^2).
