## This code tests whether bootstrap draws from dependent replicates are dependent

K <- 10
p <- 1
B <- 1000
S <- 100

Sigma <- matrix(ncol=K, rnorm(K^2))
decomp <- qr(Sigma)
Q <- qr.Q(decomp) 
R <- qr.R(decomp)
d <- diag(R)
ph <- d / abs(d)
O <- Q %*% diag(ph)
Sigma <- t(O) %*% diag(runif(K, 0, 10)) %*% O

thetas <- MASS::mvrnorm(p, rep(0,K), Sigma, tol=1e-6)
thetas <- thetas/(max(thetas)-min(thetas))

# images <- MASS::mvrnorm(B, rep(0,S), diag(S))
images <- lapply(thetas, function(t) MASS::mvrnorm(B, rep(0,10), 4 * t^abs(outer(1:10, 1:10 , "-"))) )
var_im <- var(do.call(cbind, images))
cor(images[[1]], images[[2]])
