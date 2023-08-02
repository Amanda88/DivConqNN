##############################################################################
## Generic functions
##############################################################################

posdef.matrix <- function(n, ev = runif(n, 0, 10), seed=500){
  ## Function written by Ravi Varadhan: https://stat.ethz.ch/pipermail/r-help/2008-February/153708
  ## Generating a random positive-definite matrix with user-specified positive eigenvalues
  ## If eigenvalues are not specified, they are generated from a uniform distribution
  set.seed(seed)
  Z <- matrix(ncol=n, rnorm(n^2))
  decomp <- qr(Z)
  Q <- qr.Q(decomp) 
  R <- qr.R(decomp)
  d <- diag(R)
  ph <- d / abs(d)
  O <- Q %*% diag(ph)
  Z <- t(O) %*% diag(ev) %*% O
  return(Z)
}

##############################################################################
## First test: generating samples
##############################################################################

nsims <- 500
N <- 10000
K <- 3 ## number of blocks
theta_means <- c(-0.46, -0.88,  0.41, -0.92,  0.30) ## assumed mean of the estimator of theta
p <- length(theta_means)
sd <- 1; r <- 0.5
theta_cov <- sd^2 * r^abs(outer(1:p, 1:p , "-")) ## assumed covariance of the estimator of theta
Sigma <- posdef.matrix(n=K, ev=rep(1,K)) ## assumed covariance between estimators from different blocks
theta_Sigma <- kronecker(Sigma, theta_cov)
# theta_cov_half <- t(chol(theta_sigma))

theta_m <- matrix(0, nsims, p)
varcov_m <- list()
for(s in 1:nsims){
  ## Generate samples of size N from the distribution of the K estimators of theta
  set.seed(s)
  estimators <- sapply(1:K, function(x) MASS::mvrnorm(1, theta_means, theta_cov))
  thetas <- MASS::mvrnorm(N, rep(rowMeans(estimators),K), theta_Sigma)
  # psi <- t(apply(thetas, 1, function(x) (x/N - c(estimators)) ))
  
  ## Calculate sensitivity and variability
  # W_b_inv <- var(psi)*N
  W_b_inv <- var(thetas)
  W_all <- solve(W_b_inv)
  
  S <- do.call(rbind, lapply(1:K, function(k) diag(p)))
  # S <- t(Reduce("+", lapply(1:N, function(i) do.call(cbind, lapply(1:K, function(k) diag(thetas[i,((k-1)*p+1):(k*p)]/N - 1))) )))
  main <- matrix(0, p, 1)
  scale <- t(S)%*%W_all%*%S
  for(k in 1:K){
    for(k_p in 1:K){
      main <- main + W_all[((k-1)*p+1): (k*p), ((k_p-1)*p+1):(k_p*p)] %*% estimators[,k_p]
    }
  }
  theta_m[s,] <- drop( solve(scale)%*%main ) # combined estimator
  varcov_m[[s]] <- solve(scale) ## combined estimator's variance
}

mean(apply(theta_m, 1, function(x) sum((x-theta_means)^2)))
cbind(colMeans(theta_m), theta_means)
cbind(diag(var(theta_m)), rowMeans(sapply(varcov_m, diag)))
diag(rowMeans(sapply(varcov_m, diag)) / var(theta_m))
rowMeans(sapply(1:nsims, function(s) theta_m[s,] - 1.96*sqrt(diag(varcov_m[[s]])) < theta_means & theta_means < theta_m[s,] + 1.96*sqrt(diag(varcov_m[[s]]))))




par(mfrow=c(2,4))
for(q in c(1,3,5,7,2,4,6,8)){
  hist(theta_all[,q])
  abline(v=data_y_log[ifelse(q%%2==1,1,2)], col="blue")
}


