loglik <- function(par, data, distance){
  Sigma <- exp(par[2])*exp(-distance/exp(par[1]))
  eig <- eigen(Sigma)$values
  sum(log(eig))/2 + data%*%solve(Sigma)%*%data/2
}


opt <- optim(par=rep(0,2), fn=loglik, data=data_x_test, distance=distance)
## parametric bootstrap
Sigma = exp(opt$par[2])*exp(-distance/exp(opt$par[1]))
boot_data = MASS::mvrnorm(n.boot, mu=rep(0, nn.test^2), Sigma=Sigma)
boot_MLE = apply(boot_data, 1, function(x) optim(par=rep(0,2), fn=loglik, data=x, distance=distance))
score = var(t(boot_MLE))
opt$par - 1.96*sqrt(score) < data_y_log & data_y_log < opt$par + 1.96*sqrt(score)
# score <- numDeriv::grad(function(x) loglik(par=x, data=data_x_test, distance=distance), x=opt$par)
# opt$par - 1.96*sqrt(score^2) < data_y_log & data_y_log < opt$par + 1.96*sqrt(score^2)
