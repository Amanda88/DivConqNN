loglik <- function(par, data, distance){
  Sigma <- exp(par[2])*exp(-distance/exp(par[1]))
  eig <- eigen(Sigma)$values
  sum(log(eig))/2 + data%*%solve(Sigma)%*%data/2
}


opt <- optim(par=rep(0,2), fn=loglik, data=data_x_test, distance=distance)
