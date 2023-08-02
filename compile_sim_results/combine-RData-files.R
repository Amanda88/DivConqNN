sim_vec <- 1:500
out <- list()
out$coefficients <- list()
out$coefficients_all <- list()
out$vcov <- list()
out$vcov_all <- list()
out$boot_samples <- list()
out$time <- list()
for(sim in sim_vec ){
  load(paste0("DNN_brownresnick_s",sim,".RData"))
  out$coefficients[[sim]] <- theta_m
  out$coefficients_all[[sim]] <- theta_all
  out$vcov[[sim]] <- varcov_m
  out$vcov_all[[sim]] <- var(theta_all)
  out$boot_samples[[sim]] <- y_pred_cnn_bootblock
  # out$time[[sim]] <- time
}
rm(theta_m, varcov_m)

theta <- data_y_log
z_half_alpha <- qnorm(1-0.05/2) 
P <- length(theta)

out$MSE <- rowMeans(sapply(out$coefficients[sim_vec], function(x) (x-theta)^2))
out$mean_bias <- rowMeans(sapply(out$coefficients[sim_vec], function(x) (x-theta)))
out$theta_mean_var <- rep(0, P)
out$theta_var <- rep(0, P)
out$theta_cov_prob <- rep(0, P)
out$theta_cov_length <- rep(0, P)
out$under_theta <- rep(0, P)
out$type_1_error <- rep(0,P)
for(p in 1:P){
  out$theta_mean_var[p] <- mean(sapply(out$vcov[sim_vec], function(x) x[p,p]))
  out$theta_var[p] <- var(sapply(out$coefficients[sim_vec], function(x) x[p]))
  out$theta_cov_prob[p] <- mean(mapply(function(x,y) x[p]-1.96*sqrt(y[p,p]) < theta[p] & 
                                                     theta[p] < x[p]+1.96*sqrt(y[p,p]), out$coefficients[sim_vec], out$vcov[sim_vec]))
  out$theta_cov_length[p] <- mean(mapply(function(x,y) x[p]+1.96*sqrt(y[p,p])-(x[p]-1.96*sqrt(y[p,p])), 
                                                     out$coefficients[sim_vec], out$vcov[sim_vec]))
  out$under_theta[p] <- mean(sapply(out$coefficients[sim_vec], function(x) x[p] - theta[p] < 0))
  out$type_1_error[p] <- mean(mapply(function(x,y) abs((x[p]-theta[p])/sqrt(y[p,p])) > z_half_alpha, 
                                                 out$coefficients[sim_vec], out$vcov[sim_vec]))
}
# out$mean_time <- colMeans(do.call(rbind, out$time))

save.image("DNN_brownresnick.RData")
