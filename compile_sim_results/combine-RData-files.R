ALL <- paste0("DNN_set_s",seq(1,500,1),"_40_TRUE.RData")
missing <- c()
for(a in 1:500){
  if(!(ALL[a] %in% Sys.glob("DNN_set_s*"))){
    missing <- c(missing,a)
  }
}

sim_vec <- setdiff(1:500, missing)
out <- list()
out$coefficients <- out$vcov <- out$MLE <- out$NNGP <- out$time <- out$MLE_time <- out$NNGP_time <- list()
# out$vcov_alt <- list()
for(sim in sim_vec ){
  load(paste0("DNN_set_s",sim,"_40_TRUE.RData"))
  out$coefficients[[sim]] <- theta_m
  out$vcov[[sim]] <- varcov_m
  # out$vcov_alt[[sim]] <- varcov_m_alt
  out$MLE[[sim]] <- opt$par
  out$NNGP[[sim]] <- opt_NNGP$par
  out$time[[sim]] <- time
  out$MLE_time[[sim]] <- time_MLE
  out$NNGP_time[[sim]] <- time_NNGP
}
rm(theta_m, varcov_m)
# rm(varcov_m_alt)

theta <- log(data_y)
z_half_alpha <- qnorm(1-0.05/2) 
P <- length(theta)

out$MSE <- rowMeans(sapply(out$coefficients[sim_vec], function(x) (x-theta)^2))
out$MLE_MSE <- rowMeans(sapply(out$MLE[sim_vec], function(x) (x-theta)^2))
out$NNGP_MSE <- rowMeans(sapply(out$NNGP[sim_vec], function(x) (x-theta)^2))
out$mean_bias <- rowMeans(sapply(out$coefficients[sim_vec], function(x) (x-theta)))
out$MLE_mean_bias <- rowMeans(sapply(out$MLE[sim_vec], function(x) (x-theta)))
out$NNGP_mean_bias <- rowMeans(sapply(out$NNGP[sim_vec], function(x) (x-theta)))

out$theta_mean_var <- sapply(1:P, function(p) mean(sapply(out$vcov[sim_vec], function(x) x[p,p])) )
out$theta_var <- sapply(1:P, function(p) var(sapply(out$coefficients[sim_vec], function(x) x[p])) )
out$MLE_theta_var <- sapply(1:P, function(p) var(sapply(out$MLE[sim_vec], function(x) x[p])) )
out$NNGP_theta_var <- sapply(1:P, function(p) var(sapply(out$NNGP[sim_vec], function(x) x[p])) )
out$theta_cov_prob <- sapply(1:P, function(p) mean(mapply(function(x,y) x[p]-1.96*sqrt(y[p,p]) < theta[p] & 
                                       theta[p] < x[p]+1.96*sqrt(y[p,p]), out$coefficients[sim_vec], out$vcov[sim_vec])) )
out$theta_cov_length <- sapply(1:P, function(p) mean(mapply(function(x,y) x[p]+1.96*sqrt(y[p,p])-(x[p]-1.96*sqrt(y[p,p])), 
                                       out$coefficients[sim_vec], out$vcov[sim_vec])) )
out$under_theta <- sapply(1:P, function(p) mean(sapply(out$coefficients[sim_vec], function(x) x[p] - theta[p] < 0)) )
out$MLE_under_theta <- sapply(1:P, function(p) mean(sapply(out$MLE[sim_vec], function(x) x[p] - theta[p] < 0)) )
out$NNGP_under_theta <- sapply(1:P, function(p) mean(sapply(out$NNGP[sim_vec], function(x) x[p] - theta[p] < 0)) )
out$type_1_error <- sapply(1:P, function(p) mean(mapply(function(x,y) abs((x[p]-theta[p])/sqrt(y[p,p])) > z_half_alpha, 
                                   out$coefficients[sim_vec], out$vcov[sim_vec])) )

# out$theta_mean_var_alt <- sapply(1:P, function(p) mean(sapply(out$vcov_alt[sim_vec], function(x) x[p,p])) )
# out$theta_cov_prob_alt <- sapply(1:P, function(p) mean(mapply(function(x,y) x[p]-1.96*sqrt(y[p,p]) < theta[p] & 
#                                                             theta[p] < x[p]+1.96*sqrt(y[p,p]), out$coefficients[sim_vec], out$vcov_alt[sim_vec])) )
# out$theta_cov_length_alt <- sapply(1:P, function(p) mean(mapply(function(x,y) x[p]+1.96*sqrt(y[p,p])-(x[p]-1.96*sqrt(y[p,p])), 
#                                                             out$coefficients[sim_vec], out$vcov_alt[sim_vec])) )
out$mean_time <- colMeans(do.call(rbind, out$time))
out$sd_time <- apply(do.call(rbind, out$time), 2, sd)
out$MLE_mean_time <- colMeans(do.call(rbind, out$MLE_time))
out$MLE_sd_time <- apply(do.call(rbind, out$MLE_time), 2, sd)
out$NNGP_mean_time <- colMeans(do.call(rbind, out$NNGP_time))
out$NNGP_sd_time <- apply(do.call(rbind, out$NNGP_time), 2, sd)

save.image("DNN_gaussian.RData")
