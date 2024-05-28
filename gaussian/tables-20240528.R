library(xtable)
setwd("/Users/ehector/Library/CloudStorage/Dropbox/Projects/Distributed-NN/simulations/RData files/gaussian/")

load("gaussian_test30_train10_r1_v1_bigboot5000.RData")
out$RMSE <- sqrt(out$MSE)
out$ESE <- sqrt(out$theta_var)
out$ASE <- sqrt(out$theta_mean_var)
out$MLE_RMSE <- sqrt(out$MLE_MSE)
out$MLE_ESE <- sqrt(out$MLE_theta_var)
out$NNGP_RMSE <- sqrt(out$NNGP_MSE)
out$NNGP_ESE <- sqrt(out$NNGP_theta_var)
big_30 <- out
load("gaussian_test40_train10_r1_v1_bigboot5000.RData")
out$RMSE <- sqrt(out$MSE)
out$ESE <- sqrt(out$theta_var)
out$ASE <- sqrt(out$theta_mean_var)
out$MLE_RMSE <- sqrt(out$MLE_MSE)
out$MLE_ESE <- sqrt(out$MLE_theta_var)
out$NNGP_RMSE <- sqrt(out$NNGP_MSE)
out$NNGP_ESE <- sqrt(out$NNGP_theta_var)
big_40 <- out
load("gaussian_test50_train10_r1_v1_bigboot5000.RData")
out$RMSE <- sqrt(out$MSE)
out$ESE <- sqrt(out$theta_var)
out$ASE <- sqrt(out$theta_mean_var)
out$MLE_RMSE <- sqrt(out$MLE_MSE)
out$MLE_ESE <- sqrt(out$MLE_theta_var)
out$NNGP_RMSE <- sqrt(out$NNGP_MSE)
out$NNGP_ESE <- sqrt(out$NNGP_theta_var)
big_50 <- out
load("gaussian_test60_train10_r1_v1_bigboot5000.RData")
out$RMSE <- sqrt(out$MSE)
out$ESE <- sqrt(out$theta_var)
out$ASE <- sqrt(out$theta_mean_var)
out$MLE_RMSE <- sqrt(out$MLE_MSE)
out$MLE_ESE <- sqrt(out$MLE_theta_var)
out$NNGP_RMSE <- sqrt(out$NNGP_MSE)
out$NNGP_ESE <- sqrt(out$NNGP_theta_var)
big_60 <- out

load("gaussian_test30_train10_r1_v1_smallboot5000.RData")
out$RMSE <- sqrt(out$MSE)
out$ESE <- sqrt(out$theta_var)
out$ASE <- sqrt(out$theta_mean_var)
out$MLE_RMSE <- sqrt(out$MLE_MSE)
out$MLE_ESE <- sqrt(out$MLE_theta_var)
out$NNGP_RMSE <- sqrt(out$NNGP_MSE)
out$NNGP_ESE <- sqrt(out$NNGP_theta_var)
small_30 <- out
load("gaussian_test40_train10_r1_v1_smallboot5000.RData")
out$RMSE <- sqrt(out$MSE)
out$ESE <- sqrt(out$theta_var)
out$ASE <- sqrt(out$theta_mean_var)
out$MLE_RMSE <- sqrt(out$MLE_MSE)
out$MLE_ESE <- sqrt(out$MLE_theta_var)
out$NNGP_RMSE <- sqrt(out$NNGP_MSE)
out$NNGP_ESE <- sqrt(out$NNGP_theta_var)
small_40 <- out
load("gaussian_test50_train10_r1_v1_smallboot5000.RData")
out$RMSE <- sqrt(out$MSE)
out$ESE <- sqrt(out$theta_var)
out$ASE <- sqrt(out$theta_mean_var)
out$MLE_RMSE <- sqrt(out$MLE_MSE)
out$MLE_ESE <- sqrt(out$MLE_theta_var)
out$NNGP_RMSE <- sqrt(out$NNGP_MSE)
out$NNGP_ESE <- sqrt(out$NNGP_theta_var)
small_50 <- out
load("gaussian_test60_train10_r1_v1_smallboot5000.RData")
out$RMSE <- sqrt(out$MSE)
out$ESE <- sqrt(out$theta_var)
out$ASE <- sqrt(out$theta_mean_var)
out$MLE_RMSE <- sqrt(out$MLE_MSE)
out$MLE_ESE <- sqrt(out$MLE_theta_var)
out$NNGP_RMSE <- sqrt(out$NNGP_MSE)
out$NNGP_ESE <- sqrt(out$NNGP_theta_var)
small_60 <- out

Gauss_1 <- data.frame(
  estimator = c(rep("DistNN-small", 2*4), rep("DistNN-big", 2*4)),
  d = rep(c(rep(30^2,2), rep(40^2,2), rep(50^2,2) ,rep(60^2,2)), 2),
  RMSE = c(paste0(signif(small_30$RMSE,3)*100, " (", signif(small_30$MLE_RMSE,3)*100, ",", signif(small_30$NNGP_RMSE,3)*100, ")"), 
           paste0(signif(small_40$RMSE,3)*100, " (", signif(small_40$MLE_RMSE,3)*100, ",", signif(small_40$NNGP_RMSE,3)*100, ")"), 
           paste0(signif(small_50$RMSE,3)*100, " (", signif(small_50$MLE_RMSE,3)*100, ",", signif(small_50$NNGP_RMSE,3)*100, ")"), 
           paste0(signif(small_60$RMSE,3)*100, " (", signif(small_60$MLE_RMSE,3)*100, ",", signif(small_60$NNGP_RMSE,3)*100, ")"), 
           paste0(signif(big_30$RMSE,3)*100, " (", signif(big_30$MLE_RMSE,3)*100, ",", signif(big_30$NNGP_RMSE,3)*100, ")"), 
           paste0(signif(big_40$RMSE,3)*100, " (", signif(big_40$MLE_RMSE,3)*100, ",", signif(big_40$NNGP_RMSE,3)*100, ")"), 
           paste0(signif(big_50$RMSE,3)*100, " (", signif(big_50$MLE_RMSE,3)*100, ",", signif(big_50$NNGP_RMSE,3)*100, ")"), 
           paste0(signif(big_60$RMSE,3)*100, " (", signif(big_60$MLE_RMSE,3)*100, ",", signif(big_60$NNGP_RMSE,3)*100, ")")),
  ESE = c(paste0(signif(small_30$ESE,3)*100, " (", signif(small_30$MLE_ESE,3)*100, ",", signif(small_30$NNGP_ESE,3)*100, ")"), 
          paste0(signif(small_40$ESE,3)*100, " (", signif(small_40$MLE_ESE,3)*100, ",", signif(small_40$NNGP_ESE,3)*100, ")"), 
          paste0(signif(small_50$ESE,3)*100, " (", signif(small_50$MLE_ESE,3)*100, ",", signif(small_50$NNGP_ESE,3)*100, ")"), 
          paste0(signif(small_60$ESE,3)*100, " (", signif(small_60$MLE_ESE,3)*100, ",", signif(small_60$NNGP_ESE,3)*100, ")"), 
          paste0(signif(big_30$ESE,3)*100, " (", signif(big_30$MLE_ESE,3)*100, ",", signif(big_30$NNGP_ESE,3)*100, ")"), 
          paste0(signif(big_40$ESE,3)*100, " (", signif(big_40$MLE_ESE,3)*100, ",", signif(big_40$NNGP_ESE,3)*100, ")"), 
          paste0(signif(big_50$ESE,3)*100, " (", signif(big_50$MLE_ESE,3)*100, ",", signif(big_50$NNGP_ESE,3)*100, ")"), 
          paste0(signif(big_60$ESE,3)*100, " (", signif(big_60$MLE_ESE,3)*100, ",", signif(big_60$NNGP_ESE,3)*100, ")")),
  ASE = signif(c(small_30$ASE, small_40$ASE, small_50$ASE, small_60$ASE, big_30$ASE, big_40$ASE, big_50$ASE, big_60$ASE),3)*100,
  CP = signif(c(small_30$theta_cov_prob, small_40$theta_cov_prob, small_50$theta_cov_prob, small_60$theta_cov_prob, big_30$theta_cov_prob, big_40$theta_cov_prob, big_50$theta_cov_prob, big_60$theta_cov_prob),3)*100
)

print(xtable(Gauss_1), include.rownames=FALSE)

Gauss_1_times <- data.frame(
  estimator = c(rep("DistNN-small",4), rep("DistNN-big",4), rep("MLE",4), rep("NNGP",4)),
  d = rep(c(30^2,40^2,40^2,50^2,60^2),4),
  time = c(small_30$mean_time[3], small_40$mean_time[3], small_50$mean_time[3], small_60$mean_time[3],
           big_30$mean_time[3], big_40$mean_time[3], big_50$mean_time[3], big_60$mean_time[3],
           small_30$MLE_mean_time[3], small_40$MLE_mean_time[3], small_50$MLE_mean_time[3], small_60$MLE_mean_time[3],
           small_30$NNGP_mean_time[3], small_40$NNGP_mean_time[3], small_50$NNGP_mean_time[3], small_60$NNGP_mean_time[3])
)
