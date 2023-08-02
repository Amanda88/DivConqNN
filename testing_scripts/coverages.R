matrix(sapply(1:8, function(q) {
  if(q%%2==0) p=2 else p=1
  mean(sapply(out$coefficients_all[sim_vec], function(theta_all) {
    mean(theta_all[,q]) - 1.96*sd(theta_all[,q]) < data_y_log[p] & data_y_log[p] < mean(theta_all[,q]) + 1.96*sd(theta_all[,q])
    }))
  }), nrow=2)

apply(theta_all, 2, sd)

lapply(1:K, function(k) cbind(y_pred_cnn_bootblock$y.pred.block[k,] - 1.96 * sqrt(diag(var(theta_all_list[[k]]))),
                              y_pred_cnn_bootblock$y.pred.block[k,] + 1.96 * sqrt(diag(var(theta_all_list[[k]])))) )
