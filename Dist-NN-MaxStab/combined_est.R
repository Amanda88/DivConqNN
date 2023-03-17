
ruta = "/Users/alenzi/Library/Mobile Documents/com~apple~CloudDocs/DivConqNN/"
ruta_save = "/Users/alenzi/Library/Mobile Documents/com~apple~CloudDocs/DivConqNN/data/"


source(paste0(ruta, "Dombry/simu_Dombry_et_al.R"))
source(paste0(ruta, "auxiliary_functions.R"))

# set variables 
#n.rep.test = 2
nn.test = 15 
n.size.test = nn.test#nn.test#1#nn.test - 1
nb = 1000
n_train = 2000#500#2000
nn.train = 5
q=2 # number of params
K = 9 # number of blocks

x.test <- y.test <- seq(1, n.size.test, length = nn.test)
coord_tmp <- expand.grid(x.test, y.test) 
coord_test = cbind(coord_tmp$Var1, coord_tmp$Var2) 

range_test = 10
smooth_test = 1

range.transf = orig2log(param = "range", data = range_test)  # 2.302585
nu.transf = orig2log(param = "nu", data = smooth_test) # 0

load(paste0(ruta_save, "pred_cnn_bootblock_ntrain=",n_train,"_nboot=",nb,
            "_sizetest=",nn.test,"_sizetrain=",nn.train,
            "_range=",range_test,"_smooth=",smooth_test,".Rdata"))

# Step 1 center by block
theta_all = t(apply(y_pred_cnn_bootblock$y.pred.boot.block, 2, c))
str(theta_all)

y_pred_cnn_block_all = c(y_pred_cnn_bootblock$y.pred.block)

theta_all_center = t(t(theta_all) - y_pred_cnn_block_all)

W_b_inv = t(theta_all_center)%*%theta_all_center
  
head(W_b_inv)
# Compute W using forumal after theorem

# W_b = array(NA, c(nb, q*K, q*K))
# for(b in 1:nb){
#   for(k1 in 1:(q*K)){
#     for(k2 in 1:(q*K)){
#       W_b[b,k1,k2] = theta_all_center[b,k1]*theta_all_center[b,k2]
#     }
#   }
# }
#W_all = apply(W_b, c(2, 3), mean)

W_all = solve(W_b_inv)

# # compute formula (3)
# W_q = matrix(c(sum(W_all[1:K, 1:K]), sum(W_all[(K+1):(2*K), 1:K]),
#                sum(W_all[1:K, (K+1):(2*K)]), sum(W_all[(K+1):(2*K), (K+1):(2*K)])),2,2)
# test = solve(W_q) %*% W_q 

main=0
scale=0

for(k in 1:K){
  for(k_p in 1:K){
    scale = scale + W_all[((k-1)*q+1):(k*q), ((k_p-1)*q+1):(k_p*q)]
    main <- main + W_all[((k-1)*q+1): (k*q), ((k_p-1)*q+1): (k_p*q)] %*% y_pred_cnn_bootblock$y.pred.block[k_p,]
  }
}

theta_m = solve(scale)%*%main

cbind(theta_m, c(range.transf, nu.transf))

#sample = rmvnorm(nb, mean=c(0,0), sigma = solve(scale))

#ci_range = quantile(sample[,1], c(0.025, 0.975))
#ci_nu = quantile(sample[,2], c(0.025, 0.975))

#sqrt(nb)*(theta_m[1] - range.transf)


# need to repeat the procedure several times to be able to compute the proportion of times for which the (known) parameters
# are contained in the CI.


estimate_coverage <- function(theta_hat,
                              var_hat,
                              theta_true,
                              N,
                              alpha) {
  
  z <- qnorm(c(1 - alpha / 2, alpha / 2))
  ci_range <- theta_hat[1] - z * sqrt(var_hat[1,1])
  ci_smooth <- theta_hat[2] - z * sqrt(var_hat[2,2])
  
  cover <- rep(0, 2)
  for (loop in seq_len(N)) {
    
    
    cover[1] <- cover[1] + ((ci_range[1] <= theta_sample[1]) && (theta_sample[1] <= ci_range[2]))
    cover[2] <- cover[2] + ((ci_smooth[1] <= theta_sample[2]) && (theta_sample[2] <= ci_smooth[2]))
  }
  cover / N
}

# estimate_coverage(theta_hat = theta_m, 
#                   var_hat = scale, 
#                   theta_true = c(range_test, smooth_test))
# 
# theta_true = c(range_test, smooth_test)




