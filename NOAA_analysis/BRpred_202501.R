args <- commandArgs(TRUE)
for (arg in args) {
  eval(parse(text = arg))
  # print(arg)
}
rm(arg, args)

library(SpatialExtremes)
library(reticulate)
library(dplyr)
library(keras)

orig2log = function(data, param){
  if(param =="nu"){
    out = log(data/(2 - data))
  }
  if(param =="range"){
    out = log(data)
  }
  return(out)
}
log2orig = function(data, param){
  if(param =="nu"){
    out = 2*exp(data)/(1+ exp(data))
  }
  if(param =="range"){
    out = exp(data)
  }
  return(out)
}

source("simu_Dombry_et_al.R")


simulation = id
print(simulation)
set.seed(simulation)

nn.train = 20 # grid size of small block

fitted_CNN <- load_model_hdf5(paste0(cnn_dir, "trained_CNN_ntrain", nn.train,"_bigrange.hdf5"))

# set variables 
nn.test = dim(Tmax_frechet)[1] # test data grid size
n.size.test = nn.test # test data grid length

n.blocks = (nn.test/nn.train)^2  # number of blocks

n.boot = 5000 # number of bootsrapping samples

boot.size.train = T # - change to F to bootstrap on nn.test size

range.log =  orig2log(param = "range", data=17)
smooth.log = orig2log(param="nu", data=c(0.01, 1.99))

width = 2
min = c(range.log-width, smooth.log[1])
max = c(range.log+width, smooth.log[2])

range_test = 17
smooth_test = 1

##-----------------------------------------------
# simulate testing data on nn.test (big window)
##-----------------------------------------------
x.test <- y.test <- seq(1, n.size.test, length = nn.test)

coord_test <- as.matrix(expand.grid(x.test, y.test))
locs_test = array_reshape(t(coord_test), c(2, nn.test, nn.test))

##-----------------------------------------------
# Creating blocks of size nn.train from test data (blocks)
##-----------------------------------------------
data_x_test_mat <- Tmax_frechet[,,simulation]

data_x_test_mat_small = array(NA, dim=c(n.blocks, nn.train, nn.train))
locs_test_mat_small = array(NA, dim=c((nn.test/nn.train)^2, nn.train^2, 2))

id = 0
for(i in 1:(nn.test/nn.train)){
  for(j in 1:(nn.test/nn.train)){
    
    id = id + 1
    xc = (nn.train*(i-1)+1):(nn.train*i)
    yc = (nn.train*(j-1)+1):(nn.train*j)
    
    data_x_test_mat_small[id,,] = data_x_test_mat[xc,yc]
    locs_test_mat_small[id,,] = t(array_reshape(locs_test[,xc,yc], c(2,nn.train^2)))
  }
}
print(locs_test_mat_small)
coord_train = locs_test_mat_small[1,,]

##-----------------------------------------------
# Obtain prediction
##-----------------------------------------------
data_x_pred = data_x_test_mat_small
print(head(data_x_pred))

time_before <- proc.time()

if(boot.size.train) coord = coord_train
if(!boot.size.train) coord = coord_test

# Creating bootstraping samples
y.pred.block = matrix(NA, n.blocks, 2)
time_before <- proc.time() - time_before

time_blocks_1 <- list()
## Create initial estimates
for(bl in 1:n.blocks){
  time_bl <- proc.time()
  x_test <- array_reshape(log(data_x_pred[bl,,]), c(1, nn.train, nn.train, 1))
  y.pred.block[bl,] = fitted_CNN %>% predict(x_test)
  y.pred.block[bl,] = y.pred.block[bl,]*(max-min) + min
  time_blocks_1[[bl]] <- proc.time() - time_bl
}
time_blocks_1_best <- time_blocks_1[[which.max(sapply(time_blocks_1, function(x) x[3]))]]

time_mean <- proc.time()

y_pred_orig = cbind(log2orig(data = y.pred.block[,1], param = "range"),
                    log2orig(data = y.pred.block[,2], param = "nu"))
parms_mean <- colMeans(y_pred_orig)

#print(y.pred.block)

if(parms_mean[1] < 0){parms_mean[1] = 0.01}
if(parms_mean[2] < 0){parms_mean[2] = 0.01}
if(parms_mean[2] > 2){parms_mean[2] = 1.99}

ran = parms_mean[1]
nu = parms_mean[2]
vario <- function(x) ((1/ran)*(sqrt(sum(x^2))))^nu

time_mean <- proc.time() - time_mean

time_blocks_2 <- list()

y.pred.boot.block = array(NA, c(n.blocks, n.boot, 2))
for(bl in 1:n.blocks){
  time_bl <- proc.time()
  boot.data.sim <- simu_specfcts(model="brownresnick",
                                 no.simu=n.boot,
                                 coord=coord_train,
                                 vario=vario)$res
  
  # Predicting bootstrap samples
  print(bl)
  x_test_boot <- array_reshape(log(boot.data.sim), c(n.boot, nn.train, nn.train, 1))
  
  y.pred.boot.block[bl,,] = fitted_CNN %>% predict(x_test_boot)
  y.pred.boot.block[bl,,] = t(apply(y.pred.boot.block[bl,,], 1, function(x) x*(max-min) + min))
  time_blocks_2[[bl]] <- proc.time() - time_bl
}
time_blocks_2_best <- time_blocks_2[[which.max(sapply(time_blocks_2, function(x) x[3]))]]


time_after <- proc.time()
y_pred_cnn_bootblock = list(y.pred.block = y.pred.block,
                            y.pred.boot.block = y.pred.boot.block)

theta_all_list <- lapply(1:n.blocks, function(k) y_pred_cnn_bootblock$y.pred.boot.block[k,,])
theta_all <- do.call(cbind, theta_all_list)

W_b_inv <- var(theta_all)
W_all <- solve(W_b_inv)

q <- ncol(y_pred_cnn_bootblock$y.pred.block)
S <- do.call(rbind, lapply(1:n.blocks, function(k) diag(q)))
main <- matrix(0, q, 1)
scale <- t(S)%*%W_all%*%S
for(k in 1:n.blocks){
  for(k_p in 1:n.blocks){
    main <- main + W_all[((k-1)*q+1): (k*q), ((k_p-1)*q+1): (k_p*q)] %*% y_pred_cnn_bootblock$y.pred.block[k_p,]
  }
}

theta_m <- drop( solve(scale)%*%main ) # combined estimator
varcov_m <- solve(scale)
# V <- c(t(exp(y.pred.block))) %o% c(t(exp(y.pred.block)))
# varcov_m_alt <- solve(scale) %*% t(S) %*% W_all %*% V %*% W_all %*% S %*% solve(scale)

time_after <- proc.time() - time_after
time <- time_before + time_blocks_1_best + time_mean + time_blocks_2_best + time_after

print(simulation)


save.image(paste0(results_dir,"DNN_s",simulation,"_", nn.test, "_", boot.size.train, ".RData"))

print("the end")
print(simulation)