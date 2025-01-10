args <- commandArgs(TRUE)
for (arg in args) {
  eval(parse(text = arg))
  # print(arg)
}
rm(arg, args)

library(whisker)
library(SpatialExtremes)
library(reticulate)
library(dplyr)
library(keras)

source("simu_Dombry_et_al.R")
source("auxiliary_functions_BR-202501.R")

simulation = id
print(simulation)
set.seed(simulation)

setting <- 3

nn.train = 10 # grid size of small block
rv_s <- as.matrix(expand.grid(c(0.5,1,1.5), c(0.5,1,1.5)))
range_test = rv_s[setting,1] # true range -- small range==no spatial dependence
smooth_test = rv_s[setting,2] # true smooth
width = c(0.7,0.7)

loss_vec <- mae_vec <- rep(0,500)
center_vec <- list()
for(sim in 1:500){
  load(paste0("DNN_setting",setting,"_width",width[1],width[2],"_s",sim,".RData"))
  best_epoch <- which.min(save_cnn_metrics$loss)
  loss_vec[sim] <- as.numeric(save_cnn_metrics$loss[best_epoch])
  mae_vec[sim] <- as.numeric(save_cnn_metrics$mae[best_epoch])
}
best_CNN <- which.min(loss_vec)
print(best_CNN)

fitted_CNN <- load_model_hdf5(paste0("trained_CNN_", nn.train,"_setting",
                                     setting,"_width",width[1],width[2], "-",best_CNN,".hdf5"))

# set variables 
nn.test = 20 # test data grid size
n.size.test = nn.test # test data grid length

n.blocks = (nn.test/nn.train)^2  # number of blocks

n.boot = 5000 # number of bootsrapping samples

boot.size.train = T # - change to F to bootstrap on nn.test size

range.log = orig2log(param = "range", data=range_test)
smooth.log = orig2log(param="nu", data=smooth_test)

min = c(range.log-width[1], range.log-width[2])
max = c(smooth.log+width[1], smooth.log+width[2])

##-----------------------------------------------
# simulate testing data on nn.test (big window)
##-----------------------------------------------
x.test <- y.test <- seq(1, n.size.test, length = nn.test)

coord_test <- as.matrix(expand.grid(x.test, y.test))
locs_test = array_reshape(t(coord_test), c(2, nn.test, nn.test))

vario <- function(x) ((1/range_test)*(sqrt(sum(x^2))))^smooth_test

data_x_test = simu_specfcts(model="brownresnick",
                            no.simu=1,
                            coord=coord_test,
                            vario=vario)

data_x_test_mat <- matrix(data_x_test$res, nn.test, nn.test)
print(head(data_x_test_mat))

##-----------------------------------------------
# Creating blocks of size nn.train from test data (blocks)
##-----------------------------------------------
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

print(y.pred.block)

if(parms_mean[1] < 0){parms_mean[1] = 0.01}
if(parms_mean[2] < 0){parms_mean[2] = 0.01}
if(parms_mean[2] > 2){parms_mean[2] = 1.99}


ran = parms_mean[1]
nu = parms_mean[2]
vario <- function(x) ((1/ran)*(sqrt(sum(x^2))))^nu

time_mean <- proc.time() - time_mean

time_blocks_2 <- list()
if(boot.size.train == T){ ##### bootstrap samples on [1,nn.train]
  y.pred.boot.block = array(NA, c(n.blocks, n.boot, 2))
  for(bl in 1:n.blocks){
    time_bl <- proc.time()
    boot.data.sim <- simu_specfcts(model="brownresnick",
                                   no.simu=n.boot,
                                   coord=coord_train,
                                   vario=vario)$res
    
    # Predicting bootstrap samples
    x_test_boot <- array_reshape(log(boot.data.sim), c(n.boot, nn.train, nn.train, 1))
    
    y.pred.boot.block[bl,,] = fitted_CNN %>% predict(x_test_boot)
    y.pred.boot.block[bl,,] = t(apply(y.pred.boot.block[bl,,], 1, function(x) x*(max-min) + min))
    time_blocks_2[[bl]] <- proc.time() - time_bl
  }
  time_blocks_2_best <- time_blocks_2[[which.max(sapply(time_blocks_2, function(x) x[3]))]]
} else{ ##### bootstrap samples on [1,nn.test]
  time_blocks_2_big <- proc.time()
  y.pred.boot.block = array(NA, c(n.blocks, n.boot, 2))
  
  boot.data.sim <- simu_specfcts(model="brownresnick",
                                 no.simu=n.boot,
                                 coord=coord_test,
                                 vario=vario)$res
  
  boot.data.sim = array_reshape(log(boot.data.sim), c(n.boot, nn.test, nn.test))
  boot.data.sim.small = array(NA, dim=c(n.blocks, n.boot, nn.train, nn.train))
  id = 0
  for(i in 1:(nn.test/nn.train)){
    for(j in 1:(nn.test/nn.train)){
      id = id + 1
      xc = (nn.train*(i-1)+1):(nn.train*i)
      yc = (nn.train*(j-1)+1):(nn.train*j)
      boot.data.sim.small[id,,,] = boot.data.sim[,xc,yc]
    }
  }
  
  time_blocks_2_big <- proc.time() - time_blocks_2_big
  for(bl in 1:n.blocks){
    time_bl <- proc.time()
    x_test_boot.small = array_reshape(log(boot.data.sim.small[bl,,,]), c(n.boot, nn.train, nn.train, 1))
    
    y.pred.boot.block[bl,,] = fitted_CNN %>% predict(x_test_boot.small)
    y.pred.boot.block[bl,,] = t(apply(y.pred.boot.block[bl,,], 1, function(x) x*(max-min) + min))
    time_blocks_2[[bl]] <- proc.time() - time_bl
  }
  time_blocks_2_best <- time_blocks_2_big + time_blocks_2[[which.max(sapply(time_blocks_2, function(x) x[3]))]]
}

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

time_after <- proc.time() - time_after
time <- time_before + time_blocks_1_best + time_mean + time_blocks_2_best + time_after

print(simulation)

## ----------------
## Fit a Brown-Resnick process to data
## ----------------
data_test_PL = array_reshape(data_x_test_mat, c(1,nn.test*nn.test))

time_PL <- proc.time()

distance <- as.matrix(dist(as.matrix(expand.grid(1:nn.test,1:nn.test))))
neighbours <- matrix(0,nn.test^2, nn.test^2)
for(i in 1:400){
  sorted_distance <- order(distance[i,-i], decreasing=FALSE)
  neighbours[i,sorted_distance[1:100]] <- 1
}
dist_weig <- neighbours[upper.tri(neighbours)]

fit = fitmaxstab(data_test_PL,
                 coord_test,
                 "brown",
                 weights = dist_weig,
                 method = "L-BFGS-B",
                 control = list(pgtol = 1e-20),
                 start = list(range = range_test, smooth = smooth_test))

time_PL <- proc.time() - time_PL

save.image(paste0("DNN_setting",setting,"_s",simulation,"_", nn.test, "_", boot.size.train, ".RData"))

print("the end")
print(simulation)
