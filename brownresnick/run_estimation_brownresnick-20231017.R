args <- commandArgs(TRUE)
for (arg in args) {
  eval(parse(text = arg))
  # print(arg)
}
rm(arg, args)

sim = id
print(sim)

library(SpatialExtremes)
library(reticulate)
library(dplyr)
library(keras)

source("simu_Dombry_et_al.R")
source("auxiliary_functions_brownresnick-20231017.R")

save_home_dir = "/home/alenzi/Dist-NN-MaxStab/brownresnick/reticulate/results_r1/"

save_train_dir = "/exports/eddie/scratch/alenzi/brownresnick/train/simu_r1/"
save_val_dir = "/exports/eddie/scratch/alenzi/brownresnick/val/simu_r1/"
save_test_dir = "/exports/eddie/scratch/alenzi/brownresnick/test/simu_r1/"

# set variables 
nn.test = 30 # test data grid size
n.size.test = nn.test # test data grid length

range_test = 1 # true range
smooth_test = 1 # true smoothness

nn.train = 10 # grid size of small block
K = (nn.test/nn.train)^2  # number of blocks

n_train = 70 # number of training samples for the CNN - change for faster tests
n_train_rep = 1 # number of repetitions of training samples for the CNN - change for faster tests
nb = 10000 # number of bootstrapping samples

boots_equal_train = T # - change to F to bootstrap on nn.test size

##-----------------------------------------------
# simulate testing data on nn.test (big window)
##-----------------------------------------------
x.test <- y.test <- seq(1, n.size.test, length = nn.test)
coord_tmp <- expand.grid(x.test, y.test) 
coord_test = cbind(coord_tmp$Var1, coord_tmp$Var2) 

data_y = c(range_test, smooth_test)
data_y_log = c(orig2log(param = "range", data=range_test),
               orig2log(param="nu", data=smooth_test))

vario <- function(x) ((1/range_test)*(sqrt(sum(x^2))))^smooth_test

data_x_test = simu_specfcts(model="brownresnick",
                            no.simu=1, 
                            coord=coord_test, 
                            vario=vario)

data_x_test_mat <- matrix(data_x_test$res, nn.test, nn.test)


##-----------------------------------------------
# Creating blocks of size nn.train from test data (blocks)
##-----------------------------------------------
data_x_test_mat_small = array(NA, dim=c((nn.test/nn.train)^2, nn.train, nn.train))
n.blocks = (nn.test/nn.train)^2

id = 0
for(i in 1:(nn.test/nn.train)){
  for(j in 1:(nn.test/nn.train)){
    
    id = id + 1
    xc = (nn.train*(i-1)+1):(nn.train*i)
    yc = (nn.train*(j-1)+1):(nn.train*j)
    
    data_x_test_mat_small[id,,] = data_x_test_mat[xc,yc]
  }
}

save(data_x_test_mat_small, file=paste0(save_test_dir, "InputTest-BR-s1-r1-g0p7-size10_id",sim,".Rdata"))
save(data_y_log, file=paste0(save_test_dir, "OutputTest-BR-s1-r1-g0p7-size10_id",sim,".Rdata"))


##-----------------------------------------------
# Simulate training data for the CNN in a large neighborhood of the truth
##-----------------------------------------------
data_y = c(range_test, smooth_test)
data_y_log = c(log(range_test),
               log(smooth_test))

range_train_lims = exp(c(data_y_log[1] - 0.7, data_y_log[1] + 0.7))  # +- 0.7 from the truth on log scale
smooth_train_lims = exp(c(data_y_log[2] - 0.7, data_y_log[2] + 0.7))  # +- 0.7 from the truth on log scale

range.log = log(range_train_lims)
smooth.log = log(smooth_train_lims)  


## change this to be on a grid: each range has several smoothness and vice-versa

params_train_log = as.matrix(expand.grid((seq(range.log[1], range.log[2], length.out=n_train)),
                                         (seq(smooth.log[1], smooth.log[2], length.out=n_train) )) )

x <- y <- seq(1, nn.train, length = nn.train)
coord_tmp <- expand.grid(x, y) 
coord_train = cbind(coord_tmp$Var1, coord_tmp$Var2) 

data_x <- simu_samp(pars.sim.log = params_train_log, 
                    nn = nn.train, 
                    coord = coord_train, 
                    cov.type="brownresnick")

permute_data <- sample(1:n_train^2, n_train^2, replace=FALSE)
data_x <- data_x[permute_data,,]
params_train_log = params_train_log[permute_data,]

save(data_x, file=paste0(save_train_dir, "InputTrain-BR-s1-r1-g0p7-size10_id",sim,".Rdata"))
save(params_train_log_x, file=paste0(save_train_dir, "OutputTrain-BR-s1-r1-g0p7-size10_id",sim,".Rdata"))

params_val_log = as.matrix(expand.grid((seq(range.log[1], range.log[2], length.out=16)),
                                       (seq(smooth.log[1], smooth.log[2], length.out=16) )) )
permute_val = sample(1:16, 16, replace=FALSE)
params_val_log = params_val_log[permute_val,]

val_x <- simu_samp(pars.sim.log = params_val_log, 
                    nn = nn.train, 
                    coord = coord_train, 
                    cov.type="brownresnick")

val_x <- val_x[permute_val,,]

save(val_x, file=paste0(save_val_dir, "InputVal-BR-s1-r1-g0p7-size10_id",sim,".Rdata"))
save(params_val_log, file=paste0(save_val_dir, "OutputVal-BR-s1-r1-g0p7-size10_id",sim,".Rdata"))

##-----------------------------------------------
# Train the CNN and obtain prediction
##-----------------------------------------------
#bootstrap samples on small blocks

y_pred_cnn_bootblock = fit_pred_CNN_cons(
  data_x_train = data_x, 
  data_y_train = params_train_log, 
  data_x_pred = data_x_test_mat_small,
  val_data = list(val_x=val_x, val_y=params_val_log), 
  n.boot = nb, 
  boot.size.train = boots_equal_train, 
  nn.test = nn.test)

##-----------------------------------------------
# Obtain the combined estimator
##-----------------------------------------------

theta_all_list <- lapply(1:n.blocks, function(k) y_pred_cnn_bootblock$y.pred.boot.block[k,,])
theta_all <- do.call(cbind, theta_all_list)

W_b_inv <- var(theta_all)
W_all <- solve(W_b_inv)

q <- ncol(y_pred_cnn_bootblock$y.pred.block)
S <- do.call(rbind, lapply(1:n.blocks, function(k) diag(q)))
main <- matrix(0, q, 1)
scale <- t(S)%*%W_all%*%S
for(k in 1:K){
  for(k_p in 1:K){
    main <- main + W_all[((k-1)*q+1): (k*q), ((k_p-1)*q+1): (k_p*q)] %*% y_pred_cnn_bootblock$y.pred.block[k_p,]
  }
}

theta_m <- drop( solve(scale)%*%main ) # combined estimator
varcov_m <- solve(scale)

save.image(paste0(save_dir, "DNN_brownresnick_s",sim,".RData"))

