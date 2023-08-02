library(SpatialExtremes)
library(reticulate)
library(dplyr)
library(keras)

source("simu_Dombry_et_al.R")
source("auxiliary_functions_brownresnick-20230802.R")

sim <- as.numeric(Sys.getenv('LSB_JOBINDEX'))
set.seed(sim)

# set variables 
nn.test = 30 # test data grid size
n.size.test = nn.test # test data grid length

range_test = 3 # true range
smooth_test = 1 # true smoothness

nn.train = 15 # grid size of small block
K = (nn.test/nn.train)^2  # number of blocks

n_train = 5000 # number of training samples for the CNN - change for faster tests
n_train_rep = 1 # number of repetitions of training samples for the CNN - change for faster tests
range_train_lims = c(1, 5)  # +- 2 from the truth
smooth_train_lims = c(0.7, 1.3)  # +- 0.3 from the truth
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

##-----------------------------------------------
# Simulate training data for the CNN in a large neighborhood of the truth
##-----------------------------------------------
range.log = orig2log(param = "range", data = range_train_lims)
nu.log = orig2log(param = "nu", data = smooth_train_lims)  

## change this to be on a grid: each range has several smoothness and vice-versa
params_train_log = matrix(NA, n_train*n_train_rep, 2)
params_train_log[,1] = rep(runif(n_train, range.log[1], range.log[2]) , n_train_rep)
params_train_log[,2] = rep(runif(n_train, nu.log[1], nu.log[2]) , n_train_rep)
# params_train_log[,1] = rep(seq(range.log[1], range.log[2], length=n_train), n_train_rep)
# params_train_log[,2] = rep(seq(nu.log[1], nu.log[2], length=n_train), n_train_rep)
# params_train_log = as.matrix(expand.grid(seq(range.log[1], range.log[2], length.out=n_train),
#                                          seq(nu.log[1], nu.log[2], length.out=n_train) ))
# params_train_log = do.call(rbind, lapply(1:n_train_rep, function(x) params_train_log))

x <- y <- seq(1, nn.train, length = nn.train)
coord_tmp <- expand.grid(x, y) 
coord_train = cbind(coord_tmp$Var1, coord_tmp$Var2) 

data_x <- simu_samp(pars.sim.log = params_train_log, 
                    nn = nn.train, 
                    coord = coord_train, 
                    cov.type="brownresnick")

##-----------------------------------------------
# Train the CNN and obtain prediction
##-----------------------------------------------
#bootstrap samples on small blocks

y_pred_cnn_bootblock = fit_pred_CNN_cons(data_x_train = data_x,
                          boot.size.train = boots_equal_train,
                          nn.test = nn.test,
                          n.boot = nb,
                          data_y_train = params_train_log,
                          data_x_pred = data_x_test_mat_small)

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

save.image(paste0("DNN_brownresnick_s",sim,".RData"))

