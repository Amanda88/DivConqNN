library(SpatialExtremes)
library(reticulate)
library(dplyr)
library(keras)

source("simu_Dombry_et_al.R")
source("auxiliary_functions.R")

# set variables 
nn.test = 15 # test data grid size - Emily, change to 20?
n.size.test = nn.test # test data grid length

range_test = 10 # true range
smooth_test = 1 # true smoothness

nn.train = 5 # grid size of small block
K = (nn.test/nn.train)^2  # number of blocks

n_train = 10#2000 # number of training samples for the CNN - Emily, change for faster tests
range_train_lims = c(8, 12)  # +- 2 from the truth
smooth_train_lims = c(0.1, 1.9)  # ~ all space
nb = 20#1000 # number of bootsrapping samples

boots_equal_train = T # - Emily, change to F to bootstrap on nn.test size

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

params_train_log = matrix(NA, n_train, 2)
params_train_log[,1] = runif(n_train, range.log[1], range.log[2]) 
params_train_log[,2] = runif(n_train, nu.log[1], nu.log[2]) 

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

y_pred_cnn_bootblock = fit_pred_CNN(data_x_train = data_x,
                          boot.size.train = boots_equal_train,
                          nn.test = nn.test,
                          n.boot = nb,
                          data_y_train = params_train_log,
                          data_x_pred = data_x_test_mat_small)

##-----------------------------------------------
# Obtain the combined estimator
##-----------------------------------------------

theta_all = t(apply(y_pred_cnn_bootblock$y.pred.boot.block, 2, c))
y_pred_cnn_block_all = c(y_pred_cnn_bootblock$y.pred.block)
theta_all_center = t(t(theta_all) - y_pred_cnn_block_all)
W_b_inv = t(theta_all_center)%*%theta_all_center
W_all = solve(W_b_inv)

q = ncol(y_pred_cnn_bootblock$y.pred.block)
main=0
scale=0
for(k in 1:K){
  for(k_p in 1:K){
    scale = scale + W_all[((k-1)*q+1):(k*q), ((k_p-1)*q+1):(k_p*q)]
    main <- main + W_all[((k-1)*q+1): (k*q), ((k_p-1)*q+1): (k_p*q)] %*% y_pred_cnn_bootblock$y.pred.block[k_p,]
  }
}

theta_m = solve(scale)%*%main # combined estimator 
varcov_m = solve(scale)  # is the varcov matrix

z <- qnorm(c(1 - 0.05 / 2, 0.05 / 2))
ci_range <- theta_m[1] - z * sqrt(varcov_m[1,1])
ci_smooth <- theta_m[2] - z * sqrt(varcov_m[2,2])

