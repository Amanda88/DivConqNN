library(keras)

nn.train = 10 # grid size of small block
rv_s <- as.matrix(expand.grid(c(0.5,1,1.5), c(0.5,1,1.5)))
setting <- 9
range_test = rv_s[setting,1] # true range -- small range==no spatial dependence
variance_test = rv_s[setting,2] # true variance

# loss_vec <- mae_vec <- val_loss_vec <- val_mae_vec <- prediction_error_vec <- rep(0,500)
# center_vec <- list()
# for(sim in 1:500){
#   load(paste0("DNN_r",range_test,"v",variance_test,"_s",sim,".RData"))
#   best_epoch <- which.min(save_cnn_metrics$val_loss)
#   loss_vec[sim] <- as.numeric(save_cnn_metrics$loss[best_epoch])
#   mae_vec[sim] <- as.numeric(save_cnn_metrics$mae[best_epoch])
#   val_loss_vec[sim] <- as.numeric(save_cnn_metrics$val_loss[best_epoch])
#   val_mae_vec[sim] <- as.numeric(save_cnn_metrics$val_mae[best_epoch])
#   prediction_error_vec[sim] <- save_cnn_metrics$prediction_error
#   center_vec[[sim]] <- predictions
# }
# best_CNN <- which.min(val_loss_vec)
best_CNN <- 30 ## for setting 9
# best_CNN <-  ## for setting 1

fitted_CNN <- load_model_hdf5(paste0("/rs1/researchers/e/ehector/gaussian-DNNs/trained_CNN_", nn.train, "_r",range_test,"v",variance_test,"-",best_CNN,".hdf5"))

sim <- as.numeric(Sys.getenv('LSB_JOBINDEX'))
set.seed(sim)

# set variables 
nn.test = 60 # test data grid size
n.size.test = nn.test # test data grid length

n.blocks = (nn.test/nn.train)^2  # number of blocks

n.boot = 5000 # number of bootsrapping samples

boot.size.train = T # - change to F to bootstrap on nn.test size

train_sd = 1
load(paste0("data_y_train_r",range_test,"v",variance_test,"_sd",train_sd,"_sim",best_CNN,".RData"))
min = apply(data_y_train, 2, min)
max = apply(data_y_train, 2, max)

##-----------------------------------------------
# simulate testing data on nn.test (big window)
##-----------------------------------------------
x.test <- y.test <- seq(1, n.size.test, length = nn.test)
coord_test <- as.matrix(expand.grid(x.test, y.test))
locs_test = array_reshape(t(coord_test), c(2, nn.test, nn.test))

data_y = c(range_test, variance_test)

Sigma = variance_test*exp(-as.matrix(dist(coord_test))/range_test)
data_x_test = MASS::mvrnorm(n=1, mu=rep(0,nn.test^2), Sigma=Sigma)
data_x_test_mat = matrix(data_x_test, nn.test, nn.test)

##-----------------------------------------------
# Creating blocks of size nn.train from test data (blocks)
##-----------------------------------------------
data_x_pred = array(NA, dim=c((nn.test/nn.train)^2, nn.train, nn.train))
locs_test_mat_small = array(NA, dim=c((nn.test/nn.train)^2, nn.train^2, 2))

id = 0
for(i in 1:(nn.test/nn.train)){
  for(j in 1:(nn.test/nn.train)){
    
    id = id + 1
    xc = (nn.train*(i-1)+1):(nn.train*i)
    yc = (nn.train*(j-1)+1):(nn.train*j)
    
    data_x_pred[id,,] = data_x_test_mat[xc,yc]
    locs_test_mat_small[id,,] = t(array_reshape(locs_test[,xc,yc], c(2,nn.train^2)))
  }
}
coord_train = locs_test_mat_small[1,,]

##-----------------------------------------------
# Obtain prediction
##-----------------------------------------------

time_before <- proc.time()

if(boot.size.train) coord = coord_train
if(!boot.size.train) coord = coord_test

data_x_pred[data_x_pred>0] <- sqrt(data_x_pred[data_x_pred>0])
data_x_pred[data_x_pred<0] <- -sqrt(-data_x_pred[data_x_pred<0])

# Creating bootstraping samples
y.pred.block = matrix(NA, n.blocks, 2)
time_before <- proc.time() - time_before

time_blocks_1 <- list()
## Create initial estimates
for(bl in 1:n.blocks){
  time_bl <- proc.time()
  x_test <- array_reshape(data_x_pred[bl,,], c(1, nn.train, nn.train, 1))
  y.pred.block[bl,] = fitted_CNN %>% predict(x_test)
  y.pred.block[bl,] = y.pred.block[bl,]*(max-min) + min
  time_blocks_1[[bl]] <- proc.time() - time_bl
}
time_blocks_1_best <- time_blocks_1[[which.max(sapply(time_blocks_1, function(x) x[3]))]]

time_mean <- proc.time()
parms_mean = colMeans(exp(y.pred.block))

if(parms_mean[1] < 0) parms_mean[1] = 0.01
if(parms_mean[2] < 0) parms_mean[2] = 0.01

ran = parms_mean[1]
var = parms_mean[2]
time_mean <- proc.time() - time_mean

time_blocks_2 <- list()
if(boot.size.train == T){ ##### bootstrap samples on [1,nn.train]
  y.pred.boot.block = array(NA, c(n.blocks, n.boot, 2))
  for(bl in 1:n.blocks){
    time_bl <- proc.time()
    distance_small = as.matrix(dist(coord))
    Sigma = var*exp(-distance_small/ran)
    boot.data.sim <- MASS::mvrnorm(n.boot, mu=rep(0, nn.train^2), Sigma=Sigma)
    
    # Predicting bootstrap samples
    x_test_boot <- array_reshape(boot.data.sim, c(n.boot, nn.train, nn.train, 1))
    x_test_boot[x_test_boot>0] <- sqrt(x_test_boot[x_test_boot>0])
    x_test_boot[x_test_boot<0] <- -sqrt(-x_test_boot[x_test_boot<0])
    
    y.pred.boot.block[bl,,] = fitted_CNN %>% predict(x_test_boot)
    y.pred.boot.block[bl,,] = t(apply(y.pred.boot.block[bl,,], 1, function(x) x*(max-min) + min))
    time_blocks_2[[bl]] <- proc.time() - time_bl
  }
  time_blocks_2_best <- time_blocks_2[[which.max(sapply(time_blocks_2, function(x) x[3]))]]
} else{ ##### bootstrap samples on [1,nn.test]
  time_blocks_2_big <- proc.time()
  y.pred.boot.block = array(NA, c(n.blocks, n.boot, 2))
  distance = as.matrix(dist(coord))
  Sigma = var*exp(-distance/ran)
  boot.data.sim = MASS::mvrnorm(n.boot, mu=rep(0, nn.test^2), Sigma=Sigma)
  boot.data.sim = array_reshape(boot.data.sim, c(n.boot, nn.test, nn.test))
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
    x_test_boot.small = array_reshape(boot.data.sim.small[bl,,,], c(n.boot, nn.train, nn.train, 1))
    x_test_boot.small[x_test_boot.small>0] <- sqrt(x_test_boot.small[x_test_boot.small>0])
    x_test_boot.small[x_test_boot.small<0] <- -sqrt(-x_test_boot.small[x_test_boot.small<0])
    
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
# V <- c(t(exp(y.pred.block))) %o% c(t(exp(y.pred.block)))
# varcov_m_alt <- solve(scale) %*% t(S) %*% W_all %*% V %*% W_all %*% S %*% solve(scale)

time_after <- proc.time() - time_after
time <- time_before + time_blocks_1_best + time_mean + time_blocks_2_best + time_after

loglik <- function(par, data, distance){
  Sigma <- exp(par[2])*exp(-distance/exp(par[1]))
  eig <- eigen(Sigma)$values
  sum(log(eig))/2 + data%*%solve(Sigma)%*%data/2
}
time_MLE <- proc.time()
distance <- as.matrix(dist(coord_test))
opt <- optim(par=rep(0,2), fn=loglik, data=c(data_x_test_mat), distance=distance)
time_MLE <- proc.time() - time_MLE

Rcpp::sourceCpp("NNGP_funcs.cpp")
time_NNGP <- proc.time()
distance <- as.matrix(dist(coord_test))
nn <- nn.train^2
neighbours <- matrix(0, nn.test^2, nn.test^2)
for(s_1 in 1:nn.test^2){
  closest <- order(distance[s_1,], decreasing=FALSE)[1:min(nn.test^2,nn)]
  neighbours[s_1,closest] <- 1
}
neighbours[upper.tri(neighbours, diag=TRUE)] <- 0
opt_NNGP <- optim(par=rep(0,2), fn=loglik_NNGP_fn, # gr=score_gaussian_NNGP_fn,
                  y=c(data_x_test_mat), neighbours=neighbours,
                  locs=coord_test, covfn="exponential", distance=distance,
                  method="L-BFGS-B",
                  control=list(maxit=5000))
time_NNGP <- proc.time() - time_NNGP

save.image(paste0("DNN_r",range_test,"v",variance_test,"_s",sim,"_", nn.test, "_", boot.size.train, ".RData"))

print("the end")
