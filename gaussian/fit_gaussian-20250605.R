rv_s <- as.matrix(expand.grid(2:4,c(0.5,1,1.5,2)))
setting <- 3
range_test = rv_s[setting,1] # true range -- small range==no spatial dependence
variance_test = rv_s[setting,2] # true variance

library(reticulate)
library(keras)
# python_dir <- "/usr/local/bin/python3" #for local
# use_python(python_dir) 

python_dir <- "/usr/local/usrapps/research1/ehector/env_bf" # for Hazel
use_condaenv(python_dir)
setwd("/rs1/researchers/e/ehector")
Sys.setenv(TMP="/rs1/researchers/e/ehector/tmp")
Sys.setenv(TMPDIR="/rs1/researchers/e/ehector/tmp")
Sys.setenv(TEMP="/rs1/researchers/e/ehector/tmp")
tempfile <- import("tempfile")
tempfile$tempdir <- "/rs1/researchers/e/ehector/tmp"

## Regardless of cluster or laptop, do the rest:
np <- import("numpy")
bf <- import("bayesflow")

n <- 1L ## Number of observations
nn.train <- 30L ## Dimension of grid
s.train <- nn.train^2
coord_train <- as.matrix(expand.grid(1:nn.train, 1:nn.train)) ## Coordinates
distance <- as.matrix(dist(coord_train)) ## Distance matrix
amortizer_path <- "BayesFlow-Gaussian_nn30_s20/BayesFlow-spatialGaussian"

create_rng <- function(seed = NULL) {
  # Set the random seed if provided
  if (!is.null(seed)) {
    set.seed(seed)
  }
  
  # Create a random number generator object
  rng <- new.env(parent = emptyenv())
  
  rng$uniform <- function(size, min = 0, max = 1) {
    runif(n=size, min=min, max=max)
  }
  
  rng$normal <- function(size, mean = 0, sd = 1) {
    rnorm(n=size, mean=mean, sd=sd)
  }
  rng$mvnormal_exp <- function(size, range=1, variance=1) {
    MASS::mvrnorm(n=size, mu=rep(0, s.train), Sigma=variance*exp(-distance/range))
  }
  rng$gamma <- function(size, shape = 1, rate = 1) {
    rgamma(n=size, shape=shape, rate=rate)
  }
  
  return(rng)
}
RNG <- create_rng(seed = 2023)

## Set up the prior: range sampled from Unif(0,10), variance sampled from Unif(0,10)
prior_fun <- function() {
  return(c(RNG$uniform(size = 1L, min=0, max=10), RNG$uniform(size = 1L, min=0, max=10)))
}

# Define Prior using BayesFlow's Prior class
prior <- bf$simulation$Prior(prior_fun = prior_fun, param_names=c("range","variance"))

## Likelihood is normal
likelihood_fun <- function(params, n_obs = n) {
  return(array(RNG$mvnormal_exp(size = n_obs, range=params[1], variance=params[2]), dim=c(nn.train,nn.train)))
}

# Define Simulator using BayesFlow's Simulator class
simulator <- bf$simulation$Simulator(simulator_fun = likelihood_fun)

model <- bf$simulation$GenerativeModel(prior=prior, simulator=simulator)

summary_net <- keras_model_sequential() %>% 
  layer_conv_2d(filters = 128, kernel_size = c(10, 10), 
                padding = "same", input_shape = c(nn.train, nn.train, 1), activation = "relu") %>% 
  layer_activation_leaky_relu(alpha = 0.1) %>% 
  layer_max_pooling_2d(c(2, 2), padding = "same") %>% 
  layer_conv_2d(filters = 128, kernel_size = c(5, 5), 
                padding = "same", activation = "relu") %>% 
  layer_activation_leaky_relu(alpha = 0.1) %>% 
  layer_max_pooling_2d(c(2, 2), padding = "same") %>% 
  layer_conv_2d(filters = 128, kernel_size = c(3, 3), 
                padding = "same", activation = "relu") %>% 
  layer_activation_leaky_relu(alpha = 0.1) %>% 
  layer_max_pooling_2d(c(2, 2), padding = "same") %>% 
  layer_flatten() %>% layer_dense(units = 500, activation = "relu") %>% 
  layer_activation_leaky_relu(alpha = 0.1) %>% 
  layer_dense(units = 20, activation = "linear")

inference_net <- bf$networks$InvertibleNetwork(
  num_params = 2L,
  num_coupling_layers = 6L,
  coupling_settings = list(
    "dense_args" = list(kernel_regularizer = NULL),
    "dropout" = FALSE
  ),
  permutation="learnable"
)

amortizer <- bf$amortizers$AmortizedPosterior(inference_net, summary_net)

trainer <- bf$trainers$Trainer(amortizer = amortizer, generative_model = model)

amortizer$load_weights(amortizer_path)



sim <- as.numeric(Sys.getenv('LSB_JOBINDEX'))
set.seed(sim)

# set variables 
nn.test = 90 # test data grid size
n.size.test = nn.test # test data grid length

n.blocks = (nn.test/nn.train)^2  # number of blocks

n.boot = 5000 # number of bootsrapping samples

boot.size.train = T # - change to F to bootstrap on nn.test size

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

# Creating bootstraping samples
y.pred.block = matrix(NA, n.blocks, 2)
time_before <- proc.time() - time_before

time_blocks_1 <- list()
## Create initial estimates
for(bl in 1:n.blocks){
  time_bl <- proc.time()
  x_test <- array_reshape(data_x_pred[bl,,], c(1, nn.train, nn.train, 1))
  
  conf_data <- list()
  conf_data$summary_conditions <- x_test
  conf_data$direct_conditions <- NULL
  post_samples <- amortizer$sample(conf_data, n_samples=5000)
  y.pred.block[bl,] <- colMeans(post_samples) ## Posterior means
  
  time_blocks_1[[bl]] <- proc.time() - time_bl
}
time_blocks_1_best <- time_blocks_1[[which.max(sapply(time_blocks_1, function(x) x[3]))]]

time_mean <- proc.time()
parms_mean = colMeans(y.pred.block)

ran = parms_mean[1]
var = parms_mean[2]
time_mean <- proc.time() - time_mean

time_blocks_2 <- list()
y.pred.boot.block = array(NA, c(n.blocks, n.boot, 2))
for(bl in 1:n.blocks){
  print(paste0("bl=",bl))
  time_bl <- proc.time()
  
  conf_data <- list()
  conf_data$summary_conditions <- array(RNG$mvnormal_exp(size = n.boot, range=ran, variance=var), dim=c(n.boot,nn.train,nn.train,1))
  conf_data$direct_conditions <- NULL
  post_samples <- amortizer$sample(conf_data, n_samples=5000)
  y.pred.boot.block[bl,,] <- t( sapply(1:n.boot, function(x) colMeans(post_samples[x,,])) ) ## Posterior means
  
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
print(paste0("theta_m=",theta_m))

time_after <- proc.time() - time_after
time <- time_before + time_blocks_1_best + time_mean + time_blocks_2_best + time_after

# loglik <- function(par, data, distance){
#   Sigma <- exp(par[2])*exp(-distance/exp(par[1]))
#   eig <- eigen(Sigma)$values
#   sum(log(eig))/2 + data%*%solve(Sigma)%*%data/2
# }
# time_MLE <- proc.time()
# distance <- as.matrix(dist(coord_test))
# opt <- optim(par=log(c(range_test, variance_test)), fn=loglik, data=c(data_x_test_mat), distance=distance)
# time_MLE <- proc.time() - time_MLE
# 
# time_NNGP <- proc.time()
# opt_NNGP <- fit_model(c(data_x_test_mat), locs=coord_test, covfun_name = "exponential_isotropic", m_seq=nn.train^2)
# time_NNGP <- proc.time() - time_NNGP

save.image(paste0("DNN_r",range_test,"v",variance_test,"_s",sim,"_", nn.test, "_", boot.size.train, ".RData"))

print("the end")
