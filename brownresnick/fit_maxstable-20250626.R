args <- commandArgs(TRUE)
for (arg in args) {
  eval(parse(text = arg))
  # print(arg)
}
rm(arg, args)

simulation = id
print(simulation)
set.seed(simulation)

setting <- 2
rv_s <- as.matrix(expand.grid(c(0.5,1,1.5), c(0.5,1,1.5)))
range_test = rv_s[setting,1] # true range -- small range==no spatial dependence
smooth_test = rv_s[setting,2] # true variance

library(reticulate)
library(keras)

# Use correct Python environment
use_python(Sys.getenv("RETICULATE_PYTHON"), required = TRUE)

# python_dir <- "/usr/local/usrapps/research1/ehector/env_bf" # for HPC
# use_condaenv(python_dir)
# Sys.setenv(TMP="/rs1/researchers/e/ehector/tmp")
# Sys.setenv(TMPDIR="/rs1/researchers/e/ehector/tmp")
# Sys.setenv(TEMP="/rs1/researchers/e/ehector/tmp")
# tempfile <- import("tempfile")
# tempfile$tempdir <- "/rs1/researchers/e/ehector/tmp"

## Regardless of cluster or laptop, do the rest:
np <- import("numpy")
bf <- import("bayesflow")

# Import TensorFlow legacy optimizer for CPU stability
keras_legacy <- import("tensorflow.keras.optimizers.legacy")
adam_legacy <- keras_legacy$Adam(learning_rate = 1e-3)

n <- 1L ## Number of observations
nn.train <- 10L ## Dimension of grid
s.train <- nn.train^2
coord_train <- as.matrix(expand.grid(1:nn.train, 1:nn.train)) ## Coordinates
distance <- as.matrix(dist(coord_train)) ## Distance matrix

amortizer_path = "/exports/csce/eddie/maths/groups/ResearchSpace/ParamEst/DivConq/Bayesflow/MaxStable/nn10/saved_weights"
data_dir = "/exports/csce/eddie/maths/groups/ResearchSpace/ParamEst/DivConq/Bayesflow/MaxStable/nn10/"
source("/exports/csce/eddie/maths/groups/ResearchSpace/ParamEst/DivConq/Bayesflow/MaxStable/simu_Dombry_et_al.R")

## Custom RNG
create_rng <- function(seed = NULL) {
  if (!is.null(seed)) set.seed(seed)
  rng <- new.env(parent = emptyenv())
  
  rng$uniform <- function(size, min=0, max=1) runif(size, min, max)
  
  rng$maxstable_br <- function(size, range=1, smoothness=1) {
    vario <- function(x) ((1/range)*(sqrt(sum(x^2))))^smoothness
    sim_vec <- simu_specfcts(
      model="brownresnick", 
      no.simu=size, 
      coord=coord_train, 
      vario=vario
    )
    sim_vec$res  # returns list of simulations
    
  }
  
  return(rng)
}

RNG <- create_rng(seed = 2023)

## Set up the prior: range sampled from Unif(0,3), smoothness sampled from Unif(0,2)
prior_fun <- function() {
  return(c(RNG$uniform(size = 1L, min=0.1, max=3), 
           RNG$uniform(size = 1L, min=0.1, max=2)))
}
prior <- bf$simulation$Prior(prior_fun = prior_fun, param_names=c("range","smoothness"))

# Simulator
likelihood_fun <- function(params) {
  sim_matrix <- RNG$maxstable_br(
    size = 1L, 
    range = params[1], 
    smoothness = params[2]
  )
  array(sim_matrix, dim = c(nn.train, nn.train, 1))
}

simulator <- bf$simulation$Simulator(simulator_fun = likelihood_fun)
model <- bf$simulation$GenerativeModel(prior=prior, simulator=simulator)

# Summary network
summary_net <- keras_model_sequential() %>%
  layer_conv_2d(filters=128, kernel_size=c(10,10), padding="same", input_shape=c(nn.train,nn.train,1), activation="relu") %>%
  layer_activation_leaky_relu(0.1) %>%
  layer_max_pooling_2d(c(2,2), padding="same") %>%
  layer_conv_2d(filters=128, kernel_size=c(5,5), padding="same", activation="relu") %>%
  layer_activation_leaky_relu(0.1) %>%
  layer_max_pooling_2d(c(2,2), padding="same") %>%
  layer_conv_2d(filters=128, kernel_size=c(3,3), padding="same", activation="relu") %>%
  layer_activation_leaky_relu(0.1) %>%
  layer_max_pooling_2d(c(2,2), padding="same") %>%
  layer_flatten() %>%
  layer_dense(500, activation="relu") %>%
  layer_activation_leaky_relu(0.1) %>%
  layer_dense(2, activation="linear")


# Inference network
inference_net <- bf$networks$InvertibleNetwork(
  num_params=2L,
  num_coupling_layers=6L,
  coupling_settings=list(dense_args=list(kernel_regularizer=NULL), dropout=FALSE),
  permutation="learnable"
)

# Full amortizer
amortizer <- bf$amortizers$AmortizedPosterior(inference_net, summary_net)

# Trainer with legacy Adam optimizer
trainer <- bf$trainers$Trainer(amortizer=amortizer, generative_model=model, optimizer=adam_legacy)

## To load the weights, run everything above except the history statement on line 110, then run
amortizer$load_weights(amortizer_path)


# set variables 
nn.test = 20 # test data grid size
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

print(head(y.pred.block))

if(parms_mean[1] < 0){parms_mean[1] = 0.01}
if(parms_mean[2] < 0){parms_mean[2] = 0.01}
if(parms_mean[2] > 2){parms_mean[2] = 1.99}

ran = parms_mean[1]
nu = parms_mean[2]
vario <- function(x) ((1/ran)*(sqrt(sum(x^2))))^nu

time_mean <- proc.time() - time_mean

library(abind)  # Required for combining arrays along a new dimension

batch_size <- 500
n_batches <- n.boot / batch_size

y.pred.boot.block <- array(NA, c(n.blocks, n.boot, 2))
time_blocks_2 <- list()

for (bl in 1:n.blocks) {
  print(paste0("bl=", bl))
  time_bl <- proc.time()
  
  samples_list <- vector("list", n_batches)
  
  for (b in 1:n_batches) {
    # Generate a batch of simulations
    sim_batch <- RNG$maxstable_br(size = batch_size, range = ran, smoothness = nu)
    cond_batch <- array(sim_batch, dim = c(batch_size, nn.train, nn.train, 1))
    
    # Prepare input for amortizer
    conf_data <- list()
    conf_data$summary_conditions <- cond_batch
    conf_data$direct_conditions <- NULL
    
    # Sample posterior for batch
    batch_post <- amortizer$sample(conf_data, n_samples = batch_size)
    
    # Average each sample's posterior draws
    samples_list[[b]] <- t(apply(batch_post, 1, colMeans))
  }
  
  # Combine batch results for this block
  y.pred.boot.block[bl, , ] <- do.call(rbind, samples_list)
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

print(simulation)

save.image(paste0(data_dir,"DNN_setting",setting,"_s",simulation,"_", nn.test, "_", boot.size.train, ".RData"))

print("the end")
print(simulation)
