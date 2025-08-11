## If you're on the cluster do the following:
## Cluster set up (some of this from https://bayesflow.org/installation.html)
## build conda environment using
# ~$ conda create --prefix /usr/local/usrapps/$GROUP/$USER/env_bf -y python=3.10
## Then activate the environment and install bayesflow:
# ~$ conda activate /usr/local/usrapps/research1/ehector/env_bf
# ~$ pip install bayesflow
## Some information for trouble-shooting here: https://cran.r-project.org/web/packages/reticulate/vignettes/calling_python.html
library(reticulate)
library(keras)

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
  rng$mvnormal_exp <- function(size, range=1, scale=1) {
    MASS::mvrnorm(n=size, mu=rep(0, s.train), Sigma=scale*exp(-distance/range))
  }
  rng$gamma <- function(size, shape = 1, rate = 1) {
    rgamma(n=size, shape=shape, rate=rate)
  }
  
  return(rng)
}
RNG <- create_rng(seed = 2023)

## Set up the prior: range sampled from Unif(0,10), scale sampled from Unif(0,10)
prior_fun <- function() {
  return(c(RNG$uniform(size = 1L, min=0, max=10), RNG$uniform(size = 1L, min=0, max=10)))
}

# Define Prior using BayesFlow's Prior class
prior <- bf$simulation$Prior(prior_fun = prior_fun, param_names=c("range","scale"))

## Likelihood is normal
likelihood_fun <- function(params, n_obs = n) {
  return(array(RNG$mvnormal_exp(size = n_obs, range=params[1], scale=params[2]), dim=c(nn.train,nn.train)))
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

## Offline training, upfront cost of generating data but faster training
# offline_data <- trainer$generative_model(10000L)
# save(offline_data, file="BayesFlow-Gaussian_nn30_s20_training_data.RData")
load("BayesFlow-Gaussian_nn30_s20_training_data.RData")

num_epochs <- 5000L
# num_its <- 500L
# history <- trainer$train_online(
#   epochs = num_epochs,
#   iterations_per_epoch = num_its,
#   batch_size = 32L,
#   validation_sims = 200L,
#   use_act_norm = TRUE
# )
history <- trainer$train_offline(
  offline_data,
  epochs=num_epochs,
  batch_size=32L,
  validation_sims=200L,
  use_act_norm = TRUE
)

amortizer$save_weights(amortizer_path) ## This saves the weights

