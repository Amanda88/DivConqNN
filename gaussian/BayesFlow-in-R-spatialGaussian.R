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
python_dir <- "~/env_bf"
use_condaenv(python_dir)

## If you're on your personal laptop, do the following:
## Personal laptop setup
library(reticulate)
library(keras)
python_dir <- "/usr/local/bin/python3" #for local
use_python(python_dir) 

## Regardless of cluster or laptop, do the rest:
np <- import("numpy")
bf <- import("bayesflow")

n <- 1L ## Number of observations
nn.train <- 30L ## Dimension of grid
s.train <- nn.train^2
coord_train <- as.matrix(expand.grid(1:nn.train, 1:nn.train)) ## Coordinates
distance <- as.matrix(dist(coord_train)) ## Distance matrix
amortizer_path <- "/Users/ehector/Dropbox/Projects/Distributed-NN/simulations/BayesFlow-Gaussian_nn30/BayesFlow-spatialGaussian"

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
  layer_dense(units = 2, activation = "linear")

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

num_epochs <- 1000L

## Online training, can be slow if generation is slow
num_its <- 1000L
history <- trainer$train_online(
  epochs = num_epochs,
  iterations_per_epoch = num_its,
  batch_size = 32L,
  validation_sims = 200L,
  use_act_norm = TRUE
)

## Offline training, upfront cost of generating data but faster training
offline_data <- trainer$generative_model(10000L)
save(offline_data, file="/Users/ehector/Dropbox/Projects/Distributed-NN/simulations/BayesFlow-Gaussian_nn30/training_data.RData")
history <- trainer$train_offline(
  offline_data, 
  epochs=num_epochs, 
  batch_size=32L, 
  validation_sims=200L,
  use_act_norm = TRUE
)

amortizer$save_weights(amortizer_path) ## This saves the weights

## To load the weights, run everything above except the history statement on line 110, then run
amortizer$load_weights(amortizer_path)

## To sample from the amortizer, run
true_range <- 3
true_variance <- 3
nsim <- 1000
conf_data <- list()
conf_data$summary_conditions <- array(RNG$mvnormal_exp(size = nsim, range=true_range, variance=true_variance), dim=c(nsim,nn.train,nn.train,1))
conf_data$direct_conditions <- NULL
post_samples <- amortizer$sample(conf_data, n_samples=5000)
posterior_means <- t( sapply(1:nsim, function(x) colMeans(post_samples[x,,])) ) ## Posterior means
posterior_vars <- t( sapply(1:nsim, function(x) diag(var(post_samples[x,,]))) ) ## Posterior variance
coverages <- t(sapply(1:nsim, function(x)
  c(posterior_means[x,1] - 1.96*sqrt(posterior_vars[x,1]) < true_range & true_range < posterior_means[x,1] + 1.96*sqrt(posterior_vars[x,1]) ,
    posterior_means[x,2] - 1.96*sqrt(posterior_vars[x,2]) < true_variance & true_variance < posterior_means[x,2] + 1.96*sqrt(posterior_vars[x,2])  
  )
  ))
colMeans(coverages)