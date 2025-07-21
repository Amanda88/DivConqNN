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

# Use correct Python environment
#use_python(Sys.getenv("RETICULATE_PYTHON"), required = TRUE)

# ## If you're on your personal laptop, do the following:
# ## Personal laptop setup
# library(reticulate)
# library(keras)
# python_dir <- "/usr/local/bin/python3" #for local
# use_python(python_dir) 

use_condaenv("bayesflow", required = TRUE)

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


amortizer_path <- "~/Library/Mobile Documents/com~apple~CloudDocs/DivConqNN/Bayesflow/maxstable/nn10/saved_weights"
#amortizer_path = "/exports/csce/eddie/maths/groups/ResearchSpace/ParamEst/DivConq/Bayesflow/MaxStable/nn10/saved_weights"
save_data_path = "/exports/csce/eddie/maths/groups/ResearchSpace/ParamEst/DivConq/Bayesflow/MaxStable/nn10/"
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

# Offline data generation (test run: 1000; production: 10000+)
offline_data <- trainer$generative_model(1000L)

# Save offline data (optional)
save(offline_data, file=paste0(save_data_path,"training_data.RData"))

## Online training, can be slow if generation is slow
num_its <- 1000L
# Offline training
history <- trainer$train_offline(
  offline_data,
  epochs=1000L,
  batch_size=32L,
  validation_sims=200L,
  use_act_norm=TRUE
)

# # Safe saving of weights
# weights_file <- paste0(amortizer_path, "weights_nn",nn.train,".h5")
# tryCatch({
#   amortizer$save_weights(weights_file)
#   cat("Weights successfully saved to:", weights_file, "\n")
# }, error = function(e) {
#   cat("Error saving weights:", e$message, "\n")
# })
# 
# cat("Training complete.\n")
#amortizer$load_weights(paste0(amortizer_path, "weights2_nn",nn.train,".h5"))

amortizer$save_weights(amortizer_path) ## This saves the weights

## To load the weights, run everything above except the history statement on line 110, then run
amortizer$load_weights(amortizer_path)


cat("Training complete. Weights saved.\n")

## To sample from the amortizer, run
true_range <- 1
true_smoothness <- 1
nsim <- 1000
conf_data <- list()
conf_data$summary_conditions <- array(RNG$rng$maxstable_br(size = nsim, range=true_range, smoothness=true_smoothness), dim=c(nsim,nn.train,nn.train,1))
conf_data$direct_conditions <- NULL
post_samples <- amortizer$sample(conf_data, n_samples=5000)
posterior_means <- t( sapply(1:nsim, function(x) colMeans(post_samples[x,,])) ) ## Posterior means
posterior_vars <- t( sapply(1:nsim, function(x) diag(var(post_samples[x,,]))) ) ## Posterior variance
coverages <- t(sapply(1:nsim, function(x)
  c(posterior_means[x,1] - 1.96*sqrt(posterior_vars[x,1]) < true_range & true_range < posterior_means[x,1] + 1.96*sqrt(posterior_vars[x,1]) ,
    posterior_means[x,2] - 1.96*sqrt(posterior_vars[x,2]) < true_variance & true_variance < posterior_means[x,2] + 1.96*sqrt(posterior_vars[x,2])  
  )
))
print(colMeans(coverages))



