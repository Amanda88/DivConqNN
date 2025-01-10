library(SpatialExtremes)
library(reticulate)
library(dplyr)
library(keras)

orig2log = function(data, param){
  if(param =="nu"){
    out = log(data/(2 - data))
  }
  if(param =="range"){
    out = log(data)
  }
  return(out)
}
log2orig = function(data, param){
  if(param =="nu"){
    out = 2*exp(data)/(1+ exp(data))
  }
  if(param =="range"){
    out = exp(data)
  }
  return(out)
}

source("simu_Dombry_et_al.R")
source("auxiliary_functions_BR-202501.R")
# set variables 
nn.train = 20

n.boot = 5000 # number of bootsrapping samples

boot.size.train = T # - change to F to bootstrap on nn.test size
n_train = 70 # number of training samples for the CNN - change for faster tests

width = c(2, 2)
range.log =  orig2log(param = "range", data=17)
smooth.log = orig2log(param="nu", data=c(0.01, 1.99))

##-----------------------------------------------
# Creating training locations
##-----------------------------------------------
coord_train = as.matrix(expand.grid(1:nn.train, 1:nn.train))

##-----------------------------------------------
# Simulate training data for the CNN based on PL fit
##-----------------------------------------------

data_y_train = as.matrix(expand.grid((seq(range.log-width[1], range.log+width[1], length.out=n_train)),
                                     (seq(smooth.log[1], smooth.log[2], length.out=n_train) )) )
permute_data = sample(1:(n_train^2), n_train^2, replace=FALSE)
data_y_train = data_y_train[permute_data,]
distance = as.matrix(dist(coord_train))

data_x_train <- simu_samp(pars.sim.log = data_y_train,
                          nn = nn.train,
                          coord = coord_train,
                          cov.type="brownresnick")

##-----------------------------------------------
# Simulate validation data for the CNN
##-----------------------------------------------

params_val_log = as.matrix(expand.grid((seq(range.log-width[1], range.log+width[1], length.out=16)),
                                       (seq(smooth.log[1], smooth.log[2], length.out=16))))
permute_val = sample(1:16^2, 16^2, replace=FALSE)
data_y_val = params_val_log[permute_val,]

data_x_val <- simu_samp(pars.sim.log = data_y_val,
                        nn = nn.train,
                        coord = coord_train,
                        cov.type="brownresnick")

val_data = list(val_x=data_x_val, val_y=data_y_val)

##-----------------------------------------------
# Train the CNN and obtain prediction
##-----------------------------------------------
x_train <- array_reshape(log(data_x_train), c(nrow(data_x_train), nn.train, nn.train, 1))
val_data$val_x <- array_reshape(log(val_data$val_x), c(nrow(val_data$val_x), nn.train, nn.train, 1))

min = apply(data_y_train, 2, min)
max = apply(data_y_train, 2, max)
y_train = t(apply(data_y_train, 1, function(x) (x - min)/(max - min)))
val_data$val_y <- t(apply(val_data$val_y, 1, function(x) (x - min)/(max - min)))

kernel_size1 = c(10, 10)
kernel_size2 = c(5, 5)
kernel_size3 = c(3, 3)
pool_size = c(2, 2)
relu_leak = 0.1
padding = "same"
n_filters = 128
n_units = 500
activation = "relu"
in_dim = c(nn.train, nn.train, 1)
set.seed(2023)
tensorflow::tf$random$set_seed(2023)
tensorflow::tf$config$threading$set_intra_op_parallelism_threads(1L)
tensorflow::tf$config$threading$set_inter_op_parallelism_threads(1L)
tensorflow::tf$executing_eagerly()
tensorflow::tf$config$set_soft_device_placement(TRUE)
model <- keras_model_sequential() %>% 
  layer_conv_2d(filters = n_filters,
                kernel_size = kernel_size1, padding = padding, input_shape = in_dim,
                activation = activation) %>% layer_activation_leaky_relu(alpha = relu_leak) %>%
  layer_max_pooling_2d(pool_size, padding = padding) %>%
  layer_conv_2d(filters = n_filters, kernel_size = kernel_size2,
                padding = padding, activation = activation) %>% layer_activation_leaky_relu(alpha = relu_leak) %>%
  layer_max_pooling_2d(pool_size, padding = padding) %>%
  layer_conv_2d(filters = n_filters, kernel_size = kernel_size3,
                padding = padding, activation = activation) %>% layer_activation_leaky_relu(alpha = relu_leak) %>%
  layer_max_pooling_2d(pool_size, padding = padding) %>%
  layer_flatten() %>% layer_dense(units = n_units, activation = activation) %>%
  layer_activation_leaky_relu(alpha = relu_leak) %>% layer_dense(units = 2,
                                                                 activation = "linear")
learning_rate = 0.001
loss = "mse"
metrics = "mae"
n_epochs = 300
batch_size = 200

# Compile model
model %>% compile(
  optimizer_adam(learning_rate = learning_rate),
  loss = loss,
  metrics = metrics)

# Train model
cnn_history <- model %>% fit(
  x_train, y_train,
  epochs = n_epochs,
  batch_size = batch_size,
  #validation_split = 0.05,
  validation_data = val_data,
  callbacks = list(callback_early_stopping(monitor = "val_loss", patience = 50, restore_best_weights = TRUE)),
  verbose = 2)

save_cnn_metrics <- cnn_history$metrics

save_model_hdf5(model, file=paste0("trained_CNN_ntrain", nn.train,"_bigrange.hdf5"))

save.image(paste0( "CNN_ntrain", nn.train, "_bigrange.RData"))

