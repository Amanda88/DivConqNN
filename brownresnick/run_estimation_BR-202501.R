args <- commandArgs(TRUE)
for (arg in args) {
  eval(parse(text = arg))
  # print(arg)
}
rm(arg, args)

library(whisker)
library(SpatialExtremes)
library(reticulate)
library(dplyr)
library(keras)

source("simu_Dombry_et_al.R")
source("auxiliary_functions_BR-202501.R")

sim = id
print(sim)
set.seed(sim)

rv_s <- as.matrix(expand.grid(c(0.5,1,1.5), c(0.5,1,1.5)))
setting <- 1

range_test = rv_s[setting,1] # true range -- small range==no spatial dependence
smooth_test = rv_s[setting,2] # true variance

nn.train = 10 # grid size of small block

n_train = 70 # number of training samples for the CNN - change for faster tests
width = c(0.7,0.7)

##-----------------------------------------------
# Creating training locations
##-----------------------------------------------
coord_train =as.matrix(expand.grid(1:nn.train, 1:nn.train))

##-----------------------------------------------
# Simulate training data for the CNN in a large neighborhood of the truth
##-----------------------------------------------
range.log = orig2log(param = "range", data=range_test)
smooth.log = orig2log(param="nu", data=smooth_test)

data_y_train = as.matrix(expand.grid((seq(range.log-width[1], range.log+width[1], length.out=n_train)),
                                     (seq(smooth.log-width[2], smooth.log+width[2], length.out=n_train) )) )

permute_data = sample(1:(n_train^2), n_train^2, replace=FALSE)
data_y_train = data_y_train[permute_data,]
distance = as.matrix(dist(coord_train))

data_x_train <- simu_specfcts(model="brownresnick", 
                              no.simu=nn.train, 
                              coord=coord_train,
                              vario=vario)

##-----------------------------------------------
# Simulate validation data for the CNN
##-----------------------------------------------

params_val_log = as.matrix(expand.grid((seq(range.log[1], range.log[2], length.out=16)),
                                       (seq(smooth.log[1], smooth.log[2], length.out=16) )) )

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

if(boot.size.train) coord = coord_train

x_train <- array_reshape(log(data_x_train), c(nrow(data_x_train), nn.train, nn.train, 1))
val_data$val_x <- array_reshape(log(val_data$val_x), c(nrow(val_data$val_x), nn.train, nn.train, 1))

min = apply(data_y_train, 2, min)
max = apply(data_y_train, 2, max)
y_train = t(apply(data_y_train, 1, function(x) (x - min)/(max - min)))
val_data$val_y <- t(apply(val_data$val_y, 1, function(x) (x - min)/(max - min)))

##-----------------------------------------------
# Train the CNN and obtain prediction
##-----------------------------------------------
if(boot.size.train) coord = coord_train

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
predictions <- model %>% predict(x_train)
save_cnn_metrics$prediction_error <- sum((predictions - y_train)^2)

save_model_hdf5(model, file=paste0("trained_CNN_", nn.train, "-",sim,".hdf5"))

save.image(paste0(, "DNN_set_s",sim,".RData"))