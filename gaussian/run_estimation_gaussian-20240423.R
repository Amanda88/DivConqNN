# library(reticulate)
# library(dplyr)
library(keras)

# source("auxiliary_functions_gaussian-20240202.R")

sim <- as.numeric(Sys.getenv('LSB_JOBINDEX'))
set.seed(sim)

# set variables 
## nn.test = 20 # test data grid size
## n.size.test = nn.test # test data grid length

range_test = 1 # true range -- small range==no spatial dependence
variance_test = 1 # true variance

nn.train = 10 # grid size of small block
## n.blocks = (nn.test/nn.train)^2  # number of blocks

n_train = 70 # number of training samples for the CNN - change for faster tests
n_train_rep = 1 # number of repetitions of training samples for the CNN - change for faster tests
n.boot = 10000 # number of bootsrapping samples

boot.size.train = T # - change to F to bootstrap on nn.test size

##-----------------------------------------------
# simulate testing data on nn.test (big window)
##-----------------------------------------------
## x.test <- y.test <- seq(1, n.size.test, length = nn.test)
## coord_test <- expand.grid(x.test, y.test)
## locs_test = array_reshape(t(coord_test), c(2, nn.test, nn.test))

## data_y = c(range_test, variance_test)

## Sigma = variance_test*exp(-as.matrix(dist(coord_test))/range_test)
## data_x_test = MASS::mvrnorm(n=1, mu=rep(0,nn.test^2), Sigma=Sigma)
## data_x_test_mat = matrix(data_x_test, nn.test, nn.test)

##-----------------------------------------------
# Creating blocks of size nn.train from test data (blocks)
##-----------------------------------------------
## data_x_pred = array(NA, dim=c((nn.test/nn.train)^2, nn.train, nn.train))
## locs_test_mat_small = array(NA, dim=c((nn.test/nn.train)^2, nn.train^2, 2))
## 
## id = 0
## for(i in 1:(nn.test/nn.train)){
##  for(j in 1:(nn.test/nn.train)){
##     
##    id = id + 1
##     xc = (nn.train*(i-1)+1):(nn.train*i)
##     yc = (nn.train*(j-1)+1):(nn.train*j)
##     
##     data_x_pred[id,,] = data_x_test_mat[xc,yc]
##     locs_test_mat_small[id,,] = t(array_reshape(locs_test[,xc,yc], c(2,nn.train^2)))
##   }
## }
coord_train =as.matrix(expand.grid(1:nn.train, 1:nn.train))## locs_test_mat_small[1,,]

##-----------------------------------------------
# Simulate training data for the CNN in a large neighborhood of the truth
##-----------------------------------------------
data_y_train = as.matrix(expand.grid((seq(log(range_test)-0.7, log(range_test)+0.7, length.out=n_train)),
                                     (seq(log(variance_test)-0.7, log(variance_test)+0.7, length.out=n_train) )) )
permute_data = sample(1:(n_train^2), n_train^2, replace=FALSE)
data_y_train = data_y_train[permute_data,]
distance = as.matrix(dist(coord_train))
data_x_train = t(apply(data_y_train, 1, function(x) {
  MASS::mvrnorm(1, mu=rep(0, nn.train^2), Sigma=exp(x[2])*exp(-distance/exp(x[1]))) 
}))

##-----------------------------------------------
# Simulate validation data for the CNN
##-----------------------------------------------

data_y_val = as.matrix(expand.grid((seq(log(range_test)-0.7, log(range_test)+0.7, length.out=16)),
                                       (seq(log(variance_test)-0.7, log(variance_test)+0.7, length.out=16) )) )
permute_val = sample(1:(16^2), 16^2, replace=FALSE)
data_y_val = data_y_val[permute_val,]
distance = as.matrix(dist(coord_train))
data_x_val = t(apply(data_y_val, 1, function(x) {
  MASS::mvrnorm(1, mu=rep(0, nn.train^2), Sigma=exp(x[2])*exp(-distance/exp(x[1]))) 
}))
val_data = list(val_x=data_x_val, val_y=data_y_val)

##-----------------------------------------------
# Train the CNN and obtain prediction
##-----------------------------------------------

if(boot.size.train) coord = coord_train
## if(!boot.size.train) coord = coord_test

##  y_pred_cnn_bootblock = fit_pred_CNN_gauss_cons(
##    data_x_train = data_x_train, data_y_train = data_y_train, data_x_pred = data_x_pred, val_data = val_data, 
##    n.blocks = n.blocks, n.boot = n.boot, boot.size.train = boot.size.train, nn.test = nn.test, 
##    nn.train = nn.train, coord = coord)

data_x_train[data_x_train>0] <- sqrt(data_x_train[data_x_train>0])
data_x_train[data_x_train<0] <- -sqrt(-data_x_train[data_x_train<0])

## data_x_pred[data_x_pred>0] <- sqrt(data_x_pred[data_x_pred>0])
## data_x_pred[data_x_pred<0] <- -sqrt(-data_x_pred[data_x_pred<0])

val_data$val_x[val_data$val_x>0] <- sqrt(val_data$val_x[val_data$val_x>0])
val_data$val_x[val_data$val_x<0] <- -sqrt(-val_data$val_x[val_data$val_x<0])

x_train = array_reshape(data_x_train, c(nrow(data_x_train), nn.train, nn.train, 1))
val_data$val_x = array_reshape(val_data$val_x, c(nrow(val_data$val_x), nn.train, nn.train, 1))

min = apply(data_y_train, 2, min)
max = apply(data_y_train, 2, max)
y_train = t(apply(data_y_train, 1, function(x) (x - min)/(max - min)))
val_data$val_y = t(apply(val_data$val_y, 1, function(x) (x - min)/(max - min)))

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
model = keras_model_sequential() %>% layer_conv_2d(filters = n_filters, 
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

save_model_hdf5(model, file=paste0("/rs1/researchers/e/ehector/gaussian-DNNs/trained_CNN_", nn.train, "-",sim,".hdf5"))

save.image(paste0("DNN_set_s",sim,".RData"))

