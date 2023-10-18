## ----------------
## Parameters transformations
## ----------------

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

## ----------------
## Simulate Brown-Resnick processes
## ----------------
simu_samp = function(pars.sim.log, coord, nn, cov.type){
  
  params.sim.orig = cbind(log2orig(data = pars.sim.log[,1], param = "range"), 
                          log2orig(data = pars.sim.log[,2], param = "nu"))
  
  data.sim = array(NA, c(dim = nrow(pars.sim.log), nn, nn))
  
  for(ii in 1:nrow(pars.sim.log)){
    
    ran = params.sim.orig[ii, 1]
    nu = params.sim.orig[ii, 2]
    
    vario <- function(x) ((1/ran)*(sqrt(sum(x^2))))^nu
    
    res1 = simu_specfcts(model=cov.type, 
                        no.simu=1, 
                        coord=coord, 
                        vario=vario)
    
    data.sim[ii,,] <- matrix(res1$res, nn, nn)
      
    print(ii)
  }
  
  return(data.sim = data.sim )
}

## ----------------
## Fit a Brown-Resnick process to data
## ----------------

fit_BR = function(coords, data, dist_weig, n.rep.test, s.init, r.init){
  
  fit.params = matrix(NA, n.rep.test, 2)
  fit.like = rep(NA, n.rep.test)
  for(irep in 1:n.rep.test){
    fit = fitmaxstab(data[irep,], coords, "brown",
                     weights = dist_weig, 
                     method = "L-BFGS-B", 
                     #control = list(pgtol = 1e-20),
                     start = list(range = r.init,smooth = s.init))
    
    fit.like[irep] = fit$opt.value
    fit.params[irep,] = fit$param[1:2] 
  }
  
  out = list(fit.like = fit.like, fit.params = fit.params)
  return(out)
}


## ----------------
## Fit the CNN and predict test 
## Bootstrap the CNN based on a consistent estimator
## ----------------

fit_pred_CNN_cons = function(data_x_train, 
                             data_y_train, 
                             data_x_pred, 
                             n.boot, 
                             val_data,
                             boot.size.train, 
                             nn.test, 
                             coord){
  
  
  n.blocks = dim(data_x_pred)[1]
  nn = dim(data_x_pred)[2]
  
  x_train <- array_reshape(data_x_train, c(nrow(data_x_train), nn, nn, 1))
  val_data$val_x <- array_reshape(val_data$val_x, c(nrow(val_data$val_x), nn, nn, 1))
  min = apply(data_y_train, 2, min)
  max = apply(data_y_train, 2, max)
  y_train = t(apply(data_y_train, 1, function(x) (x - min)/(max - min)))
  val_data$val_y = t(apply(val_data$val_y, 1, function(x) (x - min)/(max - min)))
  
  # Define a few parameters to be used in the CNN model
  kernel_size1 = c(10,10)
  kernel_size2=c(5,5)
  kernel_size3=c(3,3)
  pool_size   = c(2,2)
  relu_leak   = 0.1
  padding     = 'same'
  n_filters = 128
  n_units = 500
  activation = 'relu'
  in_dim = c(nn, nn, 1)
  
  set.seed(2023)
  tensorflow::tf$random$set_seed(2023)
  tensorflow::tf$config$threading$set_intra_op_parallelism_threads(1L)
  tensorflow::tf$config$threading$set_inter_op_parallelism_threads(1L)
  tensorflow::tf$executing_eagerly()
  tensorflow::tf$config$set_soft_device_placement(TRUE)
  
  # Define a CNN model structure
  model <- keras_model_sequential() %>%
    layer_conv_2d(filters = n_filters, kernel_size = kernel_size1, padding = padding, input_shape = in_dim, activation = activation) %>%
    layer_activation_leaky_relu(alpha = relu_leak) %>%
    layer_max_pooling_2d(pool_size, padding = padding)  %>%
    # layer_dropout(dropout1) %>% 
    layer_conv_2d(filters = n_filters, kernel_size = kernel_size2, padding = padding, activation = activation) %>%
    layer_activation_leaky_relu(alpha = relu_leak) %>%
    layer_max_pooling_2d(pool_size, padding = padding)  %>%
    # layer_dropout(dropout2) %>% 
    layer_conv_2d(filters = n_filters, kernel_size = kernel_size3, padding = padding, activation = activation) %>%
    layer_activation_leaky_relu(alpha = relu_leak) %>%
    layer_max_pooling_2d(pool_size, padding = padding)  %>%
    # layer_dropout(dropout3) %>% 
    layer_flatten() %>%
    layer_dense(units = n_units, activation = activation) %>%
    layer_activation_leaky_relu(alpha = relu_leak) %>%
    layer_dense(units = 2, activation = "linear")
  
  # set optimization parameters
  learning_rate = 0.001
  loss          = 'mse'    # mean squared error regression
  metrics       = 'mae'  # mean absolute error
  n_epochs      = 200
  batch_size    = 100
  patience = 50
  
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
    validation_data = val_data,
    callbacks = list(callback_early_stopping(monitor = "val_loss", patience = patience, restore_best_weights = TRUE)),
    verbose = 2)
  
  # Creating bootstraping samples
  y.pred.block = matrix(NA, n.blocks, 2)
  y.pred.block.orig = matrix(NA, n.blocks, 2)
  y.pred.boot.block = array(NA, c(n.blocks, n.boot, 2))
  
  parms = matrix(NA, n.blocks, 2)
  
  ##### bootstrap samples on small blocks of domain
  if(boot.size.train == T){
    for(bl in 1:n.blocks){
      
      x_test <- array_reshape(data_x_pred[bl,,], c(1, nn, nn, 1))
      y.pred.block[bl,] = model %>% predict(x_test)
      y.pred.block[bl,] = y.pred.block[bl,]*(max-min) + min
      # y.pred.block[bl,] = y.pred.block[bl,]*sd + mean
      y_pred_orig = cbind(exp(y.pred.block[bl,1]), 
                          exp(y.pred.block[bl,2]))
      
      # ran = y_pred_orig[1]
      # var = y_pred_orig[2]
      parms[bl,1] = y_pred_orig[1]
      parms[bl,2] = y_pred_orig[2]
    }
    
    ran = mean(parms[,1])
    var = mean(parms[,2])
    
    for(bl in 1:n.blocks){  
      x <- y <- seq(1, nn, length = nn)
      coord_tmp <- expand.grid(x, y) 
      coord = cbind(coord_tmp$Var1, coord_tmp$Var2) 
      distance_small = as.matrix(dist(coord))
      Sigma = var*exp(-distance_small/ran)
      
      boot.data.sim <- MASS::mvrnorm(n.boot, mu=rep(0, nn.train^2), Sigma=Sigma)
      # Predicting bootstrap samples
      x_test_boot <- array_reshape(boot.data.sim, c(n.boot, nn, nn, 1))
      y.pred.boot.block[bl,,] = model %>% predict(x_test_boot)
      y.pred.boot.block[bl,,] = t(apply(y.pred.boot.block[bl,,], 1, function(x) x*(max-min) + min))
      #print(nb)
    }
    
    ##### bootstrap samples on full domain
  } else{
    x <- y <- seq(1, nn.test, length = nn.test)
    coord_tmp <- expand.grid(x, y) 
    coord = cbind(coord_tmp$Var1, coord_tmp$Var2) 
    distance = as.matrix(dist(coord))
    
    for(bl in 1:n.blocks){
      
      x_test <- array_reshape(data_x_pred[bl,,], c(1, nn, nn, 1))
      y.pred.block[bl,] = model %>% predict(x_test)
      y.pred.block[bl,] = y.pred.block[bl,]*(max-min) + min
      y_pred_orig = cbind(exp(y.pred.block[bl,1]), 
                          exp(y.pred.block[bl,2]))
      
      y.pred.block.orig[bl,] = c(y_pred_orig[1], y_pred_orig[2])
    }
    ran = mean(y.pred.block.orig[,1])
    var = mean(y.pred.block.orig[,2])
    
    Sigma = var*exp(-distance/ran)
    
    for(nb in 1:n.boot){
      boot.data.sim <- MASS::mvrnorm(1, mu=rep(0, nn.test^2), Sigma=Sigma)
      
      boot.data.sim.small = array(NA, dim=c((nn.test/nn)^2, nn, nn))
      id = 0
      for(i in 1:(nn.test/nn)){
        for(j in 1:(nn.test/nn)){
          id = id + 1
          xc = (nn*(i-1)+1):(nn*i)
          yc = (nn*(j-1)+1):(nn*j)
          boot.data.sim.small[id,,] = boot.data.sim[xc,yc]
        }
      }
      
      # Predicting bootstrap sample 
      for(bl in 1:n.blocks){
        x_test_boot.small <- array_reshape(boot.data.sim.small[bl,,], c(1, nn, nn, 1))
        y.pred.boot.block[bl,nb,] = model %>% predict(x_test_boot.small)
        y.pred.boot.block[bl,nb,] = y.pred.boot.block[bl,nb,]*(max-min) + min
      }
    }
  }
  
  return(list(y.pred.block = y.pred.block,
              y.pred.boot.block = y.pred.boot.block))
}
