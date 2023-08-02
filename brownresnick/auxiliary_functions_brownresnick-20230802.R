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
## ----------------

fit_pred_CNN = function(data_x_train, data_y_train, data_x_pred, n.boot, 
                        boot.size.train, nn.test, coord){
  
  n.blocks = dim(data_x_pred)[1]
  nn = dim(data_x_pred)[2]
  
  x_train <- array_reshape(log(data_x_train), c(nrow(data_x_train), nn, nn, 1))
  y_train = data_y_train
  
  # Define a few parameters to be used in the CNN model
  kernel_size = c(3,3)
  pool_size   = c(2,2)
  relu_leak   = 0.1
  padding     = 'same'
  n_filters = c(128, 64, 32, 16, 8)
  n_units = c(64, 32, 16)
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
    layer_conv_2d(filters = n_filters[1], kernel_size = kernel_size, padding = padding, input_shape = in_dim, activation = activation) %>%
    layer_activation_leaky_relu(alpha = relu_leak) %>%
    layer_max_pooling_2d(pool_size, padding = padding)  %>%
    layer_conv_2d(filters = n_filters[2], kernel_size = kernel_size, padding = padding, activation = activation) %>%
    layer_activation_leaky_relu(alpha = relu_leak) %>%
    layer_max_pooling_2d(pool_size, padding = padding)  %>%
    layer_conv_2d(filters = n_filters[3], kernel_size = kernel_size, padding = padding, activation = activation) %>%
    layer_activation_leaky_relu(alpha = relu_leak) %>%
    layer_max_pooling_2d(pool_size, padding = padding)  %>%
    layer_conv_2d(filters = n_filters[4], kernel_size = kernel_size, padding = padding, activation = activation) %>%
    layer_activation_leaky_relu(alpha = relu_leak) %>%
    layer_max_pooling_2d(pool_size, padding = padding)  %>%
    layer_conv_2d(filters = n_filters[5], kernel_size = kernel_size, padding = padding, activation = activation) %>%
    layer_activation_leaky_relu(alpha = relu_leak) %>%
    layer_max_pooling_2d(pool_size, padding = padding)  %>%
    layer_flatten() %>%
    layer_dense(units = n_units[1], activation = activation) %>%
    layer_activation_leaky_relu(alpha = relu_leak)  %>%
    layer_dense(units = n_units[2], activation = activation) %>%
    layer_activation_leaky_relu(alpha = relu_leak) %>%
    layer_dense(units = n_units[3], activation = activation) %>%
    layer_activation_leaky_relu(alpha = relu_leak) %>%
    layer_dense(units = 2, activation = "linear")
  
  # set optimization parameters
  learning_rate = 0.002
  loss          = 'mse'    # mean squared error regression
  metrics       = 'mae'  # mean absolute error
  n_epochs      = 40
  batch_size    = 32
  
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
    validation_split = 0.1,
    verbose = 2)
  
  # Creating bootstraping samples
  y.pred.block = matrix(NA, n.blocks, 2)
  y.pred.block.orig = matrix(NA, n.blocks, 2)
  y.pred.boot.block.trainsize = array(NA, c(n.blocks, n.boot, 2))
  y.pred.boot.block.testsize = array(NA, c(n.blocks, n.boot, 2))

    ##### bootstrap samples on [1,5]
    if(boot.size.train == T){
      for(bl in 1:n.blocks){
        
        x_test <- array_reshape(log(data_x_pred[bl,,]), c(1, nn, nn, 1))
        y.pred.block[bl,] = model %>% predict(x_test)
        y_pred_orig = cbind(log2orig(data = y.pred.block[bl,1], param = "range"), 
                            log2orig(data = y.pred.block[bl,2], param = "nu"))
        
        if(y_pred_orig[1] < 0){y_pred_orig[1] = 0.01}
        if(y_pred_orig[2] < 0){y_pred_orig[2] = 0.01}
        if(y_pred_orig[2] > 2){y_pred_orig[2] = 1.99}
        
        ran = y_pred_orig[1]
        nu = y_pred_orig[2]
        vario <- function(x) ((1/ran)*(sqrt(sum(x^2))))^nu
        
        x <- y <- seq(1, nn, length = nn)
        coord_tmp <- expand.grid(x, y) 
        coord = cbind(coord_tmp$Var1, coord_tmp$Var2) 
        
        for(nb in 1:n.boot){
          boot.data.sim <- matrix(simu_specfcts(model="brownresnick",
                                                no.simu=1, 
                                                coord=coord, 
                                                vario=vario)$res, nn, nn)
          # Predicting bootstrap samples
          x_test_boot <- array_reshape(log(boot.data.sim), c(1, nn, nn, 1))
          y.pred.boot.block.trainsize[bl,nb,] = model %>% predict(x_test_boot)
          #print(nb)
        }
        
        y.pred.boot.block = y.pred.boot.block.trainsize
      }
        
        ##### bootstrap samples on [1,15]
      } else{
      x <- y <- seq(1, nn.test, length = nn.test)
      coord_tmp <- expand.grid(x, y) 
      coord = cbind(coord_tmp$Var1, coord_tmp$Var2) 
      
      for(bl in 1:n.blocks){
        
        x_test <- array_reshape(log(data_x_pred[bl,,]), c(1, nn, nn, 1))
        y.pred.block[bl,] = model %>% predict(x_test)
        y_pred_orig = cbind(log2orig(data = y.pred.block[bl,1], param = "range"), 
                            log2orig(data = y.pred.block[bl,2], param = "nu"))
        
        if(y_pred_orig[1] < 0){y_pred_orig[1] = 0.01}
        if(y_pred_orig[2] < 0){y_pred_orig[2] = 0.01}
        if(y_pred_orig[2] > 2){y_pred_orig[2] = 1.99}
        
        y.pred.block.orig[bl,] = c(y_pred_orig[1], y_pred_orig[2])
      }
        ran = mean(y.pred.block.orig[,1])
        nu = mean(y.pred.block.orig[,2])
        vario <- function(x) ((1/ran)*(sqrt(sum(x^2))))^nu
        
        for(nb in 1:n.boot){
          boot.data.sim <- matrix(simu_specfcts(model="brownresnick",
                                                no.simu=1, 
                                                coord=coord,
                                                vario=vario)$res, nn.test, nn.test)
          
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
            x_test_boot.small <- array_reshape(log(boot.data.sim.small[bl,,]), c(1, nn, nn, 1))
            y.pred.boot.block.testsize[bl,nb,] = model %>% predict(x_test_boot.small)
          }
        }
        y.pred.boot.block = y.pred.boot.block.testsize 
      }
  
  return(list(y.pred.block = y.pred.block,
              y.pred.boot.block = y.pred.boot.block))
}


## ----------------
## Bootstrap the CNN based on a consistent estimator
## ----------------

fit_pred_CNN_cons = function(data_x_train, data_y_train, data_x_pred, n.boot, 
                        boot.size.train, nn.test, coord){
  
  n.blocks = dim(data_x_pred)[1]
  nn = dim(data_x_pred)[2]
  
  x_train <- array_reshape(log(data_x_train), c(nrow(data_x_train), nn, nn, 1))
  min = apply(data_y_train, 2, min)
  max = apply(data_y_train, 2, max)
  # mean = apply(data_y_train, 2, mean)
  # sd = apply(data_y_train, 2, sd)
  y_train = t(apply(data_y_train, 1, function(x) (x - min)/(max - min)))
  # y_train = data_y_train
  
  # Define a few parameters to be used in the CNN model
  kernel_size = c(3,3)
  pool_size   = c(2,2)
  relu_leak   = 0.1
  padding     = 'same'
  n_filters = c(128, 64, 32, 16, 8)
  n_units = c(64, 32, 16)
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
    layer_conv_2d(filters = n_filters[1], kernel_size = kernel_size, padding = padding, input_shape = in_dim, activation = activation) %>%
    layer_activation_leaky_relu(alpha = relu_leak) %>%
    layer_max_pooling_2d(pool_size, padding = padding)  %>%
    layer_conv_2d(filters = n_filters[2], kernel_size = kernel_size, padding = padding, activation = activation) %>%
    layer_activation_leaky_relu(alpha = relu_leak) %>%
    layer_max_pooling_2d(pool_size, padding = padding)  %>%
    layer_conv_2d(filters = n_filters[3], kernel_size = kernel_size, padding = padding, activation = activation) %>%
    layer_activation_leaky_relu(alpha = relu_leak) %>%
    layer_max_pooling_2d(pool_size, padding = padding)  %>%
    layer_conv_2d(filters = n_filters[4], kernel_size = kernel_size, padding = padding, activation = activation) %>%
    layer_activation_leaky_relu(alpha = relu_leak) %>%
    layer_max_pooling_2d(pool_size, padding = padding)  %>%
    layer_conv_2d(filters = n_filters[5], kernel_size = kernel_size, padding = padding, activation = activation) %>%
    layer_activation_leaky_relu(alpha = relu_leak) %>%
    layer_max_pooling_2d(pool_size, padding = padding)  %>%
    layer_flatten() %>%
    layer_dense(units = n_units[1], activation = activation) %>%
    layer_activation_leaky_relu(alpha = relu_leak)  %>%
    layer_dense(units = n_units[2], activation = activation) %>%
    layer_activation_leaky_relu(alpha = relu_leak) %>%
    layer_dense(units = n_units[3], activation = activation) %>%
    layer_activation_leaky_relu(alpha = relu_leak) %>%
    layer_dense(units = 2, activation = "linear")
  
  # set optimization parameters
  learning_rate = 0.002
  loss          = 'mse'    # mean squared error regression
  metrics       = 'mae'  # mean absolute error
  n_epochs      = 40
  batch_size    = 32
  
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
    validation_split = 0.1,
    verbose = 2)
  
  # Creating bootstraping samples
  y.pred.block = matrix(NA, n.blocks, 2)
  y.pred.block.orig = matrix(NA, n.blocks, 2)
  y.pred.boot.block.trainsize = array(NA, c(n.blocks, n.boot, 2))
  y.pred.boot.block.testsize = array(NA, c(n.blocks, n.boot, 2))
  
  ## Create initial estimates
  ##### bootstrap samples on [1,5]
  if(boot.size.train == T){
    for(bl in 1:n.blocks){
      x_test <- array_reshape(log(data_x_pred[bl,,]), c(1, nn, nn, 1))
      y.pred.block[bl,] = model %>% predict(x_test)
      y.pred.block[bl,] = y.pred.block[bl,]*(max-min) + min
    }
    
    ##### bootstrap samples on [1,15]
  } else{
    x <- y <- seq(1, nn.test, length = nn.test)
    coord_tmp <- expand.grid(x, y) 
    coord = cbind(coord_tmp$Var1, coord_tmp$Var2) 
    
    for(bl in 1:n.blocks){
      x_test <- array_reshape(log(data_x_pred[bl,,]), c(1, nn, nn, 1))
      y.pred.block[bl,] = model %>% predict(x_test)
      y.pred.block[bl,] = y.pred.block[bl,]*(max-min) + min
    }
  }
  
  y_pred_orig = cbind(log2orig(data = y.pred.block[,1], param = "range"), 
                      log2orig(data = y.pred.block[,2], param = "nu"))
  parms_mean <- colMeans(y_pred_orig)
  
  if(parms_mean[1] < 0){parms_mean[1] = 0.01}
  if(parms_mean[2] < 0){parms_mean[2] = 0.01}
  if(parms_mean[2] > 2){parms_mean[2] = 1.99}
  
  ran = parms_mean[1]
  nu = parms_mean[2]
  vario <- function(x) ((1/ran)*(sqrt(sum(x^2))))^nu
  
  ##### bootstrap samples on [1,5]
  if(boot.size.train == T){
    for(bl in 1:n.blocks){
      
      x <- y <- seq(1, nn, length = nn)
      coord_tmp <- expand.grid(x, y) 
      coord = cbind(coord_tmp$Var1, coord_tmp$Var2) 
      
      # for(nb in 1:n.boot){
      #   boot.data.sim <- matrix(simu_specfcts(model="brownresnick",
      #                                         no.simu=1, 
      #                                         coord=coord, 
      #                                         vario=vario)$res, nn, nn)
      #   # Predicting bootstrap samples
      #   x_test_boot <- array_reshape(log(boot.data.sim), c(1, nn, nn, 1))
      #   y.pred.boot.block.trainsize[bl,nb,] = model %>% predict(x_test_boot)
      #   #print(nb)
      # }
      
      boot.data.sim <- simu_specfcts(model="brownresnick",
                                            no.simu=n.boot, 
                                            coord=coord, 
                                            vario=vario)$res
      # Predicting bootstrap samples
      x_test_boot <- array_reshape(log(boot.data.sim), c(n.boot, nn, nn, 1))
      y.pred.boot.block.trainsize[bl,,] = model %>% predict(x_test_boot)
      y.pred.boot.block.trainsize[bl,,] = t(apply(y.pred.boot.block.trainsize[bl,,], 1, function(x) x*(max-min) + min))
    }
    y.pred.boot.block = y.pred.boot.block.trainsize
    
    ##### bootstrap samples on [1,15]
  } else{
    x <- y <- seq(1, nn.test, length = nn.test)
    coord_tmp <- expand.grid(x, y) 
    coord = cbind(coord_tmp$Var1, coord_tmp$Var2) 
    
    for(nb in 1:n.boot){
      boot.data.sim <- matrix(simu_specfcts(model="brownresnick",
                                            no.simu=1, 
                                            coord=coord,
                                            vario=vario)$res, nn.test, nn.test)
      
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
        x_test_boot.small <- array_reshape(log(boot.data.sim.small[bl,,]), c(nb, nn, nn, 1))
        y.pred.boot.block.testsize[bl,,] = model %>% predict(x_test_boot.small)
        y.pred.boot.block.testsize[bl,,] = t(apply(y.pred.boot.block.testsize[bl,,], 1, function(x) x*(max-min) + min))
      }
    }
    y.pred.boot.block = y.pred.boot.block.testsize 
  }
  
  return(list(y.pred.block = y.pred.block,
              y.pred.boot.block = y.pred.boot.block))
}

