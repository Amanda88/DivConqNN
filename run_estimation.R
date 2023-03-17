library(SpatialExtremes)
library(reticulate)
library(dplyr)
library(keras)
library(corrplot)

# Take a square grid of d=50x50=2500 sites
# Split it into d_k=5x5=25 (non-overlapping) square sub-grids 
# train a NN on a 5x5 sub-grid to estimate the 2 parameters (smoothness and range) from a stationary isotropic max-stable process with just n=1 replicate
# Apply the NN to all the K=10x10=100 sub-grids to get parameter estimates \theta_k, k=1,...,K
# Simulate B=500 (say) bootstrap replicates based on the fitted model for each of the K=100 sub-grids, and re-estimate the parameters to get \theta_{kb}, b=1,...,B, k=1,...,K
# From the bootstrap samples \theta_{kb}, estimate the sample variance-covariance matrix, V, of \theta_{1:K}=(\theta_1,...,\theta_K)^T
# Combine parameter estimates together using the formula \theta_c = \theta_{1:K}^T*V^{-1}*\theta_{1:K}


#ruta = "~/Library/Mobile Documents/com~apple~CloudDocs/DivConqNN/"
ruta = "/Users/alenzi/Library/Mobile Documents/com~apple~CloudDocs/DivConqNN/"
ruta_save = "/Users/alenzi/Library/Mobile Documents/com~apple~CloudDocs/DivConqNN/data/"


source(paste0(ruta, "Dombry/simu_Dombry_et_al.R"))
source(paste0(ruta, "auxiliary_functions.R"))

# set variables 
#n.rep.test = 2
nn.test = 15 
n.size.test = nn.test#nn.test#1#nn.test - 1
nb = 1000

x.test <- y.test <- seq(1, n.size.test, length = nn.test)
coord_tmp <- expand.grid(x.test, y.test) 
coord_test = cbind(coord_tmp$Var1, coord_tmp$Var2) 

range_test = 10#0.5#0.6#3
smooth_test = 1

data_y = c(range_test, smooth_test)
data_y_log = c(orig2log(param = "range", data=range_test),
               orig2log(param="nu", data=smooth_test))

# simulate testing data and plotting
vario <- function(x) ((1/range_test)*(sqrt(sum(x^2))))^smooth_test

data_x_test = simu_specfcts(model="brownresnick", 
                            no.simu=1, 
                            coord=coord_test, 
                            vario=vario)

data_x_test_mat <- matrix(data_x_test$res, nn.test, nn.test)

# png(paste0(ruta,
#            "plots/datatest_BR_1to15_15grid_9blocks_r05_s1.png"),
#     width = 900, height = 800)

image(x.test, y.test, data_x_test_mat, 
      font.main = 5,
      cex.axis = 2,
      xlab = "", ylab="",
      col = hcl.colors(12, "YlOrRd", rev = TRUE))


#dev.off()

nn.train = 5
data_x_test_mat_small = array(NA, dim=c((nn.test/nn.train)^2, nn.train, nn.train))
n.blocks = (nn.test/nn.train)^2

id = 0
for(i in 1:(nn.test/nn.train)){
  for(j in 1:(nn.test/nn.train)){
    
    id = id + 1
    xc = (nn.train*(i-1)+1):(nn.train*i)
    yc = (nn.train*(j-1)+1):(nn.train*j)
    
    data_x_test_mat_small[id,,] = data_x_test_mat[xc,yc]
  }
}

# need to fix scale all the same and order of plots 
# par(mar=c(2, 3, 1, 1.2), mfrow=c(3,3), oma = c(1, 1, 0.5, 0.2)) 
# for(ii in 1:9){
#   data_x_mat <- data_x_test_mat_small[ii,,]
# 
#   if (sum(ii == c(1,4)) > 0){
#     image(x, y, data_x_mat, font.main = 5,
#           xaxt="n",
#           cex.axis = 2,
#           col = hcl.colors(12, "YlOrRd", rev = TRUE))
# 
#   } else if (sum(ii == c(8,9)) > 0){
#     image(x, y, data_x_mat, font.main = 5,
#           yaxt="n",
#           cex.axis = 2,
#           col = hcl.colors(12, "YlOrRd", rev = TRUE))
# 
#   } else if (ii == 7){
#     image(x, y, data_x_mat, font.main = 5,
#           cex.axis = 2,
#           col = hcl.colors(12, "YlOrRd", rev = TRUE))
#   } else
#     image(x, y, data_x_mat, font.main = 5,
#           yaxt="n", xaxt="n",
#           col = hcl.colors(12, "YlOrRd", rev = TRUE))
# 
# }

# Simulate training data for the CNN in a large neighborhood of the truth
n_train = 2000#500#2000
range.log = orig2log(param = "range", data = c(8, 12)) # +- 2 from the truth
nu.log = orig2log(param = "nu", data = c(0.1, 1.9))  # +- 0.5 from the truth

params_train_log = matrix(NA, n_train, 2)
params_train_log[,1] = runif(n_train, range.log[1], range.log[2]) 
params_train_log[,2] = runif(n_train, nu.log[1], nu.log[2]) 

nn.train = 5 
n.size.train = nn.train #1#nn.train#1#nn.train - 1
x <- y <- seq(1, n.size.train, length = nn.train)
coord_tmp <- expand.grid(x, y) 
coord_train = cbind(coord_tmp$Var1, coord_tmp$Var2) 

data_x <- simu_samp(pars.sim.log = params_train_log, 
                    nn = nn.train, 
                    coord = coord_train, 
                    cov.type="brownresnick")

# image(x, y, data_x[2,,],
#       font.main = 5,
#       xaxt="n",
#       cex.axis = 2,
#       col = hcl.colors(12, "YlOrRd", rev = TRUE))


###### bootstrap samples on [1,5]

# Train the CNN and obtain prediction
y_pred_cnn_bootblock = fit_pred_CNN(data_x_train = data_x,
                          boot.size.train = T,
                          nn.test = nn.test,
                          n.boot = nb,
                          data_y_train = params_train_log,
                          data_x_pred = data_x_test_mat_small)
# boxplot(t(y.pred.boot.block[,,1]))
# abline(h=data_y_log[1], col=2)
# boxplot(t(y.pred.boot.block[,,2]))
# abline(h=data_y_log[2], col=2)

# save(y_pred_cnn_bootblock, file=paste0(ruta_save, "pred_cnn_bootblock_ntrain=",n_train,"_nboot=",nb,
#                                        "_sizetest=",nn.test,"_sizetrain=",nn.train,
#                                        "_range=",range_test,"_smooth=",smooth_test,".Rdata"))

zlim_theta1 = range(c(y_pred_cnn_bootblock$y.pred.block[,1]), 
                    c(y_pred_cnn_bootblock$y.pred.boot.block[,,1]), 
                    data_y_log[1])
zlim_theta2 = range(c(y_pred_cnn_bootblock$y.pred.block[,2]), 
                    c(y_pred_cnn_bootblock$y.pred.boot.block[,,2]), 
                    data_y_log[2])

# png(paste0(ruta_plot,
#            "scatterplot_transplot_BR_-1to1_15grid_smooth010to190_range010to30_9blocks_100B_2ktrain_r06_s1.png"),
#     width = 1405, height = 1094)

par(mar=c(4, 5, 0.2, 0.2), mfrow=c(3,3), oma = c(0.2, 0.2, 1.5, 1.2), mgp=c(3,1,0)) 

for(ibl in 1:n.blocks){
  
  if (sum(ibl == c(1,4)) > 0){
  plot(y_pred_cnn_bootblock$y.pred.boot.block[ibl,,1], 
       y_pred_cnn_bootblock$y.pred.boot.block[ibl,,2], 
       pch=20, col=3, lwd=2, #axes = F,
       cex.lab = 2.5,
       xlim =zlim_theta1,
       ylim= zlim_theta2,
       cex.axis=2,
       #xaxt="n", yaxt="n",
       xlab = "", 
       ylab=expression(theta[2]))
  
  points(y_pred_cnn_bootblock$y.pred.block[ibl,1], 
         y_pred_cnn_bootblock$y.pred.block[ibl,2],  
         pch=3, lwd=3, col=2, cex=3)
  
  points(data_y_log[1], 
         data_y_log[2],
         pch=4, lwd=3, cex=3)
  }
  
  else if(sum(ibl == c(8,9)) > 0){
    plot(y_pred_cnn_bootblock$y.pred.boot.block[ibl,,1], 
         y_pred_cnn_bootblock$y.pred.boot.block[ibl,,2], 
         pch=20, col=3, lwd=2, #axes = F,
         cex.lab = 2.5,
         xlim =zlim_theta1,
         ylim= zlim_theta2,
         cex.axis=2,
         #xaxt="n", yaxt="n",
         ylab = "", 
         xlab=expression(theta[1]))
    
    points(y_pred_cnn_bootblock$y.pred.block[ibl,1], 
           y_pred_cnn_bootblock$y.pred.block[ibl,2],  
           pch=3, lwd=3, col=2, cex=3)
    
    points(data_y_log[1], 
           data_y_log[2],
           pch=4, lwd=3, cex=3)
  }
  
  else if(ibl == 7){
    plot(y_pred_cnn_bootblock$y.pred.boot.block[ibl,,1], 
         y_pred_cnn_bootblock$y.pred.boot.block[ibl,,2], 
         pch=20, col=3, lwd=2, #axes = F,
         cex.lab = 2.5,
         xlim =zlim_theta1,
         ylim= zlim_theta2,
         cex.axis=2,
         #xaxt="n", yaxt="n",
         ylab = expression(theta[2]), 
         xlab=expression(theta[1]))
    
    points(y_pred_cnn_bootblock$y.pred.block[ibl,1], 
           y_pred_cnn_bootblock$y.pred.block[ibl,2],  
           pch=3, lwd=3, col=2, cex=3)
    
    points(data_y_log[1], data_y_log[2],
           pch=4, lwd=3, cex=3)
  } else{ 
    plot(y_pred_cnn_bootblock$y.pred.boot.block[ibl,,1], 
         y_pred_cnn_bootblock$y.pred.boot.block[ibl,,2], 
         pch=20, col=3, lwd=2, #axes = F,
         cex.lab = 2.5,
         xlim = zlim_theta1,
         ylim = zlim_theta2,
         cex.axis=2,
         #xaxt="n", yaxt="n",
         ylab = "", xlab="")
    
    points(y_pred_cnn_bootblock$y.pred.block[ibl,1], 
           y_pred_cnn_bootblock$y.pred.block[ibl,2],  
           pch=3, lwd=3, col=2, cex=3)
    
    points(data_y_log[1], 
           data_y_log[2],
           pch=4, lwd=3, cex=3)
  }
}

varcov_theta1 = round(cov(t(y_pred_cnn_bootblock$y.pred.boot.block[,,1])), 3)
cor_theta1 = round(cor(t(y_pred_cnn_bootblock$y.pred.boot.block[,,1])), 3)
cor_theta1

# corrplot(cor(t(y_pred_cnn_bootblock$y.pred.boot.block[,,1])), 
#          method = "color", 
#          addCoef.col="black", 
#          order = "AOE")

varcov_theta2 = round(cov(t(y_pred_cnn_bootblock$y.pred.boot.block[,,2])), 3)
cor_theta2 = round(cor(t(y_pred_cnn_bootblock$y.pred.boot.block[,,2])), 3)
cor_theta2

# corrplot(cor(t(y_pred_cnn_bootblock$y.pred.boot.block[,,2])), 
#          method = "color", 
#          addCoef.col="black", 
#          order = "AOE")


#####
###### bootstrap samples on [1,15] - change code to get only one parameter to simulate - use the average of all windows
######
y_pred_cnn_boottest = fit_pred_CNN(data_x_train = data_x,
                                   boot.size.train = F,
                                   nn.test = nn.test,
                                   n.boot = nb,
                                   data_y_train = params_train_log,
                                   data_x_pred = data_x_test_mat_small)

zlim_theta1 = range(c(y_pred_cnn_boottest$y.pred.block[,1]), 
                    c(y_pred_cnn_boottest$y.pred.boot.block[,,1]), 
                    data_y_log[1])

zlim_theta2 = range(c(y_pred_cnn_boottest$y.pred.block[,2]), 
                    c(y_pred_cnn_boottest$y.pred.boot.block[,,2]), 
                    data_y_log[2])



# png(paste0(ruta_plot,
#            "scatterplot_transplot_BR_-1to1_15grid_smooth010to190_range010to30_9blocks_100B_2ktrain_r06_s1.png"),
#     width = 1405, height = 1094)

par(mar=c(4, 5, 0.2, 0.2), mfrow=c(3,3), oma = c(0.2, 0.2, 0.5, 1.2), mgp=c(3,1,0)) 

for(ibl in 1:n.blocks){
  
  if (sum(ibl == c(1,4)) > 0){
    plot(y_pred_cnn_boottest$y.pred.boot.block[ibl,,1], 
         y_pred_cnn_boottest$y.pred.boot.block[ibl,,2], 
         pch=20, col=3, lwd=2, #axes = F,
         cex.lab = 2.5,
         xlim =zlim_theta1,
         ylim= zlim_theta2,
         cex.axis=2,
         #xaxt="n", yaxt="n",
         xlab = "", 
         ylab=expression(theta[2]))
    
    points(y_pred_cnn_boottest$y.pred.block[ibl,1], 
           y_pred_cnn_boottest$y.pred.block[ibl,2],  
           pch=3, lwd=3, col=2, cex=3)
    
    points(data_y_log[1], 
           data_y_log[2],
           pch=4, lwd=3, cex=3)
  }
  
  else if(sum(ibl == c(8,9)) > 0){
    plot(y_pred_cnn_boottest$y.pred.boot.block[ibl,,1], 
         y_pred_cnn_boottest$y.pred.boot.block[ibl,,2], 
         pch=20, col=3, lwd=2, #axes = F,
         cex.lab = 2.5,
         xlim =zlim_theta1,
         ylim= zlim_theta2,
         cex.axis=2,
         #xaxt="n", yaxt="n",
         ylab = "", 
         xlab=expression(theta[1]))
    
    points(y_pred_cnn_boottest$y.pred.block[ibl,1], 
           y_pred_cnn_boottest$y.pred.block[ibl,2],  
           pch=3, lwd=3, col=2, cex=3)
    
    points(data_y_log[1], 
           data_y_log[2],
           pch=4, lwd=3, cex=3)
  }
  
  else if(ibl == 7){
    plot(y_pred_cnn_boottest$y.pred.boot.block[ibl,,1], 
         y_pred_cnn_boottest$y.pred.boot.block[ibl,,2], 
         pch=20, col=3, lwd=2, #axes = F,
         cex.lab = 2.5,
         xlim =zlim_theta1,
         ylim= zlim_theta2,
         cex.axis=2,
         #xaxt="n", yaxt="n",
         ylab = expression(theta[2]), 
         xlab=expression(theta[1]))
    
    points(y_pred_cnn_boottest$y.pred.block[ibl,1], 
           y_pred_cnn_boottest$y.pred.block[ibl,2],  
           pch=3, lwd=3, col=2, cex=3)
    
    points(data_y_log[1], 
           data_y_log[2],
           pch=4, lwd=3, cex=3)
  } else{ 
    plot(y_pred_cnn_boottest$y.pred.boot.block[ibl,,1], 
         y_pred_cnn_boottest$y.pred.boot.block[ibl,,2], 
         pch=20, col=3, lwd=2, #axes = F,
         cex.lab = 2.5,
         xlim = zlim_theta1,
         ylim = zlim_theta2,
         cex.axis=2,
         #xaxt="n", yaxt="n",
         ylab = "", xlab="")
    
    points(y_pred_cnn_boottest$y.pred.block[ibl,1], 
           y_pred_cnn_boottest$y.pred.block[ibl,2],  
           pch=3, lwd=3, col=2, cex=3)
    
    points(data_y_log[1], 
           data_y_log[2],
           pch=4, lwd=3, cex=3)
  }
}

#dev.off()


boottest_varcov_theta1 = round(cov(t(y_pred_cnn_boottest$y.pred.boot.block[,,1])), 3)
boottest_cor_theta1 = round(cor(t(y_pred_cnn_boottest$y.pred.boot.block[,,1])), 3)
boottest_cor_theta1

# corrplot(cor(t(y_pred_cnn_boottest$y.pred.boot.block[,,1])), 
#          method = "color", 
#          addCoef.col="black", 
#          order = "AOE")

boottest_varcov_theta2 = round(cov(t(y_pred_cnn_boottest$y.pred.boot.block[,,2])), 3)
boottest_cor_theta2 = round(cor(t(y_pred_cnn_boottest$y.pred.boot.block[,,2])), 3)
boottest_cor_theta2

# corrplot(cor(t(y_pred_cnn_boottest$y.pred.boot.block[,,2])), 
#          method = "color", 
#          addCoef.col="black", 
#          order = "AOE")


#cormat_BR_smooth010to190_range010to20_9blocks_100B_2ktrain_r03_s1_theta1
#estcomb_theta1 = y_pred_cnn$y.pred.block[,1] %*% varcov_theta1 %*% y_pred_cnn$y.pred.block[,1]
#estcomb_theta2 = y_pred_cnn$y.pred.block[,2] %*% varcov_theta2 %*% y_pred_cnn$y.pred.block[,2]

# From the bootstrap samples \theta_{kb}, estimate the sample variance-covariance matrix, V, of \theta_{1:K}=(\theta_1,...,\theta_K)^T
# Combine parameter estimates together using the formula \theta_c = \theta_{1:K}^T*V^{-1}*\theta_{1:K}

#par(mar=c(4, 4, 0.2, 0.2), mfrow=c(4,4), oma = c(0.2, 0.2, 1.5, 1.2))

zlim_theta1 = range(c(y_pred_cnn_boottest$y.pred.block[,1]), 
                    c(y_pred_cnn_boottest$y.pred.boot.block[,,1]), 
                    c(y_pred_cnn_bootblock$y.pred.block[,1]), 
                    c(y_pred_cnn_bootblock$y.pred.boot.block[,,1]), 
                    data_y_log[1])

zlim_theta2 = range(c(y_pred_cnn_boottest$y.pred.block[,2]), 
                    c(y_pred_cnn_boottest$y.pred.boot.block[,,2]), 
                    c(y_pred_cnn_bootblock$y.pred.block[,2]), 
                    c(y_pred_cnn_bootblock$y.pred.boot.block[,,2]), 
                    data_y_log[2])

par(mar=c(4, 5, 0.2, 0.2), mfrow=c(3,3), oma = c(0.2, 0.2, 0.5, 1.2), mgp=c(3,1,0)) 

for(ibl in 1:n.blocks){
  
  if (sum(ibl == c(1,4)) > 0){
    
    plot(y_pred_cnn_boottest$y.pred.boot.block[ibl,,1], 
         y_pred_cnn_boottest$y.pred.boot.block[ibl,,2], 
         pch=20, col=3, lwd=2, #axes = F,
         cex.lab = 2.5,
         xlim =zlim_theta1,
         ylim= zlim_theta2,
         cex.axis=2,
         #xaxt="n", yaxt="n",
         xlab = "", 
         ylab=expression(theta[2]))
    
    points(y_pred_cnn_bootblock$y.pred.boot.block[ibl,,1], 
           y_pred_cnn_bootblock$y.pred.boot.block[ibl,,2], 
           col = rgb(red = 0.5, green = 0, blue = 0.5, alpha = 0.1),
           pch=3, lwd=3, cex=3)
    
    # points(y_pred_cnn_boottest$y.pred.block[ibl,1], 
    #        y_pred_cnn_boottest$y.pred.block[ibl,2],  
    #        pch=3, lwd=3, col=2, cex=3)
    
    points(data_y_log[1], 
           data_y_log[2],
           pch=4, lwd=3, cex=3)
  }
  
  else if(sum(ibl == c(8,9)) > 0){
    plot(y_pred_cnn_boottest$y.pred.boot.block[ibl,,1], 
         y_pred_cnn_boottest$y.pred.boot.block[ibl,,2], 
         pch=20, col=3, lwd=2, #axes = F,
         cex.lab = 2.5,
         xlim =zlim_theta1,
         ylim= zlim_theta2,
         cex.axis=2,
         #xaxt="n", yaxt="n",
         ylab = "", 
         xlab=expression(theta[1]))
    
    points(y_pred_cnn_bootblock$y.pred.boot.block[ibl,,1], 
           y_pred_cnn_bootblock$y.pred.boot.block[ibl,,2], 
           col = rgb(red = 0.5, green = 0, blue = 0.5, alpha = 0.1),
           pch=3, lwd=3, cex=3)
    
    # points(y_pred_cnn_boottest$y.pred.block[ibl,1], 
    #        y_pred_cnn_boottest$y.pred.block[ibl,2],  
    #        pch=3, lwd=3, col=2, cex=3)
    
    points(data_y_log[1], 
           data_y_log[2],
           pch=4, lwd=3, cex=3)
  }
  
  else if(ibl == 7){
    plot(y_pred_cnn_boottest$y.pred.boot.block[ibl,,1], 
         y_pred_cnn_boottest$y.pred.boot.block[ibl,,2], 
         pch=20, col=3, lwd=2, #axes = F,
         cex.lab = 2.5,
         xlim =zlim_theta1,
         ylim= zlim_theta2,
         cex.axis=2,
         #xaxt="n", yaxt="n",
         ylab = expression(theta[2]), 
         xlab=expression(theta[1]))
    
    points(y_pred_cnn_bootblock$y.pred.boot.block[ibl,,1], 
           y_pred_cnn_bootblock$y.pred.boot.block[ibl,,2], 
           col = rgb(red = 0.5, green = 0, blue = 0.5, alpha = 0.1),
           pch=3, lwd=3, cex=3)
    
    # points(y_pred_cnn_boottest$y.pred.block[ibl,1], 
    #        y_pred_cnn_boottest$y.pred.block[ibl,2],  
    #        pch=3, lwd=3, col=2, cex=3)
    
    points(data_y_log[1], 
           data_y_log[2], 
           pch=4, lwd=3, cex=3)
  } else{ 
    plot(y_pred_cnn_boottest$y.pred.boot.block[ibl,,1], 
         y_pred_cnn_boottest$y.pred.boot.block[ibl,,2], 
         pch=20, col=3, lwd=2, #axes = F,
         cex.lab = 2.5,
         xlim = zlim_theta1,
         ylim = zlim_theta2,
         cex.axis=2,
         #xaxt="n", yaxt="n",
         ylab = "", xlab="")
    
    points(y_pred_cnn_bootblock$y.pred.boot.block[ibl,,1], 
           y_pred_cnn_bootblock$y.pred.boot.block[ibl,,2], 
           col = rgb(red = 0.5, green = 0, blue = 0.5, alpha = 0.1),
           pch=3, lwd=3, cex=3)
    
    # points(y_pred_cnn_boottest$y.pred.block[ibl,1], 
    #        y_pred_cnn_boottest$y.pred.block[ibl,2],  
    #        pch=3, lwd=3, col=2, cex=3)
    
    points(data_y_log[1], 
           data_y_log[2],
           pch=4, lwd=3, cex=3)
  }
}

#dev.off()



