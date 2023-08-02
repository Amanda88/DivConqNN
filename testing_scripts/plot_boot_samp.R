## Code for plotting

zlim_theta1 = range(c(y_pred_cnn_bootblock$y.pred.boot.block[,,1]), 
                    data_y_log[1])

zlim_theta2 = range(c(y_pred_cnn_bootblock$y.pred.boot.block[,,2]), 
                    data_y_log[2])

# par(mar=c(4, 5, 0.2, 0.2), mfrow=c(3,3), oma = c(0.2, 0.2, 0.5, 1.2), mgp=c(3,1,0)) 
par(mfrow=c(2,2))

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
    
    points(data_y_log[1], 
           data_y_log[2], 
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
    
    points(data_y_log[1], 
           data_y_log[2],
           pch=4, lwd=3, cex=3)
  }
}

#dev.off()

par(mfrow=c(1,1))
par(mfrow=c(3,3))
## plots of ranges
for(b in 1:n.blocks){
  hist(theta_all_center[,(b-1)*2+1], main=b, xlab="")
}
## plots of smoothnesses
for(b in 1:n.blocks){
  hist(theta_all_center[,(b-1)*2+2], main=b, xlab="")
}

