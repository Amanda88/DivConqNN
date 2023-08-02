bootstrap_samples <- sapply(out$boot_samples, function(x) x$y.pred.boot.block)
block_coverages <- 
  sapply(1:K, function(k) {
    rowMeans(
      sapply(out$boot_samples[sim_vec], function(x){
        x$y.pred.block[k,] - 1.96*sqrt(diag(var(x$y.pred.boot.block[k,,]))) < data_y_log & 
          data_y_log < x$y.pred.block[k,] + 1.96*sqrt(diag(var(x$y.pred.boot.block[k,,])))
      } )
    )
  })

block_1 <- lapply(bootstrap_samples[sim_vec], function(x) x[k,,])
sd_1 <- sapply(block_1, function(x) sqrt(diag(var(x))))

block_estimates <- sapply(out$boot_samples, function(x) x$y.pred.block)
block_ESE <- sapply(1:K, function(k){
  apply(sapply(block_estimates[sim_vec], function(x){
    x[k,]
  }), 1, sd)
})
block_bootSE <- sapply(1:K, function(k){
  rowMeans(sapply(bootstrap_samples[sim_vec], function(x){
    apply(x[k,,], 2, sd)
  }))
})
boot_means <- lapply(1:K, function(k){
  sapply(out$boot_samples[sim_vec], function(x){
    colMeans(x$y.pred.boot.block[k,,])
  })
})
fitted_values <- lapply(1:K, function(k){
  sapply(out$boot_samples[sim_vec], function(x){
    x$y.pred.block[k,]
  })
})
par(mfrow=c(4,2))
for(k in 1:K){
  hist(boot_means[[k]][1,], main=paste0("Block ", k))
  hist(boot_means[[k]][2,], main=paste0("Block ", k)) 
}

for(k in 1:K){
  hist(fitted_values[[k]][1,], main=paste0("Block ",k))
  hist(fitted_values[[k]][2,], main=paste0("Block ",k))
}
