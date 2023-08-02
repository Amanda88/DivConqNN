ALL <- paste0("DNN_set_s",seq(1,500,1),".RData")
missing <- c()
for(a in 1:500){
  if(!(ALL[a] %in% Sys.glob("DNN_set_s*"))){
    missing <- c(missing,a)
  }
}
paste(as.character(missing), collapse=",")


ALL <- paste0("DNN_brownresnick_s",seq(1,500,1),".RData")
missing <- c()
for(a in 1:500){
  if(!(ALL[a] %in% Sys.glob("DNN_brownresnick_s*"))){
    missing <- c(missing,a)
  }
}
paste(as.character(missing), collapse=",")