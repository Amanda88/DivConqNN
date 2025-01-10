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
