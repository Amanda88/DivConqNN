library(ncdf4)
library(fields)
library(SpatialExtremes)
library(ggplot2)
library(ismev)
library(dplyr)

max_monthly_tmax <- read.csv("max_monthly_tmax")

##### Fit GEV to data

datatest = t(matrix(max_monthly_tmax$tmax, 32400, 129))

coordtmp = max_monthly_tmax[max_monthly_tmax$year==1895,1:2]

coordtest = cbind(coordtmp$lon, coordtmp$lat)
colnames(coordtest) <- c("lon", "lat")

loc.form <- y ~ lat
scale.form <- y ~ lon + lat
shape.form <- y ~ 1
shape.form2 <- y ~ lon
shape.form3 <- y ~ lon + lat

M1 <- fitspatgev(datatest, coordtest, loc.form, scale.form, shape.form)
M2 <- fitspatgev(datatest, coordtest, loc.form, scale.form, shape.form2)
M3 <- fitspatgev(datatest, coordtest, loc.form, scale.form, shape.form3)

anova(M1, M2)
anova(M0, M2) # select best -> M2
anova(M2, M3)


  ###### Transform to Frechet scale pointwise
  
  transform_frechet = function(data_gev, loc_gev, scale_gev, shape_gev){
    nn = dim(data_gev)[1]
    Tmax_frechet = array(NA, dim=c(nn, nn, dim(data_gev)[3]))
    
    for(i in 1:nn){
      for(j in 1:nn){
        
        loc_gev = coordtest[,2]*M2$coeff[1]
        scale_gev = coordtest[,2]*M2$coeff[1]
        shape_gev = coordtest[,2]*M2$coeff[1]
        
        Tmax_frechet[i,j,] = gev2frech(data_gev[i,j,],
                                       loc = loc_gev, 
                                       scale = scale_gev, 
                                       shape = shape_gev)
      }
    }
    
    return(Tmax_frechet = Tmax_frechet)
  }

Tmax_frechet = transform_frechet(data_gev = data_max_year,
                                 loc_gev = gev_fit_all$gev_all_loc,
                                 scale_gev = gev_fit_all$gev_all_scale, 
                                 shape_gev = gev_fit_all$gev_all_shape)

save(Tmax_frechet, file = paste0("Tmax_frechet_yearly.Rdata"))
