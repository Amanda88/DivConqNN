 library(ggplot2)

 data <- ncdf4::nc_open("nclimgrid_tmax.nc")
precip <- ncdf4::ncvar_get(data, "tmax")

dimnames <- ncdf4.helpers::nc.get.dim.names(data, "tmax")
lat <- ncdf4::ncvar_get(data, "lat")
lon <- ncdf4::ncvar_get(data, "lon")
n_lat <- length(lat)
n_lon <- length(lon)

time <- ncdf4.helpers::nc.get.time.series(data, "tmax") ## days since 1800-01-01 00:00:00
time <- time[1:(length(time)-8)] ## Remove the year 2024
precip <- precip[,,-c(1549:1556)]

precip_max <- array(NA, c(n_lon, n_lat, 129))
for(i in 1:n_lon){
  print(i)
  for(j in 1:n_lat){
    precip_max[i,j,] <- apply(matrix(precip[i,j,], nrow=12), 2, function(x) {
      if(sum(!is.na(x))==0) return(NA)
      else return(max(x, na.rm=T))
    })
  }
}

state <- map_data("state")
colnames(state)[which(colnames(state)=="long")] <- "lon"
colnames(state)[which(colnames(state)=="lat")] <- "lat"

new_data_frame <- data.frame(lon=rep(rep(lon,n_lat),129), lat=rep(c(sapply(lat, function(x) rep(x,n_lon))),129), 
                             year = c(sapply(1895:2023, function(y) rep(y,n_lat*n_lon))),
                             tmax=c(sapply(129, function(i) c(precip_max[,,i]))) )
new_data_frame_subset <- new_data_frame[new_data_frame$lat >= 35 & new_data_frame$lat <= 44 & 
                                          new_data_frame$lon >= -110 & new_data_frame$lon <= -90,]
rownames(new_data_frame_subset) <- NULL

plot_1 <- ggplot(new_data_frame_subset[new_data_frame_subset$year==1895,], aes(x=lon, y=lat)) + 
  geom_tile(aes(fill=tmax)) +
  scale_fill_gradientn(colours=c("#0000FFFF","#FFFFFFFF","#FF0000FF")) +
  geom_polygon(data=state, aes(x=lon, y=lat, group=group), fill=NA, color="black", inherit.aes=FALSE) +
  theme_void() +
  theme(axis.title.x=element_blank(), axis.text.x=element_blank(), axis.ticks.x=element_blank(),
        axis.title.y=element_blank(), axis.text.y=element_blank(), axis.ticks.y=element_blank(),
        plot.margin=unit(c(0.5,0.5,0.5,0.5), "cm")) + 
  coord_fixed(1.3)
plot_1

data.table::fwrite(new_data_frame_subset, file="max_monthly_tmax")
