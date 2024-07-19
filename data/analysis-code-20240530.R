library(ncdf4)
data_dir <- "/Users/ehector/Dropbox/Projects/Distributed-NN/data_analysis/GES_DISC_NLDAS_data/"

data <- list()
it <- 1
for(years in 1979:2023){
  data[[it]] <- list()
  for(month in 1:12){
    yy <- as.character(years)
    if(month<10) mm <- paste0("0",month) else mm <- as.character(month)
    if(years < 2011){
      # dd <- nc_open(paste0(data_dir, "HTTP_services.cgi?FILENAME=%2Fdata%2FNLDAS%2FNLDAS_FORA0125_M.002%2F",yy,"%2FNLDAS_FORA0125_M.A",yy,
      #                      mm,".002.grb&SHORTNAME=NLDAS_FORA0125_M&FORMAT=bmM0Lw&VERSION=1.02&DATASET_VERSION=002&VARIABLES=APCP,TMP&LABEL=NLDAS_FORA0125_M.A",yy,mm,".002.")) 
      dd <- nc_open(paste0(data_dir, "HTTP_services.cgi?FILENAME=%2Fdata%2FNLDAS%2FNLDAS_FORA0125_M.002%2F",yy,"%2FNLDAS_FORA0125_M.A",yy,mm,
                           ".002.grb&SHORTNAME=NLDAS_FORA0125_M&DATASET_VERSION=002&VERSION=1.02&LABEL=NLDAS_FORA0125_M.A",yy,mm,
                           ".002.grb.SUB.nc4&BBOX=25,-125,53,-67&V"))
    } else {
      # dd <- nc_open(paste0(data_dir, "HTTP_services.cgi?FILENAME=%2Fdata%2FNLDAS%2FNLDAS_FORA0125_M.002%2F",yy,"%2FNLDAS_FORA0125_M.A",yy,
      #                      mm,".002.grb&SHORTNAME=NLDAS_FORA0125_M&DATASET_VERSION=002&VERSION=1.02&FORMAT=bmM0Lw&LABEL=NLDAS_FORA0125_M.A",yy,mm,".002.grb.SUB.nc4&SERVICE"))
      dd <- nc_open(paste0(data_dir, "HTTP_services.cgi?FILENAME=%2Fdata%2FNLDAS%2FNLDAS_FORA0125_M.002%2F",yy,"%2FNLDAS_FORA0125_M.A",yy,mm,
                           ".002.grb&SHORTNAME=NLDAS_FORA0125_M&DATASET_VERSION=002&VERSION=1.02&LABEL=NLDAS_FORA0125_M.A",yy,mm,
                           ".002.grb.SUB.nc4&BBOX=25,-125,53,-67&V"))
    }
    data[[it]][[month]] <- ncvar_get(dd, "TMP") ## also "APCP
    names(data[[it]])[month] <- month
  }
  names(data)[it] <- years
  it <- it + 1
}

library(maps)
library(mapdata)
library(ggplot2)

lat <- ncvar_get(dd, "lat")
lon <- ncvar_get(dd, "lon")
# order_lat <- order(lat, decreasing=FALSE)
# order_lon <- order(lon, decreasing=FALSE)

dat_1979_jan <- data.frame(lat = c(sapply(lat, function(x) rep(x,length(lon)))), lon = rep(lon,length(lat)), 
                           temp = c(data[[1]][[1]]))
# dat_1979_jan <- dat_1979_jan[dat_1979_jan$lon > -110 & dat_1979_jan$lon < -85 & dat_1979_jan$lat > 30 & dat_1979_jan$lat < 50, ]

state <- map_data("state")
colnames(state)[which(colnames(state)=="long")] <- "lon"
colnames(state)[which(colnames(state)=="lat")] <- "lat"
# state <- state[state$lon > -110 & state$lon < -85 & state$lat > 30 & state$lat < 50, ]

# colorbar <- ggplot(data=col_data, aes(x = cut, y = y)) +
#   geom_tile(fill = used.cols, width=widths, height=1) +
#   scale_x_continuous(expand = c(0, 0), trans="sqrt", labels=scales::number_format(accuracy=1, decimal.mark=',')) +
#   scale_y_continuous(expand = c(0, 0)) +
#   labs(y = NULL, x = NULL) + theme_bw() +
#   theme(axis.text.y = element_blank(), axis.ticks.y = element_blank())
plot_1979_jan <- ggplot(dat_1979_jan, aes(x=lon, y=lat)) + 
  # geom_raster(aes(fill = temp)) +
  geom_raster(aes(fill=temp)) +
  scale_fill_gradientn(colours=c("#0000FFFF","#FFFFFFFF","#FF0000FF")) +
  geom_polygon(data=state, aes(x=lon, y=lat, group=group), fill=NA, color="black", inherit.aes=FALSE) +
  theme_void() +
  theme(axis.title.x=element_blank(), axis.text.x=element_blank(), axis.ticks.x=element_blank(),
        axis.title.y=element_blank(), axis.text.y=element_blank(), axis.ticks.y=element_blank(),
        plot.margin=unit(c(0.5,0.5,0.5,0.5), "cm")) + 
  coord_fixed(1.3)
plot_1979_jan
