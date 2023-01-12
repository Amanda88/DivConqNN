library(SpatialExtremes)

# https://arxiv.org/pdf/1506.04430.pdf
# semi-vario: γ(h) = c||h||^α
# SpatialExtremes: γ(h) = (||h||/c)^α

ruta_dom = "~/Library/Mobile Documents/com~apple~CloudDocs/DivConqNN/Dombry/"

source(paste0(ruta_dom, "simu_Dombry_et_al.R"))

## simulate Brown-Resnick processes via the sprectral measure (corresponds to 
## the algorithm devised by Dieker and Mikosch, 2105) and extremal functions

n.rep = 50
n.size = 1
x <- y <- seq(0, n.size, by = 0.05)
coord_tmp <- expand.grid(x, y) 
coord = cbind(coord_tmp$Var1, coord_tmp$Var2) 

nu = 1 #0.5
ran = 2.5 #(c,α)-strong:=(1,1.5),moderate:(2.5, 1),weak:(5, 0.5)
vario <- function(x) (ran*(sqrt(sum(x^2))))^nu
#vario <- function(x) sqrt(sum(x^2))

res1  <- simu_specfcts(model="brownresnick", no.simu=n.rep, coord=coord, 
                       vario=vario)
# res2  <- simu_extrfcts(model="brownresnick", no.simu=100, coord=coord,
#                        vario=vario)

fit = fitmaxstab(res1$res, coord, "brown",
                 #weights = dist_weig, 
                 method = "L-BFGS-B")
                 #control = list(pgtol = 1e-20),
                 #start = list(range = r.init,smooth = s.init))

fit$fitted.values

data_x_mat = matrix(res1$res[1,], length(x), length(x))

image(x, y, data_x_mat, font.main = 5,
      xaxt="n",
      cex.axis = 2,
      col = hcl.colors(12, "YlOrRd", rev = TRUE))


