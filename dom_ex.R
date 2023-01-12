#Examples:
 
ruta_dom = "~/Library/Mobile Documents/com~apple~CloudDocs/DivConqNN/Dombry/"
 
source(paste0(ruta_dom, "simu_Dombry_et_al.R"))

## simulate Brown-Resnick processes via the sprectral measure (corresponds to 
## the algorithm devised by Dieker and Mikosch, 2105) and extremal functions
coord <- cbind(1:5, -2:2)
vario <- function(x) sqrt(sum(x^2))
res1  <- simu_specfcts(model="brownresnick", no.simu=100, coord=coord, 
                       vario=vario)
res2  <- simu_extrfcts(model="brownresnick", no.simu=100, coord=coord, 
                       vario=vario)

## simulate extremal-t processes via extremal functions
coord <- cbind(1:5, -2:2)
corr  <- function(x) exp(-sum(x^2))
res   <- simu_extrfcts(model="extremalt", no.simu=50, dof=1.5, coord=coord, 
                       corr=corr)

## simulate multivariate logistic and negative logistic models with standard 
## Gumbel marginals via extremal functions
res1 <- simu_extrfcts(model="logistic", N=10, no.simu=20, theta=0.7, loc=0, 
                      scale=1, shape=0)
res2 <- simu_extrfcts(model="neglogistic", N=10, no.simu=20, theta=0.7, loc=0, 
                      scale=1, shape=0)

## simulate Dirichlet mixture models via extremal functions
weights <- c(0.3,0.5,0.2)
alpha <- cbind(c(1,1,1,1,1),c(1.5,1.5,1.5,1.5,1.5), c(0.8,0.8,0.8,0.8,0.8))
res <- simu_extrfcts(model="dirichlet", N=5, no.simu=250, weights=weights, 
                     alpha=alpha)
