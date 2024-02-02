args <- commandArgs(TRUE)
for (arg in args) {
  eval(parse(text = arg))
  # print(arg)
}
rm(arg, args)

sim = id
print(sim)

library(SpatialExtremes)
library(reticulate)
library(dplyr)
library(keras)

source("simu_Dombry_et_al.R")
source("auxiliary_functions_brownresnick-20231113_em.R")

save_dir = "/exports/csce/eddie/maths/groups/ResearchSpace/ParamEst/results_r1/size15/results_em/"
#save_dir = "/exports/csce/eddie/maths/groups/ResearchSpace/ParamEst/simu_r1/"

load_train_dir ="/exports/csce/eddie/maths/groups/ResearchSpace/ParamEst/simu_r1/"
load_val_dir = "/exports/csce/eddie/maths/groups/ResearchSpace/ParamEst/simu_r1/"
load_test_dir = "/exports/csce/eddie/maths/groups/ResearchSpace/ParamEst/simu_r1/"

# set variables 
nn.test = 10 # test data grid size
n.size.test = nn.test # test data grid length

range_test = 1 # true range
smooth_test = 1 # true smoothness

nn.train = nn.test # grid size of small block
K = (nn.test/nn.train)^2  # number of blocks

n_train = 70 # number of training samples for the CNN - change for faster tests
n_train_rep = 1 # number of repetitions of training samples for the CNN - change for faster tests
nb = 10000 # number of bootstrapping samples

boots_equal_train = T # - change to F to bootstrap on nn.test size

##-----------------------------------------------
# simulate testing data on nn.test (big window)
##-----------------------------------------------
x.test <- y.test <- seq(1, n.size.test, length = nn.test)
coord_tmp <- expand.grid(x.test, y.test) 
coord_test = cbind(coord_tmp$Var1, coord_tmp$Var2) 

data_y = c(range_test, smooth_test)

data_y_log = c(orig2log(param = "range", data=range_test),
               orig2log(param="nu", data=smooth_test))

# load(paste0(load_test_dir, "InputTest-BR-s1-r1-g0p7-sizetrain10_sizetest10_id",sim,".Rdata"))
# load(paste0(load_test_dir, "InputTest-BR-s1-r1-g0p7-sizetrain10_sizetest10_id",sim,".Rdata"))
# 
# load(paste0(load_train_dir, "InputTrain-BR-s1-r1-g0p7-sizetrain10_sizetest10_id",sim,".Rdata"))
# load(paste0(load_train_dir, "OutputTrain-BR-s1-r1-g0p7-sizetrain10_sizetest10_id",sim,".Rdata"))
# 
# load(paste0(load_val_dir, "InputVal-BR-s1-r1-g07-sizetrain10_sizetest10_id",sim,".Rdata"))
# load(paste0(load_val_dir, "OutputVal-BR-s1-r1-g07-sizetrain10_sizetest10_id",sim,".Rdata"))

load(paste0(load_test_dir, "InputTest-BR-s1-r1-g0p7-sizetrain15_sizetest15_id",sim,".Rdata"))
load(paste0(load_test_dir, "InputTest-BR-s1-r1-g0p7-sizetrain15_sizetest15_id",sim,".Rdata"))

load(paste0(load_train_dir, "InputTrain-BR-s1-r1-g07-sizetrain15_sizetest15_id",sim,".Rdata"))
load(paste0(load_train_dir, "OutputTrain-BR-s1-r1-g07-sizetrain15_sizetest15_id",sim,".Rdata"))

load(paste0(load_val_dir, "InputVal-BR-s1-r1-g07-sizetrain15_sizetest15_id",sim,".Rdata"))
load(paste0(load_val_dir, "OutputVal-BR-s1-r1-g07-sizetrain15_sizetest15_id",sim,".Rdata"))

##-----------------------------------------------
# Train the CNN and obtain prediction
##-----------------------------------------------
#bootstrap samples on small blocks

y_pred_cnn_bootblock = fit_pred_CNN_cons(
  data_x_train = data_x, 
  data_y_train = params_train_log, 
  data_x_pred = data_x_test_mat_small,
  val_data = list(val_x=val_x, 
                  val_y=params_val_log), 
  n.boot = nb, 
  boot.size.train = boots_equal_train, 
  nn.test = nn.test)

save.image(paste0(save_dir, "DNN_brownresnick_s",sim,".RData"))

