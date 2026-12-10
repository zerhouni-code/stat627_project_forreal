####Setup#######################################################################
shutup <- function(x){
  invisible(suppressMessages(x))
}

shutup(lapply(c("tidyverse", "class", "MASS", "mice", "tree", "randomForest"), library, character.only=TRUE))

imputed_forestry <- readRDS("./data/imputed_forestry.rds")

forimp <- imputed_forestry

forimp$Y <- as_factor(x = forimp$CONDITION) |> fct_relevel("Dead","Poor","Fair", "Good", "Excellent")

forimp$genusfactor <- as.factor(forimp$GENUS_NAME)

holdout.ratio <- 8/10

holdout.size <- holdout.ratio * nrow(forimp)
set.seed(8675309)
holdout.index <- sample(1:nrow(forimp), holdout.size)

holdout.data <- forimp[-holdout.index,]
forimp <- forimp[holdout.index,]

####Random Forest mtry model###################################################


forimp.rf <- forimp |> dplyr::select(-CONDITION, -PERIM, -MBG_LENGTH, - MAX_MEAN, - GENUS_NAME, - genusfactor)

forimp.rf <- forimp |> dplyr::select(-CONDITION, -PERIM, -MBG_LENGTH, -MAX_MEAN, -GENUS_NAME, -genusfactor)

set.seed(1)
rf <- randomForest(Y ~ ., data = forimp.rf, mtry = 2, ntree = 500)

saveRDS(rf$err.rate, "./data/rf_err_rate.rds")   # OOB error after each tree