####Setup#######################################################################
shutup <- function(x){
  invisible(suppressMessages(x))
}

shutup(lapply(c("tidyverse", "class", "MASS", "mice", "tree", "randomForest"), library, character.only=TRUE))

imputed_forestry <- readRDS("../data/imputed_forestry.rds")

forimp <- imputed_forestry

forimp$Y <- as_factor(x = forimp$CONDITION) |> fct_relevel("Dead","Poor","Fair", "Good", "Excellent")

forimp$genusfactor <- as.factor(forimp$GENUS_NAME)

holdout.ratio <- 8/10

holdout.size <- holdout.ratio * nrow(forimp)
set.seed(8675309)
holdout.index <- sample(1:nrow(forimp), holdout.size)

holdout.data <- forimp[-holdout.index,]
forimp <- forimp[holdout.index,]

####Random Forest nodesize tuning###############################################

forimp.rf <- forimp |> dplyr::select(-CONDITION, -PERIM, -MBG_LENGTH, -MAX_MEAN, -GENUS_NAME, -genusfactor)

nodesize_grid <- tibble(nodesize = c(1, 5, 10, 20, 50)) |>
  # map_dbl: for each nodesize value (n), fit a forest and
  # store its single OOB misclassification rate in class.rate
  mutate(class.rate = map_dbl(nodesize, \(n) {
    set.seed(1)
    rf <- randomForest(Y ~ ., data = forimp.rf, mtry = 2,
                       nodesize = n, ntree = 200)
    rf$err.rate[200, "OOB"]
  }))

nodesize_grid |> arrange(class.rate)

saveRDS(nodesize_grid, "../data/rf_nodesize_grid.rds")