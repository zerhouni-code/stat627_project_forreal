####Setup#######################################################################
shutup <- function(x){
  invisible(suppressMessages(x))
}

shutup(lapply(c("tidyverse", "class", "MASS", "mice", "tree", "randomForest", "furrr"), library, character.only=TRUE))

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

####Random Forest mtry tuning###################################################


forimp.rf <- forimp |> dplyr::select(-CONDITION, -PERIM, -MBG_LENGTH, - MAX_MEAN, - GENUS_NAME, - genusfactor)

p <- ncol(forimp.rf) - 1                      # number of predictors (all columns except Y)

rf_grid <- tibble(mtry = 1:p) |>
  # future_map_dbl: like map_dbl, but each mtry value runs on a
  # separate worker (uses however many workers plan() set up)
  mutate(class.rate = future_map_dbl(mtry, \(m) {
    set.seed(1)
    rf <- randomForest(Y ~ ., data = forimp.rf, mtry = m, ntree = 500)
    rf$err.rate[500, "OOB"]                   # OOB error after all 500 trees
  }, .options = furrr_options(seed = NULL)))

rf_grid |> arrange(class.rate)

saveRDS(rf_grid, "../data/rf_grid.rds")