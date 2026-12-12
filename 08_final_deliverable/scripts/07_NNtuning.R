####Setup#######################################################################
shutup <- function(x){
  invisible(suppressMessages(x))
}

shutup(lapply(c("tidyverse", "class", "MASS", "mice", "tree", "randomForest", "nnet"),
              library, character.only=TRUE))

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

####Neural Network 3-fold CV####################################################

# Same predictors as the LDA model
forimp.nn <- forimp |> dplyr::select(-CONDITION, -GENUS_NAME, -genusfactor)
condition.levels <- levels(forimp.nn$Y)

# Accuracy, balanced accuracy, and recall for each class
score <- function(model, data) {
  pred <- factor(predict(model, data, type = "class"),
                 levels = condition.levels)
  cm <- table(data$Y, pred)
  recall <- diag(cm) / rowSums(cm)
  c(accuracy = mean(pred == data$Y),
    balanced = mean(recall), recall)
}

# Take a 20% sample, stratified by class, for tuning
set.seed(426)
tune.set <- forimp.nn |>
  group_by(Y) |>
  slice_sample(prop = 0.2) |>
  ungroup()

# Assign 3 folds within each class, so every fold has the same class mix
k <- 3
fold.id <- ave(seq_len(nrow(tune.set)), tune.set$Y,
               FUN = function(i) sample(rep_len(1:k, length(i))))

grid <- expand.grid(size = c(3, 5, 10), decay = c(0.01, 0.1))
grid$balanced <- NA
grid$sd <- NA

cv_score <- function(size, decay) {
  # sapply: run the code once per fold (f = 1, 2, 3) and collect the 3 scores
  scores <- sapply(1:k, function(f) {
    tr <- tune.set[fold.id != f, ]
    va <- tune.set[fold.id == f, ]
    
    # Full class weights: small classes count more
    n <- table(tr$Y)
    w <- as.numeric(1 / n)[as.integer(tr$Y)]
    w <- w / mean(w)
    
    set.seed(426)
    model <- nnet(Y ~ ., data = tr, weights = w,
                  size = size, decay = decay,
                  maxit = 200, MaxNWts = 5000, trace = FALSE)
    score(model, va)["balanced"]
  })
  c(mean(scores), sd(scores))
}

for (i in seq_len(nrow(grid))) {
  out <- cv_score(grid$size[i], grid$decay[i])
  grid$balanced[i] <- out[1]
  grid$sd[i] <- out[2]
  print(grid[i, ])                                  # shows progress in the Background Jobs tab
  write.csv(grid, "../data/nn_cv_results.csv")       # saves progress as it goes
  gc()
}

grid <- grid[order(-grid$balanced), ]
grid

saveRDS(grid, "../data/nn_grid.rds")