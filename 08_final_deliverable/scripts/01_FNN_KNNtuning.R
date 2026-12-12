####Setup#######################################################################
shutup <- function(x){
  invisible(suppressMessages(x))
}

shutup(lapply(c("tidyverse", "class", "MASS", "mice", "tree", 
                "randomForest", "FNN"),   
              library, character.only=TRUE))

imputed_forestry <- readRDS("../data/imputed_forestry.rds")

forimp <- imputed_forestry

forimp$Y <- as_factor(x = forimp$CONDITION) |> 
  fct_relevel("Dead","Poor","Fair", "Good", "Excellent")

forimp$genusfactor <- as.factor(forimp$GENUS_NAME)

holdout.ratio <- 8/10

holdout.size <- holdout.ratio * nrow(forimp)
set.seed(8675309)                                          
holdout.index <- sample(1:nrow(forimp), holdout.size)

holdout.data <- forimp[-holdout.index,]
forimp <- forimp[holdout.index,]

#### KNN 10 Fold CV ( using FNN package) #######################################

X <- forimp |> 
  dplyr::select(-c(Y,CONDITION)) |> 
  dplyr::select(where(is.numeric))
X <- scale(X)
Y <- forimp$Y

tenfold_knn_all <- function(X, Y, Kmax) {
  folds <- sample(rep(1:10, length.out = nrow(X)))
  error.matrix <- matrix(0, nrow = 10, ncol = Kmax)
  for (i in 1:10) {
    train.index <- folds != i
    Xtrain <- X[train.index, ]
    Xtest  <- X[!train.index, ]
    Ytrain <- as.integer(Y[train.index])
    Ytest  <- as.integer(Y[!train.index])
    # For each test observation, get the row numbers of the closest training 
    # observations ordered from closest to farthest (Kmax number of observations)
    nearestneighbors <- get.knnx(data = Xtrain, 
                                 query = Xtest, 
                                 k = Kmax)$nn.index
    # Pair each neighbor's row number with its class (1-5)
    neighbor_class <- matrix(Ytrain[nearestneighbors], 
                             nrow = nrow(nearestneighbors))
    # Build a table of votes with one row per test observation, 
    # one column per class, all zeros
    votes <- matrix(0, nrow = nrow(nearestneighbors), ncol = nlevels(Y))
    for (k in 1:Kmax) {
      # Add the k-th neighbor's vote to each test observation's row
      votes[cbind(1:nrow(nearestneighbors), neighbor_class[, k])] <-
        votes[cbind(1:nrow(nearestneighbors), neighbor_class[, k])] + 1
      # Predicted class = column with the most votes
      pred <- max.col(votes, ties.method = "random")
      # Misclassification rate for this fold at this k
      error.matrix[i, k] <- mean(pred != Ytest)
    }
  }
  colMeans(error.matrix)   # average over the 10 folds with one value per k
}

Kmax <- 100                                                   
set.seed(1)
class.rate <- tenfold_knn_all(X, Y, Kmax)

saveRDS(class.rate, "../data/10foldcv_classrate100.RDS") 