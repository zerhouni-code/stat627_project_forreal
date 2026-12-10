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

####KNN 10 Fold CV #############################################################
X <- forimp |> dplyr::select(-c(Y,CONDITION)) |> dplyr::select(where(is.numeric))
Y <- forimp$Y

tenfold_knn <- function(X,Y,k) {
  folds <- sample(rep(1:10, length.out = nrow(X)))
  error <- numeric(10)
  for (i in 1:10) {
    train.index <- folds != i
    Xtrain <- X[train.index,]
    Xtest <- X[!train.index,]
    Ytrain <- Y[train.index]
    Ytest <- Y[!train.index]
    pred <- knn(train = Xtrain, test = Xtest, cl = Ytrain, k = k)
    error[i] <-  mean(pred != Ytest)
  }
  mean(error)
}

Kmax <- 25 
class.rate <- rep(0, Kmax)
for (i in 1:Kmax) {
  class.rate[i] <- tenfold_knn(X,Y,i)
}

saveRDS(class.rate, "./data/10foldcv_classrate25.RDS")