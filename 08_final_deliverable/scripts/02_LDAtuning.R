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

####LDA 10 Fold CV#######################################################################

# Max Mean and Max Crown Height highly correlated > 0.9
# PERIM, MBG_Length, and MBG_Width highly correlated > 0.9

forimp.lda <- forimp |> dplyr::select(-CONDITION, -PERIM, -MBG_LENGTH, - MAX_MEAN, - GENUS_NAME, - genusfactor)

X <- forimp.lda |> dplyr::select(-Y)
Y <- forimp.lda$Y

#### Updating to add method ####################################################

tenfold_lda <- function(data, X, Y, prior = NULL, method = "moment") {
  folds <- sample(rep(1:10, length.out = nrow(X)))
  error <- numeric(10)
  for (i in 1:10) {
    train.index <- folds != i
    train <- data[train.index, ]
    Xtest <- X[!train.index, ]
    Ytest <- Y[!train.index]
    ldamodel <- if (is.null(prior)) lda(Y ~ ., data = train, method = method) else
      lda(Y ~ ., data = train, prior = prior, method = method)
    pred <- predict(ldamodel, Xtest)
    error[i] <- mean(pred$class != Ytest)
  }
  mean(error)
}

K <- nlevels(Y)
prior_list <- list(default = NULL, equal = rep(1/K, K))

lda_grid <- 
  expand_grid(prior = names(prior_list),
              method = c("moment", "mle", "t", "mve")) |>
  mutate(class.rate = 
           map2_dbl(prior, method, \(p, m) {    
             set.seed(1)
             tryCatch(tenfold_lda(forimp.lda, X, Y, prior_list[[p]], m),
                      error = \(e) NA_real_
                      )
             }
           )
         )

lda_grid |> arrange(class.rate)                            

saveRDS(lda_grid, "../data/lda_grid.rds")