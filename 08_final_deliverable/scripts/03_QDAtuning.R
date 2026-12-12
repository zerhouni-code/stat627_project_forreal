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

####QDA 10 Fold CV#######################################################################

forimp.qda <- forimp |> dplyr::select(-CONDITION, -PERIM, -MBG_LENGTH, - MAX_MEAN, - GENUS_NAME, - genusfactor,
                                      - CURB, - OWNERSHIP)  

X <- forimp.qda |> dplyr::select(-Y)                        
Y <- forimp.qda$Y                                           

tenfold_qda <- function(data, X, Y, prior = NULL, method = "moment") {   
  folds <- sample(rep(1:10, length.out = nrow(X)))
  error <- numeric(10)
  for (i in 1:10) {
    train.index <- folds != i
    train <- data[train.index, ]
    Xtest <- X[!train.index, ]
    Ytest <- Y[!train.index]
    qdamodel <- if (is.null(prior)) qda(Y ~ ., data = train, method = method) else
      qda(Y ~ ., data = train, prior = prior, method = method)
    pred <- predict(qdamodel, Xtest)                          
    error[i] <- mean(pred$class != Ytest)
  }
  mean(error)
}

K <- nlevels(Y)
prior_list <- list(default = NULL, equal = rep(1/K, K))

qda_grid <-                                                 
  expand_grid(prior = names(prior_list),
              method = c("moment", "mle", "t", "mve")) |>
  mutate(class.rate = 
           map2_dbl(prior, method, \(p, m) {    
             set.seed(1)
             tryCatch(tenfold_qda(forimp.qda, X, Y, prior_list[[p]], m), 
                      error = \(e) NA_real_
             )
           }
           )
  )

qda_grid |> arrange(class.rate)                            

saveRDS(qda_grid, "../data/qda_grid.rds")                      