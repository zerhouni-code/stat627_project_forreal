####Setup#######################################################################
shutup <- function(x){
  invisible(suppressMessages(x))
}

shutup(lapply(c("tidyverse", "class", "MASS", "mice", "tree", "randomForest", "nnet"), library, character.only=TRUE))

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

#### Initialize Results##########################################################

results.holdout <- data.frame(model = character(), HoldoutMissclass = numeric(),
                              HoldoutBalanced = numeric())                      # <- CHANGED: new column

# Balanced accuracy: recall for each class, then averaged (every class counts equally)   # <- NEW
balanced_acc <- function(pred, actual) {                                        # <- NEW
  pred <- factor(pred, levels = levels(actual))                                 # <- NEW: same class order
  cm <- table(actual, pred)                                                     # <- NEW: confusion matrix
  mean(diag(cm) / rowSums(cm))                                                  # <- NEW: average recall
}                                                                               # <- NEW

#### KNN ############################################################

X <- forimp |> dplyr::select(-c(Y,CONDITION)) |> dplyr::select(where(is.numeric))
Y <- forimp$Y

Xholdout <- holdout.data |> dplyr::select(-c(Y,CONDITION)) |> dplyr::select(where(is.numeric))

Yholdout <- holdout.data$Y

# k -> 70
pred <- knn(train = X, test = Xholdout, cl = Y, k = 70)

results.holdout |> add_row(model = "KNN", HoldoutMissclass = 1 - mean(pred == Yholdout),
                           HoldoutBalanced = balanced_acc(pred, Yholdout)) -> results.holdout   # <- CHANGED

#### LDA ############################################################

forimp.lda <- forimp |> dplyr::select(-CONDITION, -PERIM, -MBG_LENGTH, - MAX_MEAN, - GENUS_NAME, - genusfactor)

Xholdout <- holdout.data |> dplyr::select(-CONDITION, -Y, -PERIM, -MBG_LENGTH, - MAX_MEAN, - GENUS_NAME, - genusfactor)

Yholdout <- holdout.data$Y

# prior -> default, method -> t
ldamodel <- lda(Y ~ ., data = forimp.lda, method = "t")
pred <- predict(ldamodel, Xholdout)$class

results.holdout |> add_row(model = "LDA", HoldoutMissclass = 1 - mean(pred == Yholdout),
                           HoldoutBalanced = balanced_acc(pred, Yholdout)) -> results.holdout   # <- CHANGED

#### QDA ############################################################

# prior -> default, method -> moment
qdamodel <- qda(Y ~ ., data = forimp.lda, method = "moment")
pred <- predict(qdamodel, Xholdout)$class

results.holdout |> add_row(model = "QDA", HoldoutMissclass = 1 - mean(pred == Yholdout),
                           HoldoutBalanced = balanced_acc(pred, Yholdout)) -> results.holdout   # <- CHANGED

#### Random Forest ############################################################

# mtry -> 2, ntree -> 500, nodesize -> 1
set.seed(1)
randforest <- randomForest(Y ~ ., data = forimp.lda, mtry = 2, ntree = 500, nodesize = 1)
pred <- predict(randforest, Xholdout)

results.holdout |> add_row(model = "Random Forest", HoldoutMissclass = 1 - mean(pred == Yholdout),
                           HoldoutBalanced = balanced_acc(pred, Yholdout)) -> results.holdout   # <- CHANGED

#### Neural Network ############################################################

# size -> 3, decay -> 0.01, full class weights
class.n <- table(forimp.lda$Y)
w <- as.numeric(1 / class.n)[as.integer(forimp.lda$Y)]
w <- w / mean(w)

nnmodel <- nnet(Y ~ ., data = forimp.lda, weights = w,
                size = 3, decay = 0.01,
                maxit = 500, MaxNWts = 5000, trace = FALSE)
pred <- predict(nnmodel, Xholdout, type = "class")

results.holdout |> add_row(model = "Neural Network", HoldoutMissclass = 1 - mean(pred == Yholdout),
                           HoldoutBalanced = balanced_acc(pred, Yholdout)) -> results.holdout   # <- CHANGED

#### Neural Network (no class weights) #########################################

# size -> 3, decay -> 0.01, no class weights
nnmodel.nw <- nnet(Y ~ ., data = forimp.lda,
                   size = 3, decay = 0.01,
                   maxit = 500, MaxNWts = 5000, trace = FALSE)
pred <- predict(nnmodel.nw, Xholdout, type = "class")

results.holdout |> add_row(model = "Neural Network (no weights)",
                           HoldoutMissclass = 1 - mean(pred == Yholdout),
                           HoldoutBalanced = balanced_acc(pred, Yholdout)) -> results.holdout   # <- CHANGED

#### Save Results############################################################

saveRDS(results.holdout,"../data/holdout_results_balanced.rds")