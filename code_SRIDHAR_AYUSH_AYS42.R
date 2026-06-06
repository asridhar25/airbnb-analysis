# Load libraries
library(leaps)
library(glmnet)
library(caret)
library(tidyverse)

# Load training data
df <- read.csv("df_train.csv")

# -----------------------------
# Data Cleaning / Preparation
# -----------------------------

# First convert categorical variables to factors
df$neighbourhood_cleansed <- as.factor(df$neighbourhood_cleansed)
df$room_type <- as.factor(df$room_type)

# Log-transforming the price repsonse variable because it has a strong right
# skew (some listings are extremely expensive). Log-transforming will reduce the
# skew, which in turn reduces variance and improves the model fit
# Make sure to remove the original price column
df$log_price <- log(df$price)
df_model <- df %>% select(-price)

# All listings in this dataset contained at least one review, so no missing vals
# for review-related variables

# We still need a train/test split for internal validation
set.seed(1)

train_index <- createDataPartition(df_model$log_price, p = 0.8, list = FALSE)
train <- df_model[train_index, ]
valid <- df_model[-train_index, ]

# We're gonna use a full linear model as our baseline. We can infer this model
# will probably overfit
lm_full <- lm(log_price ~ ., data = train)
summary(lm_full)

# -------------- SUBSET SELECTION -------------- #
# Gonna use best subset selection to keep track of points for each observation
subset_fit <- regsubsets(log_price ~ ., data = train, nvmax = 20)
subset_summary <- summary(subset_fit)

# Originally planned on using BIC/Adj R-squared for model selection, but we need
# cross-validation to select the optimal number of predictors, which will balance
# model complexity and predictive performance
which.min(subset_summary$bic)
which.max(subset_summary$adjr2)

# Predictions for subset selection models are computed manually using the
# estimated coefficients, similar to how we implemented them in HW5.
# This approach allows direct control over which predictors are included at each
# model size
X <- model.matrix(log_price ~ ., data = train)[, -1]
Y <- train$log_price

X_valid <- model.matrix(log_price ~ ., data = valid)[, -1]
Y_valid <- valid$log_price

regfit <- regsubsets(log_price ~ ., data = train, nvmax = 20)

train.mse <- rep(NA, 20)

for(i in 1:20) {
  coefi <- coef(regfit, id = i)
  vars <- names(coefi)
  
  pred <- coefi[1] + X[, vars[-1], drop = FALSE] %*% coefi[-1]
  
  train.mse[i] <- mean((Y - pred)^2)
}

plot(train.mse, type = "b", main = "Training MSE")

# Validation MSE
valid.mse <- rep(NA, 20)

for(i in 1:20) {
  coefi <- coef(regfit, id = i)
  vars <- names(coefi)
  
  pred <- coefi[1] + X_valid[, vars[-1], drop = FALSE] %*% coefi[-1]
  
  valid.mse[i] <- mean((Y_valid - pred)^2)
}

plot(valid.mse, type = "b", main = "Validation MSE")
best_size <- which.min(valid.mse)
best_size

# Subset Model MSE (will be used to compare later)
subset_mse <- valid.mse[best_size]

# Refitting final model on full dataset
X_full <- model.matrix(log_price ~ ., data = df_model)[, -1]
Y_full <- df_model$log_price

# After selecting the optimal model size using a validation set approach, the
# final model was refit using the full dataset to maximize the use of available
# information.

final_subset_model <- regsubsets(log_price ~ ., data = df_model,
                                 nvmax = best_size)
# Extract coefficients of final model
coef(final_subset_model, best_size)

# Now we'll implement Ridge and LASSO to fix multicollinearity and overfitting
# from too many predictors

# We've already prepped matrix X and vector Y for glmnet
# -------------- RIDGE -------------- #
library(glmnet)
set.seed(1)
ridge_cv <- cv.glmnet(X, Y, alpha = 0) # alpha = 0 for ridge

# Find best lambda
best_lambda_ridge <- ridge_cv$lambda.min
best_lambda_ridge

plot(ridge_cv)

ridge_pred <- predict(ridge_cv, s = best_lambda_ridge, newx = X_valid)
ridge_mse <- mean((Y_valid - ridge_pred)^2)
ridge_mse

# Ridge regression shrinks coefficients toward zero but retains all predictors,
# helping to reduce variance without eliminating variables.

# -------------- LASSO -------------- #
lasso_cv <- cv.glmnet(X, Y, alpha = 1) # alpha = 1 for LASSO

best_lambda_lasso <- lasso_cv$lambda.min
best_lambda_lasso

plot(lasso_cv)

lasso_pred <- predict(lasso_cv, s = best_lambda_lasso, newx = X_valid)
lasso_mse <- mean((Y_valid - lasso_pred)^2)
lasso_mse

# This shows which variables are kept and which are shrunk to zero
lasso_coef <- predict(lasso_cv, s = best_lambda_lasso, type = "coefficients")
lasso_coef

# Unlike ridge regression, the lasso performs variable selection by shrinking
# some coefficients exactly to zero, resulting in a more interpretable model.

# -------------- COMPARING MODELS -------------- #
subset_mse
ridge_mse
lasso_mse
# Both Ridge and LASSO MSEs are very close, but Ridge is performing slightly better
# Lasso is very similar and more interpretable due to shrinking coefficients
# exactly to 0

# The subset selection, ridge, and lasso models produced comparable validation
# errors, suggesting that multiple modeling approaches achieved similar predictive
# performance. Ridge regression provided slightly improved stability, while lasso
# offered greater interpretability through variable selection.

# -------------- GAM -------------- #
library(gam)
gam_model <- gam(log_price ~ 
                   s(accommodates) + s(bathrooms) + s(dist_to_downtown) +
                   bedrooms + room_type + neighbourhood_cleansed +
                   availability_365 + number_of_reviews + review_scores_rating +
                   review_scores_cleanliness + review_scores_location + 
                   host_is_superhost + instant_bookable + host_identity_verified,
                 data = train)
# We don't need to spline everything - only variables where nonlinearity exists
# These would be accomodates, bathrooms, and distance to downtown

# Now we can visualize some smooth functions
par(mfrow = c(1, 3))
plot(gam_model, se = TRUE)

gam_pred <- predict(gam_model, newdata = valid)
gam_mse <- mean((Y_valid - gam_pred)^2)
gam_mse

# The GAM MSE is lower than the previous models, meaning nonlinear relationships
# between predictors and price do exist!

# Generalized Additive Models were used to capture potential nonlinear relationships
# between predictors and price. Smooth functions were applied to key continuous
# variables, allowing the model to flexibly adapt to patterns not captured by linear
# terms.

# -------------- TREES -------------- #
library(tree)

tree_model <- tree(log_price ~ ., data = train)
summary(tree_model)

plot(tree_model)
text(tree_model, pretty = 0)

tree_pred <- predict(tree_model, newdata = valid)
tree_mse <- mean((Y_valid - tree_pred)^2)
tree_mse # NOT PRUNED

cv_tree <- cv.tree(tree_model)
plot(cv_tree$size, cv_tree$dev, type = "b")

# Choose best size
best_size_tree <- cv_tree$size[which.min(cv_tree$dev)]
best_size_tree

pruned_tree <- prune.tree(tree_model, best = best_size_tree)
plot(pruned_tree)
text(pruned_tree, pretty = 0)

pruned_pred <- predict(pruned_tree, newdata = valid)
pruned_mse <- mean((Y_valid - pruned_pred)^2)
pruned_mse # PRUNED

# -------------- RANDOM FOREST -------------- #
library(randomForest)
set.seed(1)

rf_model <- randomForest(log_price ~ ., data = train, importance = TRUE)

rf_pred <- predict(rf_model, newdata = valid)
rf_mse <- mean((Y_valid - rf_pred)^2)
rf_mse

# Variable Importance*
importance(rf_model)

# We can try tuning mtry with tuneRF
tuneRF(
  x = train[, -which(names(train) == "log_price")],
  y = train$log_price,
  stepFactor = 1.5,
  improve = 0.01,
  ntreeTry = 500,
  plot = TRUE
)

rf_tuned <- randomForest(log_price ~ ., data = train, mtry = 5, importance = TRUE)
rf_tuned_pred <- predict(rf_tuned, newdata = valid)
rf_tuned_mse <- mean((Y_valid - rf_tuned_pred)^2)
rf_tuned_mse
# Used mtry = 5 as it had the lowest OOB error

# -------------- GRADIENT BOOSTING -------------- #
library(gbm)
set.seed(1)

boost_model <- gbm(log_price ~ ., data = train, distribution = "gaussian",
                   n.trees = 1000, interaction.depth = 3, shrinkage = 0.01)

boost_pred <- predict(boost_model, newdata = valid, n.trees = 1000)
boost_mse <- mean((Y_valid - boost_pred)^2)
boost_mse

# tuning number of trees with cross-validation
boost_tuned <- gbm(log_price ~ ., data = train, distribution = "gaussian",
                   n.trees = 1000, interaction.depth = 3, 
                   shrinkage = 0.01, cv.folds = 5)

best_trees <- gbm.perf(boost_tuned, method = "cv")
best_trees

boost_tuned_pred <- predict(boost_tuned, newdata = valid, n.trees = best_trees)
boost_tuned_mse <- mean((Y_valid - boost_tuned_pred)^2)
boost_tuned_mse

# -------------- FINAL MODEL COMPARISON -------------- #
subset_mse
ridge_mse
lasso_mse
gam_mse
tree_mse
pruned_mse
rf_mse
rf_tuned_mse
boost_mse
boost_tuned_mse

# Tree-based ensemble methods, particularly random forests and boosting,
# demonstrated strong predictive performance by capturing complex nonlinear
# relationships and interactions between variables.

# Since the Random Forest has the lowest MSE by a significant amount, we'll use
# that one to generate predictions on the test set!
df_test <- read.csv("df_test-1.csv")

# Apply same preprocessing!
df_test$neighbourhood_cleansed <- factor(df_test$neighbourhood_cleansed,
                                         levels = levels(df_model$neighbourhood_cleansed))
df_test$room_type <- factor(df_test$room_type,
                            levels = levels(df_model$room_type))

# Generate predictions
final_rf <- randomForest(log_price ~ ., data = df_model)
test_pred_log <- predict(final_rf, newdata = df_test)

# Since we log-transformed the price, we have to account for that
test_pred_price <- exp(test_pred_log)

# Now we can create the csv submission file!
submission <- data.frame(
  id = df_test$ID,
  price = test_pred_price
)

write.csv(submission, "testing_predictions_SRIDHAR_AYUSH_AYS42.csv",
          row.names = FALSE)