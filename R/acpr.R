# ACPR (PCA + Linear Regression) Implementation in R
# Implements PCA and Linear Regression from scratch (no prcomp or lm for algorithms)

# PCA Class (using R's reference class system)
PCA <- setRefClass("PCA",
  fields = list(
    n_components = "numeric",
    eigenvectors = "matrix",
    eigenvalues = "numeric",
    fitted = "logical"
  ),
  
  methods = list(
    initialize = function(n_components = 5) {
      n_components <<- n_components
      fitted <<- FALSE
    },
    
    fit = function(X_std) {
      cat("Calculating covariance matrix...\n")
      
      # Covariance matrix: Cov = (X^T * X) / n
      n <- nrow(X_std)
      cov_matrix <- (t(X_std) %*% X_std) / n
      
      cat(sprintf("Finding %d principal components...\n", n_components))
      
      # Calculate eigenvalues and eigenvectors
      eigen_result <- eigen(cov_matrix)
      
      # Keep only n_components
      eigenvalues <<- eigen_result$values[1:n_components]
      eigenvectors <<- eigen_result$vectors[, 1:n_components, drop = FALSE]
      
      fitted <<- TRUE
      cat("PCA fitting complete!\n")
      
      invisible(.self)
    },
    
    transform = function(X_std) {
      if (!fitted) {
        stop("PCA must be fitted before transform")
      }
      
      # X_pca = X_std * eigenvectors
      return(X_std %*% eigenvectors)
    },
    
    fit_transform = function(X_std) {
      fit(X_std)
      return(transform(X_std))
    },
    
    get_explained_variance_ratio = function() {
      if (!fitted) {
        stop("PCA must be fitted first")
      }
      
      return(eigenvalues / sum(eigenvalues))
    }
  )
)


# Linear Regression Class
LinearRegression <- setRefClass("LinearRegression",
  fields = list(
    coefficients = "numeric",
    intercept = "numeric",
    fitted = "logical"
  ),
  
  methods = list(
    initialize = function() {
      fitted <<- FALSE
    },
    
    fit = function(X, y) {
      cat("Fitting linear regression...\n")
      
      n <- nrow(X)
      
      # Calculate intercept (mean of y)
      intercept <<- mean(y)
      
      # Center y
      y_centered <- y - intercept
      
      # Calculate β = (X^T * X)^(-1) * X^T * y
      XTX <- t(X) %*% X
      
      # Add small regularization to avoid singularity
      XTX <- XTX + diag(1e-6, ncol(X))
      
      cat("Calculating matrix inverse...\n")
      XTX_inv <- solve(XTX)
      
      coefficients <<- as.vector(XTX_inv %*% t(X) %*% y_centered)
      
      fitted <<- TRUE
      cat("Linear regression fitting complete!\n")
      
      invisible(.self)
    },
    
    predict = function(X) {
      if (!fitted) {
        stop("Model must be fitted before prediction")
      }
      
      return(as.vector(X %*% coefficients + intercept))
    },
    
    calculate_mse = function(y_true, y_pred) {
      return(mean((y_true - y_pred)^2))
    },
    
    calculate_r2 = function(y_true, y_pred) {
      ss_res <- sum((y_true - y_pred)^2)
      ss_tot <- sum((y_true - mean(y_true))^2)
      return(1 - (ss_res / ss_tot))
    }
  )
)


# Standardize data function
standardize_data <- function(X_train, X_test) {
  means <- colMeans(X_train)
  stds <- apply(X_train, 2, sd)
  
  # Avoid division by zero
  stds[stds < 1e-10] <- 1.0
  
  X_train_std <- scale(X_train, center = means, scale = stds)
  X_test_std <- scale(X_test, center = means, scale = stds)
  
  return(list(
    X_train_std = X_train_std,
    X_test_std = X_test_std,
    means = means,
    stds = stds
  ))
}


# Main function
main <- function() {
  cat(strrep("=", 50), "\n")
  cat("    ACPR: PCA + Linear Regression (R)\n")
  cat(strrep("=", 50), "\n\n")
  
  start_total <- Sys.time()
  
  # ========================================
  # STEP 1: Load Data
  # ========================================
  cat("STEP 1: Loading data...\n")
  
  X_train <- as.matrix(read.csv("../data_heart_rate/X_train.csv"))
  y_train <- as.vector(read.csv("../data_heart_rate/y_train.csv")[[1]])
  X_test <- as.matrix(read.csv("../data_heart_rate/X_test.csv"))
  y_test <- as.vector(read.csv("../data_heart_rate/y_test.csv")[[1]])
  
  cat(sprintf("Training set: %d samples, %d features\n", nrow(X_train), ncol(X_train)))
  cat(sprintf("Test set: %d samples\n\n", nrow(X_test)))
  
  # ========================================
  # STEP 2: Standardize Data
  # ========================================
  cat("STEP 2: Standardizing data...\n")
  
  std_result <- standardize_data(X_train, X_test)
  X_train_std <- std_result$X_train_std
  X_test_std <- std_result$X_test_std
  
  cat("Data standardized (mean=0, std=1)\n\n")
  
  # ========================================
  # STEP 3: Apply PCA
  # ========================================
  cat("STEP 3: Applying PCA...\n")
  
  n_components <- 5
  pca <- PCA$new(n_components = n_components)
  X_train_pca <- pca$fit_transform(X_train_std)
  X_test_pca <- pca$transform(X_test_std)
  
  cat(sprintf("Reduced from %d features to %d principal components\n", 
              ncol(X_train), n_components))
  
  # Print explained variance
  explained_var <- pca$get_explained_variance_ratio()
  cat("\nExplained variance ratio:\n")
  cumulative <- 0
  for (i in 1:length(explained_var)) {
    cumulative <- cumulative + explained_var[i]
    cat(sprintf("  PC%d: %.2f%% (cumulative: %.2f%%)\n", 
                i, explained_var[i] * 100, cumulative * 100))
  }
  cat("\n")
  
  # ========================================
  # STEP 4: Train Linear Regression
  # ========================================
  cat("STEP 4: Training linear regression on principal components...\n")
  
  model <- LinearRegression$new()
  model$fit(X_train_pca, y_train)
  cat("\n")
  
  # ========================================
  # STEP 5: Make Predictions
  # ========================================
  cat("STEP 5: Making predictions...\n")
  
  y_train_pred <- model$predict(X_train_pca)
  y_test_pred <- model$predict(X_test_pca)
  
  cat("Predictions complete!\n\n")
  
  # ========================================
  # STEP 6: Evaluate Model
  # ========================================
  cat("STEP 6: Evaluating model...\n")
  cat(strrep("=", 50), "\n")
  
  train_mse <- model$calculate_mse(y_train, y_train_pred)
  train_r2 <- model$calculate_r2(y_train, y_train_pred)
  test_mse <- model$calculate_mse(y_test, y_test_pred)
  test_r2 <- model$calculate_r2(y_test, y_test_pred)
  
  cat("\nTraining Set Performance:\n")
  cat(sprintf("  MSE:      %.2f\n", train_mse))
  cat(sprintf("  RMSE:     %.2f\n", sqrt(train_mse)))
  cat(sprintf("  R² Score: %.4f\n", train_r2))
  
  cat("\nTest Set Performance:\n")
  cat(sprintf("  MSE:      %.2f\n", test_mse))
  cat(sprintf("  RMSE:     %.2f\n", sqrt(test_mse)))
  cat(sprintf("  R² Score: %.4f\n", test_r2))
  
  # ========================================
  # STEP 7: Show Sample Predictions
  # ========================================
  cat("\n", strrep("=", 50), "\n")
  cat("Sample Predictions (first 10 test samples):\n")
  cat(strrep("=", 50), "\n")
  cat(sprintf("%12s %15s %15s\n", "Actual", "Predicted", "Difference"))
  cat(strrep("-", 50), "\n")
  
  for (i in 1:min(10, length(y_test))) {
    diff <- y_test[i] - y_test_pred[i]
    cat(sprintf("%12.0f %15.0f %15.0f\n", y_test[i], y_test_pred[i], diff))
  }
  
  # ========================================
  # Total Execution Time
  # ========================================
  end_total <- Sys.time()
  time_total <- as.numeric(difftime(end_total, start_total, units = "secs"))
  
  cat("\n", strrep("=", 50), "\n")
  cat(sprintf("Total Execution Time: %.4f seconds\n", time_total))
  cat(strrep("=", 50), "\n")
}

# Run the main function
if (!interactive()) {
  main()
} else {
  cat("Run main() to execute the ACPR analysis\n")
}
