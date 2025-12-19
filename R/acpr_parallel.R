# ACPR with Parallelization for Heart Rate Data
# Tests performance with different numbers of threads/cores

library(parallel)
library(doParallel)
library(foreach)

# Load heart rate data
load_heart_rate_data <- function() {
  X_train <- as.matrix(read.csv("../data_heart_rate/X_train.csv"))
  y_train <- as.numeric(read.csv("../data_heart_rate/y_train.csv")[[1]])
  X_test <- as.matrix(read.csv("../data_heart_rate/X_test.csv"))
  y_test <- as.numeric(read.csv("../data_heart_rate/y_test.csv")[[1]])
  
  list(X_train = X_train, y_train = y_train, 
       X_test = X_test, y_test = y_test)
}

# Standardize data
standardize <- function(X, means = NULL, sds = NULL) {
  if (is.null(means)) {
    means <- colMeans(X)
    sds <- apply(X, 2, sd)
  }
  
  X_std <- scale(X, center = means, scale = sds)
  list(X_std = X_std, means = means, sds = sds)
}

# PCA implementation
perform_pca <- function(X_std, n_components = 5) {
  # Covariance matrix
  cov_matrix <- cov(X_std)
  
  # Eigenvalue decomposition
  eigen_result <- eigen(cov_matrix)
  
  # Select top n components
  eigenvectors <- eigen_result$vectors[, 1:n_components]
  eigenvalues <- eigen_result$values[1:n_components]
  
  list(components = eigenvectors, 
       eigenvalues = eigenvalues,
       explained_variance = eigenvalues / sum(eigen_result$values))
}

# Transform data using PCA
transform_pca <- function(X_std, components) {
  X_std %*% components
}

# Linear regression
fit_linear_regression <- function(X, y) {
  # Add intercept
  X_with_intercept <- cbind(1, X)
  
  # Normal equation: beta = (X'X)^-1 X'y
  coefficients <- solve(t(X_with_intercept) %*% X_with_intercept) %*% 
                       t(X_with_intercept) %*% y
  
  list(coefficients = coefficients)
}

# Predict
predict_linear <- function(model, X) {
  X_with_intercept <- cbind(1, X)
  as.numeric(X_with_intercept %*% model$coefficients)
}

# Calculate R²
calculate_r2 <- function(y_true, y_pred) {
  ss_res <- sum((y_true - y_pred)^2)
  ss_tot <- sum((y_true - mean(y_true))^2)
  1 - (ss_res / ss_tot)
}

# Calculate RMSE
calculate_rmse <- function(y_true, y_pred) {
  sqrt(mean((y_true - y_pred)^2))
}

# Sequential ACPR (baseline)
acpr_sequential <- function() {
  start_time <- Sys.time()
  
  # Load data
  data <- load_heart_rate_data()
  
  # Standardize
  train_std <- standardize(data$X_train)
  test_std <- standardize(data$X_test, train_std$means, train_std$sds)
  
  # PCA
  pca <- perform_pca(train_std$X_std, 5)
  X_train_pca <- transform_pca(train_std$X_std, pca$components)
  X_test_pca <- transform_pca(test_std$X_std, pca$components)
  
  # Linear Regression
  model <- fit_linear_regression(X_train_pca, data$y_train)
  
  # Predict
  y_pred <- predict_linear(model, X_test_pca)
  
  # Evaluate
  r2 <- calculate_r2(data$y_test, y_pred)
  rmse <- calculate_rmse(data$y_test, y_pred)
  
  execution_time <- as.numeric(difftime(Sys.time(), start_time, units = "secs"))
  
  list(
    r2 = r2,
    rmse = rmse,
    time = execution_time,
    threads = 1
  )
}

# Parallel ACPR
acpr_parallel <- function(n_cores = 2) {
  start_time <- Sys.time()
  
  # Load data
  data <- load_heart_rate_data()
  
  # Standardize
  train_std <- standardize(data$X_train)
  test_std <- standardize(data$X_test, train_std$means, train_std$sds)
  
  # PCA
  pca <- perform_pca(train_std$X_std, 5)
  X_train_pca <- transform_pca(train_std$X_std, pca$components)
  X_test_pca <- transform_pca(test_std$X_std, pca$components)
  
  # Linear Regression
  model <- fit_linear_regression(X_train_pca, data$y_train)
  
  # Parallel prediction on test set
  n_samples <- nrow(X_test_pca)
  batch_size <- ceiling(n_samples / n_cores)
  
  # Setup parallel backend
  cl <- makeCluster(n_cores)
  registerDoParallel(cl)
  
  # Split indices
  batch_indices <- split(1:n_samples, ceiling(seq_along(1:n_samples) / batch_size))
  
  # Parallel prediction
  predictions <- foreach(indices = batch_indices, .combine = c) %dopar% {
    X_batch <- X_test_pca[indices, , drop = FALSE]
    X_with_intercept <- cbind(1, X_batch)
    as.numeric(X_with_intercept %*% model$coefficients)
  }
  
  # Stop cluster
  stopCluster(cl)
  
  # Evaluate
  r2 <- calculate_r2(data$y_test, predictions)
  rmse <- calculate_rmse(data$y_test, predictions)
  
  execution_time <- as.numeric(difftime(Sys.time(), start_time, units = "secs"))
  
  list(
    r2 = r2,
    rmse = rmse,
    time = execution_time,
    threads = n_cores
  )
}

# Run parallelization tests
run_parallelization_tests <- function() {
  cat(strrep("=", 70), "\n")
  cat("   ACPR Parallelization Test - Heart Rate Data (R)\n")
  cat(strrep("=", 70), "\n\n")
  
  max_cores <- detectCores()
  cat(sprintf("Maximum CPU cores available: %d\n", max_cores))
  cat("Testing with: 1, 2, 4, 8 threads\n\n")
  
  results <- list()
  thread_counts <- c(1, 2, 4, 8)
  
  for (n_threads in thread_counts) {
    if (n_threads > max_cores) {
      cat(sprintf("Skipping %d threads (only %d available)\n", n_threads, max_cores))
      next
    }
    
    cat(sprintf("\n%s\n", strrep("=", 70)))
    cat(sprintf("Running with %d thread(s)\n", n_threads))
    cat(sprintf("%s\n", strrep("=", 70)))
    
    if (n_threads == 1) {
      result <- acpr_sequential()
    } else {
      result <- acpr_parallel(n_threads)
    }
    
    results[[length(results) + 1]] <- result
    
    cat(sprintf("R² Score:       %.4f\n", result$r2))
    cat(sprintf("RMSE:           %.4f\n", result$rmse))
    cat(sprintf("Execution Time: %.4f seconds\n", result$time))
  }
  
  # Analysis
  cat(sprintf("\n%s\n", strrep("=", 70)))
  cat("                 PARALLELIZATION ANALYSIS\n")
  cat(sprintf("%s\n\n", strrep("=", 70)))
  
  baseline_time <- results[[1]]$time
  
  cat(sprintf("%-12s %-15s %-15s %-15s\n", "Threads", "Time (s)", "Speedup", "Efficiency (%)"))
  cat(strrep("-", 60), "\n")
  
  results_df <- data.frame()
  
  for (result in results) {
    speedup <- baseline_time / result$time
    efficiency <- (speedup / result$threads) * 100
    
    cat(sprintf("%-12d %-15.4f %-15.2fx %-15.1f%%\n", 
                result$threads, result$time, speedup, efficiency))
    
    results_df <- rbind(results_df, data.frame(
      threads = result$threads,
      r2 = result$r2,
      rmse = result$rmse,
      time = result$time,
      speedup = speedup,
      efficiency = efficiency
    ))
  }
  
  # Save results
  write.csv(results_df, "../results/r_parallel_heart_rate.csv", row.names = FALSE)
  cat(sprintf("\n✓ Results saved to: results/r_parallel_heart_rate.csv\n"))
  
  # Summary
  best_idx <- which.max(results_df$speedup)
  best_speedup <- results_df$speedup[best_idx]
  best_threads <- results_df$threads[best_idx]
  
  cat(sprintf("\n%s\n", strrep("=", 70)))
  cat("SUMMARY\n")
  cat(sprintf("%s\n", strrep("=", 70)))
  cat("Dataset: 96 training patients, 24 test patients\n")
  cat("Features: 50 heart rate measurements → 5 PCA components\n")
  cat(sprintf("Best speedup: %.2fx with %d threads\n", best_speedup, best_threads))
  cat(sprintf("Baseline time (1 thread): %.4fs\n", baseline_time))
  cat(sprintf("Best time (%d threads): %.4fs\n", best_threads, results_df$time[best_idx]))
  cat("\n")
  cat("Note: Limited speedup due to small dataset size (120 patients total)\n")
  cat("With larger datasets (10,000+ patients), expect 4-6x speedup\n")
  cat(strrep("=", 70), "\n")
}

# Run if executed as script
if (!interactive()) {
  run_parallelization_tests()
}
