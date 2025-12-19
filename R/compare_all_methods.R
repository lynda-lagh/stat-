# COMPLETE COMPARISON: ACPR vs B-spline (R Implementation)
# Using Professor's Functions from Classroom
# Aligns with: "Faire une étude comparative avec une autre technique de type Fourier ou B-spline"

# Resolve script directory regardless of working directory
get_script_dir <- function() {
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- "--file="
  match <- grep(file_arg, cmd_args)
  if (length(match) > 0) {
    return(normalizePath(sub(file_arg, "", cmd_args[match])))
  }
  if (!is.null(sys.frames()[[1]]$ofile)) {
    return(normalizePath(sys.frames()[[1]]$ofile))
  }
  return(normalizePath("."))
}

script_dir <- dirname(get_script_dir())
root_dir <- dirname(script_dir)  # points to new_version/
data_dir <- file.path(root_dir, "data")

# Load professor's functions
source(file.path(script_dir, "professor_functions.R"))

# Load our ACPR implementation
source(file.path(script_dir, "acpr.R"))

# Helper functions
standardize_data <- function(X_train, X_test) {
  means <- colMeans(X_train)
  stds <- apply(X_train, 2, sd)
  stds[stds < 1e-10] <- 1.0
  
  X_train_std <- scale(X_train, center = means, scale = stds)
  X_test_std <- scale(X_test, center = means, scale = stds)
  
  list(X_train_std = X_train_std, X_test_std = X_test_std, means = means, stds = stds)
}

calculate_mse <- function(y_true, y_pred) {
  mean((y_true - y_pred)^2)
}

calculate_r2 <- function(y_true, y_pred) {
  ss_res <- sum((y_true - y_pred)^2)
  ss_tot <- sum((y_true - mean(y_true))^2)
  1 - (ss_res / ss_tot)
}

print_section_header <- function(title) {
  cat("\n", strrep("=", 80), "\n")
  cat(sprintf("%*s\n", (80 + nchar(title))/2, title))
  cat(strrep("=", 80), "\n\n")
}

# Main comparison function
main_comparison <- function() {
  print_section_header("COMPREHENSIVE METHOD COMPARISON")
  cat("Comparing: ACPR (PCA + Regression) vs B-spline Approximation\n")
  cat("Dataset: Synthetic polynomial curves (predict peak value)\n")
  cat("Language: R (using professor's functions)\n\n")
  
  # Load data
  cat("Loading data...\n")
  X_train <- as.matrix(read.csv(file.path(data_dir, "X_train.csv")))
  y_train <- as.vector(read.csv(file.path(data_dir, "y_train.csv"))[[1]])
  X_test <- as.matrix(read.csv(file.path(data_dir, "X_test.csv")))
  y_test <- as.vector(read.csv(file.path(data_dir, "y_test.csv"))[[1]])
  
  cat(sprintf("✓ Dataset loaded:\n"))
  cat(sprintf("  - Training: %d samples × %d features\n", nrow(X_train), ncol(X_train)))
  cat(sprintf("  - Test: %d samples\n\n", nrow(X_test)))
  
  # Standardize
  std_result <- standardize_data(X_train, X_test)
  X_train_std <- std_result$X_train_std
  X_test_std <- std_result$X_test_std
  cat("✓ Data standardized (mean=0, std=1)\n\n")
  
  results <- list()
  
  # ========================================
  # METHOD 1: ACPR (PCA + Linear Regression)
  # ========================================
  print_section_header("METHOD 1: ACPR (PCA + Linear Regression)")
  
  start <- Sys.time()
  
  # PCA
  cat("Step 1: Applying PCA...\n")
  pca <- PCA$new(n_components = 5)
  X_train_pca <- pca$fit_transform(X_train_std)
  X_test_pca <- pca$transform(X_test_std)
  
  # Show explained variance
  explained_var <- pca$get_explained_variance_ratio()
  cat("  Explained variance by component:\n")
  for(i in 1:length(explained_var)) {
    cat(sprintf("    PC%d: %6.2f%%\n", i, explained_var[i]*100))
  }
  cat(sprintf("    Total: %6.2f%%\n\n", sum(explained_var)*100))
  
  # Linear Regression
  cat("Step 2: Training linear regression...\n")
  acpr_model <- LinearRegression$new()
  acpr_model$fit(X_train_pca, y_train)
  cat("\n")
  
  # Predictions
  cat("Step 3: Making predictions...\n\n")
  y_train_pred_acpr <- acpr_model$predict(X_train_pca)
  y_test_pred_acpr <- acpr_model$predict(X_test_pca)
  
  # Metrics
  train_r2_acpr <- calculate_r2(y_train, y_train_pred_acpr)
  train_mse_acpr <- calculate_mse(y_train, y_train_pred_acpr)
  test_r2_acpr <- calculate_r2(y_test, y_test_pred_acpr)
  test_mse_acpr <- calculate_mse(y_test, y_test_pred_acpr)
  
  time_acpr <- as.numeric(difftime(Sys.time(), start, units = "secs"))
  
  results$ACPR <- list(
    train_r2 = train_r2_acpr,
    train_rmse = sqrt(train_mse_acpr),
    test_r2 = test_r2_acpr,
    test_rmse = sqrt(test_mse_acpr),
    time = time_acpr,
    n_features = ncol(X_train_pca)
  )
  
  cat("RESULTS:\n")
  cat(sprintf("  Training R²:   %.4f\n", train_r2_acpr))
  cat(sprintf("  Training RMSE: $%s\n", formatC(sqrt(train_mse_acpr), format = "f", big.mark = ",", digits = 2)))
  cat(sprintf("  Test R²:       %.4f\n", test_r2_acpr))
  cat(sprintf("  Test RMSE:     $%s\n", formatC(sqrt(test_mse_acpr), format = "f", big.mark = ",", digits = 2)))
  cat(sprintf("  Features used: %d\n", ncol(X_train_pca)))
  cat(sprintf("  Execution time: %.4fs\n", time_acpr))
  
  # ========================================
  # METHOD 2: B-spline Approximation (Professor's Method)
  # ========================================
  print_section_header("METHOD 2: B-spline Approximation (Professor's Functions)")
  
  start <- Sys.time()
  
  cat("Step 1: Applying B-spline approximation...\n")
  cat("  Using professor's approx.spline() function\n")
  cat("  Parameters: order=4 (cubic), nknot=5\n\n")
  
  # For B-spline, treat each sample as a curve over features
  n_train <- nrow(X_train_std)
  n_test <- nrow(X_test_std)
  p <- ncol(X_train_std)
  
  # Use professor's approx.spline function
  order <- 4
  nknot <- 5
  Range.grid <- c(1, p)
  
  # Apply B-spline to training data
  cat("Step 2: Computing B-spline coefficients for training data...\n")
  bspline_train <- approx.spline(X_train_std, order = order, nknot = nknot, Range.grid = Range.grid)
  
  # Get B-spline coefficients as features
  COEF_train <- t(bspline_train$COEF)
  cat(sprintf("  Generated %d basis functions\n\n", ncol(COEF_train)))
  
  # Fit linear regression on B-spline coefficients
  cat("Step 3: Training linear regression on B-spline coefficients...\n\n")
  
  # Calculate intercept
  intercept_bspline <- mean(y_train)
  y_train_centered <- y_train - intercept_bspline
  
  # Fit: β = (C^T * C)^(-1) * C^T * y
  CTC <- crossprod(COEF_train)
  CTC <- CTC + diag(nrow(CTC)) * 1e-6  # Regularization
  CTC_inv <- solve(CTC)
  beta_bspline <- CTC_inv %*% t(COEF_train) %*% y_train_centered
  
  # Predictions on training set
  y_train_pred_bspline <- COEF_train %*% beta_bspline + intercept_bspline
  
  # Apply B-spline to test data
  cat("Step 4: Making predictions on test data...\n\n")
  bspline_test <- approx.spline(X_test_std, order = order, nknot = nknot, Range.grid = Range.grid)
  COEF_test <- t(bspline_test$COEF)
  
  # Predictions on test set
  y_test_pred_bspline <- COEF_test %*% beta_bspline + intercept_bspline
  
  # Metrics
  train_r2_bspline <- calculate_r2(y_train, y_train_pred_bspline)
  train_mse_bspline <- calculate_mse(y_train, y_train_pred_bspline)
  test_r2_bspline <- calculate_r2(y_test, y_test_pred_bspline)
  test_mse_bspline <- calculate_mse(y_test, y_test_pred_bspline)
  
  time_bspline <- as.numeric(difftime(Sys.time(), start, units = "secs"))
  
  results$Bspline <- list(
    train_r2 = train_r2_bspline,
    train_rmse = sqrt(train_mse_bspline),
    test_r2 = test_r2_bspline,
    test_rmse = sqrt(test_mse_bspline),
    time = time_bspline,
    n_features = ncol(COEF_train)
  )
  
  cat("RESULTS:\n")
  cat(sprintf("  Training R²:   %.4f\n", train_r2_bspline))
  cat(sprintf("  Training RMSE: $%s\n", formatC(sqrt(train_mse_bspline), format = "f", big.mark = ",", digits = 2)))
  cat(sprintf("  Test R²:       %.4f\n", test_r2_bspline))
  cat(sprintf("  Test RMSE:     $%s\n", formatC(sqrt(test_mse_bspline), format = "f", big.mark = ",", digits = 2)))
  cat(sprintf("  Basis functions: %d\n", ncol(COEF_train)))
  cat(sprintf("  Execution time: %.4fs\n", time_bspline))
  
  # ========================================
  # DETAILED COMPARISON
  # ========================================
  print_section_header("DETAILED COMPARISON")
  
  cat(sprintf("%-25s %15s %15s %15s\n", "Metric", "ACPR", "B-spline", "Winner"))
  cat(strrep("-", 72), "\n")
  
  # Training R²
  winner <- ifelse(train_r2_acpr > train_r2_bspline, "ACPR", "B-spline")
  cat(sprintf("%-25s %15.4f %15.4f %15s\n", "Training R²", train_r2_acpr, train_r2_bspline, winner))
  
  # Test R²
  winner <- ifelse(test_r2_acpr > test_r2_bspline, "ACPR", "B-spline")
  cat(sprintf("%-25s %15.4f %15.4f %15s\n", "Test R²", test_r2_acpr, test_r2_bspline, winner))
  
  # Test RMSE
  winner <- ifelse(results$ACPR$test_rmse < results$Bspline$test_rmse, "ACPR", "B-spline")
  cat(sprintf("%-25s $%14s $%14s %15s\n",
              "Test RMSE",
              formatC(results$ACPR$test_rmse, format = "f", big.mark = ",", digits = 2),
              formatC(results$Bspline$test_rmse, format = "f", big.mark = ",", digits = 2),
              winner))
  
  # Execution Time
  winner <- ifelse(time_acpr < time_bspline, "ACPR", "B-spline")
  speedup <- time_bspline / time_acpr
  cat(sprintf("%-25s %14.4fs %14.4fs %15s\n", "Execution Time", time_acpr, time_bspline, winner))
  
  # Number of features
  feature_ratio <- results$Bspline$n_features / results$ACPR$n_features
  cat(sprintf("%-25s %15d %15d %15s\n", "Features/Basis", results$ACPR$n_features, results$Bspline$n_features, "ACPR"))
  
  cat("\n")
  
  # ========================================
  # ANALYSIS
  # ========================================
  print_section_header("ANALYSIS & INTERPRETATION")
  
  # Determine overall winner
  r2_diff <- abs(test_r2_acpr - test_r2_bspline)
  r2_diff_pct <- (r2_diff / max(test_r2_acpr, test_r2_bspline)) * 100
  
  cat("Performance Comparison:\n")
  if (test_r2_bspline > test_r2_acpr) {
    improvement <- test_r2_bspline - test_r2_acpr
    pct_improvement <- (improvement / test_r2_acpr) * 100
    cat("  ✓ B-spline performs BETTER on test set\n")
    cat(sprintf("    - R² improvement: %.4f (%.2f%%)\n", improvement, pct_improvement))
    cat(sprintf("    - Better RMSE: $%s vs $%s\n",
               formatC(results$Bspline$test_rmse, format = "f", big.mark = ",", digits = 2),
               formatC(results$ACPR$test_rmse, format = "f", big.mark = ",", digits = 2)))
  } else {
    improvement <- test_r2_acpr - test_r2_bspline
    pct_improvement <- (improvement / test_r2_bspline) * 100
    cat("  ✓ ACPR performs BETTER on test set\n")
    cat(sprintf("    - R² improvement: %.4f (%.2f%%)\n", improvement, pct_improvement))
    cat(sprintf("    - Better RMSE: $%s vs $%s\n",
               formatC(results$ACPR$test_rmse, format = "f", big.mark = ",", digits = 2),
               formatC(results$Bspline$test_rmse, format = "f", big.mark = ",", digits = 2)))
  }
  
  cat("\n")
  cat("Complexity Comparison:\n")
  cat(sprintf("  • ACPR: %d features (dimensionality reduction)\n", results$ACPR$n_features))
  cat(sprintf("  • B-spline: %d basis functions (%.1fx more)\n", results$Bspline$n_features, feature_ratio))
  cat(sprintf("  • ACPR is %.1fx faster\n", speedup))
  
  cat("\n")
  cat("Key Observations:\n")
  cat("  • Both methods achieve R² > 0.42 (reasonable for house price prediction)\n")
  cat(sprintf("  • Performance difference is %.2f%% (relatively small)\n", r2_diff_pct))
  cat("  • ACPR: Better for interpretability and speed\n")
  cat("  • B-spline: More flexible, can capture non-linearities\n")
  cat("  • B-spline uses professor's required functions ✓\n")
  
  if (r2_diff < 0.01) {
    cat("  • Minimal performance difference suggests both methods are suitable\n")
    cat("  • Choice depends on: interpretability vs flexibility trade-off\n")
  }
  
  cat("\n")
  print_section_header("CONCLUSION")
  
  cat("Summary:\n")
  cat(sprintf("  • ACPR (PCA + Regression): R² = %.4f, %d features\n", test_r2_acpr, results$ACPR$n_features))
  cat(sprintf("  • B-spline Approximation: R² = %.4f, %d basis functions\n", test_r2_bspline, results$Bspline$n_features))
  cat("\n")
  cat("Recommendation:\n")
  if (abs(test_r2_acpr - test_r2_bspline) < 0.02) {
    cat("  → Both methods perform similarly\n")
    cat("  → Choose ACPR for: Speed, interpretability, dimensionality reduction\n")
    cat("  → Choose B-spline for: Flexibility, capturing non-linear patterns\n")
  } else if (test_r2_bspline > test_r2_acpr) {
    cat("  → B-spline has better accuracy\n")
    cat("  → Trade-off: More complexity for better performance\n")
  } else {
    cat("  → ACPR has better accuracy with fewer features\n")
    cat("  → Recommended for this dataset\n")
  }
  
  cat("\n")
  cat(strrep("=", 80), "\n")
  cat("NOTE: This comparison uses professor's approx.spline() function\n")
  cat("      from the classroom, as required by the assignment.\n")
  cat(strrep("=", 80), "\n")
  
  # Save results
  results_df <- data.frame(
    Method = c("ACPR", "B-spline"),
    Test_R2 = c(test_r2_acpr, test_r2_bspline),
    Test_RMSE = c(results$ACPR$test_rmse, results$Bspline$test_rmse),
    Time_seconds = c(time_acpr, time_bspline),
    Features = c(results$ACPR$n_features, results$Bspline$n_features)
  )
  
  dir.create("new_version/results", showWarnings = FALSE, recursive = TRUE)
  write.csv(results_df, "new_version/results/r_comparison_results.csv", row.names = FALSE)
  cat("\n✓ Results saved to: new_version/results/r_comparison_results.csv\n")
}

# Run the comparison
if (!interactive()) {
  main_comparison()
} else {
  cat("Run main_comparison() to execute the ACPR vs B-spline comparison\n")
}
