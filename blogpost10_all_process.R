# ============================================================
# Blog Post 10: Applied Machine Learning
# Predicting House Prices with R
#
# Models:
# 1. Linear Regression benchmark
# 2. Random Forest
# 3. XGBoost
#
# Save this script as: blogpost10_all_process.R
# Run from your RStudio Project using the Source button.
# ============================================================


# -------------------- Setup --------------------

options(
  repos = c(CRAN = "https://cloud.r-project.org"),
  timeout = 600
)

required_packages <- c(
  "tidymodels",
  "modeldata",
  "ranger",
  "xgboost"
)

missing_packages <- required_packages[
  !vapply(
    required_packages,
    requireNamespace,
    quietly = TRUE,
    FUN.VALUE = logical(1)
  )
]

if (length(missing_packages) > 0) {
  install.packages(missing_packages)
}

still_missing <- required_packages[
  !vapply(
    required_packages,
    requireNamespace,
    quietly = TRUE,
    FUN.VALUE = logical(1)
  )
]

if (length(still_missing) > 0) {
  stop(
    "These packages could not be installed: ",
    paste(still_missing, collapse = ", ")
  )
}

library(tidymodels)
library(modeldata)

tidymodels_prefer()

set.seed(2026)

message("Project directory: ", getwd())

output_directories <- c(
  "data",
  "results",
  "results/tables",
  "figures",
  "results/models"
)

for (folder in output_directories) {
  dir.create(
    folder,
    recursive = TRUE,
    showWarnings = FALSE
  )
}

theme_set(theme_minimal(base_size = 12))


# -------------------- Load and check data --------------------

message("Loading and checking Ames Housing data...")

data("ames", package = "modeldata")

selected_columns <- c(
  "Sale_Price",
  "Gr_Liv_Area",
  "Lot_Area",
  "Year_Built",
  "Overall_Cond",
  "Neighborhood",
  "Total_Bsmt_SF",
  "Garage_Cars",
  "Full_Bath",
  "Central_Air"
)

missing_columns <- setdiff(selected_columns, names(ames))

if (length(missing_columns) > 0) {
  stop(
    "Required columns missing from this data version: ",
    paste(missing_columns, collapse = ", ")
  )
}

housing <- ames |>
  dplyr::select(dplyr::all_of(selected_columns)) |>
  dplyr::mutate(
    dplyr::across(where(is.factor), as.character)
  ) |>
  dplyr::filter(
    !is.na(Sale_Price),
    is.finite(Sale_Price),
    Sale_Price > 0
  )

readr::write_csv(housing, "data/housing.csv")

writeLines(
  c(
    "Dataset: Ames Housing",
    "Accessed through modeldata::ames.",
    "Documentation:",
    "https://modeldata.tidymodels.org/reference/ames.html",
    "",
    "Reference:",
    "De Cock (2011). Ames, Iowa: Alternative to the Boston",
    "Housing Data as an End of Semester Regression Project.",
    "Journal of Statistics Education, 19(3).",
    "",
    "Outcome: Sale_Price, measured in US dollars.",
    "Overall_Cond represents overall condition, not overall quality.",
    paste("modeldata version:", packageVersion("modeldata"))
  ),
  "data/SOURCE.txt"
)

variable_dictionary <- tibble::tibble(
  Variable = selected_columns,
  Description = c(
    "House sale price in US dollars; prediction target",
    "Above-ground living area in square feet",
    "Lot area in square feet",
    "Original construction year",
    "Overall condition rating",
    "Neighborhood within Ames",
    "Total basement area in square feet",
    "Garage capacity in number of cars",
    "Number of full bathrooms above ground",
    "Presence of central air conditioning"
  )
)

readr::write_csv(
  variable_dictionary,
  "data/variable_dictionary.csv"
)


# -------------------- Train/test split --------------------

message("Creating an 80/20 train/test split...")

set.seed(2026)

housing_split <- rsample::initial_split(
  housing,
  prop = 0.80,
  strata = Sale_Price
)

train_data <- rsample::training(housing_split)
test_data <- rsample::testing(housing_split)

saveRDS(
  housing_split,
  "results/models/data_split.rds"
)

split_summary <- tibble::tibble(
  Dataset = c("Training", "Test"),
  Observations = c(nrow(train_data), nrow(test_data))
)

readr::write_csv(
  split_summary,
  "results/tables/data_split.csv"
)

training_summary <- train_data |>
  dplyr::summarise(
    Observations = dplyr::n(),
    Mean_price = mean(Sale_Price),
    Median_price = median(Sale_Price),
    Minimum_price = min(Sale_Price),
    Maximum_price = max(Sale_Price)
  )

readr::write_csv(
  training_summary,
  "results/tables/training_summary.csv"
)

missing_summary <- train_data |>
  dplyr::summarise(
    dplyr::across(
      dplyr::everything(),
      ~ sum(is.na(.x))
    )
  ) |>
  tidyr::pivot_longer(
    cols = dplyr::everything(),
    names_to = "Variable",
    values_to = "Missing"
  )

readr::write_csv(
  missing_summary,
  "results/tables/training_missing_values.csv"
)


# -------------------- Exploratory plots --------------------

message("Saving exploratory figures using training data...")

price_plot <- ggplot(
  train_data,
  aes(x = Sale_Price)
) +
  geom_histogram(
    bins = 35,
    fill = "#3274A1",
    color = "white"
  ) +
  scale_x_continuous(
    labels = scales::label_dollar()
  ) +
  labs(
    title = "Distribution of House Sale Prices",
    subtitle = "Training data only",
    x = "Sale price (USD)",
    y = "Number of houses"
  )

ggsave(
  filename = "figures/01_price_distribution.png",
  plot = price_plot,
  width = 8,
  height = 5,
  dpi = 300
)

area_plot <- ggplot(
  train_data,
  aes(x = Gr_Liv_Area, y = Sale_Price)
) +
  geom_point(
    alpha = 0.45,
    color = "#3274A1"
  ) +
  scale_y_continuous(
    labels = scales::label_dollar()
  ) +
  labs(
    title = "Living Area and Sale Price",
    subtitle = "Training data only",
    x = "Above-ground living area (square feet)",
    y = "Sale price (USD)"
  )

ggsave(
  filename = "figures/02_area_and_price.png",
  plot = area_plot,
  width = 8,
  height = 5,
  dpi = 300
)


# -------------------- Preprocessing --------------------

# Preprocessing is estimated separately within each CV fold.
# No preprocessing statistics are learned from the test set.

housing_recipe <- recipes::recipe(
  Sale_Price ~ .,
  data = train_data
) |>
  recipes::step_impute_median(
    recipes::all_numeric_predictors()
  ) |>
  recipes::step_unknown(
    recipes::all_nominal_predictors(),
    new_level = "missing"
  ) |>
  recipes::step_novel(
    recipes::all_nominal_predictors(),
    new_level = "new"
  ) |>
  recipes::step_dummy(
    recipes::all_nominal_predictors()
  ) |>
  recipes::step_zv(
    recipes::all_predictors()
  )

set.seed(2026)

folds <- rsample::vfold_cv(
  train_data,
  v = 5,
  strata = Sale_Price
)

# Traditional predictive R-squared:
# 1 - sum((actual - predicted)^2) / sum((actual - mean(actual))^2)
# It can be negative for poor out-of-sample predictions.

regression_metrics <- yardstick::metric_set(
  yardstick::rmse,
  yardstick::mae,
  yardstick::rsq_trad
)


# -------------------- Model specifications --------------------

lm_spec <- parsnip::linear_reg() |>
  parsnip::set_engine("lm") |>
  parsnip::set_mode("regression")

rf_spec <- parsnip::rand_forest(
  trees = 500,
  mtry = tune::tune(),
  min_n = tune::tune()
) |>
  parsnip::set_engine(
    "ranger",
    num.threads = 1,
    seed = 2026
  ) |>
  parsnip::set_mode("regression")

xgb_spec <- parsnip::boost_tree(
  trees = tune::tune(),
  tree_depth = tune::tune(),
  learn_rate = tune::tune(),
  min_n = 5
) |>
  parsnip::set_engine(
    "xgboost",
    nthread = 1,
    verbosity = 0
  ) |>
  parsnip::set_mode("regression")

lm_workflow <- workflows::workflow() |>
  workflows::add_recipe(housing_recipe) |>
  workflows::add_model(lm_spec)

rf_workflow <- workflows::workflow() |>
  workflows::add_recipe(housing_recipe) |>
  workflows::add_model(rf_spec)

xgb_workflow <- workflows::workflow() |>
  workflows::add_recipe(housing_recipe) |>
  workflows::add_model(xgb_spec)


# -------------------- Cross-validation and tuning --------------------

message("Evaluating Linear Regression with five-fold CV...")

set.seed(2026)

lm_res <- tune::fit_resamples(
  lm_workflow,
  resamples = folds,
  metrics = regression_metrics,
  control = tune::control_resamples(
    verbose = TRUE,
    allow_par = FALSE
  )
)

message("Tuning Random Forest: 9 combinations x 5 folds...")

rf_grid <- tidyr::crossing(
  mtry = c(3L, 6L, 9L),
  min_n = c(5L, 15L, 30L)
)

set.seed(2026)

rf_res <- tune::tune_grid(
  rf_workflow,
  resamples = folds,
  grid = rf_grid,
  metrics = regression_metrics,
  control = tune::control_grid(
    verbose = TRUE,
    allow_par = FALSE
  )
)

message("Tuning XGBoost: 12 combinations x 5 folds...")

xgb_grid <- tidyr::crossing(
  trees = c(300L, 600L),
  tree_depth = c(2L, 4L, 6L),
  learn_rate = c(0.03, 0.10)
)

set.seed(2026)

xgb_res <- tune::tune_grid(
  xgb_workflow,
  resamples = folds,
  grid = xgb_grid,
  metrics = regression_metrics,
  control = tune::control_grid(
    verbose = TRUE,
    allow_par = FALSE
  )
)

# Save tuning notes so warnings and failures can be inspected.
capture.output(
  tune::collect_notes(lm_res),
  file = "results/lm_cv_notes.txt"
)

capture.output(
  tune::collect_notes(rf_res),
  file = "results/rf_cv_notes.txt"
)

capture.output(
  tune::collect_notes(xgb_res),
  file = "results/xgb_cv_notes.txt"
)

# Require complete five-fold RMSE results.
# If any candidate fails, stop rather than silently comparing
# models evaluated on different numbers of folds.

check_cv_results <- function(res, model_name) {
  
  metrics_table <- tune::collect_metrics(res)
  
  rmse_table <- metrics_table |>
    dplyr::filter(.metric == "rmse")
  
  if (
    nrow(rmse_table) == 0 ||
    any(!is.finite(rmse_table$mean)) ||
    any(rmse_table$n != 5)
  ) {
    print(tune::collect_notes(res))
    
    stop(
      model_name,
      " did not produce complete five-fold CV results. ",
      "Check the printed notes and results/*_cv_notes.txt."
    )
  }
  
  invisible(TRUE)
}

check_cv_results(lm_res, "Linear Regression")
check_cv_results(rf_res, "Random Forest")
check_cv_results(xgb_res, "XGBoost")

readr::write_csv(
  tune::collect_metrics(lm_res),
  "results/tables/lm_cv_results.csv"
)

readr::write_csv(
  tune::collect_metrics(rf_res),
  "results/tables/rf_tuning_results.csv"
)

readr::write_csv(
  tune::collect_metrics(xgb_res),
  "results/tables/xgb_tuning_results.csv"
)

saveRDS(
  list(
    lm = lm_res,
    rf = rf_res,
    xgb = xgb_res
  ),
  "results/models/cv_results.rds"
)

best_rf <- tune::select_best(
  rf_res,
  metric = "rmse"
)

best_xgb <- tune::select_best(
  xgb_res,
  metric = "rmse"
)

readr::write_csv(
  best_rf,
  "results/tables/best_rf_parameters.csv"
)

readr::write_csv(
  best_xgb,
  "results/tables/best_xgb_parameters.csv"
)

final_rf_workflow <- tune::finalize_workflow(
  rf_workflow,
  best_rf
)

final_xgb_workflow <- tune::finalize_workflow(
  xgb_workflow,
  best_xgb
)


# -------------------- Select model BEFORE test evaluation --------------------

best_cv_rmse <- function(res) {
  
  tune::collect_metrics(res) |>
    dplyr::filter(.metric == "rmse") |>
    dplyr::arrange(mean) |>
    dplyr::slice(1) |>
    dplyr::select(mean, std_err)
}

cv_comparison <- dplyr::bind_rows(
  best_cv_rmse(lm_res) |>
    dplyr::mutate(Model = "Linear Regression"),
  
  best_cv_rmse(rf_res) |>
    dplyr::mutate(Model = "Random Forest"),
  
  best_cv_rmse(xgb_res) |>
    dplyr::mutate(Model = "XGBoost")
) |>
  dplyr::select(
    Model,
    CV_RMSE = mean,
    SE = std_err
  ) |>
  dplyr::arrange(CV_RMSE)

chosen_model <- cv_comparison$Model[[1]]

readr::write_csv(
  cv_comparison,
  "results/tables/cv_comparison.csv"
)

writeLines(
  c(
    paste("Preferred model:", chosen_model),
    "Selected before test evaluation.",
    "Selection criterion: lowest mean five-fold CV RMSE.",
    "CV tuning scores are not unbiased final performance estimates.",
    "Use the held-out test metrics for final performance reporting."
  ),
  "results/model_selection.txt"
)

message("Model selected using CV: ", chosen_model)


# -------------------- Final training --------------------

message("Fitting all finalized models on the full training set...")

set.seed(2026)

final_fits <- list(
  "Linear Regression" = generics::fit(
    lm_workflow,
    data = train_data
  ),
  
  "Random Forest" = generics::fit(
    final_rf_workflow,
    data = train_data
  ),
  
  "XGBoost" = generics::fit(
    final_xgb_workflow,
    data = train_data
  )
)

saveRDS(
  final_fits,
  "results/models/final_models.rds"
)


# -------------------- Held-out test evaluation --------------------

message("Evaluating finalized models on the held-out test set...")

test_predictions <- purrr::imap_dfr(
  final_fits,
  function(fitted_workflow, model_name) {
    
    predictions <- predict(
      fitted_workflow,
      new_data = test_data
    )
    
    tibble::tibble(
      Model = model_name,
      Row = seq_len(nrow(test_data)),
      Sale_Price = test_data$Sale_Price,
      .pred = predictions$.pred
    )
  }
)

if (any(!is.finite(test_predictions$.pred))) {
  stop("Some test predictions are not finite. Inspect model warnings.")
}

test_results <- test_predictions |>
  dplyr::group_by(Model) |>
  regression_metrics(
    truth = Sale_Price,
    estimate = .pred
  ) |>
  dplyr::ungroup() |>
  dplyr::select(Model, .metric, .estimate) |>
  tidyr::pivot_wider(
    names_from = .metric,
    values_from = .estimate
  ) |>
  dplyr::rename(
    RMSE = rmse,
    MAE = mae,
    R_squared = rsq_trad
  ) |>
  dplyr::arrange(RMSE)

benchmark_rmse <- test_results |>
  dplyr::filter(Model == "Linear Regression") |>
  dplyr::pull(RMSE)

test_results <- test_results |>
  dplyr::mutate(
    RMSE_improvement_pct =
      100 * (benchmark_rmse - RMSE) / benchmark_rmse,
    
    Selected_by_CV = Model == chosen_model
  )

readr::write_csv(
  test_predictions,
  "results/tables/test_predictions.csv"
)

readr::write_csv(
  test_results,
  "results/tables/test_model_comparison.csv"
)


# -------------------- Model comparison figures --------------------

performance_plot <- ggplot(
  test_results,
  aes(
    x = reorder(Model, RMSE),
    y = RMSE
  )
) +
  geom_col(
    fill = "#3274A1",
    width = 0.65
  ) +
  geom_text(
    aes(
      label = scales::dollar(RMSE, accuracy = 1)
    ),
    hjust = -0.1,
    size = 3.5
  ) +
  coord_flip() +
  scale_y_continuous(
    labels = scales::label_dollar(),
    expand = expansion(mult = c(0, 0.25))
  ) +
  labs(
    title = "Out-of-Sample Prediction Error",
    subtitle = "Held-out test data; lower RMSE is better",
    x = NULL,
    y = "RMSE (USD)"
  )

ggsave(
  filename = "figures/03_model_comparison.png",
  plot = performance_plot,
  width = 8,
  height = 5,
  dpi = 300
)

prediction_plot <- ggplot(
  test_predictions,
  aes(
    x = Sale_Price,
    y = .pred
  )
) +
  geom_point(
    alpha = 0.45,
    color = "#3274A1"
  ) +
  geom_abline(
    intercept = 0,
    slope = 1,
    linetype = "dashed",
    color = "#C44E52"
  ) +
  facet_wrap(~ Model, nrow = 1) +
  coord_equal() +
  scale_x_continuous(
    labels = scales::label_dollar(
      scale = 0.001,
      suffix = "k"
    )
  ) +
  scale_y_continuous(
    labels = scales::label_dollar(
      scale = 0.001,
      suffix = "k"
    )
  ) +
  labs(
    title = "Actual versus Predicted House Prices",
    subtitle = "Dashed line: perfect predictions",
    x = "Actual sale price",
    y = "Predicted sale price"
  )

ggsave(
  filename = "figures/04_actual_vs_predicted.png",
  plot = prediction_plot,
  width = 12,
  height = 4.5,
  dpi = 300
)

chosen_predictions <- test_predictions |>
  dplyr::filter(Model == chosen_model) |>
  dplyr::mutate(
    Residual = Sale_Price - .pred
  )

residual_plot <- ggplot(
  chosen_predictions,
  aes(
    x = .pred,
    y = Residual
  )
) +
  geom_point(
    alpha = 0.5,
    color = "#3274A1"
  ) +
  geom_hline(
    yintercept = 0,
    linetype = "dashed",
    color = "#C44E52"
  ) +
  scale_x_continuous(
    labels = scales::label_dollar()
  ) +
  scale_y_continuous(
    labels = scales::label_dollar()
  ) +
  labs(
    title = paste("Test Residuals:", chosen_model),
    subtitle = "Positive residuals indicate underprediction",
    x = "Predicted sale price (USD)",
    y = "Actual minus predicted price (USD)"
  )

ggsave(
  filename = "figures/05_residuals.png",
  plot = residual_plot,
  width = 8,
  height = 5,
  dpi = 300
)


# -------------------- Permutation feature importance --------------------

# Interpret the CV-selected, already-fitted model.
# Do not use these test-based results to retune or select features.
# Importance is predictive, not causal.

message("Computing repeated permutation feature importance...")

chosen_fit <- final_fits[[chosen_model]]

predictor_names <- setdiff(
  names(test_data),
  "Sale_Price"
)

baseline_predictions <- predict(
  chosen_fit,
  new_data = test_data
)$.pred

baseline_rmse <- yardstick::rmse_vec(
  truth = test_data$Sale_Price,
  estimate = baseline_predictions
)

set.seed(2026)

importance_raw <- purrr::map_dfr(
  predictor_names,
  function(feature_name) {
    
    purrr::map_dfr(
      seq_len(10),
      function(repetition) {
        
        shuffled_data <- test_data
        
        shuffled_data[[feature_name]] <- sample(
          shuffled_data[[feature_name]],
          replace = FALSE
        )
        
        shuffled_predictions <- predict(
          chosen_fit,
          new_data = shuffled_data
        )$.pred
        
        shuffled_rmse <- yardstick::rmse_vec(
          truth = test_data$Sale_Price,
          estimate = shuffled_predictions
        )
        
        tibble::tibble(
          Feature = feature_name,
          Repetition = repetition,
          RMSE_increase = shuffled_rmse - baseline_rmse
        )
      }
    )
  }
)

importance_summary <- importance_raw |>
  dplyr::group_by(Feature) |>
  dplyr::summarise(
    Mean_RMSE_increase = mean(RMSE_increase),
    SD_RMSE_increase = sd(RMSE_increase),
    .groups = "drop"
  ) |>
  dplyr::arrange(
    dplyr::desc(Mean_RMSE_increase)
  )

readr::write_csv(
  importance_raw,
  "results/tables/permutation_importance_repetitions.csv"
)

readr::write_csv(
  importance_summary,
  "results/tables/permutation_importance.csv"
)

importance_plot <- ggplot(
  importance_summary,
  aes(
    x = reorder(Feature, Mean_RMSE_increase),
    y = Mean_RMSE_increase
  )
) +
  geom_col(
    fill = "#55A868",
    width = 0.65
  ) +
  coord_flip() +
  scale_y_continuous(
    labels = scales::label_dollar()
  ) +
  labs(
    title = paste("Permutation Feature Importance:", chosen_model),
    subtitle = "Mean increase in RMSE across 10 shuffles per feature",
    x = NULL,
    y = "Increase in test RMSE (USD)"
  )

ggsave(
  filename = "figures/06_feature_importance.png",
  plot = importance_plot,
  width = 9,
  height = 6,
  dpi = 300
)


# -------------------- Reproducibility documentation --------------------

capture.output(
  sessionInfo(),
  file = "results/session_info.txt"
)

readme_text <- c(
  "# Blog Post 10: Predicting House Prices",
  "",
  "## Research question",
  "Can Random Forest and XGBoost predict house sale prices",
  "more accurately than a linear regression benchmark?",
  "",
  "## Data",
  "Ames Housing, accessed through modeldata::ames.",
  "Documentation:",
  "https://modeldata.tidymodels.org/reference/ames.html",
  "The selected data are saved in data/housing.csv.",
  "Variable definitions are in data/variable_dictionary.csv.",
  "",
  "## Reproduction",
  "1. Open this repository as an RStudio Project.",
  "2. Save the analysis script as blogpost10_all_process.R.",
  "3. Run source('blogpost10_all_process.R') from the project root.",
  "4. Missing packages are installed automatically.",
  "5. Results are generated in the results directory.",
  "An internet connection is required for package installation.",
  "R 4.1 or later is required for the native pipe syntax.",
  "",
  "## Methods",
  "- Random seed: 2026.",
  "- Stratified 80/20 random train/test split.",
  "- Identical predictors for all three models.",
  "- Five-fold cross-validation within the training set.",
  "- Preprocessing estimated separately within training folds.",
  "- Random Forest: tune mtry and min_n; 500 trees.",
  "- XGBoost: tune trees, tree_depth, and learn_rate.",
  "- Select the preferred model using the lowest CV RMSE.",
  "- Evaluate finalized models on the held-out test set.",
  "- Test metrics: RMSE, MAE, traditional predictive R-squared.",
  "- Interpretation: 10 permutations per original feature.",
  "",
  "## File organization",
  "- blogpost10_all_process.R: complete analysis code.",
  "- data/: selected data, variable dictionary, source notes.",
  "- results/tables/: CV, tuning, test, and importance tables.",
  "- figures/: figures generated by the script.",
  "- results/models/: saved split, CV results, fitted models.",
  "- results/session_info.txt: R and package versions.",
  "",
  "## Limitations",
  "Random splitting evaluates predictions for similar samples;",
  "it does not establish forecasting performance in future years.",
  "Model selection uses CV; tuning scores can be optimistic.",
  "The held-out test results are the final evaluation.",
  "Permutation importance is predictive, not causal.",
  "Correlated features can share predictive information.",
  "Permutation SD describes variability across random shuffles;",
  "it is not a confidence interval for population importance.",
  "No model is retuned after inspecting test-set results.",
  "",
  "## Published blog",
  "Add the final published blog URL here."
)

# Preserve an existing README.
# If README.md exists, write the analysis guide to a separate file.

readme_path <- if (file.exists("README.md")) {
  "README_analysis.md"
} else {
  "README.md"
}

writeLines(
  readme_text,
  readme_path
)


# -------------------- Save a readable results summary --------------------

summary_output <- capture.output({
  
  cat("BLOG POST 10: ANALYSIS RESULTS\n\n")
  
  cat("PROJECT DIRECTORY\n")
  cat(getwd(), "\n\n")
  
  cat("DATA SPLIT\n")
  print(split_summary)
  
  cat("\nTRAINING DATA SUMMARY\n")
  print(training_summary, width = Inf)
  
  cat("\nBEST RANDOM FOREST PARAMETERS\n")
  print(best_rf, width = Inf)
  
  cat("\nBEST XGBOOST PARAMETERS\n")
  print(best_xgb, width = Inf)
  
  cat("\nCROSS-VALIDATION COMPARISON\n")
  print(cv_comparison, width = Inf)
  
  cat("\nMODEL SELECTED BEFORE TEST EVALUATION\n")
  cat(chosen_model, "\n")
  
  cat("\nHELD-OUT TEST PERFORMANCE\n")
  print(test_results, width = Inf)
  
  cat("\nPERMUTATION FEATURE IMPORTANCE\n")
  print(importance_summary, width = Inf)
  
  cat("\nNOTES\n")
  cat("RMSE and MAE are measured in US dollars.\n")
  cat("R_squared uses yardstick::rsq_trad().\n")
  cat("Positive RMSE_improvement_pct indicates improvement\n")
  cat("relative to the linear regression benchmark.\n")
  cat("Feature importance is predictive, not causal.\n")
})

writeLines(
  summary_output,
  "results/analysis_summary.txt"
)


# -------------------- Show final results --------------------

cat("\n==================================================\n")
cat("ANALYSIS COMPLETE\n")
cat("==================================================\n\n")

cat("Preferred model based on CV:", chosen_model, "\n\n")

cat("CROSS-VALIDATION RESULTS:\n")
print(cv_comparison, width = Inf)

cat("\nTEST RESULTS:\n")
print(test_results, width = Inf)

cat("\nFEATURE IMPORTANCE:\n")
print(importance_summary, width = Inf)

cat("\nAll output files are saved under:\n")
cat(file.path(getwd(), "results"), "\n")

cat("\nReadable summary: results/analysis_summary.txt\n")
cat("Figures: figures/\n")
cat("Tables: results/tables/\n")
cat("Reproduction guide:", readme_path, "\n")

print(performance_plot)
print(importance_plot)
