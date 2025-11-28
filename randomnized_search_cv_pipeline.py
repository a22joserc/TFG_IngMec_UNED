import numpy as np
import os
import pickle
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, make_scorer
from sklearn.model_selection import train_test_split, KFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline


def load_pkl_file(path_load_file: str):
    with open(path_load_file, 'rb') as file:
        return pickle.load(file)


def save_pkl_file(var_to_save, save_file_name: str) -> None:
    with open(save_file_name, 'wb') as file:
        pickle.dump(var_to_save, file)


def rmse_scorer(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true.flatten(), y_pred.flatten()))


if __name__ == "__main__":

    # ----------------------------------------------------------------------
    # Output directory
    # ----------------------------------------------------------------------
    output_dir = ".//Outputs_MLP_RandomSearch_full"
    os.makedirs(output_dir, exist_ok=True)

    # ----------------------------------------------------------------------
    # Load dataset
    # ----------------------------------------------------------------------
    X = load_pkl_file(".//Data_SWAN_ML//x_mlp_1980_2019.pkl")
    Y = load_pkl_file(".//Data_SWAN_ML//y_mlp_1980_2019.pkl")

    # ----------------------------------------------------------------------
    # Train / Test split
    # ----------------------------------------------------------------------
    X_train, X_test, Y_train, Y_test = train_test_split(
        X,
        Y,
        test_size=0.1,
        random_state=42,
        shuffle=True
    )

    # ----------------------------------------------------------------------
    # Define Scorer
    # ----------------------------------------------------------------------
    scorer = make_scorer(rmse_scorer, greater_is_better=False)

    # ----------------------------------------------------------------------
    #  Hyper-parameter search
    # ----------------------------------------------------------------------
    param_distributions = {
        "mlp__hidden_layer_sizes": [
            (20, 20, 20),
            (50, 50, 50),
            (100, 100),
            (50, 100, 50),
            (100, 100, 100),
            (100, 50, 25),
        ],
        "mlp__activation": ["relu"],
        "mlp__alpha": [1e-5, 1e-4, 1e-3, 1e-2],
        "mlp__batch_size": [128, 256, 512, 1024],
        "mlp__learning_rate_init": [1e-4, 1e-3, 1e-2],
        "mlp__solver": ["adam"],
    }

    # ----------------------------------------------------------------------
    # Define MLPRegressor + Pipeline
    # ----------------------------------------------------------------------
    mlp = MLPRegressor(
        max_iter=500,
        random_state=42
    )

    # Create a Pipeline with StandardScaler and MLP
    pipe = Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("mlp", mlp)
    ])

    # ----------------------------------------------------------------------
    # Define RandomizedSearchCV
    # ----------------------------------------------------------------------
    n_iter_search = 10  # Number of random combinations

    random_search = RandomizedSearchCV(
        estimator=pipe,   # The estimator is the pipeline
        param_distributions=param_distributions,
        n_iter=n_iter_search,
        scoring=scorer,
        cv=KFold(n_splits=5, shuffle=True, random_state=42),
        verbose=2,
        n_jobs=1,
        random_state=42,
        refit=True
    )

    # ----------------------------------------------------------------------
    # Start Random Search CV
    # ----------------------------------------------------------------------
    print("Launching RandomizedSearchCV...")
    random_search.fit(X_train, Y_train)   # X_train is not scaled, pipeline will scale it for each fold

    # ----------------------------------------------------------------------
    # Extract best model and parameters
    # ----------------------------------------------------------------------
    best_model = random_search.best_estimator_
    best_params = random_search.best_params_
    best_score = random_search.best_score_  # media del scorer (negativo)
    cv_results_all = random_search.cv_results_

    # -- Print results for tested model configurations
    print("**************** TESTED MODEL CONFIGURATIONS ***********************")
    for i, param in enumerate(cv_results_all["params"]):
        print(f"Test_{i+1}: {param} - Mean RMSE = {-cv_results_all['mean_test_score'][i]}")
    print("********************************************************************")

    # -- Print results for best parameters
    print("**************** BEST MODEL PARAMETERS ***********************")
    for k, v in best_params.items():
        print(f"  {k}: {v}")
    print(f"Best average score CV (scorer = RMSE_flat): {-best_score:.6f}")
    print("********************************************************************")

    # ----------------------------------------------------------------------
    # Assessing train/test with the best model
    # ----------------------------------------------------------------------
    Y_pred_train = best_model.predict(X_train)  # Pipeline scales internally the data
    Y_pred_test = best_model.predict(X_test)    # Pipeline scales internally the data

    # -- Compute RMSE per node of best model
    rmse_per_node_best_model = {
        "train": np.sqrt(np.mean((Y_train - Y_pred_train) ** 2, axis=0)),
        "test": np.sqrt(np.mean((Y_test - Y_pred_test) ** 2, axis=0))
    }

    # ----------------------------------------------------------------------
    # Save data
    # ----------------------------------------------------------------------
    save_pkl_file(rmse_per_node_best_model, os.path.join(output_dir, "rmse_per_node_random_search.pkl"))
    save_pkl_file(best_params, os.path.join(output_dir, "best_params.pkl"))
    save_pkl_file(cv_results_all, os.path.join(output_dir, "cv_results_all.pkl"))

    print("\nRandomizedSearchCV finished!.")
