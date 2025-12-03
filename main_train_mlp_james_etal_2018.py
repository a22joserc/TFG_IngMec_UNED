import numpy as np
import os
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split, KFold
from math import sqrt
import pickle

def load_pkl_file(path_load_file: str):
    with open(path_load_file, 'rb') as file:
        return pickle.load(file)

def save_pkl_file(var_to_save, save_file_name:str) -> None:
    with open(save_file_name, 'wb') as file:
        pickle.dump(var_to_save, file)


def train_mlp_regressor(path_data: str, name_var: str, var_unit:str, out_dir:str, mlp_params: dict,
                        list_final_year:list[int]) -> None:
    # -- Create subfolder for variable
    path_save_subfolder = os.path.join(out_dir, name_var)
    os.makedirs(path_save_subfolder, exist_ok=True)

    # -- Define empty dictionaries to save the results for the different datasets
    mlp_results = {
        "rmse": {"train": {}, "test": {}},
        "rmse_per_node": {"train": {}, "test": {}},
        "Y_pred_dict": {"train": {}, "test": {}},
        "rmse_global_scores_cv": {},
        "rmse_per_node_cv": {}
    }

    # -- Instanciate object for k-fold validation
    kfold = KFold(n_splits=10, shuffle=True, random_state=42)

    # -- Loop over different end years
    for final_year in list_final_year:
        period = f"1980_{final_year}"
        print(f"Training MLP model with data from 1980 to {final_year}")

        # -- Load X and Y
        X = load_pkl_file(os.path.join(path_data, f"x_mlp_{name_var}_{period}.pkl"))
        Y = load_pkl_file(os.path.join(path_data, f"y_mlp_{name_var}_{period}.pkl"))

        # ---------------------------------------------------------------------

        # -- Split training and test data (90/10)
        X_train, X_test, Y_train, Y_test = train_test_split(
            X,
            Y,
            test_size=0.1,
            random_state=42,
            shuffle=True
        )

        # -- Data normalization (mean 0, variance 1)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # -- Instanciate mlp
        mlp = MLPRegressor(**mlp_params)

        # -- Training the MLP regressor
        mlp.fit(X_train_scaled, Y_train)

        # -- Prediction and evaluation
        Y_pred_train = mlp.predict(X_train_scaled)
        Y_pred_test = mlp.predict(X_test_scaled)
        # -- Fill in dictionaries
        mlp_results["Y_pred_dict"]["train"][period] = Y_pred_train
        mlp_results["Y_pred_dict"]["test"][period] = Y_pred_test

        # RMSE global
        mlp_results["rmse"]["train"][period] = sqrt(mean_squared_error(Y_train.flatten(), Y_pred_train.flatten()))
        mlp_results["rmse"]["test"][period] = sqrt(mean_squared_error(Y_test.flatten(), Y_pred_test.flatten()))
        print(f"RMSE global Train = {mlp_results['rmse']['train'][period]:.3f} {var_unit} - RMSE global Test = {mlp_results['rmse']['test'][period]:.3f} {var_unit}")

        # RMSE per node
        mlp_results["rmse_per_node"]["train"][period] = np.sqrt(np.mean((Y_train - Y_pred_train) ** 2, axis=0))
        mlp_results["rmse_per_node"]["test"][period] = np.sqrt(np.mean((Y_test - Y_pred_test) ** 2, axis=0))

        # k-fold validation
        list_rmse_global_scores_cv = []
        list_rmse_per_node_cv = []

        for train_idx_fold, test_idx_fold in kfold.split(X):
            # -- Refit scaler per fold
            sc_fold = StandardScaler()
            X_train_scaled_fold = sc_fold.fit_transform(X[train_idx_fold])
            X_test_scaled_fold = sc_fold.transform(X[test_idx_fold])
            Y_test_fold = Y[test_idx_fold]

            # -- New mlp per fold
            mlp_cv = MLPRegressor(**mlp_params)
            mlp_cv.fit(X_train_scaled_fold, Y[train_idx_fold])

            # -- Get y_prection fold
            Y_pred_test_fold = mlp_cv.predict(X_test_scaled_fold)

            list_rmse_global_scores_cv.append(sqrt(mean_squared_error(Y_pred_test_fold.flatten(), Y_test_fold.flatten())))
            list_rmse_per_node_cv.append(np.sqrt(np.mean((Y_pred_test_fold - Y_test_fold) ** 2, axis=0)))

        mlp_results["rmse_global_scores_cv"][period] = list_rmse_global_scores_cv
        mlp_results["rmse_per_node_cv"][period] = list_rmse_per_node_cv

        print(f"Validation k-fold (10 folds): RMSE global (1980 - {final_year}) = {np.mean(list_rmse_global_scores_cv):.3f} {var_unit}")

    # -- Save data
    save_pkl_file(mlp_results, os.path.join(path_save_subfolder, f"{name_var}_mlp_results.pkl"))


def main() -> None:
    # -- Path to data to train MLP model
    path_data_mlp = "..//Data_XY_ML"

    # -- Variable names
    list_var_name = [("Hsig", "m"), ("TPsmoo", "s"), ("Transp", "W/m")]

    # -- Output directory
    output_dir = ".//Outputs_MLP_Regressor_James_et_al_2018"
    os.makedirs(output_dir, exist_ok=True)

    # -- Define MLP model
    mlp_base_params = dict(
        hidden_layer_sizes=(20, 20, 20),
        activation='relu',
        solver='adam',
        alpha=1e-4,  # L2
        batch_size=512,
        max_iter=800,
        random_state=42,
        verbose=False
    )

    # -- Define the years to split the data for training to check the impact of training with 10, 20, 30 years
    list_year_end = [1989, 1999, 2009, 2019]

    # -- Train MLP regressor for each variable
    for var in list_var_name:
        print(f"******************** {var[0].upper()} MLP TRAINING ********************")
        train_mlp_regressor(path_data_mlp, var[0], var[1], output_dir, mlp_base_params, list_year_end)


if __name__ == "__main__":
   main()

