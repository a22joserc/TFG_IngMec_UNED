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


if __name__ == "__main__":

    # -- Output directory
    output_dir = ".//Outputs_MLP_V2"
    os.makedirs(output_dir, exist_ok=True)

    # -- Define empty dictionaries to save the results for the different datasets
    rmse = {"train": {}, "test": {}}
    rmse_per_node = {"train": {}, "test": {}}
    Y_pred_dict = {"train": {}, "test": {}}
    rmse_global_scores_cv = {}
    rmse_per_node_cv = {}

    # -- Instanciate object for k-fold validation
    kf = KFold(n_splits=10, shuffle=True, random_state=42)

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

    # -- Loop over different end years
    for year_end in list_year_end:
        period = f"1980_{year_end}"
        print(f"Training MLP model with data from 1980 to {year_end}")

        # -- Load X and Y
        X = load_pkl_file(f".//Data_SWAN_ML//x_mlp_{period}.pkl")
        Y = load_pkl_file(f".//Data_SWAN_ML//y_mlp_{period}.pkl")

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
        mlp = MLPRegressor(**mlp_base_params)

        # -- Training the MLP regressor
        mlp.fit(X_train_scaled, Y_train)

        # -- Prediction and evaluation
        Y_pred_train = mlp.predict(X_train_scaled)
        Y_pred_test = mlp.predict(X_test_scaled)
        # -- Fill in dictionaries
        Y_pred_dict["train"][period]= Y_pred_train
        Y_pred_dict["test"][period] = Y_pred_test

        # RMSE global
        rmse["train"][period] = sqrt(mean_squared_error(Y_train.flatten(), Y_pred_train.flatten()))
        rmse["test"][period] = sqrt(mean_squared_error(Y_test.flatten(), Y_pred_test.flatten()))
        print(f"RMSE global Train = {rmse['train'][period]:.3f} m - RMSE global Test = {rmse['test'][period]:.3f} m")

        # RMSE per node
        rmse_per_node["train"][period] = np.sqrt(np.mean((Y_train - Y_pred_train) ** 2, axis=0))
        rmse_per_node["test"][period] = np.sqrt(np.mean((Y_test - Y_pred_test) ** 2, axis=0))

        # k-fold validation
        list_rmse_global_scores_cv = []
        list_rmse_per_node_cv = []

        for train_idx_fold, test_idx_fold in kf.split(X):
            # -- Refit scaler per fold
            sc_fold = StandardScaler()
            X_train_scaled_fold = sc_fold.fit_transform(X[train_idx_fold])
            X_test_scaled_fold = sc_fold.transform(X[test_idx_fold])
            Y_test_fold = Y[test_idx_fold]

            # -- New mlp per fold
            mlp_cv = MLPRegressor(**mlp_base_params)
            mlp_cv.fit(X_train_scaled_fold, Y[train_idx_fold])

            # -- Get y_prection fold
            Y_pred_test_fold = mlp_cv.predict(X_test_scaled_fold)

            list_rmse_global_scores_cv.append(sqrt(mean_squared_error(Y_pred_test_fold.flatten(), Y_test_fold.flatten())))
            list_rmse_per_node_cv.append(np.sqrt(np.mean((Y_pred_test_fold - Y_test_fold)**2, axis=0)))

        rmse_global_scores_cv[period] = list_rmse_global_scores_cv
        rmse_per_node_cv[period] = list_rmse_per_node_cv

        print(f"Validation k-fold (10 folds): RMSE global (1980 - {year_end}) = {np.mean(list_rmse_global_scores_cv):.3f} m")

    # -- Save data
    save_pkl_file(rmse, os.path.join(output_dir, "rmse_global.pkl"))
    save_pkl_file(rmse_per_node, os.path.join(output_dir, "rmse_per_node.pkl"))
    save_pkl_file(rmse_global_scores_cv, os.path.join(output_dir, "rmse_global_scores_cv.pkl"))
    save_pkl_file(rmse_per_node_cv, os.path.join(output_dir, "rmse_per_node_cv.pkl"))
    save_pkl_file(Y_pred_dict, os.path.join(output_dir, "Y_pred.pkl"))

