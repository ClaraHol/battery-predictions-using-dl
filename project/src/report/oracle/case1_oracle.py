"""Case 1 predictor adapted from the supplied case1_main.py.

The two inner CV functions below are copied from the release. Preserve the
random state after the last trial. The final fit uses the supplied outer split
and returns predictions for scoring outside the model, without plotting.
"""
import numpy as np
import optuna
from sklearn import linear_model
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.svm import SVR
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler

from data_preparation_k_fold import generate_data_list_k_fold

optuna.logging.set_verbosity(optuna.logging.ERROR)


def tune(stage0, stage50, trials=192):
    # The published code stops at 192 trials on this 240-point grid.
    search_space = {
        "alpha_f_sbi": np.arange(0.8, 1.2, 0.1).tolist(),
        "C_f_ope": np.arange(0.9, 1.5, 0.1).tolist(),
        "epsilon_f_ope": np.arange(0.1, 0.3, 0.1).tolist(),
        "l1_ratio": np.arange(0.4, 0.9, 0.1).tolist(),
        }

    sampler = optuna.samplers.GridSampler(search_space, seed=0)
    # create the optuna searching task, can load existing study, if already performed the study once
    study = optuna.create_study(study_name="search_record_for_k_fold",direction="maximize",sampler=sampler)

    def objective(trial):
        return objective_linear_k_fold(trial, *stage0[-2:], *stage50[-2:])

    study.optimize(objective, n_trials=trials, n_jobs=1)
    return study


def train_test_linear_model(coordinate_3d_list_train, data_list_train, coordinate_3d_list_test, data_list_test,
                            alpha_f_sbi, C_f_ope, epsilon_f_ope, feat_num,  l1_ratio):

    ### train and save a model (sklearn-elastic net) for each existing training data cluster
    model_parameters_train = []
    for i in range (len(coordinate_3d_list_train)):

        train_data = data_list_train[i]
        train_feature = train_data[:, :feat_num]
        train_efc = train_data[:, 28]

        ############################################################################
        # set the bad training features to be zeros or not
        k_value = 10 if train_feature.shape[1] > 10 else 5 if train_feature.shape[1] > 6 else 3 if train_feature.shape[1] > 3 else 1
        selector_f_regression = SelectKBest(score_func=mutual_info_regression, k=k_value)
        selector_f_regression.fit(train_feature, train_efc)
        feat_ex = np.argsort(-selector_f_regression.scores_)[(train_feature.shape[0]) - 1 :]
        train_feature[:, feat_ex] = 0
        ############################################################################

        # Train the Elastic-Net model for each operational condition cluster, record the model parameters
        f_sbi = linear_model.ElasticNet(alpha = alpha_f_sbi, random_state=0, l1_ratio=l1_ratio)
        f_sbi.fit(train_feature, train_efc)
        coefficients = f_sbi.coef_
        intercept = f_sbi.intercept_
        parameter = np.insert(coefficients, 0, intercept)
        model_parameters_train.append(parameter)

    f_ope_output = np.array(model_parameters_train)
    f_ope_input = np.array(coordinate_3d_list_train)

    ##### in this work we use a SVR model for the f-ope
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    test_coordinate_input = np.array(coordinate_3d_list_test)

    X_train = scaler_X.fit_transform(f_ope_input)
    X_test = scaler_X.transform(test_coordinate_input)
    y_train = scaler_y.fit_transform(f_ope_output)

    svr = SVR(kernel = 'rbf', C = C_f_ope, epsilon = epsilon_f_ope)
    f_ope = MultiOutputRegressor(svr)
    f_ope.fit(X_train, y_train)

    # Base-predictor's parameter obtained by SVR model's prediction
    y_pred = f_ope.predict(X_test)
    model_parameters_test = scaler_y.inverse_transform(y_pred)


    # Original prediction rule. Row IDs are carried outside the regressors.
    predictions = []
    for parameter, block in zip(model_parameters_test, data_list_test):
        model = linear_model.ElasticNet(alpha=1, random_state=0)
        model.coef_ = parameter[1:]
        model.intercept_ = parameter[0]
        predictions.append(np.abs(model.predict(block[:, :feat_num])))
    return np.concatenate(predictions)


def train_validation(coordinate_3d_list_train, data_list_train, coordinate_3d_list_test, data_list_test,
                            alpha_f_sbi, C_f_ope, epsilon_f_ope, feat_num,  l1_ratio):

    ### Same function as above, used only for the 5-fold validation process, return the loss on the validation data
    ### train and save a model (sklearn-elastic net) for each existing training data cluster
    model_parameters_train = []

    for i in range (len(coordinate_3d_list_train)):
        train_data = data_list_train[i]
        train_feature = train_data[:, :feat_num]
        train_efc = train_data[:, 28]

        k_value = 10 if train_feature.shape[1] > 10 else 5 if train_feature.shape[1] > 6 else 3 if train_feature.shape[1] > 3 else 1
        selector_f_regression = SelectKBest(score_func=mutual_info_regression, k=k_value)
        selector_f_regression.fit(train_feature, train_efc)
        feat_ex = np.argsort(-selector_f_regression.scores_)[(train_feature.shape[0]) - 1 :]
        train_feature[:, feat_ex] = 0
        ############################################################################

        f_sbi = linear_model.ElasticNet(alpha = alpha_f_sbi, random_state=0, l1_ratio=l1_ratio)
        f_sbi.fit(train_feature, train_efc)
        coefficients = f_sbi.coef_
        intercept = f_sbi.intercept_

        parameter = np.insert(coefficients, 0, intercept)
        model_parameters_train.append(parameter)

    f_ope_output = np.array(model_parameters_train)
    f_ope_input = np.array(coordinate_3d_list_train)

    ##### note that here use a SVR model for the f-ope
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    test_coordinate_input = np.array(coordinate_3d_list_test)

    X_train = scaler_X.fit_transform(f_ope_input)
    X_test = scaler_X.transform(test_coordinate_input)
    y_train = scaler_y.fit_transform(f_ope_output)

    svr = SVR(kernel = 'rbf', C = C_f_ope, epsilon = epsilon_f_ope)
    f_ope = MultiOutputRegressor(svr)
    f_ope.fit(X_train, y_train)

    y_pred = f_ope.predict(X_test)
    model_parameters_test = scaler_y.inverse_transform(y_pred)

    test_efc_list = []
    test_pred_list = []

    for j in range (len(coordinate_3d_list_test)):

        cur_parameter = model_parameters_test[j, :]
        test_gpr = linear_model.ElasticNet(alpha=1, random_state=0)
        test_gpr.coef_ = cur_parameter[1:]
        test_gpr.intercept_ = cur_parameter[0]

        cur_test_data = data_list_test[j]
        cur_test_sbi = cur_test_data[:, :feat_num]
        cur_test_efc = cur_test_data[:, 28]

        cur_test_pred = np.abs(test_gpr.predict(cur_test_sbi))

        for points_num in range(len(cur_test_pred)):
            test_efc_list.append(cur_test_efc[points_num])
            test_pred_list.append(cur_test_pred[points_num])

    test_efc_list = np.array(test_efc_list)
    test_pred_list = np.array(test_pred_list)
    loss_list = np.abs(test_efc_list - test_pred_list) / test_efc_list
    mape = np.mean(loss_list)
    return mape

# objective function for the k-fold validation process
# this objective is calculated one time for each trial in the grid search, compute the average loss on training split
def objective_linear_k_fold(trial, train_feat_0, train_label_0, train_feat_50, train_label_50):

    # define training hyperparameters and their corresponding grid
    alpha_f_sbi    = trial.suggest_float('alpha_f_sbi', 0.8, 1.2, step=0.1)
    C_f_ope        = trial.suggest_float('C_f_ope', 0.9, 1.5, step=0.1)
    epsilon_f_ope  = trial.suggest_float('epsilon_f_ope', 0.1, 0.3, step=0.1)
    l1_ratio       = trial.suggest_float('l1_ratio', 0.4, 0.9, step=0.1)

    coordinate_3d_list_train_efc0_fold, data_list_train_efc0_fold, coordinate_3d_list_test_efc0_fold, data_list_test_efc0_fold = generate_data_list_k_fold(0, 0, train_feat_0, train_label_0)
    coordinate_3d_list_train_efc50_fold, data_list_train_efc50_fold, coordinate_3d_list_test_efc50_fold, data_list_test_efc50_fold = generate_data_list_k_fold(50 ,0, train_feat_50, train_label_50)

    fold_num = len(coordinate_3d_list_train_efc0_fold)
    mape_records = []

    for i in range(fold_num):

        # coordinate_3d_list_train_efc0 = coordinate_3d_list_train_efc0_fold[i]
        coordinate_3d_list_train_efc50 = coordinate_3d_list_train_efc50_fold[i]
        # coordinate_3d_list_test_efc0 = coordinate_3d_list_test_efc0_fold[i]
        coordinate_3d_list_test_efc50 = coordinate_3d_list_test_efc50_fold[i]

        data_list_train_efc0 = data_list_train_efc0_fold[i]
        data_list_train_efc50 = data_list_train_efc50_fold[i]
        data_list_test_efc0 = data_list_test_efc0_fold[i]
        data_list_test_efc50 = data_list_test_efc50_fold[i]

        feat_num = 28
        coordinate_3d_list_test = coordinate_3d_list_test_efc50.copy()
        data_list_test = data_list_test_efc50.copy()
        for x in range(len(data_list_test_efc50)):
            data_list_test[x][:, 14:28] = np.abs(data_list_test_efc50[x][:, :14]-data_list_test_efc0[x][:, :14])

        coordinate_3d_list_train = coordinate_3d_list_train_efc50.copy()
        data_list_train = data_list_train_efc50.copy()
        for x in range(len(data_list_train_efc50)):
            data_list_train[x][:, 14:28] = np.abs(data_list_train_efc50[x][:, :14]-data_list_train_efc0[x][:, :14])

        all_feature_test = np.vstack(data_list_test)
        all_feature_train = np.vstack(data_list_train)
        all_feature = np.vstack((all_feature_train[:, :28], all_feature_test[:, :28]))

        mean_all = np.mean(all_feature, axis=0)
        std_all = np.std(all_feature, axis=0, ddof=1)
        for ind in range(len(data_list_train)):
            data_list_train[ind][:, :28] = (data_list_train[ind][:, :28] - mean_all) / std_all
        for ind in range(len(data_list_test)):
            data_list_test[ind][:, :28] = (data_list_test[ind][:, :28] - mean_all) / std_all

        # Drop small clusters AFTER computing the pooled statistics.
        rest_coord = []
        rest_data = []
        delete_v4 = []
        for x in range(len(data_list_train)):
            if data_list_train[x].shape[0] < 7:    ########### delete dataset with points fewer than 1,2,3,4...
                delete_v4.append(x)
                rest_coord.append(coordinate_3d_list_train[x])
                rest_data.append(data_list_train[x])
        sorted_delete_v4 = sorted(delete_v4, reverse=True)
        for index in sorted_delete_v4:
            del coordinate_3d_list_train[index]
            del data_list_train[index]

        mape = train_validation(coordinate_3d_list_train, data_list_train, coordinate_3d_list_test, data_list_test,
                                alpha_f_sbi, C_f_ope, epsilon_f_ope, feat_num,  l1_ratio)
        mape_records.append(mape)
        ave_mape = np.mean(np.array(mape_records))

    return -ave_mape


def predict(stage0, stage50, alpha_f_sbi, C_f_ope, epsilon_f_ope, l1_ratio):
    coordinate_3d_list_train_efc0, data_list_train_efc0, _, data_list_test_efc0 = stage0[:4]
    coordinate_3d_list_train_efc50, data_list_train_efc50, coordinate_3d_list_test_efc50, data_list_test_efc50 = stage50[:4]
    data_list_train_efc50 = [a.copy() for a in data_list_train_efc50]
    data_list_test_efc50 = [a.copy() for a in data_list_test_efc50]

    feat_num = 28
    coordinate_3d_list_test = coordinate_3d_list_test_efc50.copy()
    data_list_test = data_list_test_efc50.copy()
    for x in range(len(data_list_test_efc50)):
        data_list_test[x][:, 14:28] = np.abs(data_list_test_efc50[x][:, :14]-data_list_test_efc0[x][:, :14])

    coordinate_3d_list_train = coordinate_3d_list_train_efc50.copy()
    data_list_train = data_list_train_efc50.copy()
    for x in range(len(data_list_train_efc50)):
        data_list_train[x][:, 14:28] = np.abs(data_list_train_efc50[x][:, :14]-data_list_train_efc0[x][:, :14])

    all_feature_test = np.vstack(data_list_test)
    all_feature_train = np.vstack(data_list_train)

    all_feature = np.vstack((all_feature_train[:, :28], all_feature_test[:, :28]))
    mean_all = np.mean(all_feature, axis=0)
    std_all = np.std(all_feature, axis=0, ddof=1)
    for ind in range(len(data_list_train)):
        data_list_train[ind][:, :28] = (data_list_train[ind][:, :28] - mean_all) / std_all
    for ind in range(len(data_list_test)):
        data_list_test[ind][:, :28] = (data_list_test[ind][:, :28] - mean_all) / std_all

    # Drop small clusters AFTER computing the pooled statistics.
    rest_coord = []
    rest_data = []
    delete_v4 = []
    for x in range(len(data_list_train)):
        if data_list_train[x].shape[0] < 7:    ########### delete dataset with points fewer than 1,2,3,4...
            delete_v4.append(x)
            rest_coord.append(coordinate_3d_list_train[x])
            rest_data.append(data_list_train[x])
    sorted_delete_v4 = sorted(delete_v4, reverse=True)
    for index in sorted_delete_v4:
        del coordinate_3d_list_train[index]
        del data_list_train[index]

    return train_test_linear_model(coordinate_3d_list_train, data_list_train, coordinate_3d_list_test, data_list_test,
                            alpha_f_sbi, C_f_ope, epsilon_f_ope, feat_num,  l1_ratio)
