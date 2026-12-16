"""Train-only fitsから再現可能な設定と実測パラメータ状態を抽出する。"""
import math

import numpy as np
from sklearn.cluster import KMeans, kmeans_plusplus
from sklearn.utils import check_random_state


def _python_value(value):
    """NumPy値をJSONで記録できるPython値へ変換する。"""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        # XGBoost の missing=nan（既定）は JSON に書けないため null にする。
        return None
    if isinstance(value, tuple):
        return [_python_value(item) for item in value]
    if isinstance(value, list):
        return [_python_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _python_value(item) for key, item in value.items()}
    return value


def model_hyperparameters(model):
    """各Pipeline段階の固定設定を、前処理を含めて返す。"""
    return {
        name: _python_value(step.get_params(deep=False))
        for name, step in model.named_steps.items()
    }


def classifier_state(method, model, feature_ids, convergence_warning_count=0):
    """実験のTrain全体でfitした分類器の初期・適合状態を要約する。"""
    steps = model.named_steps
    scaler = steps["standardscaler"]
    estimator_name, estimator = list(steps.items())[-1]
    state = {
        "scaler_samples": int(scaler.n_samples_seen_),
        "scaler_mean_range": [float(np.min(scaler.mean_)), float(np.max(scaler.mean_))],
        "scaler_scale_range": [float(np.min(scaler.scale_)), float(np.max(scaler.scale_))],
        "model": {},
    }
    summary = state["model"]
    if "pca" in steps:
        pca = steps["pca"]
        coefficients = estimator.coef_[0]
        order = np.argsort(np.abs(coefficients))[::-1][:5]
        component_order = np.argsort(pca.explained_variance_ratio_)[::-1][:3]
        summary.update({
            "n_components": int(pca.n_components_),
            "retained_variance_ratio": float(np.sum(pca.explained_variance_ratio_)),
            "component_variance_ratios": [float(pca.explained_variance_ratio_[i]) for i in component_order],
            "initial_coefficient_l2_norm": 0.0,
            "coefficient_l2_norm": float(np.linalg.norm(coefficients)),
            "intercept": float(estimator.intercept_[0]),
            "initial_intercept": 0.0,
            "top_component_coefficients": [
                {"component": int(i + 1), "value": float(coefficients[i])} for i in order],
            "top_component_loadings": [
                {"component": int(component + 1), "feature_id": feature_ids[int(feature)],
                 "value": float(pca.components_[component, feature])}
                for component in component_order
                for feature in np.argsort(np.abs(pca.components_[component]))[::-1][:3]
            ],
            "n_iter": int(np.asarray(estimator.n_iter_).max()),
        })
    elif hasattr(estimator, "coef_"):
        coefficients = estimator.coef_[0]
        order = np.argsort(np.abs(coefficients))[::-1][:5]
        summary.update({
            "initialization": {"weights": 0.0, "intercept": 0.0},
            "coefficient_l2_norm": float(np.linalg.norm(coefficients)),
            "intercept": float(estimator.intercept_[0]),
            "top_features": [
                {"feature_id": feature_ids[int(i)], "value": float(coefficients[i])} for i in order],
            "n_iter": int(np.asarray(estimator.n_iter_).max()),
        })
        if method == "Linear SVM":
            # 固定設定（L2・squared hinge・ovr）ではdual="auto"が標本数と列数で解決される。
            resolved_dual = getattr(estimator, "_dual", None)
            if resolved_dual is None:
                resolved_dual = (int(scaler.n_samples_seen_) < len(feature_ids)
                                 if estimator.dual == "auto" else bool(estimator.dual))
            summary["resolved_dual"] = bool(resolved_dual)
    elif hasattr(estimator, "support_vectors_"):
        coefficients = estimator.dual_coef_[0]
        order = np.argsort(np.abs(coefficients))[::-1][:5]
        summary.update({
            "initialization": {"dual_coefficients": 0.0},
            "support_vector_counts": estimator.n_support_.astype(int).tolist(),
            "dual_coefficient_abs_range": [float(np.min(np.abs(coefficients))),
                                            float(np.max(np.abs(coefficients)))],
            "intercept": float(estimator.intercept_[0]),
            "effective_gamma": float(estimator._gamma),
            "top_support_vectors": [
                {"train_row": int(estimator.support_[i]), "dual_coefficient": float(coefficients[i]),
                 "class_sign": int(np.sign(coefficients[i]))} for i in order],
            "n_iter": int(np.asarray(estimator.n_iter_).max()),
        })
    elif "randomforestclassifier" in steps or "extratreesclassifier" in steps:
        forest = estimator
        depths = np.asarray([tree.tree_.max_depth for tree in forest.estimators_], dtype=int)
        leaves = np.asarray([tree.tree_.n_leaves for tree in forest.estimators_], dtype=int)
        order = np.argsort(forest.feature_importances_)[::-1][:5]
        summary.update({
            "trees": int(len(forest.estimators_)),
            "mean_depth": float(np.mean(depths)), "max_depth": int(np.max(depths)),
            "mean_leaves": float(np.mean(leaves)),
            "top_feature_importances": [
                {"feature_id": feature_ids[int(i)], "value": float(forest.feature_importances_[i])}
                for i in order],
        })
    elif "lgbmclassifier" in steps or "xgbclassifier" in steps:
        # 勾配ブースティングは木の本数と特徴量重要度（LightGBM は分割回数、XGBoost は gain）を記録する。
        if "lgbmclassifier" in steps:
            trees = int(estimator.booster_.num_trees())
        else:
            trees = int(estimator.get_booster().num_boosted_rounds())
        order = np.argsort(estimator.feature_importances_)[::-1][:5]
        summary.update({
            "trees": trees,
            "top_feature_importances": [
                {"feature_id": feature_ids[int(i)], "value": float(estimator.feature_importances_[i])}
                for i in order],
        })
    elif "recordingmlpclassifier" in estimator_name:
        initial = estimator.initial_coefs_
        first_weights, fitted_first = initial[0], estimator.coefs_[0]
        output_order = np.argsort(np.abs(estimator.coefs_[-1][:, 0]))[::-1][:8]
        summary.update({
            "hidden_layer_sizes": list(estimator.hidden_layer_sizes),
            "initial_weight_l2_norms": [float(np.linalg.norm(weights)) for weights in initial],
            "fitted_weight_l2_norms": [float(np.linalg.norm(weights)) for weights in estimator.coefs_],
            "initial_bias_l2_norms": [float(np.linalg.norm(bias)) for bias in estimator.initial_intercepts_],
            "fitted_bias_l2_norms": [float(np.linalg.norm(bias)) for bias in estimator.intercepts_],
            "top_input_hidden_edges": [
                {"feature_id": feature_ids[int(feature_index)],
                 "hidden_unit": int(hidden_unit + 1),
                 "initial_weight": float(first_weights[feature_index, hidden_unit]),
                 "fitted_weight": float(fitted_first[feature_index, hidden_unit])}
                for hidden_unit in output_order[:4]
                for feature_index in [int(np.argmax(np.abs(fitted_first[:, hidden_unit])))]],
            "top_hidden_output_edges": [
                {"hidden_unit": int(i + 1),
                 "initial_weight": float(initial[-1][i, 0]),
                 "fitted_weight": float(estimator.coefs_[-1][i, 0])}
                for i in output_order],
            "n_iter": int(estimator.n_iter_),
            "loss": float(estimator.loss_),
            "convergence_warning_count": int(convergence_warning_count),
        })
    else:
        summary.update({
            "stored_rows": int(estimator._fit_X.shape[0]),
            "stored_features": int(estimator._fit_X.shape[1]),
            "weights": estimator.weights,
            "optimized_coefficients": False,
        })
    return state


def matched_kmeans_initialization(x, fitted_model):
    """n_init回のk-means++開始点を再現し、採用された開始点を最終重心に対応づける。"""
    if fitted_model.init != "k-means++" or not isinstance(fitted_model.n_init, int):
        raise ValueError("Initial-centroid tracing expects explicit k-means++ and integer n_init")
    x_array = np.array(x, copy=True, order="C")
    x_mean = x_array.mean(axis=0)
    x_centered = x_array - x_mean
    random_state = check_random_state(fitted_model.random_state)
    for restart in range(1, fitted_model.n_init + 1):
        initial_centers, _ = kmeans_plusplus(
            x_centered, n_clusters=fitted_model.n_clusters, random_state=random_state)
        initial_centers = initial_centers + x_mean
        candidate = KMeans(
            n_clusters=fitted_model.n_clusters, init=initial_centers, n_init=1,
            max_iter=fitted_model.max_iter, tol=fitted_model.tol,
            random_state=fitted_model.random_state, algorithm=fitted_model.algorithm,
            copy_x=fitted_model.copy_x,
        ).fit(x_array)
        direct_error = np.max(np.abs(candidate.cluster_centers_ - fitted_model.cluster_centers_))
        swapped_error = np.max(np.abs(candidate.cluster_centers_[::-1] - fitted_model.cluster_centers_))
        if (np.isclose(candidate.inertia_, fitted_model.inertia_, rtol=1e-7, atol=1e-8)
                and min(direct_error, swapped_error) <= 1e-7):
            return restart, initial_centers
    raise RuntimeError("Could not match the fitted K-means solution to its k-means++ start")


def kmeans_state(model, feature_ids, x_train):
    """K-meansの標準化器と初期重心から最終重心への実測変化を返す。"""
    scaler, clusterer = model.steps[0][1], model.steps[-1][1]
    scaled_train = scaler.transform(x_train)

    restart, initial = matched_kmeans_initialization(scaled_train, clusterer)
    centers = clusterer.cluster_centers_
    direct = sum(np.linalg.norm(initial[i] - centers[i]) for i in range(2))
    swapped = sum(np.linalg.norm(initial[i] - centers[1 - i]) for i in range(2))
    if swapped < direct:
        initial = initial[::-1]
    changes = centers - initial
    scores = np.max(np.abs(changes), axis=0)
    order = np.argsort(scores)[::-1][:5]
    return {
        "scaler_samples": int(scaler.n_samples_seen_),
        "scaler_mean_range": [float(np.min(scaler.mean_)), float(np.max(scaler.mean_))],
        "scaler_scale_range": [float(np.min(scaler.scale_)), float(np.max(scaler.scale_))],
        "model": {
            "inertia": float(clusterer.inertia_), "n_iter": int(clusterer.n_iter_),
            "initialization": {"method": "k-means++", "restarts": int(clusterer.n_init),
                               "selected_restart": restart},
            "center_distance": float(np.linalg.norm(centers[0] - centers[1])),
            "initial_to_final_parameter_changes": [
                {"feature_id": feature_ids[int(i)],
                 "initial_center_0": float(initial[0, i]), "final_center_0": float(centers[0, i]),
                 "initial_center_1": float(initial[1, i]), "final_center_1": float(centers[1, i]),
                 "max_abs_change": float(scores[i])} for i in order],
        },
    }
