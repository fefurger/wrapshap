import numpy as np
import pytest
from wrapshap import Wrapshap  # adapter l'import


def make_data(n=400, p=10, seed=0):
    """Régression synthétique : seules les variables 0, 1, 2 comptent."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    coef = np.zeros(p)
    coef[:3] = [3.0, 2.0, 1.0]
    base = 0.5
    y = base + X @ coef + 0.01 * rng.normal(size=n)

    # SHAP exact d'un modèle linéaire : coef * (x - moyenne), SANS la base value
    S = coef * (X - X.mean(axis=0))
    raw_pred = base + (S).sum(axis=1) + (X.mean(axis=0) @ coef)  # = f(x) du modèle linéaire
    names = [f"f{i}" for i in range(p)]

    split = int(0.8 * n)
    return dict(
        X_train=X[:split], X_test=X[split:],
        y_train=y[:split], y_test=y[split:],
        S_train=S[:split], S_test=S[split:],
        pred_train=raw_pred[:split], pred_test=raw_pred[split:],
        names=names,
    )


def build(d):
    # ADAPTER les noms d'arguments à la signature réelle du constructeur
    return Wrapshap(
        X_train=d["X_train"], X_test=d["X_test"],
        y_train=d["y_train"], y_test=d["y_test"],
        shap_train=d["S_train"], shap_test=d["S_test"],
        y_pred_train=d["pred_train"], y_pred_test=d["pred_test"],
        feature_names=d["names"], task_type="regression",
    )


def test_shape_contract():
    d = make_data()
    d["S_train"] = d["S_train"][:, :-1]  # S de mauvaise forme
    with pytest.raises((ValueError, AssertionError)):
        build(d)


@pytest.mark.parametrize("method", ["shapRFE", "shapFFS", "shapBFE"])
def test_informative_features_ranked_first(method):
    ws = build(make_data())
    ranking, metrics = getattr(ws, method)()
    top3 = set(list(ranking)[:3])  # adapter si ranking est autre chose qu'une liste de noms
    assert top3 == {"f0", "f1", "f2"}


def test_strategies_agree():
    ws = build(make_data())
    sets = [set(list(getattr(ws, m)()[0])[:3]) for m in ("shapRFE", "shapFFS", "shapBFE")]
    assert sets[0] == sets[1] == sets[2]


def test_surrogate_r2_is_high_with_informative_features():
    ws = build(make_data())
    ranking, _ = ws.shapFFS()
    # adapter à la signature de get_surrogate_metrics
    metrics = ws.get_surrogate_metrics(ranking)
    assert metrics is not None  # puis vérifier que R² > 0.99 à k=3 selon le format retourné
    
    
tf = pytest.importorskip("tensorflow")
from wrapshap.gpu_implementation import WrapshapGPU, print_XFFS_tree, plot_XFFS_tree

# réutiliser make_data() et build() de test_wrapshap.py (les mettre dans conftest.py)

def build_gpu(d):
    # ADAPTER les noms d'arguments à la signature réelle du constructeur
    return WrapshapGPU(
        X_train=d["X_train"], X_test=d["X_test"],
        y_train=d["y_train"], y_test=d["y_test"],
        shap_train=d["S_train"], shap_test=d["S_test"],
        y_pred_train=d["pred_train"], y_pred_test=d["pred_test"],
        feature_names=d["names"], task_type="regression",
    )
@pytest.mark.parametrize("method", ["shapFFS", "shapBFE"])
def test_gpu_recovers_informative_features(method):
    ws = build_gpu(make_data())          # même constructeur, classe GPU
    ranking, _ = getattr(ws, method)()
    assert set(list(ranking)[:3]) == {"f0", "f1", "f2"}

@pytest.mark.parametrize("method", ["shapFFS", "shapBFE"])
def test_cpu_gpu_same_subset(method):
    d = make_data()
    cpu = set(list(getattr(build(d), method)()[0])[:3])
    gpu = set(list(getattr(build_gpu(d), method)()[0])[:3])
    assert cpu == gpu

def test_shapRFE_from_gpu_class_runs():
    ranking, _ = build_gpu(make_data()).shapRFE()   # délègue au CPU
    assert set(list(ranking)[:3]) == {"f0", "f1", "f2"}

def test_shapNCK():
    ws = build_gpu(make_data(p=8))
    res = ws.shapNCK(k=3)                # adapter la signature
    assert res is not None               # puis vérifier que la meilleure combinaison = f0,f1,f2

def test_shapXFFS_and_tree_print(tmp_path):
    ws = build_gpu(make_data(p=8))
    tree = ws.shapXFFS(n=2, max_depth=4)              # adapter : profondeur et branchement petits
    print_XFFS_tree(tree,
                       metric ='train_pred_r2')              # adapter : export dans tmp_path, sans affichage
    plot_XFFS_tree(tree,
                       metric ='train_pred_r2')
    
    

from sklearn.datasets import make_classification, make_regression


# ---------------------------------------------------------------
# ZONE À ADAPTER (signatures réelles des classes wrappées)
# ---------------------------------------------------------------
def fit_wrapped(cls, X, y, names):
    """Construit la classe wrappée et lance l'entraînement + SHAP.
    ADAPTER : noms d'arguments du constructeur et méthode qui entraîne / calcule SHAP."""
    model = cls(X =X, y=y, feature_names=names)  # <- à adapter
    model.fit()      
    model.compute_shap_and_predictions()                                                   
    return model


def run_selection(model):
    """Retourne le classement (liste de noms) via shapFFS."""
    ranking, metrics = model.shapFFS()                                   # <- à adapter si besoin
    return list(ranking), metrics
# ---------------------------------------------------------------


def make_task(task, n=400, p=8, seed=0):
    if task == "regression":
        X, y = make_regression(n_samples=n, n_features=p, n_informative=2,
                               shuffle=False, noise=0.1, random_state=seed)
    else:
        X, y = make_classification(n_samples=n, n_features=p, n_informative=2,
                                   n_redundant=0, shuffle=False, random_state=seed)
    names = [f"f{i}" for i in range(p)]
    return X, y, names


def check_pipeline(cls, task):
    X, y,names = make_task(task)
    model = fit_wrapped(cls, X, y, names)
    ranking, metrics = run_selection(model)
    assert len(ranking) > 0
    assert metrics is not None
    # make_* avec shuffle=False : les variables informatives sont f0 et f1
    assert set(ranking[:2]) == {"f0", "f1"}


# ---------------- CPU ----------------
from wrapshap.already_wrapped import (
    WrappedRegressorXGB,
    WrappedBinaryClassifierXGB,
    WrappedRegressorLGB,
    WrappedBinaryClassifierLGB,
)

CPU_CASES = [
    (WrappedRegressorXGB, "regression"),
    (WrappedBinaryClassifierXGB, "classification"),
    (WrappedRegressorLGB, "regression"),
    (WrappedBinaryClassifierLGB, "classification"),
]

@pytest.mark.parametrize("cls,task", CPU_CASES, ids=lambda x: x.__name__ if isinstance(x, type) else x)
def test_already_wrapped_cpu(cls, task):
    check_pipeline(cls, task)


# ---------------- GPU (TensorFlow, CPU suffisant) ----------------
from wrapshap.gpu_implementation.already_wrapped_gpu import WrappedRegressorLGB_GPU , WrappedBinaryClassifierLGB_GPU, WrappedBinaryClassifierXGB_GPU, WrappedRegressorXGB_GPU

GPU_CLASS_NAMES = [
    ("WrappedRegressorXGB_GPU", "regression"),
    ("WrappedBinaryClassifierXGB_GPU", "classification"),
    ("WrappedRegressorLGB_GPU", "regression"),
    ("WrappedBinaryClassifierLGB_GPU", "classification"),
]  # <- noms exacts du module GPU à vérifier

@pytest.mark.parametrize("cls_name,task", GPU_CLASS_NAMES)
def test_already_wrapped_gpu(cls_name, task):
    pytest.importorskip("tensorflow")
    from wrapshap.gpu_implementation import already_wrapped_gpu as awg
    cls = getattr(awg, cls_name)   # sans skip : une erreur doit se voir
    check_pipeline(cls, task)