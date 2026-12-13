<div align="center">

<h1>🧪 MLOps Playground</h1>

<p><b>Experiment tracking, hyperparameter tuning and model registry with MLflow</b></p>

<p>
  <img src="https://img.shields.io/badge/python-3.12-blue?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/MLflow-3.x-0194E2?logo=mlflow&logoColor=white" alt="MLflow">
  <img src="https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Optuna-HPO-5C6BC0" alt="Optuna">
</p>

</div>

---

## 📦 What's inside

<table>
  <tr>
    <th>Script</th>
    <th>Dataset</th>
    <th>Model</th>
    <th>MLflow experiment</th>
  </tr>
  <tr>
    <td><code>1_iris_logreg_train.py</code></td>
    <td>Iris</td>
    <td>Logistic Regression</td>
    <td><code>iris-logreg</code></td>
  </tr>
  <tr>
    <td><code>2_iris_inference.py</code></td>
    <td>Iris</td>
    <td>Loads registered model <code>models:/test/1</code></td>
    <td>—</td>
  </tr>
  <tr>
    <td><code>3_california_rf_optuna.py</code></td>
    <td>California Housing</td>
    <td>Random Forest Regressor + Optuna</td>
    <td><code>classic-ml</code></td>
  </tr>
  <tr>
    <td><code>4_fashion_mnist_torch.py</code></td>
    <td>Fashion-MNIST</td>
    <td>4-layer MLP (PyTorch, GPU)</td>
    <td><code>deeplearning exp</code></td>
  </tr>
</table>

## ⚙️ Setup

```bash
conda create -n py312 python=3.12 -y
conda activate py312

# PyTorch with CUDA: pick the right command at https://pytorch.org
pip install -r requirements.txt
```

## 🚀 Usage

**1. Start the MLflow server** (keep it running in its own terminal, the scripts log to `http://localhost:5000`):

```bash
mlflow server
```

**2. Run the scripts:**

<details open>
<summary><b>Iris – Logistic Regression</b></summary>

```bash
python 1_iris_logreg_train.py            # defaults: C=1.0, max_iter=200
python 1_iris_logreg_train.py 0.1 500    # C=0.1, max_iter=500
```
Logs params, `accuracy`, `f1_macro` and the model.
</details>

<details>
<summary><b>Iris – Inference on a registered model</b></summary>

```bash
python 2_iris_inference.py 6.3 3.3 6.0 2.5
```
Arguments: sepal length, sepal width, petal length, petal width (cm).
</details>

<details>
<summary><b>California Housing – Random Forest + Optuna</b></summary>

```bash
python 3_california_rf_optuna.py 20      # 20 Optuna trials
```
Tunes `rf_max_depth`, `rf_n_estimators` and `rf_max_features` with `trial.suggest_int`.
Each trial is an MLflow run with params, `rmse` / `mae` / `r2` and its own logged model.
</details>

<details>
<summary><b>Fashion-MNIST – PyTorch MLP (GPU)</b></summary>

```bash
python 4_fashion_mnist_torch.py 10       # 10 epochs
```
Logs `train_loss`, `train_accuracy`, `val_loss`, `val_accuracy` per epoch plus
GPU / CPU system metrics, and registers the final model as `fashion-mnist-mlp`.
Requires a CUDA GPU.
</details>

## 📊 Tracking UI

Open <a href="http://localhost:5000">http://localhost:5000</a> to compare runs, view system metrics and browse the model registry.

## 📝 Notes

- Models are saved with `cloudpickle` / `pickle` serialization, so only load models from a tracking server you trust.
- `mlflow.db`, `mlruns/`, `mlartifacts/` and `data/` are git-ignored.

<div align="center"><sub>Built with ❤️ and MLflow</sub></div>
