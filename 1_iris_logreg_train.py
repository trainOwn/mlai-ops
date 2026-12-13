"""Train logistic regression on Iris, tracked in MLflow. Usage: python 1_iris_logreg_train.py [C] [max_iter]"""
import sys

import mlflow
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.sklearn.autolog()
def main() -> None:
    C = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    max_iter = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    print("loading dataset..")
    X, y = load_iris(return_X_y=True)
    print("splitting dataset")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    mlflow.set_experiment("iris-logreg")
    with mlflow.start_run():
        params = {"C": C, "max_iter": max_iter}
        model = LogisticRegression(**params).fit(X_tr, y_tr)
        pred = model.predict(X_te)
        mlflow.log_params(params)
        mlflow.log_metrics({"accuracy": accuracy_score(y_te, pred), "f1_macro": f1_score(y_te, pred, average="macro")})
        mlflow.sklearn.log_model(model, name="model", input_example=X_te[:2])


if __name__ == "__main__":
    main()
