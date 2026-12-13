"""Fashion-MNIST MLP on GPU, tracked in MLflow. Usage: python 4_fashion_mnist_torch.py [epochs]"""
import sys

import mlflow
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

mlflow.set_tracking_uri("http://localhost:5000")  # needs `mlflow ui`/server running
mlflow.config.enable_system_metrics_logging()
mlflow.set_experiment("deeplearning exp")

assert torch.cuda.is_available(), "CUDA GPU not available"
dev = torch.device("cuda")

EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
LR, BATCH = 1e-3, 128

data = datasets.FashionMNIST("data", train=True, download=True, transform=transforms.ToTensor())
train_ds, val_ds = random_split(data, [54000, 6000], generator=torch.Generator().manual_seed(42))
train_dl = DataLoader(train_ds, BATCH, shuffle=True)
val_dl = DataLoader(val_ds, BATCH)

# 4 linear layers: 784 -> 512 -> 256 -> 128 -> 10
model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784, 512), nn.ReLU(), nn.Dropout(0.2),
    nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.2),
    nn.Linear(256, 128), nn.ReLU(),
    nn.Linear(128, 10),
).to(dev)
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=LR)


def run_epoch(dl, train: bool) -> tuple[float, float]:
    model.train(train)
    loss_sum = correct = n = 0
    with torch.set_grad_enabled(train):
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            out = model(x)
            loss = loss_fn(out, y)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
    return loss_sum / n, correct / n


with mlflow.start_run():
    mlflow.log_params({"epochs": EPOCHS, "lr": LR, "batch_size": BATCH, "layers": "784-512-256-128-10", "device": torch.cuda.get_device_name(0)})
    for epoch in range(EPOCHS):
        tl, ta = run_epoch(train_dl, True)
        vl, va = run_epoch(val_dl, False)
        mlflow.log_metric("train_loss", tl, step=epoch)
        mlflow.log_metric("train_accuracy", ta, step=epoch)
        mlflow.log_metric("val_loss", vl, step=epoch)
        mlflow.log_metric("val_accuracy", va, step=epoch)
        print(f"epoch {epoch}: train {tl:.3f}/{ta:.3f} val {vl:.3f}/{va:.3f}")

    # final model, registered as "fashion-mnist-mlp"
    model.cpu().eval()
    mlflow.pytorch.log_model(model, name="model", registered_model_name="fashion-mnist-mlp", input_example=torch.zeros(1, 1, 28, 28).numpy(), serialization_format="pickle")
