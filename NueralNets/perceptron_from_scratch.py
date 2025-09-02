import torch
import wandb
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# -----------------------------
# 0. Initialize wandb
#pip install wandb
# -----------------------------
wandb.init(
    project="perceptron-iris",   # change to your project name
    config={
        "learning_rate": 0.01,
        "epochs": 1000,
        "dataset": "Iris (binary Setosa vs Non-Setosa)"
    }
)

# -----------------------------
# 1. Load and preprocess dataset
# -----------------------------
iris = load_iris()
X = iris.data
y = iris.target
print(X.shape, y.shape)
# Binary classification: Setosa (0) vs Non-Setosa (1)
y = (y != 0).astype(int)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Normalize
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Convert to torch
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)

# -----------------------------
# 2. Define Perceptron
# -----------------------------
class Perceptron:
    def __init__(self, input_dim):
        self.W = torch.randn(input_dim, 1, requires_grad=True, dtype=torch.float32)
        self.b = torch.zeros(1, requires_grad=True, dtype=torch.float32)

    def forward(self, x):
        return torch.sigmoid(x @ self.W + self.b)

# -----------------------------
# 3. Training loop with wandb
# -----------------------------
cfg = wandb.config
model = Perceptron(X_train.shape[1])

for epoch in range(cfg.epochs):
    y_pred = model.forward(X_train)

    # Binary cross entropy
    loss = -(y_train * torch.log(y_pred + 1e-8) + (1 - y_train) * torch.log(1 - y_pred + 1e-8)).mean()
    loss.backward()

    # Update params
    with torch.no_grad():
        model.W -= cfg.learning_rate * model.W.grad
        model.b -= cfg.learning_rate * model.b.grad

    # Zero gradients
    model.W.grad.zero_()
    model.b.grad.zero_()

    # Accuracy on train set
    with torch.no_grad():
        preds = (y_pred >= 0.5).float()
        acc = (preds.eq(y_train).sum().item()) / y_train.shape[0]

    # log to wandb
    wandb.log({"epoch": epoch+1, "loss": loss.item(), "train_acc": acc})

    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{cfg.epochs}], Loss: {loss.item():.4f}, Train Acc: {acc*100:.2f}%")

# -----------------------------
# 4. Final evaluation
# -----------------------------
with torch.no_grad():
    y_pred_test = model.forward(X_test)
    y_pred_labels = (y_pred_test >= 0.5).float()
    test_acc = (y_pred_labels.eq(y_test).sum().item()) / y_test.shape[0]

print(f"\nFinal Test Accuracy: {test_acc*100:.2f}%")
wandb.log({"test_acc": test_acc})
wandb.finish()
