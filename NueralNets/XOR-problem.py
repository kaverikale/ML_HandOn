import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import imageio

# ----------------------------
# 1. XOR dataset
# ----------------------------
X = torch.tensor([[0,0],[0,1],[1,0],[1,1]], dtype=torch.float32)
y = torch.tensor([0,1,1,0], dtype=torch.long)

# ----------------------------
# 2. Define MLP with hidden layer
# ----------------------------
class XORNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 4)    # hidden layer
        self.fc2 = nn.Linear(4, 2)    # output layer

    def forward(self, x):
        x = torch.tanh(self.fc1(x))   # nonlinear hidden layer
        x = self.fc2(x)               # logits
        return x

model = XORNet()
print(model)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
criterion = nn.CrossEntropyLoss()

# ----------------------------
# 3. Visualization helper
# ----------------------------
frames = []

def plot_decision_boundary(epoch):
    xx, yy = np.meshgrid(np.linspace(-0.5, 1.5, 200),
                         np.linspace(-0.5, 1.5, 200))
    grid = torch.tensor(np.c_[xx.ravel(), yy.ravel()], dtype=torch.float32)
    with torch.no_grad():
        logits = model(grid)
        Z = torch.argmax(F.softmax(logits, dim=1), axis=1).reshape(xx.shape)

    plt.figure(figsize=(5,5))
    plt.contourf(xx, yy, Z, alpha=0.6, cmap="coolwarm")
    plt.scatter(X[:,0], X[:,1], c=y, cmap="coolwarm", edgecolors="k", s=100)
    plt.title(f"Decision Boundary at Epoch {epoch}")
    plt.savefig(f"frame_{epoch}.png")
    plt.close()
    frames.append(imageio.imread(f"frame_{epoch}.png"))

# ----------------------------
# 4. Training loop
# ----------------------------
epochs = 2000
for epoch in range(1, epochs+1):
    logits = model(X)
    loss = criterion(logits, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 200 == 0:
        print(f"Epoch {epoch}/{epochs}, Loss={loss.item():.4f}")
        plot_decision_boundary(epoch)

# ----------------------------
# 5. Save GIF
# ----------------------------
imageio.mimsave("xor_solution.gif", frames, fps=3)

print("✅ Training complete — GIF saved as xor_solution.gif")
