import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import os

# basic setup
torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 128
epochs = 30
lr = 1e-3
lambdas = [0.1, 0.5, 1.0]
data_dir = "./data"
save_dir = "tredence"
os.makedirs(save_dir, exist_ok=True)
log_file = open(os.path.join(save_dir, "log.txt"), "w", encoding="utf-8")

def log(x):
    print(x)
    log_file.write(x + "\n")

# prunable layers
class PrunableConv2d(nn.Module):
    def __init__(self, in_c, out_c, k, padding=1):
        super().__init__()
        self.padding = padding
        self.weight = nn.Parameter(torch.empty(out_c, in_c, k, k))
        self.bias = nn.Parameter(torch.zeros(out_c))

        # gate values
        self.gate_scores = nn.Parameter(torch.randn_like(self.weight) * 0.1)
        nn.init.kaiming_normal_(self.weight)

    def forward(self, x):
        gates = torch.sigmoid(self.gate_scores)
        w = self.weight * gates
        return F.conv2d(x, w, self.bias, padding=self.padding)


class PrunableLinear(nn.Module):
    def __init__(self, in_f, out_f):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        self.bias = nn.Parameter(torch.zeros(out_f))
        self.gate_scores = nn.Parameter(torch.randn_like(self.weight) * 0.1)
        nn.init.kaiming_normal_(self.weight)

    def forward(self, x):
        gates = torch.sigmoid(self.gate_scores)
        w = self.weight * gates
        return F.linear(x, w, self.bias)

# model
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = PrunableConv2d(3, 32, 3)
        self.conv2 = PrunableConv2d(32, 64, 3)
        self.conv3 = PrunableConv2d(64, 128, 3)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = PrunableLinear(128 * 4 * 4, 256)
        self.fc2 = PrunableLinear(256, 10)
        self.drop = nn.Dropout(0.3)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = F.relu(self.conv3(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.drop(F.relu(self.fc1(x)))
        x = self.fc2(x)
        return x 

# data
def get_data():
    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010))
    ])

    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010))
    ])
    train = datasets.CIFAR10(data_dir, train=True, download=True, transform=train_tf)
    test = datasets.CIFAR10(data_dir, train=False, download=True, transform=test_tf)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test, batch_size=batch_size)
    return train_loader, test_loader

# sparsity loss
def sparsity_loss(model):
    loss = 0
    count = 0
    for m in model.modules():
        if isinstance(m, (PrunableConv2d, PrunableLinear)):
            g = torch.sigmoid(m.gate_scores)
            loss += g.mean()
            count += 1

    return loss / count

# eval
def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0

    pruned = 0
    total_w = 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)

            out = model(x)
            pred = out.argmax(1)

            correct += (pred == y).sum().item()
            total += y.size(0)

    for m in model.modules():
        if isinstance(m, (PrunableConv2d, PrunableLinear)):
            g = torch.sigmoid(m.gate_scores)
            total_w += g.numel()
            pruned += (g < 0.2).sum().item()

    acc = correct / total
    sparsity = pruned / total_w * 100

    return acc, sparsity

# plot
def plot(model, l):
    vals = []

    for m in model.modules():
        if isinstance(m, (PrunableConv2d, PrunableLinear)):
            g = torch.sigmoid(m.gate_scores).cpu().detach().numpy()
            vals.extend(g.flatten())

    plt.hist(vals, bins=50)
    plt.title(f"lambda={l}")
    plt.savefig(os.path.join(save_dir, f"gates_{l}.png"))
    plt.close()

# training
def run(l):
    log(f"\nRunning lambda = {l}")

    train_loader, test_loader = get_data()
    model = Net().to(device)
    opt = optim.Adam(model.parameters(), lr=lr)

    for e in range(epochs):
        model.train()
        total_loss = 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            ce = F.cross_entropy(out, y)
            sp = sparsity_loss(model)
            loss = ce + l * 50 * sp
            opt.zero_grad()
            loss.backward()
            opt.step()

            total_loss += loss.item()

        acc, spv = evaluate(model, test_loader)

        log(f"Epoch {e+1} | Loss {total_loss:.2f} | Acc {acc:.4f} | Sparsity {spv:.2f}%")

    torch.save(model.state_dict(), os.path.join(save_dir, f"model_{l}.pt"))
    plot(model, l)

    return acc, spv

# main
if __name__ == "__main__":
    results = []

    for l in lambdas:
        a, s = run(l)
        results.append((l, a, s))

    log("\nFinal Results")
    for l, a, s in results:
        log(f"{l} -> Acc {a:.4f}, Sparsity {s:.2f}%")

    log_file.close()