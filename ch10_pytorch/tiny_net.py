"""Chapter 10: learn y = 2x + 1 with a tiny neural network. Run: python ch10_pytorch/tiny_net.py"""
import torch
import torch.nn as nn


def train(epochs: int = 500, seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    x = torch.linspace(-5, 5, 200).unsqueeze(1)
    y = 2 * x + 1 + 0.3 * torch.randn_like(x)
    model = nn.Sequential(nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, 1))
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()
    for epoch in range(epochs):
        loss = loss_fn(model(x), y)        # 1-2: forward pass and loss
        opt.zero_grad()
        loss.backward()                    # 3: backpropagation
        opt.step()                         # 4: update weights
        if epoch % 100 == 0:
            print(f"epoch {epoch:3d}  loss {loss.item():.3f}")
    return model


if __name__ == "__main__":
    m = train()
    print("prediction for x=3:", round(m(torch.tensor([[3.0]])).item(), 2), "(expected about 7)")
