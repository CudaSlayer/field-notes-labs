import torch

x = torch.tensor([-2., -1., 0., 1., 2.])
y = 2 * x
w = torch.zeros(1, requires_grad=True)
lr = 0.05

for step in range(60):
    pred = w * x
    loss = ((pred - y) ** 2).mean()
    loss.backward()
    if step < 3:
        print(f"{w.item():.4f} {loss.item():.4f}")
    with torch.no_grad():
        w -= lr * w.grad
    w.grad.zero_()

with torch.no_grad():
    final_loss = ((w * x - y) ** 2).mean()
print(f"{w.item():.4f} {final_loss.item():.4f}")
