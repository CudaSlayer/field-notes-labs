import numpy as np

X = np.array([-2., -1., 0., 1., 2.])
Y = X ** 2
relu = lambda z: np.maximum(0.0, z)

q = 0.0
for step in range(121):
    pred = np.abs(X) + q * (relu(X - 1) + relu(-X - 1))
    loss = np.mean((pred - Y) ** 2)
    probe = 1.5 + q / 2
    if step in (0, 1, 34, 60, 120):
        print(step, round(q, 4), round(loss, 5), round(probe, 4))
    if step == 120:
        break
    grad = np.mean(2 * (pred - Y) * (relu(X - 1) + relu(-X - 1)))
    q -= 0.05 * grad

import numpy as np

X = np.array([-2., -1., 0., 1., 2.])
Y = X ** 2
LR = 0.05

def run(kind):
    use_relu = kind == "relu"
    c = 0.0 if use_relu else 2.0
    v = np.ones(4 if use_relu else 2)
    w = np.array([1., -1., 1., -1.]) if use_relu else np.array([1., -1.])
    b = np.array([-0.25, -0.25, -1.75, -1.75]) if use_relu else np.zeros(2)

    for step in range(1, 601):
        z = X[:, None] * w[None, :] + b[None, :]
        h = np.maximum(0., z) if use_relu else np.tanh(z)
        pred = c + h @ v
        d = 2 * (pred - Y) / len(X)

        dh = (z > 0) if use_relu else (1 - h ** 2)
        gc = d.sum()
        gv = h.T @ d
        gb = (d[:, None] * v[None, :] * dh).sum(axis=0)
        gw = (d[:, None] * v[None, :] * dh * X[:, None]).sum(axis=0)

        c -= LR * gc
        v -= LR * gv
        b -= LR * gb
        w -= LR * gw

        if step in (1, 60, 600):
            z = X[:, None] * w[None, :] + b[None, :]
            h = np.maximum(0., z) if use_relu else np.tanh(z)
            pred = c + h @ v
            loss = np.mean((pred - Y) ** 2)
            h15 = np.maximum(0., 1.5 * w + b) if use_relu else np.tanh(1.5 * w + b)
            probe = c + h15 @ v
            print(kind, step, f"{loss:.3e}", f"{probe:.6f}")

run("relu")
run("tanh")
