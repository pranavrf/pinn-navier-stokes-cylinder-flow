"""
Physics-informed neural network (PINN) for steady 2D laminar flow past a cylinder.

The network solves the steady, incompressible Navier-Stokes equations in a
1.0 x 0.4 m channel with a cylinder of diameter 0.1 m centred at (0.2, 0.2) m,
and predicts the velocity components u, v and the pressure p. No simulation
data is used for training, only the governing equations and the boundary
conditions.

The equations use the mixed-variable form of Rao, Sun and Liu (2020). The
network also outputs the stress components sig_xx, sig_xy and sig_yy, so only
first derivatives are needed.

Run with
    pip install -r requirements.txt
    python pinn_cylinder_flow.py

Training takes about one hour on a GPU. The trained weights (weight.pt) and the
loss plot (loss_curve.png) are saved to SAVE_PATH.
"""

import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from pyDOE import lhs
from torch.autograd import grad

SAVE_PATH = "outputs"   # folder for weight.pt and loss_curve.png

# Fixed seeds make the sampled points and the initial weights repeatable
np.random.seed(0)
torch.manual_seed(0)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Geometry and training points
# ---------------------------------------------------------------------------

# Domain limits (m)
x_min, x_max = 0.0, 1.0
y_min, y_max = 0.0, 0.4

# Cylinder radius and centre (m)
r = 0.05
xc, yc = 0.2, 0.2

lb = np.array([x_min, y_min])   # lower corner of the domain
ub = np.array([x_max, y_max])   # upper corner of the domain

# Number of training points
N_b = 200     # inlet points (and, separately, outlet points)
N_w = 400     # points on each wall
N_s = 200     # points on the cylinder surface
N_c = 40000   # collocation points over the whole domain
N_r = 10000   # extra collocation points around the cylinder


def getData():
    # Inlet (x = 0): parabolic u with a peak of 1 m/s at mid-height, v = 0
    inlet_x = np.zeros((N_b, 1))
    inlet_y = np.random.uniform(y_min, y_max, (N_b, 1))
    inlet_u = 4 * inlet_y * (0.4 - inlet_y) / (0.4 ** 2)
    inlet_v = np.zeros((N_b, 1))
    inlet_xy = np.concatenate([inlet_x, inlet_y], axis=1)
    inlet_uv = np.concatenate([inlet_u, inlet_v], axis=1)

    # Outlet (x = 1): p = 0
    xy_outlet = np.random.uniform([x_max, y_min], [x_max, y_max], (N_b, 2))

    # Top and bottom walls: no slip, u = v = 0
    upwall_xy = np.random.uniform([x_min, y_max], [x_max, y_max], (N_w, 2))
    dnwall_xy = np.random.uniform([x_min, y_min], [x_max, y_min], (N_w, 2))
    upwall_uv = np.zeros((N_w, 2))
    dnwall_uv = np.zeros((N_w, 2))

    # Cylinder surface: no slip, u = v = 0
    theta = np.linspace(0.0, 2 * np.pi, N_s)
    cyl_x = (r * np.cos(theta) + xc).reshape(-1, 1)
    cyl_y = (r * np.sin(theta) + yc).reshape(-1, 1)
    cyl_xy = np.concatenate([cyl_x, cyl_y], axis=1)
    cyl_uv = np.zeros((N_s, 2))

    # All points with a known velocity (every boundary except the outlet)
    xy_bnd = np.concatenate([inlet_xy, upwall_xy, dnwall_xy, cyl_xy], axis=0)
    uv_bnd = np.concatenate([inlet_uv, upwall_uv, dnwall_uv, cyl_uv], axis=0)

    # Collocation points over the whole domain
    xy_col = lb + (ub - lb) * lhs(2, N_c)

    # Extra collocation points in a box around the cylinder
    refine_ub = np.array([xc + 2 * r, yc + 2 * r])
    refine_lb = np.array([xc - 2 * r, yc - 2 * r])
    xy_col_refine = refine_lb + (refine_ub - refine_lb) * lhs(2, N_r)
    xy_col = np.concatenate([xy_col, xy_col_refine], axis=0)

    # Remove collocation points that fall inside the cylinder
    dst_from_cyl = np.sqrt((xy_col[:, 0] - xc) ** 2 + (xy_col[:, 1] - yc) ** 2)
    xy_col = xy_col[dst_from_cyl > r].reshape(-1, 2)

    # The PDE residuals are also evaluated on the boundary and outlet points
    xy_col = np.concatenate((xy_col, xy_bnd, xy_outlet), axis=0)

    # Convert to tensors on the selected device
    xy_bnd = torch.tensor(xy_bnd, dtype=torch.float32).to(device)
    uv_bnd = torch.tensor(uv_bnd, dtype=torch.float32).to(device)
    xy_outlet = torch.tensor(xy_outlet, dtype=torch.float32).to(device)
    xy_col = torch.tensor(xy_col, dtype=torch.float32).to(device)
    return xy_col, xy_bnd, uv_bnd, xy_outlet


xy_col, xy_bnd, uv_bnd, xy_outlet = getData()


# ---------------------------------------------------------------------------
# Neural network
# ---------------------------------------------------------------------------

def weights_init(m):
    """Xavier-uniform weights and zero biases for every linear layer."""
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight.data)
        torch.nn.init.zeros_(m.bias.data)


class Layer(nn.Module):
    """One fully connected layer with an optional activation."""

    def __init__(self, n_in, n_out, activation):
        super().__init__()
        self.layer = nn.Linear(n_in, n_out)
        self.activation = activation

    def forward(self, x):
        x = self.layer(x)
        if self.activation:
            x = self.activation(x)
        return x


class DNN(nn.Module):
    """Input layer, n_layer hidden layers and a linear output layer."""

    def __init__(self, dim_in, dim_out, n_layer, n_node, ub, lb, activation=nn.Tanh()):
        super().__init__()
        self.net = nn.ModuleList()
        self.net.append(Layer(dim_in, n_node, activation))        # input layer
        for _ in range(n_layer):
            self.net.append(Layer(n_node, n_node, activation))    # hidden layers
        self.net.append(Layer(n_node, dim_out, activation=None))  # linear output layer
        self.ub = torch.tensor(ub, dtype=torch.float).to(device)
        self.lb = torch.tensor(lb, dtype=torch.float).to(device)
        self.net.apply(weights_init)

    def forward(self, x):
        out = (x - self.lb) / (self.ub - self.lb)   # min-max scaling to [0, 1]
        for layer in self.net:
            out = layer(out)
        return out


# ---------------------------------------------------------------------------
# Physics-informed model and loss
# ---------------------------------------------------------------------------

class PINN:
    rho = 1       # density (kg/m^3)
    mu = 0.005    # dynamic viscosity (Pa s)

    def __init__(self):
        # Six outputs: u, v, p, sig_xx, sig_xy, sig_yy
        self.net = DNN(dim_in=2, dim_out=6, n_layer=8, n_node=60, ub=ub, lb=lb).to(device)
        self.lbfgs = torch.optim.LBFGS(
            self.net.parameters(),
            lr=1.0,
            max_iter=50000,
            max_eval=50000,
            tolerance_grad=1e-5,
            tolerance_change=1.0 * np.finfo(float).eps,
            history_size=50,
            line_search_fn="strong_wolfe",
        )
        self.adam = torch.optim.Adam(self.net.parameters(), lr=5e-4)
        self.losses = {"bc": [], "outlet": [], "pde": []}   # loss history
        self.iter = 0                                       # counts loss evaluations

    def predict(self, xy):
        out = self.net(xy)
        u = out[:, 0:1]
        v = out[:, 1:2]
        p = out[:, 2:3]
        sig_xx = out[:, 3:4]
        sig_xy = out[:, 4:5]
        sig_yy = out[:, 5:6]
        return u, v, p, sig_xx, sig_xy, sig_yy

    def bc_loss(self, xy):
        """Velocity error at the inlet, the walls and the cylinder surface."""
        u, v = self.predict(xy)[0:2]
        mse_bc = torch.mean(torch.square(u - uv_bnd[:, 0:1])) + torch.mean(
            torch.square(v - uv_bnd[:, 1:2])
        )
        return mse_bc

    def outlet_loss(self, xy):
        """Pressure error at the outlet, where p = 0."""
        out = self.net(xy)
        p = out[:, 2:3]
        mse_outlet = torch.mean(torch.square(p))
        return mse_outlet

    def pde_loss(self, xy):
        """Mean squared residuals of continuity, momentum and the stress relations."""
        xy = xy.clone()
        xy.requires_grad = True
        u, v, p, sig_xx, sig_xy, sig_yy = self.predict(xy)

        # First derivatives with respect to (x, y) by automatic differentiation
        u_out = grad(u.sum(), xy, create_graph=True)[0]
        v_out = grad(v.sum(), xy, create_graph=True)[0]
        sig_xx_out = grad(sig_xx.sum(), xy, create_graph=True)[0]
        sig_xy_out = grad(sig_xy.sum(), xy, create_graph=True)[0]
        sig_yy_out = grad(sig_yy.sum(), xy, create_graph=True)[0]

        u_x = u_out[:, 0:1]             # du/dx
        u_y = u_out[:, 1:2]             # du/dy
        v_x = v_out[:, 0:1]             # dv/dx
        v_y = v_out[:, 1:2]             # dv/dy
        sig_xx_x = sig_xx_out[:, 0:1]   # d(sig_xx)/dx
        sig_xy_x = sig_xy_out[:, 0:1]   # d(sig_xy)/dx
        sig_xy_y = sig_xy_out[:, 1:2]   # d(sig_xy)/dy
        sig_yy_y = sig_yy_out[:, 1:2]   # d(sig_yy)/dy

        # Continuity
        f0 = u_x + v_y

        # Momentum in x and y
        f1 = self.rho * (u * u_x + v * u_y) - sig_xx_x - sig_xy_y
        f2 = self.rho * (u * v_x + v * v_y) - sig_xy_x - sig_yy_y

        # Cauchy stress relations for a Newtonian fluid
        f3 = -p + 2 * self.mu * u_x - sig_xx
        f4 = -p + 2 * self.mu * v_y - sig_yy
        f5 = self.mu * (u_y + v_x) - sig_xy

        mse_f0 = torch.mean(torch.square(f0))
        mse_f1 = torch.mean(torch.square(f1))
        mse_f2 = torch.mean(torch.square(f2))
        mse_f3 = torch.mean(torch.square(f3))
        mse_f4 = torch.mean(torch.square(f4))
        mse_f5 = torch.mean(torch.square(f5))
        mse_pde = mse_f0 + mse_f1 + mse_f2 + mse_f3 + mse_f4 + mse_f5

        return mse_pde

    def closure(self):
        """Compute the total loss and its gradients, log progress, and return the loss."""
        self.lbfgs.zero_grad()
        self.adam.zero_grad()

        mse_bc = self.bc_loss(xy_bnd)               # velocity boundary loss
        mse_outlet = self.outlet_loss(xy_outlet)    # outlet pressure loss
        mse_pde = self.pde_loss(xy_col)             # PDE residual loss
        loss = mse_bc + mse_outlet + mse_pde        # total loss

        loss.backward()

        self.losses["bc"].append(mse_bc.detach().cpu().item())
        self.losses["outlet"].append(mse_outlet.detach().cpu().item())
        self.losses["pde"].append(mse_pde.detach().cpu().item())
        self.iter += 1
        print(
            f"\rIteration no. {self.iter} | Loss: {loss.item():.5e} | BC: {mse_bc.item():.3e}"
            f" | outlet: {mse_outlet.item():.3e} | pde: {mse_pde.item():.3e}",
            end="",
        )
        # Keep a log line every 500 evaluations, and every 1,000 after 10,000
        if self.iter <= 10000:
            if self.iter % 500 == 0:
                print("")
        elif self.iter % 1000 == 0:
            print("")

        return loss


# ---------------------------------------------------------------------------
# Plotting helper
# ---------------------------------------------------------------------------

def plotLoss(losses_dict, path, info=("BC", "Outlet", "PDE")):
    """Plot each loss history on a log scale and save the figure to path."""
    fig, axes = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(10, 6))
    axes[0].set_yscale("log")
    for i, j in zip(range(3), info):
        axes[i].plot(losses_dict[j.lower()])
        axes[i].set_title(j)
    fig.savefig(path)
    plt.show()


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Device:", device)
    print(f"Collocation points: {len(xy_col)}")
    print(f"Velocity boundary points: {len(xy_bnd)}, outlet points: {len(xy_outlet)}")

    pinn = PINN()

    # One Adam step to start
    pinn.closure()
    pinn.adam.step()

    print("\nSwitching to L-BFGS optimizer for further training...")
    start_time = time.time()
    pinn.lbfgs.step(pinn.closure)   # stops at convergence or 50,000 loss evaluations
    elapsed_time = time.time() - start_time
    print(f"\nTraining finished after {pinn.iter} loss evaluations.")
    print(f"L-BFGS took {elapsed_time / 60:.2f} minutes.")

    # Save the trained weights and the loss plot
    os.makedirs(SAVE_PATH, exist_ok=True)
    torch.save(pinn.net.state_dict(), os.path.join(SAVE_PATH, "weight.pt"))
    plotLoss(pinn.losses, os.path.join(SAVE_PATH, "loss_curve.png"), ["BC", "Outlet", "PDE"])
