# Physics-Informed Neural Network for 2D Flow Past a Cylinder

A physics-informed neural network (PINN) in PyTorch that solves the steady, incompressible 2D Navier-Stokes equations for laminar channel flow past a circular cylinder. It predicts the velocity components **u** and **v** and the pressure **p** everywhere in the domain.

**No simulation data is used for training.** The network learns only from the governing equations and the boundary conditions. A CFD solution is used afterwards, only to check the result.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pranavrf/pinn-navier-stokes-cylinder-flow/blob/main/2D_Cylindrical_Object.ipynb)

<p align="center">
  <img src="results/solution.png" width="620"><br>
  <sub>PINN prediction of u, v and p. The white disc is the cylinder.</sub>
</p>

## Results at a glance

| Field | R² against CFD | Largest absolute error |
| --- | --- | --- |
| u (m/s) | 0.9992 | about 0.05 |
| v (m/s) | 0.9979 | about 0.02 |
| p (Pa) | 0.9996 | about 0.07 |

Training takes about one hour on a Google Colab T4 GPU, and the final total loss is about 1.1 × 10⁻⁴.

## Problem setup

| Quantity | Value |
| --- | --- |
| Domain | 0 ≤ x ≤ 1 m, 0 ≤ y ≤ 0.4 m |
| Cylinder | Diameter D = 0.1 m, centred at (0.2, 0.2) m |
| Fluid | Density ρ = 1 kg/m³, dynamic viscosity μ = 0.005 Pa·s |
| Inlet velocity | Parabolic profile, peak U_max = 1 m/s at mid-height |
| Reynolds number | Re = ρ U_max D / μ = 20 (13.3 if based on the mean inlet velocity of 0.667 m/s) |
| Flow regime | Steady, laminar |

The cylinder's size and position follow the DFG 2D-1 benchmark (Schäfer and Turek, 1996), placed in a shorter channel of 1.0 × 0.4 m instead of 2.2 × 0.41 m.

### Boundary conditions

| Boundary | Location | Condition | Points |
| --- | --- | --- | --- |
| Inlet | x = 0 | u = 4y(0.4 − y) / 0.4², v = 0 | 200 |
| Top and bottom walls | y = 0.4 and y = 0 | u = v = 0 (no slip) | 400 each |
| Cylinder surface | Circle of radius 0.05 m | u = v = 0 (no slip) | 200 |
| Outlet | x = 1 | p = 0 | 200 |

### Governing equations

The network predicts six fields, u, v, p and the Cauchy stress components σxx, σxy and σyy. Writing the equations with the stresses as extra unknowns means only first derivatives are needed.

```math
\frac{\partial u}{\partial x} + \frac{\partial v}{\partial y} = 0
```

```math
\rho\left(u\frac{\partial u}{\partial x} + v\frac{\partial u}{\partial y}\right) = \frac{\partial \sigma_{xx}}{\partial x} + \frac{\partial \sigma_{xy}}{\partial y}
```

```math
\rho\left(u\frac{\partial v}{\partial x} + v\frac{\partial v}{\partial y}\right) = \frac{\partial \sigma_{xy}}{\partial x} + \frac{\partial \sigma_{yy}}{\partial y}
```

The stresses follow the Newtonian constitutive relations.

```math
\sigma_{xx} = -p + 2\mu\frac{\partial u}{\partial x}, \qquad \sigma_{yy} = -p + 2\mu\frac{\partial v}{\partial y}, \qquad \sigma_{xy} = \mu\left(\frac{\partial u}{\partial y} + \frac{\partial v}{\partial x}\right)
```

Substituting the stresses and using continuity recovers the standard steady Navier-Stokes equations. This mixed-variable formulation was proposed by Rao, Sun and Liu (2020), who showed it improves PINN trainability and accuracy.

## Method

### Training points

- **Boundary points.** 1,200 points with known velocity (inlet, both walls and the cylinder surface) and 200 outlet points with known pressure.
- **Collocation points.** 40,000 points over the whole domain plus 10,000 extra points in the 0.2 × 0.2 m box around the cylinder, both drawn by Latin hypercube sampling. Points inside the cylinder are removed.
- In total, the PDE residuals are evaluated at about 48,600 points, including the boundary points.

### Loss function

```math
\mathcal{L} = \mathcal{L}_{bc} + \mathcal{L}_{outlet} + \mathcal{L}_{pde}
```

- **L_bc** is the mean squared error of u and v against their boundary values.
- **L_outlet** is the mean squared error of p against zero at the outlet.
- **L_pde** is the sum of the mean squared residuals of the six equations above (continuity, two momentum and three constitutive).

All three terms have equal weight.

### Network and training

| Setting | Value |
| --- | --- |
| Network | Fully connected, 2 inputs, 9 tanh layers of 60 neurons, 6 linear outputs |
| Parameters | 29,826 |
| Input scaling | Min-max scaling of x and y to [0, 1] |
| Initialization | Xavier uniform weights, zero biases |
| Optimizer | One Adam step (learning rate 5 × 10⁻⁴), then L-BFGS with strong Wolfe line search and a history of 50 |
| Stopping | L-BFGS stopped on its own before its limit of 50,000 loss evaluations |
| Hardware | Google Colab, NVIDIA T4 GPU |
| Training time | About one hour |
| Final loss | About 1.1 × 10⁻⁴ (boundary about 1 × 10⁻⁵, outlet about 1 × 10⁻⁷, PDE about 1 × 10⁻⁴) |

## Results

The CFD reference solution ([solver name], about 67,000 points) and the code that produced these plots are [in `evaluation/` / available on request].

### PINN against CFD

<p align="center"><img src="results/comparison_u.png" width="800"></p>
<p align="center"><img src="results/comparison_v.png" width="800"></p>
<p align="center"><img src="results/comparison_p.png" width="800"></p>

### Absolute error maps

<p align="center"><img src="results/error_u.png" width="600"></p>
<p align="center"><img src="results/error_v.png" width="600"></p>
<p align="center"><img src="results/error_p.png" width="600"></p>

The velocity errors are largest near the outlet at x = 1. One likely reason is that the outlet, where p = 0 is imposed, lies only 8 diameters behind the cylinder. The pressure error is largest along the cylinder surface and at the inlet corners.

### Predicted against true values

<table>
  <tr>
    <td align="center"><img src="results/R2_comparison_u.png" width="270"></td>
    <td align="center"><img src="results/R2_comparison_v.png" width="270"></td>
    <td align="center"><img src="results/R2_comparison_p.png" width="270"></td>
  </tr>
</table>

<p align="center"><img src="results/r2_scores_bar_chart.png" width="460"></p>

<details>
<summary><b>Point-by-point comparison</b> (100 sample points and the full CFD point set)</summary>
<br>
<p align="center"><img src="results/figure_comparison_100_data_points.png" width="700"></p>
<p align="center"><img src="results/figure_comparison_full_data_points.png" width="700"></p>
</details>

### Training history

<p align="center"><img src="results/loss_curve.png" width="700"></p>

<details>
<summary><b>Training log</b></summary>
<br>
<p align="center"><img src="results/training_time.png" width="700"></p>
</details>

## Repository structure

```
.
├── README.md
├── pinn_cylinder_flow.py         # training script (same code as the notebook)
├── 2D_Cylindrical_Object.ipynb   # same code with explanations, ready for Google Colab
├── requirements.txt
└── results/                      # result figures shown above
```

## Getting started

**On Google Colab.** Click the Open in Colab badge, choose a GPU runtime (Runtime > Change runtime type > GPU), and run all cells. The first code cell mounts Google Drive, where the trained weights (`weight.pt`) and the loss plot are saved.

**On your own machine.** Run the script.

```bash
git clone https://github.com/pranavrf/pinn-navier-stokes-cylinder-flow.git
cd pinn-navier-stokes-cylinder-flow
pip install -r requirements.txt
python pinn_cylinder_flow.py
```

The weights and the loss plot are saved to an `outputs/` folder. A GPU is strongly recommended. On a CPU, training takes much longer than one hour.

## Requirements

- Python 3
- PyTorch
- NumPy
- Matplotlib
- pyDOE 0.3.8 for Latin hypercube sampling (newer pyDOE releases renamed the module to `pydoe`, so keep this version)

## Limitations and future work

- Only steady, laminar flow at a low Reynolds number is solved. At higher Re the wake starts shedding vortices, which needs time-dependent training.
- A longer channel would likely reduce the velocity errors near the outlet.
- The three loss terms have equal weights. Adaptive loss weighting could speed up convergence.
- Drag and lift coefficients on the cylinder are not computed yet.

## References

1. M. Raissi, P. Perdikaris and G. E. Karniadakis, "Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations", *Journal of Computational Physics*, 378, 686-707, 2019.
2. C. Rao, H. Sun and Y. Liu, "Physics-informed deep learning for incompressible laminar flows", *Theoretical and Applied Mechanics Letters*, 10(3), 207-212, 2020.
3. M. Schäfer and S. Turek, "Benchmark computations of laminar flow around a cylinder", *Notes on Numerical Fluid Mechanics*, 52, 547-566, 1996.

## Author

**Pranav Bhardwaj** · [LinkedIn](https://www.linkedin.com/in/pranvbhardwaj1) · [GitHub](https://github.com/pranavrf)

## License

This project is released under the [MIT License](LICENSE).
