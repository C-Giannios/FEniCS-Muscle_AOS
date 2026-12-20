# Active nematic in an elastic solid

A 2D FEniCSx (dolfinx) finite-element simulation of a contractile active
nematic field embedded in an isotropic linear-elastic solid, on a
parallelogram domain, actuated by a time-dependent wall
displacement.

## Geometry

The `G3_anatomical_pennation` parallelogram has four vertices in solver coordinates:

- `C = (0, -SLANT)` is the refined acute corner.
- `B = (L, 0)` is the lower endpoint of the fixed wall.
- `P3 = (L, H)` is the second acute corner.
- `P4 = (0, H - SLANT)` is the upper endpoint of the actuated wall.

The anatomical reference uses a 222 mm belly, a 39 mm fascicle and 30°
pennation. The projected thickness is `39 * sin(30°) = 19.5 mm`, giving an
aspect ratio of `222 / 19.5 ≈ 11.3846`. With computational thickness `L = 1`,
the 30° model pennation gives `SLANT = L / tan(30°) ≈ 1.7321`.
Setting `H = ASPECT_RATIO * L - SLANT ≈ 9.6526` preserves the full longitudinal
extent `H + SLANT`. Both vertical walls have length `H`.

Both free edges rise by `SLANT` across thickness `L`. Their angle from the
solver x-axis is 60°, parallel to the initial director and 30° from the
longitudinal y-axis. The horizontal view `X = H - y`, `Y = x` shows this
nematic axis at −30°. The reference dimensions set the aspect ratio, while
the model pennation sets the slants and initial orientation.

Boundary tags:

| tag        | edge(s)                                  | role                        |
|------------|-------------------------------------------|-----------------------------|
| `actuated` | `P4 -> C`, length `H`                     | moving wall (Dirichlet)     |
| `fixed`    | `B -> P3`, length `H`                     | fixed wall (Dirichlet u=0)  |
| `free`     | `C -> B` and `P3 -> P4`                   | traction-free (Neumann)     |

The mesh is refined near the tip `C` with a Gmsh `Distance` + `Threshold`
field (see `mesh_gen.py` for the exact target sizes).

## Governing equations

Unknowns: displacement `u(x,t)` (vector), nematic tensor via its two
independent components `Qxx(x,t)`, `Qxy(x,t)` (`Qyy = -Qxx`, `Qyx = Qxy` —
traceless and symmetric by construction, `Q = S(cos2θ, sin2θ)`).

**Mechanics** — overdamped, linear elasticity, plane stress:

$$
\xi \, \partial_t u = \nabla \cdot \sigma, \qquad
\sigma = \sigma_{\text{passive}} + \sigma_{\text{active}}
$$

$$
\sigma_{\text{passive}} = \lambda^* \, \mathrm{tr}(\varepsilon(u)) \, I + 2\mu \, \varepsilon(u),
\qquad \varepsilon(u) = \mathrm{sym}(\nabla u)
$$

$$
\lambda^* = \frac{E\nu}{1-\nu^2}, \qquad \mu = \frac{E}{2(1+\nu)}
\qquad \text{(plane-stress effective Lam\'e constants)}
$$

$$
\sigma_{\text{active}} = -\zeta_{\mathrm{eff}} Q, \qquad \zeta_{\mathrm{eff}} < 0 \text{ for contractile activity}
$$

Here `zeta_eff = zeta - gamma` includes the coupling stress `+gamma Q`;
`zeta_eff` and `gamma` are independent inputs. No separate coupling stress is added.

**Nematic** — relaxational (Landau-de Gennes) dynamics with strain-orientation coupling:

$$
\partial_t Q = \Gamma H, \qquad
H = A\left[Q - \tfrac{1}{2}(Q\!:\!Q)\,Q\right] + K \nabla^2 Q
- \gamma\left[\varepsilon(u)-\tfrac12\mathrm{tr}(\varepsilon(u))I\right]
$$

The coupling energy is `F_c = ∫ gamma Q:eps(u) dA`.
The existing corotation term `λ(WQ-QW)` is retained in code but disabled
(`lambda_coupling = 0`). Its definitions are:

$$
W = \mathrm{skew}(\nabla v), \qquad v = \partial_t u
$$

Writing `S² = Qxx² + Qxy²` and `w` the scalar spin with
`W = [[0, w], [-w, 0]]`, `w = ½(∂vx/∂y − ∂vy/∂x)`:

$$
H_{xx} = A(1-S^2)Q_{xx} + K\nabla^2 Q_{xx} - \tfrac{\gamma}{2}(\varepsilon_{xx}-\varepsilon_{yy}), \qquad
H_{xy} = A(1-S^2)Q_{xy} + K\nabla^2 Q_{xy} - \gamma\varepsilon_{xy}
$$

$$
(W\!\cdot\!Q - Q\!\cdot\!W)_{xx} = 2wQ_{xy}, \qquad
(W\!\cdot\!Q - Q\!\cdot\!W)_{xy} = -2wQ_{xx}
$$

i.e. corotation rotates the director's phase `2θ` at rate `-2λw` — the two
scalar components decouple into two Helmholtz-type problems (no tensor
solve needed). The initial and anchored tensors have magnitude `S=1`, the
uncoupled bulk equilibrium magnitude.

### Boundary / initial conditions

- **Mechanics**: `u = (0, d(t))` on `actuated` (uniform translation, so the
  edge stays straight); `u = 0` on `fixed`; traction-free on `free`.
  `d(t) = d0 · sin(πt/T)` for `t ∈ [0,T]`, `0` afterward.
- The preferred wall tensor has `(Qxx,Qxy) = (-1/2, √3/2)` (60° from solver x,
  30° anatomical pennation). `hard` prescribes this tensor on `actuated` and
  `fixed`. `weak` imposes `K ∂Q/∂n + W_anch (Q - Q_D) = 0` on those reference
  facets through a quadratic full-tensor surface energy. `free` and `weak`
  with `W_anch = 0` give zero normal gradient. The two `free` edges always
  have zero normal gradient.
- The initial state has `u(x,0)=0` and uniform `Q = Q_D` in all three modes.

In weak mode the implicit nematic solve adds `dt * Gamma * W_anch` times the
boundary mass form to the left-hand side and the preferred-Q boundary load
to the right-hand side. With `beta = W_anch * L / K`, the notebook converts
the dimensionless input using `W_anch = beta * K / L`. The command-line
driver accepts `--anchoring_mode weak --W_anch 0.05`. Hard anchoring is the
solver default.

## Numerical scheme

Vector CG2 for `u`; a 2-component (CG1) blocked space for `(Qxx,Qxy)`
(reconstructed as a full tensor only for stress evaluation/output via
`ufl.as_matrix`). Staggered, semi-implicit (IMEX) per step:

1. **Mechanics** (backward Euler, using lagged `Q^n` for active stress):

$$
a(u,w) = \int \left[\tfrac{\xi}{\Delta t}u\cdot w + \lambda^*\mathrm{tr}(\varepsilon(u))\mathrm{tr}(\varepsilon(w)) + 2\mu\,\varepsilon(u)\!:\!\varepsilon(w)\right]dx
$$

$$
L(w) = \int \left[\tfrac{\xi}{\Delta t}u^n\cdot w + \zeta_{\mathrm{eff}} Q^n\!:\!\varepsilon(w)\right] dx
$$

   The nonpassive RHS term is `-inner(sigma_active(Q_n), eps(w_test))`.
   Output uses the same stress law, evaluated with the updated `u` and `Q`.

2. Evaluate `eps(u^{n+1})` directly from the CG2 mechanics solution.
3. **Nematic** (implicit Laplacian, explicit bulk, strain coupling using `u^{n+1}`):

$$
a(Q,q) = \int\left[Q\cdot q + \Delta t\,\Gamma K\,\nabla Q\!:\!\nabla q\right]dx
$$

   The retained corotation implementation (currently disabled) is **not** the naive
   forward-Euler increment `Q^n + 2λ\Delta t\, w[Q_{xy}^n,-Q_{xx}^n]`: that
   linearization of a rotation is not magnitude-preserving, and inflates
   `|Q|` every step, especially when `|λw\Delta t| = O(1)` — an explicit-Euler-on-a-rotation
   instability that shows up as a hard blow-up at higher activity or on
   finer meshes (where `w` is locally larger, e.g. near the tip). Instead
   the exact rotation by angle `α = -2λw\Delta t` is applied:

$$
Q^{\text{rot}}_{xx} = \cos\alpha\,Q_{xx}^n - \sin\alpha\,Q_{xy}^n, \qquad
Q^{\text{rot}}_{xy} = \sin\alpha\,Q_{xx}^n + \cos\alpha\,Q_{xy}^n
$$

$$
L(q) = \int\left[\left(Q^{\text{rot}}_{xx} + \Delta t\,\Gamma (H^{\text{bulk},n}_{xx}+H^{n+1}_{c,xx})\right)q_{xx} + \left(Q^{\text{rot}}_{xy} + \Delta t\,\Gamma (H^{\text{bulk},n}_{xy}+H^{n+1}_{c,xy})\right)q_{xy}\right]dx
$$

   Here `H_bulk = A(1-S²)Q` is evaluated at `Q^n`, and
   `H_c = -gamma [eps(u) - tr(eps(u)) I/2]` at `u^{n+1}`.
   With `λ=0`, `Q_rot = Q^n`.
   The rotation alone exactly preserves `S²` pointwise.

## Parameters

All exposed as named constants/dataclass fields (`mesh_gen.py`,
`solver.py::Params`): `L, H` (geometry); `E, nu` (elasticity); `xi`
(drag); `A, K, Gamma, gamma, zeta_eff, lambda_coupling` (nematic); `d0, T` (wall actuation); `dt,
t_end`. Derived timescales `tau_el ~ xi*L^2/E` and `tau_Q ~ 1/(Gamma*A)`
are printed at the start of each run.

`gamma` defaults to `0.0`; `zeta_eff` defaults to `-0.5` (negative: contractile;
positive: extensile). `--zeta` is a deprecated alias for `--zeta_eff`.

`lambda_coupling` (λ) defaults to `0.0`; nonzero values are rejected.
Future use of corotation requires the corresponding antisymmetric stress.

Use either `--epsilon0` or `--d0`, with `epsilon0 = d0/(2L)`.
If neither is supplied, `d0=0.1`. This nominal amplitude is distinct from
the signed local strain tensor used in the coupling.

**Historical activity guidance** (before the mechanical sign correction,
`λ=-1`; not validated for the current model): with `A=1, K=0.05, Gamma=1`, `zeta`
around `-0.5` to `-0.6` gives a clean, single-region contractile effect
(order parameter `S` stays above ~0.85 everywhere, deformation and stress
concentrate smoothly at the tip). Beyond `zeta ~ -0.7` the stress and
director fields start developing multiple small disordered patches
(defect nucleation), and by `zeta ~ -0.8` this becomes a genuine
multi-defect, active-turbulence-like regime (the spec's own stability
criterion — Frank constant `K` large enough that `sqrt(K/A)` is comparable
to the domain size — is not satisfied by the default `K`). That regime is
intentionally not the target operating point here; keep `|zeta| ≲ 0.6-0.7`
for clean runs, or raise `K` substantially if higher activity is needed.

## Repo layout

- `mesh_gen.py` — builds and saves the tagged mesh via the Gmsh Python API.
- `solver.py` — assembles and time-steps the coupled system, writing `u`,
  von Mises stress, `Q` (both components plus derived director angle
  `θ = ½atan2(Qxy,Qxx)` and magnitude `S = sqrt(Qxx²+Qxy²)`) to XDMF and
  `.npz` snapshots.
- `run_simulation.py` — thin CLI driver: parameters → mesh → solver → output.
- `postprocess.ipynb` — loads the `.npz` snapshots and produces snapshot
  plots (displacement, stress, director field) and two animations
  (director field, stress), both on the deforming mesh. The director field
  is coarse-grained onto a grid (`NBINS_X`/`NBINS_Y`) by averaging the
  Cartesian `Q`-tensor components per bin before plotting — the correct way
  to downsample a headless nematic field (naive angle-averaging breaks near
  the `±π/2` branch cut).

## Running

Requires dolfinx (targets the modern API: `basix.ufl.element`,
`fem.functionspace`, `fem.petsc.LinearProblem` — developed against dolfinx
0.9.0). On a cluster without a dolfinx module, pull the official image with
Apptainer:

```bash
apptainer pull dolfinx_v0.9.0.sif docker://dolfinx/dolfinx:v0.9.0
apptainer exec dolfinx_v0.9.0.sif python3 run_simulation.py \
    --zeta_eff -0.6 --gamma 0 --epsilon0 0.05 --t_end 15 --outdir output_strain_model
```

Then open `postprocess.ipynb` (point `OUTDIR` at the run's output
directory) with a kernel that has `numpy`/`matplotlib` — these don't need
to be the dolfinx environment.
