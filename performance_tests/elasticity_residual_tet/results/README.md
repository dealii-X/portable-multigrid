# Tet elasticity kernels: throughput at the largest size per GPU

Alex A100 80 GB, commit 24ed54a, `scripts/elasticity_residual_tet_ladder_alex.sbatch`
(operator only, affine geometry), jobs 5167434 (p=1), 5167435 (p=2), 5167436 (p=3).
Raw outputs: `tet-ladder-alex-*.out`; all rows: `tet-ladder-summary.txt`.
Each row: the fastest layout at the largest size that fit (float svk p=3: both).

## Layouts (`Benchmark::TetLayout`)

- **element**: one thread per tetrahedron; it gathers the element DoFs, loops over
  all quadrature points and scatters. All element data stays in registers:
  fastest at p=1, 2 (6 and 14 points), spills at p=3 (35 points).
- **packed**: a team works on a batch of elements with one thread per
  (element, quadrature point), packed so that all threads of the team have work;
  shared data in team scratch. Fewer registers per thread, some coordination
  cost: slower at p<=2, faster at p=3 in double.

`Portable::TetElasticityOperator` defaults to element for p<=2, packed for p=3.

## Columns

- **op**: `vmult()`, the nonlinear residual operator at u, nothing stored.
- **st**: `evaluate_residual_and_linearize()`, the residual plus storing the
  linearization data per quadrature point (svk: grad u; ogden5: the folded
  `Portable::OgdenLinearization` level). Once per Newton step.
- **lin**: `vmult_linearized()`, the tangent from the stored data. Once per CG
  iteration.
- linear stores nothing: all three are the same work.
- Mesh GDoF/s = mesh DoFs / time of one application, with gather/scatter on the
  DoFHandler vectors, no constrained DoFs.

## Double

```text
p  material  layout     tets    DoFs      op    st    lin
1  linear    element   255.3M  154.4M   2.15  2.13  2.12
1  svk       element   128.4M   77.8M   2.06  0.97  1.29
1  ogden5    element    32.2M   19.6M   0.43  0.26  0.65
2  linear    element   128.4M  542.3M   4.62  4.55  4.53
2  svk       element    64.1M  271.0M   4.14  2.87  2.47
2  ogden5    element    15.9M   67.5M   1.11  0.58  1.39
3  linear    packed     64.1M  888.5M   2.11  2.11  2.11
3  svk       packed     15.9M  220.9M   2.03  1.94  1.50
3  ogden5    packed      8.0M  111.6M   0.87  0.43  1.38
```

## Float

```text
p  material  layout     tets    DoFs      op    st    lin
1  linear    element   255.3M  154.4M   3.31  3.31  3.31
1  svk       element   255.3M  154.4M   3.27  1.42  2.17
1  ogden5    element    64.1M   38.9M   1.23  0.77  1.01
2  linear    element   128.4M  542.3M   7.12  7.08  7.08
2  svk       element    64.1M  271.0M   6.84  4.58  4.61
2  ogden5    element    32.2M  136.4M   2.90  1.44  2.85
3  linear    element    64.1M  888.5M   5.74  5.74  5.74
3  svk       element    32.2M  446.8M   5.40  4.07  3.36
3  svk       packed     32.2M  446.8M   4.53  4.15  3.85
3  ogden5    packed     15.9M  220.9M   2.89  1.65  3.15
```

p=1 ran only the element layout. linear stops at the same size in both
precisions: host memory at p=1, the 2^30 local-DoF limit at p=2, 3. svk and
ogden5 stop at GPU memory for the stored linearization.
