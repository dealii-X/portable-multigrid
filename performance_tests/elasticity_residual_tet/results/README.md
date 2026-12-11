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

## Stored data: double, float, mixed

In the tables above st stores in the precision of the row: double rows compute
and store in double, float rows both in float. `program_mixed` computes in
double and stores only the linearization data in float.

Stored per point and bytes per mesh DoF (top sizes; float exactly half):

```text
material  per point   p=1 double/float   p=2 double/float   p=3 double/float
linear      0              0 / 0              0 / 0              0 / 0
svk         9 (grad u)   713 / 357          238 / 119          181 / 91
ogden5     27 (folded)  2126 / 1066         712 / 357          542 / 272
```

p=1, element, mixed from job 5174786 (commit 92d5140,
`tet-ladder-alex-5174786.out`), double and float from the tables above:

```text
                    tets     op    st    lin
svk     double    128.4M   2.06  0.97  1.29
svk     mixed     128.4M      =  1.36  1.43
svk     float     255.3M   3.27  1.42  2.17
ogden5  double     32.2M   0.43  0.26  0.65
ogden5  mixed      64.1M      =  0.27  0.94
ogden5  float      64.1M   1.23  0.77  1.01
```

- Size: ogden5 doubles (as float); svk unchanged (255M fails on the
  linearization data in mixed, 51 GiB, as in double).
- lin reads the data in every application: ogden5 0.65 -> 0.94, most of
  float's 1.01; svk 1.29 -> 1.43, compute still in double.
- st writes it once: svk 0.97 -> 1.36; ogden5 unchanged, the eigensolver
  still runs in double.
- op stores nothing: the same kernel as double ("=").

p=2 and p=3, mixed at the largest size from jobs 5174787 (p=2) and 5174788
(p=3) (commit 92d5140, `tet-ladder-alex-5174787.out`, `-5174788.out`), double
and float from the tables above. Layouts as in the double tables.

```text
p  material  layout   precision    tets     op    st    lin
2  svk       element  double      64.1M   4.14  2.87  2.47
2  svk       element  mixed       64.1M      =  3.31  2.48
2  svk       element  float       64.1M   6.84  4.58  4.61
2  ogden5    element  double      15.9M   1.11  0.58  1.39
2  ogden5    element  mixed       32.2M      =  0.61  1.93
2  ogden5    element  float       32.2M   2.90  1.44  2.85
3  svk       packed   double      15.9M   2.03  1.94  1.50
3  svk       packed   mixed       32.2M      =  1.97  1.50
3  svk       packed   float       32.2M   4.53  4.15  3.85
3  ogden5    packed   double       8.0M   0.87  0.43  1.38
3  ogden5    packed   mixed       15.9M      =  0.43  1.43
3  ogden5    packed   float       15.9M   2.89  1.65  3.15
```

- Size: mixed reaches the float size where the stored data is the limit
  (ogden5 p=2, 3; svk p=3); svk p=2 stops at 64.1M in all three.
- lin: ogden5 1.39x at p=2, 1.04x at p=3 (compute-bound); svk unchanged.
- st: svk p=2 1.15x; otherwise unchanged.
- svk p=3 element (not shown): mixed lin slower than double, 0.77 -> 0.68,
  as in the level run below.

The same comparison at one size, all three precisions in one job: 5174785
(commit 92d5140, `tet-levels-alex-5174785.out`), A100 **40 GB**, 3,645,000
tets (15.6M mesh DoFs at p=2, 51.0M at p=3), min time.

```text
p  material  layout   precision    op    st    lin
2  svk       element  double     3.13  2.71  2.43
2  svk       element  mixed         =  3.26  2.42
2  svk       element  float      5.34  4.62  4.38
2  ogden5    element  double     1.05  0.57  1.27
2  ogden5    element  mixed         =  0.59  1.81
2  ogden5    element  float      2.47  1.37  2.48
3  svk       packed   double     2.03  1.96  1.51
3  svk       packed   mixed         =  1.98  1.51
3  svk       packed   float      4.50  4.26  3.94
3  ogden5    packed   double     0.87  0.43  1.31
3  ogden5    packed   mixed         =  0.43  1.43
3  ogden5    packed   float      2.89  1.64  3.08
```

- lin: ogden5 gains 1.43x at p=2, 1.10x at p=3; svk unchanged.
- st: svk p=2 1.20x (writes 9 numbers per point); otherwise unchanged.
- svk p=3 element (not shown) is the exception: mixed lin is slower than
  double, 0.74 -> 0.62. Not explained.
- op min times are bimodal in this job (svk p=2 packed double: min 6.84 ms,
  median 8.71 ms; mixed: 8.70 / 8.70), so double and mixed op can differ
  in the file although they are the same kernel.

## Hex reference

`performance_tests/elasticity_residual` on Alex, jobs 5155331 (p=2 double),
5155332 (p=2 float), 5155333 (p=4 double), 5155334 (p=4 float), outputs in
`../../elasticity_residual/results/`. Largest size that fit, GDoF/s from the median time (tet: min time; under 1% apart);
op = `vmult_batched`, st = `residual_linearize`, lin = `linearized`
(linear: only op). Hex runs exist only for p=2 and p=4.

Not the same setup as the tet tables:
- A100 **40 GB** (1.55 TB/s) instead of 80 GB (2.0 TB/s); hex sizes are smaller
  (51-203M DoFs), but throughput is flat above about 25M DoFs.
- 3^3 (p=2) / 5^3 (p=4) Gauss points per cell instead of 14 / 35 per tet.

```text
DOUBLE
p  material     cells    DoFs      op    st    lin
2  linear       4.19M  101.6M   4.87     -     -
2  svk          4.19M  101.6M   4.72  3.84  4.00
2  ogden5       2.10M   50.9M   2.07  1.17  2.71
4  linear       1.05M  202.9M   6.58     -     -
4  svk          1.05M  202.9M   6.50  5.14  5.53
4  ogden5       0.52M  101.6M   2.99  1.92  4.19

FLOAT
p  material     cells    DoFs      op    st    lin
2  linear       8.39M  202.9M   8.68     -     -
2  svk          8.39M  202.9M   8.55  6.77  6.90
2  ogden5       4.19M  101.6M   4.87  2.94  4.80
4  linear       1.05M  202.9M  11.49     -     -
4  svk          1.05M  202.9M  11.26  9.38  9.98
4  ogden5       1.05M  202.9M   6.54  4.09  7.14
```
