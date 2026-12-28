// Newton's method for hyperelasticity (Saint Venant-Kirchhoff or Ogden) with
// Portable::ElasticityOperator: a beam [0, 4] x [0, 1] x [0, 1], clamped at
// x = 0, under the body force (0, 0, -g), in load steps lambda = 1/n, ..., 1.
// Per Newton iteration the residual R(u) = A(u) - lambda F by
// ElasticityTangentLevelOperator::linearize(), which stores grad u, and the correction from
// A'(u) du = -R(u) by CG on vmult_linearized() with the identity as
// preconditioner. Newton stops at |R| <= 1e-10 |lambda F|; the printed
// |R_k| / |R_{k-1}|^2 shows the quadratic convergence.
//
// With output = 1, u after each load step goes to solution_<step>.pvtu, and
// solution.pvd collects the steps for ParaView ("Warp By Vector" on u).
//
//   ./program [degree (default 2)] [n_refinements (default 2)] [n_load_steps (default 4)]
//             [g (default 3e-3)] [cg_tolerance (default 1e-10, relative)]
//             [output (default 1)] [--mesh=file.msh] [--stretch=d or dx,dy,dz]
//             [--no-predictor] [--cg-monitor=N] [--material=svk|ogden]
//             [--ogden=mu1,alpha1,mu2,alpha2,kappa] [--pmg] [--outer=cg|fcg|gmres]
//             [--tangent=double|float]
//             [--coarse=cg|amg-cg|amg] [--amg-every=K] [--coarse-tol=tol]
//             [--smoothing-degree=k] [--youngs=E] [--newton-rel=tol]
//             [--newton-abs=tol] [--cg-abs=tol] [--first-step=f] [--extrapolate]
//             [--macroscopic] [--surface-tension=none|constant|wiechert]
//             [--surface-tension-value=gamma] [--surface-tension-id=id]
//             [--surface-tension-tangent=consistent|dead]
//             [--time-step=dt] [--equilibration-time=t] [--hold-steps=N]
//             [--time-step-halvings=N] [--cg-max=N] [--no-damping]
//             [--newton-max=N] [--pressure-baseline=p0]
//             [--pressure-amplitude=p1] [--pressure-period=T]
//             [--deformation-path=t0:F0;t1:F1;...]
//             [--periodic] [--gradient=H11,H12,...,H33] [--pinned-point=x,y,z]
//
// SVK: E = 1 (--youngs), nu = 0.3. Ogden (decoupled, Portable::OgdenMaterial) by default
// the alveolar wall of Singh et al. (2024), Table 2, as in ExaDG's
// alveolar_hex application: mu1 = 6.24, alpha1 = 16.714, mu2 = 935,
// alpha2 = 4.456 (Pa), kappa = 2.1e4. If an update gives J <= 0 somewhere
// (residual NaN), the Newton step is halved, at most 10 times.
//
// --mesh reads a hex mesh (Gmsh) in place of the beam; boundary ids are set by
// position on the bounding box: 0/1 at x_min/x_max, 2/3 y, 4/5 z, 6 elsewhere,
// with symmetry conditions u_d = 0 on id 2 d; --stretch=dx,dy,dz (one value: the
// same in all directions) adds u_d = d_d on id 2 d + 1 for all d, also where
// d_d = 0: the box [0, L]^3 under the macroscopic deformation gradient
// F = I + diag(d / L), as BoundaryConditions = Symmetry of ExaDG's alveolar_hex.
// In load steps, each added to all of u as the homogeneous deformation
// (--no-predictor: to the prescribed DoFs only); Newton then stops relative
// to |R_0| of the step. --cg-monitor=N prints the CG residual every N
// iterations.
//
// Newton stops at |R| <= --newton-rel (default 1e-10) times the reference
// above, or at |R| <= --newton-abs (default 0). CG solves to cg_tolerance |R|
// or to --cg-abs (default 0), but never beyond 0.1 of Newton's tolerance.
//
// A Newton step s du is accepted with s = 1, 1/2, ... once J > 0 everywhere
// and |R(u + s du)| < (1 - s / 4) |R(u)| (the damping of ExaDG's Newton
// solver; --no-damping drops the second condition).
//
// --extrapolate takes the initial guess of a load step from the last
// displacement increment, scaled by the ratio of the load increments, in
// place of the homogeneous deformation; --first-step=f adds a first load
// step f / n_load_steps, which gives a first increment to extrapolate.
//
// --macroscopic prints after each load step the macroscopic first
// Piola-Kirchhoff stress (the integral over the solid divided by the volume
// of the bounding box) and the reference and current solid volume, the
// macroscopic quantities of ExaDG's alveolar_hex application; with
// --surface-tension P includes int_Gamma P_gamma dA, and the line adds the
// reference and current alveolar area and the mean surface tension.
//
// --pmg preconditions CG by polynomial multigrid (tangent_pmg.h): degrees
// p, p / 2, ..., 1, Chebyshev of degree --smoothing-degree (default 3), CG to
// the relative --coarse-tol (default 1e-3) on degree 1, flexible CG outside
// (--outer=fcg) or plain CG (--outer=cg); --outer=gmres: right-preconditioned
// GMRES with --gmres-basis=N vectors (default 50). With a deal.II with
// Trilinos Tpetra + MueLu, --coarse=amg-cg preconditions that CG by a MueLu
// V-cycle and --coarse=amg replaces it by one V-cycle (tangent_muelu.h; then
// the multigrid is a fixed operator and plain CG is the default); also for
// degree 1, where the V-cycle is the whole preconditioner. --amg-every=K
// rebuilds the MueLu hierarchy in every K-th Newton iteration of a load step
// (default 1; large K: once per load step). --amg-adaptive=f keeps the
// hierarchy over Newton iterations and load steps and rebuilds it once a solve
// needed more than f times the CG iterations per digit of the first solve
// after the last rebuild (e.g. 1.3); solves over less than 3 digits do not
// count. --amg-timers prints MueLu's own timers of the setup at the end.
// --device-memory prints the GPU memory in use after the parts of the setup.
// --stretch-field=device|host|check: the homogeneous deformation by a kernel
// on the device (default, for a mesh of multilinear cells), by
// VectorTools::interpolate() on the host, or both with their difference.
// --amg-assembly=cells|host|check: the AMG matrix from the element matrices
// of the degree 1 level operator on the device (default), by FEValues on the
// host, or both with their largest difference.
// --amg-deterministic asks MueLu for its deterministic aggregation.
// --amg-eig-iterations=N sets the power iterations of MueLu's eigenvalue
// estimates (default 30; with MueLu's own 10, N = 0, some hierarchies come
// out clearly worse on the GPU). --smoother-eigenvalues prints with each solve the largest
// eigenvalue the Chebyshev smoothers estimated, finest level first.
// --smoothing-range=r (default 15) sets the range [lambda_max / r,
// lambda_max] the Chebyshev smoothers damp, --smoother-eig-iterations=N
// (default 15) the CG iterations of their eigenvalue estimate.
// --cg-eigenvalues prints with each solve the smallest and largest eigenvalue
// of the preconditioned tangent that CG estimates (Lanczos; CG, not FCG),
// signed, and the number of CG steps with negative curvature p'Ap < 0.
// Without it, a CG step length alpha < 0 (preconditioned tangent not positive
// definite, e.g. --no-predictor at p >= 3) stops the program: CG would only
// stagnate up to its iteration limit.
// --symmetry-check prints before each solve |y'Ax - x'Ay| / (|y| |Ax|) for
// random x, y on the free DoFs and A = the fine tangent, fine + surface
// tangent and the preconditioner (p-multigrid, not --tangent=float).
// --amg-param=name=value or --amg-param=sublist>name=value (repeatable) sets
// a MueLu parameter after the driver's own, e.g.
// --amg-param="smoother: params>chebyshev: degree=4".
//
// --surface-tension=constant|wiechert (default none) adds the surface tension
// of the faces with boundary id --surface-tension-id (default 6, the alveolar
// surface of a mesh file) to the residual and its derivative to the tangent
// of CG (Portable::SurfaceTensionOperator); the preconditioner stays that of
// the material. --surface-tension-tangent=dead leaves the tangent to the
// material (a dead load, ExaDG's SurfaceTensionConsistentTangent = false;
// Newton then fails for gamma above ~4 on the small alveolar mesh). It needs
// --time-step=dt: load step k is at time k dt, and --hold-steps=N appends N
// steps at lambda = 1. Until --equilibration-time (default 1) gamma ramps
// linearly to the equilibrium of the kinetics, 22.85 (wiechert), or to
// --surface-tension-value (constant, default 22) and the history of each face
// is pinned to that equilibrium, {Gamma = 0.9865, S}; from then on
// wiechert takes gamma from the adsorption-limited model
// (Portable::WiechertSurfactant) with the history of each face, updated
// after each converged step, as SurfaceTension = Wiechert of ExaDG's
// alveolar_hex (Inertia = false). Units g, s, mm: mesh in mm, gamma in
// dyn/cm. --newton-max=N (default 30) limits the Newton iterations per step.
// A step that fails (J <= 0, Newton or CG not converged, CG alpha < 0) is
// repeated as 2, 4, ... substeps of dt / 2, dt / 4, ... (load steps: of the
// load increment and of dt), at most --time-step-halvings=N times (default 6;
// as ReduceTimeStepOnSolverFailure of ExaDG); the next step is a full one
// again. --cg-max=N (default 100000) limits the iterations of a linear solve;
// reaching it fails the step.
//
// --pressure-*: the alveolar air pressure on the same faces, a dead load
// t_0 = -p N per reference area, with p ramped from 0 to p0 until the
// equilibration time t_eq and p = p0 + p1 sin(2 pi (t - t_eq) / T) after it
// (ExaDG's CyclicBaseline, CyclicAmplitude, CyclicPeriod, default 4). It
// needs --surface-tension; --macroscopic then subtracts p V_air / V_box I,
// V_air the reference air volume of the box.
//
// --deformation-path=t0:F0;t1:F1;... with a mesh file replaces the load steps
// and --stretch: F_k is the macroscopic deformation gradient, its diagonal
// (one value: the same in all directions) or, with --periodic, all of it
// (F11,F12,...,F33, row-major), F(t) linear between the waypoints
// and F_0 / F_n before / after them, steps at t = k dt (--time-step) up to the
// last waypoint, from F = I at t = 0 (as DeformationPathTimes and
// DeformationPathGradients of ExaDG's alveolar_hex with its Linear path; for a
// diagonal F the Polar path is the same). Each step adds the homogeneous deformation
// of the increment of F; with --extrapolate (secant predictor) the last
// displacement increment times r = (dF_new : dF_old) / |dF_old|^2 plus the
// homogeneous deformation of dF_new - r dF_old. Newton stops relative to the
// first nonzero |R_0| of a step, the same for the whole path. Needs g = 0.
//
// --periodic with a mesh file: u = H X + w with w periodic between
// opposite faces of the bounding box, as BoundaryConditions = Periodic of
// ExaDG's alveolar_hex, in place of the symmetry conditions. H = F - I of
// --stretch or --deformation-path, or --gradient=H11,H12,...,H33 (row-major,
// at load factor 1). Newton solves for w, H is part of the material on all
// levels (Portable::AffineGradientMaterial), and a load step starts from the
// last w. --pinned-point=x,y,z (default: the centre of the box): w = 0 at the
// closest vertex, which must not lie on the box. The output is u. Needs
// g = 0. The surface tension takes H + Grad w on its faces as well.
//
// At the end the driver prints the wall time and the number of calls of the
// parts of the solver on rank 0 (solver_timings.h).
//
// E.g. with alveolar_hex_small.msh (not in this repository), 55200 hexes of
// an idealized alveolar (Kelvin foam) geometry in [0, 1]^3:
//   mpirun -n 8 ./program 1 0 10 0 1e-8 1 --mesh=alveolar_hex_small.msh --stretch=0.1,0,0

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/function.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/timer.h>

#include <deal.II/distributed/tria.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_tools.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/read_write_vector.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/tridiagonal_matrix.h>

#include <deal.II/numerics/vector_tools.h>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "base/periodicity_constraints.h"
#include "mixed_precision.h"
#include "operators/portable_elasticity_operator.h"
#include "operators/portable_elasticity_tangent_level_operator.h"
#include "operators/portable_surface_tension_operator.h"
#include "pinned_vertex.h"
#include "solution_writer.h"
#include "tangent_pmg.h"

using namespace dealii;

using Number     = double;
using VectorType = LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>;

// number type of the p-multigrid levels (CMake: NEWTON_ELASTICITY_PMG_NUMBER);
// float: own fine level in float, MueLu in AMGNumber
#ifndef NEWTON_ELASTICITY_PMG_NUMBER
#  define NEWTON_ELASTICITY_PMG_NUMBER double
#endif
using PMGNumber = NEWTON_ELASTICITY_PMG_NUMBER;

// number type of the MueLu matrix and hierarchy (CMake:
// NEWTON_ELASTICITY_AMG_NUMBER, float needs Tpetra with float)
#ifndef NEWTON_ELASTICITY_AMG_NUMBER
#  define NEWTON_ELASTICITY_AMG_NUMBER double
#endif
using AMGNumber = NEWTON_ELASTICITY_AMG_NUMBER;

// linearization data stored in float (CMake: NEWTON_ELASTICITY_LINEARIZATION_FLOAT);
// with float levels the float fine level shares the data of the double one
#ifdef PORTABLE_ELASTICITY_LINEARIZATION_SINGLE_PRECISION
constexpr bool linearization_float = true;
#else
constexpr bool linearization_float = false;
#endif

// Ogden storage level (CMake: NEWTON_ELASTICITY_OGDEN_LEVEL): 0 nothing stored
// (grad u recomputed), 1..5 OgdenLinearization gradient .. folded
#ifndef NEWTON_ELASTICITY_OGDEN_LEVEL
#  define NEWTON_ELASTICITY_OGDEN_LEVEL 1
#endif
constexpr int ogden_level = NEWTON_ELASTICITY_OGDEN_LEVEL;
static_assert(ogden_level >= 0 && ogden_level <= 5, "Ogden storage level 0..5");

template <int dim, typename Number>
using OgdenStored = Portable::OgdenMaterial<dim,
                                            Number,
                                            Portable::EigenSolver::closed_form,
                                            static_cast<Portable::OgdenLinearization>(
                                              ogden_level == 0 ? 0 : ogden_level - 1)>;

template <int dim, typename Number>
using OgdenForLevel =
  std::conditional_t<ogden_level == 0,
                     Portable::RecomputedLinearization<dim, Number, OgdenStored<dim, Number>>,
                     OgdenStored<dim, Number>>;

// the same with the macroscopic gradient of --periodic
template <int dim, typename Number>
using PeriodicOgden =
  std::conditional_t<ogden_level == 0,
                     Portable::RecomputedLinearization<
                       dim,
                       Number,
                       Portable::AffineGradientMaterial<dim, Number, OgdenStored<dim, Number>>>,
                     Portable::AffineGradientMaterial<dim, Number, OgdenStored<dim, Number>>>;

constexpr int dim = 3;

// E = 1, nu = 0.3
constexpr double nu = 0.3;



struct Options
{
  unsigned int   n_refinements   = 2;
  unsigned int   n_load_steps    = 4;
  double         g               = 3e-3;
  double         cg_tolerance    = 1e-10;
  double         cg_absolute     = 0.;
  unsigned int   cg_max          = 100000;
  double         newton_relative = 1e-10;
  double         newton_absolute = 0.;
  double         youngs_modulus  = 1.;
  bool           output          = true;
  std::string    mesh_file;
  unsigned int   cg_monitor = 0;
  Tensor<1, dim> stretch;
  bool           predictor = true;
  std::string    material  = "svk";
  std::string    ogden_parameters;
  bool           pmg                  = false;
  bool           flexible_cg          = true;
  bool           gmres                = false;
  unsigned int   gmres_basis          = 50;
  bool           float_tangent        = false;
  double         coarse_tolerance     = 1e-3;
  CoarseSolver   coarse_solver        = CoarseSolver::cg;
  unsigned int   amg_every            = 1;
  double         first_step           = 1.;
  bool           extrapolate          = false;
  double         amg_adaptive         = 0.;
  bool           amg_timers           = false;
  bool           device_memory        = false;
  bool           amg_deterministic    = false;
  bool           smoother_eigenvalues = false;
  bool           cg_eigenvalues       = false;
  bool           symmetry_check       = false;
  unsigned int   amg_eig_iterations   = 30;
  bool           macroscopic          = false;
  unsigned int   smoothing_degree     = 3;
  unsigned int   newton_max           = 30;

  // --surface-tension: none, constant or wiechert; time of load step k: k dt
  std::string surface_tension = "none";
  bool        surface_tangent = true;
  // experiment: the surface tension tangent also on the finest p-level
  // 1: the finest only, 2 (=all): every p-level
  unsigned int       surface_pmg           = 0;
  bool               surface_pmg_diagonal  = true;
  bool               surface_amg           = false;
  bool               coarse_matrix_check   = false;
  double             surface_tension_value = 22.;
  types::boundary_id surface_tension_id    = 6;
  double             time_step             = 0.;
  double             equilibration_time    = 1.;
  unsigned int       hold_steps            = 0;
  unsigned int       time_step_halvings    = 6;
  bool               damping               = true;

  // --deformation-path: waypoints t_k and F_k
  std::vector<double>         path_times;
  std::vector<Tensor<2, dim>> path_deformations;
  bool                        path_is_diagonal = true;

  // --pressure-*: alveolar pressure p0 + p1 sin(2 pi (t - t_eq) / T)
  double pressure_baseline  = 0.;
  double pressure_amplitude = 0.;
  double pressure_period    = 4.;

  // the Chebyshev smoothers; --amg-param in the order given
  unsigned int             smoother_eig_iterations = 15;
  double                   smoothing_range         = 15.;
  std::vector<std::string> amg_parameters;

  // --periodic
  bool                      periodic = false;
  Tensor<2, dim>            gradient;
  std::optional<Point<dim>> pinned_point;

  // --stretch-field: device, host or check
  std::string stretch_field = "device";
  std::string amg_assembly  = "cells";
};



// F(t) of --deformation-path
Tensor<2, dim>
path_deformation(const Options &options, const double t)
{
  const std::vector<double>         &times = options.path_times;
  const std::vector<Tensor<2, dim>> &F     = options.path_deformations;
  if (t <= times.front())
    return F.front();
  if (t >= times.back())
    return F.back();
  unsigned int k = 0;
  while (t > times[k + 1])
    ++k;
  const double r = (t - times[k]) / (times[k + 1] - times[k]);
  return F[k] + r * (F[k + 1] - F[k]);
}

Tensor<1, dim>
diagonal(const Tensor<2, dim> &F)
{
  Tensor<1, dim> result;
  for (unsigned int d = 0; d < dim; ++d)
    result[d] = F[d][d];
  return result;
}



// Material: an AffineGradientMaterial with --periodic
template <int degree, typename Material>
int
run(const Options &options, const Material &material, const std::string &material_description)
{
  constexpr bool periodic = Portable::HasMacroscopicGradient<Material>::value;
  AssertThrow(periodic == options.periodic, ExcInternalError());

  using Operator  = Portable::ElasticityOperator<dim, degree, Number, Material>;
  using FineLevel = Portable::ElasticityTangentLevelOperator<dim, degree, Number, Material>;

  // the p-multigrid in PMGNumber: with float its own fine level, linearized
  // at u rounded to float
  constexpr bool mixed = !std::is_same_v<PMGNumber, Number>;
  using PMGMaterial    = typename RebindMaterial<Material, PMGNumber>::type;
  using PMGVector      = LinearAlgebra::distributed::Vector<PMGNumber, MemorySpace::Default>;
  using PMGFineLevel =
    Portable::ElasticityTangentLevelOperator<dim, degree, PMGNumber, PMGMaterial>;
  using PMG                      = TangentPMG<dim,
                         PMGNumber,
                         PMGMaterial,
                         HexTangentLevels<dim, PMGNumber, PMGMaterial>,
                         Material>;
  const PMGMaterial pmg_material = RebindMaterial<Material, PMGNumber>::convert(material);
  // the float fine level reads the data the residual stores
  constexpr bool shared_data =
    mixed && linearization_float && Operator::n_linearization_components > 0;
  AssertThrow(!options.float_tangent || (mixed && options.pmg),
              ExcMessage("--tangent=float needs --pmg and levels in float"));

  const unsigned int    n_refinements = options.n_refinements;
  const unsigned int    n_load_steps  = options.n_load_steps;
  const double          g             = options.g;
  const double          cg_tolerance  = options.cg_tolerance;
  const bool            output        = options.output;
  const std::string    &mesh_file     = options.mesh_file;
  const unsigned int    cg_monitor    = options.cg_monitor;
  const Tensor<1, dim> &stretch       = options.stretch;

  // a mesh file with --stretch or --deformation-path: the faces at the upper
  // bounds are prescribed
  const bool has_path = !options.path_times.empty();
  const bool has_stretch =
    !mesh_file.empty() && (stretch.norm() != 0. || has_path || options.gradient.norm() != 0.);
  AssertThrow(!has_path || (!mesh_file.empty() && options.time_step > 0. && stretch.norm() == 0. &&
                            options.hold_steps == 0 && options.first_step >= 1. && g == 0. &&
                            options.stretch_field == "device"),
              ExcMessage("--deformation-path needs --mesh, --time-step and g = 0, and replaces "
                         "--stretch, --hold-steps, --first-step, --stretch-field"));

  AssertThrow(periodic || options.gradient.norm() == 0., ExcMessage("--gradient needs --periodic"));
  AssertThrow(periodic || options.path_is_diagonal,
              ExcMessage("--deformation-path: an F off the diagonal needs --periodic"));
  AssertThrow(!periodic || (!mesh_file.empty() && g == 0. && options.predictor &&
                            options.stretch_field == "device" &&
                            (options.gradient.norm() == 0. || (stretch.norm() == 0. && !has_path))),
              ExcMessage("--periodic needs --mesh and g = 0, one of --stretch, --gradient and "
                         "--deformation-path, and no --no-predictor, --stretch-field"));

  const MPI_Comm     comm = MPI_COMM_WORLD;
  ConditionalOStream pcout(std::cout, Utilities::MPI::this_mpi_process(comm) == 0);

  // the whole run; time_setup: up to the first load step
  Timer  total_timer;
  double time_setup = 0.;

  // the parts of the setup, one after the other
  std::optional<SolverTimings::Scope> setup_timing(std::in_place, "setup"), setup_part;

  parallel::distributed::Triangulation<dim> tria(comm);
  BoundingBox<dim>                          box({Point<dim>(), Point<dim>(4., 1., 1.)});
  if (mesh_file.empty())
    GridGenerator::subdivided_hyper_rectangle(
      tria, {4, 1, 1}, Point<dim>(), Point<dim>(4., 1., 1.), /*colorize*/ true);
  else
    {
      setup_part.emplace("setup: mesh file");
      Triangulation<dim> serial;
      GridIn<dim>        grid_in(serial);
      std::ifstream      in(mesh_file);
      AssertThrow(in, ExcMessage("cannot open " + mesh_file));
      grid_in.read_msh(in);

      box              = GridTools::compute_bounding_box(serial);
      const double tol = 1e-8 * box.side_length(0);
      for (const auto &cell : serial.active_cell_iterators())
        for (const auto &face : cell->face_iterators())
          if (face->at_boundary())
            {
              face->set_boundary_id(6);
              const Point<dim> c = face->center();
              for (unsigned int d = 0; d < dim; ++d)
                {
                  if (std::abs(c[d] - box.lower_bound(d)) < tol)
                    face->set_boundary_id(2 * d);
                  else if (std::abs(c[d] - box.upper_bound(d)) < tol)
                    face->set_boundary_id(2 * d + 1);
                }
            }
      setup_part.emplace("setup: distributed triangulation");
      tria.copy_triangulation(serial);
      if (periodic)
        {
          // the cells behind a periodic face become ghost cells
          std::vector<GridTools::PeriodicFacePair<typename Triangulation<dim>::cell_iterator>>
            face_pairs;
          for (unsigned int d = 0; d < dim; ++d)
            GridTools::collect_periodic_faces(tria, 2 * d, 2 * d + 1, d, face_pairs);
          tria.add_periodicity(face_pairs);
        }
    }
  tria.refine_global(n_refinements);

  // --periodic: the vertex with w = 0
  Point<dim> pinned_vertex;
  if (periodic)
    {
      pinned_vertex =
        find_pinned_vertex(tria, box, options.pinned_point ? *options.pinned_point : box.center());
      pcout << "periodic: w = 0 at the vertex " << pinned_vertex << std::endl;
    }

  setup_part.emplace("setup: DoFs and constraints");
  const FESystem<dim> fe(FE_Q<dim>{degree}, dim);
  const MappingQ<dim> mapping(degree);
  DoFHandler<dim>     dof_handler(tria);
  dof_handler.distribute_dofs(fe);

  const IndexSet locally_owned_dofs    = dof_handler.locally_owned_dofs();
  const IndexSet locally_relevant_dofs = DoFTools::extract_locally_relevant_dofs(dof_handler);

  // beam: clamped at x = 0 (boundary id 0 of the colorized box); mesh file:
  // symmetry, u_d = 0 on the face at the lower bound in direction d, and with
  // a stretch u_d prescribed on the face at the upper bound, by the driver:
  // Portable::MatrixFree reads constrained DoFs as zero, so the operator gets
  // the symmetry constraints only. --periodic: periodicity and the pinned
  // vertex, nothing prescribed. The same for every multigrid level.
  const auto level_setup = [&](const DoFHandler<dim>     &level_dof_handler,
                               AffineConstraints<Number> &level_constraints,
                               IndexSet                  &prescribed)
  {
    const MappingQ<dim> level_mapping(1);
    level_constraints.reinit(level_dof_handler.locally_owned_dofs(),
                             DoFTools::extract_locally_relevant_dofs(level_dof_handler));
    prescribed = IndexSet(level_dof_handler.n_dofs());
    if (periodic)
      {
        Portable::make_periodicity_constraints(level_dof_handler, level_constraints);
        constrain_pinned_vertex(level_dof_handler, box, pinned_vertex, level_constraints);
      }
    else if (mesh_file.empty())
      VectorTools::interpolate_boundary_values(level_mapping,
                                               level_dof_handler,
                                               0,
                                               Functions::ZeroFunction<dim, Number>(dim),
                                               level_constraints);
    else
      for (unsigned int d = 0; d < dim; ++d)
        {
          ComponentMask mask(dim, false);
          mask.set(d, true);
          VectorTools::interpolate_boundary_values(level_mapping,
                                                   level_dof_handler,
                                                   2 * d,
                                                   Functions::ZeroFunction<dim, Number>(dim),
                                                   level_constraints,
                                                   mask);
          if (has_stretch)
            {
              std::map<types::global_dof_index, Number> values;
              VectorTools::interpolate_boundary_values(
                level_mapping,
                level_dof_handler,
                2 * d + 1,
                Functions::ConstantFunction<dim, Number>(1., dim),
                values,
                mask);
              for (const auto &[i, value] : values)
                prescribed.add_index(i);
            }
        }
    level_constraints.close();
  };

  AffineConstraints<Number> constraints;
  IndexSet                  prescribed;
  level_setup(dof_handler, constraints, prescribed);

  SolverTimings::report_memory = options.device_memory;
  SolverTimings::memory("start");
  setup_part.emplace("setup: fine level operator");
  FineLevel fine_level(dof_handler, constraints, material, prescribed);
  SolverTimings::memory("after the fine level operator");
  Operator &op = fine_level.get_operator();

  setup_part.emplace("setup: p-multigrid");
  std::unique_ptr<PMG>          pmg;
  std::unique_ptr<PMGFineLevel> pmg_fine;
  AffineConstraints<PMGNumber>  pmg_constraints;
  // u and the vectors of the preconditioner in PMGNumber (mixed only)
  PMGVector u_pmg, src_pmg, dst_pmg;
  if (options.pmg)
    {
      const auto pmg_level_setup = [&](const DoFHandler<dim>        &level_dof_handler,
                                       AffineConstraints<PMGNumber> &level_constraints,
                                       IndexSet                     &level_prescribed)
      {
        if constexpr (mixed)
          {
            AffineConstraints<Number> level_constraints_number;
            level_setup(level_dof_handler, level_constraints_number, level_prescribed);
            level_constraints.copy_from(level_constraints_number);
          }
        else
          level_setup(level_dof_handler, level_constraints, level_prescribed);
      };
      PMGFineLevel *pmg_fine_level = nullptr;
      if constexpr (mixed)
        {
          setup_part.emplace("setup: p-multigrid: fine level in float");
          pmg_constraints.copy_from(constraints);
          pmg_fine =
            std::make_unique<PMGFineLevel>(dof_handler, pmg_constraints, pmg_material, prescribed);
          pmg_fine_level = pmg_fine.get();
          for (PMGVector *v : {&u_pmg, &src_pmg, &dst_pmg})
            pmg_fine->initialize_dof_vector(*v);
          setup_part.emplace("setup: p-multigrid");
        }
      else
        {
          pmg_constraints.copy_from(constraints);
          pmg_fine_level = &fine_level;
        }
      pmg = std::make_unique<PMG>(*pmg_fine_level,
                                  pmg_constraints,
                                  prescribed,
                                  pmg_material,
                                  material,
                                  pmg_level_setup,
                                  options.smoothing_degree,
                                  options.coarse_tolerance,
                                  options.coarse_solver);
      pmg->set_coarse_timers(options.amg_timers);
      pmg->set_coarse_deterministic(options.amg_deterministic);
      pmg->set_coarse_assembly(options.amg_assembly);
      pmg->set_coarse_eigenvalue_iterations(options.amg_eig_iterations);
      pmg->set_coarse_parameters(options.amg_parameters);
      pmg->report_smoother_eigenvalues    = options.smoother_eigenvalues;
      pmg->smoother_eigenvalue_iterations = options.smoother_eig_iterations;
      pmg->smoothing_range                = options.smoothing_range;
      pcout << "p-multigrid: degrees";
      for (unsigned int l = pmg->n_levels(); l-- > 0;)
        pcout << " " << pmg->degree(l);
      pcout << ", Chebyshev degree " << options.smoothing_degree << ", coarse "
            << (options.coarse_solver == CoarseSolver::cg ?
                  "CG to " + std::to_string(options.coarse_tolerance) :
                options.coarse_solver == CoarseSolver::amg_cg ?
                  "CG + MueLu to " + std::to_string(options.coarse_tolerance) :
                  std::string("MueLu V-cycle"))
            << ", outer "
            << (options.gmres       ? "GMRES" :
                options.flexible_cg ? "FCG" :
                                      "CG")
            << (mixed ? ", levels in float" : "") << ", AMG in "
            << (std::is_same_v<AMGNumber, float> ? "float" : "double")
            << (shared_data         ? ", linearization data in float, shared" :
                linearization_float ? ", linearization data in float" :
                                      "")
            << (options.float_tangent ? ", tangent solve in float" : "") << std::endl;
    }

  SolverTimings::memory("after the p-multigrid setup");
  setup_part.emplace("setup: vectors and masks");
  VectorType u, residual, du, force, free_mask, stretch_direction, u_previous, du_step;
  for (VectorType *v :
       {&u, &residual, &du, &force, &free_mask, &stretch_direction, &u_previous, &du_step})
    op.initialize_dof_vector(*v);

  // stretch_direction: 1 on the DoFs of u_d at the upper bound in direction d;
  // free_mask: 0 on these and the constrained DoFs (the residual rows
  // evaluate_residual_and_linearize() sets to u)
  {
    LinearAlgebra::ReadWriteVector<Number> rw_mask(locally_owned_dofs),
      rw_stretch(locally_owned_dofs);
    for (const auto i : locally_owned_dofs)
      {
        const bool is_prescribed = prescribed.is_element(i);
        rw_mask(i)               = (constraints.is_constrained(i) || is_prescribed) ? 0. : 1.;
        rw_stretch(i)            = is_prescribed ? 1. : 0.;
      }
    free_mask.import_elements(rw_mask, VectorOperation::insert);
    stretch_direction.import_elements(rw_stretch, VectorOperation::insert);
  }

  // --periodic: H = F - I at load factor load (--deformation-path: at time t)
  const auto macroscopic_gradient = [&](const double load, const double t)
  {
    Tensor<2, dim> H = load * options.gradient;
    for (unsigned int d = 0; d < dim; ++d)
      H[d][d] += has_path ? -1. : load * stretch[d] / box.side_length(d);
    if (has_path)
      H += path_deformation(options, t);
    return H;
  };
  Tensor<2, dim> H; // of the current load step, 0 without --periodic
  const auto     set_macroscopic_gradient = [&](const Tensor<2, dim> &new_H)
  {
    H = new_H;
    if constexpr (periodic)
      {
        fine_level.set_macroscopic_gradient(H);
        if (pmg_fine)
          pmg_fine->set_macroscopic_gradient(H);
        if (pmg)
          pmg->set_macroscopic_gradient(H);
      }
  };

  // the stretch at load factor 1, the homogeneous deformation
  // u_d = d_d (x_d - x_min,d) / L_d: 0 on the symmetry faces, d_d on
  // the stretched ones; prescribing it on the faces only puts the whole
  // increment into the first layer of cells (--no-predictor)
  setup_part.emplace("setup: stretch field");
  VectorType stretch_increment;
  op.initialize_dof_vector(stretch_increment);
  if (has_stretch && !has_path && !periodic)
    {
      Tensor<1, dim> slope;
      for (unsigned int d = 0; d < dim; ++d)
        slope[d] = stretch[d] / box.side_length(d);

      // --stretch-field=host|check: by VectorTools::interpolate() on the host
      VectorType from_host;
      if (options.stretch_field != "device")
        {
          LinearAlgebra::distributed::Vector<Number, MemorySpace::Host> host(locally_owned_dofs,
                                                                             locally_relevant_dofs,
                                                                             comm);
          VectorTools::interpolate(mapping,
                                   dof_handler,
                                   VectorFunctionFromTensorFunctionObject<dim, Number>(
                                     [&](const Point<dim> &x)
                                     {
                                       Tensor<1, dim, Number> value;
                                       for (unsigned int d = 0; d < dim; ++d)
                                         value[d] = slope[d] * (x[d] - box.lower_bound(d));
                                       return value;
                                     }),
                                   host);
          constraints.set_zero(host);
          LinearAlgebra::ReadWriteVector<Number> rw(locally_owned_dofs);
          rw.import_elements(host, VectorOperation::insert);
          op.initialize_dof_vector(from_host);
          from_host.import_elements(rw, VectorOperation::insert);
        }
      if (options.stretch_field == "host")
        stretch_increment = from_host;
      else
        op.interpolate_linear_field(stretch_increment, box.get_boundary_points().first, slope);
      if (options.stretch_field == "check")
        {
          from_host.add(-1., stretch_increment);
          pcout << "stretch field: device - host, max " << from_host.linfty_norm() << " of "
                << stretch_increment.linfty_norm() << std::endl;
        }
      if (!options.predictor)
        stretch_increment.scale(stretch_direction);
    }

  // F = (v, (0, 0, -g)), zero on the constrained DoFs
  // --surface-tension: the operator on the faces, the history of each face
  // (the equilibrium of the kinetics at the start) and the time of the current load step
  std::unique_ptr<Portable::SurfaceTensionOperator<dim, Number>> surface;
  Kokkos::View<Portable::SurfactantState<Number> *, MemorySpace::Default::kokkos_space>
                                             surfactant_states;
  const Portable::WiechertSurfactant<Number> surfactant;
  const bool                                 wiechert       = options.surface_tension == "wiechert";
  double                                     reference_area = 0.;
  double                                     time           = 0.;
  double                                     time_step      = options.time_step;
  const double                               equilibrium_gamma =
    wiechert ? surfactant.equilibrium_surface_tension() : options.surface_tension_value;
  if (options.surface_tension != "none")
    {
      setup_part.emplace("setup: surface tension");
      surface = std::make_unique<Portable::SurfaceTensionOperator<dim, Number>>(
        mapping, dof_handler, options.surface_tension_id, degree + 1, &constraints);
      surface->compute_areas(u);
      reference_area    = surface->total_area();
      surfactant_states = decltype(surfactant_states)("surfactant states", surface->n_faces());
      surface->update_states(surfactant_states, surfactant, options.time_step, true);
      pcout << "surface tension: " << options.surface_tension << " on boundary id "
            << options.surface_tension_id << ", " << Utilities::MPI::sum(surface->n_faces(), comm)
            << " faces, area " << reference_area << ", gamma " << equilibrium_gamma
            << " after the equilibration time " << options.equilibration_time << ", time step "
            << options.time_step << ", "
            << (options.surface_tangent ? "consistent tangent" : "dead load") << std::endl;
      if (options.pressure_baseline != 0. || options.pressure_amplitude != 0.)
        pcout << "alveolar pressure: " << options.pressure_baseline << " + "
              << options.pressure_amplitude << " sin(2 pi (t - " << options.equilibration_time
              << ") / " << options.pressure_period << "), ramped from 0 before" << std::endl;
    }

  // --surface-pmg[=all]: the surface tangent in PMGNumber on the free DoFs,
  // added to the finest p-level or to all of them (the AMG does not see it),
  // linearized in pmg->update(): gamma and dgamma/dS of the fine residual, u
  // of the level
  struct PMGSurface
  {
    std::unique_ptr<Portable::SurfaceTensionOperator<dim, PMGNumber>> owned;
    const Portable::SurfaceTensionOperator<dim, PMGNumber>           *op = nullptr;
    IndexSet                                                          prescribed;
    PMGVector                                                         mask, src, dst;

    // mask: 0 on the prescribed DoFs
    void
    prepare(const PMGVector &v)
    {
      if (mask.size() == 0)
        {
          // 0 on the prescribed DoFs; the operator skips the
          // constrained ones
          mask.reinit(v, true);
          src.reinit(v, true);
          dst.reinit(v, true);
          const IndexSet                            owned = v.locally_owned_elements();
          LinearAlgebra::ReadWriteVector<PMGNumber> rw(owned);
          for (const auto i : owned)
            rw(i) = prescribed.is_element(i) ? 0. : 1.;
          mask.import_elements(rw, VectorOperation::insert);
        }
    }
  };
  std::vector<std::unique_ptr<PMGSurface>> pmg_surfaces;
  if (options.surface_pmg > 0)
    {
      AssertThrow(surface && pmg && options.surface_tangent,
                  ExcMessage("--surface-pmg needs --surface-tension, --pmg and its tangent"));
      const unsigned int n_levels = pmg->n_levels();
      for (unsigned int l = (options.surface_pmg == 2 ? 0 : n_levels - 1); l < n_levels; ++l)
        {
          auto      &s    = *pmg_surfaces.emplace_back(std::make_unique<PMGSurface>());
          const bool fine = (l + 1 == n_levels);
          if constexpr (!mixed)
            if (fine)
              s.op = surface.get();
          if (s.op == nullptr)
            {
              const DoFHandler<dim> &level_dofs = pmg->level_dof_handler(l);
              s.owned = std::make_unique<Portable::SurfaceTensionOperator<dim, PMGNumber>>(
                mapping,
                level_dofs,
                options.surface_tension_id,
                level_dofs.get_fe().degree + 1,
                &pmg->level_constraints(l));
              s.op = s.owned.get();
            }
          s.prescribed = pmg->level_prescribed(l);
          std::function<void(const PMGVector &)> linearize;
          if (s.owned)
            linearize = [&s, &surface](const PMGVector &u_level)
            { s.owned->linearize_from(*surface, u_level); };
          pmg->set_level_addition(
            l,
            [&s](PMGVector &dst, const PMGVector &src)
            {
              const SolverTimings::Scope timing("CG: preconditioner: surface tension");
              s.prepare(src);
              s.src = src;
              s.src.scale(s.mask);
              s.dst = 0.;
              s.op->vmult_add(s.dst, s.src);
              s.dst.scale(s.mask);
              dst += s.dst;
            },
            linearize,
            options.surface_pmg_diagonal ? std::function<void(PMGVector &)>(
                                             [&s](PMGVector &diagonal)
                                             {
                                               s.prepare(diagonal);
                                               s.dst = 0.;
                                               s.op->add_diagonal(s.dst);
                                               s.dst.scale(s.mask);
                                               diagonal += s.dst;
                                             }) :
                                           std::function<void(PMGVector &)>());
        }
      pcout << "surface tension tangent on " << pmg_surfaces.size() << " of " << n_levels
            << " p-levels (--surface-pmg)" << std::endl;
    }

  // --surface-amg: gamma and dgamma/dS of the fine residual per face
  if (options.surface_amg)
    {
      AssertThrow(surface && pmg && options.surface_tangent,
                  ExcMessage("--surface-amg needs --surface-tension, --pmg and its tangent"));
      pmg->set_coarse_surface_term(
        options.surface_tension_id,
        [&surface](std::vector<std::array<double, 2>> &tension, Tensor<2, dim> &H)
        {
          const auto values =
            Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                surface->linearization_tension_values());
          tension.resize(values.extent(0));
          for (unsigned int f = 0; f < tension.size(); ++f)
            tension[f] = {{double(values(f, 0)), double(values(f, 1))}};
          H = surface->get_macroscopic_gradient();
        });
      pcout << "surface tension tangent in the AMG matrix (--surface-amg)" << std::endl;
    }

  setup_part.emplace("setup: body force");
  if (g != 0.)
    {
      LinearAlgebra::distributed::Vector<Number, MemorySpace::Host> force_host(
        locally_owned_dofs, locally_relevant_dofs, comm);
      Vector<Number> body_force(dim);
      body_force[dim - 1] = -g;
      VectorTools::create_right_hand_side(mapping,
                                          dof_handler,
                                          QGauss<dim>(degree + 1),
                                          Functions::ConstantFunction<dim, Number>(body_force),
                                          force_host,
                                          constraints);
      force_host.compress(VectorOperation::add);
      constraints.set_zero(force_host);
      LinearAlgebra::ReadWriteVector<Number> rw(locally_owned_dofs);
      rw.import_elements(force_host, VectorOperation::insert);
      force.import_elements(rw, VectorOperation::insert);
    }
  const double force_norm = force.l2_norm();

  pcout << "Newton: " << material_description
        << " mesh=" << (mesh_file.empty() ? "beam" : mesh_file) << " degree=" << degree
        << " cells=" << tria.n_global_active_cells() << " dofs=" << dof_handler.n_dofs()
        << " ranks=" << Utilities::MPI::n_mpi_processes(comm) << " g=" << g
        << " stretch=" << stretch;
  if (periodic && !has_path)
    pcout << " periodic, H=" << macroscopic_gradient(1., 0.);
  pcout << (options.predictor ? "" : " (no predictor)") << " load_steps=" << n_load_steps
        << " first_step=" << options.first_step
        << (options.extrapolate ? " (extrapolated guess)" : "") << " cg_tolerance=" << cg_tolerance
        << " cg_absolute=" << options.cg_absolute << " newton=" << options.newton_relative
        << " (relative), " << options.newton_absolute << " (absolute)" << std::endl;
  if (has_path)
    {
      pcout << "deformation path (t: " << (options.path_is_diagonal ? "diagonal of F" : "F")
            << "):";
      for (unsigned int k = 0; k < options.path_times.size(); ++k)
        {
          pcout << (k > 0 ? ";" : "") << " " << options.path_times[k] << ": ";
          if (options.path_is_diagonal)
            pcout << diagonal(options.path_deformations[k]);
          else
            pcout << options.path_deformations[k];
        }
      pcout << std::endl;
    }

  const PreconditionIdentity identity;

  double       time_residual = 0., time_cg = 0.;
  unsigned int n_newton_total = 0, n_cg_total = 0, n_coarse_total = 0, n_step_cuts = 0,
               n_time_step_halvings = 0;

  // --amg-adaptive: CG iterations per digit of the first solve after the last
  // rebuild of the AMG hierarchy (0: none yet), and whether to rebuild next
  double       amg_reference_rate = 0.;
  bool         amg_rebuild_next   = true;
  unsigned int n_amg_rebuilds     = 0;

  const unsigned int     max_newton    = options.newton_max;
  constexpr unsigned int max_step_cuts = 10;

  // gamma while equilibrating (and for --surface-tension=constant after it)
  const auto ramped_gamma = [&]()
  {
    const double teq = options.equilibration_time;
    return equilibrium_gamma * (teq > 0. ? std::min(time / teq, 1.) : 1.);
  };

  // the alveolar pressure at the current time
  const bool with_pressure = options.pressure_baseline != 0. || options.pressure_amplitude != 0.;
  const auto alveolar_pressure = [&]()
  {
    const double teq = options.equilibration_time;
    if (time < teq)
      return options.pressure_baseline * time / teq;
    return options.pressure_baseline +
           options.pressure_amplitude *
             std::sin(2. * numbers::PI * (time - teq) / options.pressure_period);
  };

  // the surface tension at the current time: the history of the faces once
  // equilibrated (wiechert)
  const auto add_surface_tension = [&]()
  {
    const SolverTimings::Scope timing("residual + linearize: surface tension");
    surface->set_macroscopic_gradient(H);
    if (wiechert && time >= options.equilibration_time)
      surface->add_residual(residual,
                            u,
                            Portable::WiechertSurfaceTension<Number>{surfactant,
                                                                     surfactant_states,
                                                                     time_step});
    else
      surface->add_residual(residual, u, Portable::ConstantSurfaceTension<Number>{ramped_gamma()});
    // - int t_0 . v dS0 with t_0 = -p N
    if (with_pressure)
      surface->add_normal_load(residual, alveolar_pressure());
  };

  // R(u) - load F on the free DoFs; NaN where J <= 0 (Ogden)
  const auto compute_residual = [&](const double load)
  {
    const SolverTimings::Scope timing("residual + linearize");
    Timer                      timer;
    fine_level.linearize(residual, u);
    if (surface)
      add_surface_tension();
    residual.add(-load, force);
    residual.scale(free_mask);
    const double norm = residual.l2_norm();
    Kokkos::fence();
    time_residual += timer.wall_time();
    return norm;
  };

  // --periodic: H X + w
  const auto u_on_host = [&]()
  {
    return displacement_on_host(
      dof_handler, mapping, constraints, u, periodic, H, box.get_boundary_points().first);
  };

  SolutionWriter<dim, Number> writer(dof_handler, mapping);
  if (output)
    writer.write(u_on_host(), 0, 0.);

  // --macroscopic: the first Piola-Kirchhoff stress integrated over the solid
  // and divided by the volume of the bounding box, and the reference and
  // current solid volume (as the macroscopic quantities of ExaDG's
  // alveolar_hex application)
  const auto print_macroscopic = [&](const double load)
  {
    // P (row-major), reference volume, current volume
    auto sums = op.integrate_stress(u);
    // + int gamma d||n*||/dF dS0 at the last residual, the converged u
    std::array<double, dim * dim + 2> surface_sums{};
    if (surface)
      {
        surface_sums = surface->integrate_stress();
        for (unsigned int i = 0; i < dim * dim; ++i)
          sums[i] += surface_sums[i];
      }

    double box_volume = 1.;
    for (unsigned int d = 0; d < dim; ++d)
      box_volume *= box.side_length(d);

    const std::streamsize precision = pcout.get_stream().precision();
    // - p V_air / V_box I
    const double p     = with_pressure ? alveolar_pressure() : 0.;
    const double V_air = box_volume - sums[dim * dim];
    for (unsigned int d = 0; d < dim; ++d)
      sums[d * dim + d] -= p * V_air;

    pcout << "  macroscopic: load " << std::scientific << std::setprecision(10) << load;
    if (periodic)
      pcout << " F " << H + unit_symmetric_tensor<dim>();
    else if (has_path)
      pcout << " F " << diagonal(path_deformation(options, time));
    if (with_pressure)
      pcout << " pressure " << p;
    pcout << " P";
    for (unsigned int i = 0; i < dim * dim; ++i)
      pcout << " " << sums[i] / box_volume;
    pcout << " solid volume " << sums[dim * dim] << " -> " << sums[dim * dim + 1];
    if (surface)
      pcout << " alveolar area " << reference_area << " -> " << surface_sums[dim * dim + 1]
            << " mean gamma " << surface_sums[dim * dim] / surface_sums[dim * dim + 1];
    pcout << std::defaultfloat << std::setprecision(precision) << std::endl;
  };

  // load factors 1/n, ..., 1; --first-step=f < 1 puts f/n in front (as the
  // quasi-static driver of ExaDG with f = 0.01)
  std::vector<double> loads;
  if (options.first_step < 1.)
    loads.push_back(options.first_step / n_load_steps);
  for (unsigned int step = 1; step <= n_load_steps; ++step)
    loads.push_back(static_cast<double>(step) / n_load_steps);
  // --hold-steps: lambda = 1 while the time goes on
  for (unsigned int step = 0; step < options.hold_steps; ++step)
    loads.push_back(1.);
  // --deformation-path: steps at k dt up to the last waypoint, no body force
  if (has_path)
    loads.assign(static_cast<unsigned int>(
                   std::ceil(options.path_times.back() / options.time_step - 1e-9)),
                 1.);
  Tensor<2, dim> path_applied = unit_symmetric_tensor<dim>(); // F in u
  Tensor<2, dim> path_last_increment;                         // dF of the last step (--extrapolate)

  // per load step, for the table at the end: the counters and times at its
  // start, closed at the start of the next step and after the last one
  struct StepRecord
  {
    double       load;
    unsigned int n_newton, n_cg, n_amg;
    double       time_solve, time_total;
  };
  std::vector<StepRecord> step_records;
  StepRecord              step_start{};
  const auto              step_counters = [&](const double load)
  {
    return StepRecord{load,
                      n_newton_total,
                      n_cg_total,
                      n_amg_rebuilds,
                      time_residual + time_cg,
                      total_timer.wall_time()};
  };
  const auto close_step = [&]()
  {
    const StepRecord now = step_counters(step_start.load);
    step_records.push_back({step_start.load,
                            now.n_newton - step_start.n_newton,
                            now.n_cg - step_start.n_cg,
                            now.n_amg - step_start.n_amg,
                            now.time_solve - step_start.time_solve,
                            now.time_total - step_start.time_total});
  };

  // after a converged step: the history of the faces from their areas in the
  // last residual (wiechert), and gamma, Gamma and the area
  const auto update_surface_tension = [&]()
  {
    const bool equilibrating = time < options.equilibration_time;
    // the film starts at the equilibration time (as ExaDG): the state is reset there too
    const bool reset = time <= options.equilibration_time + 1e-6 * time_step;
    pcout << "  surface tension: t = " << time;
    if (wiechert)
      {
        surface->update_states(surfactant_states,
                               surfactant,
                               time_step,
                               reset);
        const auto summary = surface->summary(surfactant_states, surfactant);
        if (equilibrating)
          pcout << ", gamma " << ramped_gamma() << " (equilibrating)";
        else
          pcout << ", gamma " << summary.gamma_min << " ... " << summary.gamma_max << ", Gamma "
                << summary.concentration_min << " ... " << summary.concentration_max;
        pcout << ", area " << summary.area / reference_area << " S0" << std::endl;
      }
    else
      pcout << ", gamma " << ramped_gamma() << ", area " << surface->total_area() / reference_area
            << " S0" << std::endl;
  };
  double last_reference_norm = 0.;
  // the masked vectors of the surface tangent
  VectorType surface_src, surface_dst;
  if (surface && options.surface_tangent)
    {
      surface_src.reinit(free_mask);
      surface_dst.reinit(free_mask);
    }

  setup_part.reset();
  setup_timing.reset();
  SolverTimings::memory("end of the setup");
  time_setup = total_timer.wall_time();
  // the substeps of the current step and the one in work
  unsigned int   n_substeps = 1, substep = 0;
  bool           retry = false;
  Tensor<2, dim> path_applied_before;
  // load factor in u and its last increment
  double load_applied = 0., load_last_increment = 0.;
  for (unsigned int step = 1; step <= loads.size(); ++step)
    {
      // the load factor of a substep: linear over the step
      const double load_start = (step > 1) ? loads[step - 2] : 0.;
      const double load =
        (substep + 1 == n_substeps) ?
          loads[step - 1] :
          load_start + (loads[step - 1] - load_start) * (substep + 1) / n_substeps;
      if (step > 1 && substep == 0 && !retry)
        close_step();
      time_step = options.time_step / n_substeps;
      time      = (substep + 1 == n_substeps) ?
                    step * options.time_step :
                    (step - 1) * options.time_step + (substep + 1) * time_step;
      if (substep == 0 && !retry)
        step_start = step_counters(has_path ? time : load);
      pcout << (n_substeps > 1 ? "  substep " + std::to_string(substep + 1) + " of " +
                                   std::to_string(n_substeps) + " of " :
                                 std::string())
            << "load step " << step;
      if (has_path)
        {
          if (options.path_is_diagonal)
            pcout << ", F = diag(" << diagonal(path_deformation(options, time)) << ")";
          else
            pcout << ", F = (" << path_deformation(options, time) << ")";
        }
      else
        pcout << ", lambda = " << load;
      if (surface)
        pcout << ", t = " << time;
      if (with_pressure)
        pcout << ", p = " << alveolar_pressure();
      pcout << std::endl;

      // initial guess: the homogeneous deformation of the load increment, or
      // (--extrapolate, from the second step on) the last displacement
      // increment scaled by the ratio of the load increments; both give the
      // prescribed DoFs their new values
      const double load_increment = load - load_applied;
      const double last_increment = retry ? 0. : load_last_increment;
      if (periodic)
        set_macroscopic_gradient(macroscopic_gradient(load, time));
      if (has_path)
        {
          // the homogeneous deformation of dF = F(t) - F(t_prev): slope the
          // increment of F_dd; --extrapolate: plus r (u_n - u_{n-1}), the
          // homogeneous part then only for dF - r dF_old
          const Tensor<2, dim> F  = path_deformation(options, time);
          const Tensor<2, dim> dF = F - path_applied;
          // no extrapolation in a repeated step or over a last increment of
          // round-off size
          double r = (options.extrapolate && !retry && path_last_increment.norm_square() > 0.) ?
                       scalar_product(dF, path_last_increment) / path_last_increment.norm_square() :
                       0.;
          if (!(std::abs(r) <= 100.))
            r = 0.;
          path_applied_before = path_applied;
          // --periodic: H has the homogeneous part, stretch_increment is 0
          if (!periodic)
            op.interpolate_linear_field(stretch_increment,
                                        box.get_boundary_points().first,
                                        diagonal(dF - r * path_last_increment));
          if (!options.predictor)
            stretch_increment.scale(stretch_direction);
          if (r != 0.)
            {
              du_step.sadd(-1., 1., u); // u_n - u_{n-1}
              u_previous = u;
              u.add(r, du_step);
            }
          else
            u_previous = u;
          u += stretch_increment;
          path_applied        = F;
          path_last_increment = dF;
        }
      else if (options.extrapolate && step > 1 && load_increment > 0. && last_increment > 0.)
        {
          du_step.sadd(-1., 1., u); // u_n - u_{n-1}
          u_previous = u;
          u.add(load_increment / last_increment, du_step);
        }
      else
        {
          u_previous = u;
          u.add(load_increment, stretch_increment);
        }
      du_step             = u_previous;
      load_applied        = load;
      load_last_increment = load_increment;
      // the tolerance of the small first step is that of a regular step: its
      // own would be below round-off
      const double step_scale     = load_increment > 0. ? (1. / n_load_steps) / load_increment : 1.;
      double       reference_norm = step_scale * load * force_norm;

      double residual_norm = compute_residual(load);
      // a failed step is repeated with half the time step (load increment)
      const bool can_halve = n_substeps < (1u << std::min(options.time_step_halvings, 30u));
      bool       failed    = !std::isfinite(residual_norm);
      AssertThrow(!failed || can_halve,
                  ExcMessage("J <= 0 at the start of load step " + std::to_string(step) +
                             ": more load steps needed"));
      if (has_stretch)
        reference_norm = std::max(reference_norm, step_scale * residual_norm);
      // a hold step (--hold-steps): the tolerance of the last load step
      if (load_increment == 0. && step > 1)
        reference_norm = last_reference_norm;
      // --deformation-path: the first nonzero |R_0|, fixed
      if (has_path)
        reference_norm = (last_reference_norm > 0.) ? last_reference_norm : residual_norm;
      if (!failed)
        last_reference_norm = reference_norm;

      double       previous_norm = 0.;
      bool         converged     = false;
      unsigned int it            = 0;
      for (; it <= max_newton && !failed; ++it)
        {
          pcout << "  it " << std::setw(2) << it << "  |R| = " << std::scientific
                << std::setprecision(3) << residual_norm;
          if (it > 0)
            pcout << "  |R|/|R_prev|^2 = " << residual_norm / (previous_norm * previous_norm);
          pcout << std::defaultfloat;

          const double newton_target =
            std::max(options.newton_relative * reference_norm, options.newton_absolute);
          if (residual_norm <= newton_target)
            {
              pcout << std::endl;
              converged = true;
              break;
            }

          residual *= -1.;
          // no more accuracy than Newton's stopping criterion needs
          SolverControl control(
            options.cg_max,
            std::max({cg_tolerance * residual_norm, options.cg_absolute, 0.1 * newton_target}));
          SolverCG<VectorType>         cg(control);
          SolverFlexibleCG<VectorType> fcg(control);
          SolverGMRES<VectorType>      gmres(
            control, typename SolverGMRES<VectorType>::AdditionalData(options.gmres_basis, true));
          SolverBase<VectorType> &solver =
            !pmg                ? static_cast<SolverBase<VectorType> &>(cg) :
            options.gmres       ? static_cast<SolverBase<VectorType> &>(gmres) :
            options.flexible_cg ? static_cast<SolverBase<VectorType> &>(fcg) :
                                  cg;
          // (alpha, beta) per CG step; deal.II's eigenvalue slot drops the sign
          std::vector<std::pair<double, double>> cg_coefficients;
          if (options.cg_eigenvalues)
            cg.connect_coefficients_slot([&](const double alpha, const double beta)
                                         { cg_coefficients.emplace_back(alpha, beta); });
          // alpha is the same on all ranks; fails the step if it can be halved
          struct IndefiniteTangent
          {};
          const auto stop_if_indefinite = [&](auto &cg_solver)
          {
            if (!options.cg_eigenvalues)
              cg_solver.connect_coefficients_slot(
                [step = 0u, can_halve](const double alpha, const double) mutable
                {
                  if (alpha < 0. && can_halve)
                    throw IndefiniteTangent();
                  AssertThrow(alpha >= 0.,
                              ExcMessage("CG step " + std::to_string(step) +
                                         ": alpha < 0, the preconditioned tangent is not "
                                         "positive definite (no predictor, too large a load "
                                         "step?); --cg-eigenvalues runs on"));
                  ++step;
                });
          };
          stop_if_indefinite(cg);
          if (cg_monitor > 0)
            solver.connect(
              [&](const unsigned int i, const double r, const VectorType &)
              {
                if (i % cg_monitor == 0)
                  pcout << std::endl
                        << "      CG " << std::setw(6) << i << "  |r| = " << std::scientific
                        << std::setprecision(3) << r << "  |r|/|r_0| = " << r / residual_norm
                        << std::defaultfloat;
                return SolverControl::success;
              });
          du = 0.;
          // a solve that reaches --cg-max or finds alpha < 0 fails the step
          bool       indefinite = false;
          const auto attempt    = [&](const auto &solve_call)
          {
            try
              {
                solve_call();
              }
            catch (const IndefiniteTangent &)
              {
                failed = indefinite = true;
              }
            catch (const SolverControl::NoConvergence &)
              {
                if (!can_halve)
                  throw;
                failed = true;
              }
          };
          Timer timer;
          // the fine tangent as CG applies it, timed
          struct TimedTangent
          {
            const FineLevel                                     &tangent;
            const Portable::SurfaceTensionOperator<dim, Number> *surface;
            const VectorType                                    &free_mask;
            VectorType                                          &surface_src, &surface_dst;

            void
            vmult(VectorType &dst, const VectorType &src) const
            {
              {
                const SolverTimings::Scope timing("CG: tangent, fine level");
                tangent.vmult(dst, src);
              }
              if (surface != nullptr)
                {
                  // on the free DoFs only, as the residual
                  const SolverTimings::Scope timing("CG: tangent, surface tension");
                  surface_src = src;
                  surface_src.scale(free_mask);
                  surface_dst = 0.;
                  surface->vmult_add(surface_dst, surface_src);
                  surface_dst.scale(free_mask);
                  dst += surface_dst;
                }
            }
          };
          const TimedTangent timed_tangent{fine_level,
                                           (surface && options.surface_tangent) ? surface.get() :
                                                                                  nullptr,
                                           free_mask,
                                           surface_src,
                                           surface_dst};
          bool               rebuild_amg = false;
          if (pmg)
            {
              rebuild_amg =
                options.amg_adaptive > 0. ? amg_rebuild_next : (it % options.amg_every == 0);
              {
                const SolverTimings::Scope timing("update");
                if constexpr (mixed)
                  {
                    if constexpr (shared_data)
                      {
                        const SolverTimings::Scope timing(
                          "update: fine level in float, state + shared data");
                        convert_vector(u_pmg, u);
                        pmg_fine->linearize_shared(u_pmg, op);
                      }
                    else
                      {
                        const SolverTimings::Scope timing(
                          "update: fine level in float, state + linearize");
                        convert_vector(u_pmg, u);
                        pmg_fine->linearize(u_pmg);
                      }
                    pmg->update(u_pmg, rebuild_amg);
                  }
                else
                  pmg->update(u, rebuild_amg);
              }
              if (options.coarse_matrix_check && rebuild_amg)
                pcout << "  AMG matrix against the level 0 operator: relative difference "
                      << pmg->coarse_matrix_difference() << std::endl;
              if (n_cg_total == 0)
                SolverTimings::memory("after the first update of the preconditioner");
              if (rebuild_amg)
                {
                  amg_reference_rate = 0.;
                  amg_rebuild_next   = false;
                  ++n_amg_rebuilds;
                }
              pmg->n_coarse_iterations = 0;
              // the V-cycle in PMGNumber, the outer solver in Number
              struct MixedPreconditioner
              {
                const PMG &pmg;
                PMGVector &src, &dst;

                void
                vmult(VectorType &out, const VectorType &in) const
                {
                  {
                    const SolverTimings::Scope timing("CG: preconditioner: conversion");
                    convert_vector(src, in);
                  }
                  pmg.vmult(dst, src);
                  const SolverTimings::Scope timing("CG: preconditioner: conversion");
                  convert_vector(out, dst);
                }
              };
              const auto solve = [&](const auto &preconditioner)
              {
                if (options.symmetry_check)
                  {
                    VectorType x, y, ax, ay;
                    for (auto *v : {&x, &y, &ax, &ay})
                      op.initialize_dof_vector(*v);
                    std::mt19937 generator(1 + Utilities::MPI::this_mpi_process(comm));
                    std::uniform_real_distribution<double> distribution(-1., 1.);
                    LinearAlgebra::ReadWriteVector<Number> rw(locally_owned_dofs);
                    for (auto *v : {&x, &y})
                      {
                        for (const auto i : locally_owned_dofs)
                          rw(i) = distribution(generator);
                        v->import_elements(rw, VectorOperation::insert);
                        v->scale(free_mask);
                      }
                    const auto asymmetry = [&](const auto &a)
                    {
                      a.vmult(ax, x);
                      a.vmult(ay, y);
                      return std::abs((y * ax) - (x * ay)) / (y.l2_norm() * ax.l2_norm());
                    };
                    const TimedTangent fine_only{
                      fine_level, nullptr, free_mask, surface_src, surface_dst};
                    pcout << " [asymmetry fine " << std::setprecision(3) << asymmetry(fine_only)
                          << ", fine + surface " << asymmetry(timed_tangent) << ", preconditioner "
                          << asymmetry(preconditioner) << "]" << std::setprecision(6);
                  }
                if (options.gmres)
                  gmres.solve(timed_tangent, du, residual, preconditioner);
                else if (options.flexible_cg)
                  fcg.solve(timed_tangent, du, residual, preconditioner);
                else
                  cg.solve(timed_tangent, du, residual, preconditioner);
              };
              // --tangent=float: the outer CG in float on the float fine level
              const auto solve_float = [&]()
              {
                AssertThrow(!options.gmres, ExcMessage("--tangent=float: no --outer=gmres"));
                AssertThrow(timed_tangent.surface == nullptr,
                            ExcMessage("--tangent=float: no surface tension tangent"));
                struct TimedFloatTangent
                {
                  const PMGFineLevel &tangent;

                  void
                  vmult(PMGVector &dst, const PMGVector &src) const
                  {
                    const SolverTimings::Scope timing("CG: tangent, fine level");
                    tangent.vmult(dst, src);
                  }
                };
                {
                  const SolverTimings::Scope timing("CG: float tangent: conversion");
                  convert_vector(src_pmg, residual);
                }
                dst_pmg = 0.;
                SolverCG<PMGVector>         cg_float(control);
                SolverFlexibleCG<PMGVector> fcg_float(control);
                stop_if_indefinite(cg_float);
                if (options.flexible_cg)
                  fcg_float.solve(TimedFloatTangent{*pmg_fine}, dst_pmg, src_pmg, *pmg);
                else
                  cg_float.solve(TimedFloatTangent{*pmg_fine}, dst_pmg, src_pmg, *pmg);
                const SolverTimings::Scope timing("CG: float tangent: conversion");
                convert_vector(du, dst_pmg);
              };
              const SolverTimings::Scope timing("CG");
              if constexpr (mixed)
                {
                  if (options.float_tangent)
                    attempt(solve_float);
                  else
                    attempt([&]() { solve(MixedPreconditioner{*pmg, src_pmg, dst_pmg}); });
                }
              else
                attempt([&]() { solve(*pmg); });
            }
          else
            {
              const SolverTimings::Scope timing("CG");
              attempt([&]() { cg.solve(timed_tangent, du, residual, identity); });
            }
          Kokkos::fence();
          time_cg += timer.wall_time();
          if (failed)
            {
              if (indefinite)
                pcout << "  CG: alpha < 0" << std::endl;
              else
                pcout << "  CG: no convergence in " << options.cg_max << " iterations" << std::endl;
              n_cg_total += control.last_step();
              break;
            }

          pcout << "  CG " << control.last_step();
          if (cg_coefficients.size() > 1)
            {
              // Lanczos matrix as in SolverCG::compute_eigs_and_cond
              const unsigned int        n = cg_coefficients.size();
              TridiagonalMatrix<double> T(n, true);
              double                    beta_alpha = 0.;
              unsigned int              negative   = 0;
              for (unsigned int i = 0; i < n; ++i)
                {
                  const auto [alpha, beta] = cg_coefficients[i];
                  negative += (alpha < 0.);
                  T(i, i)    = 1. / alpha + beta_alpha;
                  beta_alpha = beta / alpha;
                  if (i + 1 < n)
                    T(i, i + 1) = std::sqrt(beta) / alpha;
                }
              T.compute_eigenvalues();
              pcout << " [eigenvalues " << std::setprecision(3) << T.eigenvalue(0) << " ... "
                    << T.eigenvalue(n - 1) << ", alpha < 0: " << negative << "]"
                    << std::setprecision(6);
            }
          if (pmg && options.amg_adaptive > 0.)
            {
              const double digits =
                std::log10(control.initial_value() / std::max(control.last_value(), 1e-300));
              const double rate = control.last_step() / std::max(digits, 1e-3);
              if (digits >= 3.)
                {
                  if (amg_reference_rate == 0.)
                    amg_reference_rate = rate;
                  else if (rate > options.amg_adaptive * amg_reference_rate)
                    amg_rebuild_next = true;
                }
              pcout << " [" << std::setprecision(3) << rate << " per digit"
                    << (rebuild_amg ? ", AMG rebuilt" : "") << "]" << std::setprecision(6);
            }
          if (pmg)
            {
              pcout << " (coarse CG " << pmg->n_coarse_iterations << ")";
              if (options.smoother_eigenvalues)
                {
                  pcout << " (smoother lambda_max";
                  for (unsigned int l = pmg->smoother_max_eigenvalue.size(); l-- > 1;)
                    pcout << " " << std::setprecision(8) << pmg->smoother_max_eigenvalue[l];
                  pcout << ")" << std::setprecision(6);
                }
              n_coarse_total += pmg->n_coarse_iterations;
            }
          pcout << std::endl;
          if (n_cg_total == 0)
            SolverTimings::memory("after the first linear solve");
          n_cg_total += control.last_step();
          ++n_newton_total;
          previous_norm = residual_norm;

          // u + s du with s = 1, 1/2, ... until J > 0 everywhere and, with
          // damping (as ExaDG's Newton solver), |R(s)| < (1 - s / 4) |R|
          u += du;
          double step_length = 1.;
          residual_norm      = compute_residual(load);
          const auto rejected = [&]() {
            return !std::isfinite(residual_norm) ||
                   (options.damping &&
                    !(residual_norm < (1. - 0.25 * step_length) * previous_norm));
          };
          for (unsigned int cut = 0; rejected(); ++cut)
            {
              AssertThrow(cut < max_step_cuts || can_halve,
                          ExcMessage("no admissible Newton step after " +
                                     std::to_string(max_step_cuts) + " step cuts"));
              if (cut == max_step_cuts)
                {
                  failed = true;
                  break;
                }
              const bool finite = std::isfinite(residual_norm);
              step_length *= 0.5;
              u.add(-step_length, du);
              residual_norm = compute_residual(load);
              ++n_step_cuts;
              pcout << "        " << (finite ? "|R| not reduced" : "J <= 0") << ": step length "
                    << step_length << std::endl;
            }
        }
      AssertThrow(converged || can_halve, ExcMessage("Newton did not converge"));
      if (!converged)
        {
          // back to the last converged state (u_previous), twice the substeps
          u            = u_previous;
          path_applied = path_applied_before;
          load_applied = load - load_increment;
          substep *= 2;
          n_substeps *= 2;
          retry = true;
          ++n_time_step_halvings;
          pcout << "  step failed: " << n_substeps << " substeps" << std::endl;
          --step;
          continue;
        }
      retry = false;
      if (surface)
        update_surface_tension();
      if (++substep < n_substeps)
        {
          --step;
          continue;
        }
      n_substeps = 1;
      substep    = 0;
      if (options.macroscopic)
        print_macroscopic(load);
      if (output)
        writer.write(u_on_host(), step, has_path ? time : load);
    }
  if (!loads.empty())
    close_step();

  pcout << "max |u| = " << (periodic ? u_on_host().linfty_norm() : u.linfty_norm())
        << ", Newton iterations " << n_newton_total << ", CG iterations " << n_cg_total;
  if (pmg)
    pcout << ", coarse CG iterations " << n_coarse_total;
  if (pmg && options.coarse_solver != CoarseSolver::cg)
    pcout << ", coarse AMG assembly " << pmg->coarse_assemble_time() << " s, setup "
          << pmg->coarse_setup_time() << " s";
  pcout << ", step cuts " << n_step_cuts;
  pcout << ", time step halvings " << n_time_step_halvings;
  pcout << std::endl
        << "time: residual " << time_residual << " s, CG " << time_cg << " s ("
        << (n_cg_total > 0 ? 1e3 * time_cg / n_cg_total : 0.) << " ms per CG iteration)"
        << std::endl;
  {
    // solve: the Newton iterations, i.e. the residuals and the linear solves
    // with the update of the preconditioner (the AMG setup included); other:
    // what the load steps do besides (macroscopic stress, output)
    const double time_total = total_timer.wall_time();
    const double time_solve = time_residual + time_cg;
    pcout << std::setprecision(4) << "time: total " << time_total << " s = setup " << time_setup
          << " s + solve " << time_solve << " s + other " << time_total - time_setup - time_solve
          << " s" << std::setprecision(6) << std::endl;
  }
  SolverTimings::print(pcout);

  // per load step; solve: residuals and linear solves with the update of the
  // preconditioner, other: the rest of the step (macroscopic stress, output)
  pcout << "load steps:" << std::endl
        << "  step " << (has_path ? "        t" : "   lambda")
        << "  Newton      CG  AMG built   solve [s]   other [s]" << std::endl;
  for (unsigned int i = 0; i < step_records.size(); ++i)
    {
      const StepRecord &r = step_records[i];
      pcout << std::setw(6) << i + 1 << std::setw(10) << std::setprecision(4) << r.load
            << std::setw(8) << r.n_newton << std::setw(8) << r.n_cg << std::setw(11) << r.n_amg
            << std::setw(12) << r.time_solve << std::setw(12) << r.time_total - r.time_solve
            << std::endl;
    }
  pcout << std::setprecision(6);
  if (pmg && options.coarse_solver != CoarseSolver::cg)
    {
      pcout << "AMG hierarchies built: " << n_amg_rebuilds << std::endl;
      // collective; only rank 0 writes
      if (options.amg_timers)
        pmg->print_coarse_timers(std::cout);
    }

  return 0;
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);

  Options             options;
  std::vector<char *> args;
  bool                outer_given = false;
  for (int i = 0; i < argc; ++i)
    {
      const std::string a = argv[i];
      if (a.rfind("--mesh=", 0) == 0)
        options.mesh_file = a.substr(7);
      else if (a.rfind("--stretch=", 0) == 0)
        {
          std::vector<double> d;
          std::stringstream   stream(a.substr(10));
          for (std::string item; std::getline(stream, item, ',');)
            d.push_back(std::stod(item));
          AssertThrow(d.size() == 1 || d.size() == 3,
                      ExcMessage("--stretch needs one or three values"));
          for (unsigned int i = 0; i < dim; ++i)
            options.stretch[i] = d[d.size() == 1 ? 0 : i];
        }
      else if (a == "--no-predictor")
        options.predictor = false;
      else if (a.rfind("--cg-monitor=", 0) == 0)
        options.cg_monitor = std::stoi(a.substr(13));
      else if (a.rfind("--material=", 0) == 0)
        options.material = a.substr(11);
      else if (a.rfind("--ogden=", 0) == 0)
        options.ogden_parameters = a.substr(8);
      else if (a.rfind("--youngs=", 0) == 0)
        options.youngs_modulus = std::stod(a.substr(9));
      else if (a.rfind("--newton-rel=", 0) == 0)
        options.newton_relative = std::stod(a.substr(13));
      else if (a.rfind("--newton-abs=", 0) == 0)
        options.newton_absolute = std::stod(a.substr(13));
      else if (a.rfind("--cg-abs=", 0) == 0)
        options.cg_absolute = std::stod(a.substr(9));
      else if (a.rfind("--cg-max=", 0) == 0)
        options.cg_max = std::stoi(a.substr(9));
      else if (a.rfind("--first-step=", 0) == 0)
        options.first_step = std::stod(a.substr(13));
      else if (a == "--extrapolate")
        options.extrapolate = true;
      else if (a == "--no-damping")
        options.damping = false;
      else if (a == "--macroscopic")
        options.macroscopic = true;
      else if (a == "--pmg")
        options.pmg = true;
      else if (a == "--outer=cg" || a == "--outer=fcg" || a == "--outer=gmres")
        {
          options.flexible_cg = (a == "--outer=fcg");
          options.gmres       = (a == "--outer=gmres");
          outer_given         = true;
        }
      else if (a.rfind("--gmres-basis=", 0) == 0)
        options.gmres_basis = std::stoi(a.substr(14));
      else if (a == "--tangent=float")
        options.float_tangent = true;
      else if (a == "--tangent=double")
        options.float_tangent = false;
      else if (a == "--coarse=cg")
        options.coarse_solver = CoarseSolver::cg;
      else if (a == "--coarse=amg-cg")
        options.coarse_solver = CoarseSolver::amg_cg;
      else if (a == "--coarse=amg")
        options.coarse_solver = CoarseSolver::amg_vcycle;
      else if (a.rfind("--amg-every=", 0) == 0)
        options.amg_every = std::stoi(a.substr(12));
      else if (a.rfind("--amg-adaptive=", 0) == 0)
        options.amg_adaptive = std::stod(a.substr(15));
      else if (a == "--amg-timers")
        options.amg_timers = true;
      else if (a == "--device-memory")
        options.device_memory = true;
      else if (a.rfind("--amg-assembly=", 0) == 0)
        options.amg_assembly = a.substr(15);
      else if (a.rfind("--stretch-field=", 0) == 0)
        {
          options.stretch_field = a.substr(16);
          AssertThrow(options.stretch_field == "device" || options.stretch_field == "host" ||
                        options.stretch_field == "check",
                      ExcMessage("--stretch-field: device, host or check"));
        }
      else if (a == "--amg-deterministic")
        options.amg_deterministic = true;
      else if (a.rfind("--amg-eig-iterations=", 0) == 0)
        options.amg_eig_iterations = std::stoi(a.substr(21));
      else if (a.rfind("--amg-param=", 0) == 0)
        options.amg_parameters.push_back(a.substr(12));
      else if (a == "--cg-eigenvalues")
        options.cg_eigenvalues = true;
      else if (a == "--symmetry-check")
        options.symmetry_check = true;
      else if (a == "--smoother-eigenvalues")
        options.smoother_eigenvalues = true;
      else if (a.rfind("--smoother-eig-iterations=", 0) == 0)
        options.smoother_eig_iterations = std::stoi(a.substr(26));
      else if (a.rfind("--smoothing-range=", 0) == 0)
        options.smoothing_range = std::stod(a.substr(18));
      else if (a.rfind("--coarse-tol=", 0) == 0)
        options.coarse_tolerance = std::stod(a.substr(13));
      else if (a.rfind("--smoothing-degree=", 0) == 0)
        options.smoothing_degree = std::stoi(a.substr(19));
      else if (a.rfind("--newton-max=", 0) == 0)
        options.newton_max = std::stoi(a.substr(13));
      else if (a.rfind("--surface-tension=", 0) == 0)
        {
          options.surface_tension = a.substr(18);
          AssertThrow(options.surface_tension == "none" || options.surface_tension == "constant" ||
                        options.surface_tension == "wiechert",
                      ExcMessage("--surface-tension: none, constant or wiechert"));
        }
      else if (a == "--surface-amg")
        options.surface_amg = true;
      else if (a == "--coarse-matrix-check")
        options.coarse_matrix_check = true;
      else if (a == "--surface-pmg")
        options.surface_pmg = 1;
      else if (a == "--surface-pmg=all")
        options.surface_pmg = 2;
      else if (a == "--surface-pmg-diagonal=0")
        options.surface_pmg_diagonal = false;
      else if (a.rfind("--surface-tension-tangent=", 0) == 0)
        {
          const std::string value = a.substr(26);
          AssertThrow(value == "consistent" || value == "dead",
                      ExcMessage("--surface-tension-tangent: consistent or dead"));
          options.surface_tangent = (value == "consistent");
        }
      else if (a.rfind("--surface-tension-value=", 0) == 0)
        options.surface_tension_value = std::stod(a.substr(24));
      else if (a.rfind("--surface-tension-id=", 0) == 0)
        options.surface_tension_id = std::stoi(a.substr(21));
      else if (a.rfind("--time-step=", 0) == 0)
        options.time_step = std::stod(a.substr(12));
      else if (a.rfind("--equilibration-time=", 0) == 0)
        options.equilibration_time = std::stod(a.substr(21));
      else if (a.rfind("--hold-steps=", 0) == 0)
        options.hold_steps = std::stoi(a.substr(13));
      else if (a.rfind("--time-step-halvings=", 0) == 0)
        options.time_step_halvings = std::stoi(a.substr(21));
      else if (a.rfind("--deformation-path=", 0) == 0)
        {
          // t:F;t:F;... with F one value, the diagonal or all of it
          std::stringstream waypoints(a.substr(19));
          for (std::string waypoint; std::getline(waypoints, waypoint, ';');)
            {
              const auto colon = waypoint.find(':');
              AssertThrow(colon != std::string::npos,
                          ExcMessage("--deformation-path: waypoints t:F separated by ';'"));
              std::vector<double> F;
              std::stringstream   stream(waypoint.substr(colon + 1));
              for (std::string item; std::getline(stream, item, ',');)
                F.push_back(std::stod(item));
              AssertThrow(F.size() == 1 || F.size() == dim || F.size() == dim * dim,
                          ExcMessage("--deformation-path: 1, 3 or 9 values of F per waypoint"));
              Tensor<2, dim> deformation;
              for (unsigned int d = 0; d < dim; ++d)
                for (unsigned int e = 0; e < dim; ++e)
                  if (F.size() == dim * dim)
                    deformation[d][e] = F[d * dim + e];
                  else if (d == e)
                    deformation[d][e] = F[F.size() == 1 ? 0 : d];
              for (unsigned int d = 0; d < dim; ++d)
                for (unsigned int e = 0; e < dim; ++e)
                  if (d != e && deformation[d][e] != 0.)
                    options.path_is_diagonal = false;
              for (unsigned int d = 0; d < dim; ++d)
                AssertThrow(F.size() == dim * dim || deformation[d][d] > 0.,
                            ExcMessage("--deformation-path: F_dd > 0"));
              AssertThrow(determinant(deformation) > 0.,
                          ExcMessage("--deformation-path: det F > 0"));
              const double t = std::stod(waypoint.substr(0, colon));
              AssertThrow(options.path_times.empty() || t > options.path_times.back(),
                          ExcMessage("--deformation-path: increasing times"));
              options.path_times.push_back(t);
              options.path_deformations.push_back(deformation);
            }
          AssertThrow(options.path_times.size() >= 2,
                      ExcMessage("--deformation-path: at least two waypoints"));
        }
      else if (a.rfind("--pressure-baseline=", 0) == 0)
        options.pressure_baseline = std::stod(a.substr(20));
      else if (a.rfind("--pressure-amplitude=", 0) == 0)
        options.pressure_amplitude = std::stod(a.substr(21));
      else if (a.rfind("--pressure-period=", 0) == 0)
        options.pressure_period = std::stod(a.substr(18));
      else if (a == "--periodic")
        options.periodic = true;
      else if (a.rfind("--gradient=", 0) == 0)
        {
          std::vector<double> H;
          std::stringstream   stream(a.substr(11));
          for (std::string item; std::getline(stream, item, ',');)
            H.push_back(std::stod(item));
          AssertThrow(H.size() == dim * dim, ExcMessage("--gradient needs nine values"));
          for (unsigned int i = 0; i < dim * dim; ++i)
            options.gradient[i / dim][i % dim] = H[i];
        }
      else if (a.rfind("--pinned-point=", 0) == 0)
        {
          std::vector<double> x;
          std::stringstream   stream(a.substr(15));
          for (std::string item; std::getline(stream, item, ',');)
            x.push_back(std::stod(item));
          AssertThrow(x.size() == dim, ExcMessage("--pinned-point needs three values"));
          options.pinned_point = Point<dim>(x[0], x[1], x[2]);
        }
      else
        args.push_back(argv[i]);
    }
  argc = args.size();
  argv = args.data();
  // one MueLu V-cycle on degree 1: a fixed preconditioner, plain CG suffices
  if (!outer_given)
    options.flexible_cg = options.coarse_solver != CoarseSolver::amg_vcycle;
  AssertThrow(options.surface_tension == "none" || options.time_step > 0.,
              ExcMessage("--surface-tension needs --time-step=dt > 0"));
  AssertThrow((options.pressure_baseline == 0. && options.pressure_amplitude == 0.) ||
                options.surface_tension != "none",
              ExcMessage("--pressure-* needs --surface-tension"));

  const int degree = (argc > 1) ? std::atoi(argv[1]) : 2;
  if (argc > 2)
    options.n_refinements = std::atoi(argv[2]);
  if (argc > 3)
    options.n_load_steps = std::atoi(argv[3]);
  if (argc > 4)
    options.g = std::atof(argv[4]);
  if (argc > 5)
    options.cg_tolerance = std::atof(argv[5]);
  if (argc > 6)
    options.output = std::atoi(argv[6]) != 0;

  const auto usage = [&]()
  {
    if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
      std::cerr << "usage: " << argv[0]
                << " [degree in [1, 4] (default 2)] [n_refinements (default 2)]"
                << " [n_load_steps (default 4)] [g (default 3e-3)]"
                << " [cg_tolerance (default 1e-10)] [output (default 1)]"
                << " [--mesh=file.msh] [--stretch=d or dx,dy,dz] [--no-predictor]"
                << " [--cg-monitor=N] [--material=svk|ogden]"
                << " [--ogden=mu1,alpha1,mu2,alpha2,kappa] [--pmg] [--outer=cg|fcg|gmres]"
                << " [--tangent=double|float]"
                << " [--coarse=cg|amg-cg|amg] [--amg-every=K] [--amg-adaptive=f] [--amg-timers]"
                << " [--device-memory] [--stretch-field=device|host|check]"
                << " [--amg-assembly=cells|host|check]"
                << " [--amg-deterministic] [--amg-eig-iterations=N] [--amg-param=name=value]"
                << " [--smoother-eigenvalues] [--smoother-eig-iterations=N] [--smoothing-range=r]"
                << " [--cg-eigenvalues] [--symmetry-check] [--gmres-basis=N]"
                << " [--coarse-tol=tol] [--smoothing-degree=k] [--youngs=E] [--newton-rel=tol]"
                << " [--newton-abs=tol] [--cg-abs=tol] [--first-step=f] [--extrapolate]"
                << " [--macroscopic] [--surface-tension=none|constant|wiechert]"
                << " [--surface-tension-value=gamma] [--surface-tension-id=id]"
                << " [--surface-tension-tangent=consistent|dead]"
                << " [--time-step=dt] [--equilibration-time=t] [--hold-steps=N]"
                << " [--time-step-halvings=N] [--cg-max=N] [--no-damping]"
                << " [--newton-max=N] [--pressure-baseline=p0] [--pressure-amplitude=p1]"
                << " [--pressure-period=T] [--deformation-path=t0:F0;t1:F1;...]"
                << " [--periodic] [--gradient=H11,H12,...,H33] [--pinned-point=x,y,z]" << std::endl;
    return 1;
  };

  const auto run_degree = [&](const auto &material, const std::string &description)
  {
    using Material = std::decay_t<decltype(material)>;
    switch (degree)
      {
        case 1:
          return run<1, Material>(options, material, description);
        case 2:
          return run<2, Material>(options, material, description);
        case 3:
          return run<3, Material>(options, material, description);
        case 4:
          return run<4, Material>(options, material, description);
        default:
          return usage();
      }
  };

  if (options.material == "svk")
    {
      const double E           = options.youngs_modulus;
      const double lame_lambda = E * nu / ((1. + nu) * (1. - 2. * nu)),
                   lame_mu     = E / (2. * (1. + nu));
      const Portable::SaintVenantKirchhoffMaterial<dim, Number> material{lame_lambda, lame_mu};
      const std::string                                         description =
        "SVK lambda=" + std::to_string(lame_lambda) + " mu=" + std::to_string(lame_mu);
      if (options.periodic)
        return run_degree(
          Portable::AffineGradientMaterial<dim, Number, std::decay_t<decltype(material)>>(
            material, Tensor<2, dim>()),
          description);
      return run_degree(material, description);
    }
  else if (options.material == "ogden")
    {
      OgdenStored<dim, Number> base{6.24, 16.714, 935., 4.456, 2.1e4};
      if (!options.ogden_parameters.empty())
        {
          std::vector<double> p;
          std::stringstream   stream(options.ogden_parameters);
          for (std::string item; std::getline(stream, item, ',');)
            p.push_back(std::stod(item));
          if (p.size() != 5)
            return usage();
          base = {p[0], p[1], p[2], p[3], p[4]};
        }
      const OgdenForLevel<dim, Number> material(base);
      std::ostringstream               description;
      description << "Ogden mu1=" << base.mu1 << " alpha1=" << base.alpha1 << " mu2=" << base.mu2
                  << " alpha2=" << base.alpha2 << " kappa=" << base.kappa << " storage level "
                  << ogden_level;
      if (options.periodic)
        return run_degree(PeriodicOgden<dim, Number>(
                            Portable::AffineGradientMaterial<dim, Number, OgdenStored<dim, Number>>(
                              base, Tensor<2, dim>())),
                          description.str());
      return run_degree(material, description.str());
    }
  else
    return usage();
}
