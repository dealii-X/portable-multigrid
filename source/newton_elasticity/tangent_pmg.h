#ifndef newton_elasticity_tangent_pmg_h
#define newton_elasticity_tangent_pmg_h

// Polynomial multigrid for the linearized operator of the Newton driver:
// levels of degree p, p / 2, ..., 1 on the same mesh, each an
// ElasticityTangentLevelOperator linearized at the interpolation of u,
// PolynomialTransfer between them, Chebyshev smoothing with the inverse
// diagonal, and on degree 1 CG with the inverse diagonal to a relative
// tolerance or MueLu AMG (tangent_muelu.h). The prescribed DoFs are
// homogeneous constraints of the transfers and the smoothers.
// Levels selects the element: HexTangentLevels here, TetTangentLevels
// (tangent_pmg_tet.h) with the degrees p, p - 1, ..., 1.

#include <deal.II/base/mg_level_object.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_control.h>

#include <functional>
#include <memory>
#include <type_traits>
#include <vector>

#include "multigrid/portable_polynomial_transfer.h"
#include "operators/portable_elasticity_tangent_level_operator.h"
#include "solver_timings.h"
#include "tangent_muelu.h"

DEAL_II_NAMESPACE_OPEN

// solver on degree 1: CG with the inverse diagonal, CG with a MueLu V-cycle,
// or one MueLu V-cycle
enum class CoarseSolver
{
  cg,
  amg_cg,
  amg_vcycle
};



// 1 / (1 / inverse + addition) where that is positive
template <typename Number>
struct AddToInverseDiagonal
{
  Number       *inverse;
  const Number *addition;

  KOKKOS_FUNCTION void
  operator()(const unsigned int i) const
  {
    const Number diagonal = Number(1.) / inverse[i] + addition[i];
    if (diagonal > Number(0.))
      inverse[i] = Number(1.) / diagonal;
  }
};



// The levels on hexahedra: FE_Q, degree p -> p / 2
template <int dim, typename Number, typename Material>
struct HexTangentLevels
{
  template <int fe_degree>
  using Operator = Portable::ElasticityTangentLevelOperator<dim, fe_degree, Number, Material>;

  template <int p_coarse, int p_fine>
  using Transfer = Portable::PolynomialTransfer<dim, p_coarse, p_fine, Number>;

  // the degree of a level operator, as a type
  template <int fe_degree>
  static std::integral_constant<int, fe_degree>
  degree_of(const Operator<fe_degree> &);

  static constexpr int
  coarse_degree(const int fe_degree)
  {
    return fe_degree / 2;
  }

  static std::unique_ptr<FESystem<dim>>
  make_fe(const unsigned int fe_degree)
  {
    return std::make_unique<FESystem<dim>>(FE_Q<dim>(fe_degree), dim);
  }

  // the AMG matrix on degree 1 from the element matrices of the operator on
  // the device (add_linearized_matrix())
  static constexpr bool cell_assembly = true;

  // of its assembly on the host
  static std::unique_ptr<Mapping<dim>>
  make_mapping()
  {
    return std::make_unique<MappingQ<dim>>(1);
  }

  static Quadrature<dim>
  make_quadrature()
  {
    return QGauss<dim>(2);
  }
};



// AMGMaterial: the material of the AMG assembly (tangent_muelu.h), double
// also with levels in float
template <int dim,
          typename Number,
          typename Material,
          typename Levels      = HexTangentLevels<dim, Number, Material>,
          typename AMGMaterial = Material>
class TangentPMG
{
public:
  using VectorType      = LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>;
  using LevelMatrixType = Portable::LaplaceOperatorBase<dim, VectorType>;
  using SmootherType    = PreconditionChebyshev<LevelMatrixType, VectorType>;

  // the constraints and the prescribed DoFs of a level, those on the locally
  // owned cells
  using LevelSetup =
    std::function<void(const DoFHandler<dim> &, AffineConstraints<Number> &, IndexSet &)>;

  // fine: a Levels::Operator
  template <typename FineOperator>
  TangentPMG(FineOperator                    &fine,
             const AffineConstraints<Number> &fine_constraints,
             const IndexSet                  &fine_prescribed,
             const Material                  &material,
             const AMGMaterial               &amg_material,
             const LevelSetup                &level_setup,
             const unsigned int               smoothing_degree,
             const double                     coarse_tolerance,
             const CoarseSolver               coarse_solver = CoarseSolver::cg);

  // experiment: dst += S src added to the operator of level l (0 the
  // coarsest), in its smoother, level residual and coarse CG (not the AMG),
  // e.g. the surface tension tangent; before update(). update() calls
  // linearize(u of the level) before the smoothers see it; add_diagonal
  // (may be empty) adds the diagonal of S to that of the level
  void
  set_level_addition(const unsigned int                                    l,
                     std::function<void(VectorType &, const VectorType &)> vmult_add,
                     std::function<void(const VectorType &)>               linearize,
                     std::function<void(VectorType &)>                     add_diagonal = {});

  // the surface tension tangent in the matrix of the AMG: gamma and dgamma/dS per face and H from
  // linearization, see TangentMueLu::SurfaceTerm
  void
  set_coarse_surface_term(
    const types::boundary_id                                                    boundary_id,
    std::function<void(std::vector<std::array<double, 2>> &, Tensor<2, dim> &)> linearization,
    const bool positive_part = false)
  {
#ifdef DEAL_II_TRILINOS_WITH_TPETRA_MUELU
    AssertThrow(coarse_amg, ExcMessage("The surface term in the AMG needs --coarse=amg(-cg)."));
    coarse_amg->surface_term = typename TangentMueLu<dim, Number, AMGMaterial>::SurfaceTerm{
      boundary_id,
      levels[0].matrix->get_dof_handler().get_fe().degree + 1,
      std::move(linearization),
      positive_part};
#else
    (void)boundary_id;
    (void)linearization;
    AssertThrow(false, ExcMessage("The surface term in the AMG needs MueLu."));
#endif
  }

  // device (default), host or check, after set_coarse_surface_term()
  void
  set_coarse_surface_assembly(const std::string &assembly)
  {
#ifdef DEAL_II_TRILINOS_WITH_TPETRA_MUELU
    using Assembly = typename TangentMueLu<dim, Number, AMGMaterial>::Assembly;
    AssertThrow(assembly == "device" || assembly == "host" || assembly == "check",
                ExcMessage("The assembly of the surface term must be device, host or check."));
    AssertThrow(coarse_amg && coarse_amg->surface_term, ExcMessage("No surface term in the AMG."));
    coarse_amg->surface_term->assembly = (assembly == "device") ? Assembly::cells :
                                         (assembly == "host")   ? Assembly::host :
                                                                  Assembly::check;
#else
    (void)assembly;
#endif
  }

  // |A v - K_0 v| / |K_0 v| on the free DoFs for a pseudo-random v: the
  // matrix of the AMG against the level 0 operator (with its addition)
  double
  coarse_matrix_difference() const
  {
#ifdef DEAL_II_TRILINOS_WITH_TPETRA_MUELU
    AssertThrow(coarse_amg, ExcMessage("No AMG."));
    VectorType v, y_matrix, y_level;
    v.reinit(solution[0], true);
    y_matrix.reinit(solution[0], true);
    y_level.reinit(solution[0], true);
    {
      const IndexSet                         owned = v.locally_owned_elements();
      LinearAlgebra::ReadWriteVector<Number> rw(owned);
      for (const auto i : owned)
        rw(i) = Number(std::sin(0.7 * double(i) + 0.3) + 0.5 * std::cos(1.3 * double(i)));
      v.import_elements(rw, VectorOperation::insert);
    }
    coarse_amg->mask_constrained(v);
    coarse_amg->matrix_vmult(y_matrix, v);
    levels[0].matrix->vmult(y_level, v);
    coarse_amg->mask_constrained(y_level);
    const double norm = y_level.l2_norm();
    y_matrix -= y_level;
    return y_matrix.l2_norm() / norm;
#else
    return 0.;
#endif
  }

  const DoFHandler<dim> &
  level_dof_handler(const unsigned int l) const
  {
    return levels[l].matrix->get_dof_handler();
  }
  const AffineConstraints<Number> &
  level_constraints(const unsigned int l) const
  {
    return *levels[l].constraints;
  }
  const IndexSet &
  level_prescribed(const unsigned int l) const
  {
    return levels[l].prescribed;
  }

  // for an AffineGradientMaterial, before update(): H of the coarser levels
  // and of the AMG; that of the fine level is set by the caller
  void
  set_macroscopic_gradient(const Tensor<2, dim> &H);

  // linearize the coarser levels at the interpolation of the fine u (the fine
  // level is linearized by the caller), set up diagonals and smoothers; the
  // AMG on the coarse level is rebuilt only if asked to
  void
  update(const VectorType &u_fine, const bool rebuild_coarse_amg = true);

  // MueLu's own timers of the AMG setup, for print_coarse_timers()
  void
  set_coarse_timers(const bool timers);

  // on all ranks of MPI_COMM_WORLD, written by rank 0
  static void
  print_coarse_timers(std::ostream &out);

  // MueLu's deterministic aggregation
  void
  set_coarse_deterministic(const bool deterministic);

  // assembly of the AMG matrix: "cells" (device), "host" or "check" (both)
  void
  set_coarse_assembly(const std::string &assembly);

  // power iterations of MueLu's eigenvalue estimates (0: its default)
  void
  set_coarse_eigenvalue_iterations(const unsigned int n);

  // further MueLu parameters (TangentMueLu::extra_parameters)
  void
  set_coarse_parameters(const std::vector<std::string> &parameters);

  // the Chebyshev smoothers: CG iterations of the eigenvalue estimate, and
  // the range [max / range, max] of the eigenvalues they damp
  unsigned int smoother_eigenvalue_iterations = 15;
  double       smoothing_range                = 15.;

  // estimate the eigenvalues of the smoothers in update() instead of in
  // their first application, and keep the largest one per level (0: no
  // smoother on that level)
  bool                report_smoother_eigenvalues = false;
  std::vector<double> smoother_max_eigenvalue;

  void
  vmult(VectorType &dst, const VectorType &src) const;

  unsigned int
  n_levels() const
  {
    return levels.size();
  }

  unsigned int
  degree(const unsigned int level) const
  {
    return levels[level].degree;
  }

  // CG iterations on the coarse level since the last reset
  mutable unsigned int n_coarse_iterations = 0;
  mutable unsigned int n_vcycles           = 0;

  // assembly and hierarchy setup of the AMG on the coarse level
  double
  coarse_assemble_time() const;
  double
  coarse_setup_time() const;

private:
  // a level operator plus vmult_add, the rest of the base operator
  class AddedOperator : public LevelMatrixType
  {
  public:
    AddedOperator(LevelMatrixType                                      &base,
                  std::function<void(VectorType &, const VectorType &)> vmult_add,
                  std::function<void(VectorType &)>                     add_diagonal)
      : base(base)
      , vmult_add(std::move(vmult_add))
      , add_diagonal(std::move(add_diagonal))
    {}

    void
    vmult(VectorType &dst, const VectorType &src) const override
    {
      base.vmult(dst, src);
      vmult_add(dst, src);
    }
    void
    vmult_dummy(VectorType       &dst,
                const VectorType &src,
                const bool        ghost_exchange_on,
                const bool        computation_on) const override
    {
      base.vmult_dummy(dst, src, ghost_exchange_on, computation_on);
    }
    void
    Tvmult(VectorType &dst, const VectorType &src) const override
    {
      vmult(dst, src);
    }
    void
    initialize_dof_vector(VectorType &vec) const override
    {
      base.initialize_dof_vector(vec);
    }
    void
    compute_diagonal() override
    {
      base.compute_diagonal();
      if (!add_diagonal)
        return;
      VectorType &inverse = base.get_matrix_diagonal_inverse()->get_vector();
      addition.reinit(inverse, true);
      addition = 0.;
      add_diagonal(addition);
      Kokkos::parallel_for("TangentPMG: added diagonal",
                           Kokkos::RangePolicy<MemorySpace::Default::kokkos_space::execution_space>(
                             0, inverse.locally_owned_size()),
                           AddToInverseDiagonal<Number>{inverse.get_values(),
                                                        addition.get_values()});
      Kokkos::fence();
    }
    std::shared_ptr<DiagonalMatrix<VectorType>>
    get_matrix_diagonal_inverse() const override
    {
      return base.get_matrix_diagonal_inverse();
    }
    types::global_dof_index
    m() const override
    {
      return base.m();
    }
    types::global_dof_index
    n() const override
    {
      return base.n();
    }
    typename LevelMatrixType::value_type
    el(const types::global_dof_index row, const types::global_dof_index col) const override
    {
      return base.el(row, col);
    }
    const DoFHandler<dim> &
    get_dof_handler() const override
    {
      return base.get_dof_handler();
    }
    const typename LevelMatrixType::ColoredGraph &
    get_colored_graph() const override
    {
      return base.get_colored_graph();
    }
    const std::shared_ptr<const Utilities::MPI::Partitioner> &
    get_vector_partitioner() const override
    {
      return base.get_vector_partitioner();
    }
    bool
    use_overlap_communication_computation() const override
    {
      return base.use_overlap_communication_computation();
    }
    types::global_dof_index
    get_periodic_master(const types::global_dof_index dof) const override
    {
      return base.get_periodic_master(dof);
    }

  private:
    LevelMatrixType                                      &base;
    std::function<void(VectorType &, const VectorType &)> vmult_add;
    std::function<void(VectorType &)>                     add_diagonal;
    VectorType                                            addition;
  };

  std::vector<std::unique_ptr<AddedOperator>> added;

  struct Level
  {
    unsigned int                     degree = 0;
    std::unique_ptr<FESystem<dim>>   fe;
    std::unique_ptr<DoFHandler<dim>> dof_handler;
    // behind pointers: the operators and transfers keep references
    std::unique_ptr<AffineConstraints<Number>> constraints;
    std::unique_ptr<AffineConstraints<Number>> transfer_constraints;
    IndexSet                                   prescribed;
    std::unique_ptr<LevelMatrixType>           owned_matrix;
    LevelMatrixType                           *matrix = nullptr;
    std::function<void(const VectorType &)>    linearize;
    std::function<void(const VectorType &)>    linearize_addition; // may be empty
    // empty without a macroscopic gradient in the material
    std::function<void(const Tensor<2, dim> &)> set_macroscopic_gradient;
#ifdef DEAL_II_TRILINOS_WITH_TPETRA_MUELU
    // adds the element matrices of the level to the matrix of the AMG
    std::function<void(const typename TangentMueLu<dim, Number, AMGMaterial>::CellAccess &)>
      assemble_cells;
#endif
    std::unique_ptr<Portable::MGTransferBase<dim, Number>> transfer; // to the next finer
    VectorType                                             state;
  };

  template <int fe_degree>
  void
  add_coarser_levels(const Triangulation<dim> &triangulation);

  void
  v_cycle(const unsigned int level) const;

  // level 0 is the coarsest
  std::vector<Level> levels;

  const Material     material;
  const AMGMaterial  amg_material;
  const LevelSetup   level_setup;
  const unsigned int smoothing_degree;
  const double       coarse_tolerance;
  const CoarseSolver coarse_solver;

  std::vector<SmootherType> smoothers;

#ifdef DEAL_II_TRILINOS_WITH_TPETRA_MUELU
  std::unique_ptr<TangentMueLu<dim, Number, AMGMaterial>> coarse_amg;
#endif

  mutable std::vector<VectorType> solution, defect, t;
};



template <int dim, typename Number, typename Material, typename Levels, typename AMGMaterial>
template <typename FineOperator>
TangentPMG<dim, Number, Material, Levels, AMGMaterial>::TangentPMG(
  FineOperator                    &fine,
  const AffineConstraints<Number> &fine_constraints,
  const IndexSet                  &fine_prescribed,
  const Material                  &material,
  const AMGMaterial               &amg_material,
  const LevelSetup                &level_setup,
  const unsigned int               smoothing_degree,
  const double                     coarse_tolerance,
  const CoarseSolver               coarse_solver)
  : material(material)
  , amg_material(amg_material)
  , level_setup(level_setup)
  , smoothing_degree(smoothing_degree)
  , coarse_tolerance(coarse_tolerance)
  , coarse_solver(coarse_solver)
{
  constexpr int fe_degree = decltype(Levels::degree_of(fine))::value;
  add_coarser_levels<fe_degree>(fine.get_dof_handler().get_triangulation());

  auto  timing = std::make_unique<SolverTimings::Scope>("setup: p-multigrid: transfers");
  Level fine_level;
  fine_level.degree      = fe_degree;
  fine_level.constraints = std::make_unique<AffineConstraints<Number>>();
  fine_level.constraints->copy_from(fine_constraints);
  fine_level.prescribed = fine_prescribed;
  fine_level.matrix     = &fine;
#ifdef DEAL_II_TRILINOS_WITH_TPETRA_MUELU
  if constexpr (Levels::cell_assembly)
    {
      auto *fine_ptr = &fine;
      fine_level.assemble_cells =
        [fine_ptr](const typename TangentMueLu<dim, Number, AMGMaterial>::CellAccess &access)
      { fine_ptr->get_operator().add_linearized_matrix(access); };
    }
#endif
  levels.push_back(std::move(fine_level));

  const unsigned int n = levels.size();
  for (unsigned int l = 0; l < n; ++l)
    {
      const DoFHandler<dim> &dof_handler          = levels[l].matrix->get_dof_handler();
      auto                  &transfer_constraints = levels[l].transfer_constraints;
      transfer_constraints                        = std::make_unique<AffineConstraints<Number>>(
        dof_handler.locally_owned_dofs(), DoFTools::extract_locally_relevant_dofs(dof_handler));
      transfer_constraints->merge(*levels[l].constraints);
      for (const auto i : levels[l].prescribed)
        if (!transfer_constraints->is_constrained(i))
          transfer_constraints->add_line(i);
      transfer_constraints->close();
    }

  // transfers between level l - 1 and l, created by add_coarser_levels() on
  // the coarser level; reinit here, with all operators in place
  for (unsigned int l = 1; l < n; ++l)
    levels[l - 1].transfer->reinit(*levels[l - 1].matrix,
                                   *levels[l].matrix,
                                   *levels[l - 1].transfer_constraints,
                                   *levels[l].transfer_constraints);

  smoothers.resize(n);
  solution.resize(n);
  defect.resize(n);
  t.resize(n);
  for (unsigned int l = 0; l < n; ++l)
    {
      levels[l].matrix->initialize_dof_vector(solution[l]);
      defect[l] = solution[l];
      t[l]      = solution[l];
      if (l + 1 < n)
        levels[l].matrix->initialize_dof_vector(levels[l].state);
    }

  timing.reset();
  if (coarse_solver != CoarseSolver::cg)
    {
#ifdef DEAL_II_TRILINOS_WITH_TPETRA_MUELU
      AssertThrow(levels[0].degree == 1,
                  ExcMessage("The AMG coarse solver needs a level of degree 1."));
      coarse_amg =
        std::make_unique<TangentMueLu<dim, Number, AMGMaterial>>(*levels[0].matrix,
                                                                 *levels[0].transfer_constraints,
                                                                 amg_material,
                                                                 *Levels::make_mapping(),
                                                                 Levels::make_quadrature());
      if (Levels::cell_assembly)
        {
          coarse_amg->cell_assembler   = levels[0].assemble_cells;
          coarse_amg->cell_partitioner = solution[0].get_partitioner();
          coarse_amg->assembly         = TangentMueLu<dim, Number, AMGMaterial>::Assembly::cells;
        }
#else
      AssertThrow(false, ExcMessage("The AMG coarse solver needs deal.II with Tpetra + MueLu."));
#endif
    }
}



template <int dim, typename Number, typename Material, typename Levels, typename AMGMaterial>
void
TangentPMG<dim, Number, Material, Levels, AMGMaterial>::set_coarse_timers(const bool timers)
{
#ifdef DEAL_II_TRILINOS_WITH_TPETRA_MUELU
  if (coarse_amg)
    coarse_amg->timers = timers;
#else
  (void)timers;
#endif
}



template <int dim, typename Number, typename Material, typename Levels, typename AMGMaterial>
void
TangentPMG<dim, Number, Material, Levels, AMGMaterial>::set_coarse_deterministic(
  const bool deterministic)
{
#ifdef DEAL_II_TRILINOS_WITH_TPETRA_MUELU
  if (coarse_amg)
    coarse_amg->deterministic = deterministic;
#else
  (void)deterministic;
#endif
}



template <int dim, typename Number, typename Material, typename Levels, typename AMGMaterial>
void
TangentPMG<dim, Number, Material, Levels, AMGMaterial>::set_coarse_assembly(
  const std::string &assembly)
{
#ifdef DEAL_II_TRILINOS_WITH_TPETRA_MUELU
  using Assembly = typename TangentMueLu<dim, Number, AMGMaterial>::Assembly;
  AssertThrow(assembly == "cells" || assembly == "host" || assembly == "check",
              ExcMessage("The AMG assembly must be cells, host or check."));
  AssertThrow(Levels::cell_assembly || assembly == "host",
              ExcMessage("These levels assemble the AMG matrix on the host only."));
  if (coarse_amg)
    coarse_amg->assembly = (assembly == "cells") ? Assembly::cells :
                           (assembly == "host")  ? Assembly::host :
                                                   Assembly::check;
#else
  (void)assembly;
#endif
}



template <int dim, typename Number, typename Material, typename Levels, typename AMGMaterial>
void
TangentPMG<dim, Number, Material, Levels, AMGMaterial>::set_coarse_eigenvalue_iterations(
  const unsigned int n)
{
#ifdef DEAL_II_TRILINOS_WITH_TPETRA_MUELU
  if (coarse_amg)
    coarse_amg->eigenvalue_iterations = n;
#else
  (void)n;
#endif
}



template <int dim, typename Number, typename Material, typename Levels, typename AMGMaterial>
void
TangentPMG<dim, Number, Material, Levels, AMGMaterial>::set_coarse_parameters(
  const std::vector<std::string> &parameters)
{
#ifdef DEAL_II_TRILINOS_WITH_TPETRA_MUELU
  if (coarse_amg)
    coarse_amg->extra_parameters = parameters;
#else
  (void)parameters;
#endif
}



template <int dim, typename Number, typename Material, typename Levels, typename AMGMaterial>
void
TangentPMG<dim, Number, Material, Levels, AMGMaterial>::print_coarse_timers(std::ostream &out)
{
#ifdef DEAL_II_TRILINOS_WITH_TPETRA_MUELU
  Teuchos::TimeMonitor::summarize(out);
#else
  (void)out;
#endif
}



template <int dim, typename Number, typename Material, typename Levels, typename AMGMaterial>
double
TangentPMG<dim, Number, Material, Levels, AMGMaterial>::coarse_assemble_time() const
{
#ifdef DEAL_II_TRILINOS_WITH_TPETRA_MUELU
  if (coarse_amg)
    return coarse_amg->t_assemble;
#endif
  return 0.;
}



template <int dim, typename Number, typename Material, typename Levels, typename AMGMaterial>
double
TangentPMG<dim, Number, Material, Levels, AMGMaterial>::coarse_setup_time() const
{
#ifdef DEAL_II_TRILINOS_WITH_TPETRA_MUELU
  if (coarse_amg)
    return coarse_amg->t_setup;
#endif
  return 0.;
}



template <int dim, typename Number, typename Material, typename Levels, typename AMGMaterial>
template <int fe_degree>
void
TangentPMG<dim, Number, Material, Levels, AMGMaterial>::add_coarser_levels(
  const Triangulation<dim> &triangulation)
{
  if constexpr (fe_degree > 1)
    {
      constexpr int coarse_degree = Levels::coarse_degree(fe_degree);
      add_coarser_levels<coarse_degree>(triangulation);

      using CoarseOperator = typename Levels::template Operator<coarse_degree>;

      const SolverTimings::Scope timing("setup: p-multigrid: coarser level operators");
      Level                      level;
      level.degree      = coarse_degree;
      level.fe          = Levels::make_fe(coarse_degree);
      level.dof_handler = std::make_unique<DoFHandler<dim>>(triangulation);
      level.dof_handler->distribute_dofs(*level.fe);
      level.constraints = std::make_unique<AffineConstraints<Number>>();
      level_setup(*level.dof_handler, *level.constraints, level.prescribed);

      auto            op     = std::make_unique<CoarseOperator>(*level.dof_handler,
                                                 *level.constraints,
                                                 material,
                                                 level.prescribed);
      CoarseOperator *op_ptr = op.get();
      level.linearize        = [op_ptr](const VectorType &u) { op_ptr->linearize(u); };
      if constexpr (Portable::HasMacroscopicGradient<Material>::value)
        level.set_macroscopic_gradient = [op_ptr](const Tensor<2, dim> &H)
        { op_ptr->set_macroscopic_gradient(H); };
#ifdef DEAL_II_TRILINOS_WITH_TPETRA_MUELU
      if constexpr (Levels::cell_assembly)
        level.assemble_cells =
          [op_ptr](const typename TangentMueLu<dim, Number, AMGMaterial>::CellAccess &access)
        { op_ptr->get_operator().add_linearized_matrix(access); };
#endif
      level.matrix       = op.get();
      level.owned_matrix = std::move(op);
      level.transfer =
        std::make_unique<typename Levels::template Transfer<coarse_degree, fe_degree>>();
      levels.push_back(std::move(level));
    }
}



template <int dim, typename Number, typename Material, typename Levels, typename AMGMaterial>
void
TangentPMG<dim, Number, Material, Levels, AMGMaterial>::set_macroscopic_gradient(
  const Tensor<2, dim> &H)
{
  for (Level &level : levels)
    if (level.set_macroscopic_gradient)
      level.set_macroscopic_gradient(H);
#ifdef DEAL_II_TRILINOS_WITH_TPETRA_MUELU
  if (coarse_amg)
    coarse_amg->set_macroscopic_gradient(H);
#endif
}



template <int dim, typename Number, typename Material, typename Levels, typename AMGMaterial>
void
TangentPMG<dim, Number, Material, Levels, AMGMaterial>::set_level_addition(
  const unsigned int                                    l,
  std::function<void(VectorType &, const VectorType &)> vmult_add,
  std::function<void(const VectorType &)>               linearize,
  std::function<void(VectorType &)>                     add_diagonal)
{
  added.push_back(std::make_unique<AddedOperator>(*levels[l].matrix,
                                                  std::move(vmult_add),
                                                  std::move(add_diagonal)));
  levels[l].matrix             = added.back().get();
  levels[l].linearize_addition = std::move(linearize);
}



template <int dim, typename Number, typename Material, typename Levels, typename AMGMaterial>
void
TangentPMG<dim, Number, Material, Levels, AMGMaterial>::update(const VectorType &u_fine,
                                                               const bool        rebuild_coarse_amg)
{
  const unsigned int n = levels.size();
  if (levels.back().linearize_addition)
    levels.back().linearize_addition(u_fine);
  for (unsigned int l = n - 1; l-- > 0;)
    {
      const SolverTimings::Scope timing("update: coarser levels, state + linearize");
      const VectorType          &u_above = (l + 1 == n - 1) ? u_fine : levels[l + 1].state;
      levels[l].transfer->interpolate(levels[l].state, u_above);
      levels[l].linearize(levels[l].state);
      if (levels[l].linearize_addition)
        levels[l].linearize_addition(levels[l].state);
    }

#ifdef DEAL_II_TRILINOS_WITH_TPETRA_MUELU
  if (coarse_amg && rebuild_coarse_amg)
    coarse_amg->rebuild(n > 1 ? levels[0].state : u_fine);
#endif

  for (unsigned int l = 0; l < n; ++l)
    {
      {
        const SolverTimings::Scope timing("update: diagonals");
        levels[l].matrix->compute_diagonal();
      }
      if (l == 0)
        continue;
      const SolverTimings::Scope            timing("update: smoother initialize");
      typename SmootherType::AdditionalData data;
      data.smoothing_range     = smoothing_range;
      data.degree              = smoothing_degree;
      data.eig_cg_n_iterations = smoother_eigenvalue_iterations;
      data.preconditioner      = levels[l].matrix->get_matrix_diagonal_inverse();
      // no constraints: the level operators are the identity with diagonal 1
      // on constrained and prescribed DoFs, and copying them costs O(n)
      smoothers[l].initialize(*levels[l].matrix, data);
      if (report_smoother_eigenvalues)
        {
          smoother_max_eigenvalue.resize(n, 0.);
          smoother_max_eigenvalue[l] =
            smoothers[l].estimate_eigenvalues(defect[l]).max_eigenvalue_estimate;
        }
    }
}



template <int dim, typename Number, typename Material, typename Levels, typename AMGMaterial>
void
TangentPMG<dim, Number, Material, Levels, AMGMaterial>::vmult(VectorType       &dst,
                                                              const VectorType &src) const
{
  const SolverTimings::Scope timing("CG: preconditioner");
  const unsigned int         top = levels.size() - 1;
  defect[top]                    = src;
  v_cycle(top);
  dst = solution[top];
  ++n_vcycles;
}



template <int dim, typename Number, typename Material, typename Levels, typename AMGMaterial>
void
TangentPMG<dim, Number, Material, Levels, AMGMaterial>::v_cycle(const unsigned int level) const
{
  if (level == 0)
    {
#ifdef DEAL_II_TRILINOS_WITH_TPETRA_MUELU
      if (coarse_solver == CoarseSolver::amg_vcycle)
        {
          const SolverTimings::Scope timing("CG: preconditioner: AMG V-cycle");
          coarse_amg->vmult(solution[0], defect[0]);
          return;
        }
#endif
      const SolverTimings::Scope timing("CG: preconditioner: coarse CG");
      SolverControl              control(100000, coarse_tolerance * defect[0].l2_norm());
      SolverCG<VectorType>       cg(control);
      solution[0] = 0.;
#ifdef DEAL_II_TRILINOS_WITH_TPETRA_MUELU
      if (coarse_solver == CoarseSolver::amg_cg)
        cg.solve(*levels[0].matrix, solution[0], defect[0], *coarse_amg);
      else
#endif
        cg.solve(*levels[0].matrix,
                 solution[0],
                 defect[0],
                 *levels[0].matrix->get_matrix_diagonal_inverse());
      n_coarse_iterations += control.last_step();
      return;
    }

  {
    const SolverTimings::Scope timing("CG: preconditioner: smoother");
    smoothers[level].vmult(solution[level], defect[level]);
  }
  {
    const SolverTimings::Scope timing("CG: preconditioner: level residual");
    levels[level].matrix->vmult(t[level], solution[level]);
    t[level].sadd(-1., 1., defect[level]);
  }
  {
    const SolverTimings::Scope timing("CG: preconditioner: transfer");
    defect[level - 1] = 0.;
    levels[level - 1].transfer->restrict_and_add(defect[level - 1], t[level]);
  }

  v_cycle(level - 1);

  {
    const SolverTimings::Scope timing("CG: preconditioner: transfer");
    levels[level - 1].transfer->prolongate_and_add(solution[level], solution[level - 1]);
  }
  {
    const SolverTimings::Scope timing("CG: preconditioner: smoother");
    smoothers[level].step(solution[level], defect[level]);
  }
}

DEAL_II_NAMESPACE_CLOSE

#endif
