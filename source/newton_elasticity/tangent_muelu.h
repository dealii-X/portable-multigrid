#ifndef newton_elasticity_tangent_muelu_h
#define newton_elasticity_tangent_muelu_h

// MueLu (Tpetra) AMG for the tangent on the degree 1 level of the polynomial
// multigrid: the tangent at u is assembled into a Tpetra matrix, on the device
// from the element matrices of the level operator or on the host, smoothed
// aggregation with Chebyshev smoothing and a direct coarse solve,
// near null space = rigid body modes of the reference configuration, with
// periodicity only the translations. Needs a deal.II with Trilinos
// Tpetra + MueLu. The matrix and MueLu are in AMGNumber (CMake:
// NEWTON_ELASTICITY_AMG_NUMBER, float needs Tpetra with float), the level
// vectors in Number (converted at the interface), Material the double material
// of the assembly, which is done in double.

#include <deal.II/base/config.h>

#ifdef DEAL_II_TRILINOS_WITH_TPETRA_MUELU

#  include <deal.II/base/quadrature_lib.h>
#  include <deal.II/base/timer.h>

#  include <deal.II/dofs/dof_handler.h>
#  include <deal.II/dofs/dof_tools.h>

#  include <deal.II/fe/fe_values.h>
#  include <deal.II/fe/mapping.h>

#  include <deal.II/lac/affine_constraints.h>
#  include <deal.II/lac/dynamic_sparsity_pattern.h>
#  include <deal.II/lac/full_matrix.h>
#  include <deal.II/lac/la_parallel_vector.h>
#  include <deal.II/lac/read_write_vector.h>
#  include <deal.II/lac/sparsity_tools.h>
#  include <deal.II/lac/trilinos_tpetra_precondition.h>
#  include <deal.II/lac/trilinos_tpetra_sparse_matrix.h>
#  include <deal.II/lac/trilinos_tpetra_vector.h>

#  include <MueLu_VerboseObject.hpp>
#  include <Teuchos_FancyOStream.hpp>
#  include <Teuchos_ParameterList.hpp>
#  include <Teuchos_TimeMonitor.hpp>
#  include <Teuchos_oblackholestream.hpp>

#  include <array>
#  include <cstdlib>
#  include <functional>
#  include <memory>
#  include <optional>
#  include <string>
#  include <utility>
#  include <vector>

#  include "base/portable_operator_info_base.h"
#  include "kernels/portable_surfactant.h"
#  include "solver_timings.h"

DEAL_II_NAMESPACE_OPEN

// Adds to the values of a CRS matrix on the device. rows(i) and columns(i):
// the row and column of the matrix for the DoF index i of MatrixFree (owned
// DoFs first, then ghosts); -1: left out (constrained DoF); -2: a row of
// another rank or a column this rank does not have. Entries of rows of other
// ranks are kept as (global row, global column, value) for the host to hand
// them to the matrix, which sends them in compress() (as in deal.II PR 20460).
template <typename RowPtrView, typename EntriesView, typename ValuesView>
struct DeviceCrsAccess
{
  using Space      = MemorySpace::Default::kokkos_space;
  using IndexView  = Kokkos::View<int *, Space>;
  using GlobalView = Kokkos::View<types::global_dof_index *, Space>;

  IndexView   rows, columns;
  RowPtrView  row_ptr;
  EntriesView entries;
  ValuesView  values;

  GlobalView                        global_index;
  GlobalView                        other_rows, other_columns;
  Kokkos::View<double *, Space>     other_values;
  Kokkos::View<unsigned int, Space> n_other;
  unsigned int                      other_capacity;

  KOKKOS_INLINE_FUNCTION void
  add(const unsigned int row_dof, const unsigned int column_dof, const double value) const
  {
    const int row    = rows(row_dof);
    const int column = columns(column_dof);
    if (row == -1 || column == -1)
      return;
    if (row == -2)
      {
        if (value == 0.)
          return;
        const unsigned int slot = Kokkos::atomic_fetch_add(&n_other(), 1u);
        if (slot < other_capacity)
          {
            other_rows(slot)    = global_index(row_dof);
            other_columns(slot) = global_index(column_dof);
            other_values(slot)  = value;
          }
        return;
      }
    if (column < 0)
      return;
    for (auto k = row_ptr(row); k < row_ptr(row + 1); ++k)
      if (static_cast<int>(entries(k)) == column)
        {
          Kokkos::atomic_add(&values(k), static_cast<typename ValuesView::value_type>(value));
          return;
        }
  }
};



// The surface tension tangent of one boundary face, added to the matrix:
// K_ij = int gamma (Grad phi_i, d2a/dF2 [Grad phi_j]) dS0
//        + dgamma/dS (int da/dF : Grad phi_i dS0) (int da/dF : Grad phi_j dS0),
// a = ||cof(F) N||, F = I + H + Grad u; positive_part: the first term as
// gamma int a w_i . w_j dS0, w_i = (I - n (x) n) F^-T Grad phi_i^T n.
// phi_i = e_c(i) times a scalar function, gradients those of the scalar
template <int dim, typename Access, typename Number>
struct SurfaceFaceAssembler
{
  using Space                            = MemorySpace::Default::kokkos_space;
  static constexpr unsigned int max_dofs = dim * (1u << dim);

  Access                                     access;
  Kokkos::View<const unsigned int **, Space> dofs;       // [face][i], as rows of Access
  Kokkos::View<const unsigned int *, Space>  components; // [i]
  Kokkos::View<const double ****, Space>     gradients;  // [face][q][i][d]
  Kokkos::View<const double ***, Space>      normals;    // [face][q][d]
  Kokkos::View<const double **, Space>       JxW;        // [face][q]
  Kokkos::View<const double *[2], Space>     tension;    // [face]: gamma, dgamma/dS
  const Number                              *u;          // owned DoFs, then ghosts
  Tensor<2, dim, double>                     H;
  bool                                       positive_part;

  KOKKOS_FUNCTION void
  operator()(const unsigned int face) const
  {
    const unsigned int n     = dofs.extent(1);
    const unsigned int n_q   = JxW.extent(1);
    const double       gamma = tension(face, 0), d_gamma = tension(face, 1);

    double matrix[max_dofs * max_dofs], d_area[max_dofs], w[max_dofs][dim];
    for (unsigned int i = 0; i < n * n; ++i)
      matrix[i] = 0.;
    for (unsigned int i = 0; i < n; ++i)
      d_area[i] = 0.;

    for (unsigned int q = 0; q < n_q; ++q)
      {
        Tensor<2, dim, double> grad = H;
        for (unsigned int i = 0; i < n; ++i)
          {
            const double value = u[dofs(face, i)];
            for (unsigned int d = 0; d < dim; ++d)
              grad[components(i)][d] += value * gradients(face, q, i, d);
          }
        Tensor<1, dim, double> N;
        for (unsigned int d = 0; d < dim; ++d)
          N[d] = normals(face, q, d);
        const double dS0 = JxW(face, q);

        const Tensor<2, dim, double> P = Portable::area_ratio_derivative(grad, N);
        for (unsigned int i = 0; i < n; ++i)
          for (unsigned int d = 0; d < dim; ++d)
            d_area[i] += P[components(i)][d] * gradients(face, q, i, d) * dS0;

        if (positive_part)
          {
            // cof(F) = det(F) F^-T
            Tensor<2, dim, double> F = grad;
            for (unsigned int d = 0; d < dim; ++d)
              F[d][d] += 1.;
            Tensor<2, dim, double> cof;
            if constexpr (dim == 2)
              {
                cof[0][0] = F[1][1];
                cof[0][1] = -F[1][0];
                cof[1][0] = -F[0][1];
                cof[1][1] = F[0][0];
              }
            else
              {
                for (unsigned int r = 0; r < 3; ++r)
                  for (unsigned int c = 0; c < 3; ++c)
                    cof[r][c] = F[(r + 1) % 3][(c + 1) % 3] * F[(r + 2) % 3][(c + 2) % 3] -
                                F[(r + 1) % 3][(c + 2) % 3] * F[(r + 2) % 3][(c + 1) % 3];
              }
            double det = 0., a = 0., normal[dim];
            for (unsigned int d = 0; d < dim; ++d)
              det += F[0][d] * cof[0][d];
            for (unsigned int d = 0; d < dim; ++d)
              {
                normal[d] = 0.;
                for (unsigned int e = 0; e < dim; ++e)
                  normal[d] += cof[d][e] * N[e];
                a += normal[d] * normal[d];
              }
            a = Kokkos::sqrt(a);
            for (unsigned int d = 0; d < dim; ++d)
              normal[d] /= a;
            for (unsigned int i = 0; i < n; ++i)
              {
                double along = 0.;
                for (unsigned int d = 0; d < dim; ++d)
                  {
                    w[i][d] = 0.;
                    for (unsigned int e = 0; e < dim; ++e)
                      w[i][d] += cof[d][e] * gradients(face, q, i, e);
                    w[i][d] *= normal[components(i)] / det;
                    along += w[i][d] * normal[d];
                  }
                for (unsigned int d = 0; d < dim; ++d)
                  w[i][d] -= along * normal[d];
              }
            const double factor = gamma * a * dS0;
            for (unsigned int i = 0; i < n; ++i)
              for (unsigned int j = 0; j < n; ++j)
                {
                  double product = 0.;
                  for (unsigned int d = 0; d < dim; ++d)
                    product += w[i][d] * w[j][d];
                  matrix[i * n + j] += factor * product;
                }
          }
        else
          {
            for (unsigned int j = 0; j < n; ++j)
              {
                Tensor<2, dim, double> grad_phi;
                for (unsigned int d = 0; d < dim; ++d)
                  grad_phi[components(j)][d] = gradients(face, q, j, d);
                const Tensor<2, dim, double> X =
                  Portable::area_ratio_second_derivative(grad, N, grad_phi);
                for (unsigned int i = 0; i < n; ++i)
                  for (unsigned int d = 0; d < dim; ++d)
                    matrix[i * n + j] +=
                      gamma * dS0 * gradients(face, q, i, d) * X[components(i)][d];
              }
          }
      }

    for (unsigned int i = 0; i < n; ++i)
      for (unsigned int j = 0; j < n; ++j)
        access.add(dofs(face, i),
                   dofs(face, j),
                   matrix[i * n + j] + d_gamma * d_area[i] * d_area[j]);
  }
};



// The rigid body modes of DoFTools::extract_rigid_body_modes() (translations
// e_k, rotations p x e_k) on the locally owned DoFs, in one pass over the
// mapped vertices if all DoFs sit on vertices, dim per vertex (degree 1);
// otherwise by DoFTools (dim (dim + 1) / 2 passes of VectorTools::interpolate)
template <int dim>
std::vector<std::vector<double>>
rigid_body_modes(const Mapping<dim> &mapping, const DoFHandler<dim> &dof_handler)
{
  const FiniteElement<dim> &fe         = dof_handler.get_fe();
  const unsigned int        n_vertices = fe.reference_cell().n_vertices();
  if (fe.n_dofs_per_vertex() != dim || fe.n_dofs_per_cell() != dim * n_vertices)
    return DoFTools::extract_rigid_body_modes(mapping, dof_handler);

  constexpr unsigned int           n_modes = dim * (dim + 1) / 2;
  const IndexSet                  &owned   = dof_handler.locally_owned_dofs();
  std::vector<std::vector<double>> modes(n_modes, std::vector<double>(owned.n_elements()));

  std::vector<types::global_dof_index> dof_indices(fe.n_dofs_per_cell());
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        cell->get_dof_indices(dof_indices);
        const auto vertices = mapping.get_vertices(cell);
        // vertex DoFs come first, dim per vertex
        for (unsigned int i = 0; i < dof_indices.size(); ++i)
          {
            if (!owned.is_element(dof_indices[i]))
              continue;
            const auto         row = owned.index_within_set(dof_indices[i]);
            const auto        &p   = vertices[i / dim];
            const unsigned int c   = fe.system_to_component_index(i).first;
            for (unsigned int k = 0; k < dim; ++k)
              modes[k][row] = (c == k) ? 1. : 0.;
            if constexpr (dim == 2)
              modes[2][row] = (c == 0) ? p[1] : -p[0]; // p x e_z
            else if constexpr (dim == 3)
              for (unsigned int k = 0; k < 3; ++k) // p x e_k
                modes[3 + k][row] = (c == (k + 1) % 3) ? p[(k + 2) % 3] :
                                    (c == (k + 2) % 3) ? -p[(k + 1) % 3] :
                                                         0.;
          }
      }
  return modes;
}



template <int dim, typename Number, typename Material>
class TangentMueLu
{
public:
  using VectorType = LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>;

private:
#  ifndef NEWTON_ELASTICITY_AMG_NUMBER
#    define NEWTON_ELASTICITY_AMG_NUMBER double
#  endif
  using AMGNumber       = NEWTON_ELASTICITY_AMG_NUMBER;
  using MemorySpaceType = MemorySpace::Default;
  using MatrixType      = LinearAlgebra::TpetraWrappers::SparseMatrix<AMGNumber, MemorySpaceType>;
  using CrsMatrixType =
    std::remove_reference_t<decltype(std::declval<MatrixType &>().trilinos_matrix())>;
  using LocalMatrixType = typename CrsMatrixType::local_matrix_device_type;

public:
  // the matrix as the element matrices of the level operator see it
  using CellAccess = DeviceCrsAccess<typename LocalMatrixType::row_map_type,
                                     typename LocalMatrixType::index_type,
                                     decltype(std::declval<CrsMatrixType &>().getLocalValuesDevice(
                                       Tpetra::Access::OverwriteAll))>;

  // cells: the element matrices of the level operator on the device (needs
  // cell_assembler), the entries of rows of other ranks through the host;
  // host: FEValues on the host; check: both, the largest difference printed
  enum class Assembly
  {
    cells,
    host,
    check
  };
  Assembly assembly = Assembly::host;

  // adds the element matrices of the level operator, linearized at the u of
  // rebuild(), and the partitioner of its vectors: set by the owner of the
  // operator, which knows its type
  std::function<void(const CellAccess &)>            cell_assembler;
  std::shared_ptr<const Utilities::MPI::Partitioner> cell_partitioner;

  // the surface tension tangent on the faces of a boundary id, added after
  // either assembly: on the device (cells; needs cell_partitioner, else on
  // the host), on the host (FEFaceValues) or both, the largest difference
  // printed (check). linearization(tension, H):
  // gamma and dgamma/dS of the locally owned faces, in the order of the cells
  // and their faces, and H
  struct SurfaceTerm
  {
    types::boundary_id                                                          boundary_id;
    unsigned int                                                                n_q_points_1d;
    std::function<void(std::vector<std::array<double, 2>> &, Tensor<2, dim> &)> linearization;
    // only the positive semi-definite part: gamma int a w_i . w_j dS0 with
    // w_i = (I - n (x) n) F^-T Grad phi_i^T n, and the dgamma/dS term (as the
    // AMG matrix of ExaDG's alveolar_tissue)
    bool     positive_part = false;
    Assembly assembly      = Assembly::cells;
  };
  std::optional<SurfaceTerm> surface_term;

  // level: the operator on degree 1, for its DoFHandler and periodicity
  // constraints: those of the level and the prescribed DoFs, all homogeneous
  // mapping, quadrature: of the assembly on the host
  TangentMueLu(const Portable::OperatorInfoBase<dim> &level,
               const AffineConstraints<Number>       &constraints,
               const Material                        &material,
               const Mapping<dim>                    &mapping,
               const Quadrature<dim>                 &quadrature);

  // let MueLu time the parts of its setup (Teuchos::TimeMonitor)
  bool timers = false;

  // MueLu's aggregation with a result that does not depend on the run
  bool deterministic = false;

  // power iterations of MueLu's eigenvalue estimates, for its Chebyshev
  // smoothers and the prolongator smoothing (0: MueLu's default, 10)
  unsigned int eigenvalue_iterations = 0;

  // further MueLu parameters, set after the others: "name=value" or
  // "sublist>name=value"; value: true, false, an integer, a number or a string
  std::vector<std::string> extra_parameters;

  // for an AffineGradientMaterial, before rebuild()
  void
  set_macroscopic_gradient(const Tensor<2, dim> &H)
  {
    material.H = H;
  }

  // assemble the tangent at u and set up the hierarchy
  void
  rebuild(const VectorType &u);

  // one V-cycle on the free DoFs, identity on the constrained ones (as the
  // matrix-free operator)
  void
  vmult(VectorType &dst, const VectorType &src) const;

  // the assembled matrix applied on the free DoFs (0 on the others), for
  // checks against the matrix-free level operator
  void
  matrix_vmult(VectorType &dst, const VectorType &src) const;

  void
  mask_constrained(VectorType &v) const
  {
    v.scale(free_mask);
  }

  double t_assemble = 0., t_setup = 0.;

  // public for nvcc: they have kernels. surface_u: with the surface term at
  // this u in the same pass (one hand-over of the rows of other ranks)
  void
  assemble_by_cells(const VectorType *surface_u = nullptr);

  void
  add_surface_term_on_device(const VectorType &u);

  void
  run_surface_kernel(const CellAccess &access, const VectorType &u);

private:
  using DeviceSpace  = MemorySpaceType::kokkos_space;
  using TpetraVector = LinearAlgebra::TpetraWrappers::Vector<AMGNumber, MemorySpaceType>;
  using AMGType = LinearAlgebra::TpetraWrappers::PreconditionAMGMueLu<AMGNumber, MemorySpaceType>;
  using MultiVector =
    LinearAlgebra::TpetraWrappers::TpetraTypes::MultiVectorType<AMGNumber, MemorySpaceType>;

  const Portable::OperatorInfoBase<dim> &level;

  const DoFHandler<dim>              &dof_handler;
  AffineConstraints<AMGNumber>        constraints;
  Material                            material;
  const std::unique_ptr<Mapping<dim>> mapping_ptr;
  const Mapping<dim>                 &mapping;
  const Quadrature<dim>               quadrature;
  const MPI_Comm                      comm;
  const IndexSet                      locally_owned_dofs;
  const IndexSet                      locally_relevant_dofs;

  // near null space on the locally owned DoFs: the rigid body modes, with
  // periodicity only the translations (a rotation is not periodic)
  std::vector<std::vector<double>> modes;

  // (slave, master) of the periodicity of the level, also where the master is
  // prescribed and constraints has no entries for the slave
  std::vector<std::pair<types::global_dof_index, types::global_dof_index>> periodic_pairs;
  bool has_periodicity = false; // on any rank

  MatrixType           matrix;
  AMGType              amg;
  mutable TpetraVector src_tpetra, dst_tpetra;

  // 1 on the free DoFs, 0 on the constrained ones
  VectorType         free_mask;
  mutable VectorType masked_src;

  // u in double with ghost values on the host, slaves set to their masters
  LinearAlgebra::distributed::Vector<double, MemorySpace::Host>
  host_state(const VectorType &u) const;

  void
  assemble_on_host(const VectorType &u);

  void
  add_surface_term_on_host(const VectorType &u);

  // the entries of rows of other ranks, kept by the kernels: to the matrix
  void
  send_other_rows();

  // the faces of the surface term and their data, once
  void
  setup_surface();

  Kokkos::View<unsigned int **, DeviceSpace> surface_dofs;
  Kokkos::View<unsigned int *, DeviceSpace>  surface_components;
  Kokkos::View<double ****, DeviceSpace>     surface_gradients;
  Kokkos::View<double ***, DeviceSpace>      surface_normals;
  Kokkos::View<double **, DeviceSpace>       surface_JxW;
  Kokkos::View<double *[2], DeviceSpace>     surface_tension;
  VectorType                                 surface_state;
  bool                                       surface_ready = false;

  // the index tables of CellAccess and the diagonal entries of the
  // constrained rows, once
  void
  setup_cells();

  typename CellAccess::IndexView           cell_rows, cell_columns;
  typename CellAccess::GlobalView          cell_global_index;
  typename CellAccess::GlobalView          other_rows, other_columns;
  Kokkos::View<double *, DeviceSpace>      other_values;
  Kokkos::View<unsigned int, DeviceSpace>  n_other;
  unsigned int                             other_capacity = 0;
  Kokkos::View<std::size_t *, DeviceSpace> constrained_diagonal;
  bool                                     cells_ready = false;
};



template <int dim, typename Number, typename Material>
TangentMueLu<dim, Number, Material>::TangentMueLu(const Portable::OperatorInfoBase<dim> &level,
                                                  const AffineConstraints<Number> &constraints,
                                                  const Material                  &material,
                                                  const Mapping<dim>              &mapping,
                                                  const Quadrature<dim>           &quadrature)
  : level(level)
  , dof_handler(level.get_dof_handler())
  , material(material)
  , mapping_ptr(mapping.clone())
  , mapping(*mapping_ptr)
  , quadrature(quadrature)
  , comm(dof_handler.get_mpi_communicator())
  , locally_owned_dofs(dof_handler.locally_owned_dofs())
  , locally_relevant_dofs(DoFTools::extract_locally_relevant_dofs(dof_handler))
{
  this->constraints.copy_from(constraints);
  auto timing = std::make_unique<SolverTimings::Scope>("setup: p-multigrid: AMG matrix pattern");
  DynamicSparsityPattern dsp(locally_relevant_dofs);
  DoFTools::make_sparsity_pattern(dof_handler, dsp, this->constraints, false);
  SparsityTools::distribute_sparsity_pattern(dsp, locally_owned_dofs, comm, locally_relevant_dofs);
  matrix.reinit(locally_owned_dofs, locally_owned_dofs, dsp, comm);

  src_tpetra.reinit(locally_owned_dofs, comm);
  dst_tpetra.reinit(locally_owned_dofs, comm);

  free_mask.reinit(locally_owned_dofs, comm);
  masked_src.reinit(locally_owned_dofs, comm);
  {
    LinearAlgebra::ReadWriteVector<Number> rw(locally_owned_dofs);
    for (const auto i : locally_owned_dofs)
      rw(i) = constraints.is_constrained(i) ? 0. : 1.;
    free_mask.import_elements(rw, VectorOperation::insert);
  }

  // not zeroed on constrained DoFs: with a single constrained component per
  // node (symmetry), an aggregate could get a zero null space column
  timing = nullptr;
  timing = std::make_unique<SolverTimings::Scope>("setup: p-multigrid: rigid body modes");
  modes  = rigid_body_modes(mapping, dof_handler);

  for (const auto i : locally_owned_dofs)
    if (const auto master = level.get_periodic_master(i); master != i)
      periodic_pairs.emplace_back(i, master);
  has_periodicity = Utilities::MPI::logical_or(!periodic_pairs.empty(), comm);
  if (has_periodicity)
    modes.resize(dim);
}



template <int dim, typename Number, typename Material>
LinearAlgebra::distributed::Vector<double, MemorySpace::Host>
TangentMueLu<dim, Number, Material>::host_state(const VectorType &u) const
{
  LinearAlgebra::ReadWriteVector<Number> rw(locally_owned_dofs);
  rw.import_elements(u, VectorOperation::insert);
  // in double, as the material, whatever the number type of the level
  LinearAlgebra::distributed::Vector<double, MemorySpace::Host> u_host(locally_owned_dofs,
                                                                       locally_relevant_dofs,
                                                                       comm);
  for (const auto i : locally_owned_dofs)
    u_host(i) = rw(i);
  // the level operator does not read the slaves
  u_host.update_ghost_values();
  if (has_periodicity)
    {
      std::vector<double> values;
      for (const auto &[slave, master] : periodic_pairs)
        values.push_back(u_host(master));
      u_host.zero_out_ghost_values();
      for (std::size_t i = 0; i < periodic_pairs.size(); ++i)
        u_host(periodic_pairs[i].first) = values[i];
      u_host.update_ghost_values();
    }
  return u_host;
}



template <int dim, typename Number, typename Material>
void
TangentMueLu<dim, Number, Material>::assemble_on_host(const VectorType &u)
{
  const auto u_host = host_state(u);

  // K_ij = (grad phi_i, dP(grad u; grad phi_j))
  const FiniteElement<dim> &fe = dof_handler.get_fe();
  FEValues<dim> fe_values(mapping, fe, quadrature, update_gradients | update_JxW_values);
  const FEValuesExtractors::Vector displacement(0);

  const unsigned int                   n = fe.n_dofs_per_cell();
  FullMatrix<AMGNumber>                cell_matrix(n, n);
  std::vector<types::global_dof_index> dof_indices(n);
  std::vector<Tensor<2, dim, double>>  grad_u(quadrature.size());
  std::vector<Tensor<2, dim, double>>  grad_phi(n);

  matrix = 0.;
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        fe_values.reinit(cell);
        fe_values[displacement].get_function_gradients(u_host, grad_u);
        cell_matrix = 0.;
        for (const unsigned int q : fe_values.quadrature_point_indices())
          {
            for (unsigned int i = 0; i < n; ++i)
              grad_phi[i] = fe_values[displacement].gradient(i, q);
            for (unsigned int j = 0; j < n; ++j)
              {
                const Tensor<2, dim, double> dP =
                  material.linearized_stress(grad_u[q], grad_phi[j]) * fe_values.JxW(q);
                for (unsigned int i = 0; i < n; ++i)
                  cell_matrix(i, j) += static_cast<AMGNumber>(scalar_product(grad_phi[i], dP));
              }
          }
        cell->get_dof_indices(dof_indices);
        constraints.distribute_local_to_global(cell_matrix, dof_indices, matrix);
      }
  matrix.compress(VectorOperation::add);
}



template <int dim, typename Number, typename Material>
void
TangentMueLu<dim, Number, Material>::add_surface_term_on_host(const VectorType &u)
{
  const auto u_host = host_state(u);

  std::vector<std::array<double, 2>> tension;
  Tensor<2, dim>                     H;
  surface_term->linearization(tension, H);

  // K_ij = int gamma (Grad phi_i, d2a/dF2 [Grad phi_j]) dS0
  //        + dgamma/dS (int da/dF : Grad phi_i dS0) (int da/dF : Grad phi_j dS0)
  // per face, a = ||cof(F) N||, F = I + H + Grad u
  const FiniteElement<dim>        &fe = dof_handler.get_fe();
  const Quadrature<dim - 1>        face_quadrature =
    fe.reference_cell().is_hyper_cube() ?
             Quadrature<dim - 1>(QGauss<dim - 1>(surface_term->n_q_points_1d)) :
             Quadrature<dim - 1>(QGaussSimplex<dim - 1>(surface_term->n_q_points_1d));
  FEFaceValues<dim>                fe_values(mapping,
                              fe,
                              face_quadrature,
                              update_gradients | update_JxW_values | update_normal_vectors);
  const FEValuesExtractors::Vector displacement(0);

  const unsigned int                   n = fe.n_dofs_per_cell();
  FullMatrix<AMGNumber>                face_matrix(n, n);
  std::vector<types::global_dof_index> dof_indices(n);
  std::vector<Tensor<2, dim, double>>  grad_u(face_quadrature.size());
  std::vector<Tensor<2, dim, double>>  grad_phi(n);
  std::vector<double>                  d_area(n);
  std::vector<Tensor<1, dim, double>>  w(n);

  unsigned int face = 0;
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      for (const unsigned int f : cell->face_indices())
        if (cell->face(f)->at_boundary() &&
            cell->face(f)->boundary_id() == surface_term->boundary_id)
          {
            AssertThrow(face < tension.size(), ExcInternalError());
            const double gamma = tension[face][0], d_gamma = tension[face][1];
            ++face;

            fe_values.reinit(cell, f);
            fe_values[displacement].get_function_gradients(u_host, grad_u);
            face_matrix = 0.;
            std::fill(d_area.begin(), d_area.end(), 0.);
            for (const unsigned int q : fe_values.quadrature_point_indices())
              {
                const Tensor<2, dim, double> grad = H + grad_u[q];
                const Tensor<1, dim, double> N    = fe_values.normal_vector(q);
                const double                 dS0  = fe_values.JxW(q);
                for (unsigned int i = 0; i < n; ++i)
                  grad_phi[i] = fe_values[displacement].gradient(i, q);
                const Tensor<2, dim, double> P = Portable::area_ratio_derivative(grad, N);
                for (unsigned int i = 0; i < n; ++i)
                  d_area[i] += scalar_product(P, grad_phi[i]) * dS0;
                if (surface_term->positive_part)
                  {
                    Tensor<2, dim, double> F = grad;
                    for (unsigned int d = 0; d < dim; ++d)
                      F[d][d] += 1.;
                    const Tensor<2, dim, double> F_inv_T = transpose(invert(F));
                    const Tensor<1, dim, double> n_star  = determinant(F) * (F_inv_T * N);
                    const double                 a       = n_star.norm();
                    const Tensor<1, dim, double> normal  = n_star / a;
                    for (unsigned int i = 0; i < n; ++i)
                      {
                        w[i] = F_inv_T * (transpose(grad_phi[i]) * normal);
                        w[i] -= (w[i] * normal) * normal;
                      }
                    for (unsigned int j = 0; j < n; ++j)
                      for (unsigned int i = 0; i < n; ++i)
                        face_matrix(i, j) +=
                          static_cast<AMGNumber>(gamma * a * dS0 * (w[i] * w[j]));
                    continue;
                  }
                for (unsigned int j = 0; j < n; ++j)
                  {
                    const Tensor<2, dim, double> X =
                      (gamma * dS0) * Portable::area_ratio_second_derivative(grad, N, grad_phi[j]);
                    for (unsigned int i = 0; i < n; ++i)
                      face_matrix(i, j) += static_cast<AMGNumber>(scalar_product(grad_phi[i], X));
                  }
              }
            if (d_gamma != 0.)
              for (unsigned int i = 0; i < n; ++i)
                for (unsigned int j = 0; j < n; ++j)
                  face_matrix(i, j) += static_cast<AMGNumber>(d_gamma * d_area[i] * d_area[j]);

            cell->get_dof_indices(dof_indices);
            constraints.distribute_local_to_global(face_matrix, dof_indices, matrix);
          }
  AssertThrow(face == tension.size(), ExcInternalError());
  matrix.compress(VectorOperation::add);
}



template <int dim, typename Number, typename Material>
void
TangentMueLu<dim, Number, Material>::setup_cells()
{
  AssertThrow(cell_assembler && cell_partitioner,
              ExcMessage("Assembly by cells needs the cell assembler and its partitioner."));

  const auto &crs     = matrix.trilinos_matrix();
  const auto  row_map = crs.getRowMap();
  const auto  col_map = crs.getColMap();

  // DoF indices of MatrixFree: those of the vectors of the level operator
  const auto        &partitioner = *cell_partitioner;
  const unsigned int n_owned     = partitioner.locally_owned_size();
  const unsigned int n_local     = n_owned + partitioner.n_ghost_indices();

  cell_rows            = typename CellAccess::IndexView("TangentMueLu cell rows", n_local);
  cell_columns         = typename CellAccess::IndexView("TangentMueLu cell columns", n_local);
  cell_global_index    = typename CellAccess::GlobalView("TangentMueLu cell global index", n_local);
  auto       rows_host = Kokkos::create_mirror_view(cell_rows);
  auto       columns_host = Kokkos::create_mirror_view(cell_columns);
  auto       global_host  = Kokkos::create_mirror_view(cell_global_index);
  const auto invalid =
    Teuchos::OrdinalTraits<typename CrsMatrixType::local_ordinal_type>::invalid();
  for (unsigned int i = 0; i < n_local; ++i)
    {
      const types::global_dof_index global = partitioner.local_to_global(i);
      global_host(i)                       = global;
      rows_host(i)                         = -1;
      columns_host(i)                      = -1;
      if (constraints.is_constrained(global))
        continue;
      rows_host(i)      = (i < n_owned) ? static_cast<int>(row_map->getLocalElement(global)) : -2;
      const auto column = col_map->getLocalElement(global);
      columns_host(i)   = (column != invalid) ? static_cast<int>(column) : -2;
    }
  Kokkos::deep_copy(cell_rows, rows_host);
  Kokkos::deep_copy(cell_columns, columns_host);
  Kokkos::deep_copy(cell_global_index, global_host);

  // an upper bound for the entries of rows of other ranks: per owned cell,
  // its free DoFs of other ranks times its free DoFs (masters for slaves)
  {
    std::vector<types::global_dof_index> dof_indices(dof_handler.get_fe().n_dofs_per_cell());
    std::size_t                          capacity = 0;
    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          cell->get_dof_indices(dof_indices);
          // the faces of the surface term add their entries once more
          unsigned int n_passes = 1;
          if (surface_term)
            for (const unsigned int f : cell->face_indices())
              if (cell->face(f)->at_boundary() &&
                  cell->face(f)->boundary_id() == surface_term->boundary_id)
                ++n_passes;
          unsigned int n_free = 0, n_free_other = 0;
          for (auto &index : dof_indices)
            index = level.get_periodic_master(index);
          for (const auto index : dof_indices)
            if (!constraints.is_constrained(index))
              {
                ++n_free;
                if (!locally_owned_dofs.is_element(index))
                  ++n_free_other;
              }
          capacity += static_cast<std::size_t>(n_passes) * n_free * n_free_other;
        }
    AssertThrow(capacity < numbers::invalid_unsigned_int, ExcNotImplemented());
    other_capacity = capacity;
    other_rows     = decltype(other_rows)("TangentMueLu other rows", capacity);
    other_columns  = decltype(other_columns)("TangentMueLu other columns", capacity);
    other_values   = Kokkos::View<double *, DeviceSpace>("TangentMueLu other values", capacity);
    n_other        = Kokkos::View<unsigned int, DeviceSpace>("TangentMueLu n_other");
  }

  // constrained rows: a unit diagonal, as in the level operator
  const auto               local   = crs.getLocalMatrixHost();
  const auto               row_ptr = local.graph.row_map;
  const auto               columns = local.graph.entries;
  std::vector<std::size_t> diagonal;
  for (unsigned int r = 0; r < static_cast<unsigned int>(local.numRows()); ++r)
    {
      const auto global = row_map->getGlobalElement(r);
      if (!constraints.is_constrained(global))
        continue;
      for (auto k = row_ptr(r); k < row_ptr(r + 1); ++k)
        if (col_map->getGlobalElement(columns(k)) == global)
          diagonal.push_back(k);
    }
  Kokkos::View<std::size_t *, Kokkos::HostSpace> diagonal_host("constrained diagonal host",
                                                               diagonal.size());
  for (std::size_t i = 0; i < diagonal.size(); ++i)
    diagonal_host(i) = diagonal[i];
  constrained_diagonal = Kokkos::create_mirror_view_and_copy(DeviceSpace(), diagonal_host);
  cells_ready          = true;
}



template <int dim, typename Number, typename Material>
void
TangentMueLu<dim, Number, Material>::assemble_by_cells(const VectorType *surface_u)
{
  if (!cells_ready)
    setup_cells();
  if (surface_u != nullptr && !surface_ready)
    setup_surface();

  auto &crs = matrix.trilinos_matrix();
  Kokkos::deep_copy(n_other, 0u);
  {
    const auto local  = crs.getLocalMatrixDevice();
    auto       values = crs.getLocalValuesDevice(Tpetra::Access::OverwriteAll);
    Kokkos::deep_copy(values, 0.);

    const CellAccess access{cell_rows,
                            cell_columns,
                            local.graph.row_map,
                            local.graph.entries,
                            values,
                            cell_global_index,
                            other_rows,
                            other_columns,
                            other_values,
                            n_other,
                            other_capacity};
    cell_assembler(access);
    if (surface_u != nullptr)
      {
        Kokkos::fence();
        const SolverTimings::Scope timing("update: AMG assembly (surface)");
        run_surface_kernel(access, *surface_u);
      }

    const auto diagonal = constrained_diagonal;
    Kokkos::parallel_for(
      "TangentMueLu constrained diagonal",
      Kokkos::RangePolicy<DeviceSpace::execution_space>(0, diagonal.extent(0)),
      KOKKOS_LAMBDA(const std::size_t i) { values(diagonal(i)) = 1.; });
    Kokkos::fence();
  }

  send_other_rows();
}



// to the matrix on the host, which sends them in compress()
template <int dim, typename Number, typename Material>
void
TangentMueLu<dim, Number, Material>::send_other_rows()
{
  if (Utilities::MPI::n_mpi_processes(comm) > 1)
    {
      const unsigned int n = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), n_other)();
      AssertThrow(n <= other_capacity, ExcInternalError());
      const auto range = Kokkos::make_pair(0u, n);
      const auto rows  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                            Kokkos::subview(other_rows, range));
      const auto columns =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                            Kokkos::subview(other_columns, range));
      const auto values = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                              Kokkos::subview(other_values, range));
      for (unsigned int k = 0; k < n; ++k)
        {
          const types::global_dof_index column = columns(k);
          const AMGNumber               value  = values(k);
          matrix.add(rows(k), 1, &column, &value, false);
        }
      matrix.compress(VectorOperation::add);
    }
}



template <int dim, typename Number, typename Material>
void
TangentMueLu<dim, Number, Material>::setup_surface()
{
  const FiniteElement<dim> &fe = dof_handler.get_fe();
  const unsigned int        n  = fe.n_dofs_per_cell();
  AssertThrow(fe.is_primitive() && n <= dim * (1u << dim), ExcNotImplemented());

  // as on the host
  const Quadrature<dim - 1> face_quadrature =
    fe.reference_cell().is_hyper_cube() ?
      Quadrature<dim - 1>(QGauss<dim - 1>(surface_term->n_q_points_1d)) :
      Quadrature<dim - 1>(QGaussSimplex<dim - 1>(surface_term->n_q_points_1d));
  const unsigned int n_q = face_quadrature.size();
  FEFaceValues<dim>  fe_values(mapping,
                              fe,
                              face_quadrature,
                              update_gradients | update_JxW_values | update_normal_vectors);

  std::vector<std::pair<typename DoFHandler<dim>::active_cell_iterator, unsigned int>> faces;
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      for (const unsigned int f : cell->face_indices())
        if (cell->face(f)->at_boundary() &&
            cell->face(f)->boundary_id() == surface_term->boundary_id)
          faces.emplace_back(cell, f);

  const unsigned int n_faces = faces.size();
  surface_dofs               = decltype(surface_dofs)("TangentMueLu surface dofs", n_faces, n);
  surface_components         = decltype(surface_components)("TangentMueLu surface components", n);
  surface_gradients =
    decltype(surface_gradients)("TangentMueLu surface gradients", n_faces, n_q, n, dim);
  surface_normals = decltype(surface_normals)("TangentMueLu surface normals", n_faces, n_q, dim);
  surface_JxW     = decltype(surface_JxW)("TangentMueLu surface JxW", n_faces, n_q);
  surface_tension = decltype(surface_tension)("TangentMueLu surface tension", n_faces);
  const auto dofs = Kokkos::create_mirror_view(surface_dofs);
  const auto components = Kokkos::create_mirror_view(surface_components);
  const auto gradients  = Kokkos::create_mirror_view(surface_gradients);
  const auto normals    = Kokkos::create_mirror_view(surface_normals);
  const auto JxW        = Kokkos::create_mirror_view(surface_JxW);

  for (unsigned int i = 0; i < n; ++i)
    components(i) = fe.system_to_component_index(i).first;

  std::vector<types::global_dof_index> dof_indices(n);
  for (unsigned int face = 0; face < n_faces; ++face)
    {
      const auto &[cell, f] = faces[face];
      fe_values.reinit(cell, f);
      cell->get_dof_indices(dof_indices);
      for (unsigned int i = 0; i < n; ++i)
        dofs(face, i) =
          cell_partitioner->global_to_local(level.get_periodic_master(dof_indices[i]));
      for (unsigned int q = 0; q < n_q; ++q)
        {
          JxW(face, q) = fe_values.JxW(q);
          for (unsigned int d = 0; d < dim; ++d)
            normals(face, q, d) = fe_values.normal_vector(q)[d];
          for (unsigned int i = 0; i < n; ++i)
            for (unsigned int d = 0; d < dim; ++d)
              gradients(face, q, i, d) = fe_values.shape_grad_component(i, q, components(i))[d];
        }
    }
  Kokkos::deep_copy(surface_dofs, dofs);
  Kokkos::deep_copy(surface_components, components);
  Kokkos::deep_copy(surface_gradients, gradients);
  Kokkos::deep_copy(surface_normals, normals);
  Kokkos::deep_copy(surface_JxW, JxW);

  surface_state.reinit(cell_partitioner);
  surface_ready = true;
}



template <int dim, typename Number, typename Material>
void
TangentMueLu<dim, Number, Material>::run_surface_kernel(const CellAccess &access,
                                                        const VectorType &u)
{
  Tensor<2, dim> H;
  {
    const SolverTimings::Scope         timing("update: AMG assembly (surface): tension");
    std::vector<std::array<double, 2>> tension;
    surface_term->linearization(tension, H);
    AssertThrow(tension.size() == surface_tension.extent(0), ExcInternalError());
    const auto mirror = Kokkos::create_mirror_view(surface_tension);
    for (unsigned int f = 0; f < tension.size(); ++f)
      {
        mirror(f, 0) = tension[f][0];
        mirror(f, 1) = tension[f][1];
      }
    Kokkos::deep_copy(surface_tension, mirror);
  }
  {
    // the slaves are read at their masters
    const SolverTimings::Scope timing("update: AMG assembly (surface): state");
    surface_state.copy_locally_owned_data_from(u);
    surface_state.update_ghost_values();
    Kokkos::fence();
  }
  const SolverTimings::Scope timing("update: AMG assembly (surface): kernel");
  Kokkos::parallel_for("TangentMueLu surface term",
                       Kokkos::RangePolicy<DeviceSpace::execution_space>(0,
                                                                         surface_tension.extent(0)),
                       SurfaceFaceAssembler<dim, CellAccess, Number>{access,
                                                                     surface_dofs,
                                                                     surface_components,
                                                                     surface_gradients,
                                                                     surface_normals,
                                                                     surface_JxW,
                                                                     surface_tension,
                                                                     surface_state.get_values(),
                                                                     H,
                                                                     surface_term->positive_part});
  Kokkos::fence();
}



// after another assembly: with its own hand-over of the rows of other ranks
template <int dim, typename Number, typename Material>
void
TangentMueLu<dim, Number, Material>::add_surface_term_on_device(const VectorType &u)
{
  if (!cells_ready)
    setup_cells();
  if (!surface_ready)
    setup_surface();

  auto &crs = matrix.trilinos_matrix();
  Kokkos::deep_copy(n_other, 0u);
  {
    const auto local  = crs.getLocalMatrixDevice();
    auto       values = crs.getLocalValuesDevice(Tpetra::Access::ReadWrite);
    run_surface_kernel(CellAccess{cell_rows,
                                  cell_columns,
                                  local.graph.row_map,
                                  local.graph.entries,
                                  values,
                                  cell_global_index,
                                  other_rows,
                                  other_columns,
                                  other_values,
                                  n_other,
                                  other_capacity},
                       u);
  }
  send_other_rows();
}



template <int dim, typename Number, typename Material>
void
TangentMueLu<dim, Number, Material>::rebuild(const VectorType &u)
{
  Timer timer;
  if (assembly != Assembly::cells)
    {
      const SolverTimings::Scope timing("update: AMG assembly (host)");
      assemble_on_host(u);
    }
  // the surface term in the pass of the cells
  const bool surface_with_cells =
    surface_term && assembly == Assembly::cells && surface_term->assembly == Assembly::cells;
  if (assembly != Assembly::host)
    {
      // check: keep the values of the host assembly
      std::vector<AMGNumber> host_values;
      if (assembly == Assembly::check)
        {
          const auto values = matrix.trilinos_matrix().getLocalValuesHost(Tpetra::Access::ReadOnly);
          host_values.assign(values.data(), values.data() + values.extent(0));
        }
      {
        const SolverTimings::Scope timing("update: AMG assembly (cells)");
        assemble_by_cells(surface_with_cells ? &u : nullptr);
      }
      if (assembly == Assembly::check)
        {
          // the constrained rows hold their diagonal only, scaled differently
          const auto  &crs            = matrix.trilinos_matrix();
          const auto   local          = crs.getLocalMatrixHost();
          const auto   values         = crs.getLocalValuesHost(Tpetra::Access::ReadOnly);
          const auto   row_map        = crs.getRowMap();
          double       max_difference = 0., max_value = 0.;
          unsigned int n_constrained_rows = 0;
          for (unsigned int r = 0; r < static_cast<unsigned int>(local.numRows()); ++r)
            {
              if (constraints.is_constrained(row_map->getGlobalElement(r)))
                {
                  ++n_constrained_rows;
                  continue;
                }
              for (auto k = local.graph.row_map(r); k < local.graph.row_map(r + 1); ++k)
                {
                  max_difference =
                    std::max(max_difference, std::abs(double(values(k)) - host_values[k]));
                  max_value = std::max(max_value, std::abs(double(host_values[k])));
                }
            }
          max_difference     = Utilities::MPI::max(max_difference, comm);
          max_value          = Utilities::MPI::max(max_value, comm);
          n_constrained_rows = Utilities::MPI::sum(n_constrained_rows, comm);
          if (Utilities::MPI::this_mpi_process(comm) == 0)
            std::cout << "  AMG matrix, cells against host assembly: largest entry " << max_value
                      << ", largest difference " << max_difference << " (" << n_constrained_rows
                      << " constrained rows left out)" << std::endl;
        }
    }
  if (surface_term && !surface_with_cells &&
      (surface_term->assembly == Assembly::host || !cell_assembler))
    {
      const SolverTimings::Scope timing("update: AMG assembly (surface, host)");
      add_surface_term_on_host(u);
    }
  else if (surface_term && !surface_with_cells)
    {
      // check, or the cells not on the device: after the cells
      const bool check       = surface_term->assembly == Assembly::check;
      const auto host_values = [this]()
      {
        const auto values = matrix.trilinos_matrix().getLocalValuesHost(Tpetra::Access::ReadOnly);
        return std::vector<AMGNumber>(values.data(), values.data() + values.extent(0));
      };
      std::vector<AMGNumber> before;
      if (check)
        before = host_values();
      {
        const SolverTimings::Scope timing("update: AMG assembly (surface)");
        add_surface_term_on_device(u);
      }
      if (check)
        {
          // host: added once more, then the values of the device back
          const std::vector<AMGNumber> device = host_values();
          add_surface_term_on_host(u);
          const std::vector<AMGNumber> both = host_values();

          const auto &crs            = matrix.trilinos_matrix();
          const auto  local          = crs.getLocalMatrixHost();
          const auto  row_map        = crs.getRowMap();
          double      max_difference = 0., max_value = 0.;
          for (unsigned int r = 0; r < static_cast<unsigned int>(local.numRows()); ++r)
            if (!constraints.is_constrained(row_map->getGlobalElement(r)))
              for (auto k = local.graph.row_map(r); k < local.graph.row_map(r + 1); ++k)
                {
                  const double on_host = double(both[k]) - double(device[k]);
                  max_difference =
                    std::max(max_difference,
                             std::abs((double(device[k]) - double(before[k])) - on_host));
                  max_value = std::max(max_value, std::abs(on_host));
                }
          max_difference = Utilities::MPI::max(max_difference, comm);
          max_value      = Utilities::MPI::max(max_value, comm);
          if (Utilities::MPI::this_mpi_process(comm) == 0)
            std::cout << "  AMG matrix, surface term on the device against the host: largest entry "
                      << max_value << ", largest difference " << max_difference << std::endl;

          const auto values =
            matrix.trilinos_matrix().getLocalValuesHost(Tpetra::Access::OverwriteAll);
          std::copy(device.begin(), device.end(), values.data());
        }
    }
  t_assemble += timer.wall_time();

  // initialize() keeps the old hierarchy until the new one is built: free it
  // first, two do not fit on the GPU at the largest sizes
  amg.clear();
  SolverTimings::memory("before the AMG setup");
  const SolverTimings::Scope timing("update: AMG setup");

  // 3. hierarchy: dim DoFs per node, rigid body modes as near null space
  timer.restart();
  Teuchos::ParameterList list;
  list.set("multigrid algorithm", "sa");
  list.set("problem: symmetric", true);
  list.set("smoother: type", "CHEBYSHEV");
  list.sublist("smoother: params").set("smoother: sweeps", 2);
  list.set("coarse: type", "KLU2");
  list.set("coarse: max size", 2000);
  list.set("cycle type", "V");
  // MueLu times its factories only if it would also print them
  list.set("verbosity", timers ? "medium" : "none");
  if (timers)
    MueLu::VerboseObject::SetMueLuOStream(
      Teuchos::fancyOStream(Teuchos::rcp(new Teuchos::oblackholestream())));
  list.set("number of equations", dim);
  // a singleton aggregate (left by phase 3 on some partitions) cannot carry
  // the rigid body modes: on a coordinate axis a zero null space column
  list.set("aggregation: phase3 avoid singletons", true);
  // phase 1 with Kokkos still makes one of a node without neighbors on its rank:
  // its rotations are zero rows of the coarse matrix, put 1 on their diagonal
  list.set("rap: fix zero diagonals", true);
  // native KokkosKernels spgemm: the default cuSPARSE one sizes its work
  // buffer by the products of A*P and fails at p=2 n=48 on 80 GB
  list.sublist("matrixmatrix: kernel params").set("cuda: algorithm", "SPGEMM_KK");
  if (deterministic)
    list.set("aggregation: deterministic", true);
  if (eigenvalue_iterations > 0)
    {
      const int n = eigenvalue_iterations;
      list.sublist("smoother: params").set("chebyshev: eigenvalue max iterations", n);
      list.set("sa: eigenvalue estimate num iterations", n);
    }
  for (const std::string &parameter : extra_parameters)
    {
      const auto equals = parameter.rfind('=');
      AssertThrow(equals != std::string::npos && equals + 1 < parameter.size(),
                  ExcMessage("MueLu parameter not of the form name=value: " + parameter));
      std::string             name   = parameter.substr(0, equals);
      const std::string       value  = parameter.substr(equals + 1);
      Teuchos::ParameterList *target = &list;
      const auto              split  = name.find('>');
      if (split != std::string::npos)
        {
          target = &list.sublist(name.substr(0, split));
          name   = name.substr(split + 1);
        }
      char      *end     = nullptr;
      const long integer = std::strtol(value.c_str(), &end, 10);
      if (value == "true" || value == "false")
        target->set(name, value == "true");
      else if (*end == '\0')
        target->set(name, static_cast<int>(integer));
      else
        {
          const double number = std::strtod(value.c_str(), &end);
          if (*end == '\0')
            target->set(name, number);
          else
            target->set(name, value);
        }
    }

  Teuchos::RCP<MultiVector> nullspace =
    Teuchos::rcp(new MultiVector(matrix.trilinos_rcp()->getDomainMap(), modes.size()));
  {
    auto view = nullspace->getLocalViewHost(Tpetra::Access::OverwriteAll);
    for (unsigned int m = 0; m < modes.size(); ++m)
      for (unsigned int row = 0; row < modes[m].size(); ++row)
        view(row, m) = modes[m][row];
  }
  list.sublist("user data").set("Nullspace", nullspace);

  amg.initialize(matrix, list);
  t_setup += timer.wall_time();
}



template <int dim, typename Number, typename Material>
void
TangentMueLu<dim, Number, Material>::vmult(VectorType &dst, const VectorType &src) const
{
  const unsigned int n = src.locally_owned_size();

  // an aggregate holds whole nodes, so without the mask the V-cycle would
  // return values on the constrained components of partly constrained nodes
  masked_src = src;
  masked_src.scale(free_mask);

  // the locally owned DoFs of both vector types are in the same order
  using ExecutionSpace = DeviceSpace::execution_space;
  {
    const Number *in = masked_src.get_values();
    auto out = src_tpetra.trilinos_vector().getLocalViewDevice(Tpetra::Access::OverwriteAll);
    Kokkos::parallel_for(
      "TangentMueLu: src", Kokkos::RangePolicy<ExecutionSpace>(0, n), KOKKOS_LAMBDA(const int i) {
        out(i, 0) = in[i];
      });
    Kokkos::fence();
  }

  {
    const SolverTimings::Scope timing("CG: preconditioner: AMG V-cycle: MueLu apply");
    amg.vmult(dst_tpetra, src_tpetra);
  }

  {
    auto    in  = dst_tpetra.trilinos_vector().getLocalViewDevice(Tpetra::Access::ReadOnly);
    Number *out = dst.get_values();
    Kokkos::parallel_for(
      "TangentMueLu: dst", Kokkos::RangePolicy<ExecutionSpace>(0, n), KOKKOS_LAMBDA(const int i) {
        out[i] = static_cast<Number>(in(i, 0));
      });
    Kokkos::fence();
  }

  // dst = mask * dst + (1 - mask) * src
  dst.scale(free_mask);
  dst += src;
  dst -= masked_src;
}



template <int dim, typename Number, typename Material>
void
TangentMueLu<dim, Number, Material>::matrix_vmult(VectorType &dst, const VectorType &src) const
{
  const unsigned int n = src.locally_owned_size();
  masked_src           = src;
  masked_src.scale(free_mask);

  using ExecutionSpace = DeviceSpace::execution_space;
  {
    const Number *in = masked_src.get_values();
    auto out = src_tpetra.trilinos_vector().getLocalViewDevice(Tpetra::Access::OverwriteAll);
    Kokkos::parallel_for(
      "TangentMueLu: matrix src",
      Kokkos::RangePolicy<ExecutionSpace>(0, n),
      KOKKOS_LAMBDA(const int i) { out(i, 0) = in[i]; });
    Kokkos::fence();
  }
  matrix.vmult(dst_tpetra, src_tpetra);
  {
    auto    in  = dst_tpetra.trilinos_vector().getLocalViewDevice(Tpetra::Access::ReadOnly);
    Number *out = dst.get_values();
    Kokkos::parallel_for(
      "TangentMueLu: matrix dst",
      Kokkos::RangePolicy<ExecutionSpace>(0, n),
      KOKKOS_LAMBDA(const int i) { out[i] = static_cast<Number>(in(i, 0)); });
    Kokkos::fence();
  }
  dst.scale(free_mask);
}

DEAL_II_NAMESPACE_CLOSE

#endif // DEAL_II_TRILINOS_WITH_TPETRA_MUELU

#endif
