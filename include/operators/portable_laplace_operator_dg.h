#ifndef portable_laplace_operator_dg_h
#define portable_laplace_operator_dg_h

#include <deal.II/base/mpi.h>
#include <deal.II/base/mpi_tags.h>
#include <deal.II/base/partitioner.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/distributed/tria_base.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/mapping.h>

#include <deal.II/grid/grid_tools.h>

#include <deal.II/base/polynomial.h>

#include <deal.II/lac/tensor_product_matrix.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <tuple>

#include "base/portable_laplace_operator_base.h"
#include "kernels/laplace_dg_cell_centric_kernel.h"
#include "kernels/laplace_dg_diagonal_kernel.h"
#include "kernels/laplace_dg_kokkos_kernels.h"
#include "kernels/laplace_dg_kokkos_kernels_abstracted.h"
#include "kernels/portable_local_laplace_operator.h"
#include "matrix_free/portable_shape_info.h"


DEAL_II_NAMESPACE_OPEN

namespace Portable
{

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  class LaplaceOperatorDG
    : public LaplaceOperatorBase<dim,
                                 LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>>
  {
  public:
    struct AdditionalData
    {
      // All cells are boxes with axis-parallel edges and the mapping is affine
      // on them: metrics from the cell extents, no FEValues.
      bool axis_aligned_cells = false;
    };

    LaplaceOperatorDG() = default;

    LaplaceOperatorDG(const Mapping<dim>              &mapping,
                      const DoFHandler<dim>           &dof_handler,
                      const AffineConstraints<Number> &constraints,
                      bool                             overlap_communication_computation,
                      const AdditionalData            &additional_data = AdditionalData());

    void
    reinit(const Mapping<dim>              &mapping,
           const DoFHandler<dim>           &dof_handler,
           const AffineConstraints<Number> &constraints,
           bool                             overlap_communication_computation,
           const AdditionalData            &additional_data = AdditionalData());

    // Same mesh and DoFs as other, of another precision: topology, partitioner
    // and index arrays are shared, the geometry is cast on the device.
    template <typename OtherNumber>
    void
    reinit(const LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, OtherNumber> &other);

    void
    vmult(
      LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>       &dst,
      const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &src) const override;
    // vmult() with all four kernels built from the tensor-product
    // primitives
    void
    vmult_abstracted(
      LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>       &dst,
      const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &src) const;


    void
    vmult_dummy(LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>       &dst,
                const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &src,
                const bool ghost_exchange_on,
                const bool computation_on) const override;


    void
    Tvmult(
      LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>       &dst,
      const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &src) const override;

    void
    initialize_dof_vector(
      LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &vec) const override;

    void
    compute_diagonal() override;

    std::shared_ptr<
      DiagonalMatrix<LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>>>
    get_matrix_diagonal_inverse() const override;

    types::global_dof_index
    m() const override;

    types::global_dof_index
    n() const override;

    Number
    el(const types::global_dof_index row, const types::global_dof_index col) const override;

    // dst[c] = src[c] on the owned constrained DoFs; public because nvcc
    // rejects a KOKKOS_LAMBDA inside a private member function
    void
    copy_constrained_values(
      const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &src,
      LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>       &dst) const;

    // axis-aligned cells: the cell and face metrics of compute_cell_info() and
    // compute_face_info() from the cell extents, on the device; public because
    // nvcc rejects a KOKKOS_LAMBDA inside a private member function
    void
    fill_axis_aligned_cell_data();

    void
    fill_axis_aligned_face_data();

    // Fill the face values and normal derivatives of the ghost cells at the
    // faces shared with owned cells, from the traces that their owners
    // computed. Returns without a fence: later kernels see the new data, the
    // host does not. Public because nvcc rejects a KOKKOS_LAMBDA inside a
    // private member function
    void
    exchange_face_traces() const;

    // The two halves of exchange_face_traces(): start() packs the traces of
    // the owned cells and posts the MPI messages, finish() waits for them and
    // unpacks the neighbors' traces. In between, the faces that need no data
    // of another rank can be computed, see set_overlap_in_vmult(). Public
    // because nvcc rejects a KOKKOS_LAMBDA inside a private member function
    void
    exchange_face_traces_start() const;

    void
    exchange_face_traces_finish(const bool unpack = true) const;

    // the second half of exchange_face_traces_start(): post the MPI messages
    // of the packed send buffer. Public because nvcc rejects a KOKKOS_LAMBDA
    // inside a private member function (in start())
    void
    post_face_trace_messages() const;

    // rhs_i = value * integral of phi_i over the owned cells, 0 on the
    // constrained DoFs; requires AdditionalData::axis_aligned_cells
    void
    compute_rhs(LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &rhs,
                const Number                                                      value) const;

    const std::shared_ptr<const Utilities::MPI::Partitioner> &
    get_vector_partitioner() const override;

    const DoFHandler<dim> &
    get_dof_handler() const override;

    const typename OperatorInfoBase<dim>::ColoredGraph &
    get_colored_graph() const override;

    bool
    use_overlap_communication_computation() const override;

    // Overlap the exchange of the face traces with the computation in vmult():
    // cells, start of the exchange, faces between owned cells and boundary
    // faces, end of the exchange, faces to the ghost cells. Independent of
    // overlap_communication_computation, which only selects the coloring that
    // the transfers need. Default false (blocking exchange).
    void
    set_overlap_in_vmult(const bool overlap);

    bool
    get_overlap_in_vmult() const;

    // Evaluate vmult() in a single cell-centric kernel (each cell computes
    // its cell and face integrals, reading the DoFs of its neighbors, see
    // BK3::DG::compute_cell_centric()) instead of the cell, face and
    // distribute kernels. n_cells_per_batch cells per team, 0 selects a
    // default. With neighbors on other MPI ranks, the traces of the faces to
    // them are computed from the DoFs (BK3::DG::compute_face_traces()) and
    // exchanged; with set_overlap_in_vmult(), the cells without such faces
    // are computed while the traces are in flight. Only for dim == 3.
    // Default false.
    void
    set_cell_centric(const bool         cell_centric,
                     const unsigned int n_cells_per_batch = 0,
                     const unsigned int threads_per_cell  = 0);

    bool
    get_cell_centric() const;

    // true with the cell-centric kernel (set_cell_centric()) and without
    // constrained DoFs
    bool
    supports_vmult_chebyshev_update() const override;

    // see LaplaceOperatorBase::vmult_chebyshev_update(); the update is done
    // in the store of the cell-centric kernel, see BK3::DG::ChebyshevUpdate
    void
    vmult_chebyshev_update(
      LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>       &x_old,
      const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &x,
      const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &rhs,
      const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> *diagonal_inverse,
      const Number                                                            factor1,
      const Number                                                            factor2,
      const bool use_old) const override;

    // Set up the element-wise block-Jacobi preconditioner by fast
    // diagonalization (see BK3::DG::BlockJacobiData), as in ExaDG's
    // LaplaceOperatorDG: the 1D mass and interior-penalty matrices of each
    // cell, the latter with the penalty and consistency terms of the cell's
    // faces with the exterior value zero (Dirichlet boundaries, boundary id
    // 0, with the mirror value -u: twice the penalty and the full
    // consistency term; other boundaries: no face terms, as in the
    // operator). Exact for the axis-aligned cells it requires
    // (AdditionalData::axis_aligned_cells). dim == 3 only.
    void
    setup_block_jacobi();

    bool
    supports_block_jacobi() const override;

    void
    apply_block_jacobi(
      LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>       &dst,
      const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &src) const override;

    // Test of the block inverse: z = P^{-1} r for a random r on a set of
    // cells without common faces (others zero), then the relative l2
    // difference of A z and r on these cells, where A z = A_K z_K; zero up to
    // rounding for an exact block inverse
    double
    check_block_jacobi() const;

    // Set up vmult_residual_and_restrict() for the restriction to the
    // continuous space of the same degree of op_coarse on the same mesh (as
    // Portable::ContinuousTransfer), with the cell-centric kernel (call
    // set_cell_centric() first). colored: the cells are split into colors
    // without common vertices and added without atomics, one launch per
    // color; otherwise one launch with atomics.
    void
    setup_residual_restriction(const OperatorInfoBase<dim>     &op_coarse,
                               const AffineConstraints<Number> &constraints_coarse,
                               const bool                       colored = true);

    bool
    supports_residual_restriction() const override;

    // coarse += R (rhs - A solution) in the cell-centric kernel, see
    // BK3::DG::ResidualRestriction
    void
    vmult_residual_and_restrict(
      LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>       &coarse,
      const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &rhs,
      const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &solution)
      const override;

    unsigned int
    n_restriction_colors() const;

    // number of distinct 1D eigenproblems of the block Jacobi
    unsigned int
    n_block_jacobi_problems() const;


  private:
    template <int, int, int, typename>
    friend class LaplaceOperatorDG;

    using TeamHandle =
      Kokkos::TeamPolicy<MemorySpace::Default::kokkos_space::execution_space>::member_type;
    using ViewValues =
      Kokkos::View<Number *,
                   MemorySpace::Default::kokkos_space::execution_space::scratch_memory_space,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    using ViewGradients =
      Kokkos::View<Number **,
                   MemorySpace::Default::kokkos_space::execution_space::scratch_memory_space,
                   Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

    static constexpr unsigned int n_local_dofs    = Utilities::pow(fe_degree + 1, dim);
    static constexpr unsigned int n_q_points      = Utilities::pow(n_q_points_1d, dim);
    static constexpr unsigned int n_q_points_face = Utilities::pow(n_q_points_1d, dim - 1);


    // Owned DoFs only, the neighbors' data come from exchange_face_traces();
    // null on a serial triangulation
    std::shared_ptr<const Utilities::MPI::Partitioner> partitioner;

    bool overlap_communication_computation = false;

    // owned cells, for the transfers; see setup_partitioner_and_colored_graph()
    typename OperatorInfoBase<dim>::ColoredGraph colored_graph;

    // MPI-local index, host, setup only
    std::vector<std::uint8_t> is_constrained_local;

    Kokkos::View<unsigned int *, MemorySpace::Default::kokkos_space> owned_constrained_dofs;

    ObserverPointer<const AffineConstraints<Number>> constraints;

    ObserverPointer<const Mapping<dim>> mapping;

    ObserverPointer<const DoFHandler<dim>> dof_handler;

    std::unique_ptr<QGauss<1>> quadrature_1d;

    bool axis_aligned_cells = false;

    internal::MatrixFreeFunctions::UnivariateShapeData<Number> shape_data;

    std::shared_ptr<
      DiagonalMatrix<LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>>>
      inverse_diagonal_entries;

    // cell data
    Kokkos::View<unsigned int **, MemorySpace::Default::kokkos_space> dof_indices;
    std::vector<std::pair<unsigned int, unsigned int>>                cell_local_info;
    std::vector<std::vector<unsigned int>>                            cell_level_index_map;
    std::array<unsigned int, n_local_dofs>                            lexicographic_numbering;
    // cell_local_info: locally owned cells first, then the ghost neighbors;
    // the latter have face data only
    unsigned int n_owned_cells = 0;
    Kokkos::View<Number *, MemorySpace::Default::kokkos_space>
      geometric_transformation_symmetric_cell;
    // axis-aligned cells: extents h_d of cell_local_info[c] at c * dim + d,
    // until the face data are filled
    std::vector<double> cell_extents;


    // face interpolation data
    Kokkos::View<Number ***, MemorySpace::Default::kokkos_space> face_values_at_quads;
    Kokkos::View<Number ***, MemorySpace::Default::kokkos_space> face_normal_derivatives_at_quads;
    Kokkos::View<Number ***, MemorySpace::Default::kokkos_space> interpolate_quad_to_boundary;

    // face data: 0 - inner faces, 1 - boundary faces. The inner faces
    // between two owned cells come first, the n_inner_faces - n_owned_inner_faces
    // faces to a ghost cell last (see compute_face_info()).
    std::array<std::vector<std::array<unsigned int, 5>>, 2> face_info_cpu;
    unsigned int                                            n_owned_inner_faces = 0;

    bool overlap_in_vmult = false;

    // see set_cell_centric()
    bool                  cell_centric                   = false;
    unsigned int          cell_centric_n_cells_per_batch = 0;
    unsigned int          cell_centric_threads_per_cell  = 0;
    BK3::DG::CellFaceView cell_faces;
    // the DoFs of each owned cell are contiguous and unconstrained
    bool cell_dofs_contiguous = false;

    // see setup_residual_restriction()
    Kokkos::View<unsigned int **, MemorySpace::Default::kokkos_space> restriction_coarse_dofs;
    Kokkos::View<unsigned int *, MemorySpace::Default::kokkos_space>  restriction_cell_list;
    std::vector<unsigned int>                                         restriction_color_offsets;
    bool                                                              restriction_colored = true;
    bool                                                              restriction_ready   = false;

    // see setup_block_jacobi()
    BK3::DG::BlockJacobiData<Number> block_jacobi_data;
    bool                             block_jacobi_ready = false;

    // cells of the cell-centric kernel: those without a face to a cell of
    // another rank first, the n_owned_cells - n_interior_cells others last
    Kokkos::View<unsigned int *, MemorySpace::Default::kokkos_space> cell_list;
    unsigned int                                                     n_interior_cells = 0;

    // fill cell_faces from face_info_cpu and receive_faces, and cell_list
    void
    setup_cell_faces();

    // the MPI requests between exchange_face_traces_start() and _finish()
    mutable std::vector<MPI_Request> trace_requests;
    Kokkos::Array<Kokkos::View<unsigned int *[5], MemorySpace::Default::kokkos_space>, 2> face_info;
    Kokkos::View<Number *[2], MemorySpace::Default::kokkos_space> jacobians_times_normal_inner_face;
    Kokkos::View<Number *, MemorySpace::Default::kokkos_space> jacobians_times_normal_boundary_face;
    Kokkos::View<Number *[2], MemorySpace::Default::kokkos_space> jxw_inner_face;
    Kokkos::View<Number *, MemorySpace::Default::kokkos_space>    jxw_boundary_face;
    Kokkos::View<Number *, MemorySpace::Default::kokkos_space>    penalty_parameters_inner_face;
    Kokkos::View<Number *, MemorySpace::Default::kokkos_space>    penalty_parameters_boundary_face;

    // Faces between an owned and a ghost cell, one block of traces each:
    // values, then normal derivatives, at the face quadrature points.
    // send_faces(i): owned cell and face number of block i of the send buffer,
    // receive_faces(i): ghost cell and face number of block i of the receive
    // buffer. The partitioner of all blocks has the neighbors and the order.
    static constexpr unsigned int                      n_trace_entries = 2 * n_q_points_face;
    std::shared_ptr<const Utilities::MPI::Partitioner> trace_partitioner;
    Kokkos::View<unsigned int *[2], MemorySpace::Default::kokkos_space> send_faces;
    Kokkos::View<unsigned int *[2], MemorySpace::Default::kokkos_space> receive_faces;
    Kokkos::View<Number *, MemorySpace::Default::kokkos_space>          trace_send_buffer;
    Kokkos::View<Number *, MemorySpace::Default::kokkos_space>          trace_receive_buffer;
#ifndef DEAL_II_MPI_WITH_DEVICE_SUPPORT
    decltype(Kokkos::create_mirror_view(trace_send_buffer))    trace_send_buffer_host;
    decltype(Kokkos::create_mirror_view(trace_receive_buffer)) trace_receive_buffer_host;
#endif

    template <bool abstracted_kernels>
    void
    vmult_impl(LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>       &dst,
               const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &src,
               const bool ghost_exchange_on = true,
               const bool computation_on    = true,
               // only with the cell-centric kernel
               const BK3::DG::ChebyshevUpdate<Number> &cheby = {}) const;


    void
    setup_partitioner_and_colored_graph();

    void
    setup_constrained_dofs();

    void
    setup_shape_data();

    // the face interpolation tables and the face work arrays of vmult
    void
    setup_face_data();

    void
    compute_cell_info();

    void
    compute_face_info();

    void
    setup_trace_exchange();

    // owned + ghost entries, what a DeviceVector over vec.get_values() spans
    static unsigned int
    mpi_local_size(const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &vec);

    // |J e_d| of an axis-aligned cell, d = 0..dim-1
    static Tensor<1, dim>
    reference_extents(const typename Triangulation<dim>::cell_iterator &cell);

    // cell_extents as a device view (cell, d)
    Kokkos::View<double **, MemorySpace::Default::kokkos_space>
    cell_extents_on_device() const;

    // The kernels number the quadrature points of a face lexicographically
    // in the cell's reference coordinates (lower tangential direction
    // fastest). deal.II's face quadrature does the same except on the
    // y-normal faces 2 and 3 of a hexahedron, whose face coordinates are
    // (z, x): remap those to the kernels' order.
    static unsigned int
    kernel_face_q(const unsigned int face_no, const unsigned int q)
    {
      if (dim == 3 && face_no / 2 == 1)
        return (q % n_q_points_1d) * n_q_points_1d + q / n_q_points_1d;
      return q;
    }

    Number
    get_penalty_factor(const double cell_extent_minus, const double cell_extent_plus) const
    {
      return fe_degree * (fe_degree + 1.) * 0.5 * (1. / cell_extent_minus + 1. / cell_extent_plus);
    }
  };

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::LaplaceOperatorDG(
    const Mapping<dim>              &mapping,
    const DoFHandler<dim>           &dof_handler,
    const AffineConstraints<Number> &constraints,
    bool                             overlap_communication_computation,
    const AdditionalData            &additional_data)
  {
    this->reinit(
      mapping, dof_handler, constraints, overlap_communication_computation, additional_data);
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::reinit(
    const Mapping<dim>              &mapping,
    const DoFHandler<dim>           &dof_handler,
    const AffineConstraints<Number> &constraints,
    bool                             overlap_communication_computation,
    const AdditionalData            &operator_data)
  {
    this->constraints                       = &constraints;
    this->mapping                           = &mapping;
    this->dof_handler                       = &dof_handler;
    this->overlap_communication_computation = overlap_communication_computation;
    this->axis_aligned_cells                = operator_data.axis_aligned_cells;

    this->quadrature_1d = std::make_unique<QGauss<1>>(n_q_points_1d);

#ifndef DEAL_II_MPI_WITH_DEVICE_SUPPORT
    // The transfers post MPI operations on device vectors between the colors.
    // Without device-aware MPI, only host "device" memory is accepted (as in
    // Portable::MatrixFree and LaplaceOperatorBK3).
    constexpr bool default_memory_is_host =
      std::is_same_v<MemorySpace::Default::kokkos_space, Kokkos::HostSpace>;
    AssertThrow(!overlap_communication_computation || default_memory_is_host,
                ExcMessage("Overlapping communication and computation requires device-aware MPI."));
#endif

    setup_partitioner_and_colored_graph();
    setup_constrained_dofs();

    setup_shape_data();

    compute_cell_info();

    compute_face_info();

    setup_trace_exchange();

    is_constrained_local.clear();
    is_constrained_local.shrink_to_fit();

    setup_face_data();
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  template <typename OtherNumber>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::reinit(
    const LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, OtherNumber> &other)
  {
    // the constraints only enter setup_constrained_dofs(), whose result is shared
    this->constraints                       = nullptr;
    this->mapping                           = other.mapping;
    this->dof_handler                       = other.dof_handler;
    this->overlap_communication_computation = other.overlap_communication_computation;
    this->axis_aligned_cells                = other.axis_aligned_cells;

    this->quadrature_1d = std::make_unique<QGauss<1>>(n_q_points_1d);

    partitioner            = other.partitioner;
    colored_graph          = other.colored_graph;
    owned_constrained_dofs = other.owned_constrained_dofs;
    dof_indices            = other.dof_indices;
    cell_local_info        = other.cell_local_info;
    cell_level_index_map   = other.cell_level_index_map;
    n_owned_cells          = other.n_owned_cells;
    face_info_cpu          = other.face_info_cpu;
    n_owned_inner_faces    = other.n_owned_inner_faces;
    overlap_in_vmult       = other.overlap_in_vmult;
    cell_centric           = other.cell_centric;
    cell_centric_n_cells_per_batch = other.cell_centric_n_cells_per_batch;
    cell_centric_threads_per_cell  = other.cell_centric_threads_per_cell;
    cell_faces             = other.cell_faces;
    cell_list              = other.cell_list;
    n_interior_cells       = other.n_interior_cells;
    cell_dofs_contiguous   = other.cell_dofs_contiguous;
    face_info              = other.face_info;
    trace_partitioner      = other.trace_partitioner;
    send_faces             = other.send_faces;
    receive_faces          = other.receive_faces;
    inverse_diagonal_entries.reset();

    setup_shape_data();

    // deep_copy converts the value type element by element
    const auto cast = [](auto &dst, const auto &src)
    {
      dst = std::remove_reference_t<decltype(dst)>(Kokkos::view_alloc(src.label(),
                                                                      Kokkos::WithoutInitializing),
                                                   src.extent(0));
      Kokkos::deep_copy(dst, src);
    };
    cast(geometric_transformation_symmetric_cell, other.geometric_transformation_symmetric_cell);
    cast(jacobians_times_normal_inner_face, other.jacobians_times_normal_inner_face);
    cast(jacobians_times_normal_boundary_face, other.jacobians_times_normal_boundary_face);
    cast(jxw_inner_face, other.jxw_inner_face);
    cast(jxw_boundary_face, other.jxw_boundary_face);
    cast(penalty_parameters_inner_face, other.penalty_parameters_inner_face);
    cast(penalty_parameters_boundary_face, other.penalty_parameters_boundary_face);

    setup_face_data();
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::setup_shape_data()
  {
    dealii::internal::MatrixFreeFunctions::ShapeInfo<Number> shape_info(*quadrature_1d,
                                                                        dof_handler->get_fe());

    shape_data.reinit(shape_info.get_shape_data());

    AssertDimension(shape_info.lexicographic_numbering.size(), n_local_dofs);

    for (unsigned int i = 0; i < n_local_dofs; ++i)
      {
        this->lexicographic_numbering[i] = shape_info.lexicographic_numbering[i];
      }
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::setup_face_data()
  {
    // We need to compute the values of the shape functions at the quadrature points on the boundary
    // for the face integrals
    {
      std::vector<Polynomials::Polynomial<double>> basis =
        Polynomials::generate_complete_Lagrange_basis(quadrature_1d->get_points());

      AssertDimension(basis.size(), n_q_points_1d);

      interpolate_quad_to_boundary = Kokkos::View<Number ***, MemorySpace::Default::kokkos_space>(
        Kokkos::view_alloc("interpolate_quad_to_boundary", Kokkos::WithoutInitializing),
        2,            // location at 0 or 1
        basis.size(), // quad points
        2);           // values and derivative

      auto interpolate_quad_to_boundary_host =
        Kokkos::create_mirror_view(interpolate_quad_to_boundary);

      std::vector<double> val_and_der(2);

      for (unsigned int i = 0; i < basis.size(); ++i)
        {
          basis[i].value(0., val_and_der);
          interpolate_quad_to_boundary_host(0, i, 0) = val_and_der[0];
          interpolate_quad_to_boundary_host(1, i, 0) = val_and_der[1];

          basis[i].value(1., val_and_der);
          interpolate_quad_to_boundary_host(0, i, 1) = val_and_der[0];
          interpolate_quad_to_boundary_host(1, i, 1) = val_and_der[1];
        }

      Kokkos::deep_copy(interpolate_quad_to_boundary, interpolate_quad_to_boundary_host);
      Kokkos::fence();

      face_values_at_quads = Kokkos::View<Number ***, MemorySpace::Default::kokkos_space>(
        Kokkos::view_alloc("face_values_at_quads", Kokkos::WithoutInitializing),
        n_q_points_face,
        2 * dim,
        cell_local_info.size());

      face_normal_derivatives_at_quads =
        Kokkos::View<Number ***, MemorySpace::Default::kokkos_space>(
          Kokkos::view_alloc("face_normal_derivatives_at_quads", Kokkos::WithoutInitializing),
          n_q_points_face,
          2 * dim,
          cell_local_info.size());
    }

    trace_send_buffer = Kokkos::View<Number *, MemorySpace::Default::kokkos_space>(
      Kokkos::view_alloc("trace_send_buffer", Kokkos::WithoutInitializing),
      send_faces.extent(0) * n_trace_entries);
    trace_receive_buffer = Kokkos::View<Number *, MemorySpace::Default::kokkos_space>(
      Kokkos::view_alloc("trace_receive_buffer", Kokkos::WithoutInitializing),
      receive_faces.extent(0) * n_trace_entries);
#ifndef DEAL_II_MPI_WITH_DEVICE_SUPPORT
    trace_send_buffer_host    = Kokkos::create_mirror_view(trace_send_buffer);
    trace_receive_buffer_host = Kokkos::create_mirror_view(trace_receive_buffer);
#endif
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::vmult(
    LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>       &dst,
    const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &src) const
  {
    vmult_impl<false>(dst, src);
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::vmult_abstracted(
    LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>       &dst,
    const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &src) const
  {
    vmult_impl<true>(dst, src);
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  template <bool abstracted_kernels>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::vmult_impl(
    LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>       &dst,
    const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &src,
    const bool                                                              ghost_exchange_on,
    const bool                                                              computation_on,
    const BK3::DG::ChebyshevUpdate<Number>                                 &cheby) const
  {
    Assert(cheby.rhs == nullptr || cell_centric,
           ExcMessage("The fused Chebyshev update needs the cell-centric kernel."));

    DeviceVector<Number> src_device(src.get_values(), mpi_local_size(src)),
      dst_device(dst.get_values(), mpi_local_size(dst));

    constexpr bool is_serial =
      std::is_same<Kokkos::DefaultExecutionSpace, Kokkos::DefaultHostExecutionSpace>::value;

    unsigned int n_cells_per_batch = numbers::invalid_unsigned_int;
    unsigned int n_blocks          = numbers::invalid_unsigned_int;
    unsigned int threads_per_block = numbers::invalid_unsigned_int;

    if (is_serial)
      {
        n_blocks          = 1u;
        threads_per_block = 1u;
      }

    // n_cells_per_batch = 1u;

    const unsigned int n_cells          = n_owned_cells;
    const unsigned int n_inner_faces    = face_info_cpu[0].size();
    const unsigned int n_boundary_faces = face_info_cpu[1].size();

    // single cell-centric kernel, see set_cell_centric()
    if constexpr (!abstracted_kernels && dim == 3 && fe_degree + 1 <= n_q_points_1d)
      if (cell_centric)
        {
          constexpr int nm = fe_degree + 1;

          // the faces to cells of other ranks: compute the own traces from
          // the DoFs and post the messages
          const bool exchange = ghost_exchange_on && send_faces.extent(0) > 0;
          if (exchange)
            {
              BK3::DG::compute_face_traces<dim, nm, n_q_points_1d, Number>(
                shape_data.shape_values,
                interpolate_quad_to_boundary,
                src_device,
                dof_indices,
                send_faces,
                trace_send_buffer,
                cell_dofs_contiguous);
              post_face_trace_messages();
            }

          // with overlap, the cells without faces to other ranks while the
          // traces are in flight, the others after they arrived
          const bool overlap_cells = exchange && overlap_in_vmult && computation_on;

          if (computation_on && n_cells > 0)
            {
              constexpr int nm = fe_degree + 1;
              constexpr int bytes_per_cell =
                BK3::DG::cell_centric_scratch_per_cell<nm, n_q_points_1d>() * sizeof(Number);
              constexpr int bytes_shared =
                BK3::DG::cell_centric_scratch_shared<nm, n_q_points_1d>() * sizeof(Number);
              const unsigned int batch =
                cell_centric_n_cells_per_batch > 0 ?
                  cell_centric_n_cells_per_batch :
                  std::max(1, (32768 - bytes_shared) / bytes_per_cell);

              const unsigned int threads = cell_centric_threads_per_cell > 0 ?
                                             cell_centric_threads_per_cell :
                                             n_q_points_1d * n_q_points_1d;

              const auto run = [&](const unsigned int first,
                                   const unsigned int count,
                                   const bool         fence)
              {
                if (cheby.use_block_jacobi)
                  BK3::DG::compute_cell_centric<dim, nm, n_q_points_1d, Number, true>(
                  shape_data.shape_values,
                  shape_data.shape_gradients_collocation,
                  geometric_transformation_symmetric_cell,
                  src_device,
                  dst_device,
                  interpolate_quad_to_boundary,
                  dof_indices,
                  cell_faces,
                  jacobians_times_normal_inner_face,
                  jxw_inner_face,
                  penalty_parameters_inner_face,
                  jacobians_times_normal_boundary_face,
                  jxw_boundary_face,
                  penalty_parameters_boundary_face,
                  trace_receive_buffer,
                  cell_list,
                  first,
                  count,
                  batch,
                  threads,
                  cell_dofs_contiguous,
                  fence,
                  cheby);
                else
                  BK3::DG::compute_cell_centric<dim, nm, n_q_points_1d, Number>(
                  shape_data.shape_values,
                  shape_data.shape_gradients_collocation,
                  geometric_transformation_symmetric_cell,
                  src_device,
                  dst_device,
                  interpolate_quad_to_boundary,
                  dof_indices,
                  cell_faces,
                  jacobians_times_normal_inner_face,
                  jxw_inner_face,
                  penalty_parameters_inner_face,
                  jacobians_times_normal_boundary_face,
                  jxw_boundary_face,
                  penalty_parameters_boundary_face,
                  trace_receive_buffer,
                  cell_list,
                  first,
                  count,
                  batch,
                  threads,
                  cell_dofs_contiguous,
                  fence,
                  cheby);
              };

              if (overlap_cells)
                {
                  // MPI_Waitall while the interior cells run, the copy of the
                  // receive buffer (without device-aware MPI) and the
                  // remaining cells in the same execution space instance
                  run(0, n_interior_cells, /*fence*/ false);
                  exchange_face_traces_finish(/*unpack*/ false);
                  run(n_interior_cells, n_cells - n_interior_cells, /*fence*/ true);
                }
              else
                {
                  if (exchange)
                    exchange_face_traces_finish(/*unpack*/ false);
                  run(0, n_cells, /*fence*/ true);
                }
            }
          else if (exchange)
            exchange_face_traces_finish(/*unpack*/ false);

          if (ghost_exchange_on)
            copy_constrained_values(src, dst);
          return;
        }

    if (computation_on && n_cells > 0)
      {
        if constexpr (abstracted_kernels)
          {
            BK3::DG::compute_cell_abstracted<dim, fe_degree + 1, n_q_points_1d, Number>(
              shape_data.shape_values,
              shape_data.shape_gradients_collocation,
              geometric_transformation_symmetric_cell,
              src_device,
              dst_device,
              interpolate_quad_to_boundary,
              face_values_at_quads,
              face_normal_derivatives_at_quads,
              dof_indices,
              n_cells,
              n_cells_per_batch,
              n_blocks,
              threads_per_block);
          }
        else
          {
            BK3::DG::compute_cell<dim, fe_degree + 1, n_q_points_1d, Number>(
              shape_data.shape_values,
              shape_data.shape_gradients_collocation,
              geometric_transformation_symmetric_cell,
              src_device,
              dst_device,
              interpolate_quad_to_boundary,
              face_values_at_quads,
              face_normal_derivatives_at_quads,
              dof_indices,
              n_cells,
              n_cells_per_batch,
              n_blocks,
              threads_per_block);
          }
      }

    // Overlap (set_overlap_in_vmult()): the faces between owned cells and the
    // boundary faces run asynchronously while the traces of the ghost cells
    // are in flight, the faces to the ghost cells after they arrived. Same
    // kernels on the same faces as without overlap, so the result is the same.
    const bool overlap_faces = overlap_in_vmult && ghost_exchange_on && computation_on &&
                               !abstracted_kernels && n_cells > 0;

    if (ghost_exchange_on && !overlap_faces)
      exchange_face_traces();

    if (computation_on && n_cells > 0)
      {
        if constexpr (abstracted_kernels)
          {
            if (n_inner_faces > 0)
              BK3::DG::compute_inner_faces_abstracted<dim, fe_degree + 1, n_q_points_1d, Number>(
                shape_data.shape_gradients_collocation,
                jacobians_times_normal_inner_face,
                jxw_inner_face,
                penalty_parameters_inner_face,
                face_values_at_quads,
                face_normal_derivatives_at_quads,
                face_info[0],
                n_inner_faces,
                n_cells_per_batch,
                n_blocks,
                threads_per_block);

            if (n_boundary_faces > 0)
              BK3::DG::compute_boundary_faces_abstracted<dim, fe_degree + 1, n_q_points_1d, Number>(
                shape_data.shape_gradients_collocation,
                jacobians_times_normal_boundary_face,
                jxw_boundary_face,
                penalty_parameters_boundary_face,
                face_values_at_quads,
                face_normal_derivatives_at_quads,
                face_info[1],
                n_boundary_faces,
                n_cells_per_batch,
                n_blocks,
                threads_per_block);
          }
        else if (overlap_faces)
          {
            exchange_face_traces_start();

            if (n_owned_inner_faces > 0)
              BK3::DG::compute_inner_faces<dim, fe_degree + 1, n_q_points_1d, Number>(
                shape_data.shape_gradients_collocation,
                jacobians_times_normal_inner_face,
                jxw_inner_face,
                penalty_parameters_inner_face,
                face_values_at_quads,
                face_normal_derivatives_at_quads,
                face_info[0],
                n_owned_inner_faces,
                n_cells_per_batch,
                n_blocks,
                threads_per_block,
                /*first_face*/ 0,
                /*fence*/ false);

            if (n_boundary_faces > 0)
              BK3::DG::compute_boundary_faces<dim, fe_degree + 1, n_q_points_1d, Number>(
                shape_data.shape_gradients_collocation,
                jacobians_times_normal_boundary_face,
                jxw_boundary_face,
                penalty_parameters_boundary_face,
                face_values_at_quads,
                face_normal_derivatives_at_quads,
                face_info[1],
                n_boundary_faces,
                n_cells_per_batch,
                n_blocks,
                threads_per_block,
                /*fence*/ false);

            // MPI_Waitall while the kernels above run, then the unpack kernel
            // in the same execution space instance, i.e., after them
            exchange_face_traces_finish();

            if (n_inner_faces > n_owned_inner_faces)
              BK3::DG::compute_inner_faces<dim, fe_degree + 1, n_q_points_1d, Number>(
                shape_data.shape_gradients_collocation,
                jacobians_times_normal_inner_face,
                jxw_inner_face,
                penalty_parameters_inner_face,
                face_values_at_quads,
                face_normal_derivatives_at_quads,
                face_info[0],
                n_inner_faces - n_owned_inner_faces,
                n_cells_per_batch,
                n_blocks,
                threads_per_block,
                /*first_face*/ n_owned_inner_faces);
            else
              Kokkos::fence();
          }
        else
          {
            if (n_inner_faces > 0)
              BK3::DG::compute_inner_faces<dim, fe_degree + 1, n_q_points_1d, Number>(
                shape_data.shape_gradients_collocation,
                jacobians_times_normal_inner_face,
                jxw_inner_face,
                penalty_parameters_inner_face,
                face_values_at_quads,
                face_normal_derivatives_at_quads,
                face_info[0],
                n_inner_faces,
                n_cells_per_batch,
                n_blocks,
                threads_per_block);

            if (n_boundary_faces > 0)
              BK3::DG::compute_boundary_faces<dim, fe_degree + 1, n_q_points_1d, Number>(
                shape_data.shape_gradients_collocation,
                jacobians_times_normal_boundary_face,
                jxw_boundary_face,
                penalty_parameters_boundary_face,
                face_values_at_quads,
                face_normal_derivatives_at_quads,
                face_info[1],
                n_boundary_faces,
                n_cells_per_batch,
                n_blocks,
                threads_per_block);
          }

        if constexpr (abstracted_kernels)
          {
            BK3::DG::
              distribute_face_to_global_abstracted<dim, fe_degree + 1, n_q_points_1d, Number>(
                shape_data.shape_values,
                dst_device,
                interpolate_quad_to_boundary,
                face_values_at_quads,
                face_normal_derivatives_at_quads,
                dof_indices,
                n_cells,
                n_cells_per_batch,
                n_blocks,
                threads_per_block);
          }
        else
          {
            BK3::DG::distribute_face_to_global<dim, fe_degree + 1, n_q_points_1d, Number>(
              shape_data.shape_values,
              dst_device,
              interpolate_quad_to_boundary,
              face_values_at_quads,
              face_normal_derivatives_at_quads,
              dof_indices,
              n_cells,
              n_cells_per_batch,
              n_blocks,
              threads_per_block);
          }
      }

    if (ghost_exchange_on)
      copy_constrained_values(src, dst);
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::vmult_dummy(
    LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>       &dst,
    const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &src,
    const bool                                                              ghost_exchange_on,
    const bool                                                              computation_on) const
  {
    vmult_impl<false>(dst, src, ghost_exchange_on, computation_on);
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::exchange_face_traces() const
  {
    exchange_face_traces_start();
    exchange_face_traces_finish();
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::exchange_face_traces_start() const
  {
    const std::size_t n_faces = send_faces.extent(0);
    AssertDimension(receive_faces.extent(0), n_faces);
    if (n_faces == 0)
      return;

    using ExecSpace = MemorySpace::Default::kokkos_space::execution_space;
    const ExecSpace exec;

    const auto            values             = face_values_at_quads;
    const auto            normal_derivatives = face_normal_derivatives_at_quads;
    constexpr std::size_t n_q                = n_q_points_face;

    // size_t view indices: Kokkos computes the offset in the index type
    {
      const auto faces  = send_faces;
      const auto buffer = trace_send_buffer;
      Kokkos::parallel_for(
        "LaplaceOperatorDG::pack_face_traces",
        Kokkos::RangePolicy<ExecSpace>(exec, 0, n_faces * n_q),
        KOKKOS_LAMBDA(const std::size_t i) {
          const std::size_t f = i / n_q, q = i % n_q;
          const std::size_t cell = faces(f, 0), face = faces(f, 1);

          buffer(2 * n_q * f + q)       = values(q, face, cell);
          buffer(2 * n_q * f + n_q + q) = normal_derivatives(q, face, cell);
        });
    }

    post_face_trace_messages();
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::post_face_trace_messages() const
  {
    if (send_faces.extent(0) == 0)
      return;

    // the send buffer is complete and the last kernel reading the receive
    // buffer (unpack or cell-centric kernel) has finished, before MPI uses them
    Kokkos::fence();

#ifdef DEAL_II_MPI_WITH_DEVICE_SUPPORT
    const Number *send_ptr    = trace_send_buffer.data();
    Number       *receive_ptr = trace_receive_buffer.data();
#else
    Kokkos::deep_copy(trace_send_buffer_host, trace_send_buffer);
    const Number *send_ptr    = trace_send_buffer_host.data();
    Number       *receive_ptr = trace_receive_buffer_host.data();
#endif

    const MPI_Comm     comm           = trace_partitioner->get_mpi_communicator();
    const MPI_Datatype mpi_type       = Utilities::MPI::mpi_type_id_for_type<Number>;
    constexpr int      tag            = Utilities::MPI::internal::Tags::partitioner_export_end;
    const auto        &ghost_targets  = trace_partitioner->ghost_targets();
    const auto        &import_targets = trace_partitioner->import_targets();

    Assert(trace_requests.empty(), ExcMessage("exchange_face_traces_finish() was not called."));
    std::vector<MPI_Request> &requests = trace_requests;
    requests.reserve(ghost_targets.size() + import_targets.size());
    for (const auto &[rank, n_entries] : ghost_targets)
      {
        const int ierr =
          MPI_Irecv(receive_ptr, n_entries, mpi_type, rank, tag, comm, &requests.emplace_back());
        AssertThrowMPI(ierr);
        receive_ptr += n_entries;
      }
    for (const auto &[rank, n_entries] : import_targets)
      {
        const int ierr =
          MPI_Isend(send_ptr, n_entries, mpi_type, rank, tag, comm, &requests.emplace_back());
        AssertThrowMPI(ierr);
        send_ptr += n_entries;
      }
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::exchange_face_traces_finish(
    const bool unpack) const
  {
    const std::size_t n_faces = receive_faces.extent(0);
    if (n_faces == 0)
      return;

    using ExecSpace = MemorySpace::Default::kokkos_space::execution_space;
    const ExecSpace exec;

    const auto            values             = face_values_at_quads;
    const auto            normal_derivatives = face_normal_derivatives_at_quads;
    constexpr std::size_t n_q                = n_q_points_face;

    const int ierr = MPI_Waitall(trace_requests.size(), trace_requests.data(), MPI_STATUSES_IGNORE);
    AssertThrowMPI(ierr);
    trace_requests.clear();

#ifndef DEAL_II_MPI_WITH_DEVICE_SUPPORT
    Kokkos::deep_copy(exec, trace_receive_buffer, trace_receive_buffer_host);
#endif

    // the cell-centric kernel reads the receive buffer directly
    if (unpack)
    {
      const auto faces  = receive_faces;
      const auto buffer = trace_receive_buffer;
      Kokkos::parallel_for(
        "LaplaceOperatorDG::unpack_face_traces",
        Kokkos::RangePolicy<ExecSpace>(exec, 0, n_faces * n_q),
        KOKKOS_LAMBDA(const std::size_t i) {
          const std::size_t f = i / n_q, q = i % n_q;
          const std::size_t cell = faces(f, 0), face = faces(f, 1);

          values(q, face, cell)             = buffer(2 * n_q * f + q);
          normal_derivatives(q, face, cell) = buffer(2 * n_q * f + n_q + q);
        });
    }
  }


  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::setup_partitioner_and_colored_graph()
  {
    const auto &triangulation = dof_handler->get_triangulation();

    const auto *parallel_triangulation =
      dynamic_cast<const parallel::TriangulationBase<dim> *>(&triangulation);

    if (parallel_triangulation != nullptr)
      partitioner = std::make_shared<Utilities::MPI::Partitioner>(
        dof_handler->locally_owned_dofs(), parallel_triangulation->get_mpi_communicator());
    else
      partitioner.reset();

    const std::size_t n_local =
      partitioner ? partitioner->locally_owned_size() + partitioner->n_ghost_indices() :
                    dof_handler->n_dofs();
    AssertThrow(n_local < static_cast<std::size_t>(numbers::invalid_unsigned_int),
                ExcMessage("The MPI-local number of DoFs exceeds the 32-bit index range."));

    // Same cell order and coloring as deal.II's portable matrix-free class
    // without graph coloring: one color with all locally owned cells, or, for
    // the communication/computation overlap, color 1 with the cells touching a
    // ghost cell and colors 0 and 2 with the first and second half of the
    // interior cells.
    using CellIterator = typename OperatorInfoBase<dim>::CellIterator;

    std::vector<CellIterator> owned_cells;
    for (const auto &cell : dof_handler->active_cell_iterators())
      if (cell->is_locally_owned())
        owned_cells.push_back(cell);

    colored_graph.clear();
    if (overlap_communication_computation)
      {
        colored_graph.resize(3);

        std::vector<bool> ghost_vertices(triangulation.n_vertices(), false);
        for (const auto &cell : triangulation.active_cell_iterators())
          if (cell->is_ghost())
            for (const unsigned int v : cell->vertex_indices())
              ghost_vertices[cell->vertex_index(v)] = true;

        std::vector<CellIterator> inner_cells;
        for (const auto &cell : owned_cells)
          {
            bool touches_ghost = false;
            for (const unsigned int v : cell->vertex_indices())
              if (ghost_vertices[cell->vertex_index(v)])
                {
                  touches_ghost = true;
                  break;
                }

            if (touches_ghost)
              colored_graph[1].push_back(cell);
            else
              inner_cells.push_back(cell);
          }

        const std::size_t half = inner_cells.size() / 2;
        colored_graph[0].assign(inner_cells.begin(), inner_cells.begin() + half);
        colored_graph[2].assign(inner_cells.begin() + half, inner_cells.end());
      }
    else
      {
        colored_graph.resize(1);
        colored_graph[0] = std::move(owned_cells);
      }
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::setup_constrained_dofs()
  {
    const unsigned int n_mpi_local =
      partitioner ? partitioner->locally_owned_size() + partitioner->n_ghost_indices() :
                    dof_handler->n_dofs();
    const unsigned int locally_owned_size =
      partitioner ? partitioner->locally_owned_size() : n_mpi_local;

    is_constrained_local.assign(n_mpi_local, 0);

    std::vector<unsigned int> owned_constrained_host;
    for (const auto &line : constraints->get_lines())
      {
        // the kernels skip constrained DoFs and vmult copies src into dst there
        AssertThrow(line.entries.empty(),
                    ExcMessage("LaplaceOperatorDG does not support constraints with entries."));

        unsigned int local_dof = numbers::invalid_unsigned_int;
        if (partitioner)
          {
            if (partitioner->in_local_range(line.index) || partitioner->is_ghost_entry(line.index))
              local_dof = partitioner->global_to_local(line.index);
          }
        else if (line.index < n_mpi_local)
          local_dof = static_cast<unsigned int>(line.index);

        if (local_dof != numbers::invalid_unsigned_int)
          {
            is_constrained_local[local_dof] = 1;
            if (local_dof < locally_owned_size)
              owned_constrained_host.push_back(local_dof);
          }
      }

    owned_constrained_dofs = Kokkos::View<unsigned int *, MemorySpace::Default::kokkos_space>(
      Kokkos::view_alloc("dg_owned_constrained_dofs", Kokkos::WithoutInitializing),
      owned_constrained_host.size());
    if (!owned_constrained_host.empty())
      {
        const Kokkos::
          View<const unsigned int *, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>
            host_view(owned_constrained_host.data(), owned_constrained_host.size());
        Kokkos::deep_copy(owned_constrained_dofs, host_view);
        Kokkos::fence();
      }
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::copy_constrained_values(
    const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &src,
    LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>       &dst) const
  {
    const unsigned int n_constrained = owned_constrained_dofs.extent(0);
    if (n_constrained == 0)
      return;

    const Number *src_ptr     = src.get_values();
    Number       *dst_ptr     = dst.get_values();
    const auto    constrained = owned_constrained_dofs;

    Kokkos::parallel_for(
      "LaplaceOperatorDG::copy_constrained_values",
      Kokkos::RangePolicy<MemorySpace::Default::kokkos_space::execution_space>(0, n_constrained),
      KOKKOS_LAMBDA(const int i) { dst_ptr[constrained(i)] = src_ptr[constrained(i)]; });
    Kokkos::fence();
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::compute_rhs(
    LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &rhs,
    const Number                                                      value) const
  {
    AssertThrow(axis_aligned_cells,
                ExcMessage("compute_rhs() requires AdditionalData::axis_aligned_cells."));
    Assert(!partitioner || rhs.get_partitioner()->is_compatible(*partitioner),
           ExcMessage("Vector is not correctly initialized."));

    rhs = 0.;
    if (n_owned_cells == 0)
      return;

    // on a box, integral of phi_i = |K| prod_d m_{i_d}, m_j = sum_q w_q phi_j(x_q)
    constexpr unsigned int n_dofs_1d = fe_degree + 1;

    const dealii::internal::MatrixFreeFunctions::ShapeInfo<double> shape_info(
      *quadrature_1d, dof_handler->get_fe());
    const auto &shape_values = shape_info.get_shape_data().shape_values;

    Kokkos::Array<Number, n_dofs_1d> integrals_1d;
    for (unsigned int j = 0; j < n_dofs_1d; ++j)
      {
        double sum = 0.;
        for (unsigned int q = 0; q < n_q_points_1d; ++q)
          sum += quadrature_1d->weight(q) * shape_values[j * n_q_points_1d + q];
        integrals_1d[j] = sum;
      }

    Kokkos::View<Number *, MemorySpace::Default::kokkos_space> cell_measures(
      Kokkos::view_alloc("cell_measures", Kokkos::WithoutInitializing), n_owned_cells);
    {
      auto        cell_measures_host = Kokkos::create_mirror_view(cell_measures);
      const auto &triangulation      = dof_handler->get_triangulation();
      for (unsigned int c = 0; c < n_owned_cells; ++c)
        {
          const typename Triangulation<dim>::cell_iterator cell(&triangulation,
                                                                cell_local_info[c].first,
                                                                cell_local_info[c].second);

          const Tensor<1, dim> h       = reference_extents(cell);
          double               measure = 1.;
          for (unsigned int d = 0; d < dim; ++d)
            measure *= h[d];
          cell_measures_host(c) = measure;
        }
      Kokkos::deep_copy(cell_measures, cell_measures_host);
    }

    // a DG DoF belongs to one cell: plain writes, no compress(); constrained
    // DoFs have an invalid index and keep the 0
    Number            *rhs_ptr   = rhs.get_values();
    const auto         indices   = dof_indices;
    const unsigned int n_entries = n_owned_cells * n_local_dofs;
    Kokkos::parallel_for(
      "LaplaceOperatorDG::compute_rhs",
      Kokkos::RangePolicy<MemorySpace::Default::kokkos_space::execution_space>(0, n_entries),
      KOKKOS_LAMBDA(const unsigned int idx) {
        const unsigned int cell = idx / n_local_dofs;
        const unsigned int i    = idx % n_local_dofs;
        const unsigned int dof  = indices(i, cell);
        if (dof == numbers::invalid_unsigned_int)
          return;

        Number       entry  = value * cell_measures(cell);
        unsigned int stride = 1;
        for (unsigned int d = 0; d < dim; ++d, stride *= n_dofs_1d)
          entry *= integrals_1d[(i / stride) % n_dofs_1d];
        rhs_ptr[dof] = entry;
      });
    Kokkos::fence();
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  unsigned int
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::mpi_local_size(
    const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &vec)
  {
    return vec.locally_owned_size() +
           (vec.get_partitioner() ? vec.get_partitioner()->n_ghost_indices() : 0u);
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::compute_cell_info()
  {
    const auto &triangulation = dof_handler->get_triangulation();

    cell_level_index_map.resize(triangulation.n_levels());

    for (unsigned int level = 0; level < triangulation.n_levels(); ++level)
      cell_level_index_map[level].resize(triangulation.n_raw_cells(level));

    this->cell_local_info.clear();

    std::vector<unsigned char> cell_touched(triangulation.n_active_cells(), 0);

    unsigned int counter = 0;

    for (const auto &cell : triangulation.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          cell_touched[cell->index()]                        = 1;
          cell_level_index_map[cell->level()][cell->index()] = counter++;
          cell_local_info.push_back(std::make_pair(cell->level(), cell->index()));
        }
    n_owned_cells = counter;

    for (const auto &cell : triangulation.active_cell_iterators())
      {
        if (cell->is_locally_owned())
          {
            for (unsigned int face : cell->face_indices())
              {
                if (!cell->at_boundary(face) || cell->has_periodic_neighbor(face))
                  {
                    const auto neighbor = cell->neighbor_or_periodic_neighbor(face);

                    AssertThrow(neighbor->is_artificial() == false,
                                ExcMessage("Neighbor should be either locally owned or ghost"));

                    if (neighbor->is_active())
                      {
                        if (cell_touched[neighbor->index()] == 0)
                          {
                            cell_touched[neighbor->index()]                            = 1;
                            cell_level_index_map[neighbor->level()][neighbor->index()] = counter++;

                            cell_local_info.push_back(
                              std::make_pair(neighbor->level(), neighbor->index()));
                          }
                      }
                    else
                      AssertThrow(false, ExcMessage("The neighbor cell is more refined than us."));
                  }
              }
          }
      }

    {
      this->dof_indices = Kokkos::View<unsigned int **, MemorySpace::Default::kokkos_space>(
        Kokkos::view_alloc("dof_indices", Kokkos::WithoutInitializing),
        n_local_dofs,
        n_owned_cells);

      auto dof_indices_host = Kokkos::create_mirror_view(this->dof_indices);

      std::vector<types::global_dof_index> local_dof_indices(n_local_dofs);

      for (unsigned int cell_id = 0; cell_id < n_owned_cells; ++cell_id)
        {
          const auto &cell =
            typename dealii::DoFHandler<dim>::active_cell_iterator(&triangulation,
                                                                   cell_local_info[cell_id].first,
                                                                   cell_local_info[cell_id].second,
                                                                   dof_handler);

          cell->get_dof_indices(local_dof_indices);

          if (partitioner)
            for (auto &index : local_dof_indices)
              index = partitioner->global_to_local(index);

          for (unsigned int i = 0; i < n_local_dofs; ++i)
            {
              const unsigned int local_dof = local_dof_indices[lexicographic_numbering[i]];
              if (is_constrained_local[local_dof])
                dof_indices_host(i, cell_id) = numbers::invalid_unsigned_int;
              else
                dof_indices_host(i, cell_id) = local_dof;
            }
        }

      Kokkos::deep_copy(dof_indices, dof_indices_host);
      Kokkos::fence();
    }

    {
      constexpr int symmetric_tensor_dim = (dim * (dim + 1)) / 2;

      this->geometric_transformation_symmetric_cell =
        Kokkos::View<Number *, MemorySpace::Default::kokkos_space>(
          Kokkos::view_alloc("geometric_transformation_symmetric_cell",
                             Kokkos::WithoutInitializing),
          n_owned_cells * symmetric_tensor_dim * n_q_points);

      if (axis_aligned_cells)
        {
          cell_extents.resize(cell_local_info.size() * dim);
          for (unsigned int cell_id = 0; cell_id < this->cell_local_info.size(); ++cell_id)
            {
              const Tensor<1, dim> h =
                reference_extents(typename dealii::Triangulation<dim>::cell_iterator(
                  &triangulation, cell_local_info[cell_id].first, cell_local_info[cell_id].second));
              for (unsigned int d = 0; d < dim; ++d)
                cell_extents[cell_id * dim + d] = h[d];
            }

          fill_axis_aligned_cell_data();
          return;
        }

      auto geometry_tensor_host =
        Kokkos::create_mirror_view(geometric_transformation_symmetric_cell);

      Quadrature<dim> quadrature(*quadrature_1d);
      FEValues<dim>   fe_values(*mapping,
                              dof_handler->get_fe(),
                              quadrature,
                              update_JxW_values | update_jacobians);

      for (unsigned int cell_id = 0; cell_id < n_owned_cells; ++cell_id)
        {
          const auto &cell = typename dealii::Triangulation<dim>::active_cell_iterator(
            &triangulation, cell_local_info[cell_id].first, cell_local_info[cell_id].second);

          fe_values.reinit(cell);

          for (unsigned int q = 0; q < n_q_points; ++q)
            {
              const Tensor<2, dim, double> inv_jacobian = fe_values.jacobian(q).covariant_form();
              const double                 jxw          = fe_values.JxW(q);

              Number components[symmetric_tensor_dim];

              int idx = 0;
              for (unsigned int d1 = 0; d1 < dim; ++d1)
                for (int d2 = d1; d2 < dim; ++d2)
                  {
                    Number sum = 0;
                    for (int k = 0; k < dim; ++k)
                      sum += inv_jacobian[k][d1] * inv_jacobian[k][d2];
                    components[idx] = jxw * sum;
                    ++idx;
                  }

              const std::size_t g_cell_base =
                static_cast<std::size_t>(cell_id) * symmetric_tensor_dim * n_q_points;
              for (int c = 0; c < symmetric_tensor_dim; ++c)
                geometry_tensor_host[g_cell_base + c * n_q_points + q] = components[c];
            }
        }

      Kokkos::deep_copy(geometric_transformation_symmetric_cell, geometry_tensor_host);
      Kokkos::fence();
    }
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::compute_face_info()
  {
    const auto &triangulation = dof_handler->get_triangulation();


    this->face_info_cpu[0].clear();
    this->face_info_cpu[1].clear();

    // get interior and boundary faces information
    // 0 - interior cell
    // 1 - exterior cell
    // 2 - interior face no
    // 3 - exterior face no
    // 4 - face orientation
    {
      std::vector<unsigned char> visited_face(triangulation.n_raw_faces(), 0);

      for (const auto &cell : dof_handler->active_cell_iterators())
        {
          if (cell->is_locally_owned())
            {
              for (const auto f : cell->face_indices())
                {
                  const auto &face = cell->face(f);

                  const unsigned int face_index = face->index();

                  if (visited_face[face_index] == 1)
                    continue;

                  visited_face[face_index] = 1;

                  if (face->at_boundary())
                    {
                      std::array<unsigned int, 5> info;
                      info[0] = cell_level_index_map[cell->level()][cell->index()];
                      info[1] = numbers::invalid_unsigned_int;
                      info[2] = f;
                      info[3] = face->boundary_id();
                      info[4] = 0;

                      face_info_cpu[1].push_back(info);
                    }
                  else
                    {
                      typename dealii::Triangulation<dim>::cell_iterator neighbor =
                        cell->neighbor_or_periodic_neighbor(f);

                      const unsigned int neighbor_face_no = cell->has_periodic_neighbor(f) ?
                                                              cell->periodic_neighbor_face_no(f) :
                                                              cell->neighbor_face_no(f);

                      std::array<unsigned int, 5> info;
                      info[0] = cell_level_index_map[cell->level()][cell->index()];
                      info[1] = cell_level_index_map[neighbor->level()][neighbor->index()];
                      info[2] = f;
                      info[3] = neighbor_face_no;
                      info[4] = 0;

                      face_info_cpu[0].push_back(info);
                    }
                }
            }
        }

      // faces between two owned cells first, the faces to a ghost cell
      // (info[1] >= n_owned_cells, the owned cell is always info[0]) last, so
      // that vmult() can compute the former while the traces of the ghost
      // cells are in flight; each face writes only its own entries of the
      // face arrays, so the order does not change the result
      const auto first_ghost_face =
        std::stable_partition(face_info_cpu[0].begin(),
                              face_info_cpu[0].end(),
                              [&](const std::array<unsigned int, 5> &info)
                              { return info[1] < n_owned_cells; });
      n_owned_inner_faces = first_ghost_face - face_info_cpu[0].begin();

      std::string name_handle[] = {"inner_faces_info", "boundary_faces_info"};

      for (unsigned int i = 0; i < 2; ++i)
        {
          const unsigned int n_faces = face_info_cpu[i].size();

          face_info[i] = Kokkos::View<unsigned int *[5], MemorySpace::Default::kokkos_space>(
            Kokkos::view_alloc(name_handle[i], Kokkos::WithoutInitializing), n_faces);

          if (n_faces > 0)
            {
              auto face_info_host = Kokkos::create_mirror_view(face_info[i]);

              for (unsigned int f = 0; f < n_faces; ++f)
                for (unsigned int k = 0; k < 5; ++k)
                  face_info_host(f, k) = face_info_cpu[i][f][k];

              Kokkos::deep_copy(face_info[i], face_info_host);
            }
        }

      Kokkos::fence();
    }

    {
      Quadrature<dim - 1> face_quadrature(*quadrature_1d);
      FEFaceValues<dim>   fe_face_values(*mapping,
                                       dof_handler->get_fe(),
                                       face_quadrature,
                                       update_JxW_values | update_normal_vectors |
                                         update_jacobians);
      FEFaceValues<dim>   fe_face_values_neighbor(*mapping,
                                                dof_handler->get_fe(),
                                                face_quadrature,
                                                update_JxW_values | update_normal_vectors |
                                                  update_jacobians);

      const unsigned int n_inner_faces    = face_info_cpu[0].size();
      const unsigned int n_boundary_faces = face_info_cpu[1].size();

      jacobians_times_normal_inner_face =
        Kokkos::View<Number *[2], MemorySpace::Default::kokkos_space>(
          Kokkos::view_alloc("jacobian_times_normal_inner_face", Kokkos::WithoutInitializing),
          n_inner_faces * dim * n_q_points_face);

      jxw_inner_face = Kokkos::View<Number *[2], MemorySpace::Default::kokkos_space>(
        Kokkos::view_alloc("jxw_inner_face", Kokkos::WithoutInitializing),
        n_inner_faces * n_q_points_face);

      penalty_parameters_inner_face = Kokkos::View<Number *, MemorySpace::Default::kokkos_space>(
        Kokkos::view_alloc("penalty_parameters_inner_face", Kokkos::WithoutInitializing),
        n_inner_faces);

      jacobians_times_normal_boundary_face =
        Kokkos::View<Number *, MemorySpace::Default::kokkos_space>(
          Kokkos::view_alloc("jacobian_times_normal_boundary_face", Kokkos::WithoutInitializing),
          n_boundary_faces * dim * n_q_points_face);

      jxw_boundary_face = Kokkos::View<Number *, MemorySpace::Default::kokkos_space>(
        Kokkos::view_alloc("jxw_boundary_face", Kokkos::WithoutInitializing),
        n_boundary_faces * n_q_points_face);

      penalty_parameters_boundary_face = Kokkos::View<Number *, MemorySpace::Default::kokkos_space>(
        Kokkos::view_alloc("penalty_parameters_boundary_face", Kokkos::WithoutInitializing),
        n_boundary_faces);

      if (axis_aligned_cells)
        {
          fill_axis_aligned_face_data();
          return;
        }

      auto jacobians_times_normal_inner_face_host =
        Kokkos::create_mirror_view(jacobians_times_normal_inner_face);
      auto jacobians_times_normal_boundary_face_host =
        Kokkos::create_mirror_view(jacobians_times_normal_boundary_face);
      auto jxw_inner_face_host    = Kokkos::create_mirror_view(jxw_inner_face);
      auto jxw_boundary_face_host = Kokkos::create_mirror_view(jxw_boundary_face);
      auto penalty_parameters_inner_face_host =
        Kokkos::create_mirror_view(penalty_parameters_inner_face);
      auto penalty_parameters_boundary_face_host =
        Kokkos::create_mirror_view(penalty_parameters_boundary_face);

      for (unsigned int f = 0; f < n_inner_faces; ++f)
        {
          const unsigned int cell_minus = face_info_cpu[0][f][0];
          const unsigned int cell_plus  = face_info_cpu[0][f][1];
          const unsigned int f_minus    = face_info_cpu[0][f][2];
          const unsigned int f_plus     = face_info_cpu[0][f][3];

          const typename dealii::Triangulation<dim>::cell_iterator cell_it_minus(
            &triangulation, cell_local_info[cell_minus].first, cell_local_info[cell_minus].second);

          const typename dealii::Triangulation<dim>::cell_iterator cell_it_plus(
            &triangulation, cell_local_info[cell_plus].first, cell_local_info[cell_plus].second);

          // compute penalty factors
          {
            const double extent1 =
              cell_it_minus->measure() / cell_it_minus->face(f_minus)->measure();
            const double extent2 = cell_it_plus->measure() / cell_it_plus->face(f_plus)->measure();

            penalty_parameters_inner_face_host(f) = get_penalty_factor(extent1, extent2);

            // the plus side uses n_minus = -n_plus
            fe_face_values.reinit(cell_it_minus, f_minus);
            fe_face_values_neighbor.reinit(cell_it_plus, f_plus);

            for (unsigned int q = 0; q < n_q_points_face; ++q)
              {
                const Tensor<1, dim> n_minus = fe_face_values.normal_vector(q);

                const Tensor<2, dim, double> inv_jacobian_minus(
                  fe_face_values.jacobian(q).covariant_form());

                const Tensor<2, dim, double> inv_jacobian_plus(
                  fe_face_values_neighbor.jacobian(q).covariant_form());

                // d_n u = grad_xi u . (J^-1 n); inv_jacobian is the covariant form J^-T
                const Tensor<1, dim, double> jac_x_n_minus = n_minus * inv_jacobian_minus;
                const Tensor<1, dim, double> jac_x_n_plus  = n_minus * inv_jacobian_plus;

                const unsigned int q_k = kernel_face_q(f_minus, q);

                jxw_inner_face_host(f * n_q_points_face + q_k, 0) = fe_face_values.JxW(q);
                jxw_inner_face_host(f * n_q_points_face + q_k, 1) = fe_face_values_neighbor.JxW(q);

                for (unsigned int d = 0; d < dim; d++)
                  {
                    jacobians_times_normal_inner_face_host(f * dim * n_q_points_face +
                                                             d * n_q_points_face + q_k,
                                                           0) = jac_x_n_minus[d];
                    jacobians_times_normal_inner_face_host(f * dim * n_q_points_face +
                                                             d * n_q_points_face + q_k,
                                                           1) = jac_x_n_plus[d];
                  }
              }
          }
        }
      for (unsigned int f = 0; f < n_boundary_faces; ++f)
        {
          const unsigned int cell = face_info_cpu[1][f][0];
          const unsigned int face = face_info_cpu[1][f][2];

          Assert(face_info_cpu[1][f][1] == numbers::invalid_unsigned_int, ExcInternalError());

          const typename dealii::Triangulation<dim>::cell_iterator cell_it(
            &triangulation, cell_local_info[cell].first, cell_local_info[cell].second);

          // compute penalty factors
          {
            const double extent = cell_it->measure() / cell_it->face(face)->measure();

            penalty_parameters_boundary_face_host(f) = get_penalty_factor(extent, extent);
          }

          fe_face_values.reinit(cell_it, face);

          for (unsigned int q = 0; q < n_q_points_face; ++q)
            {
              const Tensor<1, dim> n = fe_face_values.normal_vector(q);

              const Tensor<2, dim, double> inv_jacobian(
                fe_face_values.jacobian(q).covariant_form());

              const Tensor<1, dim, double> jac_x_n = n * inv_jacobian; // J^-1 n, see above

              const unsigned int q_k = kernel_face_q(face, q);

              jxw_boundary_face_host(f * n_q_points_face + q_k) = fe_face_values.JxW(q);

              for (unsigned int d = 0; d < dim; d++)
                {
                  jacobians_times_normal_boundary_face_host(f * dim * n_q_points_face +
                                                            d * n_q_points_face + q_k) = jac_x_n[d];
                }
            }
        }
      Kokkos::deep_copy(jacobians_times_normal_inner_face, jacobians_times_normal_inner_face_host);
      Kokkos::deep_copy(jacobians_times_normal_boundary_face,
                        jacobians_times_normal_boundary_face_host);
      Kokkos::deep_copy(jxw_inner_face, jxw_inner_face_host);
      Kokkos::deep_copy(jxw_boundary_face, jxw_boundary_face_host);
      Kokkos::deep_copy(penalty_parameters_inner_face, penalty_parameters_inner_face_host);
      Kokkos::deep_copy(penalty_parameters_boundary_face, penalty_parameters_boundary_face_host);

      Kokkos::fence();
    }
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::setup_trace_exchange()
  {
    trace_partitioner.reset();
    send_faces    = {};
    receive_faces = {};
    if (!partitioner)
      return;

    std::vector<std::array<unsigned int, 4>> faces;
    for (const auto &info : face_info_cpu[0])
      if (info[1] >= n_owned_cells)
        faces.push_back({{info[0], info[2], info[1], info[3]}});

    const MPI_Comm                comm     = partitioner->get_mpi_communicator();
    const types::global_dof_index n_owned  = faces.size();
    const auto [first_block, n_blocks_all] = Utilities::MPI::partial_and_total_sum(n_owned, comm);

    // no face between two ranks anywhere (e.g. all cells on one rank): nothing
    // to exchange; the empty send_faces/receive_faces make the exchange a
    // no-op, and a partitioner of an empty index space divides by zero in
    // Utilities::MPI::compute_index_owner_and_requesters()
    if (n_blocks_all == 0)
      return;

    // global block numbers of the traces, by cell and face number
    using FaceBlocks = std::array<types::global_dof_index, 2 * dim>;
    std::vector<FaceBlocks> blocks(cell_local_info.size());
    for (FaceBlocks &cell_blocks : blocks)
      cell_blocks.fill(numbers::invalid_dof_index);
    for (unsigned int f = 0; f < faces.size(); ++f)
      blocks[faces[f][0]][faces[f][1]] = first_block + f;

    using ActiveCellIterator = typename DoFHandler<dim>::active_cell_iterator;
    GridTools::exchange_cell_data_to_ghosts<FaceBlocks, DoFHandler<dim>>(
      *dof_handler,
      [&](const ActiveCellIterator &cell) -> std::optional<FaceBlocks>
      { return blocks[cell_level_index_map[cell->level()][cell->index()]]; },
      [&](const ActiveCellIterator &cell, const FaceBlocks &cell_blocks)
      {
        // skip the ghost cells without a common face, not in cell_local_info
        const unsigned int c = cell_level_index_map[cell->level()][cell->index()];
        if (c < cell_local_info.size() &&
            cell_local_info[c] ==
              std::pair<unsigned int, unsigned int>(cell->level(), cell->index()))
          blocks[c] = cell_blocks;
      });

    IndexSet owned_entries(n_blocks_all * n_trace_entries);
    owned_entries.add_range(first_block * n_trace_entries,
                            (first_block + n_owned) * n_trace_entries);

    std::vector<types::global_dof_index> ghost_blocks;
    for (const auto &face : faces)
      {
        ghost_blocks.push_back(blocks[face[2]][face[3]]);
        AssertThrow(ghost_blocks.back() != numbers::invalid_dof_index, ExcInternalError());
      }
    std::sort(ghost_blocks.begin(), ghost_blocks.end());
    IndexSet ghost_entries(owned_entries.size());
    for (const types::global_dof_index block : ghost_blocks)
      ghost_entries.add_range(block * n_trace_entries, (block + 1) * n_trace_entries);

    trace_partitioner =
      std::make_shared<Utilities::MPI::Partitioner>(owned_entries, ghost_entries, comm);

    send_faces = Kokkos::View<unsigned int *[2], MemorySpace::Default::kokkos_space>(
      Kokkos::view_alloc("send_faces", Kokkos::WithoutInitializing), faces.size());
    receive_faces = Kokkos::View<unsigned int *[2], MemorySpace::Default::kokkos_space>(
      Kokkos::view_alloc("receive_faces", Kokkos::WithoutInitializing), faces.size());
    auto send_faces_host    = Kokkos::create_mirror_view(send_faces);
    auto receive_faces_host = Kokkos::create_mirror_view(receive_faces);

    // each block goes to the one rank on the other side of its face
    AssertThrow(trace_partitioner->n_import_indices() == faces.size() * n_trace_entries &&
                  trace_partitioner->n_ghost_indices() == faces.size() * n_trace_entries,
                ExcInternalError());

    unsigned int n_sent = 0;
    for (const auto &[begin, end] : trace_partitioner->import_indices())
      {
        Assert(begin % n_trace_entries == 0 && end % n_trace_entries == 0, ExcInternalError());
        for (unsigned int f = begin / n_trace_entries; f < end / n_trace_entries; ++f, ++n_sent)
          {
            send_faces_host(n_sent, 0) = faces[f][0];
            send_faces_host(n_sent, 1) = faces[f][1];
          }
      }
    AssertDimension(n_sent, faces.size());

    for (const auto &face : faces)
      {
        const unsigned int block =
          trace_partitioner->global_to_local(blocks[face[2]][face[3]] * n_trace_entries) /
            n_trace_entries -
          faces.size();
        receive_faces_host(block, 0) = face[2];
        receive_faces_host(block, 1) = face[3];
      }
    Kokkos::deep_copy(send_faces, send_faces_host);
    Kokkos::deep_copy(receive_faces, receive_faces_host);
    Kokkos::fence();
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  Kokkos::View<double **, MemorySpace::Default::kokkos_space>
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::cell_extents_on_device() const
  {
    const unsigned int n_cells = cell_local_info.size();
    AssertDimension(cell_extents.size(), std::size_t(n_cells) * dim);

    Kokkos::View<double **, MemorySpace::Default::kokkos_space> h(
      Kokkos::view_alloc("dg_cell_extents", Kokkos::WithoutInitializing), n_cells, dim);
    auto h_host = Kokkos::create_mirror_view(h);
    for (unsigned int c = 0; c < n_cells; ++c)
      for (unsigned int d = 0; d < dim; ++d)
        h_host(c, d) = cell_extents[c * dim + d];
    Kokkos::deep_copy(h, h_host);
    return h;
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::fill_axis_aligned_cell_data()
  {
    using MemSpace  = MemorySpace::Default::kokkos_space;
    using ExecSpace = MemSpace::execution_space;

    const auto h = cell_extents_on_device();

    Kokkos::View<double *, MemSpace> weights(Kokkos::view_alloc("dg_cell_weights",
                                                                Kokkos::WithoutInitializing),
                                             n_q_points);
    {
      const Quadrature<dim> quadrature(*quadrature_1d);
      auto                  weights_host = Kokkos::create_mirror_view(weights);
      for (unsigned int q = 0; q < n_q_points; ++q)
        weights_host(q) = quadrature.weight(q);
      Kokkos::deep_copy(weights, weights_host);
    }

    // J = P diag(h), J^{-1} J^{-T} = diag(h)^{-2}, JxW = |K| w_q; the
    // operations of the FEValues path with J^{-1} = diag(1/h)
    constexpr unsigned int nq                   = n_q_points;
    constexpr int          symmetric_tensor_dim = (dim * (dim + 1)) / 2;

    const auto geometry = geometric_transformation_symmetric_cell;
    Kokkos::parallel_for(
      "LaplaceOperatorDG::axis_aligned_cells",
      Kokkos::RangePolicy<ExecSpace>(0, n_owned_cells),
      KOKKOS_LAMBDA(const int c) {
        double cell_measure = 1.;
        for (unsigned int d = 0; d < dim; ++d)
          cell_measure *= h(c, d);

        // (J^{-1} J^{-T})_{d1 d2}, summed in the order of the FEValues path
        Number g[symmetric_tensor_dim];
        int    idx = 0;
        for (unsigned int d1 = 0; d1 < dim; ++d1)
          for (unsigned int d2 = d1; d2 < dim; ++d2)
            {
              Number sum = 0;
              for (unsigned int k = 0; k < dim; ++k)
                sum += (k == d1 ? 1. / h(c, d1) : 0.) * (k == d2 ? 1. / h(c, d2) : 0.);
              g[idx++] = sum;
            }

        const std::size_t base = std::size_t(c) * symmetric_tensor_dim * nq;
        for (unsigned int q = 0; q < nq; ++q)
          {
            const double jxw = cell_measure * weights(q);
            for (int i = 0; i < symmetric_tensor_dim; ++i)
              geometry(base + i * nq + q) = jxw * g[i];
          }
      });
    Kokkos::fence();
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::fill_axis_aligned_face_data()
  {
    using MemSpace  = MemorySpace::Default::kokkos_space;
    using ExecSpace = MemSpace::execution_space;

    const auto h = cell_extents_on_device();

    // face quadrature weights in the kernels' point order, per normal direction
    Kokkos::View<double **, MemSpace> weights(
      Kokkos::view_alloc("dg_face_weights", Kokkos::WithoutInitializing), dim, n_q_points_face);
    {
      const Quadrature<dim - 1> face_quadrature(*quadrature_1d);
      auto                      weights_host = Kokkos::create_mirror_view(weights);
      for (unsigned int a = 0; a < dim; ++a)
        for (unsigned int q = 0; q < n_q_points_face; ++q)
          weights_host(a, kernel_face_q(2 * a, q)) = face_quadrature.weight(q);
      Kokkos::deep_copy(weights, weights_host);
    }

    // J^{-1} n = +-1/h_a e_a with n the outward normal of face f, a = f/2,
    // |F| = prod_{d != a} h_d, penalty extent h_a
    constexpr unsigned int n_qf          = n_q_points_face;
    const double           penalty_scale = fe_degree * (fe_degree + 1.) * 0.5;

    const auto inner_info = face_info[0];
    const auto inner_jxn  = jacobians_times_normal_inner_face;
    const auto inner_jxw  = jxw_inner_face;
    const auto inner_pen  = penalty_parameters_inner_face;
    Kokkos::parallel_for(
      "LaplaceOperatorDG::axis_aligned_inner_faces",
      Kokkos::RangePolicy<ExecSpace>(0, face_info_cpu[0].size()),
      KOKKOS_LAMBDA(const int f) {
        const unsigned int c_m = inner_info(f, 0);
        const unsigned int c_p = inner_info(f, 1);
        const unsigned int a_m = inner_info(f, 2) / 2;
        const unsigned int a_p = inner_info(f, 3) / 2;

        double face_measure = 1.;
        for (unsigned int d = 0; d < dim; ++d)
          if (d != a_m)
            face_measure *= h(c_m, d);

        // the plus side uses n_minus = -n_plus
        const double n_m = (inner_info(f, 2) % 2 == 0 ? -1. : 1.) / h(c_m, a_m);
        const double n_p = -((inner_info(f, 3) % 2 == 0 ? -1. : 1.) / h(c_p, a_p));

        inner_pen(f) = penalty_scale * (1. / h(c_m, a_m) + 1. / h(c_p, a_p));

        for (unsigned int q = 0; q < n_qf; ++q)
          {
            const std::size_t i = std::size_t(f) * n_qf + q;
            inner_jxw(i, 0)     = face_measure * weights(a_m, q);
            inner_jxw(i, 1)     = face_measure * weights(a_m, q);
            for (unsigned int d = 0; d < dim; ++d)
              {
                const std::size_t j = (std::size_t(f) * dim + d) * n_qf + q;
                inner_jxn(j, 0)     = d == a_m ? n_m : 0.;
                inner_jxn(j, 1)     = d == a_p ? n_p : 0.;
              }
          }
      });

    const auto boundary_info = face_info[1];
    const auto boundary_jxn  = jacobians_times_normal_boundary_face;
    const auto boundary_jxw  = jxw_boundary_face;
    const auto boundary_pen  = penalty_parameters_boundary_face;
    Kokkos::parallel_for(
      "LaplaceOperatorDG::axis_aligned_boundary_faces",
      Kokkos::RangePolicy<ExecSpace>(0, face_info_cpu[1].size()),
      KOKKOS_LAMBDA(const int f) {
        const unsigned int c = boundary_info(f, 0);
        const unsigned int a = boundary_info(f, 2) / 2;

        double face_measure = 1.;
        for (unsigned int d = 0; d < dim; ++d)
          if (d != a)
            face_measure *= h(c, d);

        const double n = (boundary_info(f, 2) % 2 == 0 ? -1. : 1.) / h(c, a);

        boundary_pen(f) = penalty_scale * (1. / h(c, a) + 1. / h(c, a));

        for (unsigned int q = 0; q < n_qf; ++q)
          {
            boundary_jxw(std::size_t(f) * n_qf + q) = face_measure * weights(a, q);
            for (unsigned int d = 0; d < dim; ++d)
              boundary_jxn((std::size_t(f) * dim + d) * n_qf + q) = d == a ? n : 0.;
          }
      });
    Kokkos::fence();

    cell_extents.clear();
    cell_extents.shrink_to_fit();
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  Tensor<1, dim>
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::reference_extents(
    const typename Triangulation<dim>::cell_iterator &cell)
  {
    Tensor<1, dim> h;
    for (unsigned int d = 0; d < dim; ++d)
      h[d] = (cell->vertex(1u << d) - cell->vertex(0)).norm();

#ifdef DEBUG
    // edges along the axes, vertex v = vertex 0 + the edges of its bits
    for (unsigned int d = 0; d < dim; ++d)
      {
        const Tensor<1, dim> edge      = cell->vertex(1u << d) - cell->vertex(0);
        unsigned int         n_nonzero = 0;
        for (unsigned int e = 0; e < dim; ++e)
          n_nonzero += std::abs(edge[e]) > 1e-12 * h[d];
        Assert(n_nonzero == 1, ExcMessage("Cell is not axis-aligned."));
      }
    for (const unsigned int v : cell->vertex_indices())
      {
        Point<dim> p = cell->vertex(0);
        for (unsigned int d = 0; d < dim; ++d)
          if (v & (1u << d))
            p += cell->vertex(1u << d) - cell->vertex(0);
        Assert(p.distance(cell->vertex(v)) <= 1e-12 * h.norm(),
               ExcMessage("Cell is not axis-aligned."));
      }
#endif

    return h;
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::Tvmult(
    LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>       &dst,
    const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &src) const
  {
    AssertDimension(dst.size(), src.size());
    Assert(!partitioner || dst.get_partitioner() == partitioner,
           ExcMessage("Vector is not correctly initialized."));
    Assert(!partitioner || src.get_partitioner() == partitioner,
           ExcMessage("Vector is not correctly initialized."));

    vmult(dst, src);
  }


  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::initialize_dof_vector(
    LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &vec) const
  {
    if (partitioner)
      vec.reinit(partitioner);
    else
      vec.reinit(dof_handler->n_dofs());
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  const DoFHandler<dim> &
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::get_dof_handler() const
  {
    return *dof_handler;
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  const typename OperatorInfoBase<dim>::ColoredGraph &
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::get_colored_graph() const
  {
    return colored_graph;
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  bool
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::use_overlap_communication_computation()
    const
  {
    return overlap_communication_computation;
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::set_overlap_in_vmult(
    const bool overlap)
  {
    overlap_in_vmult = overlap;
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  bool
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::get_overlap_in_vmult() const
  {
    return overlap_in_vmult;
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::set_cell_centric(
    const bool         cell_centric,
    const unsigned int n_cells_per_batch,
    const unsigned int threads_per_cell)
  {
    if (cell_centric)
      {
        AssertThrow(dim == 3 && fe_degree + 1 <= n_q_points_1d,
                    ExcMessage("The cell-centric vmult needs dim == 3 and "
                               "n_q_points_1d >= fe_degree + 1."));
        for (const auto &faces : face_info_cpu)
          for (const auto &info : faces)
            AssertThrow(info[4] == 0,
                        ExcMessage("The cell-centric vmult needs faces in standard "
                                   "orientation."));
        setup_cell_faces();
      }
    this->cell_centric                   = cell_centric;
    this->cell_centric_n_cells_per_batch = n_cells_per_batch;
    this->cell_centric_threads_per_cell  = threads_per_cell;
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  bool
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::get_cell_centric() const
  {
    return cell_centric;
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::setup_block_jacobi()
  {
    AssertThrow(dim == 3, ExcMessage("The block Jacobi is only implemented for dim == 3"));
    AssertThrow(axis_aligned_cells,
                ExcMessage("The block Jacobi needs AdditionalData::axis_aligned_cells"));

    constexpr unsigned int nm = fe_degree + 1;
    constexpr unsigned int nq = n_q_points_1d;

    // 1D shape functions at the quadrature points, values and derivatives
    // on the unit interval, as in the kernels
    const dealii::internal::MatrixFreeFunctions::ShapeInfo<double> shape_info(
      *quadrature_1d, dof_handler->get_fe());
    const auto &shape = shape_info.get_shape_data();

    // traces on the left (0) and right (1) end: value and derivative, via
    // the Lagrange basis in the quadrature points as interpolate_quad_to_boundary
    std::array<std::array<double, nm>, 2> trace_value, trace_derivative;
    {
      const std::vector<Polynomials::Polynomial<double>> basis =
        Polynomials::generate_complete_Lagrange_basis(quadrature_1d->get_points());
      std::vector<double> val_and_der(2);
      for (unsigned int side = 0; side < 2; ++side)
        for (unsigned int i = 0; i < nm; ++i)
          {
            double value = 0, derivative = 0;
            for (unsigned int q = 0; q < nq; ++q)
              {
                basis[q].value(double(side), val_and_der);
                value += shape.shape_values[i * nq + q] * val_and_der[0];
                derivative += shape.shape_values[i * nq + q] * val_and_der[1];
              }
            trace_value[side][i]      = value;
            trace_derivative[side][i] = derivative;
          }
    }

    // 1D mass and stiffness matrices on the unit interval
    std::array<double, nm * nm> mass_ref, stiffness_ref;
    for (unsigned int i = 0; i < nm; ++i)
      for (unsigned int j = 0; j < nm; ++j)
        {
          double m = 0, k = 0;
          for (unsigned int q = 0; q < nq; ++q)
            {
              const double w = quadrature_1d->weight(q);
              m += w * shape.shape_values[i * nq + q] * shape.shape_values[j * nq + q];
              k += w * shape.shape_gradients[i * nq + q] * shape.shape_gradients[j * nq + q];
            }
          mass_ref[i * nm + j]      = m;
          stiffness_ref[i * nm + j] = k;
        }

    // penalty parameters of the operator, and the faces of each cell: kind 0
    // without face terms, 1 interior face (also to other ranks), 2 Dirichlet
    const auto penalty_inner =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), penalty_parameters_inner_face);
    const auto penalty_boundary =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), penalty_parameters_boundary_face);
    std::vector<std::array<std::pair<int, double>, 2 * dim>> faces(n_owned_cells);
    for (auto &cell_faces_of : faces)
      cell_faces_of.fill({-1, 0.});
    for (unsigned int i = 0; i < face_info_cpu[0].size(); ++i)
      {
        const auto &info = face_info_cpu[0][i];
        faces[info[0]][info[2]] = {1, penalty_inner(i)};
        if (info[1] < n_owned_cells)
          faces[info[1]][info[3]] = {1, penalty_inner(i)};
      }
    for (unsigned int i = 0; i < face_info_cpu[1].size(); ++i)
      {
        const auto &info        = face_info_cpu[1][i];
        faces[info[0]][info[2]] = {info[3] == 0 ? 2 : 0, penalty_boundary(i)};
      }

    // the distinct 1D problems (h, kind and penalty on both sides)
    using Key = std::tuple<double, int, double, int, double>;
    std::map<Key, unsigned int> problems;
    std::vector<double>         eigenvectors_all, eigenvalues_all;

    block_jacobi_data.index = Kokkos::View<unsigned int **, MemorySpace::Default::kokkos_space>(
      Kokkos::view_alloc("block_jacobi_index", Kokkos::WithoutInitializing), dim, n_owned_cells);
    auto index_host = Kokkos::create_mirror_view(block_jacobi_data.index);

    const auto &triangulation = dof_handler->get_triangulation();
    for (unsigned int c = 0; c < n_owned_cells; ++c)
      {
        const Tensor<1, dim> h =
          reference_extents(typename Triangulation<dim>::cell_iterator(&triangulation,
                                                                       cell_local_info[c].first,
                                                                       cell_local_info[c].second));
        for (unsigned int d = 0; d < dim; ++d)
          {
            const auto &[kind_0, sigma_0] = faces[c][2 * d];
            const auto &[kind_1, sigma_1] = faces[c][2 * d + 1];
            AssertThrow(kind_0 >= 0 && kind_1 >= 0, ExcInternalError());
            const Key key{h[d],
                          kind_0,
                          kind_0 > 0 ? sigma_0 : 0.,
                          kind_1,
                          kind_1 > 0 ? sigma_1 : 0.};

            const auto [it, inserted] = problems.try_emplace(key, problems.size());
            index_host(d, c)          = it->second;
            if (!inserted)
              continue;

            std::array<double, nm * nm> mass, laplace;
            for (unsigned int i = 0; i < nm * nm; ++i)
              {
                mass[i]    = h[d] * mass_ref[i];
                laplace[i] = stiffness_ref[i] / h[d];
              }
            for (unsigned int side = 0; side < 2; ++side)
              {
                const auto &[kind, sigma] = faces[c][2 * d + side];
                if (kind == 0)
                  continue;
                // interior: sigma u v - 1/2 (du/dn v + u dv/dn), Dirichlet
                // with the mirror value -u: 2 sigma u v - (du/dn v + u dv/dn)
                const double factor    = kind == 2 ? 2. : 1.;
                const double normal    = (side == 1 ? 1. : -1.) / h[d];
                const double avg_scale = 0.5 * factor * normal;
                for (unsigned int i = 0; i < nm; ++i)
                  for (unsigned int j = 0; j < nm; ++j)
                    laplace[i * nm + j] +=
                      factor * sigma * trace_value[side][i] * trace_value[side][j] -
                      avg_scale * (trace_derivative[side][i] * trace_value[side][j] +
                                   trace_value[side][i] * trace_derivative[side][j]);
              }

            std::array<double, nm * nm> vectors;
            std::array<double, nm>      values;
            dealii::internal::TensorProductMatrixSymmetricSum::spectral_assembly<double>(
              mass.data(), laplace.data(), nm, nm, values.data(), vectors.data());

            // S^T M S = I and S^T L S = Lambda with S(i, a) = vectors[i * nm + a]
            for (unsigned int a = 0; a < nm; ++a)
              for (unsigned int b = 0; b < nm; ++b)
                {
                  double sms = 0, sls = 0;
                  for (unsigned int i = 0; i < nm; ++i)
                    for (unsigned int j = 0; j < nm; ++j)
                      {
                        sms += vectors[i * nm + a] * mass[i * nm + j] * vectors[j * nm + b];
                        sls += vectors[i * nm + a] * laplace[i * nm + j] * vectors[j * nm + b];
                      }
                  AssertThrow(std::abs(sms - (a == b ? 1. : 0.)) < 1e-8 &&
                                std::abs(sls - (a == b ? values[a] : 0.)) <
                                  1e-8 * std::abs(values[nm - 1]),
                              ExcMessage("Unexpected layout of the generalized eigenvectors"));
                }

            eigenvectors_all.insert(eigenvectors_all.end(), vectors.begin(), vectors.end());
            eigenvalues_all.insert(eigenvalues_all.end(), values.begin(), values.end());
          }
      }

    const auto to_device = [](const std::vector<double> &data, const std::string &name)
    {
      Kokkos::View<Number *, MemorySpace::Default::kokkos_space> view(
        Kokkos::view_alloc(name, Kokkos::WithoutInitializing), data.size());
      auto host = Kokkos::create_mirror_view(view);
      for (std::size_t i = 0; i < data.size(); ++i)
        host(i) = data[i];
      Kokkos::deep_copy(view, host);
      return view;
    };
    block_jacobi_data.eigenvectors = to_device(eigenvectors_all, "block_jacobi_eigenvectors");
    block_jacobi_data.eigenvalues  = to_device(eigenvalues_all, "block_jacobi_eigenvalues");
    Kokkos::deep_copy(block_jacobi_data.index, index_host);
    Kokkos::fence();

    block_jacobi_ready = true;
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  bool
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::supports_block_jacobi() const
  {
    return block_jacobi_ready;
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  unsigned int
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::n_block_jacobi_problems() const
  {
    return block_jacobi_data.eigenvalues.extent(0) / (fe_degree + 1);
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::apply_block_jacobi(
    LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>       &dst,
    const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &src) const
  {
    AssertThrow(block_jacobi_ready, ExcMessage("Call setup_block_jacobi() first"));
    if constexpr (dim == 3)
      {
        DeviceVector<Number> src_device(src.get_values(), mpi_local_size(src)),
          dst_device(dst.get_values(), mpi_local_size(dst));
        BK3::DG::apply_block_jacobi<fe_degree + 1, Number>(src_device,
                                                           dst_device,
                                                           dof_indices,
                                                           cell_dofs_contiguous,
                                                           block_jacobi_data,
                                                           n_owned_cells);
      }
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  double
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::check_block_jacobi() const
  {
    using VectorType = LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>;

    // cells without common faces and without faces to other ranks
    std::vector<char> selected(n_owned_cells, 1);
    {
      std::vector<std::vector<unsigned int>> neighbors(n_owned_cells);
      for (const auto &info : face_info_cpu[0])
        if (info[1] < n_owned_cells)
          {
            neighbors[info[0]].push_back(info[1]);
            neighbors[info[1]].push_back(info[0]);
          }
        else
          selected[info[0]] = 0;
      std::vector<char> blocked(n_owned_cells, 0);
      for (unsigned int c = 0; c < n_owned_cells; ++c)
        {
          if (!selected[c] || blocked[c])
            {
              selected[c] = 0;
              continue;
            }
          for (const unsigned int n : neighbors[c])
            blocked[n] = 1;
        }
    }

    VectorType r, z, y, mask;
    initialize_dof_vector(r);
    z.reinit(r);
    y.reinit(r);
    mask.reinit(r);

    // mask and random right-hand side on the owned DoFs, by the DoFs of
    // the cells (mpi-local indices)
    {
      const auto dofs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dof_indices);
      const std::size_t n_local = r.locally_owned_size();
      Kokkos::View<Number *, Kokkos::HostSpace> mask_host("mask", n_local), r_host("r", n_local);
      std::mt19937                           gen(13);
      std::uniform_real_distribution<double> dist(-1., 1.);
      for (std::size_t i = 0; i < n_local; ++i)
        r_host(i) = dist(gen);
      constexpr unsigned int dofs_per_cell = Utilities::pow(fe_degree + 1, dim);
      for (unsigned int c = 0; c < n_owned_cells; ++c)
        if (selected[c])
          for (unsigned int i = 0; i < dofs_per_cell; ++i)
            {
              const unsigned int dof =
                cell_dofs_contiguous ? dofs(0, c) + i : dofs(i, c);
              if (dof < n_local)
                mask_host(dof) = 1;
            }
      Kokkos::View<Number *, MemorySpace::Default::kokkos_space, Kokkos::MemoryUnmanaged>
        mask_device(mask.get_values(), n_local), r_device(r.get_values(), n_local);
      Kokkos::deep_copy(mask_device, mask_host);
      Kokkos::deep_copy(r_device, r_host);
      Kokkos::fence();
    }

    apply_block_jacobi(z, r);
    z.scale(mask);
    vmult(y, z);
    y -= r;
    y.scale(mask);
    r.scale(mask);
    // no cell selected (e.g. all cells with faces to other ranks): no test
    const double norm = r.l2_norm();
    return norm > 0. ? y.l2_norm() / norm : 0.;
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::setup_residual_restriction(
    const OperatorInfoBase<dim>     &op_coarse,
    const AffineConstraints<Number> &constraints_coarse,
    const bool                       colored)
  {
    AssertThrow(cell_centric,
                ExcMessage("The fused residual restriction needs set_cell_centric() first"));

    const DoFHandler<dim> &dof_handler_coarse = op_coarse.get_dof_handler();
    const auto            &fe_coarse          = dof_handler_coarse.get_fe();
    constexpr unsigned int dofs_per_cell      = Utilities::pow(fe_degree + 1, dim);
    AssertThrow(fe_coarse.n_dofs_per_cell() == dofs_per_cell && fe_coarse.degree == fe_degree,
                ExcMessage("The fused restriction needs a continuous space of the same degree"));
    AssertThrow(&dof_handler_coarse.get_triangulation() == &dof_handler->get_triangulation(),
                ExcMessage("The coarse space must live on the same triangulation"));

    std::vector<unsigned int> lexicographic;
    {
      const Quadrature<1> dummy_quadrature(std::vector<Point<1>>(1, Point<1>()));
      dealii::internal::MatrixFreeFunctions::ShapeInfo<double> shape_info;
      shape_info.reinit(dummy_quadrature, fe_coarse, 0);
      lexicographic = shape_info.lexicographic_numbering;
    }

    const auto &partitioner_coarse = op_coarse.get_vector_partitioner();

    restriction_coarse_dofs = Kokkos::View<unsigned int **, MemorySpace::Default::kokkos_space>(
      Kokkos::view_alloc("restriction_coarse_dofs", Kokkos::WithoutInitializing),
      dofs_per_cell,
      n_owned_cells);
    auto coarse_host = Kokkos::create_mirror_view(restriction_coarse_dofs);

    // vertex DoFs of the cells, for the coloring
    std::vector<std::array<types::global_dof_index, 1 << dim>> corners(n_owned_cells);

    std::vector<types::global_dof_index> indices(dofs_per_cell);
    const auto &triangulation = dof_handler->get_triangulation();
    for (unsigned int c = 0; c < n_owned_cells; ++c)
      {
        const typename DoFHandler<dim>::cell_iterator cell(&triangulation,
                                                           cell_local_info[c].first,
                                                           cell_local_info[c].second,
                                                           &dof_handler_coarse);
        cell->get_dof_indices(indices);
        for (unsigned int i = 0; i < dofs_per_cell; ++i)
          {
            const types::global_dof_index index = indices[lexicographic[i]];
            coarse_host(i, c) =
              constraints_coarse.is_constrained(index) ?
                numbers::invalid_unsigned_int :
                (partitioner_coarse ? partitioner_coarse->global_to_local(index) : index);
          }
        for (unsigned int v = 0; v < (1u << dim); ++v)
          {
            unsigned int i = 0, stride = 1;
            for (unsigned int d = 0; d < dim; ++d, stride *= fe_degree + 1)
              if (v & (1u << d))
                i += fe_degree * stride;
            corners[c][v] = indices[lexicographic[i]];
          }
      }
    Kokkos::deep_copy(restriction_coarse_dofs, coarse_host);

    // cells sharing no vertex get the same color (greedy, at most 64 colors),
    // the cells of a color are added without atomics; one color with atomics
    std::vector<unsigned int> color(n_owned_cells, 0);
    unsigned int              n_colors = 1;
    if (colored)
      {
        std::map<types::global_dof_index, std::uint64_t> used;
        for (unsigned int c = 0; c < n_owned_cells; ++c)
          {
            std::uint64_t mask = 0;
            for (const auto v : corners[c])
              mask |= used[v];
            unsigned int col = 0;
            while (col < 64 && (mask & (std::uint64_t(1) << col)))
              ++col;
            AssertThrow(col < 64, ExcMessage("Too many colors"));
            color[c] = col;
            n_colors = std::max(n_colors, col + 1);
            for (const auto v : corners[c])
              used[v] |= std::uint64_t(1) << col;
          }
      }

    restriction_color_offsets.assign(n_colors + 1, 0);
    for (unsigned int c = 0; c < n_owned_cells; ++c)
      ++restriction_color_offsets[color[c] + 1];
    for (unsigned int k = 0; k < n_colors; ++k)
      restriction_color_offsets[k + 1] += restriction_color_offsets[k];

    // within a color, the order of cell_list (cells without faces to other
    // ranks first)
    const auto cell_list_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), cell_list);
    std::vector<unsigned int> position(restriction_color_offsets.begin(),
                                       restriction_color_offsets.end() - 1);
    restriction_cell_list = Kokkos::View<unsigned int *, MemorySpace::Default::kokkos_space>(
      Kokkos::view_alloc("restriction_cell_list", Kokkos::WithoutInitializing), n_owned_cells);
    auto list_host = Kokkos::create_mirror_view(restriction_cell_list);
    for (unsigned int i = 0; i < n_owned_cells; ++i)
      {
        const unsigned int c                = cell_list_host(i);
        list_host(position[color[c]]++) = c;
      }
    Kokkos::deep_copy(restriction_cell_list, list_host);
    Kokkos::fence();

    restriction_colored = colored;
    restriction_ready   = true;
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  bool
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::supports_residual_restriction() const
  {
    return restriction_ready && cell_centric;
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  unsigned int
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::n_restriction_colors() const
  {
    return restriction_color_offsets.empty() ? 0 : restriction_color_offsets.size() - 1;
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::vmult_residual_and_restrict(
    LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>       &coarse,
    const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &rhs,
    const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &solution) const
  {
    AssertThrow(supports_residual_restriction(),
                ExcMessage("Call setup_residual_restriction() first"));

    if constexpr (dim == 3 && fe_degree + 1 <= n_q_points_1d)
      {
        constexpr int nm = fe_degree + 1;

        DeviceVector<Number> src_device(solution.get_values(), mpi_local_size(solution));

        // traces of the faces to other ranks, as in vmult_impl()
        const bool exchange = send_faces.extent(0) > 0;
        if (exchange)
          {
            BK3::DG::compute_face_traces<dim, nm, n_q_points_1d, Number>(
              shape_data.shape_values,
              interpolate_quad_to_boundary,
              src_device,
              dof_indices,
              send_faces,
              trace_send_buffer,
              cell_dofs_contiguous);
            post_face_trace_messages();
            exchange_face_traces_finish(/*unpack*/ false);
          }

        constexpr int bytes_per_cell =
          BK3::DG::cell_centric_scratch_per_cell<nm, n_q_points_1d>() * sizeof(Number);
        constexpr int bytes_shared =
          BK3::DG::cell_centric_scratch_shared<nm, n_q_points_1d>() * sizeof(Number);
        const unsigned int batch   = cell_centric_n_cells_per_batch > 0 ?
                                       cell_centric_n_cells_per_batch :
                                       std::max(1, (32768 - bytes_shared) / bytes_per_cell);
        const unsigned int threads = cell_centric_threads_per_cell > 0 ?
                                       cell_centric_threads_per_cell :
                                       n_q_points_1d * n_q_points_1d;

        BK3::DG::ResidualRestriction<Number> restriction;
        restriction.rhs         = rhs.get_values();
        restriction.coarse      = coarse.get_values();
        restriction.coarse_dofs = restriction_coarse_dofs;
        restriction.atomic      = !restriction_colored;

        // the colors one after the other (same execution space instance)
        const unsigned int n_colors = n_restriction_colors();
        for (unsigned int k = 0; k < n_colors; ++k)
          BK3::DG::compute_cell_centric<dim, nm, n_q_points_1d, Number, false, true>(
            shape_data.shape_values,
            shape_data.shape_gradients_collocation,
            geometric_transformation_symmetric_cell,
            src_device,
            src_device, // not written
            interpolate_quad_to_boundary,
            dof_indices,
            cell_faces,
            jacobians_times_normal_inner_face,
            jxw_inner_face,
            penalty_parameters_inner_face,
            jacobians_times_normal_boundary_face,
            jxw_boundary_face,
            penalty_parameters_boundary_face,
            trace_receive_buffer,
            restriction_cell_list,
            restriction_color_offsets[k],
            restriction_color_offsets[k + 1] - restriction_color_offsets[k],
            batch,
            threads,
            cell_dofs_contiguous,
            /*fence*/ k + 1 == n_colors,
            {},
            restriction);
        if (n_colors == 0)
          Kokkos::fence();
      }

    coarse.compress(VectorOperation::add);
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  bool
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::supports_vmult_chebyshev_update() const
  {
    if constexpr (dim == 3 && fe_degree + 1 <= n_q_points_1d)
      return cell_centric && owned_constrained_dofs.extent(0) == 0;
    else
      return false;
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::vmult_chebyshev_update(
    LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>       &x_old,
    const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &x,
    const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &rhs,
    const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> *diagonal_inverse,
    const Number                                                            factor1,
    const Number                                                            factor2,
    const bool                                                              use_old) const
  {
    AssertThrow(supports_vmult_chebyshev_update(), ExcNotImplemented());
    AssertThrow(diagonal_inverse != nullptr || block_jacobi_ready,
                ExcMessage("Block Jacobi requested but not set up"));
    Assert(&x_old != &x, ExcMessage("x_old and x must be different vectors"));

    BK3::DG::ChebyshevUpdate<Number> cheby;
    cheby.rhs = rhs.get_values();
    if (diagonal_inverse != nullptr)
      cheby.diagonal_inverse = diagonal_inverse->get_values();
    else
      {
        cheby.use_block_jacobi = true;
        cheby.block_jacobi     = block_jacobi_data;
      }
    cheby.factor1          = factor1;
    cheby.factor2          = factor2;
    cheby.use_old          = use_old;
    vmult_impl<false>(x_old, x, true, true, cheby);
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::setup_cell_faces()
  {
    constexpr unsigned int invalid = numbers::invalid_unsigned_int;

    cell_faces = BK3::DG::CellFaceView(Kokkos::view_alloc("cell_faces",
                                                          Kokkos::WithoutInitializing),
                                       3,
                                       2 * dim,
                                       n_owned_cells);
    auto cell_faces_host = Kokkos::create_mirror_view(cell_faces);
    for (unsigned int c = 0; c < n_owned_cells; ++c)
      for (unsigned int f = 0; f < 2 * dim; ++f)
        for (unsigned int k = 0; k < 3; ++k)
          cell_faces_host(k, f, c) = invalid;

    const auto set = [&](const unsigned int cell,
                         const unsigned int face_no,
                         const unsigned int entry_0,
                         const unsigned int entry_1)
    {
      AssertThrow(cell < n_owned_cells && face_no < 2 * dim, ExcInternalError());
      AssertThrow(cell_faces_host(0, face_no, cell) == invalid,
                  ExcMessage("Face of a cell found twice"));
      cell_faces_host(0, face_no, cell) = entry_0;
      cell_faces_host(1, face_no, cell) = entry_1;
    };

    // inner faces: (face << 2) | side, neighbor (cell << 3) | face number
    for (unsigned int i = 0; i < face_info_cpu[0].size(); ++i)
      {
        const auto &info = face_info_cpu[0][i];
        AssertThrow(i < (1u << 29) && info[0] < (1u << 28) && info[1] < (1u << 28),
                    ExcMessage("Too many cells or faces for the cell-centric face table"));
        set(info[0], info[2], (i << 2) | 0u, (info[1] << 3) | info[3]);
        if (info[1] < n_owned_cells)
          set(info[1], info[3], (i << 2) | 1u, (info[0] << 3) | info[2]);
      }
    // boundary faces: (face << 2) | 2, boundary id
    for (unsigned int i = 0; i < face_info_cpu[1].size(); ++i)
      {
        const auto &info = face_info_cpu[1][i];
        set(info[0], info[2], (i << 2) | 2u, info[3]);
      }

    for (unsigned int c = 0; c < n_owned_cells; ++c)
      for (unsigned int f = 0; f < 2 * dim; ++f)
        AssertThrow(cell_faces_host(0, f, c) != invalid,
                    ExcMessage("Face of a cell without inner or boundary face entry"));

    // faces to ghost cells: block of the ghost's trace in the receive buffer,
    // receive_faces(block) = (ghost cell, ghost face)
    {
      std::map<std::pair<unsigned int, unsigned int>, std::pair<unsigned int, unsigned int>>
        owned_side;
      for (const auto &info : face_info_cpu[0])
        if (info[1] >= n_owned_cells)
          owned_side[{info[1], info[3]}] = {info[0], info[2]};

      const auto receive_faces_host =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), receive_faces);
      AssertThrow(receive_faces_host.extent(0) == owned_side.size(), ExcInternalError());
      for (unsigned int b = 0; b < receive_faces_host.extent(0); ++b)
        {
          const auto it = owned_side.find({receive_faces_host(b, 0), receive_faces_host(b, 1)});
          AssertThrow(it != owned_side.end(), ExcInternalError());
          AssertThrow(cell_faces_host(2, it->second.second, it->second.first) == invalid,
                      ExcInternalError());
          cell_faces_host(2, it->second.second, it->second.first) = b;
        }
    }

    // interior cells first
    {
      std::vector<unsigned int> interior, at_rank_boundary;
      for (unsigned int c = 0; c < n_owned_cells; ++c)
        {
          bool remote = false;
          for (unsigned int f = 0; f < 2 * dim; ++f)
            remote |= cell_faces_host(2, f, c) != invalid;
          (remote ? at_rank_boundary : interior).push_back(c);
        }
      n_interior_cells = interior.size();
      interior.insert(interior.end(), at_rank_boundary.begin(), at_rank_boundary.end());

      cell_list = Kokkos::View<unsigned int *, MemorySpace::Default::kokkos_space>(
        Kokkos::view_alloc("cell_list", Kokkos::WithoutInitializing), n_owned_cells);
      const auto cell_list_host = Kokkos::create_mirror_view(cell_list);
      for (unsigned int i = 0; i < n_owned_cells; ++i)
        cell_list_host(i) = interior[i];
      Kokkos::deep_copy(cell_list, cell_list_host);
    }

    Kokkos::deep_copy(cell_faces, cell_faces_host);
    Kokkos::fence();

    const auto dof_indices_host =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dof_indices);
    cell_dofs_contiguous = true;
    for (unsigned int c = 0; c < n_owned_cells && cell_dofs_contiguous; ++c)
      for (unsigned int i = 0; i < n_local_dofs; ++i)
        if (dof_indices_host(0, c) == numbers::invalid_unsigned_int ||
            dof_indices_host(i, c) != dof_indices_host(0, c) + i)
          {
            cell_dofs_contiguous = false;
            break;
          }
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  void
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::compute_diagonal()
  {
    this->inverse_diagonal_entries.reset(
      new DiagonalMatrix<LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>>());
    LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &inverse_diagonal =
      inverse_diagonal_entries->get_vector();
    initialize_dof_vector(inverse_diagonal);

    using Kernel   = DGDiagonal::SIPGDiagonalKernel<dim, fe_degree + 1, n_q_points_1d, Number>;
    using MemSpace = MemorySpace::Default::kokkos_space;

    Kernel kernel;

    {
      const dealii::internal::MatrixFreeFunctions::ShapeInfo<double> shape_info(
        *quadrature_1d, dof_handler->get_fe());
      const auto        &data = shape_info.get_shape_data();
      const unsigned int n    = fe_degree + 1;

      kernel.tables = Kokkos::View<Number *, MemSpace>("dg_diagonal_tables", 3 * n * n_q_points_1d);
      kernel.end_values = Kokkos::View<Number *, MemSpace>("dg_diagonal_end_values", 4 * n);
      auto tables_host  = Kokkos::create_mirror_view(kernel.tables);
      auto ends_host    = Kokkos::create_mirror_view(kernel.end_values);
      for (unsigned int i = 0; i < n * n_q_points_1d; ++i)
        {
          const double v                         = data.shape_values[i];
          const double g                         = data.shape_gradients[i];
          tables_host(i)                         = v * v;
          tables_host(n * n_q_points_1d + i)     = v * g;
          tables_host(2 * n * n_q_points_1d + i) = g * g;
        }
      for (unsigned int e = 0; e < 2; ++e)
        for (unsigned int k = 0; k < n; ++k)
          {
            ends_host(e * n + k)       = data.shape_data_on_face[e][k];
            ends_host((2 + e) * n + k) = data.shape_data_on_face[e][n + k];
          }
      Kokkos::deep_copy(kernel.tables, tables_host);
      Kokkos::deep_copy(kernel.end_values, ends_host);
    }

    // face index and kind per owned cell and face number, only for this call
    {
      kernel.cell_face_index =
        Kokkos::View<unsigned int **, MemSpace>(Kokkos::view_alloc("dg_diagonal_cell_face_index",
                                                                   Kokkos::WithoutInitializing),
                                                n_owned_cells,
                                                2 * dim);
      kernel.cell_face_kind =
        Kokkos::View<int **, MemSpace>(Kokkos::view_alloc("dg_diagonal_cell_face_kind",
                                                          Kokkos::WithoutInitializing),
                                       n_owned_cells,
                                       2 * dim);
      auto index_host = Kokkos::create_mirror_view(kernel.cell_face_index);
      auto kind_host  = Kokkos::create_mirror_view(kernel.cell_face_kind);
      Kokkos::deep_copy(kind_host, Kernel::no_face);

      for (unsigned int f = 0; f < face_info_cpu[0].size(); ++f)
        for (unsigned int side = 0; side < 2; ++side)
          {
            const unsigned int cell = face_info_cpu[0][f][side];
            if (cell < n_owned_cells)
              {
                index_host(cell, face_info_cpu[0][f][2 + side]) = f;
                kind_host(cell, face_info_cpu[0][f][2 + side]) =
                  (side == 0) ? Kernel::minus_side : Kernel::plus_side;
              }
          }
      // boundary id 0: Dirichlet, else Neumann without face terms (as the vmult)
      for (unsigned int f = 0; f < face_info_cpu[1].size(); ++f)
        if (face_info_cpu[1][f][3] == 0)
          {
            index_host(face_info_cpu[1][f][0], face_info_cpu[1][f][2]) = f;
            kind_host(face_info_cpu[1][f][0], face_info_cpu[1][f][2])  = Kernel::dirichlet;
          }
      Kokkos::deep_copy(kernel.cell_face_index, index_host);
      Kokkos::deep_copy(kernel.cell_face_kind, kind_host);
    }

    kernel.geometry         = geometric_transformation_symmetric_cell;
    kernel.dof_indices      = dof_indices;
    kernel.jac_x_n_inner    = jacobians_times_normal_inner_face;
    kernel.jxw_inner        = jxw_inner_face;
    kernel.penalty_inner    = penalty_parameters_inner_face;
    kernel.jac_x_n_boundary = jacobians_times_normal_boundary_face;
    kernel.jxw_boundary     = jxw_boundary_face;
    kernel.penalty_boundary = penalty_parameters_boundary_face;

    // 1 on constrained DoFs, which the kernel skips
    inverse_diagonal = 1.;
    kernel.diagonal  = Kokkos::View<Number *, MemSpace>(inverse_diagonal.get_values(),
                                                       inverse_diagonal.locally_owned_size());

    if (n_owned_cells > 0)
      Kokkos::parallel_for("LaplaceOperatorDG::compute_diagonal",
                           Kokkos::TeamPolicy<MemSpace::execution_space>(n_owned_cells,
                                                                         Kokkos::AUTO)
                             .set_scratch_size(0, Kokkos::PerTeam(Kernel::scratch_size())),
                           kernel);
    Kokkos::fence();

    Number *raw_diagonal = inverse_diagonal.get_values();

    Kokkos::parallel_for(
      inverse_diagonal.locally_owned_size(), KOKKOS_LAMBDA(int i) {
        Assert(raw_diagonal[i] > 0.,
               ExcMessage("No diagonal entry in a positive definite operator "
                          "should be zero"));
        raw_diagonal[i] = 1. / raw_diagonal[i];
      });
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  std::shared_ptr<DiagonalMatrix<LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>>>
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::get_matrix_diagonal_inverse() const
  {
    return inverse_diagonal_entries;
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  types::global_dof_index
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::m() const
  {
    return partitioner ? partitioner->size() : dof_handler->n_dofs();
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  types::global_dof_index
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::n() const
  {
    return m();
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  Number
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::el(
    const types::global_dof_index row,
    const types::global_dof_index col) const
  {
    (void)col;
    Assert(row == col, ExcNotImplemented());
    Assert(inverse_diagonal_entries.get() != nullptr && inverse_diagonal_entries->m() > 0,
           ExcNotInitialized());

    return 1.0 / (*inverse_diagonal_entries)(row, row);
  }

  template <int dim, int fe_degree, int n_q_points_1d, typename Number>
  const std::shared_ptr<const Utilities::MPI::Partitioner> &
  LaplaceOperatorDG<dim, fe_degree, n_q_points_1d, Number>::get_vector_partitioner() const
  {
    return partitioner;
  }

} // namespace Portable

DEAL_II_NAMESPACE_CLOSE

#endif