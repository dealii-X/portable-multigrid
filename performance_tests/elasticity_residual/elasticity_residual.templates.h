// Definition of run(): the timing of one (material, degree) combination.
// Included only by the generated instantiation translation units.

#ifndef elasticity_residual_templates_h
#define elasticity_residual_templates_h

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/function.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/timer.h>
#include <deal.II/base/utilities.h>

#include <deal.II/distributed/tria.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_q1.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_tools.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>

#include <deal.II/numerics/vector_tools.h>

#include <Kokkos_Core.hpp>

#ifdef KOKKOS_ENABLE_CUDA
#  include <cuda_runtime_api.h>
#endif

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "elasticity_residual.h"

using namespace dealii;

using VectorType = LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>;



// device memory in use on this rank, in GiB (0 without CUDA)
inline double
device_memory_used()
{
#ifdef KOKKOS_ENABLE_CUDA
  std::size_t free = 0, total = 0;
  cudaMemGetInfo(&free, &total);
  return (total - free) / double(1u << 30);
#else
  return 0.;
#endif
}



// u_c = 0.05 sin(2 x_(c+1) + x_(c+2)) prod_d sin^4(pi x_d / L_d), x relative
// to the lower corner of the box: the bubble keeps the jump to the zero
// boundary values small, |grad u| < 0.2, J > 0
template <int dim>
struct SmoothDisplacement : public Function<dim>
{
  SmoothDisplacement(const BoundingBox<dim> &box)
    : Function<dim>(dim)
    , box(box)
  {}

  double
  value(const Point<dim> &p_global, const unsigned int c) const override
  {
    const Point<dim> p(p_global - box.get_boundary_points().first);
    double           bubble = 1.;
    for (unsigned int d = 0; d < dim; ++d)
      bubble *= Utilities::fixed_power<4>(std::sin(numbers::PI * p[d] / box.side_length(d)));
    return 0.05 * bubble * std::sin(2. * p[(c + 1) % dim] + p[(c + 2) % dim]);
  }

  const BoundingBox<dim> box;
};



// the material without RecomputedLinearization
template <typename Material, typename = void>
struct Base
{
  using type = Material;
};

template <typename Material>
struct Base<Material, std::void_t<typename Material::BaseMaterial>>
{
  using type = typename Material::BaseMaterial;
};

template <typename Material>
constexpr bool recomputed = !std::is_same_v<typename Base<Material>::type, Material>;



// level of OgdenLinearization (1: grad u, .. 5: folded), 0 for other materials
template <typename Material>
struct OgdenLevel
{
  static constexpr int value = 0;
};

template <Portable::EigenSolver eigen_solver, Portable::OgdenLinearization linearization>
struct OgdenLevel<Portable::OgdenMaterial<3, Number, eigen_solver, linearization>>
{
  static constexpr int value = static_cast<int>(linearization) + 1;
};



template <typename Material>
Material
make_material()
{
  if constexpr (recomputed<Material>)
    {
      return Material(make_material<typename Base<Material>::type>());
    }
  else if constexpr (OgdenLevel<Material>::value > 0)
    {
      return Material{6.24, 16.714, 935., 4.456, 2.1e4};
    }
  else
    {
      return Material{1.7, 0.6};
    }
}



template <typename Material>
std::string
material_name()
{
  if constexpr (recomputed<Material>)
    {
      return material_name<typename Base<Material>::type>() + "0";
    }
  else if constexpr (std::is_same_v<Material, Portable::LinearElasticMaterial<3, Number>>)
    {
      return "linear";
    }
  else if constexpr (std::is_same_v<Material, MaterialOgdenJacobi>)
    {
      return "ogdenj";
    }
  else if constexpr (OgdenLevel<Material>::value == 1)
    {
      return "ogden";
    }
  else if constexpr (OgdenLevel<Material>::value > 1)
    {
      return "ogden" + std::to_string(OgdenLevel<Material>::value);
    }
  else
    {
      return "svk";
    }
}



template <int degree, typename Material>
int
run(const double       target_n_dofs,
    const int          n_repetitions,
    const unsigned int cells_per_batch,
    const std::string &mesh_file,
    const bool         operator_only)
{
  constexpr int  dim    = 3;
  constexpr bool linear = std::is_same_v<Material, Portable::LinearElasticMaterial<dim, Number>>;
  constexpr bool ogden  = OgdenLevel<typename Base<Material>::type>::value > 0;
  using Operator        = Portable::ElasticityOperator<dim, degree, Number, Material, degree + 1>;

  const MPI_Comm     comm = MPI_COMM_WORLD;
  ConditionalOStream pcout(std::cout, Utilities::MPI::this_mpi_process(comm) == 0);

  // 2^k cells with about 3 degree^3 dofs each
  const double              cells = target_n_dofs / (3. * degree * degree * degree);
  const int                 k     = std::max(3, static_cast<int>(std::round(std::log2(cells))));
  const int                 n_refinements = k / 3;
  std::vector<unsigned int> repetitions(dim, 1);
  for (int d = 0; d < k % 3; ++d)
    repetitions[d] = 2;

  Timer setup_timer;

  parallel::distributed::Triangulation<dim> tria(comm);
  BoundingBox<dim> box({Point<dim>(), Point<dim>(repetitions[0], repetitions[1], repetitions[2])});
  if (mesh_file.empty())
    {
      GridGenerator::subdivided_hyper_rectangle(tria,
                                                repetitions,
                                                box.get_boundary_points().first,
                                                box.get_boundary_points().second);
      tria.refine_global(n_refinements);
      GridTools::transform(
        [](const Point<dim> &p)
        {
          Point<dim> result = p;
          result[0] += 0.05 * std::sin(2. * p[1]) * p[2];
          result[1] += 0.05 * std::sin(3. * p[2]) * p[0];
          result[2] += 0.05 * std::sin(2. * p[0]) * p[1];
          return result;
        },
        tria);
    }
  else
    {
      GridIn<dim>   grid_in(tria);
      std::ifstream in(mesh_file);
      AssertThrow(in, ExcMessage("cannot open " + mesh_file));
      grid_in.read_msh(in);
      box = GridTools::compute_bounding_box(tria);
      // 0: the faces at x_min, 1: all other boundary faces
      const double tolerance = 1e-8 * box.side_length(0);
      for (const auto &cell : tria.active_cell_iterators())
        for (const auto &face : cell->face_iterators())
          if (face->at_boundary())
            face->set_boundary_id(
              std::abs(face->center()[0] - box.get_boundary_points().first[0]) < tolerance ? 0 : 1);
    }

  const FESystem<dim> fe(FE_Q<dim>{degree}, dim);
  DoFHandler<dim>     dof_handler(tria);
  dof_handler.distribute_dofs(fe);

  const IndexSet locally_relevant_dofs = DoFTools::extract_locally_relevant_dofs(dof_handler);
  AffineConstraints<Number> constraints(dof_handler.locally_owned_dofs(), locally_relevant_dofs);
  VectorTools::interpolate_boundary_values(
    MappingQ1<dim>(), dof_handler, 0, Functions::ZeroFunction<dim, Number>(dim), constraints);
  constraints.close();

  const double   memory_before = device_memory_used();
  const Material material      = make_material<Material>();
  Operator       op(dof_handler, constraints, material, false, cells_per_batch);

  VectorType src, dst, dst_ref;
  op.initialize_dof_vector(src);
  op.initialize_dof_vector(dst);
  op.initialize_dof_vector(dst_ref);
  {
    LinearAlgebra::distributed::Vector<Number, MemorySpace::Host> host(src.get_partitioner());
    if (ogden)
      VectorTools::interpolate(MappingQ1<dim>(), dof_handler, SmoothDisplacement<dim>(box), host);
    else
      for (unsigned int i = 0; i < host.locally_owned_size(); ++i)
        host.local_element(i) = std::sin(0.001 * (host.get_partitioner()->local_to_global(i)));
    constraints.set_zero(host);
    src.import_elements(host, VectorOperation::insert);
    if (!linear && !ogden)
      src *= 0.05;
  }
  Kokkos::fence();
  const double setup_time    = setup_timer.wall_time();
  const double memory_after  = device_memory_used();
  const double memory_op_max = Utilities::MPI::max(memory_after - memory_before, comm);
  const double memory_max    = Utilities::MPI::max(memory_after, comm);

  const types::global_dof_index n_dofs = dof_handler.n_dofs();
  std::string mesh_description = mesh_file;
  if (mesh_file.empty())
    mesh_description = std::to_string(repetitions[0]) + "x" + std::to_string(repetitions[1]) + "x" +
                       std::to_string(repetitions[2]) + ", " + std::to_string(n_refinements) +
                       " refinements";
  pcout << material_name<Material>() << " degree=" << degree << " n_q_points_1d=" << degree + 1
        << " ranks=" << Utilities::MPI::n_mpi_processes(comm)
        << " cells=" << tria.n_global_active_cells() << " (" << mesh_description
        << ") dofs=" << n_dofs << std::endl
        << "  setup " << std::setprecision(3) << setup_time << " s, device memory per rank: max "
        << memory_max << " GiB, of which operator + vectors " << memory_op_max << " GiB ("
        << memory_op_max * (1u << 30) / (n_dofs / double(Utilities::MPI::n_mpi_processes(comm)))
        << " bytes/dof)" << std::endl;

  // the linearization data, allocated by the first evaluate_residual_and_linearize()
  if constexpr (!linear)
    {
      const double memory_before_state = device_memory_used();
      op.evaluate_residual_and_linearize(dst, src);
      Kokkos::fence();
      const double memory_state =
        Utilities::MPI::max(device_memory_used() - memory_before_state, comm);
      pcout << "  stored linearization data (" << Operator::n_linearization_components
            << " numbers per point) per rank: max " << memory_state << " GiB ("
            << memory_state * (1u << 30) / (n_dofs / double(Utilities::MPI::n_mpi_processes(comm)))
            << " bytes/dof)"
#ifdef PORTABLE_ELASTICITY_LINEARIZATION_SINGLE_PRECISION
            << ", single precision"
#endif
            << std::endl;
    }

  // the reference, released once it is timed
  using OperatorDealii =
    Portable::ElasticityOperatorDealii<dim, degree, Number, Material, degree + 1>;
  std::unique_ptr<const OperatorDealii> op_dealii;
  VectorType                            src_dealii, dst_dealii;
  if (!operator_only)
    {
      op_dealii = std::make_unique<const OperatorDealii>(dof_handler, constraints, material, false);
      op_dealii->initialize_dof_vector(src_dealii);
      op_dealii->initialize_dof_vector(dst_dealii);
      src_dealii.copy_locally_owned_data_from(src);
    }

  // new_reference: compare this and the following variants with this one
  struct Variant
  {
    std::string           name;
    unsigned int          batch;
    std::function<void()> vmult;
    bool                  new_reference = false;
  };
  std::vector<Variant> variants;
  if (!operator_only)
    variants.push_back({"vmult_dealii", 1, [&]() { op_dealii->vmult(dst_dealii, src_dealii); }});
  variants.insert(
    variants.end(),
    {{"vmult_batched", op.cells_per_batch_batched(), [&]() { op.vmult_batched(dst, src); }},
     {"vmult_fused", op.cells_per_batch_batched(), [&]() { op.vmult_fused(dst, src); }}});
  if (!operator_only)
    variants.insert(
      variants.end(),
      {{"vmult_benchmark", op.cells_per_batch_benchmark(), [&]() { op.vmult_benchmark(dst, src); }},
       {"vmult_bk3", op.cells_per_batch_bk3(), [&]() { op.vmult_bk3(dst, src); }},
       {"vmult_portable", op.cells_per_batch_portable(), [&]() { op.vmult_portable(dst, src); }}});
  if constexpr (!linear)
    variants.insert(
      variants.end(),
      {{"residual_linearize",
        op.cells_per_batch_batched(),
        [&]() { op.evaluate_residual_and_linearize(dst, src); }},
       {"residual_linearize_fused",
        op.cells_per_batch_batched(),
        [&]() { op.evaluate_residual_and_linearize_fused(dst, src); }},
       {"linearized",
        op.cells_per_batch_batched(),
        [&]() { op.vmult_linearized(dst, src, src); },
        true},
       {"linearized_fused",
        op.cells_per_batch_batched(),
        [&]() { op.vmult_linearized_fused(dst, src, src); }},
       // its own reference: checked against FEValues in tests/operators
       {"diagonal",
        op.cells_per_batch_batched(),
        [&]() { op.compute_linearized_diagonal(dst, src); },
        true}});

  double reference_norm = 0.;
  for (const auto &[name, batch, vmult, new_reference] : variants)
    {
      for (int r = 0; r < 2; ++r)
        vmult();
      Kokkos::fence();

      std::vector<double> times;
      for (int r = 0; r < n_repetitions; ++r)
        {
          Kokkos::fence();
          MPI_Barrier(comm);
          Timer timer;
          vmult();
          Kokkos::fence();
          times.push_back(Utilities::MPI::max(timer.wall_time(), comm));
        }
      std::sort(times.begin(), times.end());
      const double t_min    = times.front();
      const double t_median = times[times.size() / 2];

      if (op_dealii)
        {
          dst.copy_locally_owned_data_from(dst_dealii);
          op_dealii.reset();
          src_dealii.reinit(0);
          dst_dealii.reinit(0);
        }

      // the first variant (vmult_dealii) is the reference
      if (reference_norm == 0. || new_reference)
        {
          dst_ref        = dst;
          reference_norm = dst_ref.l2_norm();
        }
      unsigned int n_nonfinite = 0;
      {
        LinearAlgebra::distributed::Vector<Number, MemorySpace::Host> host(dst.get_partitioner());
        host.import_elements(dst, VectorOperation::insert);
        for (unsigned int i = 0; i < host.locally_owned_size(); ++i)
          n_nonfinite += !std::isfinite(host.local_element(i));
        n_nonfinite = Utilities::MPI::sum(n_nonfinite, comm);
      }
      dst -= dst_ref;
      const double difference = dst.l2_norm() / reference_norm;

      pcout << "  " << std::left << std::setw(24) << name << std::right << " batch " << std::setw(2)
            << batch << " median " << std::setw(9) << std::setprecision(4) << 1e3 * t_median
            << " ms, min " << std::setw(9) << 1e3 * t_min << " ms, " << std::setw(7)
            << std::setprecision(4) << 1e-9 * n_dofs / t_median
            << " GDoF/s (median), rel. difference " << std::scientific << std::setprecision(2)
            << difference << std::defaultfloat << ", non-finite " << n_nonfinite << std::endl;
    }
  pcout << std::endl;

  return 0;
}

#endif
