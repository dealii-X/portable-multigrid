// Portable::SurfaceTensionOperator::vmult_add() with positive_part on a
// deformed mesh against a reference on the host from FEFaceValues on the
// deformed mesh (MappingQEulerian): with n, grad and da of the deformed face,
// K_ij = sum_f gamma_f int m_i . m_j da + dgamma_f/dS d_i d_j,
// m_i = (I - n (x) n) grad (phi_i . n), d_i = int div_s phi_i da;
// gamma_f constant and from the Wiechert kinetics with a history per face

#include <deal.II/base/function.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/distributed/tria.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q.h>
#include <deal.II/fe/mapping_q_eulerian.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>

#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/la_parallel_vector.h>

#include <deal.II/numerics/vector_tools.h>

#include <random>

#include "../tests.h"

#include "operators/portable_surface_tension_operator.h"

using namespace dealii;

constexpr types::boundary_id surfactant_id = 7;

template <int dim>
class Displacement : public Function<dim>
{
public:
  Displacement()
    : Function<dim>(dim)
  {}

  double
  value(const Point<dim> &p, const unsigned int c) const override
  {
    return 0.15 * std::sin(1. + c + 2. * p[0] - p[1] + (dim == 3 ? 0.5 * p[dim - 1] : 0.)) +
           0.05 * p[c] * p[(c + 1) % dim];
  }
};

template <int dim>
class Direction : public Function<dim>
{
public:
  Direction()
    : Function<dim>(dim)
  {}

  double
  value(const Point<dim> &p, const unsigned int c) const override
  {
    return std::cos(2. + 3. * c + 4. * p[0] + 3. * p[1] + (dim == 3 ? 2. * p[dim - 1] : 0.));
  }
};

using HostVector = LinearAlgebra::distributed::Vector<double>;

// int_f da on the mesh deformed by u
template <int dim>
double
deformed_area(const DoFHandler<dim>                                &dof_handler,
              const HostVector                                     &u,
              const typename DoFHandler<dim>::active_cell_iterator &cell,
              const unsigned int                                    face,
              const unsigned int                                    n_q_points_1d)
{
  const unsigned int                degree = dof_handler.get_fe().degree;
  MappingQEulerian<dim, HostVector> mapping(degree, dof_handler, u);
  FEFaceValues<dim>                 fe_face_values(mapping,
                                   dof_handler.get_fe(),
                                   QGauss<dim - 1>(n_q_points_1d),
                                   update_JxW_values);
  fe_face_values.reinit(cell, face);
  double area = 0.;
  for (unsigned int q = 0; q < fe_face_values.n_quadrature_points; ++q)
    area += fe_face_values.JxW(q);
  return area;
}

template <int dim, int degree>
void
test()
{
  deallog << "dim = " << dim << ", degree = " << degree << std::endl;
  const MPI_Comm comm = MPI_COMM_WORLD;

  // 2 x 2 (x 1) cells, trilinear by a smooth transformation of the vertices
  Triangulation<dim>        serial;
  std::vector<unsigned int> repetitions(dim, 2);
  repetitions[dim - 1] = (dim == 3) ? 1 : 2;
  Point<dim> upper;
  for (unsigned int d = 0; d < dim; ++d)
    upper[d] = 1.;
  GridGenerator::subdivided_hyper_rectangle(serial, repetitions, Point<dim>(), upper, true);
  for (const auto &face : serial.active_face_iterators())
    if (face->at_boundary() &&
        (face->boundary_id() == 0 || face->boundary_id() == 3 || face->boundary_id() == 5))
      face->set_boundary_id(surfactant_id);
  GridTools::transform(
    [](const Point<dim> &p)
    {
      Point<dim> q = p;
      q[0] += 0.1 * std::sin(2. * p[1] + p[0]);
      q[1] += 0.1 * p[0] * p[0];
      if constexpr (dim == 3)
        {
          q[2] += 0.08 * p[0] * p[1];
        }
      return q;
    },
    serial);

  parallel::distributed::Triangulation<dim> tria(comm);
  tria.copy_triangulation(serial);

  const unsigned int  n_q_points_1d = degree + 1;
  const FESystem<dim> fe(FE_Q<dim>{degree}, dim);
  DoFHandler<dim>     dof_handler(tria);
  dof_handler.distribute_dofs(fe);
  const MappingQ<dim> mapping(1);

  const IndexSet owned    = dof_handler.locally_owned_dofs();
  const IndexSet relevant = DoFTools::extract_locally_relevant_dofs(dof_handler);
  HostVector     u(owned, relevant, comm);
  VectorTools::interpolate(mapping, dof_handler, Displacement<dim>(), u);
  u.update_ghost_values();

  Portable::SurfaceTensionOperator<dim, double> op(mapping,
                                                   dof_handler,
                                                   surfactant_id,
                                                   n_q_points_1d);
  deallog << "surfactant faces: " << Utilities::MPI::sum(op.n_faces(), comm) << std::endl;

  using VectorType = typename Portable::SurfaceTensionOperator<dim, double>::VectorType;
  VectorType u_device(owned, comm);
  {
    LinearAlgebra::ReadWriteVector<double> rw(owned);
    rw.import_elements(u, VectorOperation::insert);
    u_device.import_elements(rw, VectorOperation::insert);
  }

  // the faces in the operator's order, their reference areas and histories
  std::vector<std::pair<typename DoFHandler<dim>::active_cell_iterator, unsigned int>> faces;
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      for (const unsigned int f : cell->face_indices())
        if (cell->face(f)->at_boundary() && cell->face(f)->boundary_id() == surfactant_id)
          faces.emplace_back(cell, f);
  AssertDimension(faces.size(), op.n_faces());

  const Portable::WiechertSurfactant<double> model;
  const double                               dt = 0.1;

  std::vector<double>                            areas(faces.size());
  std::vector<Portable::SurfactantState<double>> states(faces.size());
  for (unsigned int i = 0; i < faces.size(); ++i)
    {
      areas[i] = deformed_area(dof_handler, u, faces[i].first, faces[i].second, n_q_points_1d);
      // a history from the face position: Gamma_n in [0.5, 1.4], S_n = S_f (0.9 ... 1.1)
      const Point<dim> c = faces[i].first->face(faces[i].second)->center();
      const double     s = 0.5 * (1. + std::sin(7. * c[0] + 3. * c[1] + (dim == 3 ? c[2] : 0.)));
      states[i]          = {0.5 + 0.9 * s, areas[i] * (0.9 + 0.2 * (1. - s))};
    }

  Kokkos::View<Portable::SurfactantState<double> *, MemorySpace::Default::kokkos_space>
       states_device("states", faces.size());
  auto states_host = Kokkos::create_mirror_view(states_device);
  for (unsigned int i = 0; i < faces.size(); ++i)
    states_host(i) = states[i];
  Kokkos::deep_copy(states_device, states_host);

  HostVector w(owned, relevant, comm);
  VectorTools::interpolate(mapping, dof_handler, Direction<dim>(), w);
  w.update_ghost_values();
  VectorType w_device(owned, comm);
  {
    LinearAlgebra::ReadWriteVector<double> rw(owned);
    rw.import_elements(w, VectorOperation::insert);
    w_device.import_elements(rw, VectorOperation::insert);
  }

  const auto check = [&](const std::string         &name,
                         const std::vector<double> &gamma,
                         const std::vector<double> &d_gamma,
                         const auto                &tension)
  {
    VectorType scratch(owned, comm), result(owned, comm), full(owned, comm);
    op.add_residual(scratch, u_device, tension);
    op.vmult_add(result, w_device, true);
    op.vmult_add(full, w_device);

    HostVector reference(owned, DoFTools::extract_locally_active_dofs(dof_handler), comm);
    MappingQEulerian<dim, HostVector> deformed(degree, dof_handler, u);
    FEFaceValues<dim>                 fe_face_values(deformed,
                                     fe,
                                     QGauss<dim - 1>(n_q_points_1d),
                                     update_gradients | update_normal_vectors | update_JxW_values);
    const unsigned int                   n = fe.n_dofs_per_cell();
    std::vector<types::global_dof_index> cell_dofs(n);
    std::vector<Tensor<1, dim>>          m(n);
    std::vector<double>                  d(n);
    FullMatrix<double>                   matrix(n, n);
    for (unsigned int f = 0; f < faces.size(); ++f)
      {
        fe_face_values.reinit(faces[f].first, faces[f].second);
        faces[f].first->get_dof_indices(cell_dofs);
        matrix = 0.;
        std::fill(d.begin(), d.end(), 0.);
        for (unsigned int q = 0; q < fe_face_values.n_quadrature_points; ++q)
          {
            const Tensor<1, dim> normal = fe_face_values.normal_vector(q);
            const double         da     = fe_face_values.JxW(q);
            for (unsigned int i = 0; i < n; ++i)
              {
                const unsigned int   c    = fe.system_to_component_index(i).first;
                const Tensor<1, dim> grad = fe_face_values.shape_grad(i, q);
                m[i] = normal[c] * (grad - (grad * normal) * normal);
                d[i] += (grad[c] - normal[c] * (grad * normal)) * da;
              }
            for (unsigned int i = 0; i < n; ++i)
              for (unsigned int j = 0; j < n; ++j)
                matrix(i, j) += gamma[f] * (m[i] * m[j]) * da;
          }
        for (unsigned int i = 0; i < n; ++i)
          for (unsigned int j = 0; j < n; ++j)
            reference(cell_dofs[i]) +=
              (matrix(i, j) + d_gamma[f] * d[i] * d[j]) * w(cell_dofs[j]);
      }
    reference.compress(VectorOperation::add);

    HostVector difference(owned, comm), full_host(owned, comm);
    {
      LinearAlgebra::ReadWriteVector<double> rw(owned);
      rw.import_elements(result, VectorOperation::insert);
      difference.import_elements(rw, VectorOperation::insert);
      rw.import_elements(full, VectorOperation::insert);
      full_host.import_elements(rw, VectorOperation::insert);
    }
    // the full tangent is another operator in 3D; on a curve (2D) its
    // indefinite part, div_s v div_s w - tr(grad_s v grad_s w), vanishes
    full_host.add(-1., difference);
    const double distance = full_host.linfty_norm() / reference.linfty_norm();
    difference.add(-1., reference);
    const double error = difference.linfty_norm() / reference.linfty_norm();
    deallog << name << ": positive part "
            << (error < 1e-6 ? "OK" : "FAILED " + std::to_string(error)) << ", full tangent "
            << ((dim == 3) == (distance > 1e-3) ? (dim == 3 ? "differs" : "is the same") :
                                                  "FAILED " + std::to_string(distance))
            << std::endl;
  };

  check("constant gamma",
        std::vector<double>(faces.size(), 22.),
        std::vector<double>(faces.size(), 0.),
        Portable::ConstantSurfaceTension<double>{22.});

  std::vector<double> gamma(faces.size()), d_gamma(faces.size());
  for (unsigned int i = 0; i < faces.size(); ++i)
    {
      const double h = 1e-6 * areas[i];
      gamma[i]       = model.surface_tension(states[i], areas[i], dt);
      d_gamma[i]     = (model.surface_tension(states[i], areas[i] + h, dt) -
                    model.surface_tension(states[i], areas[i] - h, dt)) /
                   (2. * h);
    }
  check("Wiechert",
        gamma,
        d_gamma,
        Portable::WiechertSurfaceTension<double>{model, states_device, dt});
}

int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv, 1);
  MPILogInitAll                    log;

  test<2, 1>();
  test<2, 2>();
  test<3, 1>();
  test<3, 2>();
}
