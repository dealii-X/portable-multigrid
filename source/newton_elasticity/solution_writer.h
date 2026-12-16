#ifndef newton_elasticity_solution_writer_h
#define newton_elasticity_solution_writer_h

#include <deal.II/base/data_out_base.h>
#include <deal.II/base/index_set.h>
#include <deal.II/base/mpi.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/mapping.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/read_write_vector.h>

#include <deal.II/numerics/data_out.h>

#include <fstream>
#include <string>
#include <utility>
#include <vector>

// The displacement u of a Newton driver for ParaView ("Warp By Vector" on
// u): solution_<step>.pvtu in the working directory, with higher-order cells,
// and solution.pvd, which collects the steps.
template <int dim, typename Number>
class SolutionWriter
{
public:
  SolutionWriter(const dealii::DoFHandler<dim>           &dof_handler,
                 const dealii::Mapping<dim>              &mapping,
                 const dealii::AffineConstraints<Number> &constraints)
    : dof_handler(dof_handler)
    , mapping(mapping)
    , constraints(constraints)
  {}

  template <typename VectorType>
  void
  write(const VectorType &u, const unsigned int step, const double time)
  {
    using namespace dealii;

    const MPI_Comm                         comm               = dof_handler.get_mpi_communicator();
    const IndexSet                        &locally_owned_dofs = dof_handler.locally_owned_dofs();
    LinearAlgebra::ReadWriteVector<Number> rw(locally_owned_dofs);
    rw.import_elements(u, VectorOperation::insert);
    LinearAlgebra::distributed::Vector<Number, MemorySpace::Host> u_host(
      locally_owned_dofs, DoFTools::extract_locally_relevant_dofs(dof_handler), comm);
    u_host.import_elements(rw, VectorOperation::insert);
    constraints.distribute(u_host);
    u_host.update_ghost_values();
    write_host(u_host, step, time);
  }

  // u with the values of the constrained and the ghost DoFs
  void
  write_host(const dealii::LinearAlgebra::distributed::Vector<Number, dealii::MemorySpace::Host> &u,
             const unsigned int step,
             const double       time)
  {
    using namespace dealii;

    DataOut<dim>          data_out;
    DataOutBase::VtkFlags flags;
    flags.write_higher_order_cells = true;
    data_out.set_flags(flags);
    data_out.attach_dof_handler(dof_handler);
    data_out.add_data_vector(u,
                             std::vector<std::string>(dim, "u"),
                             DataOut<dim>::type_dof_data,
                             std::vector<DataComponentInterpretation::DataComponentInterpretation>(
                               dim, DataComponentInterpretation::component_is_part_of_vector));
    data_out.build_patches(mapping, dof_handler.get_fe().degree, DataOut<dim>::curved_inner_cells);

    const MPI_Comm comm = dof_handler.get_mpi_communicator();
    records.emplace_back(time,
                         data_out.write_vtu_with_pvtu_record("./", "solution", step, comm, 2));
    if (Utilities::MPI::this_mpi_process(comm) == 0)
      {
        std::ofstream pvd("solution.pvd");
        DataOutBase::write_pvd_record(pvd, records);
      }
  }

private:
  const dealii::DoFHandler<dim>              &dof_handler;
  const dealii::Mapping<dim>                 &mapping;
  const dealii::AffineConstraints<Number>    &constraints;
  std::vector<std::pair<double, std::string>> records;
};

#endif
