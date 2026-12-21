#ifndef portable_operator_info_base_h
#define portable_operator_info_base_h

#include <deal.II/base/enable_observer_pointer.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/observer_pointer.h>
#include <deal.II/base/partitioner.h>

#include <deal.II/distributed/tria_base.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/lac/affine_constraints.h>

#include <algorithm>
#include <limits>
#include <memory>
#include <unordered_map>
#include <vector>

DEAL_II_NAMESPACE_OPEN

namespace Portable
{
  // Without device-aware MPI, deal.II (9.8 and later) stages the exchange of
  // MemorySpace::Default vectors through a host buffer: compress_start()
  // snapshots the vector and compress_finish() writes the snapshot back, so
  // no kernel may add to it in between. The 3-color overlap loops of the
  // operators and transfers order their colors accordingly.
#ifdef DEAL_II_MPI_WITH_DEVICE_SUPPORT
  inline constexpr bool buffered_ghost_exchange = false;
#else
  inline constexpr bool buffered_ghost_exchange = true;
#endif

  // The DoF layout of an operator, as the multigrid transfers see it: the
  // DoFHandler, the colored list of locally owned cells the operator loops
  // over, the partitioner its vectors use, and whether the cell loop is
  // split into the 3 colors of the communication/computation overlap scheme.
  // Operators implement it; the transfers depend on nothing else.
  template <int dim>
  class OperatorInfoBase : public EnableObserverPointer
  {
  public:
    using CellIterator = typename DoFHandler<dim>::active_cell_iterator;
    using ColoredGraph = std::vector<std::vector<CellIterator>>;

    virtual ~OperatorInfoBase() = default;

    virtual const DoFHandler<dim> &
    get_dof_handler() const = 0;

    virtual const ColoredGraph &
    get_colored_graph() const = 0;

    // Null for a non-parallel triangulation, like deal.II's portable matrix-free class.
    virtual const std::shared_ptr<const Utilities::MPI::Partitioner> &
    get_vector_partitioner() const = 0;

    virtual bool
    use_overlap_communication_computation() const = 0;

    // The DoF (global index) the operator uses in place of dof: the master of
    // a periodic slave, see make_periodic_masters(), otherwise dof itself.
    virtual types::global_dof_index
    get_periodic_master(const types::global_dof_index dof) const
    {
      return dof;
    }
  };



  // Partitioner whose ghosts are the DoFs of the locally owned cells only
  // (locally active), not all DoFs of the ghost cells (locally relevant): all
  // that a loop over the owned cells touches without hanging-node or periodic
  // constraints. Vectors are not compatible with those of deal.II's portable
  // matrix-free class, which has the locally relevant DoFs. Null for a
  // non-parallel triangulation.
  template <int dim>
  std::shared_ptr<const Utilities::MPI::Partitioner>
  make_tight_partitioner(const DoFHandler<dim> &dof_handler)
  {
    const auto *parallel_triangulation =
      dynamic_cast<const parallel::TriangulationBase<dim> *>(&dof_handler.get_triangulation());
    if (parallel_triangulation == nullptr)
      return nullptr;

    return std::make_shared<Utilities::MPI::Partitioner>(
      dof_handler.locally_owned_dofs(),
      DoFTools::extract_locally_active_dofs(dof_handler),
      parallel_triangulation->get_mpi_communicator());
  }



  // Stand-alone implementation built from a bare DoFHandler: tight partitioner
  // (the layout of LaplaceOperatorBK3), one color with all locally owned
  // active cells in iteration order, no overlap.
  template <int dim>
  class DoFHandlerOperatorInfo : public OperatorInfoBase<dim>
  {
  public:
    using typename OperatorInfoBase<dim>::ColoredGraph;

    explicit DoFHandlerOperatorInfo(const DoFHandler<dim> &dof_handler);

    const DoFHandler<dim> &
    get_dof_handler() const override;

    const ColoredGraph &
    get_colored_graph() const override;

    const std::shared_ptr<const Utilities::MPI::Partitioner> &
    get_vector_partitioner() const override;

    bool
    use_overlap_communication_computation() const override;

  private:
    ObserverPointer<const DoFHandler<dim>>             dof_handler;
    std::shared_ptr<const Utilities::MPI::Partitioner> partitioner;
    ColoredGraph                                       colored_graph;
  };



  // Strips deal.II's FilteredIterator wrapper from a portable matrix-free
  // colored graph (std::vector<std::vector<CellFilter>>).
  template <int dim, typename FilteredCellIterator>
  typename OperatorInfoBase<dim>::ColoredGraph
  make_colored_graph(const std::vector<std::vector<FilteredCellIterator>> &filtered_graph)
  {
    typename OperatorInfoBase<dim>::ColoredGraph graph(filtered_graph.size());
    for (unsigned int color = 0; color < filtered_graph.size(); ++color)
      graph[color].assign(filtered_graph[color].begin(), filtered_graph[color].end());
    return graph;
  }



  // True when a vector's partitioner describes the same layout as an
  // operator's: the same object, or separately built but globally
  // compatible. For debug asserts; is_globally_compatible() is collective.
  inline bool
  partitioners_are_compatible(const std::shared_ptr<const Utilities::MPI::Partitioner> &a,
                              const std::shared_ptr<const Utilities::MPI::Partitioner> &b)
  {
    if (a == b)
      return true;
    if (a == nullptr || b == nullptr)
      return false;
    return a->is_globally_compatible(*b);
  }



  // Slave -> master of the periodicity u_s = u_m in the constraints: their
  // lines with entries on a mesh without hanging nodes, each with one entry of
  // weight 1 and no inhomogeneity. With hanging nodes (cells of different
  // levels) empty: such lines are left to MatrixFree, periodicity is not
  // supported there. On several ranks the masters must be locally relevant:
  // Triangulation::add_periodicity() makes the cells behind a periodic face
  // ghost cells. Collective.
  template <int dim, typename number>
  std::unordered_map<types::global_dof_index, types::global_dof_index>
  make_periodic_masters(const DoFHandler<dim>           &dof_handler,
                        const AffineConstraints<number> &constraints)
  {
    std::unordered_map<types::global_dof_index, types::global_dof_index> masters;

    const MPI_Comm comm = dof_handler.get_mpi_communicator();

    bool has_entries = false;
    for (const auto &line : constraints.get_lines())
      has_entries = has_entries || !line.entries.empty();
    if (!Utilities::MPI::logical_or(has_entries, comm))
      return masters;

    int min_level = std::numeric_limits<int>::max(), max_level = -1;
    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          min_level = std::min(min_level, cell->level());
          max_level = std::max(max_level, cell->level());
        }
    if (Utilities::MPI::min(min_level, comm) != Utilities::MPI::max(max_level, comm))
      return masters;

    // without it, make_periodicity_constraints() leaves out the pairs of faces
    // that a rank does not see
    AssertThrow(Utilities::MPI::n_mpi_processes(comm) == 1 ||
                  Utilities::MPI::logical_or(
                    !dof_handler.get_triangulation().get_periodic_face_map().empty(), comm),
                ExcMessage("Periodicity constraints on several ranks need "
                           "Triangulation::add_periodicity()"));

    // the lines of the DoFs on the locally owned cells: those of other DoFs
    // may be incomplete and are not needed
    const IndexSet active   = DoFTools::extract_locally_active_dofs(dof_handler);
    const IndexSet relevant = DoFTools::extract_locally_relevant_dofs(dof_handler);
    Assert(constraints.is_consistent_in_parallel(
             Utilities::MPI::all_gather(comm, dof_handler.locally_owned_dofs()), active, comm),
           ExcMessage("Periodicity constraints: the ranks have different masters"));
    for (const auto &line : constraints.get_lines())
      if (!line.entries.empty() && active.is_element(line.index))
        {
          AssertThrow(relevant.is_element(line.entries[0].first),
                      ExcMessage("Periodicity constraints: a master is not locally relevant, "
                                 "call Triangulation::add_periodicity()"));
          AssertThrow(line.entries.size() == 1 && line.entries[0].second == number(1) &&
                        line.inhomogeneity == number(0),
                      ExcMessage("Periodicity constraints: not of the form u_s = u_m"));
          masters[line.index] = line.entries[0].first;
        }
    return masters;
  }



  template <int dim>
  DoFHandlerOperatorInfo<dim>::DoFHandlerOperatorInfo(const DoFHandler<dim> &dof_handler)
    : dof_handler(&dof_handler)
    , partitioner(make_tight_partitioner(dof_handler))
  {
    colored_graph.resize(1);
    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned())
        colored_graph[0].push_back(cell);
  }

  template <int dim>
  const DoFHandler<dim> &
  DoFHandlerOperatorInfo<dim>::get_dof_handler() const
  {
    return *dof_handler;
  }

  template <int dim>
  const typename DoFHandlerOperatorInfo<dim>::ColoredGraph &
  DoFHandlerOperatorInfo<dim>::get_colored_graph() const
  {
    return colored_graph;
  }

  template <int dim>
  const std::shared_ptr<const Utilities::MPI::Partitioner> &
  DoFHandlerOperatorInfo<dim>::get_vector_partitioner() const
  {
    return partitioner;
  }

  template <int dim>
  bool
  DoFHandlerOperatorInfo<dim>::use_overlap_communication_computation() const
  {
    return false;
  }

} // namespace Portable

DEAL_II_NAMESPACE_CLOSE

#endif
