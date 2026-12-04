#ifndef newton_elasticity_solver_timings_h
#define newton_elasticity_solver_timings_h

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/timer.h>

#include <Kokkos_Core.hpp>

#include <iomanip>
#include <string>
#include <utility>
#include <vector>

// Wall time and number of calls of the parts of the Newton solver, on this
// rank, with a Kokkos::fence() around every part: SolverTimings::Scope in a
// block, SolverTimings::print() at the end. Parts are printed in the order of
// their first call; a name "a: b" is a part of "a".
class SolverTimings
{
public:
  struct Entry
  {
    std::string   name;
    double        time  = 0.;
    unsigned long calls = 0;
  };

  class Scope
  {
  public:
    explicit Scope(const char *name)
      : entry(find(name))
    {
      Kokkos::fence();
      timer.restart();
    }

    ~Scope()
    {
      Kokkos::fence();
      entries()[entry].time += timer.wall_time();
      ++entries()[entry].calls;
    }

  private:
    const unsigned int entry;
    dealii::Timer      timer;
  };

  static void
  print(dealii::ConditionalOStream &out)
  {
    out << "timings (rank 0, wall time):" << std::endl;
    for (const Entry &entry : entries())
      out << "  " << std::left << std::setw(44) << entry.name << std::right << std::setw(10)
          << std::setprecision(4) << entry.time << " s " << std::setw(9) << entry.calls << " calls "
          << std::setw(10) << std::setprecision(4)
          << (entry.calls > 0 ? 1e3 * entry.time / entry.calls : 0.) << " ms each" << std::endl;
  }

private:
  static std::vector<Entry> &
  entries()
  {
    static std::vector<Entry> all;
    return all;
  }

  static unsigned int
  find(const char *name)
  {
    std::vector<Entry> &all = entries();
    for (unsigned int i = 0; i < all.size(); ++i)
      if (all[i].name == name)
        return i;
    all.push_back({name, 0., 0});
    return all.size() - 1;
  }
};

#endif
