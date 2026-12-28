#include "dispatchers.hpp"

#include <omp.h>

#include <numeric>

#include "func_brt.hpp"
#include "func_edge.hpp"
#include "func_morton.hpp"
#include "func_octree.hpp"
#include "func_sort.hpp"
#include "platform/util/debug_logger.hpp"
#include "platform/util/pin_probe.hpp"

namespace tree::omp {

// ---------------------------------------------------------------------
// Stage 1 (xyz -> morton)
// ----------------------------------------------------------------------------

void run_stage_1(tree::SafeAppData& appdata) {
  const int start = 0;
  const int end = appdata.get_n_input();

  LOG_KERNEL(LogKernelType::kOMP, 1, &appdata);

#pragma omp for
  for (int i = start; i < end; ++i) {
    appdata.u_morton_keys_s1_out[i] =
        xyz_to_morton32(appdata.u_input_points_s0[i], tree::kMinCoord, tree::kRange);
  }
}

// ----------------------------------------------------------------------------
// Stage 2 (morton -> sorted morton)
// ----------------------------------------------------------------------------

void run_stage_2(tree::SafeAppData& appdata) {
  LOG_KERNEL(LogKernelType::kOMP, 1, &appdata);

  // ----------------------------------------------------------------------------
  // Parallel sort version
  // ----------------------------------------------------------------------------

  const auto num_threads = omp_get_num_threads();
  const int tid = omp_get_thread_num();
  omp::parallel_sort(
      appdata.u_morton_keys_s1_out, appdata.u_morton_keys_sorted_s2_out, tid, num_threads);
}

// ----------------------------------------------------------------------------
// Stage 3 (sorted morton -> unique morton)
// ----------------------------------------------------------------------------

void run_stage_3(tree::SafeAppData& appdata) {
  LOG_KERNEL(LogKernelType::kOMP, 3, &appdata);

  const auto from = appdata.u_morton_keys_sorted_s2.data();
  auto to = appdata.u_morton_keys_unique_s3_out.data();

  const auto last = std::unique_copy(from, from + appdata.get_n_input(), to);
  const auto n_unique = std::distance(to, last);

  appdata.set_n_unique(n_unique);
  appdata.set_n_brt_nodes(n_unique - 1);
}

// ----------------------------------------------------------------------------
// Stage 4 (unique morton -> brt)
// ----------------------------------------------------------------------------

void run_stage_4(tree::SafeAppData& appdata) {
  const int start = 0;
  // brt has n_brt_nodes (= n_unique - 1) internal nodes; iterating to n_unique
  // ran one extra node that reads codes[i+1] OOB and writes a non-existent slot.
  // Match CUDA's k_BuildRadixTree (i < n_brt_nodes).
  const int end = appdata.get_n_brt_nodes();

  LOG_KERNEL(LogKernelType::kOMP, 4, &appdata);

#pragma omp for
  for (int i = start; i < end; ++i) {
    v1::process_radix_tree_i(i,
                             appdata.get_n_brt_nodes(),
                             appdata.u_morton_keys_unique_s3.data(),
                             appdata.u_brt_prefix_n_s4_out.data(),
                             appdata.u_brt_has_leaf_left_s4_out.data(),
                             appdata.u_brt_has_leaf_right_s4_out.data(),
                             appdata.u_brt_left_child_s4_out.data(),
                             appdata.u_brt_parents_s4_out.data());
  }
}

// ----------------------------------------------------------------------------
// Stage 5 (brt -> edge count)
// ----------------------------------------------------------------------------

void run_stage_5(tree::SafeAppData& appdata) {
  const int start = 0;
  const int end = appdata.get_n_brt_nodes();

  LOG_KERNEL(LogKernelType::kOMP, 5, &appdata);

#pragma omp for
  for (int i = start; i < end; ++i) {
    v1::process_edge_count_i(i,
                             appdata.u_brt_prefix_n_s4.data(),
                             appdata.u_brt_parents_s4.data(),
                             appdata.u_edge_count_s5_out.data());
  }
}

// ----------------------------------------------------------------------------
// Stage 6 (edge count -> edge offset)
// ----------------------------------------------------------------------------

void run_stage_6(tree::SafeAppData& appdata) {
  const int start = 0;
  const int end = appdata.get_n_brt_nodes();

  LOG_KERNEL(LogKernelType::kOMP, 6, &appdata);

  std::partial_sum(appdata.u_edge_count_s5.data() + start,
                   appdata.u_edge_count_s5.data() + end,
                   appdata.u_edge_offset_s6_out.data() + start);

  // num_octree node is the result of the partial sum
  const auto num_octree_nodes = appdata.u_edge_offset_s6[end - 1];

  appdata.set_n_octree_nodes(num_octree_nodes);
}

// ----------------------------------------------------------------------------
// Stage 7 (everything -> octree)
// ----------------------------------------------------------------------------

void run_stage_7(tree::SafeAppData& appdata) {
  // brt node 0 now contributes the full-domain ROOT octree node (edge_count[0]
  // == 1), so it must be processed too -- start at 0, not 1.
  const int start = 0;
  // i is a BRT node index; bound is n_brt_nodes (matches CUDA k_MakeOctNodes).
  // n_octree_nodes was wrong and left most octree nodes unwritten.
  const int end = appdata.get_n_brt_nodes();

  LOG_KERNEL(LogKernelType::kOMP, 7, &appdata);

#pragma omp for
  for (int i = start; i < end; ++i) {
    process_oct_node(i,
                     reinterpret_cast<int (*)[8]>(appdata.u_oct_children_s7_out.data()),
                     appdata.u_oct_corner_s7_out.data(),
                     appdata.u_oct_cell_size_s7_out.data(),
                     appdata.u_oct_child_node_mask_s7_out.data(),
                     appdata.u_edge_offset_s6.data(),
                     appdata.u_edge_count_s5.data(),
                     appdata.u_morton_keys_unique_s3.data(),
                     appdata.u_brt_prefix_n_s4.data(),
                     appdata.u_brt_parents_s4.data(),
                     tree::kMinCoord,
                     tree::kRange);

    process_link_leaf(i,
                      reinterpret_cast<int (*)[8]>(appdata.u_oct_children_s7_out.data()),
                      appdata.u_oct_child_leaf_mask_s7_out.data(),
                      appdata.u_edge_offset_s6.data(),
                      appdata.u_edge_count_s5.data(),
                      appdata.u_morton_keys_unique_s3.data(),
                      appdata.u_brt_has_leaf_left_s4.data(),
                      appdata.u_brt_has_leaf_right_s4.data(),
                      appdata.u_brt_prefix_n_s4.data(),
                      appdata.u_brt_parents_s4.data(),
                      appdata.u_brt_left_child_s4.data());
  }
}

// ----------------------------------------------------------------------------
// AppData overloads: genuinely chained (single buffer per field), extracted
// verbatim from HostTreeManager::initialize() (tree_appdata.cpp), which used
// to inline this to build the golden. Same kernel calls, same buffer wiring,
// same pragma shape -- a pure extraction, not new logic. See dispatchers.hpp
// for why these aren't wrapped in a shared #pragma omp parallel {} the way the
// SafeAppData overloads above are.
// ----------------------------------------------------------------------------

namespace {

// A tree::AppData stage's parallel region: the pin's thread count, else the default team.
int team_size(const CpuPin& pin) { return pin.cores ? pin.num_threads : omp_get_max_threads(); }

// At the top of the region, in every team thread.
void bind_team_thread(const CpuPin& pin) {
  if (pin.cores) bind_thread_to_cores(*pin.cores);
}

}  // namespace

void run_stage_1(tree::AppData& appdata, const CpuPin& pin) {
  const int start = 0;
  const int end = static_cast<int>(appdata.get_n_input());

#pragma omp parallel num_threads(team_size(pin))
  {
    bind_team_thread(pin);
#pragma omp for
    for (int i = start; i < end; ++i) {
      BT_PIN_PROBE_HERE();
      appdata.u_morton_keys_s1[i] =
          xyz_to_morton32(appdata.u_input_points_s0[i], tree::kMinCoord, tree::kRange);
    }
  }
}

// Sorts a copy: stage 1's keys stay as they are, so a re-run sorts the same input.
void run_stage_2(tree::AppData& appdata, const CpuPin& /*pin*/) {
  BT_PIN_PROBE_HERE();
  std::ranges::copy(appdata.u_morton_keys_s1, appdata.u_morton_keys_sorted_s2.begin());
  std::ranges::sort(appdata.u_morton_keys_sorted_s2);
}

void run_stage_3(tree::AppData& appdata, const CpuPin& /*pin*/) {
  BT_PIN_PROBE_HERE();
  const auto last = std::unique_copy(appdata.u_morton_keys_sorted_s2.data(),
                                     appdata.u_morton_keys_sorted_s2.data() + appdata.get_n_input(),
                                     appdata.u_morton_keys_unique_s3.data());
  const auto n_unique = std::distance(appdata.u_morton_keys_unique_s3.data(), last);

  appdata.set_n_unique(n_unique);
  appdata.set_n_brt_nodes(n_unique - 1);
}

void run_stage_4(tree::AppData& appdata, const CpuPin& pin) {
  const int start = 0;
  const int end = static_cast<int>(appdata.get_n_brt_nodes());

#pragma omp parallel num_threads(team_size(pin))
  {
    bind_team_thread(pin);
#pragma omp for
    for (int i = start; i < end; ++i) {
      BT_PIN_PROBE_HERE();
      v1::process_radix_tree_i(i,
                               static_cast<int>(appdata.get_n_brt_nodes()),
                               appdata.u_morton_keys_unique_s3.data(),
                               appdata.u_brt_prefix_n_s4.data(),
                               appdata.u_brt_has_leaf_left_s4.data(),
                               appdata.u_brt_has_leaf_right_s4.data(),
                               appdata.u_brt_left_child_s4.data(),
                               appdata.u_brt_parents_s4.data());
    }
  }
}

void run_stage_5(tree::AppData& appdata, const CpuPin& pin) {
  const int start = 0;
  const int end = static_cast<int>(appdata.get_n_brt_nodes());

#pragma omp parallel num_threads(team_size(pin))
  {
    bind_team_thread(pin);
#pragma omp for
    for (int i = start; i < end; ++i) {
      BT_PIN_PROBE_HERE();
      v1::process_edge_count_i(i,
                               appdata.u_brt_prefix_n_s4.data(),
                               appdata.u_brt_parents_s4.data(),
                               appdata.u_edge_count_s5.data());
    }
  }
}

void run_stage_6(tree::AppData& appdata, const CpuPin& /*pin*/) {
  BT_PIN_PROBE_HERE();
  const int start = 0;
  const int end = static_cast<int>(appdata.get_n_brt_nodes());

  std::partial_sum(appdata.u_edge_count_s5.data() + start,
                   appdata.u_edge_count_s5.data() + end,
                   appdata.u_edge_offset_s6.data() + start);

  const auto num_octree_nodes = appdata.u_edge_offset_s6[end - 1];
  appdata.set_n_octree_nodes(num_octree_nodes);
}

void run_stage_7(tree::AppData& appdata, const CpuPin& pin) {
  appdata.check_octree_capacity();
  const int start = 0;
  const int end = static_cast<int>(appdata.get_n_brt_nodes());

#pragma omp parallel num_threads(team_size(pin))
  {
    bind_team_thread(pin);
#pragma omp for
    for (int i = start; i < end; ++i) {
      BT_PIN_PROBE_HERE();
      process_oct_node(i,
                       reinterpret_cast<int (*)[8]>(appdata.u_oct_children_s7.data()),
                       appdata.u_oct_corner_s7.data(),
                       appdata.u_oct_cell_size_s7.data(),
                       appdata.u_oct_child_node_mask_s7.data(),
                       appdata.u_edge_offset_s6.data(),
                       appdata.u_edge_count_s5.data(),
                       appdata.u_morton_keys_unique_s3.data(),
                       appdata.u_brt_prefix_n_s4.data(),
                       appdata.u_brt_parents_s4.data(),
                       tree::kMinCoord,
                       tree::kRange);

      process_link_leaf(i,
                        reinterpret_cast<int (*)[8]>(appdata.u_oct_children_s7.data()),
                        appdata.u_oct_child_leaf_mask_s7.data(),
                        appdata.u_edge_offset_s6.data(),
                        appdata.u_edge_count_s5.data(),
                        appdata.u_morton_keys_unique_s3.data(),
                        appdata.u_brt_has_leaf_left_s4.data(),
                        appdata.u_brt_has_leaf_right_s4.data(),
                        appdata.u_brt_prefix_n_s4.data(),
                        appdata.u_brt_parents_s4.data(),
                        appdata.u_brt_left_child_s4.data());
    }
  }
}

}  // namespace tree::omp
