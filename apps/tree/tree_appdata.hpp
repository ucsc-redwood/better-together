#pragma once

#include <cstdint>
#include <glm/glm.hpp>
#include <memory_resource>
#include <stdexcept>
#include <string>
#include <vector>

#include "platform/util/buffer_placement.hpp"

namespace tree {

// Octree nodes allocated per input point. Uniform random points need ~0.48; points on a
// surface (terrain) need more, 0.64 at 100k points. It is not a bound: tightly clustered
// points can exceed it, so stage 7 checks the actual count (check_octree_capacity).
constexpr auto kMemoryRatio = 0.75;

// How many octree nodes the stage-7 buffers of an n_input-point AppData hold.
constexpr size_t octree_capacity(const size_t n_input) {
  return static_cast<size_t>(static_cast<double>(n_input) * kMemoryRatio);
}

// VGA	640×480	4:3   ~= 300k points
// SVGA	800×600	4:3   ~= 400k points
// XGA	1024×768	4:3   ~= 768k points
// WXGA	1280×720	16:9  ~= 845k points
// WXGA+	1280×800	16:10 ~= 800k points
// SXGA	1280×1024	5:4   ~= 1M points
// HD	1366×768	~16:9  ~= 1M points
// UXGA	1600×1200	4:3  ~= 1.5M points
// FHD / 1080p	1920×1080	16:9 ~= 2M points

// Default problem size, other sizes are
constexpr auto kDefaultInputSize = 640 * 480;
// constexpr auto kDefaultInputSize = 1366 * 768;
constexpr auto kMinCoord = 0.0f;
constexpr auto kRange = 1024.0f;

// Real-data input mode (see specs/001-octomap-real-workload/contracts/
// tree-real-data-contract.md): if the env var BT_TREE_DATA_DIR is set,
// AppData loads $BT_TREE_DATA_DIR/points.npy (a pre-built, deterministically
// concatenated Freiburg Campus 360 3D Octomap corpus, already recentered into
// [kMinCoord, kMinCoord + kRange)) via bt::npy::load_prefix instead of
// generating synthetic points. BT_TREE_INPUT_SIZE optionally overrides how
// many points (a prefix of the file) to load; this is the real-data default
// when it's unset.
//
// Deliberately conservative: profiler/tree-{cu,vk}'s bm_prof pooled harness
// (kPoolSize=32, runtime/pipeline.hpp's make_dataset) allocates 32 SafeAppData
// instances SIMULTANEOUSLY -- at ~132 bytes/point/instance that's ~4.2KB/point
// pooled. 500k keeps that under ~2.1GB, safe on the most constrained fleet
// targets (Jetson Orin, 7.4GB total RAM) without any per-device tuning. This
// is a memory-safety floor, not a workload target -- operators on capable
// hosts (rocky-ryzen, the PC build box) should raise BT_TREE_INPUT_SIZE
// explicitly to get more per-stage work; see the per-device table in
// docs/instruction-for-ai/05-profiling.md.
constexpr auto kRealDataDefaultInputSize = 500'000;

// clang-format off
// Data structure for managing buffers in the octree construction pipeline.
//
// Buffer Allocation Summary:
// -----------------------------------------------------------------------------------------------
// | Stage | Buffer Name                  | Allocated Size               | Real Data Used          |
// |-------|------------------------------|------------------------------|-------------------------|
// | 1     | u_input_points_s0            | n_input                      | n_input                 |
// | 1     | u_morton_keys_s1             | n_input                      | n_input                 |
// | 2     | u_morton_keys_sorted_s2      | n_input                      | n_input                 |
// | 3     | u_morton_keys_unique_s3      | n_input                      | n_unique                |
// | 4     | u_brt_prefix_n_s4            | n_input                      | n_brt_nodes             |
// | 4     | u_brt_has_leaf_left_s4       | n_input                      | n_brt_nodes             |
// | 4     | u_brt_has_leaf_right_s4      | n_input                      | n_brt_nodes             |
// | 4     | u_brt_left_child_s4          | n_input                      | n_brt_nodes             |
// | 4     | u_brt_parents_s4             | n_input                      | n_brt_nodes             |
// | 5     | u_edge_count_s5              | n_input                      | n_brt_nodes             |
// | 6     | u_edge_offset_s6             | n_input                      | n_brt_nodes             |
// | 7     | u_oct_corner_s7              | n_input * 0.75               | n_octree_nodes          |
// | 7     | u_oct_cell_size_s7           | n_input * 0.75               | n_octree_nodes          |
// | 7     | u_oct_child_node_mask_s7     | n_input * 0.75               | n_octree_nodes          |
// | 7     | u_oct_child_leaf_mask_s7     | n_input * 0.75               | n_octree_nodes          |
// | 7     | u_oct_children_s7            | 8 * n_input * 0.75           | 8 * n_octree_nodes      |
// ------------------------------------------------------------------------------------------------
// Notes:
// - `n_input` is the total number of input points.
// - `n_unique` is the number of unique Morton keys (`≤ n_input`).
// - `n_brt_nodes` is the number of Binary Radix Tree nodes (`= n_unique - 1`).
// - `n_octree_nodes` is determined after Stage 6, ~50-65% of `n_input` (see kMemoryRatio).
// - `u_oct_children_s7` is 8× larger because each octree node can have up to 8 children.
// clang-format on

struct AppData {
  // Every buffer from one resource.
  explicit AppData(std::pmr::memory_resource* mr, const size_t n_input = kDefaultInputSize);
  // Each buffer placed by the caller from the stages that touch it (platform/util/
  // buffer_placement.hpp): the stages that read or write it, 0 for host code outside any
  // stage (the input written at construction, a count the dispatcher reads back, the final
  // output). A buffer only GPU stages touch can live in memory the host never needs to see.
  explicit AppData(const bt::PlaceBuffer& place, const size_t n_input = kDefaultInputSize);

  // --------------------------------------------------------------------------
  // Essential data
  // --------------------------------------------------------------------------
  const uint32_t n_input;
  uint32_t n_unique = std::numeric_limits<uint32_t>::max();
  uint32_t n_brt_nodes = std::numeric_limits<uint32_t>::max();
  uint32_t n_octree_nodes = std::numeric_limits<uint32_t>::max();

  // --------------------------------------------------------------------------
  // Stage 1: xyz -> morton
  // --------------------------------------------------------------------------
  std::pmr::vector<glm::vec4> u_input_points_s0;
  std::pmr::vector<uint32_t> u_morton_keys_s1;

  // --------------------------------------------------------------------------
  // Stage 2: morton -> sorted morton
  // --------------------------------------------------------------------------
  std::pmr::vector<uint32_t> u_morton_keys_sorted_s2;

  // --------------------------------------------------------------------------
  // Stage 3: sorted morton -> unique morton
  // --------------------------------------------------------------------------
  std::pmr::vector<uint32_t> u_morton_keys_unique_s3;

  // --------------------------------------------------------------------------
  // Stage 4: unique morton -> Binary Radix Tree (BRT)
  // --------------------------------------------------------------------------
  std::pmr::vector<uint8_t> u_brt_prefix_n_s4;
  std::pmr::vector<uint8_t> u_brt_has_leaf_left_s4;
  std::pmr::vector<uint8_t> u_brt_has_leaf_right_s4;
  std::pmr::vector<int32_t> u_brt_left_child_s4;
  std::pmr::vector<int32_t> u_brt_parents_s4;

  // --------------------------------------------------------------------------
  // Stage 5: BRT -> edge count
  // --------------------------------------------------------------------------
  std::pmr::vector<int32_t> u_edge_count_s5;

  // --------------------------------------------------------------------------
  // Stage 6: edge count -> edge offset
  // --------------------------------------------------------------------------
  std::pmr::vector<int32_t> u_edge_offset_s6;

  // --------------------------------------------------------------------------
  // Stage 7: Build Octree
  // --------------------------------------------------------------------------
  std::pmr::vector<int32_t> u_oct_children_s7;  // 8 * sizeof
  std::pmr::vector<glm::vec4> u_oct_corner_s7;
  std::pmr::vector<float> u_oct_cell_size_s7;
  std::pmr::vector<int32_t> u_oct_child_node_mask_s7;
  std::pmr::vector<int32_t> u_oct_child_leaf_mask_s7;

  // --------------------------------------------------------------------------
  // Simplifying things (Just put Temp Storage in AppData)
  // Will, we almost always use OMP
  // and cuda is only used in cuda
  // --------------------------------------------------------------------------

  // CUDA backend only
  std::pmr::vector<int32_t> u_num_selected_out;

  // --------------------------------------------------------------------------
  // Getters
  // --------------------------------------------------------------------------

  [[nodiscard]] uint32_t get_n_input() const { return n_input; }

  [[nodiscard]] uint32_t get_n_unique() const {
    if (n_unique == std::numeric_limits<uint32_t>::max()) {
      throw std::runtime_error("n_unique is not set");
    }

    return n_unique;
  }

  [[nodiscard]] uint32_t get_n_brt_nodes() const { return this->get_n_unique() - 1; }

  [[nodiscard]] uint32_t get_n_octree_nodes() const {
    if (n_octree_nodes == std::numeric_limits<uint32_t>::max()) {
      throw std::runtime_error("n_octree_nodes is not set");
    }

    return n_octree_nodes;
  }

  // Stage 7 writes n_octree_nodes nodes, a count only known after stage 6. Throws if they do
  // not fit: call it before stage 7 writes, or (Vulkan, where the shader skips the writes)
  // once the count is back on the host.
  void check_octree_capacity() const {
    if (get_n_octree_nodes() > octree_capacity(n_input)) {
      throw std::runtime_error("octree needs " + std::to_string(n_octree_nodes) +
                               " nodes but the buffers hold " +
                               std::to_string(octree_capacity(n_input)) + " (" +
                               std::to_string(n_input) + " points): raise tree::kMemoryRatio");
    }
  }

  void set_n_unique(const uint32_t n_unique) { this->n_unique = n_unique; }

  void set_n_brt_nodes(const uint32_t n_brt_nodes) { this->n_brt_nodes = n_brt_nodes; }

  void set_n_octree_nodes(const uint32_t n_octree_nodes) { this->n_octree_nodes = n_octree_nodes; }

  // No-op: satisfies runtime/pipeline.hpp's worker(), which calls reset() on a
  // ring-recycled item after its last stage. AppData (unlike BaseAppData-derived
  // types) doesn't track a per-cycle uid, so there's nothing to reset -- each
  // stage overwrites its own buffers in full every pass.
  void reset() {}
};

}  // namespace tree
