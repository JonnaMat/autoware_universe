// Copyright 2024 TIER IV, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef SCAN_GROUND_FILTER__GRID_HPP_
#define SCAN_GROUND_FILTER__GRID_HPP_

#include <autoware_utils/geometry/geometry.hpp>
#include <autoware_utils/math/normalization.hpp>
#include <autoware_utils/system/time_keeper.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace
{

float pseudoArcTan2(const float y, const float x)
{
  // lightweight arc tangent

  // avoid divide-by-zero
  if (y == 0.0f) {
    if (x >= 0.0f) return 0.0f;
    return M_PIf;
  }
  if (x == 0.0f) {
    if (y >= 0.0f) return M_PI_2f;
    return -M_PI_2f;
  }

  const float x_abs = std::abs(x);
  const float y_abs = std::abs(y);

  // divide to 8 zones
  constexpr float M_2PIf = 2.0f * M_PIf;
  constexpr float M_3PI_2f = 3.0f * M_PI_2f;
  if (x_abs > y_abs) {
    const float ratio = y_abs / x_abs;
    const float angle = ratio * M_PI_4f;
    if (y >= 0.0f) {
      if (x >= 0.0f) return angle;  // 1st zone
      return M_PIf - angle;         // 2nd zone
    } else {
      if (x >= 0.0f) return M_2PIf - angle;  // 4th zone
      return M_PIf + angle;                  // 3rd zone
    }
  } else {
    const float ratio = x_abs / y_abs;
    const float angle = ratio * M_PI_4f;
    if (y >= 0.0f) {
      if (x >= 0.0f) return M_PI_2f - angle;  // 1st zone
      return M_PI_2f + angle;                 // 2nd zone
    } else {
      if (x >= 0.0f) return M_3PI_2f + angle;  // 4th zone
      return M_3PI_2f - angle;                 // 3rd zone
    }
  }
}

}  // namespace

namespace autoware::ground_segmentation
{
using autoware_utils::ScopedTimeTrack;

struct Point
{
  size_t index;
  float distance;
  float height;
};

// Concentric Zone Model (CZM) based polar grid
class Cell
{
public:
  // list of point indices
  std::vector<Point> point_list_;  // point index and distance

  // method to check if the cell is empty
  inline bool isEmpty() const { return point_list_.empty(); }

  // index of the cell
  int grid_idx_;
  int radial_idx_;
  int azimuth_idx_;
  int next_grid_idx_;
  int prev_grid_idx_;

  int scan_grid_root_idx_;

  // geometric properties of the cell
  float center_radius_;
  float center_azimuth_;
  float radial_size_;
  float azimuth_size_;

  // ground statistics of the points in the cell
  float avg_height_;
  float max_height_;
  float min_height_;
  float avg_radius_;
  float gradient_;
  float intercept_;

  // process flags
  bool is_processed_ = false;
  bool is_ground_initialized_ = false;
  bool has_ground_ = false;
};

class Grid
{
public:
  Grid(const float origin_x, const float origin_y) : origin_x_(origin_x), origin_y_(origin_y) {}
  ~Grid() = default;

  void setTimeKeeper(std::shared_ptr<autoware_utils::TimeKeeper> time_keeper_ptr)
  {
    time_keeper_ = std::move(time_keeper_ptr);
  }

  void initialize(
    const float grid_dist_size, const float grid_azimuth_size, const float grid_radial_limit)
  {
    grid_dist_size_ = grid_dist_size;
    grid_azimuth_size_ = grid_azimuth_size;

    grid_radial_limit_ = grid_radial_limit;
    grid_radial_max_num_ = std::ceil(grid_radial_limit / grid_dist_size_);
    grid_dist_size_inv_ = 1.0f / grid_dist_size_;

    // generate grid geometry
    setGridBoundaries();

    // initialize and resize cells
    cells_.clear();
    occupied_cells_.clear();
    cells_.resize(radial_idx_offsets_.back() + azimuth_grids_per_radial_.back());

    // set cell geometry
    setCellGeometry();

    // set initialized flag
    is_initialized_ = true;
  }

  // method to add a point to the grid
  void addPoint(const float x, const float y, const float z, const size_t point_idx)
  {
    const float x_fixed = x - origin_x_;
    const float y_fixed = y - origin_y_;
    const float radius = std::sqrt(x_fixed * x_fixed + y_fixed * y_fixed);
    const float azimuth = pseudoArcTan2(y_fixed, x_fixed);

    // calculate the grid id
    const int grid_idx = getGridIdx(radius, azimuth);

    // check if the point is within the grid
    if (grid_idx < 0) {
      return;
    }
    const size_t grid_idx_idx = static_cast<size_t>(grid_idx);

    // add the point to the cell; remember the cell the first time it receives a point
    auto & point_list = cells_[grid_idx_idx].point_list_;
    if (point_list.empty()) {
      occupied_cells_.push_back(grid_idx);
    }
    point_list.emplace_back(Point{point_idx, radius, z});
  }

  // cells that received points since the last reset, ascending after sortOccupiedCells()
  const std::vector<int> & getOccupiedCells() const { return occupied_cells_; }

  // the cells are processed in ascending index order, as a loop over all cells visits them
  void sortOccupiedCells() { std::sort(occupied_cells_.begin(), occupied_cells_.end()); }

  size_t getGridSize() const { return cells_.size(); }

  // method to get the cell
  inline Cell & getCell(const int grid_idx)
  {
    const size_t idx = static_cast<size_t>(grid_idx);
    if (idx >= cells_.size()) {
      throw std::out_of_range("Invalid grid index");
    }
    return cells_[idx];
  }

  void resetCells()
  {
    std::unique_ptr<ScopedTimeTrack> st_ptr;
    if (time_keeper_) st_ptr = std::make_unique<ScopedTimeTrack>(__func__, *time_keeper_);

    for (auto & cell : cells_) {
      cell.point_list_.clear();
      cell.is_processed_ = false;
      cell.is_ground_initialized_ = false;
      cell.has_ground_ = false;
    }
    occupied_cells_.clear();
  }

  // resetCells() for the cells that received points in the previous frame. Only those cells can
  // hold points or set flags: the flags are written only while processing non-empty cells. The
  // ground statistics (avg_height_, ...) are not reset by resetCells() either.
  void resetOccupiedCells()
  {
    std::unique_ptr<ScopedTimeTrack> st_ptr;
    if (time_keeper_) st_ptr = std::make_unique<ScopedTimeTrack>(__func__, *time_keeper_);

    for (const int idx : occupied_cells_) {
      Cell & cell = cells_[idx];
      cell.point_list_.clear();  // keeps the capacity: the per-cell buffers are reused
      cell.is_processed_ = false;
      cell.is_ground_initialized_ = false;
      cell.has_ground_ = false;
    }
    occupied_cells_.clear();
  }

  void setGridConnections()
  {
    std::unique_ptr<ScopedTimeTrack> st_ptr;
    if (time_keeper_) st_ptr = std::make_unique<ScopedTimeTrack>(__func__, *time_keeper_);

    // iterate over grid cells
    for (Cell & cell : cells_) {
      // find and link the scan-grid root cell
      cell.scan_grid_root_idx_ = cell.prev_grid_idx_;
      while (cell.scan_grid_root_idx_ >= 0) {
        const auto & prev_cell = cells_[cell.scan_grid_root_idx_];
        // if the previous cell has point, set the previous cell as the root cell
        if (!prev_cell.isEmpty()) break;
        // keep searching the previous cell
        cell.scan_grid_root_idx_ = prev_cell.scan_grid_root_idx_;
      }
      // if the grid root idx reaches -1, finish the search
    }
  }

  // setGridConnections() for the occupied cells only (call sortOccupiedCells() first). The
  // scan-grid root is read only for non-empty cells: the cell being processed and the roots
  // along its chain, which are non-empty by construction. setGridConnections() gives
  //   root(c) = prev(c)        if prev(c) < 0 or cell prev(c) is non-empty
  //           = root(prev(c))  otherwise,
  // the nearest non-empty cell on the prev chain. The same recursion is evaluated here, walking
  // the empty cells of the chain once per frame and memoizing their root.
  void setOccupiedGridConnections()
  {
    std::unique_ptr<ScopedTimeTrack> st_ptr;
    if (time_keeper_) st_ptr = std::make_unique<ScopedTimeTrack>(__func__, *time_keeper_);

    if (empty_cell_root_.size() != cells_.size()) {
      empty_cell_root_.assign(cells_.size(), -1);
      empty_cell_root_frame_.assign(cells_.size(), 0U);
      frame_id_ = 0U;
    }
    if (++frame_id_ == 0U) {
      // wrapped around: invalidate every memo entry
      std::fill(empty_cell_root_frame_.begin(), empty_cell_root_frame_.end(), 0U);
      frame_id_ = 1U;
    }

    for (const int idx : occupied_cells_) {
      Cell & cell = cells_[idx];
      chain_.clear();
      int root = cell.prev_grid_idx_;
      while (root >= 0) {
        if (!cells_[root].isEmpty()) break;  // nearest non-empty cell on the chain
        if (empty_cell_root_frame_[root] == frame_id_) {
          root = empty_cell_root_[root];  // the root of this empty cell is known
          break;
        }
        chain_.push_back(root);
        root = cells_[root].prev_grid_idx_;
      }
      for (const int empty_idx : chain_) {
        empty_cell_root_[empty_idx] = root;
        empty_cell_root_frame_[empty_idx] = frame_id_;
      }
      cell.scan_grid_root_idx_ = root;
    }
  }

private:
  // given parameters
  float origin_x_;
  float origin_y_;
  float grid_dist_size_ = 1.0f;      // meters
  float grid_azimuth_size_ = 0.01f;  // radians

  // calculated parameters
  float grid_dist_size_inv_ = 0.0f;  // inverse of the grid size in meters
  bool is_initialized_ = false;

  // configured parameters
  float grid_radial_limit_ = 200.0f;  // meters
  int grid_radial_max_num_ = 0;

  // array of grid boundaries
  std::vector<float> grid_radial_boundaries_;
  std::vector<int> azimuth_grids_per_radial_;
  std::vector<float> azimuth_interval_per_radial_;
  std::vector<int> radial_idx_offsets_;

  // list of cells
  std::vector<Cell> cells_;

  // occupied-cell bookkeeping (resetOccupiedCells / setOccupiedGridConnections)
  std::vector<int> occupied_cells_;
  std::vector<int> empty_cell_root_;
  std::vector<uint32_t> empty_cell_root_frame_;
  uint32_t frame_id_ = 0U;
  std::vector<int> chain_;

  // debug information
  std::shared_ptr<autoware_utils::TimeKeeper> time_keeper_;

  // Generate grid geometry
  // the grid is cylindrical mesh grid
  // azimuth interval: constant angle
  // radial interval: constant distance within mode switch radius
  //                  constant elevation angle outside mode switch radius
  void setGridBoundaries()
  {
    std::unique_ptr<ScopedTimeTrack> st_ptr;
    if (time_keeper_) st_ptr = std::make_unique<ScopedTimeTrack>(__func__, *time_keeper_);

    // radial boundaries
    {
      // constant distance
      for (int i = 0; i < grid_radial_max_num_; i++) {
        grid_radial_boundaries_.push_back(i * grid_dist_size_);
      }
    }

    const size_t radial_grid_num = grid_radial_boundaries_.size();

    // azimuth boundaries
    {
      if (grid_azimuth_size_ <= 0) {
        throw std::runtime_error("Grid azimuth size is not positive.");
      }

      // number of azimuth grids per radial grid
      azimuth_grids_per_radial_.resize(radial_grid_num);
      azimuth_interval_per_radial_.resize(radial_grid_num);
      azimuth_grids_per_radial_[0] = 1;
      azimuth_interval_per_radial_[0] = 2.0f * M_PIf;

      const int max_azimuth_grid_num = static_cast<int>(2.0 * M_PIf / grid_azimuth_size_);

      int divider = 1;
      for (size_t i = radial_grid_num - 1; i > 0; --i) {
        // set azimuth grid number
        const int grid_num = static_cast<int>(max_azimuth_grid_num / divider);
        const int azimuth_grid_num = std::max(std::min(grid_num, max_azimuth_grid_num), 1);
        const float azimuth_interval_evened = 2.0f * M_PIf / azimuth_grid_num;

        azimuth_grids_per_radial_[i] = azimuth_grid_num;
        azimuth_interval_per_radial_[i] = azimuth_interval_evened;
      }
    }

    // accumulate the number of azimuth grids per radial grid, set offset for each radial grid
    radial_idx_offsets_.resize(radial_grid_num);
    radial_idx_offsets_[0] = 0;
    for (size_t i = 1; i < radial_grid_num; ++i) {
      radial_idx_offsets_[i] = radial_idx_offsets_[i - 1] + azimuth_grids_per_radial_[i - 1];
    }
  }

  int getAzimuthGridIdx(const int & radial_idx, const float & azimuth) const
  {
    const int azimuth_grid_num = azimuth_grids_per_radial_[radial_idx];

    int azimuth_grid_idx =
      static_cast<int>(std::floor(azimuth / azimuth_interval_per_radial_[radial_idx]));
    if (azimuth_grid_idx == azimuth_grid_num) {
      // loop back to the first grid
      azimuth_grid_idx = 0;
    }
    // constant azimuth interval
    return azimuth_grid_idx;
  }

  int getRadialIdx(const float & radius) const
  {
    // check if the point is within the grid
    if (radius > grid_radial_limit_) {
      return -1;
    }
    if (radius < 0) {
      return -1;
    }
    return static_cast<int>(radius * grid_dist_size_inv_);
  }

  int getGridIdx(const int & radial_idx, const int & azimuth_idx) const
  {
    return radial_idx_offsets_[radial_idx] + azimuth_idx;
  }

  // method to determine the grid id of a point
  // -1 means out of range
  // range limit is horizon angle
  int getGridIdx(const float & radius, const float & azimuth) const
  {
    const int grid_rad_idx = getRadialIdx(radius);
    if (grid_rad_idx < 0) {
      return -1;
    }

    // azimuth grid id
    const int grid_az_idx = getAzimuthGridIdx(grid_rad_idx, azimuth);
    if (grid_az_idx < 0) {
      return -1;
    }

    return getGridIdx(grid_rad_idx, grid_az_idx);
  }

  void getRadialAzimuthIdxFromCellIdx(const int cell_id, int & radial_idx, int & azimuth_idx) const
  {
    radial_idx = -1;
    azimuth_idx = -1;
    for (size_t i = 0; i < radial_idx_offsets_.size(); ++i) {
      if (cell_id < radial_idx_offsets_[i]) {
        radial_idx = i - 1;
        azimuth_idx = cell_id - radial_idx_offsets_[i - 1];
        break;
      }
    }
    if (cell_id >= radial_idx_offsets_.back()) {
      radial_idx = radial_idx_offsets_.size() - 1;
      azimuth_idx = cell_id - radial_idx_offsets_.back();
    }
  }

  void setCellGeometry()
  {
    std::unique_ptr<ScopedTimeTrack> st_ptr;
    if (time_keeper_) st_ptr = std::make_unique<ScopedTimeTrack>(__func__, *time_keeper_);

    for (size_t idx = 0; idx < cells_.size(); ++idx) {
      Cell & cell = cells_[idx];

      int radial_idx = 0;
      int azimuth_idx = 0;
      getRadialAzimuthIdxFromCellIdx(idx, radial_idx, azimuth_idx);

      cell.grid_idx_ = idx;
      cell.radial_idx_ = radial_idx;
      cell.azimuth_idx_ = azimuth_idx;

      // set width of the cell
      const auto radial_grid_num = static_cast<int>(grid_radial_boundaries_.size() - 1);
      if (radial_idx < radial_grid_num) {
        cell.radial_size_ =
          grid_radial_boundaries_[radial_idx + 1] - grid_radial_boundaries_[radial_idx];
      } else {
        cell.radial_size_ = grid_radial_limit_ - grid_radial_boundaries_[radial_idx];
      }
      cell.azimuth_size_ = azimuth_interval_per_radial_[radial_idx];

      // set center of the cell
      cell.center_radius_ = grid_radial_boundaries_[radial_idx] + cell.radial_size_ * 0.5f;
      cell.center_azimuth_ = (static_cast<float>(azimuth_idx) + 0.5f) * cell.azimuth_size_;

      // set next grid id, which is radially next
      int next_grid_idx = -1;
      // only if the next radial grid exists
      if (radial_idx < radial_grid_num) {
        // find nearest azimuth grid in the next radial grid
        const float azimuth = cell.center_azimuth_;
        const size_t azimuth_idx_next_radial_grid = getAzimuthGridIdx(radial_idx + 1, azimuth);
        next_grid_idx = getGridIdx(radial_idx + 1, azimuth_idx_next_radial_grid);
      }
      cell.next_grid_idx_ = next_grid_idx;

      // set previous grid id, which is radially previous
      int prev_grid_idx = -1;
      // only if the previous radial grid exists
      if (radial_idx > 0) {
        // find nearest azimuth grid in the previous radial grid
        const float azimuth = cell.center_azimuth_;
        // constant azimuth interval
        const size_t azimuth_idx_prev_radial_grid = getAzimuthGridIdx(radial_idx - 1, azimuth);
        prev_grid_idx = getGridIdx(radial_idx - 1, azimuth_idx_prev_radial_grid);
      }
      cell.prev_grid_idx_ = prev_grid_idx;
      cell.scan_grid_root_idx_ = -1;
    }
  }
};

}  // namespace autoware::ground_segmentation

#endif  // SCAN_GROUND_FILTER__GRID_HPP_
