#pragma once

#include "geai/game.hpp"

#include <functional>
#include <string>
#include <vector>

namespace geai::game {

// ============================================================================
// Headless playtest
//
// Plays a blueprint without a window and looks for technical faults (NaN, things leaving the level
// or getting stuck, lost spawns) and for design faults (dies or wins without doing anything, the
// player cannot move, a level that cannot be finished, rules that never run).
//
// Whether a level can be finished is decided by search: promising situations are kept as snapshots
// and explored further from there. Finding a way proves that the level can be won; not finding one
// within the budget is only a warning. The result depends on blueprint and config alone.
// ============================================================================

struct PlaytestConfig {
    u32 idle_ticks = 600u;               // No input
    u32 random_ticks = 1200u;            // Random input
    u32 search_ticks_per_level = 600000u;
    usize max_snapshot_bytes = 96u * 1024u * 1024u;
    u64 seed = 1u;
    std::function<bool()> cancelled;     // Polled now and then; true stops the test early
};

// The same input for a number of ticks.
struct InputRun {
    InputFrame input{};
    u32 ticks = 0u;
};

struct LevelReport {
    u32 level = 0u;                      // 0-based
    u32 entered_from = 0u;               // The level whose solution leads here; the level itself: none
    bool completed = false;
    u32 completion_ticks = 0u;           // Length of the solution
    std::vector<InputRun> solution;      // From where the solution of entered_from ends, or else from
                                         // the start of the level as after load_level()
    u32 situations = 0u;                 // Distinct situations seen by the search
    std::string details;                 // If not completed: how far the search got
};

struct PlaytestReport {
    Diagnostics diagnostics;             // Paths point into the blueprint's JSON
    std::vector<LevelReport> levels;
    u64 total_ticks = 0u;
    bool cancelled = false;

    bool ok() const noexcept { return !cancelled && diagnostics.ok(); }
    bool all_levels_completed() const noexcept;
    std::string to_json() const;         // Without the solutions
};

PlaytestReport run_playtest(const Blueprint& blueprint, const PlaytestConfig& config = {});

}  // namespace geai::game
