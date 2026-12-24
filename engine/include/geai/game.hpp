#pragma once

#include "geai/blueprint.hpp"
#include "geai/ecs.hpp"
#include "geai/memory.hpp"
#include "geai/observer.hpp"
#include "geai/physics.hpp"
#include "geai/types.hpp"

#include <span>

namespace geai::game {

// ============================================================================
// Input (one frame per tick; the whole game is a function of blueprint + input frames)
// ============================================================================

struct InputFrame {
    u16 buttons = 0u;       // Button mask of everything held down
    Vec2 mouse{};           // Pointer in world coordinates
    u16 buttons2 = 0u;      // Those of the second player
};

enum class Status : u32 { Playing, Won, Lost };

// ============================================================================
// Effects: what a tick wants to be seen and heard. An output only, never part of the state.
// ============================================================================

enum class EffectType : u8 { Sound, Particles, Shake, Flash, Popup };

struct Effect {
    EffectType type = EffectType::Sound;
    ParticleStyle style = ParticleStyle::Burst;
    observer::Color color{255, 255, 255};
    u32 index = kNone;            // Sound: Blueprint::sounds; Popup: Blueprint::texts
    u32 count = 0u;               // Particles
    u32 ticks = 0u;               // Shake, Flash, Popup: duration
    f32 amount = 1.0f;            // Sound: volume; Shake: units
    Vec2 at{};
    bool has_place = false;       // Sound: comes from a place in the level
};

inline constexpr u32 kMaxEffects = 128u;  // Per tick; more are dropped silently

// ============================================================================
// Simulation state (plain memory in one arena, so a snapshot is two memcpy calls)
// ============================================================================

enum ActorFlag : u32 {
    ACTOR_GROUNDED = 1u << 0u,
    ACTOR_DYING = 1u << 1u,       // Removed at the end of the tick
    ACTOR_JUMP_HELD = 1u << 2u,   // Still rising from a jump that can be cut short
    ACTOR_HIT_X = 1u << 3u,       // Blocked by a solid this tick
    ACTOR_HIT_Y = 1u << 4u,
    ACTOR_CRAMPED = 1u << 6u,     // Smaller than its prefab until there is room to grow
    ACTOR_PLACED = 1u << 7u,      // Its size comes from the level, not from its prefab
    ACTOR_CLIMBING = 1u << 8u,    // On a ladder
    ACTOR_SWIMMING = 1u << 9u,
    ACTOR_WALL_LEFT = 1u << 10u,  // Pressed against a wall in the air
    ACTOR_WALL_RIGHT = 1u << 11u,
    ACTOR_GLIDING = 1u << 12u,    // On the way to goal, one cell further
    ACTOR_PUSHED = 1u << 13u,     // Slows down after the action "push"
    ACTOR_SPENT = 1u << 5u,       // Died by moving into a solid; still counts for touches this tick
};

// Extra per-entity state, indexed by EntityId::index(). 4-byte members only: no padding, so it can
// be hashed as raw bytes.
struct Actor {
    u32 prefab = 0u;
    u32 flags = 0u;
    i32 health = 1;
    i32 wounds = 0;               // Damage a player took in another form and that did not fit into this one
    u32 invulnerable = 0u;
    u32 age = 0u;
    u32 cooldown = 0u;
    u32 coyote = 0u;
    u32 jump_buffer = 0u;
    u32 jumps_used = 0u;
    u32 path_index = 0u;
    u32 path_reverse = 0u;
    u32 timers[kMaxBehaviors]{};
    u32 hurt = 0u;                // Ticks for which it shows that it was hit
    u32 locked = 0u;              // Ticks without control after a push or a wall jump
    u32 dash = 0u;                // Ticks left of a dash
    u32 dash_wait = 0u;           // Ticks until the next one
    u32 step = 0u;                // Ticks until it arrives at goal (grid movement)
    u32 placement = kNone;        // Index into Level::entities if the level put it there
    u32 wall_time = 0u;           // Ticks in which it can still jump off the wall
    f32 friction = 1.0f;          // Of the ground it stands on
    f32 drift = 0.0f;             // Speed at which that ground carries it
    Vec2 goal{};                  // Grid movement: the cell it is in or on the way to
    Vec2 previous{};              // Position at the start of the tick
    Vec2 start{};                 // Spawn position or checkpoint
    Vec2 start_half{};            // Its size there: a larger one may not fit
    Vec2 ground{};                // Last position on firm ground, for checkpoints
    Vec2 ground_half{};
    Vec2 origin{};                // Spawn position; behaviors measure from here
    Vec2 facing{1.0f, 0.0f};      // Unit vector
    Vec2 heading{};               // Direction of patrol and bounce
};

static_assert(std::is_trivially_copyable_v<Actor>);
static_assert(sizeof(Actor) == (12u + kMaxBehaviors + 27u) * 4u, "Actor must not contain padding");

struct Contact {
    u64 a = 0u;                   // EntityId::raw, a < b
    u64 b = 0u;
    bool operator==(const Contact&) const noexcept = default;
};

// The rest of a rule after the action "wait".
struct Delayed {
    u64 a = 0u;
    u64 b = 0u;
    u32 rule = 0u;
    u32 next = 0u;                // Action to go on with
    u32 ticks = 0u;               // 0 = unused
    u32 is_else = 0u;
    Vec2 at[2]{};                 // Last places of a and b, for when they are gone
};
inline constexpr u32 kMaxDelayed = 48u;

struct GameHeader {
    PCG32 rng{};
    u64 tick = 0u;                // Ticks since the game started
    u64 rules_fired[2]{};         // "once" rules already used in this level
    u64 rules_true[2]{};          // Last result of "condition" rules
    u32 status = 0u;
    u32 level = 0u;
    u32 level_tick = 0u;
    u32 attempt = 0u;             // Counts level loads, so that each has its own random numbers
    i32 lives = 0;
    u32 buttons = 0u;             // Input of the previous tick; upper half: second player
    u32 message = kNone;          // Index into Blueprint::texts; kLevelMessage = the level's intro
    u32 message_ticks = 0u;
    u32 contact_count = 0u;
    u32 dropped = 0u;             // Spawns, contacts or events lost to a full buffer
    u32 lives_lost = 0u;
    u32 music = kNone;            // Index into Blueprint::music
    Delayed delayed[kMaxDelayed]{};
    i32 vars[kMaxVars]{};
    i32 level_start_vars[kMaxVars]{};
};

static_assert(std::is_trivially_copyable_v<GameHeader>);
static_assert(sizeof(GameHeader) == 16u + 8u * 5u + 12u * 4u + sizeof(Delayed) * kMaxDelayed + 2u * 4u * kMaxVars,
              "GameHeader must not contain padding");

inline constexpr u32 kLevelMessage = 0xFFFFFFFEu;

class GameSnapshot {
public:
    bool is_valid() const noexcept { return world_.is_valid() && state_.is_valid(); }
    void release() noexcept {
        world_.release();
        state_.release();
    }

private:
    friend class GameRuntime;
    ecs::WorldSnapshot world_{};
    ecs::WorldSnapshot state_{};
};

struct TickStats {
    u32 rules_run = 0u;
    u32 touches = 0u;
    bool level_changed = false;   // Another level, or the same one again
    bool life_lost = false;
};

// ============================================================================
// GameRuntime: executes a Blueprint deterministically
//
// tick() performs no heap allocations. The same blueprint and input frames give the same
// state_hash() on every build of the engine.
// ============================================================================

class GameRuntime {
public:
    GameRuntime() noexcept = default;
    GameRuntime(const GameRuntime&) = delete;
    GameRuntime& operator=(const GameRuntime&) = delete;
    GameRuntime(GameRuntime&& other) noexcept;
    GameRuntime& operator=(GameRuntime&& other) noexcept;

    // Allocates memory and loads the first level. The blueprint is copied. min_capacity asks for
    // room for more entities, e.g. to restore a snapshot of a runtime with that capacity().
    bool init(const Blueprint& blueprint, u32 min_capacity = 0u);
    void shutdown() noexcept;
    bool is_initialized() const noexcept { return header_ != nullptr; }

    // Starts the whole game again from the first level. keep_saved: Blueprint::saved_vars, such as a
    // high score, keep their values.
    void restart(bool keep_saved = false) noexcept;

    // Starts the game at a level that was reached before. vars: for every variable of the blueprint.
    bool resume(u32 level, i32 lives, std::span<const i32> vars) noexcept;
    // What a variable was at the start of the level.
    i32 level_start_variable(u32 var) const noexcept { return var < kMaxVars ? header_->level_start_vars[var] : 0; }

    // For loading what was saved: also the value that restarting the level gives back.
    void set_variable(u32 var, i32 value) noexcept;

    // Loads a level (0-based), keeping lives and variables.
    void load_level(u32 level) noexcept;

    TickStats tick(const InputFrame& input) noexcept;

    bool save_snapshot(GameSnapshot& out) const noexcept;
    // Fails if the snapshot was taken from a runtime with another capacity.
    bool restore_snapshot(const GameSnapshot& snapshot) noexcept;

    // Replaces the blueprint of a running game. Lives and variables are kept (by name). Everything
    // stays where it is; what is new in the level appears, what is gone disappears, and what was
    // used up stays used up. If that is not possible, e.g. because it is another level or a new wall
    // would enclose somebody, the level starts again (level_tick() is 0 then) with the variables it
    // started with, and the player keeps its position if there is room. On failure (out of memory)
    // nothing changes.
    bool hot_reload(const Blueprint& next);

    u64 state_hash() const noexcept;

    const Blueprint& blueprint() const noexcept { return blueprint_; }
    const ecs::World& world() const noexcept { return world_; }
    const Actor* actor(EntityId id) const noexcept;
    const Actor& actor_at(u32 dense) const noexcept { return actors_[world_.dense_entities()[dense].index()]; }
    const Prefab& prefab_at(u32 dense) const noexcept { return blueprint_.prefabs[actor_at(dense).prefab]; }

    Status status() const noexcept { return static_cast<Status>(header_->status); }
    u32 level() const noexcept { return header_->level; }
    u32 level_tick() const noexcept { return header_->level_tick; }
    u64 total_ticks() const noexcept { return header_->tick; }
    i32 lives() const noexcept { return header_->lives; }
    u32 lives_lost() const noexcept { return header_->lives_lost; }
    u32 dropped() const noexcept { return header_->dropped; }
    u32 capacity() const noexcept { return capacity_; }
    i32 variable(u32 var) const noexcept;
    u32 count(u64 prefab_mask) const noexcept;

    // How often a rule's actions ran since init(). A statistic, not part of the simulation state.
    u32 rule_runs(u32 rule) const noexcept { return rule < kMaxRules ? rule_runs_[rule] : 0u; }

    // Is a rule waiting to go on after its action "wait"?
    bool is_waiting(u32 rule) const noexcept;

    // Is an item of the hud to be seen now?
    bool shows(const HudItem& item) const noexcept;
    // The one of these things that has existed longest, or an invalid id.
    EntityId find(u64 prefab_mask) const noexcept;
    // The text on a thing with its placeholders, or "".
    std::string_view label(u32 dense) const noexcept;

    // First living player in the current level, or an invalid id.
    EntityId player() const noexcept;

    // What the last tick wants to be seen and heard.
    std::span<const Effect> effects() const noexcept { return {effects_, effect_count_}; }
    // Index into Blueprint::music, or kNone.
    u32 music() const noexcept { return header_->music; }
    // Part of the level that is in the picture. The rules of a scrolling camera depend on it.
    AABB view() const noexcept;

    // The message on screen, or "".
    std::string_view message() const noexcept;

    // Writes a text with its {placeholders} filled in; returns the length. Never allocates.
    usize expand_text(std::string_view text, char* out, usize capacity) const noexcept;

private:
    struct Scratch;

    bool allocate(u32 capacity) noexcept;
    void index_blueprint();
    void start_new_game() noexcept;
    void reload_in_place(const Blueprint& next);
    bool can_stay(const Blueprint& next) const noexcept;
    void update_level(const Level& before, u64 rebuilt) noexcept;
    void stop_undriven(u32 dense, const Prefab& before) noexcept;
    void begin_level(u32 level) noexcept;
    EntityId spawn(u32 prefab, Vec2 position, Vec2 half, Vec2 velocity) noexcept;
    ecs::EntityDesc describe(const Prefab& prefab, Vec2 position, Vec2 half, Vec2 velocity) const noexcept;
    void init_actor(Actor& actor, u32 prefab, Vec2 position, Vec2 half) const noexcept;
    void apply_prefab(u32 dense, u32 index, bool keep_size) noexcept;
    void return_to_start(u32 dense, Vec2 offset) noexcept;

    Actor& actor_ref(u32 dense) noexcept { return actors_[world_.dense_entities()[dense].index()]; }
    bool is_live(u32 dense) const noexcept { return (actor_at(dense).flags & ACTOR_DYING) == 0u; }
    AABB box(u32 dense) const noexcept;

    bool prepare_scratch(Scratch& s) noexcept;
    void collect_solids(Scratch& s) noexcept;
    void move_platforms(Scratch& s) noexcept;
    void think(Scratch& s, const InputFrame& input) noexcept;
    void control(Scratch& s, u32 dense, const InputFrame& input) noexcept;
    void slow_down(u32 dense) noexcept;
    void behave(Scratch& s, u32 dense) noexcept;
    bool follow_path(u32 dense, const Behavior& behavior) noexcept;
    void move_all(Scratch& s) noexcept;
    void fire(Scratch& s, u32 dense, u32 projectile, f32 speed, Vec2 direction, u32 count, f32 spread) noexcept;
    void control_platformer(Scratch& s, u32 dense) noexcept;
    void control_topdown(Scratch& s, u32 dense) noexcept;
    void control_vehicle(Scratch& s, u32 dense) noexcept;
    void control_grid(Scratch& s, u32 dense) noexcept;
    bool begin_step(Scratch& s, u32 dense, Vec2 direction) noexcept;
    bool glide(u32 dense) noexcept;
    bool dash(Scratch& s, u32 dense, Vec2 direction) noexcept;
    void sense_zones(Scratch& s, u32 dense) noexcept;
    bool find_way(Scratch& s, u32 dense, u32 target, Vec2& direction) noexcept;
    void keep_in_view(Scratch& s) noexcept;
    void emit(const Effect& effect) noexcept;
    void cue(u32 dense, Cue what) noexcept;
    void sound(u32 index) noexcept;
    u32 find_target(const Scratch& s, u32 dense, const Behavior& behavior, Vec2 looking) const noexcept;
    bool can_see(const Scratch& s, u32 dense, u32 target) const noexcept;
    void move_kinematic(Scratch& s, u32 dense) noexcept;
    bool move_axis(Scratch& s, u32 dense, u32 axis, f32 distance, u64 extra_solids, u32* hit) noexcept;
    bool is_free(const Scratch& s, AABB area, u32 ignore) const noexcept;
    void step_dynamics(Scratch& s) noexcept;
    void handle_exits(Scratch& s) noexcept;
    void find_contacts(Scratch& s) noexcept;
    bool find_room(u32 dense, Vec2 at, Vec2 old_half, Vec2 half, Vec2& out) const noexcept;
    void resize(u32 dense, Vec2 half) noexcept;
    static bool own_shot(const Scratch& s, EntityId x, EntityId y) noexcept;
    bool swept_touch(u32 a, u32 b) const noexcept;
    u8 touched_side(u32 a, u32 b) const noexcept;

    void run_rules(Scratch& s, const InputFrame& input) noexcept;
    void run_touch_rule(Scratch& s, u32 rule) noexcept;
    void run_touch_end(Scratch& s, u32 rule, bool of_the_dead) noexcept;
    void trigger(Scratch& s, u32 rule, EntityId a, EntityId b) noexcept;
    bool check_all(const Scratch& s, const Rule& rule, EntityId a, EntityId b) noexcept;
    bool health_of(const Condition& condition, EntityId a, EntityId b, i32& out) const noexcept;
    i32 value_of(const Operand& operand) noexcept;
    u32 newly_pressed(const InputFrame& input) const noexcept;
    void run_actions(Scratch& s, u32 rule, bool is_else, u32 first, EntityId a, EntityId b) noexcept;
    void run_delayed(Scratch& s) noexcept;
    void perform(Scratch& s, const Action& action, EntityId a, EntityId b) noexcept;
    bool last_place(const Scratch& s, EntityId id, Vec2& out) const noexcept;
    bool find_place(Scratch& s, const Action& action, EntityId a, EntityId b, EntityId self,
                    Vec2 half, Vec2& out) noexcept;
    template <typename Fn>
    void for_each_target(const Action& action, EntityId a, EntityId b, Fn&& fn) noexcept;
    void kill(Scratch& s, u32 dense, bool spent = false) noexcept;
    void hurt(Scratch& s, u32 dense, i32 amount) noexcept;
    void finish_tick(Scratch& s, TickStats& stats) noexcept;
    void respawn_players() noexcept;
    u32 player_dense() const noexcept;

    Blueprint blueprint_{};
    u32 rule_runs_[kMaxRules]{};
    u64 touch_partners_[kMaxPrefabs]{};  // Bit q of [p]: some touch rule pairs prefabs p and q
    ecs::World world_{};
    memory::LinearArena state_arena_{};
    memory::FrameStackAllocator scratch_{};
    physics::PhysicsConfig physics_config_{};

    GameHeader* header_ = nullptr;
    Actor* actors_ = nullptr;
    Contact* contacts_ = nullptr;
    u32 capacity_ = 0u;
    u32 contact_capacity_ = 0u;
    Effect effects_[kMaxEffects]{};
    u32 effect_count_ = 0u;
};

}  // namespace geai::game
