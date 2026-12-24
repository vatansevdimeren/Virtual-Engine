#include "geai/game.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <memory>
#include <string_view>
#include <system_error>
#include <utility>

namespace geai::game {

namespace {

constexpr f32 kDt = kTickSeconds;
constexpr f32 kTerminalSpeed = 50.0f;
constexpr f32 kSkin = 0.001f;          // Overlap across the movement axis that is ignored
constexpr f32 kSnap = 0.05f;           // Penetration that is still pushed back to the surface
constexpr f32 kTouchMargin = 0.03f;    // Solids never overlap, so they touch when this close
constexpr f32 kWorldMargin = 16.0f;    // Leaving the level by more than this is an anomaly
constexpr f32 kPushFactor = 0.6f;      // Share of the walking speed when pushing a dynamic body
constexpr f32 kDynamicFriction = 6.0f; // Per second
constexpr f32 kDynamicTerminalSpeed = 24.0f; // Discrete collisions: must not skip a thin platform
constexpr i64 kVarLimit = 1000000000;
constexpr u32 kMaxContacts = 4096u;
constexpr f32 kWallSlideSpeed = 3.0f;
constexpr f32 kSwimGravity = 0.35f;    // Shares of the normal values under water
constexpr f32 kSwimSpeed = 0.7f;
constexpr f32 kSwimFall = 4.0f;
constexpr u32 kHurtTicks = 12u;
constexpr f32 kWayCell = 0.5f;         // Pathfinding works on a grid of this size
constexpr i32 kWayCells = 160;         // around the target, at most this many cells wide and high
constexpr u32 kMaxWays = 4u;           // Different targets or sizes per tick
constexpr u32 kLevelMessageTicks = 3u * kTicksPerSecond;

enum class Pending : u8 { None, LoseLife, RestartLevel, GotoLevel, Lose, Win };

// Turns v counterclockwise. Not std::sin, whose last bit may depend on the processor.
Vec2 rotated(Vec2 v, f32 degrees) noexcept {
    f32 turns = degrees / 90.0f;
    const f32 quarter = std::floor(turns + 0.5f);
    const f32 x = (turns - quarter) * 1.57079632679f;  // -45 to 45 degrees
    const f32 x2 = x * x;
    const f32 s = x * (1.0f - x2 * (1.0f / 6.0f - x2 * (1.0f / 120.0f - x2 / 5040.0f)));
    const f32 c = 1.0f - x2 * (0.5f - x2 * (1.0f / 24.0f - x2 * (1.0f / 720.0f - x2 / 40320.0f)));
    const Vec2 r{v.x * c - v.y * s, v.x * s + v.y * c};
    switch (static_cast<i32>(quarter) & 3) {
        case 1: return {-r.y, r.x};
        case 2: return {-r.x, -r.y};
        case 3: return {r.y, -r.x};
        default: return r;
    }
}

f32 approach(f32 value, f32 target, f32 step) noexcept {
    if (value < target) {
        return std::min(value + step, target);
    }
    return std::max(value - step, target);
}

// Launch speed whose peak, integrated in ticks, is `height` above the start.
f32 launch_speed(f32 gravity, f32 height) noexcept {
    return std::sqrt(2.0f * gravity * height) + gravity * kDt * 0.5f;
}

i32 saturate(i64 value) noexcept {
    return static_cast<i32>(std::clamp<i64>(value, -kVarLimit, kVarLimit));
}

bool compare(i32 lhs, CompareOp op, i32 rhs) noexcept {
    switch (op) {
        case CompareOp::Eq: return lhs == rhs;
        case CompareOp::Ne: return lhs != rhs;
        case CompareOp::Lt: return lhs < rhs;
        case CompareOp::Le: return lhs <= rhs;
        case CompareOp::Gt: return lhs > rhs;
        case CompareOp::Ge: return lhs >= rhs;
        default: return false;
    }
}

bool has_bit(u64 mask, u32 index) noexcept {
    return ((mask >> index) & 1ULL) != 0ULL;
}

bool get_flag(const u64 (&bits)[2], u32 index) noexcept {
    return has_bit(bits[index >> 6u], index & 63u);
}

void set_flag(u64 (&bits)[2], u32 index, bool on) noexcept {
    const u64 bit = 1ULL << (index & 63u);
    bits[index >> 6u] = on ? (bits[index >> 6u] | bit) : (bits[index >> 6u] & ~bit);
}

Vec2 aim_vector(Aim aim, Vec2 facing) noexcept {
    switch (aim) {
        case Aim::Left: return {-1.0f, 0.0f};
        case Aim::Right: return {1.0f, 0.0f};
        case Aim::Up: return {0.0f, 1.0f};
        case Aim::Down: return {0.0f, -1.0f};
        case Aim::Facing:
        case Aim::Mouse:
        case Aim::Target:
        default: return facing;
    }
}

const Behavior* find_behavior(const Prefab& prefab, BehaviorType type) noexcept {
    for (const Behavior& b : prefab.behaviors) {
        if (b.type == type) {
            return &b;
        }
    }
    return nullptr;
}

u64 hash_text(u64 hash, std::string_view text) noexcept {
    hash = fnv1a_64_value(hash, static_cast<u64>(text.size()));
    return fnv1a_64_update(hash, text.data(), text.size());
}

u32 capacity_for(const Blueprint& bp) noexcept {
    // Rounded up so that small edits to a running game rarely need a new allocation.
    return static_cast<u32>(align_up(bp.max_level_entities(), 256u)) + kSpawnHeadroom;
}

}  // namespace

// Per-tick working memory; everything points into the frame allocator.
struct GameRuntime::Scratch {
    InputFrame input{};
    u32* solids = nullptr;        // Dense indices of static and dynamic bodies
    u32 solid_count = 0u;
    EntityId* deaths = nullptr;   // In the order they died
    u32 death_count = 0u;
    EntityId* exits = nullptr;
    u32 exit_count = 0u;
    Contact* shots = nullptr;     // Fired this tick: a = projectile, b = shooter
    u32 shot_count = 0u;
    u8* carried = nullptr;        // Per entity: axes along which a platform moved it (1 = x, 2 = y)
    Contact* contacts = nullptr;
    u32 contact_count = 0u;
    u32 capacity = 0u;
    u32 rules_run = 0u;
    u32* zones = nullptr;         // Dense indices of zones
    u32 zone_count = 0u;
    struct Way {                  // Distances to a target for bodies of one size
        u32 target = kNone;
        Vec2 half{};
        Vec2 origin{};            // Center of cell 0
        i32 width = 0;
        i32 height = 0;
        u16* steps = nullptr;     // kWall = blocked, kFar = cannot be reached
    };
    static constexpr u16 kWall = 0xFFFFu;
    static constexpr u16 kFar = 0xFFFEu;
    Way ways[kMaxWays]{};
    u32 way_count = 0u;
    Vec2* wind = nullptr;         // By dense index
    u8* ended = nullptr;          // For each contact: its touch_end has run
    u32* seen = nullptr;          // By EntityId::index(): prefab before the rules of this tick changed anything
    Contact arrivals[8]{};        // Things that came out of a door: they do not enter it again at once
    u32 arrival_count = 0u;
    const Delayed* resumed = nullptr;  // The rule that goes on after its "wait"
    // About the entity whose turn it is in think().
    u32 ladder = kNone;
    bool left_water = false;
    u32 now = 0u;                 // Buttons of its player
    u32 before = 0u;
    bool held(u32 button) const noexcept { return (now & button) != 0u; }
    bool pressed(u32 button) const noexcept { return held(button) && (before & button) == 0u; }
    Vec2 direction() const noexcept {
        return {(held(BUTTON_RIGHT) ? 1.0f : 0.0f) - (held(BUTTON_LEFT) ? 1.0f : 0.0f),
                (held(BUTTON_UP) ? 1.0f : 0.0f) - (held(BUTTON_DOWN) ? 1.0f : 0.0f)};
    }
    Pending pending = Pending::None;
    u32 goto_level = 0u;
    bool time_up = false;

    void request(Pending what) noexcept { pending = std::max(pending, what); }
};

// ============================================================================
// Lifetime
// ============================================================================

GameRuntime::GameRuntime(GameRuntime&& other) noexcept {
    *this = std::move(other);
}

GameRuntime& GameRuntime::operator=(GameRuntime&& other) noexcept {
    if (this != &other) {
        shutdown();
        blueprint_ = std::move(other.blueprint_);
        std::memcpy(touch_partners_, other.touch_partners_, sizeof(touch_partners_));
        std::memcpy(rule_runs_, other.rule_runs_, sizeof(rule_runs_));
        world_ = std::move(other.world_);
        state_arena_ = std::move(other.state_arena_);
        scratch_ = std::move(other.scratch_);
        physics_config_ = other.physics_config_;
        header_ = std::exchange(other.header_, nullptr);
        actors_ = std::exchange(other.actors_, nullptr);
        contacts_ = std::exchange(other.contacts_, nullptr);
        capacity_ = std::exchange(other.capacity_, 0u);
        contact_capacity_ = std::exchange(other.contact_capacity_, 0u);
        std::copy(std::begin(other.effects_), std::end(other.effects_), effects_);
        effect_count_ = std::exchange(other.effect_count_, 0u);
    }
    return *this;
}

void GameRuntime::shutdown() noexcept {
    world_.shutdown();
    state_arena_.shutdown();
    scratch_.shutdown();
    header_ = nullptr;
    actors_ = nullptr;
    contacts_ = nullptr;
    capacity_ = 0u;
    contact_capacity_ = 0u;
    effect_count_ = 0u;
}

bool GameRuntime::allocate(u32 capacity) noexcept {
    ecs::WorldConfig world_config{};
    world_config.max_entities = capacity;
    const usize state_bytes = align_up(sizeof(GameHeader), kCacheLineSize) +
                              align_up(sizeof(Actor) * capacity, kCacheLineSize) +
                              align_up(sizeof(Contact) * kMaxContacts, kCacheLineSize);
    physics_config_.grid_bucket_count = 1024u;
    physics_config_.max_candidate_pairs = capacity * 4u;
    const usize scratch_bytes = physics::recommended_scratch_bytes(capacity, physics_config_) +
                                static_cast<usize>(capacity) * 88u + (sizeof(Contact) + sizeof(u8)) * kMaxContacts + 4096u +
                                kMaxWays * static_cast<usize>(kWayCells * kWayCells) * (sizeof(u16) + sizeof(u32));
    if (!world_.init(world_config) || !state_arena_.init(state_bytes, state_bytes, memory::MEM_GENERAL) ||
        !scratch_.init(scratch_bytes, memory::MEM_PHYSICS)) {
        shutdown();
        return false;
    }
    header_ = state_arena_.emplace<GameHeader>();
    actors_ = state_arena_.alloc_array<Actor>(capacity);
    contacts_ = state_arena_.alloc_array<Contact>(kMaxContacts);
    if (header_ == nullptr || actors_ == nullptr || contacts_ == nullptr) {
        shutdown();
        return false;
    }
    std::uninitialized_default_construct_n(actors_, capacity);
    std::uninitialized_default_construct_n(contacts_, kMaxContacts);
    capacity_ = capacity;
    contact_capacity_ = kMaxContacts;
    return true;
}

void GameRuntime::index_blueprint() {
    std::fill(std::begin(touch_partners_), std::end(touch_partners_), 0ULL);
    std::fill(std::begin(rule_runs_), std::end(rule_runs_), 0u);
    for (const Rule& rule : blueprint_.rules) {
        if (rule.event != EventType::Touch && rule.event != EventType::TouchEnd) {
            continue;
        }
        for (u32 p = 0; p < kMaxPrefabs; ++p) {
            if (has_bit(rule.a, p)) {
                touch_partners_[p] |= rule.b;
            }
            if (has_bit(rule.b, p)) {
                touch_partners_[p] |= rule.a;
            }
        }
    }
}

bool GameRuntime::init(const Blueprint& blueprint, u32 min_capacity) {
    if (blueprint.levels.empty() || blueprint.prefabs.empty()) {
        return false;
    }
    Blueprint copy = blueprint;
    shutdown();
    if (!allocate(std::max(capacity_for(copy), min_capacity))) {
        return false;
    }
    blueprint_ = std::move(copy);
    index_blueprint();
    start_new_game();
    return true;
}

void GameRuntime::start_new_game() noexcept {
    effect_count_ = 0u;
    *header_ = GameHeader{};
    header_->rng.seed(blueprint_.seed);
    header_->lives = blueprint_.lives;
    std::copy(blueprint_.var_values.begin(), blueprint_.var_values.end(), header_->vars);
    begin_level(0u);
}

void GameRuntime::restart(bool keep_saved) noexcept {
    if (!is_initialized()) {
        return;
    }
    i32 before[kMaxVars]{};
    std::copy(std::begin(header_->vars), std::end(header_->vars), before);
    start_new_game();
    for (u32 v = 0; keep_saved && v < blueprint_.var_names.size(); ++v) {
        if (has_bit(blueprint_.saved_vars, v)) {
            set_variable(v, before[v]);
        }
    }
}

bool GameRuntime::resume(u32 level, i32 lives, std::span<const i32> vars) noexcept {
    if (!is_initialized() || level >= blueprint_.levels.size() || vars.size() != blueprint_.var_names.size()) {
        return false;
    }
    start_new_game();
    std::copy(vars.begin(), vars.end(), header_->vars);
    header_->lives = std::clamp(lives, 1, 99);
    begin_level(level);
    return true;
}

void GameRuntime::set_variable(u32 var, i32 value) noexcept {
    if (is_initialized() && var < blueprint_.var_names.size()) {
        header_->vars[var] = value;
        header_->level_start_vars[var] = value;
    }
}

void GameRuntime::load_level(u32 level) noexcept {
    if (is_initialized() && level < blueprint_.levels.size()) {
        header_->status = static_cast<u32>(Status::Playing);
        begin_level(level);
    }
}

void GameRuntime::begin_level(u32 level) noexcept {
    const Level& data = blueprint_.levels[level];
    GameHeader& h = *header_;
    h.level = level;
    h.level_tick = 0u;
    h.contact_count = 0u;
    ++h.attempt;
    h.music = data.music;
    std::fill(std::begin(h.delayed), std::end(h.delayed), Delayed{});
    std::fill(std::begin(h.rules_fired), std::end(h.rules_fired), 0ULL);
    std::fill(std::begin(h.rules_true), std::end(h.rules_true), 0ULL);
    std::copy(std::begin(h.vars), std::end(h.vars), h.level_start_vars);
    h.message = data.message.empty() ? kNone : kLevelMessage;
    h.message_ticks = data.message.empty() ? 0u : kLevelMessageTicks;

    world_.clear(hash_combine64(blueprint_.seed, h.attempt));
    world_.set_bounds(AABB{data.bounds.min - Vec2{kWorldMargin, kWorldMargin},
                           data.bounds.max + Vec2{kWorldMargin, kWorldMargin}});
    for (u32 k = 0; k < data.entities.size(); ++k) {
        const Placement& e = data.entities[k];
        if (const EntityId id = spawn(e.prefab, e.position, e.half, Vec2{}); id.is_valid()) {
            actors_[id.index()].flags |= ACTOR_PLACED;
            actors_[id.index()].placement = k;
        }
    }
}

ecs::EntityDesc GameRuntime::describe(const Prefab& prefab, Vec2 position, Vec2 half, Vec2 velocity) const noexcept {
    ecs::EntityDesc d{};
    d.pos_x = position.x;
    d.pos_y = position.y;
    d.vel_x = velocity.x;
    d.vel_y = velocity.y;
    d.half_w = half.x;
    d.half_h = half.y;
    d.inv_mass = 1.0f;
    d.restitution = prefab.body == Body::Dynamic ? prefab.bounciness : 0.0f;
    d.tag = prefab.tag;
    d.is_static = prefab.body == Body::Static ? 1u : 0u;
    d.collider_active = prefab.body == Body::Sensor ? 0u : 1u;
    return d;
}

void GameRuntime::init_actor(Actor& actor, u32 prefab, Vec2 position, Vec2 half) const noexcept {
    actor = Actor{};
    actor.prefab = prefab;
    actor.health = blueprint_.prefabs[prefab].health;
    actor.path_index = 1u;
    actor.previous = position;
    actor.start = position;
    actor.start_half = half;
    actor.ground = position;
    actor.ground_half = half;
    actor.origin = position;
    actor.goal = position;
    if (blueprint_.prefabs[prefab].controller.type == ControllerType::Vehicle && blueprint_.side_view) {
        actor.facing = {0.0f, 1.0f};
    }
}

// ============================================================================
// Effects and view
// ============================================================================

void GameRuntime::emit(const Effect& effect) noexcept {
    if (effect_count_ < kMaxEffects) {
        effects_[effect_count_++] = effect;
    }
}

void GameRuntime::sound(u32 index) noexcept {
    if (index != kNone) {
        Effect e{};
        e.index = index;
        emit(e);
    }
}

void GameRuntime::cue(u32 dense, Cue what) noexcept {
    const u32 index = prefab_at(dense).cues[static_cast<usize>(what)];
    if (index != kNone) {
        Effect e{};
        e.index = index;
        e.at = {world_.transforms().pos_x[dense], world_.transforms().pos_y[dense]};
        e.has_place = true;
        emit(e);
    }
}

AABB GameRuntime::view() const noexcept {
    const Level& level = blueprint_.levels[header_->level];
    const AABB bounds = level.bounds;
    const Vec2 half = blueprint_.view_size * 0.5f;
    Vec2 focus = bounds.center();
    if (const u32 dense = level.camera.mode == CameraMode::Fixed ? kNone : player_dense(); dense != kNone) {
        focus = {world_.transforms().pos_x[dense], world_.transforms().pos_y[dense]};
    }
    if (level.camera.mode == CameraMode::Rooms) {
        const auto room = [](f32 at, f32 lo, f32 size) noexcept {
            return lo + (std::floor(std::max(at - lo, 0.0f) / size) + 0.5f) * size;
        };
        focus = {room(focus.x, bounds.min.x, 2.0f * half.x), room(focus.y, bounds.min.y, 2.0f * half.y)};
    } else if (level.camera.mode == CameraMode::Scroll) {
        const f32 seconds = static_cast<f32>(header_->level_tick) * kDt;
        const Vec2 speed = level.camera.speed;
        focus.x = speed.x == 0.0f ? focus.x : (speed.x > 0.0f ? bounds.min.x + half.x : bounds.max.x - half.x) + speed.x * seconds;
        focus.y = speed.y == 0.0f ? focus.y : (speed.y > 0.0f ? bounds.min.y + half.y : bounds.max.y - half.y) + speed.y * seconds;
    }
    const auto inside = [](f32 at, f32 lo, f32 hi, f32 reach) noexcept {
        return hi - lo <= 2.0f * reach ? (lo + hi) * 0.5f : std::clamp(at, lo + reach, hi - reach);
    };
    return AABB::from_center_half_extents(
        {inside(focus.x, bounds.min.x, bounds.max.x, half.x), inside(focus.y, bounds.min.y, bounds.max.y, half.y)}, half);
}

EntityId GameRuntime::spawn(u32 prefab, Vec2 position, Vec2 half, Vec2 velocity) noexcept {
    ecs::EntityDesc d = describe(blueprint_.prefabs[prefab], position, half, velocity);
    d.flags = prefab;
    const EntityId id = world_.spawn_entity(d);
    if (!id.is_valid()) {
        ++header_->dropped;
        return id;
    }
    init_actor(actors_[id.index()], prefab, position, half);
    return id;
}

// ============================================================================
// Queries
// ============================================================================

const Actor* GameRuntime::actor(EntityId id) const noexcept {
    return world_.is_alive(id) ? &actors_[id.index()] : nullptr;
}

AABB GameRuntime::box(u32 dense) const noexcept {
    const auto& tr = world_.transforms();
    const auto& col = world_.colliders();
    return AABB::from_center_half_extents({tr.pos_x[dense], tr.pos_y[dense]},
                                          {col.half_w[dense], col.half_h[dense]});
}

// The first person's player if there are two. Not simply the first one found: the order of the
// entities changes whenever one is destroyed.
u32 GameRuntime::player_dense() const noexcept {
    const u32 count = world_.entity_count();
    u32 best = kNone;
    for (u32 i = 0; i < count; ++i) {
        if (!has_bit(blueprint_.player_mask, actor_at(i).prefab) || !is_live(i)) {
            continue;
        }
        const u32 person = prefab_at(i).controller.player;
        const u32 before = best == kNone ? 0u : prefab_at(best).controller.player;
        if (best == kNone || person < before ||
            (person == before && world_.entity_at(i).index() < world_.entity_at(best).index())) {
            best = i;
        }
    }
    return best;
}

EntityId GameRuntime::player() const noexcept {
    const u32 dense = is_initialized() ? player_dense() : kNone;
    return dense == kNone ? EntityId::invalid() : world_.entity_at(dense);
}

u32 GameRuntime::count(u64 prefab_mask) const noexcept {
    u32 n = 0u;
    const u32 total = world_.entity_count();
    for (u32 i = 0; i < total; ++i) {
        n += (has_bit(prefab_mask, actor_at(i).prefab) && is_live(i)) ? 1u : 0u;
    }
    return n;
}

i32 GameRuntime::variable(u32 var) const noexcept {
    if (var < blueprint_.var_names.size()) {
        return header_->vars[var];
    }
    switch (var) {
        case VAR_LIVES: return header_->lives;
        case VAR_LEVEL: return static_cast<i32>(header_->level + 1u);
        case VAR_TIME: return static_cast<i32>(header_->level_tick / kTicksPerSecond);
        case VAR_TIME_LEFT: {
            const u32 limit = blueprint_.time_limit_ticks;
            const u32 left = limit > header_->level_tick ? limit - header_->level_tick : 0u;
            return static_cast<i32>((left + kTicksPerSecond - 1u) / kTicksPerSecond);
        }
        case VAR_HEALTH: {
            const u32 dense = player_dense();
            return dense == kNone ? 0 : actor_at(dense).health;
        }
        default: return 0;
    }
}

std::string_view GameRuntime::message() const noexcept {
    if (header_->message_ticks == 0u) {
        return {};
    }
    if (header_->message == kLevelMessage) {
        return blueprint_.levels[header_->level].message;
    }
    return header_->message < blueprint_.texts.size() ? std::string_view(blueprint_.texts[header_->message])
                                                      : std::string_view{};
}

usize GameRuntime::expand_text(std::string_view text, char* out, usize capacity) const noexcept {
    usize n = 0u;
    for (usize i = 0; i < text.size() && n < capacity; ++i) {
        const usize close = text[i] == '{' ? text.find('}', i) : std::string_view::npos;
        if (close == std::string_view::npos) {
            out[n++] = text[i];
            continue;
        }
        const std::string_view name = text.substr(i + 1u, close - i - 1u);
        i32 value = 0;
        bool known = false;
        for (u32 v = 0; v < blueprint_.var_names.size(); ++v) {
            if (blueprint_.var_names[v] == name) {
                value = header_->vars[v];
                known = true;
            }
        }
        constexpr std::pair<std::string_view, u32> kBuiltins[] = {
            {"lives", VAR_LIVES}, {"level", VAR_LEVEL}, {"time", VAR_TIME},
            {"time_left", VAR_TIME_LEFT}, {"health", VAR_HEALTH}};
        for (const auto& [builtin, var] : kBuiltins) {
            if (builtin == name) {
                value = variable(var);
                known = true;
            }
        }
        if (!known) {
            out[n++] = text[i];
            continue;
        }
        const auto res = std::to_chars(out + n, out + capacity, value);
        if (res.ec != std::errc{}) {
            break;
        }
        n = static_cast<usize>(res.ptr - out);
        i = close;
    }
    return n;
}

// The nearest target of a creature that it can see.
u32 GameRuntime::find_target(const Scratch& s, u32 dense, const Behavior& b, Vec2 looking) const noexcept {
    const auto& tr = world_.transforms();
    const Vec2 from{tr.pos_x[dense], tr.pos_y[dense]};
    const u32 total = world_.entity_count();
    const bool narrow = b.view_angle < 360.0f;
    const f32 least = narrow ? rotated({1.0f, 0.0f}, b.view_angle * 0.5f).x : -1.0f;  // Cosine
    u32 best = kNone;
    f32 best_distance = b.radius > 0.0f ? b.radius * b.radius : 1e12f;
    for (u32 i = 0; i < total; ++i) {
        if (i == dense || !has_bit(b.targets, actor_at(i).prefab) || !is_live(i)) {
            continue;
        }
        const Vec2 way = Vec2{tr.pos_x[i], tr.pos_y[i]} - from;
        const f32 d = way.length_sq();
        if (d >= best_distance || (narrow && d > 0.0f && way.normalized().dot(looking) < least) ||
            (b.needs_sight && !can_see(s, dense, i))) {
            continue;
        }
        best_distance = d;
        best = i;
    }
    return best;
}

// Is there no solid on the straight line between two things?
bool GameRuntime::can_see(const Scratch& s, u32 dense, u32 target) const noexcept {
    const auto& tr = world_.transforms();
    const Vec2 from{tr.pos_x[dense], tr.pos_y[dense]};
    const Vec2 way = Vec2{tr.pos_x[target], tr.pos_y[target]} - from;
    for (u32 k = 0; k < s.solid_count; ++k) {
        const u32 i = s.solids[k];
        if (i == dense || i == target || prefab_at(i).one_way) {
            continue;
        }
        const AABB wall = box(i);
        const f32 start[2] = {from.x, from.y};
        const f32 step[2] = {way.x, way.y};
        const f32 low[2] = {wall.min.x, wall.min.y};
        const f32 high[2] = {wall.max.x, wall.max.y};
        f32 enter = 0.0f;
        f32 leave = 1.0f;
        for (u32 axis = 0; axis < 2u; ++axis) {
            if (step[axis] == 0.0f) {
                leave = start[axis] <= low[axis] || start[axis] >= high[axis] ? -1.0f : leave;
                continue;
            }
            const f32 t0 = (low[axis] - start[axis]) / step[axis];
            const f32 t1 = (high[axis] - start[axis]) / step[axis];
            enter = std::max(enter, std::min(t0, t1));
            leave = std::min(leave, std::max(t0, t1));
        }
        if (enter < leave) {
            return false;
        }
    }
    return true;
}

EntityId GameRuntime::find(u64 prefab_mask) const noexcept {
    EntityId best = EntityId::invalid();
    u32 oldest = 0u;
    const u32 total = world_.entity_count();
    for (u32 i = 0; i < total; ++i) {
        if (!has_bit(prefab_mask, actor_at(i).prefab) || !is_live(i)) {
            continue;
        }
        const EntityId id = world_.entity_at(i);
        if (!best.is_valid() || actor_at(i).age > oldest || (actor_at(i).age == oldest && id.index() < best.index())) {
            best = id;
            oldest = actor_at(i).age;
        }
    }
    return best;
}

std::string_view GameRuntime::label(u32 dense) const noexcept {
    const Actor& actor = actor_at(dense);
    const std::vector<Placement>& placed = blueprint_.levels[header_->level].entities;
    u32 text = prefab_at(dense).text;
    if (actor.placement < placed.size() && placed[actor.placement].text != kNone &&
        placed[actor.placement].prefab == actor.prefab) {  // Not after it has become something else
        text = placed[actor.placement].text;
    }
    return text < blueprint_.texts.size() ? std::string_view(blueprint_.texts[text]) : std::string_view{};
}

// Health of a party of the event, or of the weakest of a group. False if there is nobody.
bool GameRuntime::health_of(const Condition& c, EntityId a, EntityId b, i32& out) const noexcept {
    if (c.party != kNone) {
        const Actor* actor = this->actor(c.party == 0u ? a : b);
        out = actor != nullptr ? actor->health : 0;
        return actor != nullptr;
    }
    bool found = false;
    const u32 total = world_.entity_count();
    for (u32 i = 0; i < total; ++i) {
        if (has_bit(c.selector, actor_at(i).prefab) && is_live(i)) {
            out = found ? std::min(out, actor_at(i).health) : actor_at(i).health;
            found = true;
        }
    }
    return found;
}

bool GameRuntime::shows(const HudItem& item) const noexcept {
    if ((item.levels >> header_->level & 1u) == 0u || (item.bar_of != 0u && !find(item.bar_of).is_valid())) {
        return false;
    }
    for (const Condition& c : item.conditions) {
        const i32 value = c.value.var != kNone ? variable(c.value.var) : c.value.value;
        i32 is = 0;
        switch (c.type) {
            case ConditionType::Var: is = variable(c.var); break;
            case ConditionType::Count: is = static_cast<i32>(count(c.selector)); break;
            case ConditionType::Health:
                if (!health_of(c, EntityId::invalid(), EntityId::invalid(), is)) {
                    return false;
                }
                break;
            default: break;
        }
        if (!compare(is, c.op, value)) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// Movement
// ============================================================================

bool GameRuntime::prepare_scratch(Scratch& s) noexcept {
    s.capacity = capacity_;
    s.solids = scratch_.alloc_array<u32>(capacity_);
    s.deaths = scratch_.alloc_array<EntityId>(capacity_);
    s.exits = scratch_.alloc_array<EntityId>(capacity_);
    s.contacts = scratch_.alloc_array<Contact>(contact_capacity_);
    s.ended = scratch_.alloc_array<u8>(contact_capacity_);
    s.shots = scratch_.alloc_array<Contact>(capacity_);
    s.carried = scratch_.alloc_array<u8>(capacity_);
    s.zones = scratch_.alloc_array<u32>(capacity_);
    s.wind = scratch_.alloc_array<Vec2>(capacity_);
    s.seen = scratch_.alloc_array<u32>(capacity_);
    if (s.solids == nullptr || s.deaths == nullptr || s.exits == nullptr || s.contacts == nullptr ||
        s.shots == nullptr || s.carried == nullptr || s.zones == nullptr ||
        s.wind == nullptr || s.seen == nullptr || s.ended == nullptr) {
        return false;
    }
    std::fill_n(s.carried, capacity_, static_cast<u8>(0u));
    std::fill_n(s.wind, capacity_, Vec2{});
    return true;
}

void GameRuntime::collect_solids(Scratch& s) noexcept {
    const u32 total = world_.entity_count();
    for (u32 i = 0; i < total; ++i) {
        const Body body = prefab_at(i).body;
        if (body == Body::Static || body == Body::Dynamic) {
            s.solids[s.solid_count++] = i;
        } else if (prefab_at(i).zone.type != ZoneType::None) {
            s.zones[s.zone_count++] = i;
        }
    }
}

bool GameRuntime::is_free(const Scratch& s, AABB area, u32 ignore) const noexcept {
    for (u32 k = 0; k < s.solid_count; ++k) {
        const u32 i = s.solids[k];
        if (i == ignore || prefab_at(i).one_way) {
            continue;
        }
        const AABB other = box(i);
        if (area.min.x < other.max.x && area.max.x > other.min.x && area.min.y < other.max.y &&
            area.max.y > other.min.y) {
            return false;
        }
    }
    return true;
}

// Moves along one axis (0 = x, 1 = y) until the first solid. Returns true if blocked.
bool GameRuntime::move_axis(Scratch& s, u32 dense, u32 axis, f32 distance, u64 extra_solids, u32* hit) noexcept {
    if (distance == 0.0f) {
        return false;
    }
    auto& tr = world_.transforms();
    const auto& col = world_.colliders();
    const AABB me = box(dense);
    const u32 buttons = prefab_at(dense).controller.player != 0u ? s.input.buttons2 : s.input.buttons;
    const bool drops_through = has_bit(blueprint_.player_mask, actor_at(dense).prefab) && (buttons & BUTTON_DOWN) != 0u;
    f32 travel = std::fabs(distance);
    u32 blocker = kNone;

    // On a grid, the crate that is being pushed moves ahead later in the same tick.
    const auto pushes = [&](u32 i) noexcept {
        const Actor& actor = actor_at(dense);
        const Controller& c = prefab_at(dense).controller;
        if (c.type != ControllerType::Grid || (actor.flags & actor_at(i).flags & ACTOR_GLIDING) == 0u ||
            prefab_at(i).body != Body::Dynamic) {
            return false;
        }
        const Vec2 ahead = actor_at(i).goal - actor.goal;
        return ahead.x * actor.heading.x + ahead.y * actor.heading.y > 0.5f * c.cell;
    };
    const auto consider = [&](u32 i) noexcept {
        if (i == dense || pushes(i)) {
            return;
        }
        const AABB other = box(i);
        const f32 across = axis == 0u ? std::min(me.max.y, other.max.y) - std::max(me.min.y, other.min.y)
                                      : std::min(me.max.x, other.max.x) - std::max(me.min.x, other.min.x);
        if (across <= kSkin) {
            return;
        }
        const f32 gap = axis == 0u ? (distance > 0.0f ? other.min.x - me.max.x : me.min.x - other.max.x)
                                   : (distance > 0.0f ? other.min.y - me.max.y : me.min.y - other.max.y);
        if (gap < -kSnap || gap >= travel) {
            return;
        }
        if (prefab_at(i).one_way && (axis == 0u || distance > 0.0f || drops_through)) {
            return;
        }
        travel = std::max(gap, 0.0f);
        blocker = i;
    };
    for (u32 k = 0; k < s.solid_count; ++k) {
        consider(s.solids[k]);
    }
    if (axis == 1u && distance < 0.0f && !drops_through && blueprint_.side_view) {
        // One can stand on the upper end of a ladder.
        for (u32 k = 0; k < s.zone_count; ++k) {
            const u32 i = s.zones[k];
            if (prefab_at(i).zone.type != ZoneType::Ladder || me.min.y - box(i).max.y < -kSnap ||
                me.min.y - box(i).max.y >= travel) {
                continue;
            }
            const AABB above = AABB::from_center_half_extents({box(i).center().x, box(i).max.y + 0.05f}, {0.01f, 0.01f});
            bool goes_on = false;
            for (u32 n = 0; n < s.zone_count && !goes_on; ++n) {
                goes_on = s.zones[n] != i && prefab_at(s.zones[n]).zone.type == ZoneType::Ladder && box(s.zones[n]).overlaps(above);
            }
            if (!goes_on) {
                consider(i);
            }
        }
    }
    if (extra_solids != 0u) {
        const u32 total = world_.entity_count();
        for (u32 i = 0; i < total; ++i) {
            if (has_bit(extra_solids, actor_at(i).prefab) && prefab_at(i).body == Body::Kinematic && is_live(i)) {
                consider(i);
            }
        }
    }

    f32& position = axis == 0u ? tr.pos_x[dense] : tr.pos_y[dense];
    if (blocker == kNone) {
        position += distance;
        return false;
    }
    const AABB other = box(blocker);
    const f32 half = axis == 0u ? col.half_w[dense] : col.half_h[dense];
    const f32 low = axis == 0u ? other.min.x : other.min.y;
    const f32 high = axis == 0u ? other.max.x : other.max.y;
    position = distance > 0.0f ? low - half : high + half;
    if (hit != nullptr) {
        *hit = blocker;
    }
    return true;
}

// Moves towards the next point of a path at constant speed. Returns true if the position changed.
bool GameRuntime::follow_path(u32 dense, const Behavior& behavior) noexcept {
    Actor& actor = actor_ref(dense);
    auto& tr = world_.transforms();
    // The spawn position is the first point unless the list already starts with it.
    const u32 implicit = behavior.points[0] == Vec2{} ? 0u : 1u;
    const u32 total = behavior.point_count + implicit;
    if (total < 2u) {
        return false;
    }
    if (actor.path_index >= total) {
        actor.path_index = 0u;
        actor.path_reverse = 0u;
    }
    const Vec2 before{tr.pos_x[dense], tr.pos_y[dense]};
    Vec2 position = before;
    f32 left = behavior.speed * kDt;
    for (u32 guard = 0; guard < kMaxPathPoints && left > 0.0f; ++guard) {
        const u32 index = actor.path_index;
        const Vec2 offset = index < implicit ? Vec2{} : behavior.points[index - implicit];
        const Vec2 target = actor.origin + offset;
        const Vec2 delta = target - position;
        const f32 distance = delta.length();
        if (distance > left) {
            position += delta * (left / distance);
            break;
        }
        position = target;
        left -= distance;
        if (behavior.loop) {
            actor.path_index = (index + 1u) % total;
        } else {
            if (index + 1u >= total) {
                actor.path_reverse = 1u;
            } else if (index == 0u) {
                actor.path_reverse = 0u;
            }
            actor.path_index = actor.path_reverse != 0u ? index - 1u : index + 1u;
        }
    }
    tr.pos_x[dense] = position.x;
    tr.pos_y[dense] = position.y;
    return position != before;
}

// Moves static bodies that follow a path, together with whatever stands on them or is in their way.
void GameRuntime::move_platforms(Scratch& s) noexcept {
    auto& tr = world_.transforms();
    const auto& vel = world_.velocities();
    const u32 total = world_.entity_count();
    for (u32 k = 0; k < s.solid_count; ++k) {
        const u32 platform = s.solids[k];
        const Prefab& prefab = prefab_at(platform);
        const Behavior* path = prefab.body == Body::Static ? find_behavior(prefab, BehaviorType::Path) : nullptr;
        if (path == nullptr) {
            continue;
        }
        const AABB old_box = box(platform);
        if (!follow_path(platform, *path)) {
            continue;
        }
        const AABB new_box = box(platform);
        const Vec2 delta = new_box.min - old_box.min;
        for (u32 i = 0; i < total; ++i) {
            const Body body = prefab_at(i).body;
            if (body != Body::Kinematic && body != Body::Dynamic) {
                continue;
            }
            const AABB rider = box(i);
            const bool on_top = blueprint_.side_view && std::fabs(rider.min.y - old_box.max.y) <= kTouchMargin &&
                                rider.max.x > old_box.min.x && rider.min.x < old_box.max.x &&
                                vel.vel_y[i] <= 0.01f;
            if (on_top) {
                // A platform may consist of several tiles; only one of them carries the rider.
                const bool carry_x = (s.carried[i] & 1u) == 0u;
                const bool carry_y = (s.carried[i] & 2u) == 0u;
                const Vec2 before{tr.pos_x[i], tr.pos_y[i]};
                if (body == Body::Dynamic) {
                    tr.pos_x[i] += carry_x ? delta.x : 0.0f;
                    tr.pos_y[i] += carry_y ? delta.y : 0.0f;
                } else {
                    u32 below = kNone;
                    (void)move_axis(s, i, 1u, carry_y ? delta.y : 0.0f, 0u, &below);
                    if (below != kNone && delta.y < 0.0f && find_behavior(prefab_at(below), BehaviorType::Path) != nullptr &&
                        std::fabs(tr.pos_y[i] - before.y) <= 0.5f * std::fabs(delta.y)) {
                        continue;  // The next tile is still in the way; it will carry the rider in both directions
                    }
                    (void)move_axis(s, i, 0u, carry_x ? delta.x : 0.0f, 0u, nullptr);
                }
                // Blocked by the next tile, which has yet to move, it only shifts by a rounding error.
                const bool moved_x = std::fabs(tr.pos_x[i] - before.x) > 0.5f * std::fabs(delta.x);
                const bool moved_y = std::fabs(tr.pos_y[i] - before.y) > 0.5f * std::fabs(delta.y);
                s.carried[i] = static_cast<u8>(s.carried[i] | (moved_x ? 1u : 0u) | (moved_y ? 2u : 0u));
                continue;
            }
            if (prefab.one_way || body == Body::Dynamic) {
                continue;  // step_physics() pushes dynamic bodies out itself
            }
            const f32 overlap_x = std::min(rider.max.x, new_box.max.x) - std::max(rider.min.x, new_box.min.x);
            const f32 overlap_y = std::min(rider.max.y, new_box.max.y) - std::max(rider.min.y, new_box.min.y);
            if (overlap_x <= kSkin || overlap_y <= kSkin) {
                continue;
            }
            if (overlap_x < overlap_y) {
                const bool to_right = rider.center().x > new_box.center().x;
                (void)move_axis(s, i, 0u, to_right ? overlap_x : -overlap_x, 0u, nullptr);
            } else {
                const bool to_top = rider.center().y > new_box.center().y;
                (void)move_axis(s, i, 1u, to_top ? overlap_y : -overlap_y, 0u, nullptr);
            }
        }
    }
}

void GameRuntime::fire(Scratch& s, u32 dense, u32 projectile, f32 speed, Vec2 aim, u32 count, f32 spread) noexcept {
    cue(dense, Cue::Shoot);
    const auto& tr = world_.transforms();
    const auto& col = world_.colliders();
    const Vec2 half = blueprint_.prefabs[projectile].half;
    const Vec2 from{tr.pos_x[dense], tr.pos_y[dense]};
    // Start at the edge of the shooter in the firing direction.
    const Vec2 reach{col.half_w[dense] + half.x, col.half_h[dense] + half.y};
    // A full circle would put the last shot on top of the first one.
    const f32 gap = count < 2u ? 0.0f : spread / static_cast<f32>(spread >= 360.0f ? count : count - 1u);
    for (u32 n = 0; n < count; ++n) {
        const Vec2 direction = count < 2u ? aim : rotated(aim, static_cast<f32>(n) * gap - (spread >= 360.0f ? 0.0f : spread * 0.5f));
        const f32 ax = std::fabs(direction.x);
        const f32 ay = std::fabs(direction.y);
        f32 distance = 0.0f;
        if (ax * reach.y > ay * reach.x) {
            distance = reach.x / ax;
        } else if (ay > 0.0f) {
            distance = reach.y / ay;
        }
        const EntityId id = spawn(projectile, from + direction * distance, half, direction * speed);
        if (id.is_valid()) {
            actors_[id.index()].facing = direction;
            actors_[id.index()].previous = from;  // So that it cannot start behind a thin target
            if (s.shot_count < s.capacity) {
                s.shots[s.shot_count++] = Contact{id.raw, world_.entity_at(dense).raw};
            }
        }
    }
}

// Finds out what the zones around an entity do to it. Sets the flag for water and fills the scratch
// members ladder, wind and left_water.
void GameRuntime::sense_zones(Scratch& s, u32 dense) noexcept {
    Actor& actor = actor_ref(dense);
    const bool swam = (actor.flags & ACTOR_SWIMMING) != 0u;
    s.ladder = kNone;
    s.left_water = false;
    if (s.zone_count == 0u && !swam) {
        return;
    }
    const AABB me = box(dense);
    const Vec2 center = me.center();
    u32 water = kNone;
    for (u32 k = 0; k < s.zone_count; ++k) {
        const u32 i = s.zones[k];
        const AABB zone = box(i);
        const ZoneType type = prefab_at(i).zone.type;
        if (type == ZoneType::Ladder) {
            if (center.x > zone.min.x && center.x < zone.max.x && me.min.y < zone.max.y && me.max.y > zone.min.y) {
                s.ladder = i;
            }
        } else if (zone.contains(center)) {
            if (type == ZoneType::Water) {
                water = i;
            } else {
                s.wind[dense] = prefab_at(i).zone.speed;
            }
        }
    }
    if (water != kNone && !swam && has_bit(blueprint_.player_mask, actor.prefab)) {
        cue(water, Cue::Land);
    }
    s.left_water = swam && water == kNone;
    actor.flags = (actor.flags & ~static_cast<u32>(ACTOR_SWIMMING)) | (water != kNone ? static_cast<u32>(ACTOR_SWIMMING) : 0u);
}

// Goes on with a dash or starts one. Returns true while it lasts; then nothing else controls the speed.
bool GameRuntime::dash(Scratch& s, u32 dense, Vec2 direction) noexcept {
    Actor& actor = actor_ref(dense);
    const Controller& c = prefab_at(dense).controller;
    auto& vel = world_.velocities();
    if (actor.dash > 0u) {
        if (--actor.dash == 0u) {
            vel.vel_x[dense] = std::clamp(vel.vel_x[dense], -c.speed, c.speed);
            vel.vel_y[dense] = std::clamp(vel.vel_y[dense], -c.speed, c.speed);
        }
        return actor.dash > 0u;
    }
    if (c.dash_speed <= 0.0f || actor.dash_wait > 0u || !s.pressed(c.dash_button) || direction == Vec2{}) {
        return false;
    }
    actor.dash = c.dash_ticks;
    actor.dash_wait = c.dash_ticks + c.dash_cooldown_ticks;
    actor.flags &= ~static_cast<u32>(ACTOR_CLIMBING | ACTOR_JUMP_HELD);
    vel.vel_x[dense] = direction.x * c.dash_speed;
    vel.vel_y[dense] = direction.y * c.dash_speed;
    cue(dense, Cue::Dash);
    return true;
}

void GameRuntime::control_platformer(Scratch& s, u32 dense) noexcept {
    Actor& actor = actor_ref(dense);
    const Prefab& prefab = prefab_at(dense);
    const Controller& c = prefab.controller;
    auto& vel = world_.velocities();
    const Vec2 move = s.direction();
    const bool grounded = (actor.flags & ACTOR_GROUNDED) != 0u;
    const bool swims = (actor.flags & ACTOR_SWIMMING) != 0u;
    const f32 gravity = blueprint_.gravity * std::max(prefab.gravity_scale, 0.0f);
    const f32 direction = c.auto_run ? 1.0f : move.x;
    if (direction != 0.0f && actor.locked == 0u) {
        actor.facing = {direction, 0.0f};
    }
    if (dash(s, dense, {actor.facing.x < 0.0f ? -1.0f : 1.0f, 0.0f})) {
        return;
    }

    // Ladders. The up key may be a jump key, too: on a ladder it only climbs.
    if (s.ladder == kNone) {
        if ((actor.flags & ACTOR_CLIMBING) != 0u) {
            actor.flags &= ~static_cast<u32>(ACTOR_CLIMBING);
            vel.vel_y[dense] = std::min(vel.vel_y[dense], 0.0f);  // Stops on top instead of hopping
        }
    } else if (actor.locked == 0u && (move.y > 0.0f || (move.y < 0.0f && !grounded))) {
        actor.flags |= ACTOR_CLIMBING;
    } else if (grounded || actor.locked > 0u) {
        actor.flags &= ~static_cast<u32>(ACTOR_CLIMBING);
    }
    if ((actor.flags & ACTOR_CLIMBING) != 0u) {
        actor.jump_buffer = 0u;
        actor.coyote = 0u;
        actor.jumps_used = 0u;
        actor.flags &= ~static_cast<u32>(ACTOR_JUMP_HELD);
        if (move.y == 0.0f && s.pressed(BUTTON_JUMP)) {
            actor.flags &= ~static_cast<u32>(ACTOR_CLIMBING);
            actor.coyote = 1u;
            actor.jump_buffer = 1u;  // Jumps off below
        } else {
            // Drawn to the middle, so that it fits through a narrow hole above.
            const f32 off = box(s.ladder).center().x - world_.transforms().pos_x[dense];
            vel.vel_x[dense] = move.x != 0.0f ? move.x * c.speed * 0.6f : std::clamp(off / kDt, -3.0f, 3.0f);
            vel.vel_y[dense] = move.y * c.climb_speed;
            return;
        }
    }

    if (actor.locked == 0u) {
        const f32 hold = actor.friction >= 1.0f ? 1.0f : 0.04f + 0.96f * actor.friction;
        const f32 step = c.acceleration * (grounded ? hold : c.air_control) * kDt;
        vel.vel_x[dense] = approach(vel.vel_x[dense], direction * (swims ? c.speed * kSwimSpeed : c.speed), step);
    }

    if (swims) {
        const bool up = s.held(BUTTON_JUMP | BUTTON_UP);
        if (up || s.held(BUTTON_DOWN)) {
            vel.vel_y[dense] = approach(vel.vel_y[dense], (up ? c.speed : -c.speed) * kSwimSpeed, c.acceleration * 0.5f * kDt);
        }
        actor.coyote = 0u;
        actor.jump_buffer = 0u;
        actor.jumps_used = 0u;
        return;
    }
    if (s.left_water && s.held(BUTTON_JUMP | BUTTON_UP) && vel.vel_y[dense] > 0.0f) {
        vel.vel_y[dense] = std::max(vel.vel_y[dense], launch_speed(gravity, c.jump_height * 0.75f));  // Out onto the shore
        actor.jumps_used = 1u;
    }

    if (c.wall_jump) {
        constexpr u32 kWalls = ACTOR_WALL_LEFT | ACTOR_WALL_RIGHT;
        const bool pressed_on = !grounded && move.x != 0.0f && (actor.flags & ACTOR_HIT_X) != 0u;
        if (pressed_on) {
            actor.flags = (actor.flags & ~kWalls) | (move.x < 0.0f ? ACTOR_WALL_LEFT : ACTOR_WALL_RIGHT);
            actor.wall_time = c.coyote_ticks + 1u;
            vel.vel_y[dense] = std::max(vel.vel_y[dense], -kWallSlideSpeed);
        } else {
            actor.wall_time = grounded || actor.wall_time == 0u ? 0u : actor.wall_time - 1u;
            actor.flags &= actor.wall_time == 0u ? ~kWalls : ~0u;
        }
    }

    if (grounded) {
        actor.coyote = c.coyote_ticks + 1u;
        actor.jumps_used = 0u;
    }
    if (s.pressed(BUTTON_JUMP)) {
        actor.jump_buffer = c.buffer_ticks + 1u;
    }
    if (actor.jump_buffer > 0u) {
        const bool first = actor.coyote > 0u && actor.jumps_used == 0u;
        const bool off_wall = !first && actor.wall_time > 0u;
        const u32 used = first || off_wall ? 0u : std::max(actor.jumps_used, 1u);
        if (used < c.max_jumps) {
            vel.vel_y[dense] = launch_speed(gravity, c.jump_height);
            actor.jumps_used = used + 1u;
            actor.jump_buffer = 0u;
            actor.coyote = 0u;
            actor.flags = (actor.flags & ~ACTOR_GROUNDED) | ACTOR_JUMP_HELD;
            cue(dense, Cue::Jump);
            if (off_wall) {
                const f32 away = (actor.flags & ACTOR_WALL_LEFT) != 0u ? 1.0f : -1.0f;
                vel.vel_x[dense] = away * c.speed;
                actor.facing = {away, 0.0f};
                actor.locked = 9u;
                actor.wall_time = 0u;
                actor.flags &= ~static_cast<u32>(ACTOR_WALL_LEFT | ACTOR_WALL_RIGHT);
            }
        }
    }
    if ((actor.flags & ACTOR_JUMP_HELD) != 0u) {
        if (vel.vel_y[dense] <= 0.0f) {
            actor.flags &= ~ACTOR_JUMP_HELD;
        } else if (!s.held(BUTTON_JUMP)) {
            vel.vel_y[dense] *= c.jump_cut;
            actor.flags &= ~ACTOR_JUMP_HELD;
        }
    }
    actor.coyote -= actor.coyote > 0u ? 1u : 0u;
    actor.jump_buffer -= actor.jump_buffer > 0u ? 1u : 0u;
}

void GameRuntime::control_topdown(Scratch& s, u32 dense) noexcept {
    Actor& actor = actor_ref(dense);
    const Prefab& prefab = prefab_at(dense);
    const Controller& c = prefab.controller;
    auto& vel = world_.velocities();
    const auto& tr = world_.transforms();
    const bool moves_x = c.axis != Axis::Y;
    const bool moves_y = c.axis != Axis::X && (!blueprint_.side_view || prefab.gravity_scale == 0.0f);
    Vec2 direction = s.direction();
    f32 speed = (actor.flags & ACTOR_SWIMMING) != 0u ? c.speed * kSwimSpeed : c.speed;
    if (c.follow_mouse) {
        direction = s.input.mouse - Vec2{tr.pos_x[dense], tr.pos_y[dense]};
    }
    direction = {moves_x || c.axis == Axis::Both ? direction.x : 0.0f, c.axis == Axis::X ? 0.0f : direction.y};
    if (c.follow_mouse) {
        const f32 distance = direction.length();
        speed = std::min(speed, distance / kDt);  // Arrives without overshooting
        direction = distance > 0.02f ? direction / distance : Vec2{};
    } else if (direction.x != 0.0f && direction.y != 0.0f) {
        direction = direction.normalized();
    }
    if (dash(s, dense, direction == Vec2{} ? actor.facing : direction)) {
        return;
    }
    if (actor.locked > 0u) {
        vel.vel_x[dense] *= 0.95f;
        vel.vel_y[dense] *= moves_y ? 0.95f : 1.0f;
        return;
    }
    const f32 step = c.follow_mouse ? 2.0f * kMaxSpeed : c.acceleration * kDt;
    if (moves_x) {
        vel.vel_x[dense] = approach(vel.vel_x[dense], direction.x * speed, step);
    }
    if (moves_y) {
        vel.vel_y[dense] = approach(vel.vel_y[dense], direction.y * speed, step);
    }
    if (direction != Vec2{}) {
        actor.facing = direction;
    }
}

// Left and right turn, up and down accelerate along the direction it is facing.
void GameRuntime::control_vehicle(Scratch& s, u32 dense) noexcept {
    Actor& actor = actor_ref(dense);
    const Controller& c = prefab_at(dense).controller;
    auto& vel = world_.velocities();
    const Vec2 move = s.direction();
    if (move.x != 0.0f) {
        const Vec2 turned = rotated(actor.facing, -move.x * c.turn_speed * kDt).normalized();
        actor.facing = turned == Vec2{} ? actor.facing : turned;
    }
    Vec2 v{vel.vel_x[dense], vel.vel_y[dense]};
    const f32 before = v.length();
    f32 ahead = v.x * actor.facing.x + v.y * actor.facing.y;
    Vec2 side = v - actor.facing * ahead;
    const f32 keep = std::max(0.0f, 1.0f - c.drag * kDt);
    if (move.y != 0.0f) {
        const f32 was = ahead;
        ahead += move.y * c.acceleration * (move.y > 0.0f ? 1.0f : 0.6f) * kDt;
        ahead = move.y < 0.0f && c.grip > 0.0f ? std::max(ahead, std::min(-0.4f * c.speed, was)) : ahead;  // Slow in reverse
    } else {
        ahead *= keep;
    }
    const f32 grip = actor.locked > 0u ? 0.0f : c.grip;  // Pushed: slides for a moment
    side = side * (keep * (1.0f - grip * grip * grip));
    v = actor.facing * ahead + side;
    // Not faster by its own power; falling or being pushed may be faster.
    const f32 most = std::max(c.speed, before);
    if (const f32 now = v.length(); now > most) {
        v = v * (most / now);
    }
    vel.vel_x[dense] = v.x;
    vel.vel_y[dense] = v.y;
}

// Sets the speed with which an entity reaches its goal in time. Returns false if it is not on the way.
bool GameRuntime::glide(u32 dense) noexcept {
    Actor& actor = actor_ref(dense);
    auto& tr = world_.transforms();
    auto& vel = world_.velocities();
    if ((actor.flags & ACTOR_GLIDING) == 0u) {
        return false;
    }
    const Vec2 delta = actor.goal - Vec2{tr.pos_x[dense], tr.pos_y[dense]};
    if (actor.step == 0u) {
        actor.flags &= ~static_cast<u32>(ACTOR_GLIDING);
        vel.vel_x[dense] = 0.0f;
        vel.vel_y[dense] = 0.0f;
        if (delta.length_sq() < 0.05f * 0.05f) {  // Free of rounding errors
            tr.pos_x[dense] = actor.goal.x;
            tr.pos_y[dense] = actor.goal.y;
        }
        return false;
    }
    const f32 time = static_cast<f32>(actor.step) * kDt;
    vel.vel_x[dense] = std::clamp(delta.x / time, -kMaxSpeed, kMaxSpeed);
    vel.vel_y[dense] = std::clamp(delta.y / time, -kMaxSpeed, kMaxSpeed);
    --actor.step;
    return true;
}

// How far a grid player that has left the level has to be moved to appear on the other side. It
// stays on the grid, as levels are a whole number of cells large.
static Vec2 wrapped(Vec2 at, const AABB& bounds) noexcept {
    const Vec2 size = bounds.max - bounds.min;
    return {at.x < bounds.min.x ? size.x : (at.x >= bounds.max.x ? -size.x : 0.0f),
            at.y < bounds.min.y ? size.y : (at.y >= bounds.max.y ? -size.y : 0.0f)};
}

// Starts to move one cell further if there is room, pushing a single dynamic body along.
static Vec2 on_grid(Vec2 at, Vec2 start, f32 cell) noexcept;

bool GameRuntime::begin_step(Scratch& s, u32 dense, Vec2 direction) noexcept {
    const Prefab& prefab = prefab_at(dense);
    const Controller& c = prefab.controller;
    const AABB bounds = blueprint_.levels[header_->level].bounds;
    const Vec2 shift = direction * c.cell;
    const auto moved = [&](u32 i) noexcept {
        const Vec2 half{world_.colliders().half_w[i] - 0.02f, world_.colliders().half_h[i] - 0.02f};
        Vec2 from = i == dense ? actor_at(i).goal : box(i).center();
        if (i != dense && std::max(half.x, half.y) <= c.cell * 0.5f) {
            from = on_grid(from, actor_at(dense).goal, c.cell);  // Somebody may have shoved it off its cell
        }
        return AABB::from_center_half_extents(from + shift, half);
    };
    const auto inside = [&](AABB area) noexcept {
        return area.min.x >= bounds.min.x && area.min.y >= bounds.min.y && area.max.x <= bounds.max.x && area.max.y <= bounds.max.y;
    };
    AABB area = moved(dense);
    if (prefab.on_exit == ExitPolicy::Clamp && !inside(area)) {
        return false;
    }
    if (prefab.on_exit == ExitPolicy::Wrap) {  // What counts is what is on the other side
        const Vec2 other_side = wrapped(area.center(), bounds);
        area = AABB{area.min + other_side, area.max + other_side};
    }
    u32 crate = kNone;
    for (u32 k = 0; k < s.solid_count; ++k) {
        const u32 i = s.solids[k];
        if (prefab_at(i).body == Body::Dynamic && (actor_at(i).flags & ACTOR_GLIDING) != 0u &&
            area.overlaps(AABB::from_center_half_extents(actor_at(i).goal, {world_.colliders().half_w[i] - 0.02f,
                                                                            world_.colliders().half_h[i] - 0.02f}))) {
            return false;  // The other player is pushing a crate into this cell
        }
        if (prefab_at(i).body == Body::Dynamic && (actor_at(i).flags & ACTOR_GLIDING) != 0u) {  // Or out of it: not even a corner is left
            constexpr f32 kWhole = 0.02f - kSkin;
            if (AABB{area.min - Vec2{kWhole, kWhole}, area.max + Vec2{kWhole, kWhole}}.overlaps(box(i))) {
                return false;
            }
        }
        if (prefab_at(i).one_way || !area.overlaps(box(i))) {
            continue;
        }
        if (prefab_at(i).body != Body::Dynamic || crate != kNone || (actor_at(i).flags & ACTOR_GLIDING) != 0u ||
            !inside(moved(i)) || !is_free(s, moved(i), i)) {
            return false;
        }
        crate = i;
    }
    if (crate != kNone) {
        // Creatures and the other player are no solids, but would squeeze the crate out of its cell.
        const AABB cell = moved(crate);
        for (u32 i = 0; i < world_.entity_count(); ++i) {
            if (i == dense || i == crate || !is_live(i)) {
                continue;
            }
            const Actor& other = actor_at(i);
            const bool comes = (other.flags & ACTOR_GLIDING) != 0u &&
                               cell.overlaps(AABB::from_center_half_extents(other.goal, {world_.colliders().half_w[i] - 0.02f,
                                                                                         world_.colliders().half_h[i] - 0.02f}));
            if (comes || (prefab_at(i).body == Body::Kinematic && cell.overlaps(box(i)))) {
                return false;
            }
        }
        Actor& pushed = actor_ref(crate);
        pushed.goal = cell.center();
        pushed.step = c.step_ticks;
        pushed.flags |= ACTOR_GLIDING;
    }
    Actor& actor = actor_ref(dense);
    actor.ground = actor.goal;  // Where to go back to if something gets in the way
    actor.ground_half = {world_.colliders().half_w[dense], world_.colliders().half_h[dense]};
    actor.goal += shift;
    actor.step = c.step_ticks;
    actor.heading = direction;
    actor.facing = direction;
    actor.flags |= ACTOR_GLIDING;
    return true;
}

void GameRuntime::control_grid(Scratch& s, u32 dense) noexcept {
    constexpr Vec2 kDirections[] = {{-1.0f, 0.0f}, {1.0f, 0.0f}, {0.0f, 1.0f}, {0.0f, -1.0f}};
    constexpr u32 kKeys[] = {BUTTON_LEFT, BUTTON_RIGHT, BUTTON_UP, BUTTON_DOWN};
    Actor& actor = actor_ref(dense);
    const Controller& c = prefab_at(dense).controller;
    auto& vel = world_.velocities();
    const auto& tr = world_.transforms();
    for (u32 k = 0; k < 4u; ++k) {
        actor.jump_buffer = s.pressed(kKeys[k]) ? k + 1u : actor.jump_buffer;  // A short tap counts as well
    }
    const Vec2 position{tr.pos_x[dense], tr.pos_y[dense]};
    if ((position - actor.goal).length() > c.cell * 1.5f) {  // It was teleported
        actor.goal = position;
        actor.ground = position;
        actor.step = 0u;
    } else if (actor.step > 0u && (actor.flags & (ACTOR_HIT_X | ACTOR_HIT_Y)) != 0u && actor.goal != actor.ground) {
        actor.goal = actor.ground;
        actor.step = c.step_ticks;
    }
    if (glide(dense)) {
        return;
    }
    vel.vel_x[dense] = 0.0f;
    vel.vel_y[dense] = 0.0f;
    if (position != actor.goal && (Vec2{tr.pos_x[dense], tr.pos_y[dense]} - actor.goal).length() > 0.05f) {
        actor.step = c.step_ticks;  // Pushed aside: back to its cell
        actor.flags |= ACTOR_GLIDING;
        (void)glide(dense);
        return;
    }
    u32 order[6]{};
    u32 count = 0u;
    if (actor.jump_buffer != 0u) {
        order[count++] = actor.jump_buffer - 1u;
        actor.jump_buffer = 0u;
    }
    const u32 first = actor.heading.x != 0.0f ? 2u : 0u;  // With two keys held, turns come first
    for (u32 k = 0; k < 4u; ++k) {
        const u32 d = (first + k) % 4u;
        if (s.held(kKeys[d])) {
            order[count++] = d;
        }
    }
    for (u32 k = 0; k < count; ++k) {
        if (begin_step(s, dense, kDirections[order[k]])) {
            (void)glide(dense);
            return;
        }
    }
    if (c.keep_moving && actor.heading != Vec2{} && begin_step(s, dense, actor.heading)) {
        (void)glide(dense);
        return;
    }
    if (count > 0u) {
        actor.facing = kDirections[order[0]];
    }
}

void GameRuntime::control(Scratch& s, u32 dense, const InputFrame& input) noexcept {
    const Prefab& prefab = prefab_at(dense);
    const bool second = prefab.controller.player != 0u;
    s.now = second ? input.buttons2 : input.buttons;
    s.before = second ? header_->buttons >> 16u : header_->buttons & 0xFFFFu;
    switch (prefab.controller.type) {
        case ControllerType::Platformer: control_platformer(s, dense); break;
        case ControllerType::TopDown: control_topdown(s, dense); break;
        case ControllerType::Vehicle: control_vehicle(s, dense); break;
        case ControllerType::Grid: control_grid(s, dense); break;
        case ControllerType::None:
        default: break;
    }

    Actor& actor = actor_ref(dense);
    const Weapon& weapon = prefab.weapon;
    const bool wants_to_fire = weapon.projectile != kNone && s.held(BUTTON_FIRE) && actor.cooldown == 0u;
    const bool loaded = weapon.ammo == kNone || header_->vars[weapon.ammo] >= static_cast<i32>(weapon.ammo_per_shot);
    if (wants_to_fire && !loaded && s.pressed(BUTTON_FIRE)) {
        sound(blueprint_.empty_sound);
    }
    if (wants_to_fire && loaded) {
        if (weapon.ammo != kNone) {
            header_->vars[weapon.ammo] -= static_cast<i32>(weapon.ammo_per_shot);
        }
        const auto& tr = world_.transforms();
        Vec2 direction = aim_vector(weapon.aim, actor.facing);
        if (weapon.aim == Aim::Mouse) {
            const Vec2 to_mouse = (input.mouse - Vec2{tr.pos_x[dense], tr.pos_y[dense]}).normalized();
            direction = to_mouse == Vec2{} ? actor.facing : to_mouse;
        }
        actor.cooldown = weapon.cooldown_ticks;
        fire(s, dense, weapon.projectile, weapon.speed, direction, weapon.count, weapon.spread);
    }
}

// Finds the way around solids to a target: distances are spread from the target over a grid, and
// everyone of the same size that chases it uses them. Returns false if the straight line will do.
bool GameRuntime::find_way(Scratch& s, u32 dense, u32 target, Vec2& direction) noexcept {
    using Way = Scratch::Way;
    const auto& col = world_.colliders();
    const Vec2 half{col.half_w[dense], col.half_h[dense]};
    const Vec2 from = box(dense).center();
    const Vec2 to = box(target).center();
    const AABB bounds = blueprint_.levels[header_->level].bounds;

    Way* way = nullptr;
    for (u32 k = 0; k < s.way_count && way == nullptr; ++k) {
        way = s.ways[k].target == target && s.ways[k].half == half ? &s.ways[k] : nullptr;
    }
    if (way == nullptr) {
        if (s.way_count == kMaxWays) {
            return false;
        }
        way = &s.ways[s.way_count];
        // A window of the level around the target, aligned with the level so that corridors fit.
        const auto range = [](f32 lo, f32 hi, f32 at, f32& origin, i32& cells) noexcept {
            const i32 all = static_cast<i32>(std::min((hi - lo) / kWayCell, 1e6f)) + 1;
            const i32 middle = static_cast<i32>(std::clamp((at - lo) / kWayCell, 0.0f, 1e6f));
            const i32 start = std::clamp(middle - kWayCells / 2, 0, std::max(all - kWayCells, 0));
            origin = lo + static_cast<f32>(start) * kWayCell;
            cells = std::min(all - start, kWayCells);
        };
        range(bounds.min.x, bounds.max.x, to.x, way->origin.x, way->width);
        range(bounds.min.y, bounds.max.y, to.y, way->origin.y, way->height);
        const usize cells = static_cast<usize>(way->width) * static_cast<usize>(way->height);
        way->steps = scratch_.alloc_array<u16>(cells);
        u32* queue = scratch_.alloc_array<u32>(cells);
        if (way->steps == nullptr || queue == nullptr) {
            return false;
        }
        way->target = target;
        way->half = half;
        ++s.way_count;
        std::fill_n(way->steps, cells, Scratch::kFar);
        const auto cell = [&](f32 at, f32 origin) noexcept { return (at - origin) / kWayCell; };
        const auto each = [&](AABB area, auto&& fn) noexcept {
            const i32 x0 = static_cast<i32>(std::ceil(std::clamp(cell(area.min.x, way->origin.x), 0.0f, 1e4f)));
            const i32 y0 = static_cast<i32>(std::ceil(std::clamp(cell(area.min.y, way->origin.y), 0.0f, 1e4f)));
            const i32 x1 = static_cast<i32>(std::floor(std::clamp(cell(area.max.x, way->origin.x), -1.0f, 1e4f)));
            const i32 y1 = static_cast<i32>(std::floor(std::clamp(cell(area.max.y, way->origin.y), -1.0f, 1e4f)));
            for (i32 y = y0; y <= std::min(y1, way->height - 1); ++y) {
                for (i32 x = x0; x <= std::min(x1, way->width - 1); ++x) {
                    fn(static_cast<u32>(y * way->width + x));
                }
            }
        };
        constexpr f32 kMargin = 0.03f;
        for (u32 k = 0; k < s.solid_count; ++k) {
            const u32 i = s.solids[k];
            if (i == target || prefab_at(i).one_way) {
                continue;
            }
            const AABB solid = box(i);
            const Vec2 grow{half.x - kMargin, half.y - kMargin};
            each(AABB{solid.min - grow, solid.max + grow}, [&](u32 c) noexcept { way->steps[c] = Scratch::kWall; });
        }
        // The target may be where a body of this size does not fit: start all around it.
        u32 head = 0u;
        u32 tail = 0u;
        for (f32 reach = 0.5f * kWayCell; tail == 0u && reach < 2.0f; reach += kWayCell) {
            each(AABB::from_center_half_extents(to, {reach, reach}), [&](u32 c) noexcept {
                if (way->steps[c] == Scratch::kFar) {
                    way->steps[c] = 0u;
                    queue[tail++] = c;
                }
            });
        }
        const u32 width = static_cast<u32>(way->width);
        while (head < tail) {
            const u32 c = queue[head++];
            const u32 x = c % width;
            const u16 next = static_cast<u16>(way->steps[c] + 1u);
            const auto visit = [&](bool exists, u32 other) noexcept {
                if (exists && way->steps[other] == Scratch::kFar) {
                    way->steps[other] = next;
                    queue[tail++] = other;
                }
            };
            visit(x > 0u, c - 1u);
            visit(x + 1u < width, c + 1u);
            visit(c >= width, c - width);
            visit(c + width < cells, c + width);
        }
    }

    const i32 cx = static_cast<i32>(std::floor(std::clamp((from.x - way->origin.x) / kWayCell + 0.5f, -10.0f, 1e4f)));
    const i32 cy = static_cast<i32>(std::floor(std::clamp((from.y - way->origin.y) / kWayCell + 0.5f, -10.0f, 1e4f)));
    if (cx < 0 || cy < 0 || cx >= way->width || cy >= way->height) {
        return false;  // Too far away to know a way: straight on
    }
    const auto steps = [&](i32 x, i32 y) noexcept {
        return x < 0 || y < 0 || x >= way->width || y >= way->height ? Scratch::kWall : way->steps[y * way->width + x];
    };
    const u16 here = steps(cx, cy);
    if (here <= 1u) {
        return false;  // Next to it
    }
    u16 best = here;
    i32 bx = 0;
    i32 by = 0;
    for (i32 dy = -1; dy <= 1; ++dy) {
        for (i32 dx = -1; dx <= 1; ++dx) {
            const u16 there = steps(cx + dx, cy + dy);
            const bool corner = dx != 0 && dy != 0 && (steps(cx + dx, cy) == Scratch::kWall || steps(cx, cy + dy) == Scratch::kWall);
            if (there < best && !corner) {
                best = there;
                bx = dx;
                by = dy;
            }
        }
    }
    if (bx == 0 && by == 0) {
        direction = {};  // No way: waits
        return true;
    }
    direction = way->origin + Vec2{static_cast<f32>(cx + bx), static_cast<f32>(cy + by)} * kWayCell - from;
    return true;
}

// With a scrolling camera the edges of the picture push the player along. Squeezed between an edge and
// a solid, or fallen out of the picture below, it loses a life.
void GameRuntime::keep_in_view(Scratch& s) noexcept {
    const CameraSettings& camera = blueprint_.levels[header_->level].camera;
    if (camera.mode != CameraMode::Scroll) {
        return;
    }
    const AABB seen = view();
    const u32 total = world_.entity_count();
    for (u32 i = 0; i < total; ++i) {
        if (!has_bit(blueprint_.player_mask, actor_at(i).prefab)) {
            continue;
        }
        const AABB me = box(i);
        if (camera.speed.x != 0.0f) {
            const f32 shift = me.min.x < seen.min.x ? seen.min.x - me.min.x : std::min(seen.max.x - me.max.x, 0.0f);
            if (shift != 0.0f && move_axis(s, i, 0u, shift, 0u, nullptr) && (shift > 0.0f) == (camera.speed.x > 0.0f)) {
                s.request(Pending::LoseLife);
            }
        }
        if (camera.speed.y != 0.0f && blueprint_.side_view) {
            if (me.max.y < seen.min.y) {
                s.request(Pending::LoseLife);
            }
        } else if (camera.speed.y != 0.0f) {
            const f32 shift = me.min.y < seen.min.y ? seen.min.y - me.min.y : std::min(seen.max.y - me.max.y, 0.0f);
            if (shift != 0.0f && move_axis(s, i, 1u, shift, 0u, nullptr) && (shift > 0.0f) == (camera.speed.y > 0.0f)) {
                s.request(Pending::LoseLife);
            }
        }
    }
}

// Whether a behavior sets the speed in every tick.
static bool drives(const Prefab& p) noexcept {
    return std::any_of(p.behaviors.begin(), p.behaviors.end(), [](const Behavior& b) {
        return b.type == BehaviorType::Patrol || b.type == BehaviorType::Chase || b.type == BehaviorType::Linear ||
               b.type == BehaviorType::Bounce;
    });
}

void GameRuntime::behave(Scratch& s, u32 dense) noexcept {
    const Prefab& prefab = prefab_at(dense);
    const auto& tr = world_.transforms();
    const auto& col = world_.colliders();
    auto& vel = world_.velocities();
    const bool falls = blueprint_.side_view && prefab.gravity_scale != 0.0f;
    const Vec2 position{tr.pos_x[dense], tr.pos_y[dense]};
    if (actor_at(dense).locked > 0u && prefab.controller.type == ControllerType::None) {
        return;  // Pushed away: slows down in think() before it goes on
    }

    if (find_behavior(prefab, BehaviorType::Patrol) != nullptr || find_behavior(prefab, BehaviorType::Chase) != nullptr) {
        vel.vel_x[dense] = 0.0f;
        if (!falls) {
            vel.vel_y[dense] = 0.0f;
        }
    }

    // A chase that has a target comes before a patrol, in whatever order they are listed. It looks where
    // the last tick left it looking. One that drives only the other axis looks along the patrol, which goes
    // on. So does one that flees with a narrow view, as it turns its back on the target.
    u32 prey[kMaxBehaviors]{};
    u32 hunts = 0u;  // Axes that a chase drives: 1 = x, 2 = y
    const auto axes = [](const Behavior& b) noexcept { return b.axis == Axis::X ? 1u : (b.axis == Axis::Y ? 2u : 3u); };
    const auto shy = [](const Behavior& b) noexcept { return b.away && b.view_angle < 360.0f; };
    const Behavior* patrol = find_behavior(prefab, BehaviorType::Patrol);
    if (patrol != nullptr && actor_at(dense).heading == Vec2{}) {
        Actor& actor = actor_ref(dense);
        actor.heading = patrol->axis == Axis::X ? Vec2{1.0f, 0.0f} : Vec2{0.0f, 1.0f};
        actor.facing = actor.heading;
    }
    const Vec2 looking = actor_at(dense).facing;
    for (u32 slot = 0; patrol != nullptr && slot < prefab.behaviors.size(); ++slot) {
        const Behavior& b = prefab.behaviors[slot];
        const bool chases = b.type == BehaviorType::Chase && !shy(b);
        const bool across = (axes(b) & axes(*patrol)) == 0u;
        prey[slot] = chases ? find_target(s, dense, b, across ? actor_at(dense).heading : looking) : kNone;
        hunts |= prey[slot] != kNone ? axes(b) : 0u;
    }
    const bool calm = patrol != nullptr && hunts == 0u;  // Otherwise the chase says where a shy one looks
    for (u32 slot = 0; calm && slot < prefab.behaviors.size(); ++slot) {
        const Behavior& b = prefab.behaviors[slot];
        if (b.type == BehaviorType::Chase && shy(b)) {
            prey[slot] = find_target(s, dense, b, actor_at(dense).heading);
            hunts |= prey[slot] != kNone ? axes(b) : 0u;
        }
    }
    bool turned = false;  // A chase has set the direction it faces in this tick

    for (u32 slot = 0; slot < prefab.behaviors.size(); ++slot) {
        const Behavior& b = prefab.behaviors[slot];
        Actor& actor = actor_ref(dense);
        switch (b.type) {
            case BehaviorType::Patrol: {
                const bool horizontal = b.axis == Axis::X;
                if ((hunts & (horizontal ? 1u : 2u)) != 0u) {
                    break;
                }
                const f32 direction = horizontal ? actor.heading.x : actor.heading.y;
                const f32 offset = horizontal ? position.x - actor.origin.x : position.y - actor.origin.y;
                bool turn = (actor.flags & (horizontal ? ACTOR_HIT_X : ACTOR_HIT_Y)) != 0u;
                turn = turn || (b.range > 0.0f && offset * direction >= b.range);
                if (!turn && b.turn_at_edges && falls && horizontal && (actor.flags & ACTOR_GROUNDED) != 0u) {
                    const f32 ahead = position.x + direction * (col.half_w[dense] + 0.05f);
                    const f32 feet = position.y - col.half_h[dense];
                    const AABB probe{{ahead - 0.02f, feet - 0.2f}, {ahead + 0.02f, feet - 0.05f}};
                    bool ground = !is_free(s, probe, dense);
                    for (u32 k = 0; !ground && k < s.solid_count; ++k) {
                        ground = prefab_at(s.solids[k]).one_way && box(s.solids[k]).overlaps(probe);
                    }
                    turn = !ground;
                }
                if (turn) {
                    actor.heading = -actor.heading;
                    actor.flags &= ~static_cast<u32>(ACTOR_HIT_X | ACTOR_HIT_Y);
                }
                actor.facing = turned ? actor.facing : actor.heading;
                (horizontal ? vel.vel_x[dense] : vel.vel_y[dense]) =
                    (horizontal ? actor.heading.x : actor.heading.y) * b.speed;
                break;
            }
            case BehaviorType::Chase: {
                const u32 target = patrol != nullptr && (calm || !shy(b)) ? prey[slot] : find_target(s, dense, b, actor.facing);
                if (target == kNone) {
                    break;
                }
                Vec2 delta = Vec2{tr.pos_x[target], tr.pos_y[target]} - position;
                if (b.find_way && find_way(s, dense, target, delta)) {
                    // delta now leads to the next cell on the way
                } else if (b.axis == Axis::X) {
                    delta.y = 0.0f;
                } else if (b.axis == Axis::Y) {
                    delta.x = 0.0f;
                }
                const f32 distance = delta.length();
                const Vec2 direction = distance > 0.05f ? delta / distance : Vec2{};
                const f32 speed = b.away ? -b.speed : std::min(b.speed, distance / kDt);  // Do not overshoot and jitter
                if (b.axis != Axis::Y) {
                    vel.vel_x[dense] = direction.x * speed;
                }
                if (b.axis != Axis::X) {
                    vel.vel_y[dense] = direction.y * speed;
                }
                if (direction != Vec2{}) {
                    actor.facing = b.away ? -direction : direction;
                    turned = true;
                }
                break;
            }
            case BehaviorType::Path:
                if (prefab.body != Body::Static && follow_path(dense, b)) {  // Static ones moved in move_platforms()
                    const Vec2 way = (Vec2{tr.pos_x[dense], tr.pos_y[dense]} - position).normalized();
                    actor.facing = way == Vec2{} ? actor.facing : way;
                }
                break;
            case BehaviorType::Linear:
                actor.facing = b.direction == Vec2{} ? actor.facing : b.direction.normalized();
                vel.vel_x[dense] = b.direction.x;
                if (!falls || b.direction.y != 0.0f) {  // Otherwise gravity and hops go on
                    vel.vel_y[dense] = b.direction.y;
                }
                break;
            case BehaviorType::Bounce:
                if (actor.heading == Vec2{}) {
                    actor.heading = b.direction.normalized();
                }
                actor.facing = actor.heading == Vec2{} ? actor.facing : actor.heading;
                vel.vel_x[dense] = actor.heading.x * b.speed;
                vel.vel_y[dense] = actor.heading.y * b.speed;
                break;
            case BehaviorType::Shoot: {
                if (++actor.timers[slot] < b.every_ticks) {
                    break;
                }
                const bool needs_target = b.aim == Aim::Target || b.radius > 0.0f || b.needs_sight || b.view_angle < 360.0f;
                const u32 target = needs_target ? find_target(s, dense, b, looking) : kNone;
                if (needs_target && target == kNone) {
                    actor.timers[slot] = b.every_ticks;  // Ready as soon as a target appears
                    break;
                }
                actor.timers[slot] = 0u;
                Vec2 direction = aim_vector(b.aim, actor.facing);
                if (b.aim == Aim::Target) {
                    const Vec2 to = (Vec2{tr.pos_x[target], tr.pos_y[target]} - position).normalized();
                    direction = to == Vec2{} ? actor.facing : to;
                }
                fire(s, dense, b.projectile, b.speed, direction, b.count, b.spread);
                break;
            }
            case BehaviorType::Hop:
                ++actor.timers[slot];
                if (actor.timers[slot] >= b.every_ticks && (actor.flags & ACTOR_GROUNDED) != 0u) {
                    actor.timers[slot] = 0u;
                    actor.flags &= ~ACTOR_GROUNDED;
                    vel.vel_y[dense] = launch_speed(blueprint_.gravity * std::max(prefab.gravity_scale, 0.0f), b.speed);
                }
                break;
            case BehaviorType::Lifetime:
                if (actor.age >= b.lifetime_ticks) {
                    kill(s, dense);
                }
                break;
            default:
                break;
        }
    }
}

// After a push. Only then: bullets keep the speed they were given.
void GameRuntime::slow_down(u32 dense) noexcept {
    Actor& actor = actor_ref(dense);
    const Prefab& prefab = prefab_at(dense);
    auto& vel = world_.velocities();
    const bool falls = blueprint_.side_view && prefab.gravity_scale != 0.0f;
    if (actor.locked == 0u && drives(prefab)) {
        actor.flags &= ~static_cast<u32>(ACTOR_PUSHED);  // Its behavior goes on
        return;
    }
    vel.vel_x[dense] *= 0.93f;
    vel.vel_y[dense] *= falls ? 1.0f : 0.93f;
    if (actor.locked == 0u && std::fabs(vel.vel_x[dense]) < 0.1f && (falls || std::fabs(vel.vel_y[dense]) < 0.1f)) {
        vel.vel_x[dense] = 0.0f;
        vel.vel_y[dense] = falls ? vel.vel_y[dense] : 0.0f;
        actor.flags &= ~static_cast<u32>(ACTOR_PUSHED);
    }
}

void GameRuntime::think(Scratch& s, const InputFrame& input) noexcept {
    auto& vel = world_.velocities();
    const u32 total = world_.entity_count();  // Entities spawned from here on act next tick
    for (u32 i = 0; i < total; ++i) {
        const Prefab& prefab = prefab_at(i);
        if (prefab.body == Body::Kinematic || prefab.body == Body::Dynamic) {
            sense_zones(s, i);
        }
        if (prefab.controller.type != ControllerType::None) {
            control(s, i, input);
        }
        if ((actor_at(i).flags & ACTOR_PUSHED) != 0u) {
            slow_down(i);
        }
        if (!prefab.behaviors.empty()) {
            behave(s, i);
        }
        if (prefab.body == Body::Static) {
            continue;
        }
        const Actor& actor = actor_at(i);
        const bool swims = (actor.flags & ACTOR_SWIMMING) != 0u;
        const Vec2 wind = s.wind[i];
        if (blueprint_.side_view && prefab.gravity_scale != 0.0f && (actor.flags & ACTOR_CLIMBING) == 0u && actor.dash == 0u &&
            find_behavior(prefab, BehaviorType::Path) == nullptr) {
            const f32 fastest = swims ? kSwimFall : (prefab.body == Body::Dynamic ? kDynamicTerminalSpeed : kTerminalSpeed);
            const f32 pull = blueprint_.gravity * prefab.gravity_scale * (swims ? kSwimGravity : 1.0f) * kDt;
            // Below the terminal speed of water it slows down gradually.
            const f32 slowest = swims && vel.vel_y[i] < -fastest ? vel.vel_y[i] * 0.85f : -fastest;
            vel.vel_y[i] = wind.y != 0.0f ? approach(vel.vel_y[i], wind.y, pull + 40.0f * kDt)
                                          : std::clamp(vel.vel_y[i] - pull, slowest, kMaxSpeed + 1.0f);
        }
        if (prefab.body == Body::Dynamic) {
            if (glide(i)) {
                continue;
            }
            if (wind != Vec2{}) {
                vel.vel_x[i] = approach(vel.vel_x[i], wind.x, 30.0f * kDt);
                const bool falls = blueprint_.side_view && prefab.gravity_scale != 0.0f;  // Then it is done above
                vel.vel_y[i] = falls ? vel.vel_y[i] : approach(vel.vel_y[i], wind.y, 30.0f * kDt);
                continue;
            }
            const f32 keep = 1.0f - kDynamicFriction * kDt;
            vel.vel_x[i] *= keep;
            if (!blueprint_.side_view) {
                vel.vel_y[i] *= keep;
            }
        }
    }
}

void GameRuntime::move_kinematic(Scratch& s, u32 dense) noexcept {
    const Prefab& prefab = prefab_at(dense);
    Actor& actor = actor_ref(dense);
    auto& vel = world_.velocities();
    const auto& tr = world_.transforms();
    const Behavior* bounce = find_behavior(prefab, BehaviorType::Bounce);
    const u64 extra = bounce != nullptr ? bounce->targets : 0u;
    const bool was_grounded = (actor.flags & ACTOR_GROUNDED) != 0u;
    const Vec2 wind = s.wind[dense];
    const f32 dx = (vel.vel_x[dense] + actor.drift + wind.x) * kDt;
    actor.flags &= ~static_cast<u32>(ACTOR_HIT_X | ACTOR_HIT_Y | ACTOR_GROUNDED);
    actor.friction = 1.0f;
    actor.drift = 0.0f;

    const auto push = [&](u32 hit, bool along_x) noexcept {
        if (hit != kNone && prefab_at(hit).body == Body::Dynamic) {
            (along_x ? vel.vel_x[hit] : vel.vel_y[hit]) =
                (along_x ? vel.vel_x[dense] : vel.vel_y[dense]) * kPushFactor;
        }
    };
    // A crate gives way at once, so at the end of the tick nobody could see that it was touched.
    const auto bump = [&](u32 hit) noexcept {
        if (hit == kNone || prefab_at(hit).body != Body::Dynamic || !has_bit(touch_partners_[actor.prefab], actor_at(hit).prefab) ||
            own_shot(s, world_.entity_at(dense), world_.entity_at(hit))) {
            return;
        }
        if (s.contact_count >= contact_capacity_) {
            ++header_->dropped;
            return;
        }
        const u64 a = world_.entity_at(dense).raw;
        const u64 b = world_.entity_at(hit).raw;
        s.contacts[s.contact_count++] = Contact{std::min(a, b), std::max(a, b)};
    };
    u32 hit_x = kNone;
    u32 hit_y = kNone;
    if (move_axis(s, dense, 0u, dx, extra, &hit_x)) {
        actor.flags |= ACTOR_HIT_X;
        bump(vel.vel_x[dense] != 0.0f ? hit_x : kNone);  // Carried by a belt or the wind: the crate stays there
        push(hit_x, true);
        vel.vel_x[dense] = 0.0f;
    }
    const f32 dy = (vel.vel_y[dense] + (blueprint_.side_view && prefab.gravity_scale != 0.0f ? 0.0f : wind.y)) * kDt;
    f32 thrown = 0.0f;
    if (move_axis(s, dense, 1u, dy, extra, &hit_y)) {
        actor.flags |= ACTOR_HIT_Y;
        bump(vel.vel_y[dense] != 0.0f ? hit_y : kNone);
        if (dy < 0.0f) {
            actor.flags |= ACTOR_GROUNDED;
            const Prefab& floor = prefab_at(hit_y);
            const f32 weight = blueprint_.gravity * prefab.gravity_scale;
            if (blueprint_.side_view && weight > 0.0f) {
                actor.friction = floor.friction;
                actor.drift = floor.conveyor;
                if (floor.spring > 0.0f) {
                    thrown = launch_speed(weight, floor.spring);
                    actor.flags &= ~static_cast<u32>(ACTOR_GROUNDED | ACTOR_JUMP_HELD);
                    actor.jumps_used = 1u;
                    actor.jump_buffer = 0u;
                    cue(hit_y, Cue::Land);
                } else if (!was_grounded && dy < -3.0f * kDt) {
                    cue(dense, Cue::Land);
                }
            }
            // Not on a moving platform: it will be somewhere else at the time of the respawn.
            if (prefab_at(hit_y).body == Body::Static && find_behavior(prefab_at(hit_y), BehaviorType::Path) == nullptr) {
                actor.ground = {tr.pos_x[dense], tr.pos_y[dense]};
                actor.ground_half = {world_.colliders().half_w[dense], world_.colliders().half_h[dense]};
            }
        }
        if (!blueprint_.side_view) {
            push(hit_y, false);
        }
        vel.vel_y[dense] = thrown;
    }

    if (bounce == nullptr) {
        return;
    }
    const auto& col = world_.colliders();
    const auto steer = [&](u32 hit, bool vertical) noexcept {
        // The further from the paddle's center the ball lands, the flatter it leaves.
        const f32 offset = vertical
                               ? (tr.pos_x[dense] - tr.pos_x[hit]) / (col.half_w[hit] + col.half_w[dense])
                               : (tr.pos_y[dense] - tr.pos_y[hit]) / (col.half_h[hit] + col.half_h[dense]);
        const f32 slope = std::clamp(offset, -1.0f, 1.0f) * 1.2f;
        if (vertical) {
            actor.heading = Vec2{slope, actor.heading.y < 0.0f ? -1.0f : 1.0f}.normalized();
        } else {
            actor.heading = Vec2{actor.heading.x < 0.0f ? -1.0f : 1.0f, slope}.normalized();
        }
    };
    if (hit_x != kNone || hit_y != kNone) {
        cue(dense, Cue::Land);
    }
    if (hit_x != kNone) {
        actor.heading.x = -actor.heading.x;
        if (has_bit(blueprint_.player_mask, actor_at(hit_x).prefab)) {
            steer(hit_x, false);
        }
    }
    if (hit_y != kNone) {
        actor.heading.y = -actor.heading.y;
        if (has_bit(blueprint_.player_mask, actor_at(hit_y).prefab)) {
            steer(hit_y, true);
        }
    }
    vel.vel_x[dense] = actor.heading.x * bounce->speed;
    vel.vel_y[dense] = actor.heading.y * bounce->speed;
}

void GameRuntime::step_dynamics(Scratch& s) noexcept {
    const u32 total = world_.entity_count();
    auto& col = world_.colliders();
    bool any = false;
    for (u32 i = 0; i < total && !any; ++i) {
        any = prefab_at(i).body == Body::Dynamic;
    }
    if (!any) {
        return;
    }
    // Conveyors and springs under crates.
    for (u32 k = 0; blueprint_.side_view && k < s.solid_count; ++k) {
        const Prefab& floor = prefab_at(s.solids[k]);
        if (floor.conveyor == 0.0f && floor.spring <= 0.0f) {
            continue;
        }
        const AABB ground = box(s.solids[k]);
        for (u32 i = 0; i < total; ++i) {
            const Prefab& prefab = prefab_at(i);
            const AABB me = box(i);
            const f32 weight = blueprint_.gravity * prefab.gravity_scale;
            if (prefab.body != Body::Dynamic || i == s.solids[k] || (s.carried[i] & 4u) != 0u || weight <= 0.0f ||
                std::fabs(me.min.y - ground.max.y) > kTouchMargin || me.max.x <= ground.min.x || me.min.x >= ground.max.x) {
                continue;
            }
            f32& up = world_.velocities().vel_y[i];
            if (up > 1.0f) {
                continue;  // On its way up already
            }
            s.carried[i] = static_cast<u8>(s.carried[i] | 4u);
            world_.transforms().pos_x[i] += floor.conveyor * kDt;
            if (floor.spring > 0.0f) {
                up = launch_speed(weight, floor.spring);
                s.carried[i] = static_cast<u8>(s.carried[i] | 8u);
            }
        }
    }
    // Everything else has moved already and must act as an immovable obstacle here.
    for (u32 i = 0; i < total; ++i) {
        col.is_static[i] = prefab_at(i).body == Body::Dynamic ? 0u : 1u;
    }
    physics::CollisionEventBuffer events{};
    const physics::PhysicsStepStats stats = physics::step_physics(world_, scratch_, kDt, events, physics_config_);
    header_->dropped += stats.is_complete() ? 0u : 1u;
    for (u32 i = 0; i < total; ++i) {
        col.is_static[i] = prefab_at(i).body == Body::Static ? 1u : 0u;
    }
    // A spring is heard only if it really threw something, and not when a ceiling or somebody on the
    // crate held it down.
    for (u32 k = 0; blueprint_.side_view && k < s.solid_count; ++k) {
        if (prefab_at(s.solids[k]).spring <= 0.0f) {
            continue;
        }
        const AABB ground = box(s.solids[k]);
        for (u32 i = 0; i < total; ++i) {
            const AABB me = box(i);
            if ((s.carried[i] & 8u) != 0u && world_.velocities().vel_y[i] > 1.0f && me.max.x > ground.min.x &&
                me.min.x < ground.max.x && std::fabs(me.min.y - ground.max.y) < 1.0f) {
                s.carried[i] = static_cast<u8>(s.carried[i] & ~8u);
                cue(s.solids[k], Cue::Land);
            }
        }
    }
}

void GameRuntime::move_all(Scratch& s) noexcept {
    auto& tr = world_.transforms();
    const auto& vel = world_.velocities();
    const u32 total = world_.entity_count();
    for (u32 i = 0; i < total; ++i) {
        const Prefab& prefab = prefab_at(i);
        if (find_behavior(prefab, BehaviorType::Path) != nullptr) {
            continue;
        }
        if (prefab.body == Body::Kinematic) {
            move_kinematic(s, i);
        } else if (prefab.body == Body::Sensor) {
            tr.pos_x[i] += vel.vel_x[i] * kDt;
            tr.pos_y[i] += vel.vel_y[i] * kDt;
        }
    }
    step_dynamics(s);

    for (u32 i = 0; i < total; ++i) {
        const Prefab& prefab = prefab_at(i);
        if (!prefab.destroy_on_solid || !is_live(i)) {
            continue;
        }
        bool crashed = prefab.body == Body::Kinematic && (actor_at(i).flags & (ACTOR_HIT_X | ACTOR_HIT_Y)) != 0u;
        for (u32 k = 0; !crashed && prefab.body != Body::Kinematic && k < s.solid_count; ++k) {
            crashed = s.solids[k] != i && !prefab_at(s.solids[k]).one_way && swept_touch(i, s.solids[k]) &&
                      !own_shot(s, world_.entity_at(i), world_.entity_at(s.solids[k]));
        }
        if (crashed) {
            kill(s, i, true);
        }
    }
}

void GameRuntime::handle_exits(Scratch& s) noexcept {
    const AABB bounds = blueprint_.levels[header_->level].bounds;
    auto& tr = world_.transforms();
    auto& vel = world_.velocities();
    const auto& col = world_.colliders();
    const u32 total = world_.entity_count();
    for (u32 i = 0; i < total; ++i) {
        const Prefab& prefab = prefab_at(i);
        if (prefab.body == Body::Static && prefab.behaviors.empty()) {
            continue;
        }
        f32& x = tr.pos_x[i];
        f32& y = tr.pos_y[i];
        const f32 hw = col.half_w[i];
        const f32 hh = col.half_h[i];
        const bool is_player = prefab.controller.type != ControllerType::None;
        const bool clamps = prefab.on_exit == ExitPolicy::Clamp;

        // In a side view the player can only fall out of the level, not walk out of it.
        if (clamps || (is_player && blueprint_.side_view && prefab.on_exit == ExitPolicy::LoseLife)) {
            const f32 inside_x = std::clamp(x, std::min(bounds.min.x + hw, bounds.max.x - hw),
                                            std::max(bounds.min.x + hw, bounds.max.x - hw));
            const Behavior* bounce = find_behavior(prefab, BehaviorType::Bounce);
            Actor& actor = actor_ref(i);
            if (inside_x != x) {
                if (bounce != nullptr) {
                    actor.heading.x = inside_x > x ? std::fabs(actor.heading.x) : -std::fabs(actor.heading.x);
                }
                x = inside_x;
                vel.vel_x[i] = 0.0f;
                actor.flags |= ACTOR_HIT_X;
            }
            const f32 top = blueprint_.side_view && is_player ? bounds.max.y + hh + 8.0f : bounds.max.y - hh;
            f32 inside_y = std::min(y, top);
            if (clamps) {
                inside_y = std::max(inside_y, std::min(bounds.min.y + hh, top));
            }
            if (inside_y != y) {
                if (bounce != nullptr) {
                    actor.heading.y = inside_y > y ? std::fabs(actor.heading.y) : -std::fabs(actor.heading.y);
                }
                actor.flags |= ACTOR_HIT_Y | (inside_y > y ? static_cast<u32>(ACTOR_GROUNDED) : 0u);
                if (inside_y > y) {
                    actor.ground = {x, inside_y};
                    actor.ground_half = {hw, hh};
                }
                y = inside_y;
                vel.vel_y[i] = 0.0f;
            }
        }

        if (prefab.controller.type == ControllerType::Grid && prefab.on_exit == ExitPolicy::Wrap) {
            if (const Vec2 shift = wrapped({x, y}, bounds); shift != Vec2{}) {
                x += shift.x;
                y += shift.y;
                actor_ref(i).goal += shift;
                actor_ref(i).ground += shift;
                actor_ref(i).previous = {x, y};
            }
            continue;
        }

        const bool outside = x + hw < bounds.min.x || x - hw > bounds.max.x || y + hh < bounds.min.y ||
                             (y - hh > bounds.max.y && !(is_player && blueprint_.side_view));
        if (!outside || !is_live(i)) {
            continue;
        }
        if (prefab.on_exit == ExitPolicy::Wrap) {
            const f32 span_x = bounds.max.x - bounds.min.x + 2.0f * hw;
            const f32 span_y = bounds.max.y - bounds.min.y + 2.0f * hh;
            const Vec2 shift{x + hw < bounds.min.x ? span_x : (x - hw > bounds.max.x ? -span_x : 0.0f),
                             y + hh < bounds.min.y ? span_y : (y - hh > bounds.max.y ? -span_y : 0.0f)};
            x += shift.x;
            y += shift.y;
            actor_ref(i).goal += shift;
            actor_ref(i).ground += shift;
            actor_ref(i).previous = {x, y};
            continue;
        }
        const Vec2 before = actor_at(i).previous;
        const bool was_outside = before.x + hw < bounds.min.x || before.x - hw > bounds.max.x ||
                                 before.y + hh < bounds.min.y || before.y - hh > bounds.max.y;
        if (!was_outside && s.exit_count < s.capacity) {
            s.exits[s.exit_count++] = world_.entity_at(i);
        }
        if (prefab.on_exit == ExitPolicy::LoseLife || (is_player && prefab.on_exit == ExitPolicy::Destroy)) {
            s.request(Pending::LoseLife);
        } else if (prefab.on_exit == ExitPolicy::Destroy) {
            actor_ref(i).flags |= ACTOR_DYING;  // Leaves quietly: no "destroyed" event
        } else if (std::fabs(x) > 2.0f * kMaxCoordinate || std::fabs(y) > 2.0f * kMaxCoordinate) {
            if (is_player) {
                s.request(Pending::LoseLife);
            } else {
                actor_ref(i).flags |= ACTOR_DYING;
            }
        }
    }
}

// ============================================================================
// Contacts
// ============================================================================

// True if a and b touched at any moment of this tick, assuming straight motion.
bool GameRuntime::swept_touch(u32 a, u32 b) const noexcept {
    const auto& tr = world_.transforms();
    const auto& col = world_.colliders();
    const bool solid = col.active[a] != 0u && col.active[b] != 0u;
    const f32 margin = solid ? kTouchMargin : -kSkin;
    const Vec2 half{col.half_w[a] + col.half_w[b] + margin, col.half_h[a] + col.half_h[b] + margin};
    const Vec2 to{tr.pos_x[a] - tr.pos_x[b], tr.pos_y[a] - tr.pos_y[b]};
    if (std::fabs(to.x) < half.x && std::fabs(to.y) < half.y) {
        return true;
    }
    const Vec2 from = actor_at(a).previous - actor_at(b).previous;
    const Vec2 delta = to - from;
    if (std::fabs(to.x) >= half.x + std::fabs(delta.x) || std::fabs(to.y) >= half.y + std::fabs(delta.y)) {
        return false;
    }
    // Clip the segment against the box around the origin.
    f32 enter = 0.0f;
    f32 leave = 1.0f;
    const f32 start[2] = {from.x, from.y};
    const f32 step[2] = {delta.x, delta.y};
    const f32 limit[2] = {half.x, half.y};
    for (u32 k = 0; k < 2u; ++k) {
        if (step[k] == 0.0f) {
            if (std::fabs(start[k]) >= limit[k]) {
                return false;
            }
            continue;
        }
        f32 t0 = (-limit[k] - start[k]) / step[k];
        f32 t1 = (limit[k] - start[k]) / step[k];
        if (t0 > t1) {
            std::swap(t0, t1);
        }
        enter = std::max(enter, t0);
        leave = std::min(leave, t1);
    }
    return enter < leave;
}

// A projectile starts inside its shooter, which must not count as a hit.
bool GameRuntime::own_shot(const Scratch& s, EntityId x, EntityId y) noexcept {
    for (u32 k = 0; k < s.shot_count; ++k) {
        if ((s.shots[k].a == x.raw && s.shots[k].b == y.raw) || (s.shots[k].a == y.raw && s.shots[k].b == x.raw)) {
            return true;
        }
    }
    return false;
}

// The side of b on which a is, judged by where they were before this tick.
u8 GameRuntime::touched_side(u32 a, u32 b) const noexcept {
    const auto& tr = world_.transforms();
    const auto& col = world_.colliders();
    const Vec2 half{col.half_w[a] + col.half_w[b], col.half_h[a] + col.half_h[b]};
    const Vec2 before = actor_at(a).previous - actor_at(b).previous;
    constexpr f32 kEdge = 0.06f;
    if (before.y >= half.y - kEdge) {
        return SIDE_TOP;
    }
    if (before.y <= -(half.y - kEdge)) {
        return SIDE_BOTTOM;
    }
    if (before.x <= -(half.x - kEdge)) {
        return SIDE_LEFT;
    }
    if (before.x >= half.x - kEdge) {
        return SIDE_RIGHT;
    }
    const Vec2 now{tr.pos_x[a] - tr.pos_x[b], tr.pos_y[a] - tr.pos_y[b]};
    if (half.x - std::fabs(now.x) < half.y - std::fabs(now.y)) {
        return now.x < 0.0f ? SIDE_LEFT : SIDE_RIGHT;
    }
    return now.y < 0.0f ? SIDE_BOTTOM : SIDE_TOP;
}

void GameRuntime::find_contacts(Scratch& s) noexcept {
    const u32 total = world_.entity_count();
    const u32 prefab_count = static_cast<u32>(blueprint_.prefabs.size());
    const memory::ScopedFrameMark mark(scratch_);
    u32* order = scratch_.alloc_array<u32>(std::max(total, 1u));
    if (order == nullptr) {
        ++header_->dropped;
        return;
    }
    // Group entities by prefab so that only pairs some rule cares about are tested.
    u32 first[kMaxPrefabs + 1u]{};
    for (u32 i = 0; i < total; ++i) {
        ++first[actor_at(i).prefab + 1u];
    }
    for (u32 p = 0; p < prefab_count; ++p) {
        first[p + 1u] += first[p];
    }
    u32 next[kMaxPrefabs]{};
    std::copy_n(first, kMaxPrefabs, next);
    for (u32 i = 0; i < total; ++i) {
        order[next[actor_at(i).prefab]++] = i;
    }

    for (u32 p = 0; p < prefab_count; ++p) {
        for (u32 q = p; q < prefab_count; ++q) {
            if (!has_bit(touch_partners_[p], q)) {
                continue;
            }
            for (u32 i = first[p]; i < first[p + 1u]; ++i) {
                for (u32 j = p == q ? i + 1u : first[q]; j < first[q + 1u]; ++j) {
                    if (!swept_touch(order[i], order[j]) ||
                        own_shot(s, world_.entity_at(order[i]), world_.entity_at(order[j]))) {
                        continue;
                    }
                    if (s.contact_count >= contact_capacity_) {
                        ++header_->dropped;
                        continue;
                    }
                    const u64 a = world_.entity_at(order[i]).raw;
                    const u64 b = world_.entity_at(order[j]).raw;
                    s.contacts[s.contact_count++] = Contact{std::min(a, b), std::max(a, b)};
                }
            }
        }
    }
    // Pushing a crate is a chain of small bumps. It stays one touch as long as somebody walks after it.
    constexpr f32 kPushGap = 1.0f;
    for (u32 c = 0; c < header_->contact_count; ++c) {
        u32 a = 0u;
        u32 b = 0u;
        if (!world_.try_get_dense_index(EntityId{contacts_[c].a}, a) || !world_.try_get_dense_index(EntityId{contacts_[c].b}, b)) {
            continue;
        }
        if (prefab_at(a).body == Body::Dynamic) {
            std::swap(a, b);
        }
        if (prefab_at(a).body != Body::Kinematic || prefab_at(b).body != Body::Dynamic ||
            !has_bit(touch_partners_[actor_at(a).prefab], actor_at(b).prefab)) {
            continue;
        }
        const AABB me = box(a);
        const AABB crate = box(b);
        const Vec2 gap{std::max(crate.min.x - me.max.x, me.min.x - crate.max.x), std::max(crate.min.y - me.max.y, me.min.y - crate.max.y)};
        const Vec2 way = crate.center() - me.center();
        // The first bump of a dash stops it for the rest of the dash.
        const Vec2 speed = actor_at(a).dash > 0u ? actor_at(a).facing : Vec2{world_.velocities().vel_x[a], world_.velocities().vel_y[a]};
        // The bump itself has stopped the pusher for this tick, but then the contact is in the list already.
        const bool along_x = gap.x < kPushGap && gap.y < 0.0f && way.x * speed.x > 0.0f;
        const bool along_y = !blueprint_.side_view && gap.y < kPushGap && gap.x < 0.0f && way.y * speed.y > 0.0f;
        if (!along_x && !along_y) {
            continue;
        }
        if (s.contact_count >= contact_capacity_) {
            ++header_->dropped;
            break;
        }
        s.contacts[s.contact_count++] = contacts_[c];
    }
    std::sort(s.contacts, s.contacts + s.contact_count, [](const Contact& l, const Contact& r) {
        return l.a != r.a ? l.a < r.a : l.b < r.b;
    });
    s.contact_count = static_cast<u32>(std::unique(s.contacts, s.contacts + s.contact_count) - s.contacts);
}

// ============================================================================
// Rules
// ============================================================================

void GameRuntime::kill(Scratch& s, u32 dense, bool spent) noexcept {
    Actor& actor = actor_ref(dense);
    if ((actor.flags & ACTOR_DYING) != 0u) {
        actor.flags &= ~ACTOR_SPENT;  // Used up by a rule: no further rules for it
        return;
    }
    if (has_bit(blueprint_.player_mask, actor.prefab)) {
        s.request(Pending::LoseLife);
        return;
    }
    actor.flags |= ACTOR_DYING | (spent ? static_cast<u32>(ACTOR_SPENT) : 0u);
    cue(dense, Cue::Destroyed);
    const Prefab& prefab = prefab_at(dense);
    if (blueprint_.default_effects && prefab.tag != ecs::TAG_PROJECTILE && prefab.visible) {
        Effect e{};
        e.type = EffectType::Particles;
        e.style = prefab.body == Body::Sensor ? ParticleStyle::Sparks : ParticleStyle::Burst;
        e.color = prefab.color;
        e.count = prefab.body == Body::Sensor ? 6u : 12u;
        e.at = {world_.transforms().pos_x[dense], world_.transforms().pos_y[dense]};
        emit(e);
    }
    if (s.death_count < s.capacity) {
        s.deaths[s.death_count++] = world_.entity_at(dense);
    } else {
        ++header_->dropped;
    }
}

void GameRuntime::hurt(Scratch& s, u32 dense, i32 amount) noexcept {
    Actor& actor = actor_ref(dense);
    if (actor.invulnerable > 0u) {
        return;
    }
    actor.health = std::max(actor.health - amount, 0);
    actor.hurt = kHurtTicks;
    if (actor.health > 0) {
        cue(dense, Cue::Hurt);
    }
    actor.invulnerable = prefab_at(dense).invulnerable_ticks;
    if (actor.health == 0) {
        kill(s, dense);
    }
}

// Buttons that one of the players has just pressed.
u32 GameRuntime::newly_pressed(const InputFrame& input) const noexcept {
    return (static_cast<u32>(input.buttons) & ~header_->buttons) | (static_cast<u32>(input.buttons2) & ~(header_->buttons >> 16u));
}

i32 GameRuntime::value_of(const Operand& o) noexcept {
    if (o.var != kNone) {
        return variable(o.var);
    }
    if (o.random && o.max > o.value) {
        const u64 span = static_cast<u64>(static_cast<i64>(o.max) - o.value) + 1u;
        return static_cast<i32>(o.value + static_cast<i64>(header_->rng.next_u32() % span));
    }
    return o.value;
}

bool GameRuntime::check_all(const Scratch& s, const Rule& rule, EntityId a, EntityId b) noexcept {
    for (const Condition& c : rule.conditions) {
        bool ok = false;
        switch (c.type) {
            case ConditionType::Var: ok = compare(variable(c.var), c.op, value_of(c.value)); break;
            case ConditionType::Count: ok = compare(static_cast<i32>(count(c.selector)), c.op, value_of(c.value)); break;
            case ConditionType::Health: {
                i32 health = 0;
                ok = health_of(c, a, b, health) && compare(health, c.op, value_of(c.value));
                break;
            }
            case ConditionType::Chance: ok = header_->rng.next_f32() < c.chance; break;
            case ConditionType::Held: ok = ((s.input.buttons | s.input.buttons2) & c.button) != 0u; break;
            case ConditionType::Pressed: ok = (newly_pressed(s.input) & c.button) != 0u; break;
            default: break;
        }
        if (!ok) {
            return false;
        }
    }
    return true;
}

void GameRuntime::trigger(Scratch& s, u32 index, EntityId a, EntityId b) noexcept {
    const Rule& rule = blueprint_.rules[index];
    if (rule.once && get_flag(header_->rules_fired, index)) {
        return;
    }
    if (!check_all(s, rule, a, b)) {
        run_actions(s, index, true, 0u, a, b);
        return;
    }
    if (rule.once) {
        set_flag(header_->rules_fired, index, true);
    }
    ++s.rules_run;
    ++rule_runs_[index];
    run_actions(s, index, false, 0u, a, b);
}

void GameRuntime::run_actions(Scratch& s, u32 index, bool is_else, u32 first, EntityId a, EntityId b) noexcept {
    const std::vector<Action>& actions = is_else ? blueprint_.rules[index].otherwise : blueprint_.rules[index].actions;
    for (u32 i = first; i < actions.size(); ++i) {
        if (actions[i].type != ActionType::Wait) {
            perform(s, actions[i], a, b);
            continue;
        }
        for (Delayed& d : header_->delayed) {
            if (d.ticks == 0u) {
                Delayed rest{a.raw, b.raw, index, i + 1u, actions[i].ticks, is_else ? 1u : 0u};
                (void)last_place(s, a, rest.at[0]);
                (void)last_place(s, b, rest.at[1]);
                d = rest;
                return;
            }
        }
        ++header_->dropped;
        return;
    }
}

bool GameRuntime::is_waiting(u32 rule) const noexcept {
    return std::any_of(std::begin(header_->delayed), std::end(header_->delayed),
                       [&](const Delayed& d) { return d.ticks > 0u && d.rule == rule; });
}

void GameRuntime::run_delayed(Scratch& s) noexcept {
    for (Delayed& d : header_->delayed) {
        if (d.ticks == 0u || --d.ticks != 0u) {
            continue;
        }
        const Delayed due = d;  // Its place may be taken again by the next "wait"
        s.resumed = &due;
        run_actions(s, due.rule, due.is_else != 0u, due.next, EntityId{due.a}, EntityId{due.b});
        s.resumed = nullptr;
    }
}

// Where something is or, for a rule that goes on after "wait", was when it disappeared.
bool GameRuntime::last_place(const Scratch& s, EntityId id, Vec2& out) const noexcept {
    u32 dense = 0u;
    if (world_.try_get_dense_index(id, dense)) {
        out = {world_.transforms().pos_x[dense], world_.transforms().pos_y[dense]};
        return true;
    }
    if (s.resumed == nullptr || !id.is_valid() || (id.raw != s.resumed->a && id.raw != s.resumed->b)) {
        return false;
    }
    out = s.resumed->at[id.raw == s.resumed->a ? 0 : 1];
    return true;
}

template <typename Fn>
void GameRuntime::for_each_target(const Action& action, EntityId a, EntityId b, Fn&& fn) noexcept {
    if (action.target == Action::Target::Selector) {
        const u32 total = world_.entity_count();
        for (u32 i = 0; i < total; ++i) {
            if (has_bit(action.selector, actor_at(i).prefab) && is_live(i)) {
                fn(i);
            }
        }
        return;
    }
    u32 dense = 0u;
    if (world_.try_get_dense_index(action.target == Action::Target::A ? a : b, dense)) {
        fn(dense);
    }
}

bool GameRuntime::find_place(Scratch& s, const Action& action, EntityId a, EntityId b, EntityId self,
                             Vec2 half, Vec2& out) noexcept {
    const auto at_entity = [&](EntityId id) noexcept {
        if (!last_place(s, id, out)) {
            return false;
        }
        out += action.offset;
        return true;
    };
    switch (action.place) {
        case Action::Place::Point:
            out = action.area.min + action.offset;
            return true;
        case Action::Place::Area:
            // Prefer a free spot; the last try is used even if it is blocked.
            for (u32 attempt = 0; attempt < 16u; ++attempt) {
                out.x = header_->rng.range_f32(action.area.min.x, action.area.max.x) + action.offset.x;
                out.y = header_->rng.range_f32(action.area.min.y, action.area.max.y) + action.offset.y;
                if (is_free(s, AABB::from_center_half_extents(out, half), kNone)) {
                    break;
                }
            }
            return true;
        case Action::Place::A: return at_entity(a);
        case Action::Place::B: return at_entity(b);
        case Action::Place::Player: return at_entity(player());
        case Action::Place::Mouse:
            out = s.input.mouse + action.offset;
            return true;
        case Action::Place::Start: {
            const Actor* actor = this->actor(self);
            if (actor == nullptr) {
                return false;
            }
            out = actor->start + action.offset;
            return true;
        }
        case Action::Place::Link: {
            // Where the door of the event leads to: its partner or, if that is gone, its place in the level.
            const std::vector<Placement>& placed = blueprint_.levels[header_->level].entities;
            for (const EntityId door : {b, a}) {
                const Actor* actor = this->actor(door);
                if (actor == nullptr || door == self || actor->placement >= placed.size() || placed[actor->placement].link >= placed.size()) {
                    continue;
                }
                const u32 link = placed[actor->placement].link;
                out = placed[link].position;
                for (u32 i = 0; i < world_.entity_count(); ++i) {
                    if (actor_at(i).placement == link && is_live(i)) {
                        out = {world_.transforms().pos_x[i], world_.transforms().pos_y[i]};
                        if (blueprint_.side_view) {  // Stand on the floor in front of the door
                            out.y += half.y - world_.colliders().half_h[i];
                        }
                        // With an offset it may arrive beside the door.
                        const Vec2 off{std::fabs(out.x + action.offset.x - world_.transforms().pos_x[i]),
                                       std::fabs(out.y + action.offset.y - world_.transforms().pos_y[i])};
                        const bool on_door = off.x < half.x + world_.colliders().half_w[i] + kTouchMargin &&
                                             off.y < half.y + world_.colliders().half_h[i] + kTouchMargin;
                        if (on_door && s.arrival_count < std::size(s.arrivals)) {
                            const u64 other = world_.entity_at(i).raw;
                            s.arrivals[s.arrival_count++] = Contact{std::min(other, self.raw), std::max(other, self.raw)};
                        }
                        break;
                    }
                }
                out += action.offset;
                return true;
            }
            return false;
        }
        case Action::Place::None:
        default: return false;
    }
}

// Looks for a place for an entity that changes its size at the position at. A larger box has to cover
// the old one, so that it cannot get to the other side of a wall. In a side view the feet should stay
// where they are. The place closest to that is taken.
bool GameRuntime::find_room(u32 dense, Vec2 at, Vec2 old_half, Vec2 half, Vec2& out) const noexcept {
    constexpr u32 kMost = 96u;
    constexpr f32 kTolerance = 0.001f;
    const Prefab& me = prefab_at(dense);
    const Vec2 reach{std::fabs(half.x - old_half.x), std::fabs(half.y - old_half.y)};
    Vec2 low = at - reach;
    Vec2 high = at + reach;
    // The edges of the level that handle_exits() does not let it cross.
    const AABB bounds = blueprint_.levels[header_->level].bounds;
    const bool clamps = me.on_exit == ExitPolicy::Clamp;
    const bool is_player = me.controller.type != ControllerType::None;
    if (clamps || (is_player && blueprint_.side_view && me.on_exit == ExitPolicy::LoseLife)) {
        low.x = std::max(low.x, bounds.min.x + half.x);
        high.x = std::min(high.x, bounds.max.x - half.x);
    }
    if (clamps) {
        low.y = std::max(low.y, bounds.min.y + half.y);
        high.y = blueprint_.side_view ? high.y : std::min(high.y, bounds.max.y - half.y);
    }
    if (low.x > high.x || low.y > high.y) {
        return false;
    }

    f32 xs[kMost]{};
    f32 ys[kMost]{};
    u32 x_count = 0u;
    u32 y_count = 0u;
    const auto add = [](f32* list, u32& count, f32 value, f32 least, f32 most) noexcept {
        if (value < least - kTolerance || value > most + kTolerance || count >= kMost) {
            return;
        }
        value = std::clamp(value, least, most);
        for (u32 k = 0; k < count; ++k) {
            if (list[k] == value) {
                return;
            }
        }
        list[count++] = value;
    };
    const Vec2 wanted{std::clamp(at.x, low.x, high.x),
                      std::clamp(blueprint_.side_view ? at.y + half.y - old_half.y : at.y, low.y, high.y)};
    add(xs, x_count, wanted.x, low.x, high.x);
    add(ys, y_count, wanted.y, low.y, high.y);

    const u32 total = world_.entity_count();
    const auto blocks = [&](u32 i, AABB area) noexcept {
        const Prefab& prefab = prefab_at(i);
        if (i == dense || (prefab.body != Body::Static && prefab.body != Body::Dynamic) || !is_live(i)) {
            return false;
        }
        const AABB other = box(i);
        // What stands on a one-way platform must not sink into it.
        if (prefab.one_way && (!blueprint_.side_view || at.y - old_half.y < other.max.y - kSnap ||
                               area.min.y >= other.max.y - kSkin)) {
            return false;
        }
        return std::min(area.max.x, other.max.x) - std::max(area.min.x, other.min.x) > kSkin &&
               std::min(area.max.y, other.max.y) - std::max(area.min.y, other.min.y) > kSkin;
    };
    // Besides the wanted place, those flush with the solids around come into question.
    constexpr u32 kMostNear = 256u;
    u32 around_it[kMostNear]{};
    u32 near_count = 0u;  // All of them, even if not all are listed
    const AABB around{low - half, high + half};
    for (u32 i = 0; i < total; ++i) {
        if (blocks(i, around)) {
            if (near_count < kMostNear) {
                around_it[near_count] = i;
            }
            ++near_count;
            const AABB other = box(i);
            add(xs, x_count, other.min.x - half.x, low.x, high.x);
            add(xs, x_count, other.max.x + half.x, low.x, high.x);
            add(ys, y_count, other.min.y - half.y, low.y, high.y);
            add(ys, y_count, other.max.y + half.y, low.y, high.y);
        }
    }
    f32 best = 1e30f;
    for (u32 y = 0; y < y_count; ++y) {
        for (u32 x = 0; x < x_count; ++x) {
            const Vec2 center{xs[x], ys[y]};
            const f32 detour = std::fabs(center.x - wanted.x) + std::fabs(center.y - wanted.y);
            if (detour >= best) {
                continue;
            }
            const AABB area = AABB::from_center_half_extents(center, half);
            bool free = true;
            const bool listed = near_count <= kMostNear;
            for (u32 k = 0; free && k < (listed ? near_count : total); ++k) {
                free = !blocks(listed ? around_it[k] : k, area);
            }
            if (free) {
                best = detour;
                out = center;
            }
        }
    }
    return best < 1e30f;
}

// Gives an entity another size. If something kinematic has no room for it, it keeps its size and
// tick() tries again: move_axis() does not stop at a solid one is already inside of.
void GameRuntime::resize(u32 dense, Vec2 half) noexcept {
    auto& tr = world_.transforms();
    auto& col = world_.colliders();
    Actor& actor = actor_ref(dense);
    actor.flags &= ~static_cast<u32>(ACTOR_CRAMPED);
    const Vec2 old_half{col.half_w[dense], col.half_h[dense]};
    if (half == old_half) {
        return;
    }
    const Vec2 lift{0.0f, blueprint_.side_view ? half.y - old_half.y : 0.0f};  // Keep standing on the ground
    const Vec2 here{tr.pos_x[dense], tr.pos_y[dense]};
    Vec2 position = here + lift;
    const bool grows = half.x > old_half.x || half.y > old_half.y;
    if (grows && prefab_at(dense).body == Body::Kinematic && !find_room(dense, here, old_half, half, position)) {
        actor.flags |= ACTOR_CRAMPED;
        return;
    }
    tr.pos_x[dense] = position.x;
    tr.pos_y[dense] = position.y;
    actor.origin += lift;  // Paths go on at the height of the feet
    col.half_w[dense] = half.x;
    col.half_h[dense] = half.y;
}

// Turns an entity into another prefab in place.
void GameRuntime::apply_prefab(u32 dense, u32 index, bool keep_size) noexcept {
    const Prefab& prefab = blueprint_.prefabs[index];
    auto& col = world_.colliders();
    auto& tags = world_.tags();
    const ecs::EntityDesc d = describe(prefab, {}, {col.half_w[dense], col.half_h[dense]}, {});
    col.restitution[dense] = d.restitution;
    col.inv_mass[dense] = d.is_static != 0u ? 0.0f : d.inv_mass;
    col.is_static[dense] = d.is_static;
    col.active[dense] = d.collider_active;
    tags.tag[dense] = d.tag;
    tags.flags[dense] = index;
    actor_ref(dense).prefab = index;
    if (!keep_size) {
        resize(dense, prefab.half);
    }
}

// Puts an entity to its start or checkpoint: with the size it had there, which is known to fit, and
// from there on with its present size as far as there is room.
void GameRuntime::return_to_start(u32 dense, Vec2 offset) noexcept {
    auto& tr = world_.transforms();
    auto& col = world_.colliders();
    Actor& actor = actor_ref(dense);
    const Vec2 origin = actor.origin;
    const Vec2 half = (actor.flags & ACTOR_CRAMPED) != 0u ? prefab_at(dense).half : Vec2{col.half_w[dense], col.half_h[dense]};
    col.half_w[dense] = actor.start_half.x;
    col.half_h[dense] = actor.start_half.y;
    tr.pos_x[dense] = actor.start.x + offset.x;
    tr.pos_y[dense] = actor.start.y + offset.y;
    resize(dense, half);
    actor.origin = origin;
}

void GameRuntime::perform(Scratch& s, const Action& action, EntityId a, EntityId b) noexcept {
    auto& tr = world_.transforms();
    auto& vel = world_.velocities();
    switch (action.type) {
        case ActionType::Destroy:
            for_each_target(action, a, b, [&](u32 i) { kill(s, i); });
            break;
        case ActionType::Damage:
            if (const i32 amount = value_of(action.operand); amount > 0) {
                for_each_target(action, a, b, [&](u32 i) { hurt(s, i, amount); });
            }
            break;
        case ActionType::Heal:
            for_each_target(action, a, b, [&, amount = std::max(value_of(action.operand), 0)](u32 i) {
                Actor& actor = actor_ref(i);
                const i32 healed = std::min(amount, std::max(prefab_at(i).health - actor.health, 0));
                actor.health += healed;
                actor.wounds = std::max(actor.wounds - (amount - healed), 0);
            });
            break;
        case ActionType::Spawn: {
            Vec2 position{};
            const Vec2 half = blueprint_.prefabs[action.prefab].half;
            if (find_place(s, action, a, b, EntityId::invalid(), half, position)) {
                const EntityId id = spawn(action.prefab, position, half, action.velocity);
                if (id.is_valid() && action.velocity != Vec2{} && blueprint_.prefabs[action.prefab].controller.type == ControllerType::None) {
                    actors_[id.index()].facing = action.velocity.normalized();
                }
            }
            break;
        }
        case ActionType::Become:
            for_each_target(action, a, b, [&](u32 i) {
                if (actor_at(i).prefab == action.prefab) {
                    return;
                }
                const auto& col = world_.colliders();
                const Vec2 normal = prefab_at(i).half;
                Actor& actor = actor_ref(i);
                const bool custom = (actor.flags & ACTOR_PLACED) != 0u && (col.half_w[i] != normal.x || col.half_h[i] != normal.y);
                const Prefab& before = prefab_at(i);
                actor.flags &= custom ? ~0u : ~static_cast<u32>(ACTOR_PLACED);
                if (before.body == Body::Dynamic && blueprint_.prefabs[action.prefab].body != Body::Dynamic &&
                    (actor.flags & ACTOR_GLIDING) != 0u) {  // A crate on its way: it would stop between two cells
                    tr.pos_x[i] = actor.goal.x;
                    tr.pos_y[i] = actor.goal.y;
                    actor.step = 0u;
                    actor.flags &= ~static_cast<u32>(ACTOR_GLIDING);
                    vel.vel_x[i] = 0.0f;
                    vel.vel_y[i] = 0.0f;
                }
                // A player keeps the damage it has taken; a power-up must not heal it when it ends.
                const i32 damage = std::max(before.health - actor.health, 0) + actor.wounds;
                const bool stays_player = before.controller.type != ControllerType::None &&
                                          blueprint_.prefabs[action.prefab].controller.type != ControllerType::None;
                apply_prefab(i, action.prefab, custom);
                stop_undriven(i, before);
                const i32 full = prefab_at(i).health;
                actor.health = stays_player ? std::max(full - damage, 1) : full;
                actor.wounds = stays_player ? damage - (full - actor.health) : 0;
                actor.heading = {};
                actor.origin = {tr.pos_x[i], tr.pos_y[i]};
                actor.path_index = 1u;
                actor.path_reverse = 0u;
                actor.age = 0u;
                std::fill(std::begin(actor.timers), std::end(actor.timers), 0u);
            });
            break;
        case ActionType::SetVelocity:
            for_each_target(action, a, b, [&](u32 i) {
                Actor& actor = actor_ref(i);
                actor.flags &= ~static_cast<u32>(ACTOR_PUSHED);
                if (action.has_x) {
                    vel.vel_x[i] = action.velocity.x;
                }
                if (action.has_y) {
                    vel.vel_y[i] = action.velocity.y;
                    actor.flags &= ~static_cast<u32>(ACTOR_GROUNDED | ACTOR_JUMP_HELD);
                }
                if (find_behavior(prefab_at(i), BehaviorType::Bounce) != nullptr) {
                    const Vec2 heading = Vec2{vel.vel_x[i], vel.vel_y[i]}.normalized();
                    actor.heading = heading == Vec2{} ? actor.heading : heading;
                }
            });
            break;
        case ActionType::Teleport:
            for_each_target(action, a, b, [&](u32 i) {
                const auto& col = world_.colliders();
                Vec2 to{};
                if (find_place(s, action, a, b, world_.entity_at(i), {col.half_w[i], col.half_h[i]}, to)) {
                    if (action.place == Action::Place::Start) {
                        return_to_start(i, action.offset);
                    } else {
                        tr.pos_x[i] = to.x;
                        tr.pos_y[i] = to.y;
                    }
                    vel.vel_x[i] = 0.0f;
                    vel.vel_y[i] = 0.0f;
                    Actor& actor = actor_ref(i);
                    actor.previous = {tr.pos_x[i], tr.pos_y[i]};
                    actor.ground = actor.previous;
                    actor.ground_half = {col.half_w[i], col.half_h[i]};
                    actor.goal = actor.previous;  // Also one cell further: not back to where it came from
                    actor.step = 0u;
                    actor.flags &= ~static_cast<u32>(ACTOR_GLIDING);
                }
            });
            break;
        case ActionType::Checkpoint: {
            sound(blueprint_.checkpoint_sound);
            const u32 total = world_.entity_count();
            for (u32 i = 0; i < total; ++i) {
                if (has_bit(blueprint_.player_mask, actor_at(i).prefab)) {
                    // A checkpoint touched in mid-air, say over a pit, must not become a trap.
                    Actor& actor = actor_ref(i);
                    const bool falls = blueprint_.side_view && prefab_at(i).gravity_scale != 0.0f;
                    const auto& col = world_.colliders();
                    const bool on_grid = prefab_at(i).controller.type == ControllerType::Grid;  // Then the cell it enters
                    actor.start = falls ? actor.ground : (on_grid ? actor.goal : Vec2{tr.pos_x[i], tr.pos_y[i]});
                    actor.start_half = falls ? actor.ground_half : Vec2{col.half_w[i], col.half_h[i]};
                }
            }
            break;
        }
        case ActionType::SetVar:
        case ActionType::AddVar:
        case ActionType::SubVar:
        case ActionType::MulVar:
        case ActionType::DivVar: {
            const i64 before = variable(action.var);
            const i64 by = value_of(action.operand);
            const i64 result = action.type == ActionType::SetVar   ? by
                               : action.type == ActionType::AddVar ? before + by
                               : action.type == ActionType::SubVar ? before - by
                               : action.type == ActionType::MulVar ? before * by
                               : by == 0                           ? before
                                                                   : before / by;
            const i32 value = saturate(result);
            if (action.var == VAR_LIVES) {
                header_->lives = std::clamp(value, 0, 99);
                if (header_->lives == 0) {
                    s.request(Pending::Lose);
                }
            } else {
                header_->vars[action.var] = value;
            }
            break;
        }
        case ActionType::Message:
            header_->message = action.text;
            header_->message_ticks = action.ticks;
            break;
        case ActionType::Push: {
            Action origin = action;
            origin.offset = {};
            Vec2 from{};
            if (!find_place(s, origin, a, b, EntityId::invalid(), {}, from)) {
                break;
            }
            for_each_target(action, a, b, [&](u32 i) {
                const Vec2 away = (Vec2{tr.pos_x[i], tr.pos_y[i]} - from).normalized();
                const Vec2 direction = away == Vec2{} ? Vec2{0.0f, 1.0f} : away;
                const Prefab& prefab = prefab_at(i);
                const bool falls = blueprint_.side_view && prefab.gravity_scale != 0.0f;
                const bool rests = vel.vel_x[i] == 0.0f && (falls || vel.vel_y[i] == 0.0f);
                vel.vel_x[i] = direction.x * action.amount;
                vel.vel_y[i] = direction.y * action.amount;
                Actor& actor = actor_ref(i);
                actor.locked = 10u;
                actor.dash = 0u;
                actor.flags &= ~static_cast<u32>(ACTOR_GROUNDED | ACTOR_JUMP_HELD | ACTOR_CLIMBING);
                if (prefab.controller.type == ControllerType::None && prefab.body != Body::Dynamic && (rests || drives(prefab))) {
                    actor.flags |= ACTOR_PUSHED;  // Not a bullet: that flies on in the new direction
                }
            });
            break;
        }
        case ActionType::Sound:
            if (action.sound != kNone) {
                Effect e{};
                e.index = action.sound;
                e.amount = action.amount;
                emit(e);
            }
            break;
        case ActionType::Music: header_->music = action.sound; break;
        case ActionType::Particles:
        case ActionType::Popup: {
            Effect e{};
            e.type = action.type == ActionType::Popup ? EffectType::Popup : EffectType::Particles;
            if (!find_place(s, action, a, b, EntityId::invalid(), {}, e.at)) {
                break;
            }
            e.style = action.style;
            e.index = action.text;
            e.count = action.count;
            e.ticks = action.ticks;
            e.color = action.color;
            u32 dense = 0u;
            const EntityId source = action.place == Action::Place::A ? a : (action.place == Action::Place::B ? b : EntityId::invalid());
            if (action.type == ActionType::Particles && !action.has_color && world_.try_get_dense_index(source, dense)) {
                e.color = prefab_at(dense).color;
            }
            emit(e);
            break;
        }
        case ActionType::Shake:
        case ActionType::Flash: {
            Effect e{};
            e.type = action.type == ActionType::Shake ? EffectType::Shake : EffectType::Flash;
            e.amount = action.amount;
            e.ticks = action.ticks;
            e.color = action.color;
            emit(e);
            break;
        }
        case ActionType::LoseLife: s.request(Pending::LoseLife); break;
        case ActionType::Win: s.request(Pending::Win); break;
        case ActionType::Lose: s.request(Pending::Lose); break;
        case ActionType::RestartLevel: s.request(Pending::RestartLevel); break;
        case ActionType::NextLevel:
            if (header_->level + 1u >= blueprint_.levels.size()) {
                s.request(Pending::Win);
            } else if (s.pending < Pending::GotoLevel) {
                s.goto_level = header_->level + 1u;
                s.request(Pending::GotoLevel);
            }
            break;
        case ActionType::Wait:  // Done by run_actions()
            break;
        case ActionType::GotoLevel:
            if (s.pending < Pending::GotoLevel) {
                s.goto_level = static_cast<u32>(action.value) - 1u;
                s.request(Pending::GotoLevel);
            }
            break;
        default:
            break;
    }
}

void GameRuntime::run_touch_rule(Scratch& s, u32 index) noexcept {
    const Rule& rule = blueprint_.rules[index];
    const Contact* known = contacts_;
    const Contact* known_end = contacts_ + header_->contact_count;
    for (u32 c = 0; c < s.contact_count; ++c) {
        const Contact contact = s.contacts[c];
        // Both lists are sorted, so the search only ever moves forward.
        while (known != known_end && (known->a != contact.a ? known->a < contact.a : known->b < contact.b)) {
            ++known;
        }
        const bool is_new = known == known_end || !(*known == contact);
        if (!is_new && !rule.stay) {
            continue;
        }
        const EntityId ids[2] = {EntityId{contact.a}, EntityId{contact.b}};
        u32 dense[2]{};
        if (!world_.try_get_dense_index(ids[0], dense[0]) || !world_.try_get_dense_index(ids[1], dense[1])) {
            continue;
        }
        const auto used_up = [&](u32 i) noexcept {
            return (actor_at(i).flags & (ACTOR_DYING | ACTOR_SPENT)) == ACTOR_DYING;
        };
        if (used_up(dense[0]) || used_up(dense[1])) {
            continue;
        }
        for (u32 swap = 0; swap < 2u; ++swap) {
            const u32 a = swap;
            const u32 b = 1u - swap;
            if (has_bit(rule.a, s.seen[ids[a].index()]) && has_bit(rule.b, s.seen[ids[b].index()]) &&
                (rule.sides == SIDE_ANY || (rule.sides & touched_side(dense[a], dense[b])) != 0u)) {
                trigger(s, index, ids[a], ids[b]);
                break;
            }
        }
    }
}

// Pairs that touched in the last tick and do not anymore. Those of which one was destroyed in this tick
// come at the end, while both are still known.
void GameRuntime::run_touch_end(Scratch& s, u32 index, bool of_the_dead) noexcept {
    const Rule& rule = blueprint_.rules[index];
    const Contact* now = s.contacts;
    const Contact* now_end = s.contacts + s.contact_count;
    const Contact* list = of_the_dead ? s.contacts : contacts_;
    const u32 count = of_the_dead ? s.contact_count : header_->contact_count;
    for (u32 c = 0; c < count; ++c) {
        const Contact contact = list[c];
        if (of_the_dead && s.ended[c] != 1u) {
            continue;
        }
        if (!of_the_dead) {
            while (now != now_end && (now->a != contact.a ? now->a < contact.a : now->b < contact.b)) {
                ++now;
            }
            if (now != now_end && *now == contact) {
                continue;
            }
        }
        const EntityId ids[2] = {EntityId{contact.a}, EntityId{contact.b}};
        u32 dense[2]{};
        if (!world_.try_get_dense_index(ids[0], dense[0]) || !world_.try_get_dense_index(ids[1], dense[1])) {
            continue;
        }
        for (u32 a = 0; a < 2u; ++a) {
            const u32 first = s.seen[ids[a].index()];
            const u32 second = s.seen[ids[1u - a].index()];
            if (first != kNone && second != kNone && has_bit(rule.a, first) && has_bit(rule.b, second)) {
                trigger(s, index, ids[a], ids[1u - a]);
                break;
            }
        }
    }
}

void GameRuntime::run_rules(Scratch& s, const InputFrame& input) noexcept {
    const u32 pressed = newly_pressed(input);
    const u32 rule_count = static_cast<u32>(blueprint_.rules.size());
    const u32 level_bit = 1u << header_->level;
    const EntityId none = EntityId::invalid();
    // Every event is judged by what things were when it happened. Otherwise a lamp that one rule
    // switches on would be switched off again by the next rule in the same tick.
    std::fill_n(s.seen, capacity_, kNone);
    for (u32 i = 0; i < world_.entity_count(); ++i) {
        s.seen[world_.entity_at(i).index()] = actor_at(i).prefab;
    }
    const auto was = [&](u64 mask, EntityId id) noexcept {
        const u32 prefab = s.seen[id.index()];
        return prefab != kNone && has_bit(mask, prefab);
    };
    run_delayed(s);

    for (u32 r = 0; r < rule_count; ++r) {
        const Rule& rule = blueprint_.rules[r];
        if ((rule.levels & level_bit) == 0u) {
            continue;
        }
        switch (rule.event) {
            case EventType::Touch:
                run_touch_rule(s, r);
                break;
            case EventType::TouchEnd:
                run_touch_end(s, r, false);
                break;
            case EventType::LevelStart:
                if (header_->level_tick == 0u) {
                    trigger(s, r, none, none);
                }
                break;
            case EventType::Timer: {
                const u32 t = header_->level_tick;
                if (t >= rule.delay_ticks && (t - rule.delay_ticks) % rule.every_ticks == 0u) {
                    trigger(s, r, none, none);
                }
                break;
            }
            case EventType::Key:
                if ((pressed & rule.button) != 0u) {
                    trigger(s, r, none, none);
                }
                break;
            case EventType::Click: {
                if ((pressed & BUTTON_MOUSE) == 0u) {
                    break;
                }
                if (rule.a == 0u) {
                    trigger(s, r, none, none);
                    break;
                }
                const u32 total = world_.entity_count();
                for (u32 i = 0; i < total; ++i) {
                    if (was(rule.a, world_.entity_at(i)) && is_live(i) && box(i).contains(input.mouse)) {
                        trigger(s, r, world_.entity_at(i), none);
                    }
                }
                break;
            }
            case EventType::LeaveBounds:
                for (u32 i = 0; i < s.exit_count; ++i) {
                    if (was(rule.a, s.exits[i])) {
                        trigger(s, r, s.exits[i], none);
                    }
                }
                break;
            case EventType::Destroyed:
            case EventType::Condition:
            default:
                break;
        }
    }

    // What is destroyed touches nothing anymore. Both events may destroy further things, so this goes on
    // until nothing new has died. Every thing dies once, and every contact ends once.
    u32 next_death = 0u;
    std::fill_n(s.ended, s.contact_count, static_cast<u8>(0u));  // 1 = ends now, 2 = has ended
    const auto dying = [&](u64 id) noexcept { return (actors_[EntityId{id}.index()].flags & ACTOR_DYING) != 0u; };
    const auto run_deaths = [&]() noexcept {
        for (bool more = true; more;) {
            for (; next_death < s.death_count; ++next_death) {
                const EntityId id = s.deaths[next_death];
                const u32 prefab = actors_[id.index()].prefab;
                for (u32 r = 0; r < rule_count; ++r) {
                    const Rule& rule = blueprint_.rules[r];
                    if (rule.event == EventType::Destroyed && (rule.levels & level_bit) != 0u && has_bit(rule.a, prefab)) {
                        trigger(s, r, id, none);
                    }
                }
            }
            more = false;
            for (u32 c = 0; c < s.contact_count; ++c) {
                if (s.ended[c] == 0u && (dying(s.contacts[c].a) || dying(s.contacts[c].b))) {
                    s.ended[c] = 1u;
                    more = true;
                }
            }
            for (u32 r = 0; more && r < rule_count; ++r) {
                if (blueprint_.rules[r].event == EventType::TouchEnd && (blueprint_.rules[r].levels & level_bit) != 0u) {
                    run_touch_end(s, r, true);
                }
            }
            for (u32 c = 0; more && c < s.contact_count; ++c) {
                s.ended[c] = s.ended[c] == 1u ? static_cast<u8>(2u) : s.ended[c];
            }
        }
    };
    run_deaths();

    // Conditions come last so that they see the results of everything above.
    for (u32 r = 0; r < rule_count; ++r) {
        const Rule& rule = blueprint_.rules[r];
        if (rule.event != EventType::Condition || (rule.levels & level_bit) == 0u) {
            continue;
        }
        const bool now = check_all(s, rule, none, none);
        const bool before = get_flag(header_->rules_true, r);
        set_flag(header_->rules_true, r, now);
        if (now && !before) {
            trigger(s, r, none, none);
        }
    }
    run_deaths();  // What a condition has destroyed
}

// ============================================================================
// Tick
// ============================================================================

void GameRuntime::respawn_players() noexcept {
    auto& tr = world_.transforms();
    auto& vel = world_.velocities();
    const u32 total = world_.entity_count();
    for (u32 i = 0; i < total; ++i) {
        Actor& actor = actor_ref(i);
        if (!has_bit(blueprint_.player_mask, actor.prefab)) {
            continue;
        }
        return_to_start(i, {});
        const Actor before = actor;
        init_actor(actor, before.prefab, before.start, before.start_half);
        actor.flags = before.flags & static_cast<u32>(ACTOR_CRAMPED | ACTOR_PLACED);
        actor.placement = before.placement;
        actor.origin = before.origin;
        actor.previous = {tr.pos_x[i], tr.pos_y[i]};
        actor.invulnerable = std::max(prefab_at(i).invulnerable_ticks, kTicksPerSecond);
        vel.vel_x[i] = 0.0f;
        vel.vel_y[i] = 0.0f;
    }
}

void GameRuntime::finish_tick(Scratch& s, TickStats& stats) noexcept {
    GameHeader& h = *header_;
    // Backwards, because destroying moves the last entity into the gap.
    for (u32 i = world_.entity_count(); i-- > 0u;) {
        if (!is_live(i)) {
            for (Delayed& d : h.delayed) {  // "spawn at a" still works after "wait"
                const u64 id = world_.entity_at(i).raw;
                const Vec2 at{world_.transforms().pos_x[i], world_.transforms().pos_y[i]};
                d.at[0] = d.ticks != 0u && d.a == id ? at : d.at[0];
                d.at[1] = d.ticks != 0u && d.b == id ? at : d.at[1];
            }
            (void)world_.destroy_entity(world_.entity_at(i));
        }
    }
    for (u32 k = 0; k < s.arrival_count && s.contact_count < contact_capacity_; ++k) {
        Contact* const end = s.contacts + s.contact_count;
        Contact* const at = std::lower_bound(s.contacts, end, s.arrivals[k], [](const Contact& l, const Contact& r) {
            return l.a != r.a ? l.a < r.a : l.b < r.b;
        });
        if (at == end || !(*at == s.arrivals[k])) {
            std::copy_backward(at, end, end + 1);
            *at = s.arrivals[k];
            ++s.contact_count;
        }
    }
    std::copy_n(s.contacts, s.contact_count, contacts_);
    h.contact_count = s.contact_count;
    ++h.tick;
    ++h.level_tick;
    world_.advance_tick();
    if (blueprint_.time_limit_ticks != 0u && h.level_tick >= blueprint_.time_limit_ticks) {
        s.time_up = s.pending < Pending::RestartLevel;
        s.request(Pending::LoseLife);
    }

    const auto restart_level = [&]() noexcept {
        for (u32 v = 0; v < kMaxVars; ++v) {
            h.vars[v] = has_bit(blueprint_.saved_vars, v) ? h.vars[v] : h.level_start_vars[v];
        }
        begin_level(h.level);
        stats.level_changed = true;
    };
    switch (s.pending) {
        case Pending::Win:
            h.status = static_cast<u32>(Status::Won);
            sound(blueprint_.win_sound);
            break;
        case Pending::Lose:
            h.status = static_cast<u32>(Status::Lost);
            sound(blueprint_.lose_sound);
            break;
        case Pending::GotoLevel:
            sound(blueprint_.level_sound);
            begin_level(s.goto_level);
            stats.level_changed = true;
            break;
        case Pending::RestartLevel: restart_level(); break;
        case Pending::LoseLife:
            stats.life_lost = true;
            if (const u32 dense = player_dense(); dense != kNone) {
                cue(dense, Cue::Destroyed);
                if (blueprint_.default_effects) {
                    Effect e{};
                    e.type = EffectType::Particles;
                    e.color = prefab_at(dense).color;
                    e.count = 16u;
                    e.at = {world_.transforms().pos_x[dense], world_.transforms().pos_y[dense]};
                    emit(e);
                    e.type = EffectType::Shake;
                    e.amount = 0.25f;
                    e.ticks = 15u;
                    emit(e);
                }
            }
            ++h.lives_lost;
            --h.lives;
            if (h.lives <= 0) {
                h.lives = 0;
                h.status = static_cast<u32>(Status::Lost);
                sound(blueprint_.lose_sound);
            } else if (blueprint_.restart_on_death || s.time_up ||
                       blueprint_.levels[h.level].camera.mode == CameraMode::Scroll) {
                restart_level();
            } else {
                respawn_players();
            }
            break;
        case Pending::None:
        default: break;
    }
}

TickStats GameRuntime::tick(const InputFrame& raw_input) noexcept {
    TickStats stats{};
    effect_count_ = 0u;
    if (!is_initialized() || status() != Status::Playing) {
        return stats;
    }
    const memory::ScopedFrameMark mark(scratch_);
    Scratch s{};
    s.input = raw_input;
    if (!std::isfinite(s.input.mouse.x) || !std::isfinite(s.input.mouse.y)) {
        s.input.mouse = {};
    }
    if (!prepare_scratch(s)) {
        ++header_->dropped;
        return stats;
    }

    header_->message_ticks -= header_->message_ticks > 0u ? 1u : 0u;
    const auto& tr = world_.transforms();
    const u32 total = world_.entity_count();
    for (u32 i = 0; i < total; ++i) {
        Actor& actor = actor_ref(i);
        actor.previous = {tr.pos_x[i], tr.pos_y[i]};
        actor.invulnerable -= actor.invulnerable > 0u ? 1u : 0u;
        actor.cooldown -= actor.cooldown > 0u ? 1u : 0u;
        actor.hurt -= actor.hurt > 0u ? 1u : 0u;
        actor.locked -= actor.locked > 0u ? 1u : 0u;
        actor.dash_wait -= actor.dash_wait > 0u ? 1u : 0u;
        ++actor.age;
        if ((actor.flags & ACTOR_CRAMPED) != 0u && (actor.age + i) % 8u == 0u) {  // Not all in the same tick
            resize(i, prefab_at(i).half);
            actor.previous = {tr.pos_x[i], tr.pos_y[i]};
        }
    }

    collect_solids(s);
    move_platforms(s);
    think(s, s.input);
    move_all(s);
    keep_in_view(s);
    handle_exits(s);
    find_contacts(s);
    run_rules(s, s.input);
    header_->buttons = s.input.buttons | static_cast<u32>(s.input.buttons2) << 16u;
    stats.rules_run = s.rules_run;
    stats.touches = s.contact_count;
    finish_tick(s, stats);
    return stats;
}

// ============================================================================
// Snapshots, hashing, live edits
// ============================================================================

bool GameRuntime::save_snapshot(GameSnapshot& out) const noexcept {
    return is_initialized() && world_.save_snapshot(out.world_) &&
           out.state_.copy_from(state_arena_.base_ptr(), state_arena_.used_bytes(), header_->tick, capacity_);
}

bool GameRuntime::restore_snapshot(const GameSnapshot& snapshot) noexcept {
    if (!is_initialized() || !snapshot.is_valid() || snapshot.state_.size_bytes() != state_arena_.used_bytes() ||
        snapshot.state_.max_entities() != capacity_) {
        return false;
    }
    // The snapshot may stem from another version of the blueprint; its indices must fit this one.
    GameHeader saved{};
    std::memcpy(&saved, snapshot.state_.data(), sizeof(saved));
    if (saved.level >= blueprint_.levels.size() || saved.contact_count > contact_capacity_ ||
        !world_.restore_snapshot(snapshot.world_)) {
        return false;
    }
    std::memcpy(state_arena_.base_ptr(), snapshot.state_.data(), snapshot.state_.size_bytes());
    const u32 total = world_.entity_count();
    for (u32 i = 0; i < total; ++i) {
        if (actor_at(i).prefab >= blueprint_.prefabs.size()) {
            actor_ref(i).prefab = 0u;
        }
        if (actor_at(i).placement != kNone && actor_at(i).placement >= blueprint_.levels[header_->level].entities.size()) {
            actor_ref(i).placement = kNone;
        }
    }
    for (Delayed& d : header_->delayed) {
        if (d.ticks != 0u && d.rule >= blueprint_.rules.size()) {
            d = Delayed{};
        }
    }
    if (header_->music != kNone && header_->music >= blueprint_.music.size()) {
        header_->music = kNone;
    }
    return true;
}

u64 GameRuntime::state_hash() const noexcept {
    if (!is_initialized()) {
        return 0u;
    }
    u64 h = fnv1a_64_value(world_.compute_state_hash(), *header_);
    h = fnv1a_64_update(h, contacts_, sizeof(Contact) * header_->contact_count);
    const u32 total = world_.entity_count();
    for (u32 i = 0; i < total; ++i) {
        h = fnv1a_64_value(h, actor_at(i));
    }
    return h;
}

// The nearest cell of the grid on which the player started.
static Vec2 on_grid(Vec2 at, Vec2 start, f32 cell) noexcept {
    return start + Vec2{std::round((at.x - start.x) / cell), std::round((at.y - start.y) / cell)} * cell;
}

// Something keeps its speed when it changes into something else, but not a speed that came from a
// behavior or a controller it no longer has: nothing would ever stop it.
void GameRuntime::stop_undriven(u32 dense, const Prefab& before) noexcept {
    const Prefab& after = prefab_at(dense);
    auto& vel = world_.velocities();
    const bool falls = blueprint_.side_view && after.gravity_scale != 0.0f;
    const bool other_control = before.controller.type != after.controller.type;
    const bool slid = before.body == Body::Dynamic && after.body != Body::Dynamic && !drives(after);  // Nothing brakes it now
    if ((drives(before) && !drives(after)) || other_control || slid) {
        vel.vel_x[dense] = 0.0f;
        vel.vel_y[dense] = falls ? vel.vel_y[dense] : 0.0f;
    } else if (after.controller.type == ControllerType::TopDown && after.controller.axis != before.controller.axis) {
        vel.vel_x[dense] = after.controller.axis == Axis::Y ? 0.0f : vel.vel_x[dense];
        vel.vel_y[dense] = after.controller.axis == Axis::X && !falls ? 0.0f : vel.vel_y[dense];
    }
    if (other_control) {
        Actor& actor = actor_ref(dense);
        actor.flags &= ~static_cast<u32>(ACTOR_GLIDING | ACTOR_CLIMBING | ACTOR_JUMP_HELD);
        actor.step = 0u;
        actor.dash = 0u;
        actor.jump_buffer = 0u;
        actor.goal = {world_.transforms().pos_x[dense], world_.transforms().pos_y[dense]};
        if (after.controller.type == ControllerType::Grid) {
            // The grid is that of the level: a checkpoint may lie anywhere.
            const std::vector<Placement>& placed = blueprint_.levels[header_->level].entities;
            const Vec2 anchor = actor.placement < placed.size() ? placed[actor.placement].position : actor.start;
            actor.goal = on_grid(actor.goal, anchor, after.controller.cell);  // It walks there by itself
            actor.start = on_grid(actor.start, anchor, after.controller.cell);
        }
    }
}

// Switches to a blueprint whose current level has the same layout, touching nothing else.
void GameRuntime::reload_in_place(const Blueprint& next) {
    Blueprint copy = next;
    u32 prefab_map[kMaxPrefabs]{};
    for (u32 i = 0; i < blueprint_.prefabs.size(); ++i) {
        prefab_map[i] = copy.find_prefab(blueprint_.prefabs[i].name);
    }
    u64 fired[2]{};
    u64 was_true[2]{};
    Delayed delayed[kMaxDelayed]{};
    const u32 level_music = blueprint_.levels[header_->level].music;
    const bool usual_music = header_->music == level_music;
    const std::string music_name = header_->music == kNone ? std::string() : blueprint_.music[header_->music].name;
    for (u32 r = 0; r < copy.rules.size(); ++r) {
        for (u32 old = 0; old < blueprint_.rules.size(); ++old) {
            const bool same = copy.rules[r].id.empty()
                                  ? (r == old && blueprint_.rules[old].id.empty())
                                  : copy.rules[r].id == blueprint_.rules[old].id;
            if (same) {
                set_flag(fired, r, get_flag(header_->rules_fired, old));
                set_flag(was_true, r, get_flag(header_->rules_true, old));
                for (u32 d = 0; d < kMaxDelayed; ++d) {  // What waits goes on if the rule still has that many actions
                    const Delayed& was = header_->delayed[d];
                    const usize actions = was.is_else != 0u ? copy.rules[r].otherwise.size() : copy.rules[r].actions.size();
                    if (was.ticks != 0u && was.rule == old && was.next < actions) {
                        delayed[d] = was;
                        delayed[d].rule = r;
                    }
                }
                break;
            }
        }
    }

    // Static tiles are merged into larger boxes, which can look different after any change: they are all
    // made anew. The same goes for zones.
    const u32 level = header_->level;
    u64 rebuilt = 0u;
    for (u32 i = 0; i < blueprint_.prefabs.size(); ++i) {
        const bool now = prefab_map[i] != kNone && copy.prefabs[prefab_map[i]].mergeable;
        if (blueprint_.prefabs[i].mergeable || now) {
            rebuilt |= prefab_map[i] != kNone ? 1ULL << prefab_map[i] : 0ULL;
            for (u32 k = world_.entity_count(); k-- > 0u;) {
                // Not what has only become a tile: it would not be made again.
                const u32 placed = actor_at(k).placement;
                if (actor_at(k).prefab == i && placed != kNone && blueprint_.levels[level].entities[placed].prefab == i) {
                    (void)world_.destroy_entity(world_.entity_at(k));
                }
            }
        }
    }

    // Nothing below can fail.
    std::swap(blueprint_, copy);
    const Blueprint& old = copy;
    // The old level in terms of the new prefabs.
    Level& before_level = copy.levels[level];
    for (Placement& e : before_level.entities) {
        e.prefab = prefab_map[e.prefab];
    }
    std::copy(std::begin(fired), std::end(fired), header_->rules_fired);
    std::copy(std::begin(was_true), std::end(was_true), header_->rules_true);
    std::copy(std::begin(delayed), std::end(delayed), header_->delayed);
    header_->music = usual_music ? blueprint_.levels[header_->level].music : kNone;
    for (u32 m = 0; !usual_music && m < blueprint_.music.size(); ++m) {
        header_->music = blueprint_.music[m].name == music_name ? m : header_->music;
    }
    for (u32 i = world_.entity_count(); i-- > 0u;) {
        if (prefab_map[actor_at(i).prefab] == kNone) {
            (void)world_.destroy_entity(world_.entity_at(i));
        }
    }
    const u32 total = world_.entity_count();
    for (u32 i = 0; i < total; ++i) {
        Actor& actor = actor_ref(i);
        const Prefab& before = old.prefabs[actor.prefab];
        const Prefab& after = blueprint_.prefabs[prefab_map[actor.prefab]];
        actor.prefab = prefab_map[actor.prefab];
        actor.health = std::max(1, actor.health + (after.health - before.health));
        actor.health = std::min(actor.health, std::max(after.health, 1));
        for (u32 slot = 0; slot < kMaxBehaviors; ++slot) {
            const Behavior* was = slot < before.behaviors.size() ? &before.behaviors[slot] : nullptr;
            const Behavior* is = slot < after.behaviors.size() ? &after.behaviors[slot] : nullptr;
            const bool same = was != nullptr && is != nullptr ? was->type == is->type && was->axis == is->axis
                                                              : was == is;
            if (!same) {
                actor.heading = {};
                actor.timers[slot] = 0u;
            }
        }
    }
    update_level(before_level, rebuilt);
    for (u32 k = 0; k < old.prefabs.size(); ++k) {
        for (u32 i = 0; i < world_.entity_count(); ++i) {
            if (prefab_map[k] == actor_at(i).prefab) {
                stop_undriven(i, old.prefabs[k]);
            }
        }
    }
    index_blueprint();
}

// Finds for each thing in the new list the one in the old list that it was, or kNone.
static void match_placements(const std::vector<Placement>& before, const std::vector<Placement>& after, std::vector<u32>& old_of) {
    old_of.assign(after.size(), kNone);
    std::vector<bool> used(before.size(), false);
    u32 first_free = 0u;
    for (u32 n = 0; n < after.size(); ++n) {
        while (first_free < before.size() && used[first_free]) {
            ++first_free;
        }
        for (u32 k = first_free; k < before.size(); ++k) {
            if (!used[k] && before[k].prefab == after[n].prefab && before[k].position == after[n].position) {
                used[k] = true;
                old_of[n] = k;
                break;
            }
        }
    }
}

// Changes the things in the running level to what the new blueprint says. The prefabs in before are
// already those of the new blueprint; things of the prefabs in rebuilt have been removed.
void GameRuntime::update_level(const Level& before, u64 rebuilt) noexcept {
    const Level& level = blueprint_.levels[header_->level];
    world_.set_bounds(AABB{level.bounds.min - Vec2{kWorldMargin, kWorldMargin}, level.bounds.max + Vec2{kWorldMargin, kWorldMargin}});
    std::vector<u32> old_of;
    match_placements(before.entities, level.entities, old_of);
    std::vector<u32> new_of(before.entities.size(), kNone);
    for (u32 n = 0; n < old_of.size(); ++n) {
        if (old_of[n] != kNone) {
            new_of[old_of[n]] = n;
        }
    }
    // A player whose start was moved is still the same player.
    for (u32 k = 0; k < new_of.size(); ++k) {
        for (u32 n = 0; new_of[k] == kNone && has_bit(blueprint_.player_mask, before.entities[k].prefab) && n < old_of.size(); ++n) {
            if (old_of[n] == kNone && level.entities[n].prefab == before.entities[k].prefab) {
                old_of[n] = k;
                new_of[k] = n;
            }
        }
    }

    for (u32 i = world_.entity_count(); i-- > 0u;) {
        Actor& actor = actor_ref(i);
        if (actor.placement == kNone) {
            continue;
        }
        const u32 old = actor.placement;
        actor.placement = new_of[old];
        if (actor.placement == kNone) {
            if (has_bit(blueprint_.player_mask, actor.prefab)) {
                continue;  // It has become something else and has no place of its own
            }
            (void)world_.destroy_entity(world_.entity_at(i));
        }
    }
    const auto place = [&](u32 n) noexcept {
        const Placement& e = level.entities[n];
        if (const EntityId id = spawn(e.prefab, e.position, e.half, Vec2{}); id.is_valid()) {
            actors_[id.index()].flags |= ACTOR_PLACED;
            actors_[id.index()].placement = n;
        }
    };
    for (u32 n = 0; n < level.entities.size(); ++n) {  // Solids first: others may have to grow between them
        if (has_bit(rebuilt, level.entities[n].prefab)) {
            place(n);
        }
    }
    // Body, tag, material and size. What the level gives a size keeps it for now.
    for (u32 i = 0; i < world_.entity_count(); ++i) {
        apply_prefab(i, actor_at(i).prefab, (actor_at(i).flags & ACTOR_PLACED) != 0u);
    }
    for (u32 i = 0; i < world_.entity_count(); ++i) {
        const Actor& actor = actor_at(i);
        if (actor.placement == kNone || has_bit(rebuilt, actor.prefab) || (actor.flags & ACTOR_PLACED) == 0u) {
            continue;
        }
        const Placement& now = level.entities[actor.placement];
        const Placement& was = before.entities[old_of[actor.placement]];
        if (now.prefab == actor.prefab && (now.half != was.half || now.position != was.position)) {
            Actor& changed = actor_ref(i);
            if (changed.start == was.position) {
                changed.start = now.position;
                changed.start_half = now.half;
            }
            if (now.half != was.half && prefab_at(i).body == Body::Kinematic) {
                resize(i, now.half);
            } else {
                world_.colliders().half_w[i] = now.half.x;
                world_.colliders().half_h[i] = now.half.y;
            }
        }
    }
    for (u32 n = 0; n < level.entities.size(); ++n) {
        if (old_of[n] == kNone && !has_bit(rebuilt, level.entities[n].prefab)) {
            place(n);
        }
    }
}

// Can the level go on as it is with another blueprint?
bool GameRuntime::can_stay(const Blueprint& next) const noexcept {
    const u32 level = header_->level;
    if (level >= next.levels.size() || capacity_for(next) > capacity_ || next.side_view != blueprint_.side_view) {
        return false;
    }
    const std::vector<Placement>& now = blueprint_.levels[level].entities;
    const std::vector<Placement>& then = next.levels[level].entities;
    // Another level in its place? Most things should still be where they were.
    std::vector<Placement> renamed;
    for (const Placement& e : now) {
        const u32 target = next.find_prefab(blueprint_.prefabs[e.prefab].name);
        if (!blueprint_.prefabs[e.prefab].mergeable && target != kNone && !next.prefabs[target].mergeable) {
            renamed.push_back(Placement{target, e.position, e.half});
        }
    }
    std::vector<u32> old_of;
    match_placements(renamed, then, old_of);
    const auto matched = static_cast<usize>(std::count_if(old_of.begin(), old_of.end(), [](u32 k) { return k != kNone; }));
    if (matched * 2u < renamed.size()) {
        return false;
    }

    for (u32 i = 0; i < world_.entity_count(); ++i) {
        const Prefab& mine = prefab_at(i);
        const u32 target = next.find_prefab(mine.name);
        const bool is_player = has_bit(blueprint_.player_mask, actor_at(i).prefab);
        if (is_player && (target == kNone || !has_bit(next.player_mask, target))) {
            return false;  // It has become something the new blueprint does not know
        }
        if (target == kNone) {
            continue;
        }
        // Solids that move about must not appear or grow: they could enclose what is next to them.
        const Prefab& other = next.prefabs[target];
        const bool solid = other.body == Body::Static || other.body == Body::Dynamic;
        const bool fixed = other.body == Body::Static && other.behaviors.empty() && actor_at(i).placement != kNone &&
                           (actor_at(i).flags & ACTOR_PLACED) != 0u;
        if (solid && !fixed) {
            const bool was_solid = mine.body == Body::Static || mine.body == Body::Dynamic;
            if (!was_solid || mine.half != other.half) {
                return false;
            }
        }
        // Neither must fixed ones appear where somebody is.
        if (other.body != Body::Kinematic && other.body != Body::Dynamic) {
            continue;
        }
        const AABB area{box(i).min + Vec2{0.05f, 0.05f}, box(i).max - Vec2{0.05f, 0.05f}};
        for (const Placement& e : then) {
            const Prefab& p = next.prefabs[e.prefab];
            if (p.body == Body::Static && p.behaviors.empty() && !p.one_way &&
                AABB::from_center_half_extents(e.position, e.half).overlaps(area)) {
                return false;
            }
        }
    }
    return true;
}

bool GameRuntime::hot_reload(const Blueprint& next) {
    if (!is_initialized()) {
        return init(next);
    }
    if (next.levels.empty() || next.prefabs.empty()) {
        return false;
    }
    const u32 level = std::min(header_->level, static_cast<u32>(next.levels.size()) - 1u);
    const bool in_place = can_stay(next);
    const bool was_over = status() != Status::Playing;
    const bool was_lost = status() == Status::Lost;

    // Variables live on under their names; new ones start with their initial value.
    i32 vars[kMaxVars]{};
    i32 start_vars[kMaxVars]{};
    for (u32 v = 0; v < next.var_names.size(); ++v) {
        vars[v] = start_vars[v] = next.var_values[v];
        for (u32 old = 0; old < blueprint_.var_names.size(); ++old) {
            if (blueprint_.var_names[old] == next.var_names[v]) {
                vars[v] = header_->vars[old];
                start_vars[v] = has_bit(next.saved_vars, v) ? header_->vars[old] : header_->level_start_vars[old];
            }
        }
    }

    // A message that stays until the next one also stays during a change of the game.
    const bool stays = in_place && header_->message_ticks > kUntilNext / 2u && header_->message < blueprint_.texts.size();
    const std::string message = stays ? blueprint_.texts[header_->message] : std::string();
    if (in_place) {
        reload_in_place(next);
    } else {
        const u32 player = player_dense();
        const bool had_player = player != kNone && !was_over;
        const Vec2 position = had_player ? Vec2{world_.transforms().pos_x[player], world_.transforms().pos_y[player]}
                                         : Vec2{};
        const Vec2 old_half = had_player ? Vec2{world_.colliders().half_w[player], world_.colliders().half_h[player]} : Vec2{};
        const GameHeader old = *header_;
        GameRuntime fresh;
        if (!fresh.init(next, capacity_)) {
            return false;
        }
        GameHeader& h = *fresh.header_;
        h.lives = std::max(old.lives, 1);
        h.lives_lost = old.lives_lost;
        h.tick = old.tick;
        h.rng = old.rng;
        h.attempt = old.attempt;
        h.buttons = old.buttons;  // A key that is still held was not pressed again
        std::copy(std::begin(start_vars), std::end(start_vars), h.vars);
        fresh.begin_level(level);

        // Leave the player where it was if there is still room for it.
        const u32 dense = fresh.player_dense();
        if (had_player && dense != kNone) {
            const auto& col = fresh.world_.colliders();
            const Vec2 half{col.half_w[dense], col.half_h[dense]};
            const AABB bounds = next.levels[level].bounds;
            // The feet stay where they are if possible.
            Vec2 at{position.x, position.y + (next.side_view ? half.y - old_half.y : 0.0f)};
            const Controller& control = fresh.prefab_at(dense).controller;
            if (control.type == ControllerType::Grid) {
                at = on_grid(at, fresh.actor_at(dense).start, control.cell);
            }
            bool fits = false;
            {
                const memory::ScopedFrameMark mark(fresh.scratch_);
                Scratch s{};
                if (fresh.prepare_scratch(s)) {
                    fresh.collect_solids(s);
                    fits = fresh.is_free(s, AABB::from_center_half_extents(at, half - Vec2{0.01f, 0.01f}), dense);
                }
            }
            if ((fits || (control.type != ControllerType::Grid && fresh.find_room(dense, position, old_half, half, at))) && bounds.contains(at - half) &&
                bounds.contains(at + half)) {
                fresh.world_.transforms().pos_x[dense] = at.x;
                fresh.world_.transforms().pos_y[dense] = at.y;
                fresh.actor_ref(dense).previous = at;
                fresh.actor_ref(dense).goal = at;
            }
        }
        std::copy(std::begin(start_vars), std::end(start_vars), vars);  // What was used up is there again
        *this = std::move(fresh);
    }
    std::copy(std::begin(vars), std::end(vars), header_->vars);
    std::copy(std::begin(start_vars), std::end(start_vars), header_->level_start_vars);
    header_->message = kNone;
    header_->message_ticks = 0u;
    for (u32 t = 0; stays && header_->message == kNone && t < blueprint_.texts.size(); ++t) {
        if (blueprint_.texts[t] == message) {
            header_->message = t;
            header_->message_ticks = kUntilNext;
        }
    }
    header_->status = static_cast<u32>(Status::Playing);
    header_->lives = was_lost ? blueprint_.lives : std::max(header_->lives, 1);
    if (was_over) {
        // The end came from where things are now; going on from there would only repeat it.
        std::copy(std::begin(start_vars), std::end(start_vars), header_->vars);
        begin_level(header_->level);
    }
    return true;
}

}  // namespace geai::game
