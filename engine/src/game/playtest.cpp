#include "geai/playtest.hpp"

#include "geai/observer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <set>
#include <unordered_set>
#include <utility>

namespace geai::game {

namespace {

bool has_bit(u64 mask, u32 index) noexcept {
    return ((mask >> index) & 1ULL) != 0ULL;
}

i32 floor_to_i32_saturated(f32 v) noexcept {
    if (!std::isfinite(v)) {
        return v > 0.0f ? (std::numeric_limits<i32>::max)() : (std::numeric_limits<i32>::min)();
    }
    const f64 floored = std::floor(static_cast<f64>(v));
    if (floored <= static_cast<f64>((std::numeric_limits<i32>::min)())) {
        return (std::numeric_limits<i32>::min)();
    }
    if (floored >= static_cast<f64>((std::numeric_limits<i32>::max)())) {
        return (std::numeric_limits<i32>::max)();
    }
    return static_cast<i32>(floored);
}

i32 ceil_to_i32_saturated(f32 v) noexcept {
    if (!std::isfinite(v)) {
        return v > 0.0f ? (std::numeric_limits<i32>::max)() : (std::numeric_limits<i32>::min)();
    }
    const f64 ceiled = std::ceil(static_cast<f64>(v));
    if (ceiled <= static_cast<f64>((std::numeric_limits<i32>::min)())) {
        return (std::numeric_limits<i32>::min)();
    }
    if (ceiled >= static_cast<f64>((std::numeric_limits<i32>::max)())) {
        return (std::numeric_limits<i32>::max)();
    }
    return static_cast<i32>(ceiled);
}

std::string format_number(f32 v) {
    std::string out;
    json::append_number(out, std::round(static_cast<f64>(v) * 10.0) / 10.0);
    return out;
}

std::string format_point(Vec2 p) {
    return "(" + format_number(p.x) + ", " + format_number(p.y) + ")";
}

bool compare(i32 a, CompareOp op, i32 b) noexcept {
    switch (op) {
        case CompareOp::Eq: return a == b;
        case CompareOp::Ne: return a != b;
        case CompareOp::Lt: return a < b;
        case CompareOp::Le: return a <= b;
        case CompareOp::Gt: return a > b;
        case CompareOp::Ge:
        default: return a >= b;
    }
}

// Does an action change the course of the game? The others are only seen, heard or felt for a moment.
bool matters(const Action& a) noexcept {
    switch (a.type) {
        case ActionType::Message:
        case ActionType::Sound:
        case ActionType::Music:
        case ActionType::Particles:
        case ActionType::Shake:
        case ActionType::Flash:
        case ActionType::Popup:
        case ActionType::Wait: return false;
        default: return true;
    }
}

bool ends_level(const Action& a) noexcept {
    return a.type == ActionType::Win || a.type == ActionType::NextLevel || a.type == ActionType::GotoLevel;
}

// Calls fn for the actions of a rule, those after "else" included.
template <typename Fn>
void for_each_action(const Rule& rule, Fn&& fn) {
    for (const std::vector<Action>* list : {&rule.actions, &rule.otherwise}) {
        for (const Action& a : *list) {
            fn(a);
        }
    }
}

// What the bots know about the game, derived from its rules.
u32 bit_of(u32 var) noexcept {
    return var < kMaxVars ? 1u << var : 0u;  // The built-in ones are left out
}

struct Knowledge {
    u64 good = 0u;       // Things worth touching
    u64 bad = 0u;        // Things that hurt the player
    u64 finish = 0u;     // Things whose touch ends the level
    u64 clickable = 0u;
    u64 balls = 0u;      // Prefabs with the behavior "bounce"
    u64 spawned = 0u;    // Prefabs that appear during play: their number says nothing about progress
    u64 refilled = 0u;   // Spawned, but only at fixed places by the course of the game (gates of a race)
    u64 ladders = 0u;
    u64 enders = 0u;     // Rules, as bits, that end the level after a "wait"
    u64 enders_high = 0u;
    u16 rule_buttons = 0u;
    bool click_anywhere = false;
    bool time_matters = false;
    bool armed = false;
    u64 ornament = 0u;   // Things whose touch is only seen or heard
    u32 read_vars = 0u;  // Variables that a rule looks at. Others, like a count of moves, change nothing

    explicit Knowledge(const Blueprint& bp) {
        const u64 players = bp.player_mask;
        u64 by_chance = 0u;
        for (u32 i = 0; i < bp.prefabs.size(); ++i) {
            const Prefab& p = bp.prefabs[i];
            armed = armed || p.weapon.projectile != kNone;
            ladders |= p.zone.type == ZoneType::Ladder ? 1ULL << i : 0ULL;
            read_vars |= bit_of(p.weapon.ammo);
            if (p.weapon.projectile != kNone) {
                spawned |= 1ULL << p.weapon.projectile;
            }
            for (const Behavior& b : p.behaviors) {
                balls |= b.type == BehaviorType::Bounce ? 1ULL << i : 0ULL;
                if (b.type == BehaviorType::Shoot && b.projectile != kNone) {
                    spawned |= 1ULL << b.projectile;
                }
            }
        }
        for (const Rule& rule : bp.rules) {
            bool ends = false;
            for_each_action(rule, [&](const Action& a) {
                ends = ends || ends_level(a);
                read_vars |= bit_of(a.operand.var);
                if (a.type == ActionType::Spawn) {
                    spawned |= 1ULL << a.prefab;
                    const bool fixed = a.place == Action::Place::Point && rule.event != EventType::Timer;
                    (fixed ? refilled : by_chance) |= 1ULL << a.prefab;
                }
            });
            const usize index = static_cast<usize>(&rule - bp.rules.data());
            (index < 64u ? enders : enders_high) |= ends ? 1ULL << (index % 64u) : 0ULL;
            for (const Condition& c : rule.conditions) {
                rule_buttons = static_cast<u16>(rule_buttons | c.button);
                read_vars |= (c.type == ConditionType::Var ? bit_of(c.var) : 0u) | bit_of(c.value.var);
                time_matters = time_matters || (c.type == ConditionType::Var && (c.var == VAR_TIME || c.var == VAR_TIME_LEFT));
            }
            time_matters = time_matters || (rule.event == EventType::Timer && ends);
            rule_buttons = static_cast<u16>(rule_buttons | (rule.event == EventType::Key ? rule.button : 0u));
            if (rule.event == EventType::Click) {
                clickable |= rule.a;
                click_anywhere = click_anywhere || rule.a == 0u;
            }
            if (rule.event != EventType::Touch) {
                continue;
            }
            const bool a_is_player = (rule.a & players) != 0u;
            const bool b_is_player = (rule.b & players) != 0u;
            if (!a_is_player && !b_is_player) {
                continue;
            }
            const u64 other = (a_is_player ? rule.b : rule.a) & ~players;
            const Action::Target self = a_is_player ? Action::Target::A : Action::Target::B;
            bool hurts = false;
            for_each_action(rule, [&](const Action& a) {
                const bool on_player = a.target == self ||
                                       (a.target == Action::Target::Selector && (a.selector & players) != 0u);
                hurts = hurts || a.type == ActionType::LoseLife || a.type == ActionType::Lose ||
                        ((a.type == ActionType::Damage || a.type == ActionType::Destroy) && on_player);
            });
            bool useful = false;
            for_each_action(rule, [&](const Action& a) { useful = useful || matters(a); });
            (hurts ? bad : (useful ? good : ornament)) |= other;
            finish |= ends ? other : 0u;
        }
        good |= ornament & ~bad & ((good & ~bad) == 0u ? ~0ULL : 0ULL);  // Better than nothing
        refilled &= ~(by_chance | balls);
    }

    // The good things whose touch has an effect now: the finish of a race counts only after all gates.
    u64 worth_touching(const GameRuntime& game) const {
        const Blueprint& bp = game.blueprint();
        u64 now = 0u;
        for (const Rule& rule : bp.rules) {
            if (rule.event != EventType::Touch || ((rule.a | rule.b) & bp.player_mask) == 0u) {
                continue;
            }
            bool possible = true;
            for (const Condition& c : rule.conditions) {
                if (c.value.random || (c.type != ConditionType::Var && c.type != ConditionType::Count)) {
                    continue;
                }
                const i32 value = c.value.var != kNone ? game.variable(c.value.var) : c.value.value;
                const i32 is = c.type == ConditionType::Var ? game.variable(c.var) : static_cast<i32>(game.count(c.selector));
                possible = possible && compare(is, c.op, value);
            }
            if (possible || !rule.otherwise.empty()) {
                now |= rule.a | rule.b;
            }
        }
        return good & now;
    }
};

// The way through a maze in top view: distances from a target, going around walls and dangers.
class Navigator {
public:
    void build(const GameRuntime& game, const Knowledge& know, u32 player, Vec2 target, f32 cell) {
        const auto& tr = game.world().transforms();
        const auto& col = game.world().colliders();
        const Vec2 at{tr.pos_x[player], tr.pos_y[player]};
        const Vec2 half{col.half_w[player] - 0.05f, col.half_h[player] - 0.05f};
        const AABB bounds = game.blueprint().levels[game.level()].bounds;
        cell_ = cell;
        const bool on_grid = game.prefab_at(player).controller.type == ControllerType::Grid;
        const auto first = [&](f32 lo, f32 p) { return on_grid ? p - std::floor((p - lo) / cell) * cell : lo; };
        origin_ = {first(bounds.min.x, at.x), first(bounds.min.y, at.y)};
        width_ = std::clamp(floor_to_i32_saturated((bounds.max.x - origin_.x) / cell) + 1, 1, 400);
        height_ = std::clamp(floor_to_i32_saturated((bounds.max.y - origin_.y) / cell) + 1, 1, 400);
        steps_.assign(static_cast<usize>(width_) * static_cast<usize>(height_), kFar);
        const u32 total = game.world().entity_count();
        for (u32 i = 0; i < total; ++i) {
            const Prefab& p = game.prefab_at(i);
            const bool danger = has_bit(know.bad, game.actor_at(i).prefab);
            if (i == player || (p.body != Body::Static && !danger)) {
                continue;
            }
            const Vec2 reach{col.half_w[i] + half.x, col.half_h[i] + half.y};
            const auto index = [&](f32 v, f32 origin) { return std::clamp((v - origin) / cell, -2.0f, 500.0f); };
            const i32 x1 = std::min(floor_to_i32_saturated(index(tr.pos_x[i] + reach.x, origin_.x)), width_ - 1);
            const i32 y1 = std::min(floor_to_i32_saturated(index(tr.pos_y[i] + reach.y, origin_.y)), height_ - 1);
            for (i32 y = std::max(ceil_to_i32_saturated(index(tr.pos_y[i] - reach.y, origin_.y)), 0); y <= y1; ++y) {
                for (i32 x = std::max(ceil_to_i32_saturated(index(tr.pos_x[i] - reach.x, origin_.x)), 0); x <= x1; ++x) {
                    steps_[index_of(x, y)] = kWall;
                }
            }
        }
        const i32 tx = nearest(target.x, origin_.x, width_);
        const i32 ty = nearest(target.y, origin_.y, height_);
        queue_.clear();
        queue_.push_back(index_of(tx, ty));
        steps_[queue_[0]] = 0u;
        for (usize head = 0; head < queue_.size(); ++head) {
            const u32 c = queue_[head];
            const i32 x = static_cast<i32>(c) % width_;
            const i32 y = static_cast<i32>(c) / width_;
            for (const auto& [dx, dy] : kAround) {
                if (step(x + dx, y + dy) == kFar) {
                    steps_[index_of(x + dx, y + dy)] = steps_[c] + 1u;
                    queue_.push_back(index_of(x + dx, y + dy));
                }
            }
        }
    }

    // Where to go next from a point; false if there is no way.
    bool next(Vec2 at, Vec2& out) const {
        const i32 x = nearest(at.x, origin_.x, width_);
        const i32 y = nearest(at.y, origin_.y, height_);
        u32 best = step(x, y);
        best = best == kWall ? kFar : best;
        const u32 here = best;
        out = origin_ + Vec2{static_cast<f32>(x), static_cast<f32>(y)} * cell_;
        for (const auto& [dx, dy] : kAround) {
            if (step(x + dx, y + dy) < best) {
                best = step(x + dx, y + dy);
                out = origin_ + Vec2{static_cast<f32>(x + dx), static_cast<f32>(y + dy)} * cell_;
            }
        }
        return best < here || here == 0u;
    }

private:
    static constexpr u32 kFar = 0xFFFFFFFEu;
    static constexpr u32 kWall = 0xFFFFFFFFu;
    static constexpr std::pair<i32, i32> kAround[] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

    i32 nearest(f32 v, f32 origin, i32 count) const {
        return std::clamp(floor_to_i32_saturated(std::clamp((v - origin) / cell_ + 0.5f, 0.0f, 1000.0f)), 0, count - 1);
    }
    u32 index_of(i32 x, i32 y) const { return static_cast<u32>(y * width_ + x); }
    u32 step(i32 x, i32 y) const {
        return x < 0 || y < 0 || x >= width_ || y >= height_ ? kWall : steps_[index_of(x, y)];
    }

    std::vector<u32> steps_;
    std::vector<u32> queue_;
    Vec2 origin_{};
    f32 cell_ = 0.5f;
    i32 width_ = 0;
    i32 height_ = 0;
};

// Controls one player.
class Driver {
public:
    Driver(const Knowledge& knowledge, PCG32& rng, Navigator& way, Vec2& mouse)
        : know_(knowledge), rng_(rng), way_(way), mouse_(mouse) {
        const u32 dice = rng_.bounded_u32(100u);
        if (know_.balls != 0u && dice < 75u) {
            style_ = Style::Track;
        } else if (know_.armed && dice < 45u) {
            style_ = Style::Hunt;
        } else if (dice < 65u) {
            style_ = Style::Seek;
        } else {
            style_ = Style::Wander;
        }
        offset_ = rng_.range_f32(-0.85f, 0.85f);
        nearest_first_ = rng_.bounded_u32(100u) < 60u;
        fires_ = know_.armed && rng_.bounded_u32(100u) < 85u;
        jumpiness_ = rng_.range_f32(0.005f, 0.06f);
        plans_ = rng_.bounded_u32(100u) < 75u;
        climbs_ = know_.ladders != 0u && rng_.bounded_u32(100u) < 50u;
    }

    u32 next(const GameRuntime& game, u32 player) {
        const Controller& c = game.prefab_at(player).controller;
        const Vec2 at = position(game, player);
        u32 buttons = 0u;
        switch (style_) {
            case Style::Track: buttons = track(game, player, at); break;
            case Style::Hunt: buttons = hunt(game, player, at); break;
            case Style::Seek: buttons = seek(game, player, at); break;
            case Style::Wander:
            default: buttons = wander(c); break;
        }
        if (c.type == ControllerType::Platformer) {
            buttons = jump(game, player, at, buttons);
        }
        if (c.dash_speed > 0.0f && rng_.bounded_u32(40u) == 0u) {
            buttons |= c.dash_button;
        }
        if (c.follow_mouse && game.prefab_at(player).weapon.aim != Aim::Mouse) {
            const Vec2 step{static_cast<f32>((buttons & BUTTON_RIGHT) != 0u) - static_cast<f32>((buttons & BUTTON_LEFT) != 0u),
                            static_cast<f32>((buttons & BUTTON_UP) != 0u) - static_cast<f32>((buttons & BUTTON_DOWN) != 0u)};
            mouse_ = at + step * 2.0f;
        }
        if (fires_) {
            buttons |= BUTTON_FIRE;
        }
        return buttons;
    }

private:
    enum class Style : u8 { Wander, Seek, Track, Hunt };

    static Vec2 position(const GameRuntime& game, u32 dense) noexcept {
        return {game.world().transforms().pos_x[dense], game.world().transforms().pos_y[dense]};
    }

    u32 find(const GameRuntime& game, u64 mask, Vec2 from, bool nearest) {
        const u32 total = game.world().entity_count();
        u32 best = kNone;
        f32 best_distance = 0.0f;
        u32 seen = 0u;
        for (u32 i = 0; i < total; ++i) {
            if (!has_bit(mask, game.actor_at(i).prefab)) {
                continue;
            }
            ++seen;
            const f32 d = (position(game, i) - from).length_sq();
            if (nearest ? (best == kNone || d < best_distance) : rng_.bounded_u32(seen) == 0u) {
                best = i;
                best_distance = d;
            }
        }
        return best;
    }

    static u32 towards(Vec2 delta, f32 slack) noexcept {
        u32 b = 0u;
        b |= delta.x > slack ? BUTTON_RIGHT : (delta.x < -slack ? BUTTON_LEFT : 0u);
        b |= delta.y > slack ? BUTTON_UP : (delta.y < -slack ? BUTTON_DOWN : 0u);
        return b;
    }

    u32 wander(const Controller& c) {
        if (hold_ == 0u) {
            hold_ = 4u + rng_.bounded_u32(40u);
            const u32 dice = rng_.bounded_u32(10u);
            wander_ = dice < 4u ? BUTTON_RIGHT : (dice < 7u ? BUTTON_LEFT : 0u);
            if (c.type == ControllerType::Grid) {
                hold_ = c.step_ticks * (1u + rng_.bounded_u32(4u));
                wander_ = 1u << rng_.bounded_u32(4u);
            } else if (c.type == ControllerType::Vehicle) {
                wander_ = (dice < 3u ? BUTTON_LEFT : (dice < 6u ? BUTTON_RIGHT : 0u)) |
                          (rng_.bounded_u32(5u) == 0u ? BUTTON_DOWN : BUTTON_UP);
            } else if (c.type == ControllerType::TopDown) {
                const u32 vertical = rng_.bounded_u32(3u);
                wander_ |= vertical == 0u ? BUTTON_UP : (vertical == 1u ? BUTTON_DOWN : 0u);
            } else if (rng_.bounded_u32(12u) == 0u) {
                wander_ |= BUTTON_DOWN;
            }
        }
        --hold_;
        return wander_;
    }

    u32 seek(const GameRuntime& game, u32 player, Vec2 at) {
        const Controller& c = game.prefab_at(player).controller;
        if (detour_ > 0u) {
            --detour_;
            return wander(c);
        }
        u32 target = 0u;
        if (!game.world().try_get_dense_index(target_, target) || retarget_ == 0u) {
            if (climbs_ && rng_.bounded_u32(2u) == 0u) {
                target = find(game, know_.ladders, at, nearest_first_);
            } else {
                target = find(game, know_.worth_touching(game), at, nearest_first_);
                target = target == kNone ? find(game, know_.good, at, nearest_first_) : target;
            }
            target_ = target == kNone ? EntityId::invalid() : game.world().entity_at(target);
            retarget_ = 90u;
            if (target != kNone && plans_ && !game.blueprint().side_view && c.axis == Axis::Both) {
                const bool on_grid = c.type == ControllerType::Grid;
                way_.build(game, know_, player, position(game, target), on_grid ? c.cell : 0.5f);
                planned_ = true;
            }
        }
        --retarget_;
        if (target == kNone) {
            return wander(c);
        }
        const bool waits = c.type == ControllerType::Grid && still_ > 3u * c.step_ticks;
        still_ = at == last_ ? still_ + 1u : 0u;
        last_ = at;
        if (((game.actor_at(player).flags & (ACTOR_HIT_X | (c.type == ControllerType::Platformer ? 0u : ACTOR_HIT_Y))) != 0u || waits) &&
            rng_.bounded_u32(12u) == 0u) {
            detour_ = 10u + rng_.bounded_u32(50u);  // Something is in the way
            hold_ = 0u;
            still_ = 0u;
        }
        mouse_ = position(game, target);
        return steer(game, player, at, mouse_);
    }

    // The keys that lead to a point.
    u32 steer(const GameRuntime& game, u32 player, Vec2 at, Vec2 to) {
        const Controller& c = game.prefab_at(player).controller;
        Vec2 via{};
        if (planned_ && (to - at).length() > 0.6f && way_.next(at, via)) {
            if (c.type == ControllerType::Vehicle) {  // Looks further ahead
                Vec2 more{};
                for (u32 k = 0; k < 3u && way_.next(via, more); ++k) {
                    via = more;
                }
            }
            to = via;
        }
        const Vec2 delta = to - at;
        if (c.type == ControllerType::Vehicle) {
            const Vec2 f = game.actor_at(player).facing;
            const f32 side = f.x * delta.y - f.y * delta.x;
            const f32 ahead = f.x * delta.x + f.y * delta.y;
            const f32 slack = 0.12f * delta.length();
            const u32 turn = side > slack ? BUTTON_LEFT : (side < -slack ? BUTTON_RIGHT : (ahead < 0.0f ? BUTTON_LEFT : 0u));
            const auto& vel = game.world().velocities();
            const bool fast = std::fabs(vel.vel_x[player]) + std::fabs(vel.vel_y[player]) > 0.35f * c.speed;
            return turn | (ahead > 0.0f || !fast ? BUTTON_UP : 0u);
        }
        if (c.type == ControllerType::Grid) {
            const u32 x = towards({delta.x, 0.0f}, 0.4f * c.cell);
            const u32 y = towards({0.0f, delta.y}, 0.4f * c.cell);
            return x == 0u || (y != 0u && std::fabs(delta.y) > std::fabs(delta.x)) ? y : x;
        }
        const u32 b = towards(delta, planned_ ? 0.07f : 0.15f);
        return c.type == ControllerType::Platformer ? (b & ~static_cast<u32>(BUTTON_UP | BUTTON_DOWN)) : b;
    }

    // Keeps the paddle under the ball, off center so that the angle varies.
    u32 track(const GameRuntime& game, u32 player, Vec2 at) {
        const u32 ball = find(game, know_.balls, at, true);
        if (ball == kNone) {
            return wander(game.prefab_at(player).controller);
        }
        const auto& col = game.world().colliders();
        const Vec2 aim = position(game, ball) - Vec2{col.half_w[player], col.half_h[player]} * offset_;
        if (rng_.bounded_u32(90u) == 0u) {
            offset_ = rng_.range_f32(-0.85f, 0.85f);
        }
        const Axis axis = game.prefab_at(player).controller.axis;
        Vec2 delta = aim - at;
        if (axis == Axis::Both) {
            delta.y = 0.0f;
        }
        return towards(delta, 0.15f);
    }

    // Lines up with enemies and shoots.
    u32 hunt(const GameRuntime& game, u32 player, Vec2 at) {
        u64 prey = 0u;
        for (u32 i = 0; i < game.blueprint().prefabs.size(); ++i) {
            prey |= game.blueprint().prefabs[i].tag == ecs::TAG_ENEMY ? 1ULL << i : 0ULL;
        }
        const u32 target = find(game, prey != 0u ? prey : know_.good, at, true);
        if (target == kNone) {
            return seek(game, player, at);
        }
        const Prefab& me = game.prefab_at(player);
        mouse_ = position(game, target);
        Vec2 delta = mouse_ - at;
        if (me.weapon.aim == Aim::Up || me.weapon.aim == Aim::Down) {
            delta.y = 0.0f;
        } else if (me.weapon.aim == Aim::Left || me.weapon.aim == Aim::Right) {
            delta.x = 0.0f;
        } else if (me.weapon.aim == Aim::Mouse) {
            return wander(me.controller);
        } else if (me.controller.type == ControllerType::Vehicle || me.controller.type == ControllerType::Grid) {
            return steer(game, player, at, mouse_);
        } else if (std::fabs(delta.x) > 0.4f && std::fabs(delta.y) > 0.4f && me.controller.type == ControllerType::TopDown) {
            (std::fabs(delta.x) < std::fabs(delta.y) ? delta.y : delta.x) = 0.0f;
        }
        return towards(delta, 0.15f);
    }

    u32 jump(const GameRuntime& game, u32 player, Vec2 at, u32 buttons) {
        if (jump_hold_ > 0u) {
            --jump_hold_;
            if (shaft_ > 0u) {
                --shaft_;
                buttons = (buttons & ~static_cast<u32>(BUTTON_LEFT | BUTTON_RIGHT)) | (shaft_left_ ? BUTTON_LEFT : BUTTON_RIGHT);
            }
            return buttons | BUTTON_JUMP;
        }
        const Actor& actor = game.actor_at(player);
        const Controller& c = game.prefab_at(player).controller;
        const bool grounded = (actor.flags & ACTOR_GROUNDED) != 0u;
        if (climb_ > 0u || (know_.ladders != 0u && rng_.bounded_u32(12u) == 0u)) {
            if (!on_ladder(game, player, at)) {
                climb_ = 0u;
            } else if (climb_ == 0u) {
                climb_ = 30u + rng_.bounded_u32(150u);
                climb_down_ = rng_.bounded_u32(4u) == 0u;
            } else {
                --climb_;
                return climb_down_ ? BUTTON_DOWN : BUTTON_UP;
            }
        }
        if ((actor.flags & ACTOR_SWIMMING) != 0u) {
            if (swim_ == 0u) {
                swim_ = 10u + rng_.bounded_u32(30u);
                swim_up_ = rng_.bounded_u32(100u) < 65u;
            }
            --swim_;
            return swim_up_ ? buttons | BUTTON_JUMP : buttons;
        }
        if (c.wall_jump && !grounded) {
            const bool on_wall = (actor.flags & ACTOR_HIT_X) != 0u && game.world().velocities().vel_y[player] <= 0.0f;
            if (on_wall && rng_.bounded_u32(3u) == 0u) {
                jump_hold_ = 12u + rng_.bounded_u32(16u);
                shaft_ = 50u;
                shaft_left_ = (buttons & BUTTON_RIGHT) != 0u;
                return buttons;
            }
            if (shaft_ > 0u) {
                --shaft_;
                buttons = (buttons & ~static_cast<u32>(BUTTON_LEFT | BUTTON_RIGHT)) | (shaft_left_ ? BUTTON_LEFT : BUTTON_RIGHT);
            }
        }
        bool wants = rng_.next_f32() < jumpiness_;
        if (grounded && !wants) {
            wants = (actor.flags & ACTOR_HIT_X) != 0u && rng_.bounded_u32(6u) == 0u;
            const u32 danger = find(game, know_.bad, at, true);
            if (!wants && danger != kNone) {
                const Vec2 d = position(game, danger) - at;
                wants = std::fabs(d.x) < 2.6f && std::fabs(d.y) < 1.8f && rng_.bounded_u32(5u) == 0u;
            }
            if (!wants && (buttons & (BUTTON_LEFT | BUTTON_RIGHT)) != 0u) {
                wants = at_ledge(game, player, (buttons & BUTTON_RIGHT) != 0u) && rng_.bounded_u32(3u) == 0u;
            }
        }
        if (wants) {
            jump_hold_ = 3u + rng_.bounded_u32(26u);
        }
        return buttons;  // Released for one tick before, so that the press is an edge
    }

    bool on_ladder(const GameRuntime& game, u32 player, Vec2 at) const noexcept {
        const auto& tr = game.world().transforms();
        const auto& col = game.world().colliders();
        const u32 total = game.world().entity_count();
        for (u32 i = 0; i < total; ++i) {
            if (has_bit(know_.ladders, game.actor_at(i).prefab) && std::fabs(tr.pos_x[i] - at.x) < col.half_w[i] &&
                std::fabs(tr.pos_y[i] - at.y) < col.half_h[i] + col.half_h[player] + 0.1f) {
                return true;
            }
        }
        return false;
    }

    static bool at_ledge(const GameRuntime& game, u32 player, bool to_right) noexcept {
        const auto& tr = game.world().transforms();
        const auto& col = game.world().colliders();
        const f32 x = tr.pos_x[player] + (to_right ? 1.0f : -1.0f) * (col.half_w[player] + 0.3f);
        const f32 y = tr.pos_y[player] - col.half_h[player] - 0.3f;
        const u32 total = game.world().entity_count();
        for (u32 i = 0; i < total; ++i) {
            if (game.prefab_at(i).body == Body::Static && std::fabs(tr.pos_x[i] - x) <= col.half_w[i] &&
                std::fabs(tr.pos_y[i] - y) <= col.half_h[i]) {
                return false;
            }
        }
        return true;
    }

    const Knowledge& know_;
    PCG32& rng_;
    Navigator& way_;
    Vec2& mouse_;
    Style style_ = Style::Wander;
    bool nearest_first_ = true;
    bool fires_ = false;
    f32 offset_ = 0.0f;
    f32 jumpiness_ = 0.02f;
    u32 hold_ = 0u;
    u32 wander_ = 0u;
    u32 detour_ = 0u;
    u32 retarget_ = 0u;
    u32 jump_hold_ = 0u;
    u32 still_ = 0u;
    u32 climb_ = 0u;
    u32 swim_ = 0u;
    u32 shaft_ = 0u;             // Ticks left of a jump from wall to wall
    bool plans_ = false;
    bool planned_ = false;
    bool climbs_ = false;
    bool climb_down_ = false;
    bool swim_up_ = false;
    bool shaft_left_ = false;
    EntityId target_ = EntityId::invalid();
    Vec2 last_{};
};

// Produces input. A new bot with a random temperament is created for every attempt.
class Bot {
public:
    Bot(const Knowledge& knowledge, PCG32& rng, Navigator (&ways)[2])
        : know_(knowledge), rng_(rng), one_(knowledge, rng, ways[0], mouse_), two_(knowledge, rng, ways[1], mouse_) {}
    Bot(const Bot&) = delete;
    Bot& operator=(const Bot&) = delete;

    InputFrame next(const GameRuntime& game) {
        u32 buttons[2]{};
        for (u32 who = 0; who < (game.blueprint().two_players ? 2u : 1u); ++who) {
            const u32 player = find_player(game, who);
            if (player != kNone) {
                buttons[who] = (who == 0u ? one_ : two_).next(game, player);
            }
            if (know_.rule_buttons != 0u && rng_.bounded_u32(20u) == 0u) {
                buttons[who] |= know_.rule_buttons & (1u << rng_.bounded_u32(8u));
            }
        }
        if ((know_.clickable != 0u || know_.click_anywhere) && rng_.bounded_u32(6u) == 0u) {
            buttons[0] |= BUTTON_MOUSE;
            mouse_ = pick_click(game);
        }
        return InputFrame{static_cast<u16>(buttons[0]), mouse_, static_cast<u16>(buttons[1])};
    }

private:
    static u32 find_player(const GameRuntime& game, u32 who) noexcept {
        const u32 total = game.world().entity_count();
        for (u32 i = 0; i < total; ++i) {
            const Controller& c = game.prefab_at(i).controller;
            if (c.type != ControllerType::None && c.player == who) {
                return i;
            }
        }
        return kNone;
    }

    Vec2 pick_click(const GameRuntime& game) {
        const auto& tr = game.world().transforms();
        const u32 total = game.world().entity_count();
        u32 seen = 0u;
        Vec2 at{};
        for (u32 i = 0; i < total; ++i) {
            if (has_bit(know_.clickable, game.actor_at(i).prefab) && rng_.bounded_u32(++seen) == 0u) {
                at = {tr.pos_x[i], tr.pos_y[i]};
            }
        }
        if (seen != 0u) {
            return at;
        }
        const AABB b = game.blueprint().levels[game.level()].bounds;
        return {rng_.range_f32(b.min.x, b.max.x), rng_.range_f32(b.min.y, b.max.y)};
    }

    const Knowledge& know_;
    PCG32& rng_;
    Vec2 mouse_{};
    Driver one_;
    Driver two_;
};

void append_input(std::vector<InputRun>& runs, const InputFrame& input) {
    if (!runs.empty() && runs.back().input.buttons == input.buttons && runs.back().input.mouse == input.mouse &&
        runs.back().input.buttons2 == input.buttons2) {
        ++runs.back().ticks;
    } else {
        runs.push_back(InputRun{input, 1u});
    }
}

class Tester {
public:
    Tester(const Blueprint& blueprint, const PlaytestConfig& config)
        : bp_(blueprint), config_(config), know_(blueprint) {}

    PlaytestReport run() {
        if (!game_.init(bp_)) {
            report_.diagnostics.add(Severity::Error, "out_of_memory", "", "the game does not fit into memory");
            return std::move(report_);
        }
        check_reachable_levels();
        for (u32 level = 0; level < bp_.levels.size() && !stop(); ++level) {
            early_death_ = 0u;
            idle_test(level);
            if (!stop()) {
                random_test(level);
            }
            LevelReport result = search(level);
            report_level(result);
            if (result.completed && !stop()) {
                look_for_traps(result);
            }
            report_.levels.push_back(std::move(result));
        }
        check_silent_rules();
        if (game_drops_) {
            warn("capacity", "/levels", "the game created more things or contacts at once than the engine can hold",
                 "limit the spawning with a \"count\" condition or give spawned prefabs a \"lifetime\"");
        }
        return std::move(report_);
    }

private:
    static std::string level_path(u32 level) { return "/levels/" + std::to_string(level); }

    void warn(std::string code, std::string path, std::string message, std::string hint = {}) {
        report_.diagnostics.add(Severity::Warning, std::move(code), std::move(path), std::move(message), std::move(hint));
    }
    void error(std::string code, std::string path, std::string message, std::string hint = {}) {
        report_.diagnostics.add(Severity::Error, std::move(code), std::move(path), std::move(message), std::move(hint));
    }

    // Once for each prefab, so that a problem that is still there after a change is not taken for a new one.
    bool is_reported(std::string_view code, std::string_view path) const {
        return std::any_of(report_.diagnostics.items.begin(), report_.diagnostics.items.end(),
                           [&](const Diagnostic& d) { return d.code == code && d.path == path; });
    }

    bool stop() {
        if (!report_.cancelled && config_.cancelled && config_.cancelled()) {
            report_.cancelled = true;
        }
        return report_.cancelled;
    }

    // Starts a level as the player would find it: with the variables and lives that the solution of
    // an earlier level led to. Without such a solution, with those of a new game.
    void begin(u32 level) {
        if (!entries_[level].is_valid() || !game_.restore_snapshot(entries_[level])) {
            game_.restart();
            if (level != 0u) {
                game_.load_level(level);
            }
        }
        for (u32 v = 0; v < bp_.var_names.size(); ++v) {
            initial_vars_[v] = game_.variable(v);
        }
    }

    TickStats step(const InputFrame& input) {
        ++report_.total_ticks;
        const TickStats stats = game_.tick(input);
        game_drops_ = game_drops_ || game_.dropped() != 0u;
        return stats;
    }

    // True if the current level has been left behind or the game was won.
    bool is_completed(u32 level) const noexcept {
        if (game_.status() != Status::Playing) {
            return game_.status() == Status::Won;
        }
        if (game_.level() >= level) {
            return game_.level() > level;
        }
        for (u32 v = 0; v < bp_.var_names.size(); ++v) {
            if ((know_.read_vars & bit_of(v)) != 0u && game_.variable(v) != initial_vars_[v]) {
                return true;  // Goes back with something, say a key
            }
        }
        return !leads_on(level);
    }

    // Whether the level has a way forward. If so, a door back to an earlier level does not complete
    // it. Otherwise it is a side room, and going back is all there is to do.
    bool leads_on(u32 level) const noexcept {
        // A rule about things that are never in this level does not count.
        u64 here = know_.spawned;
        for (const Placement& e : bp_.levels[level].entities) {
            here |= 1ULL << e.prefab;
        }
        for (const Rule& rule : bp_.rules) {
            for_each_action(rule, [&](const Action& a) { here |= a.type == ActionType::Become ? 1ULL << a.prefab : 0ULL; });
        }
        bool on = false;
        for (const Rule& rule : bp_.rules) {
            const bool possible = (rule.a == 0u || (rule.a & here) != 0u) && (rule.b == 0u || (rule.b & here) != 0u);
            if (possible && (rule.levels >> level & 1u) != 0u) {
                for_each_action(rule, [&](const Action& a) {
                    on = on || a.type == ActionType::Win || a.type == ActionType::NextLevel ||
                         (a.type == ActionType::GotoLevel && a.value > static_cast<i32>(level) + 1);
                });
            }
        }
        return on;
    }

    void check_reachable_levels() {
        for (u32 target = 1; target < bp_.levels.size(); ++target) {
            bool reachable = false;
            for (const Rule& rule : bp_.rules) {
                for_each_action(rule, [&](const Action& a) {
                    reachable = reachable ||
                                (a.type == ActionType::NextLevel && (rule.levels >> (target - 1u) & 1u) != 0u) ||
                                (a.type == ActionType::GotoLevel && a.value == static_cast<i32>(target) + 1);
                });
            }
            if (!reachable) {
                error("level_unreachable", level_path(target), "no rule leads to this level",
                      "use the action \"next_level\" where the previous level is completed");
            }
        }
    }

    void inspect(observer::AnomalyDetector& detector, u32 level, bool check_stuck) {
        observer::AnomalyConfig config{};
        config.check_stuck = check_stuck;
        config.stuck_displacement_epsilon = 0.25f;
        config.stuck_tick_threshold = 240u;
        config.max_records = 8u;
        const observer::AnomalyReport& found = detector.update(game_.world(), config);
        for (const observer::AnomalyRecord& r : found.records) {
            const Actor* actor = game_.actor(r.entity);
            if (actor == nullptr) {
                continue;
            }
            const Prefab& prefab = bp_.prefabs[actor->prefab];
            const std::string path = "/prefabs/" + prefab.name;
            const std::string where = " in level " + std::to_string(level + 1u) + " at " + format_point({r.pos_x, r.pos_y});
            if (r.type == observer::ANOMALY_STUCK) {
                if (prefab.controller.type == ControllerType::None && !is_reported("stuck", path)) {
                    warn("stuck", path, "\"" + prefab.name + "\" tries to move but stays in one place" + where);
                }
            } else if (r.type == observer::ANOMALY_OUT_OF_BOUNDS) {
                if (!is_reported("out_of_bounds", path)) {
                    warn("out_of_bounds", path, "\"" + prefab.name + "\" is far outside the level" + where,
                         "change its \"on_exit\" or close the gap in the level");
                }
            } else if (!is_reported("not_finite", path)) {
                error("not_finite", path, "the position or speed of \"" + prefab.name + "\" is not a finite number" + where);
            }
        }
    }

    // Nobody touches the controls.
    void idle_test(u32 level) {
        begin(level);
        observer::AnomalyDetector detector;
        constexpr u32 kGrace = 2u * kTicksPerSecond;
        for (u32 t = 0; t < config_.idle_ticks; ++t) {
            const TickStats stats = step({});
            inspect(detector, level, true);
            if (is_completed(level)) {
                if (t < 5u * kTicksPerSecond) {
                    error("wins_by_itself", level_path(level),
                          "the level is completed after " + format_number(static_cast<f32>(t + 1u) / 60.0f) +
                              " seconds without any input",
                          "check the rule that wins; e.g. a \"count == 0\" condition is true at once if there is nothing to "
                          "count, and variables keep their value from the level before");
                }
                return;
            }
            if ((stats.life_lost || game_.status() == Status::Lost) && t < kGrace) {
                early_death_ = t + 1u;  // report_level() decides whether that is a fault
                return;
            }
            if (game_.status() == Status::Lost || stats.level_changed) {
                return;
            }
        }
        if (know_.balls == 0u || know_.time_matters || bp_.two_players) {  // One of two players always wins in the end
            return;
        }
        // A ball that cannot get lost plays the game alone.
        const u32 lives_lost = game_.lives_lost();
        for (u32 t = config_.idle_ticks; t < config_.idle_ticks + 90u * kTicksPerSecond; ++t) {
            (void)step({});
            if (is_completed(level)) {
                warn("plays_by_itself", level_path(level),
                     "the level is completed after " + format_number(static_cast<f32>(t) / 60.0f) +
                         " seconds without any input and without losing a life",
                     "the ball should get lost if the player misses it: leave that side open and give the ball \"on_exit\": \"destroy\"");
                return;
            }
            if (game_.status() == Status::Lost || game_.lives_lost() != lives_lost || game_.level() != level) {
                return;
            }
        }
    }

    void random_test(u32 level) {
        PCG32 rng(config_.seed, 100u + level);
        begin(level);
        observer::AnomalyDetector detector;
        std::optional<Bot> bot;
        for (u32 t = 0; t < config_.random_ticks; ++t) {
            if (t % 240u == 0u) {
                bot.emplace(know_, rng, ways_);
            }
            (void)step(bot->next(game_));
            inspect(detector, level, false);
            if (game_.status() != Status::Playing || game_.level() != level) {
                begin(level);
                detector.reset();
            }
        }
    }

    // ------------------------------------------------------------------------
    // Search
    // ------------------------------------------------------------------------

    struct Situation {
        GameSnapshot snapshot;
        std::vector<InputRun> inputs;    // From the start of the level
        u32 ticks = 0u;
        i32 progress = 0;
        u32 visits = 0u;
    };

    struct Tier {
        u64 mode = 0u;                   // Hash of variables and remaining things
        i32 progress = 0;
        i32 changed = 0;                 // Things gone and variables changed, for the report
    };

    Tier measure(const std::vector<u32>& initial) const {
        Tier tier{};
        tier.mode = kFnv1aOffsetBasis64;
        u32 counts[kMaxPrefabs]{};
        i32 round = 0;
        const u32 total = game_.world().entity_count();
        for (u32 i = 0; i < total; ++i) {
            ++counts[game_.actor_at(i).prefab];
        }
        for (u32 p = 0; p < bp_.prefabs.size(); ++p) {
            const bool refilled = has_bit(know_.refilled, p) && initial[p] != 0u;
            if (has_bit(bp_.player_mask, p) || (has_bit(know_.spawned, p) && !refilled)) {
                continue;
            }
            tier.mode = fnv1a_64_value(tier.mode, counts[p]);
            tier.changed += static_cast<i32>(initial[p]) - static_cast<i32>(counts[p]);
            round += refilled ? static_cast<i32>(initial[p]) : 0;
        }
        tier.progress = tier.changed;
        for (u32 v = 0; v < bp_.var_names.size(); ++v) {
            const i32 value = game_.variable(v);
            tier.mode = (know_.read_vars & bit_of(v)) != 0u ? fnv1a_64_value(tier.mode, value) : tier.mode;
            tier.changed += value != initial_vars_[v] ? 1 : 0;
            // A finished round (all gates of a lap) is worth more than the things in it, which are back again.
            const i64 more = std::clamp<i64>(static_cast<i64>(value) - initial_vars_[v], 0, 20);
            tier.progress += value == initial_vars_[v] ? 0 : (round == 0 ? 1 : static_cast<i32>(more) * (round + 1));
        }
        if (const Actor* player = game_.actor(game_.player())) {
            tier.mode = fnv1a_64_value(tier.mode, player->prefab);
        }
        if (know_.time_matters) {
            const u32 slice = game_.level_tick() / 150u;
            tier.mode = fnv1a_64_value(tier.mode, slice);
            tier.progress += static_cast<i32>(slice);
        }
        return tier;
    }

    u64 situation_key(u64 mode) const {
        const auto& tr = game_.world().transforms();
        const auto cell = [&](u32 i, f32 size) {
            return std::pair{floor_to_i32_saturated(tr.pos_x[i] / size), floor_to_i32_saturated(tr.pos_y[i] / size)};
        };
        const auto add = [](u64 hash, std::pair<i32, i32> c) { return fnv1a_64_value(fnv1a_64_value(hash, c.first), c.second); };
        u32 player = 0u;
        const bool has_player = game_.world().try_get_dense_index(game_.player(), player);
        u64 key = add(mode, has_player ? cell(player, 1.0f) : std::pair{0, 0});
        const u32 total = game_.world().entity_count();
        if (has_player && game_.prefab_at(player).controller.type == ControllerType::Grid) {
            // Crates: where they are is what a puzzle is about. In any order, as they are all alike.
            u64 crates = 0u;
            for (u32 i = 0; i < total; ++i) {
                if (game_.prefab_at(i).body == Body::Dynamic) {
                    crates += splitmix64(add(kFnv1aOffsetBasis64 ^ game_.actor_at(i).prefab, cell(i, game_.prefab_at(player).controller.cell)));
                }
            }
            key = fnv1a_64_value(key, crates);
        }
        if (know_.balls != 0u) {  // Where the nearest ball is and where it goes
            u32 ball = kNone;
            f32 best = 1e30f;
            for (u32 i = 0; i < total; ++i) {
                const f32 d = has_player ? std::fabs(tr.pos_x[i] - tr.pos_x[player]) + std::fabs(tr.pos_y[i] - tr.pos_y[player]) : 0.0f;
                if (has_bit(know_.balls, game_.actor_at(i).prefab) && d < best) {
                    ball = i;
                    best = d;
                }
            }
            if (ball != kNone) {
                const Vec2 way = game_.actor_at(ball).heading;
                key = fnv1a_64_value(add(key, cell(ball, 4.0f)), (way.x > 0.0f ? 1u : 0u) + (way.y > 0.0f ? 2u : 0u));
            }
        }
        return key;
    }

    // Has something happened that will end the level after a "wait"?
    bool is_ending() const noexcept {
        for (u32 r = 0; r < bp_.rules.size(); ++r) {
            if (has_bit(r < 64u ? know_.enders : know_.enders_high, r % 64u) && game_.is_waiting(r)) {
                return true;
            }
        }
        return false;
    }

    LevelReport search(u32 level) {
        LevelReport result{};
        result.level = level;
        result.entered_from = entries_[level].is_valid() ? entered_from_[level] : level;
        PCG32 rng(config_.seed, 1000u + level);
        begin(level);

        std::vector<u32> initial(bp_.prefabs.size(), 0u);
        for (u32 i = 0; i < game_.world().entity_count(); ++i) {
            ++initial[game_.actor_at(i).prefab];
        }
        Vec2 low{};
        Vec2 high{};
        Vec2 at{};
        const auto player_position = [&]() {
            u32 dense = 0u;
            if (game_.world().try_get_dense_index(game_.player(), dense)) {
                at = {game_.world().transforms().pos_x[dense], game_.world().transforms().pos_y[dense]};
            }
        };
        player_position();
        survived_ = 0u;
        can_move_ = player_can_move();
        const Vec2 start = at;
        low = high = at;
        f32 closest = 1e30f;
        Vec2 closest_at{};

        std::vector<Situation> archive;
        std::unordered_set<u64> known;  // Keys of all situations seen, also of those no longer archived
        archive.emplace_back();
        GameSnapshot beginning;
        if (!game_.save_snapshot(archive[0].snapshot) || !game_.save_snapshot(beginning)) {
            error("out_of_memory", level_path(level), "not enough memory for the search");
            return result;
        }
        const usize bytes = estimate_snapshot_bytes();
        const u32 max_archive = static_cast<u32>(std::clamp<usize>(config_.max_snapshot_bytes / bytes, 16u, 4096u));
        const Tier first = measure(initial);
        const u64 start_key = situation_key(first.mode);
        known.insert(start_key);
        i32 best_progress = first.changed;

        // Now and then a search settles on an unlucky course, e.g. with an enemy always too close.
        // Starting over helps more than insisting: 1/4, 1/4 and 1/2 of the budget.
        const u32 budget = config_.search_ticks_per_level;
        u32 restarts = 0u;
        u32 spent = 0u;
        while (spent < budget && !stop()) {
            if (restarts < 2u && spent / (budget / 4u + 1u) > restarts) {
                ++restarts;
                rng.seed(config_.seed, 1000u + level + (restarts << 16u));
                archive.clear();
                archive.emplace_back();
                if (!game_.restore_snapshot(beginning) || !game_.save_snapshot(archive[0].snapshot)) {
                    break;
                }
                known.clear();
                known.insert(start_key);
            }
            const u32 chosen = choose(archive, rng);
            ++archive[chosen].visits;
            if (!game_.restore_snapshot(archive[chosen].snapshot)) {
                break;
            }
            std::vector<InputRun> inputs = archive[chosen].inputs;
            u32 ticks = archive[chosen].ticks;
            const u32 lives_lost = game_.lives_lost();
            Bot bot(know_, rng, ways_);
            const u32 length = 40u + rng.bounded_u32(160u);
            for (u32 t = 0; t < length || (t < length + 300u && is_ending()); ++t) {
                const InputFrame input = bot.next(game_);
                (void)step(input);
                append_input(inputs, input);
                ++spent;
                ++ticks;
                if (is_completed(level)) {
                    result.completed = true;
                    result.completion_ticks = ticks;
                    result.solution = std::move(inputs);
                    result.situations = static_cast<u32>(known.size());
                    verify(result);
                    return result;
                }
                if (game_.status() != Status::Playing || game_.lives_lost() != lives_lost || game_.level_tick() == 0u) {
                    break;  // Neither dying nor going back is a way forward
                }
                survived_ = std::max(survived_, ticks);
                can_move_ = can_move_ || player_can_move();
                player_position();
                low = Vec2::min(low, at);
                high = Vec2::max(high, at);
                if (t % 5u != 4u) {
                    continue;
                }
                track_goal(at, closest, closest_at);
                const Tier tier = measure(initial);
                const u64 key = situation_key(tier.mode);
                if (known.count(key) != 0u) {
                    continue;
                }
                best_progress = std::max(best_progress, tier.changed);
                u32 slot = static_cast<u32>(archive.size());
                if (slot >= max_archive) {
                    slot = victim(archive, rng);
                } else {
                    archive.emplace_back();
                }
                Situation& s = archive[slot];
                if (!game_.save_snapshot(s.snapshot)) {
                    if (slot + 1u == archive.size()) {
                        archive.pop_back();
                    }
                    continue;
                }
                s.inputs = inputs;
                s.ticks = ticks;
                s.progress = tier.progress;
                s.visits = 0u;
                known.insert(key);
            }
        }
        result.situations = static_cast<u32>(known.size());

        std::string& d = result.details;
        if (bp_.player_mask != 0u) {
            d = "the player started at " + format_point(start) + " and got as far as x " + format_number(low.x) + " to " +
                format_number(high.x) + ", y " + format_number(low.y) + " to " + format_number(high.y);
            if (closest < 1e29f) {
                d += "; the closest it came to what completes the level was " + format_number(std::sqrt(closest)) +
                     " units, at " + format_point(closest_at);
            }
        }
        std::string left;
        for (u32 p = 0; p < bp_.prefabs.size(); ++p) {
            if (has_bit(know_.good & ~know_.spawned, p) && initial[p] != 0u) {
                left += (left.empty() ? "" : ", ") + std::to_string(initial[p]) + " x " + bp_.prefabs[p].name;
            }
        }
        if (!left.empty()) {
            d += (d.empty() ? "" : "; ") + ("of the " + left + " in the level, at most " +
                                            std::to_string(std::max(best_progress, 0)) + " things changed or were used up");
        }
        moved_ = std::max(high.x - low.x, high.y - low.y);
        return result;
    }

    usize estimate_snapshot_bytes() const noexcept {
        return static_cast<usize>(game_.capacity()) * (sizeof(Actor) + 128u) + sizeof(GameHeader) + 4096u * sizeof(Contact) +
               128u * 1024u;
    }

    // Prefers situations with more progress and those that were tried less often.
    static u32 choose(const std::vector<Situation>& archive, PCG32& rng) {
        const u32 n = static_cast<u32>(archive.size());
        const bool greedy = rng.bounded_u32(100u) < 60u;
        u32 best = rng.bounded_u32(n);
        const auto value = [&](const Situation& s) {
            const i64 visits = static_cast<i64>(s.visits);
            return greedy ? static_cast<i64>(s.progress) * 6 - visits : -visits;
        };
        for (u32 k = 0; k < 12u; ++k) {
            const u32 other = rng.bounded_u32(n);
            if (value(archive[other]) > value(archive[best])) {
                best = other;
            }
        }
        return best;
    }

    static u32 victim(const std::vector<Situation>& archive, PCG32& rng) {
        const u32 n = static_cast<u32>(archive.size());
        u32 worst = 1u + rng.bounded_u32(n - 1u);  // Never the start
        const auto value = [](const Situation& s) { return static_cast<i64>(s.progress) * 6 - static_cast<i64>(s.visits); };
        for (u32 k = 0; k < 12u; ++k) {
            const u32 other = 1u + rng.bounded_u32(n - 1u);
            if (value(archive[other]) < value(archive[worst])) {
                worst = other;
            }
        }
        return worst;
    }

    void track_goal(Vec2 at, f32& closest, Vec2& closest_at) const {
        const auto& tr = game_.world().transforms();
        const u32 total = game_.world().entity_count();
        for (u32 i = 0; know_.finish != 0u && i < total; ++i) {
            if (has_bit(know_.finish, game_.actor_at(i).prefab)) {
                const f32 d = (Vec2{tr.pos_x[i], tr.pos_y[i]} - at).length_sq();
                if (d < closest) {
                    closest = d;
                    closest_at = at;
                }
            }
        }
    }

    // The solution is only worth something if it works from the start.
    void verify(LevelReport& result) {
        begin(result.level);
        for (const InputRun& run : result.solution) {
            for (u32 t = 0; t < run.ticks && game_.status() == Status::Playing && game_.level() == result.level; ++t) {
                (void)step(run.input);
            }
        }
        if (!is_completed(result.level)) {
            error("not_deterministic", level_path(result.level), "replaying the solution gave another result",
                  "this is a fault of the engine, not of the blueprint");
            result.completed = false;
            return;
        }
        // This is how a player arrives in the next level.
        const u32 next = game_.level();
        if (game_.status() == Status::Playing && next > result.level && !entries_[next].is_valid() &&
            game_.save_snapshot(entries_[next])) {
            entered_from_[next] = result.level;
        }
    }

    // Side view: places off the way to the goal from which there is no way on and in which nothing
    // ends the attempt either, like a pit that is too deep to jump out of.
    void look_for_traps(const LevelReport& result) {
        constexpr u32 kStops = 40u;
        constexpr u32 kPlaces = 10u;
        u32 player = 0u;
        begin(result.level);
        if (!bp_.side_view || !game_.world().try_get_dense_index(game_.player(), player) ||
            game_.prefab_at(player).controller.type != ControllerType::Platformer || result.completion_ticks == 0u) {
            return;
        }
        const auto place = [&]() -> std::optional<std::pair<i32, i32>> {
            u32 i = 0u;
            if (!game_.world().try_get_dense_index(game_.player(), i)) {
                return std::nullopt;
            }
            const auto& tr = game_.world().transforms();
            return std::pair{floor_to_i32_saturated(tr.pos_x[i]), floor_to_i32_saturated(tr.pos_y[i])};
        };
        std::vector<GameSnapshot> stops;
        std::set<std::pair<i32, i32>> route;
        const u32 every = std::max(result.completion_ticks / kStops, 1u);
        u32 tick = 0u;
        for (const InputRun& run : result.solution) {
            for (u32 t = 0; t < run.ticks && game_.status() == Status::Playing && game_.level() == result.level; ++t, ++tick) {
                if (tick % every == 0u) {
                    stops.emplace_back();
                    if (!game_.save_snapshot(stops.back())) {
                        return;
                    }
                }
                (void)step(run.input);
                if (const auto at = place(); at && game_.level() == result.level) {
                    route.insert(*at);
                }
            }
        }

        PCG32 rng(config_.seed, 5000u + result.level);
        // Did the attempt come to an end or back to the way?
        const auto is_out = [&](u32 lives_lost) {
            return game_.status() != Status::Playing || game_.level() != result.level || game_.lives_lost() != lives_lost ||
                   game_.level_tick() == 0u;
        };
        std::set<std::pair<i32, i32>> looked_at;
        for (u32 k = 0; k < static_cast<u32>(stops.size()) * 4u && looked_at.size() < kPlaces && !stop(); ++k) {
            if (!game_.restore_snapshot(stops[k / 4u])) {
                return;
            }
            const u32 lives_lost = game_.lives_lost();
            Bot bot(know_, rng, ways_);
            bool out = false;
            for (u32 t = 0; t < 240u && !out; ++t) {
                (void)step(k % 4u == 0u ? InputFrame{BUTTON_LEFT, {}} : (k % 4u == 1u ? InputFrame{BUTTON_RIGHT, {}} : bot.next(game_)));
                out = is_out(lives_lost);
            }
            const auto at = out ? std::nullopt : place();
            const Actor* actor = game_.actor(game_.player());
            if (!at || route.count(*at) != 0u || (actor->flags & ACTOR_GROUNDED) == 0u || !looked_at.insert(*at).second) {
                continue;
            }
            GameSnapshot here;
            if (!game_.save_snapshot(here)) {
                return;
            }
            bool escaped = false;
            for (u32 attempt = 0; attempt < 16u && !escaped; ++attempt) {
                (void)game_.restore_snapshot(here);
                std::optional<Bot> other;
                // First simply go one way and jump over what is in it; bots are drawn to the goal.
                const u32 way = attempt == 0u ? BUTTON_LEFT : (attempt == 1u ? BUTTON_RIGHT : 0u);
                for (u32 t = 0; t < 600u && !escaped; ++t) {
                    if (t % 200u == 0u) {
                        other.emplace(know_, rng, ways_);
                    }
                    (void)step(way != 0u ? InputFrame{static_cast<u16>(way | (t % 40u < 25u ? BUTTON_JUMP : 0u)), {}} : other->next(game_));
                    const auto now = place();
                    escaped = is_out(lives_lost) || !now || route.count(*now) != 0u;
                }
            }
            if (!escaped) {
                warn("soft_lock", level_path(result.level),
                     "the player can get to " + format_point({static_cast<f32>(at->first) + 0.5f, static_cast<f32>(at->second) + 0.5f}) +
                         " but seems unable to leave it again, and nothing ends the attempt there",
                     "give every pit a way out (steps, a ladder, less depth than the jump height), something deadly at the "
                     "bottom, or no floor");
                return;
            }
        }
    }

    // Is the player, as it is now, meant to move? A turret is not.
    bool player_can_move() const {
        const Actor* player = game_.actor(game_.player());
        if (player == nullptr) {
            return false;
        }
        const Controller& c = bp_.prefabs[player->prefab].controller;
        return c.speed > 0.0f || c.type == ControllerType::Grid || (c.type == ControllerType::Platformer && c.jump_height > 0.0f && c.max_jumps > 0u);
    }

    void report_level(const LevelReport& result) {
        if (report_.cancelled) {
            return;
        }
        // Games like "flap to stay in the air" kill an idle player soon; that is fine as long as the
        // level can be won, or at least survived for a while, and there is time to react.
        constexpr u32 kTimeToReact = kTicksPerSecond / 2u;
        const bool survivable = result.completed || survived_ >= early_death_ + 5u * kTicksPerSecond;
        if (early_death_ != 0u && (!survivable || early_death_ < kTimeToReact)) {
            error("dies_at_start", level_path(result.level),
                  "the player loses a life " + format_number(static_cast<f32>(early_death_) / 60.0f) +
                      " seconds after the start without any input",
                  "put solid ground under the player and keep dangers away from the start");
        }
        if (result.completed) {
            return;
        }
        const bool can_win = std::any_of(bp_.rules.begin(), bp_.rules.end(), [&](const Rule& rule) {
            bool ends = false;
            for_each_action(rule, [&](const Action& a) { ends = ends || ends_level(a); });
            return ends && (rule.levels >> result.level & 1u) != 0u;
        });
        if (can_move_ && moved_ < 0.5f) {
            error("player_cannot_move", level_path(result.level), "the player cannot leave its starting place; " + result.details,
                  "check for solids around the start, the controller's speed, and dangers next to the start");
            return;
        }
        if (can_win) {
            warn("not_completed", level_path(result.level),
                 "the automatic player could not complete this level; " + result.details,
                 "make sure that every jump and gap is possible and everything needed can be reached; ignore this if "
                 "the level is meant to be hard");
        }
    }

    // A hint such as "find the key first": the same event did happen, and the conditions hold at the
    // start of the game. The automatic player just did things in the right order.
    bool only_another_order(const Rule& rule) const {
        if (rule.event != EventType::Touch || rule.conditions.empty()) {
            return false;
        }
        const auto at_start = [&](u32 var) { return var < bp_.var_values.size() ? bp_.var_values[var] : 0; };
        for (const Condition& c : rule.conditions) {
            if (c.type != ConditionType::Var || c.var >= bp_.var_values.size() ||
                (c.value.var != kNone && c.value.var >= bp_.var_values.size()) ||
                !compare(at_start(c.var), c.op, c.value.var != kNone ? at_start(c.value.var) : c.value.value)) {
                return false;
            }
        }
        for (u32 r = 0; r < bp_.rules.size(); ++r) {
            const Rule& other = bp_.rules[r];
            if (game_.rule_runs(r) > 0u && other.event == rule.event && other.a == rule.a && other.b == rule.b &&
                (other.levels & rule.levels) != 0u) {
                return true;
            }
        }
        return false;
    }

    void check_silent_rules() {
        if (report_.cancelled || !report_.all_levels_completed()) {
            return;  // Then this follows from the other problems
        }
        for (u32 r = 0; r < bp_.rules.size(); ++r) {
            // With two players, only one of them wins, so the rule for the other one stays silent.
            if (game_.rule_runs(r) == 0u && !only_another_order(bp_.rules[r]) && !(bp_.two_players && has_bit(r < 64u ? know_.enders : know_.enders_high, r % 64u))) {
                const std::string& id = bp_.rules[r].id;
                warn("rule_never_ran", "/rules/" + std::to_string(r),
                     "the rule" + (id.empty() ? std::string() : " \"" + id + "\"") + " never ran during the playtest");
            }
        }
    }

    const Blueprint& bp_;
    const PlaytestConfig& config_;
    Knowledge know_;
    Navigator ways_[2];
    GameRuntime game_;
    PlaytestReport report_{};
    bool game_drops_ = false;
    f32 moved_ = 0.0f;
    bool can_move_ = false;              // The player of the level that was searched, at any time
    u32 survived_ = 0u;                  // Longest time in it without losing a life, in ticks
    u32 early_death_ = 0u;               // Tick at which an idle player lost a life, 0 = it did not
    i32 initial_vars_[kMaxVars]{};       // At the start of the level that is searched
    std::array<GameSnapshot, kMaxLevels> entries_;
    std::array<u32, kMaxLevels> entered_from_{};
};

}  // namespace

bool PlaytestReport::all_levels_completed() const noexcept {
    return !levels.empty() && std::all_of(levels.begin(), levels.end(), [](const LevelReport& l) { return l.completed; });
}

std::string PlaytestReport::to_json() const {
    std::string out = "{\"ok\":";
    out += ok() ? "true" : "false";
    out += ",\"ticks\":" + std::to_string(total_ticks) + ",\"levels\":[";
    for (usize i = 0; i < levels.size(); ++i) {
        const LevelReport& l = levels[i];
        out += i > 0u ? ",{" : "{";
        out += "\"level\":" + std::to_string(l.level + 1u) + ",\"completed\":" + (l.completed ? "true" : "false");
        if (l.completed) {
            out += ",\"seconds\":" + std::to_string(l.completion_ticks / kTicksPerSecond);
        } else if (!l.details.empty()) {
            out += ",\"details\":";
            json::append_quoted(out, l.details);
        }
        out += "}";
    }
    out += "],\"diagnostics\":" + diagnostics.to_json() + "}";
    return out;
}

PlaytestReport run_playtest(const Blueprint& blueprint, const PlaytestConfig& config) {
    Tester tester(blueprint, config);
    return tester.run();
}

}  // namespace geai::game
