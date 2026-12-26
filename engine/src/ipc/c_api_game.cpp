#include "c_api_error.hpp"

#include "geai/audio.hpp"
#include "geai/blueprint.hpp"
#include "geai/game.hpp"
#include "geai/game_view.hpp"
#include "geai/json.hpp"
#include "geai/observer.hpp"
#include "geai/playtest.hpp"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

struct GeaiGame {
    geai::game::GameRuntime runtime;
    geai::observer::SoftwareRenderer canvas;
    geai::audio::Mixer mixer;
    geai::game::GameSnapshot snapshots[GEAI_MAX_SNAPSHOT_SLOTS];
    std::string playtest_report;
};

namespace {

using namespace geai;
using ipc::fail;
using ipc::write_text;

template <typename A, typename B>
constexpr bool same(A a, B b) noexcept {
    return static_cast<u32>(a) == static_cast<u32>(b);
}

static_assert(same(game::Status::Playing, GEAI_GAME_PLAYING) && same(game::Status::Won, GEAI_GAME_WON) &&
              same(game::Status::Lost, GEAI_GAME_LOST));
static_assert(same(game::BUTTON_LEFT, GEAI_BUTTON_LEFT) && same(game::BUTTON_RIGHT, GEAI_BUTTON_RIGHT) &&
              same(game::BUTTON_UP, GEAI_BUTTON_UP) && same(game::BUTTON_DOWN, GEAI_BUTTON_DOWN) &&
              same(game::BUTTON_JUMP, GEAI_BUTTON_JUMP) && same(game::BUTTON_FIRE, GEAI_BUTTON_FIRE) &&
              same(game::BUTTON_ACTION, GEAI_BUTTON_ACTION) && same(game::BUTTON_MOUSE, GEAI_BUTTON_MOUSE));

constexpr u32 kAllButtons = 255u;
constexpr u32 kDefaultThings = 64u;

template <typename Fn>
GeaiResult guarded(Fn&& fn) noexcept {
    try {
        return fn();
    } catch (...) {
        return ipc::fail_from_exception();
    }
}

GeaiResult invalid_arg(std::string_view message) noexcept {
    return fail(GEAI_ERR_INVALID_ARG, message, {});
}

GeaiResult null_game() noexcept {
    return invalid_arg("game is NULL");
}

bool is_buffer_valid(const char* buffer, size_t size) noexcept {
    return buffer != nullptr || size == 0u;
}

constexpr std::string_view kInvalidBuffer = "the buffer is NULL, but its size is not 0";

bool is_frame_valid(u32 width, u32 height) noexcept {
    using observer::SoftwareRenderer;
    return width > 0u && height > 0u && width <= SoftwareRenderer::kMaxDimension &&
           height <= SoftwareRenderer::kMaxDimension &&
           static_cast<u64>(width) * static_cast<u64>(height) <= SoftwareRenderer::kMaxPixels;
}

constexpr std::string_view kInvalidFrame = "width and height must be 1 to 65535, with at most 2^28 pixels";

void enqueue_audio_effects(GeaiGame& game) noexcept {
    const game::GameRuntime& rt = game.runtime;
    for (const game::Effect& effect : rt.effects()) {
        if (effect.type != game::EffectType::Sound) {
            continue;
        }
        f32 pan = 0.0f;
        if (effect.has_place) {
            const AABB view = rt.view();
            const f32 width = std::max(view.max.x - view.min.x, 1.0f);
            pan = std::clamp((effect.at.x - (view.min.x + view.max.x) * 0.5f) / width * 1.2f, -0.8f, 0.8f);
        }
        game.mixer.play(effect.index, effect.amount, pan);
    }
    game.mixer.set_music(rt.music());
}

void write_diagnostics_buffer(const game::Diagnostics& diagnostics,
                              char* diagnostics_buffer,
                              size_t diagnostics_buffer_size,
                              size_t* out_diagnostics_size) {
    const std::string text = diagnostics.to_json();
    if (text.size() < diagnostics_buffer_size) {
        std::memcpy(diagnostics_buffer, text.c_str(), text.size() + 1u);
    }
    if (out_diagnostics_size != nullptr) {
        *out_diagnostics_size = text.size() + 1u;
    }
}

GeaiResult fail_invalid_blueprint(const game::Diagnostics& diagnostics) {
    const auto first = std::find_if(diagnostics.items.begin(), diagnostics.items.end(),
                                    [](const auto& d) { return d.severity == game::Severity::Error; });
    std::string detail;
    if (first != diagnostics.items.end()) {
        detail = first->path.empty() ? first->message : first->path + ": " + first->message;
    }
    return fail(GEAI_ERR_INVALID_BLUEPRINT, "the blueprint has errors", detail);
}

struct GameBatchContext {
    GeaiGame* const* games = nullptr;
    const uint32_t* buttons_per_game = nullptr;
    uint32_t count = 0u;
    uint32_t ticks = 0u;
    std::atomic<uint32_t> next_index{0u};
    std::atomic<bool> any_exception{false};
};

void game_batch_worker(GameBatchContext* ctx) noexcept {
    for (;;) {
        const uint32_t i = ctx->next_index.fetch_add(1u, std::memory_order_relaxed);
        if (i >= ctx->count) {
            break;
        }
        try {
            GeaiGame* game = ctx->games[i];
            const uint32_t buttons = (ctx->buttons_per_game != nullptr) ? ctx->buttons_per_game[i] : 0u;
            game::InputFrame input{};
            input.buttons = static_cast<u16>(buttons & kAllButtons);
            input.buttons2 = static_cast<u16>(buttons >> 16u);
            input.mouse = {0.0f, 0.0f};
            for (uint32_t t = 0u; t < ctx->ticks && game->runtime.status() == game::Status::Playing; ++t) {
                (void)game->runtime.tick(input);
                enqueue_audio_effects(*game);
            }
        } catch (...) {
            ctx->any_exception.store(true, std::memory_order_relaxed);
        }
    }
}

#if defined(_WIN32)
VOID CALLBACK game_batch_tp_callback(PTP_CALLBACK_INSTANCE, PVOID context, PTP_WORK) noexcept {
    game_batch_worker(static_cast<GameBatchContext*>(context));
}
#endif

void fill_info(const game::GameRuntime& game, GeaiGameInfo& out) noexcept {
    out = GeaiGameInfo{};
    out.tick = game.total_ticks();
    out.status = static_cast<uint32_t>(game.status());
    out.level = game.level() + 1u;
    out.level_count = static_cast<uint32_t>(game.blueprint().levels.size());
    out.level_tick = game.level_tick();
    out.lives = game.lives();
    out.lives_lost = game.lives_lost();
    out.entity_count = game.world().entity_count();
    out.dropped = game.dropped();

    const EntityId player = game.player();
    u32 dense = 0u;
    if (!game.world().try_get_dense_index(player, dense)) {
        return;
    }
    out.player_id = player.raw;
    out.player_x = game.world().transforms().pos_x[dense];
    out.player_y = game.world().transforms().pos_y[dense];
    out.player_vel_x = game.world().velocities().vel_x[dense];
    out.player_vel_y = game.world().velocities().vel_y[dense];
    out.player_half_w = game.world().colliders().half_w[dense];
    out.player_half_h = game.world().colliders().half_h[dense];
    out.player_health = game.actor_at(dense).health;
    out.player_on_ground = (game.actor_at(dense).flags & game::ACTOR_GROUNDED) != 0u ? 1u : 0u;
}

// ============================================================================
// Observation
// ============================================================================

const char* status_name(game::Status status) noexcept {
    switch (status) {
        case game::Status::Won: return "won";
        case game::Status::Lost: return "lost";
        case game::Status::Playing:
        default: return "playing";
    }
}

const char* body_name(game::Body body) noexcept {
    switch (body) {
        case game::Body::Static: return "static";
        case game::Body::Kinematic: return "kinematic";
        case game::Body::Dynamic: return "dynamic";
        case game::Body::Sensor:
        default: return "sensor";
    }
}

const char* controller_name(game::ControllerType type) noexcept {
    switch (type) {
        case game::ControllerType::Platformer: return "platformer";
        case game::ControllerType::TopDown: return "topdown";
        case game::ControllerType::Vehicle: return "vehicle";
        case game::ControllerType::Grid: return "grid";
        case game::ControllerType::None:
        default: return "none";
    }
}

// Three decimals are plenty for units of about one tile, and save tokens.
void append_rounded(std::string& out, f32 value) {
    json::append_number(out, std::round(static_cast<f64>(value) * 1000.0) / 1000.0);
}

void append_vec(std::string& out, std::string_view key, Vec2 v) {
    out += key;
    out += '[';
    append_rounded(out, v.x);
    out += ',';
    append_rounded(out, v.y);
    out += ']';
}

struct Thing {
    f32 distance = 0.0f;
    u32 dense = 0u;
};

class StateWriter {
public:
    explicit StateWriter(const game::GameRuntime& game) noexcept
        : game_(game), bp_(game.blueprint()) {}

    std::string run(f32 radius, u32 max_things) {
        out_.reserve(4096u);
        out_ += "{\"tick\":" + std::to_string(game_.total_ticks());
        out_ += ",\"status\":\"";
        out_ += status_name(game_.status());
        out_ += "\",\"lives\":" + std::to_string(game_.lives());
        write_level();
        write_variables();
        write_message();
        u32 player = 0u;
        const bool has_player = game_.world().try_get_dense_index(game_.player(), player);
        out_ += ",\"player\":";
        if (has_player) {
            write_player(player);
        } else {
            out_ += "null";
        }
        write_things(has_player ? player : game::kNone, radius, max_things);
        out_ += '}';
        return std::move(out_);
    }

private:
    Vec2 position(u32 i) const noexcept {
        return {game_.world().transforms().pos_x[i], game_.world().transforms().pos_y[i]};
    }

    Vec2 half(u32 i) const noexcept {
        return {game_.world().colliders().half_w[i], game_.world().colliders().half_h[i]};
    }

    // Things on a path are moved directly and have no velocity of their own.
    Vec2 velocity(u32 i) const noexcept {
        const auto& behaviors = game_.prefab_at(i).behaviors;
        const bool on_path = std::any_of(behaviors.begin(), behaviors.end(), [](const game::Behavior& b) {
            return b.type == game::BehaviorType::Path;
        });
        if (on_path) {
            return (position(i) - game_.actor_at(i).previous) * static_cast<f32>(game::kTicksPerSecond);
        }
        return {game_.world().velocities().vel_x[i], game_.world().velocities().vel_y[i]};
    }

    // Size of the gap between two boxes, 0 if they touch.
    f32 gap(u32 a, u32 b) const noexcept {
        const Vec2 d = position(a) - position(b);
        const Vec2 reach = half(a) + half(b);
        return Vec2{std::max(std::fabs(d.x) - reach.x, 0.0f), std::max(std::fabs(d.y) - reach.y, 0.0f)}.length();
    }

    void write_level() {
        const game::Level& level = bp_.levels[game_.level()];
        out_ += ",\"level\":{\"number\":" + std::to_string(game_.level() + 1u);
        out_ += ",\"count\":" + std::to_string(bp_.levels.size());
        out_ += ",\"name\":";
        json::append_quoted(out_, level.name);
        out_ += ",\"seconds\":" + std::to_string(game_.variable(game::VAR_TIME));
        if (bp_.time_limit_ticks != 0u) {
            out_ += ",\"seconds_left\":" + std::to_string(game_.variable(game::VAR_TIME_LEFT));
        }
        out_ += ",\"bounds\":[";
        append_rounded(out_, level.bounds.min.x);
        out_ += ',';
        append_rounded(out_, level.bounds.min.y);
        out_ += ',';
        append_rounded(out_, level.bounds.max.x);
        out_ += ',';
        append_rounded(out_, level.bounds.max.y);
        out_ += "]}";
    }

    void write_variables() {
        out_ += ",\"vars\":{";
        for (u32 v = 0; v < bp_.var_names.size(); ++v) {
            if (v > 0u) {
                out_ += ',';
            }
            json::append_quoted(out_, bp_.var_names[v]);
            out_ += ':' + std::to_string(game_.variable(v));
        }
        out_ += '}';
    }

    void write_message() {
        const std::string_view message = game_.message();
        if (message.empty()) {
            return;
        }
        // A placeholder has at least 3 characters and becomes a number of at most 11.
        constexpr usize kMaxMessageBytes = ((std::numeric_limits<usize>::max)() - 16u) / 4u;
        if (message.size() > kMaxMessageBytes) {
            throw std::length_error("message too large");
        }
        std::string text(message.size() * 4u + 16u, '\0');
        text.resize(game_.expand_text(message, text.data(), text.size()));
        out_ += ",\"message\":";
        json::append_quoted(out_, text);
    }

    void write_identity(u32 i) {
        out_ += "{\"id\":" + std::to_string(game_.world().entity_at(i).raw);
        out_ += ",\"prefab\":";
        json::append_quoted(out_, game_.prefab_at(i).name);
        out_ += ",\"tag\":\"";
        out_ += observer::entity_tag_name(game_.world().tags().tag[i]);
        out_ += '"';
    }

    void write_box(u32 i) {
        append_vec(out_, ",\"pos\":", position(i));
        append_vec(out_, ",\"size\":", half(i) * 2.0f);
    }

    void write_player(u32 i) {
        const game::Actor& actor = game_.actor_at(i);
        write_identity(i);
        write_box(i);
        append_vec(out_, ",\"vel\":", velocity(i));
        out_ += ",\"health\":" + std::to_string(actor.health);
        out_ += ",\"on_ground\":";
        out_ += (actor.flags & game::ACTOR_GROUNDED) != 0u ? "true" : "false";
        append_vec(out_, ",\"facing\":", actor.facing);
        out_ += ",\"controller\":\"";
        out_ += controller_name(game_.prefab_at(i).controller.type);
        out_ += "\"}";
    }

    void write_things(u32 player, f32 radius, u32 max_things) {
        const u32 count = game_.world().entity_count();
        const EntityId* ids = game_.world().dense_entities();
        const bool has_player = player != game::kNone;
        std::vector<Thing> things;
        things.reserve(count);
        for (u32 i = 0; i < count; ++i) {
            const f32 distance = has_player ? gap(i, player) : 0.0f;
            if (i != player && (radius == 0.0f || distance <= radius)) {
                things.push_back({distance, i});
            }
        }
        const usize shown = std::min<usize>(things.size(), max_things);
        std::partial_sort(things.begin(), things.begin() + static_cast<std::ptrdiff_t>(shown), things.end(),
                          [ids](const Thing& a, const Thing& b) {
                              const bool a_nan = std::isnan(a.distance);
                              const bool b_nan = std::isnan(b.distance);
                              if (a_nan != b_nan) {
                                  return !a_nan;
                              }
                              if (!a_nan && a.distance != b.distance) {
                                  return a.distance < b.distance;
                              }
                              return ids[a.dense] < ids[b.dense];
                          });

        out_ += ",\"things_total\":" + std::to_string(things.size()) + ",\"things\":[";
        for (usize k = 0; k < shown; ++k) {
            const u32 i = things[k].dense;
            if (k > 0u) {
                out_ += ',';
            }
            write_identity(i);
            out_ += ",\"body\":\"";
            out_ += body_name(game_.prefab_at(i).body);
            out_ += '"';
            if (has_player) {
                out_ += ",\"distance\":";
                append_rounded(out_, things[k].distance);
            }
            write_box(i);
            if (const Vec2 v = velocity(i); v != Vec2{}) {
                append_vec(out_, ",\"vel\":", v);
            }
            if (!game_.prefab_at(i).visible) {
                out_ += ",\"hidden\":true";
            }
            out_ += '}';
        }
        out_ += ']';
    }

    const game::GameRuntime& game_;
    const game::Blueprint& bp_;
    std::string out_;
};

}  // namespace

extern "C" {

GeaiResult geai_blueprint_validate(const char* json,
                                   size_t json_size,
                                   uint32_t* out_errors,
                                   char* out_buffer,
                                   size_t buffer_size,
                                   size_t* out_written) {
    if (json == nullptr) {
        return invalid_arg("json is NULL");
    }
    if (!is_buffer_valid(out_buffer, buffer_size)) {
        return invalid_arg(kInvalidBuffer);
    }
    return guarded([&]() -> GeaiResult {
        game::Blueprint blueprint;
        game::Diagnostics diagnostics;
        (void)game::load_blueprint({json, json_size}, blueprint, diagnostics);
        if (out_errors != nullptr) {
            *out_errors = diagnostics.error_count;
        }
        return write_text(diagnostics.to_json(), out_buffer, buffer_size, out_written);
    });
}

GeaiResult geai_blueprint_reference(char* out_buffer, size_t buffer_size, size_t* out_written) {
    if (!is_buffer_valid(out_buffer, buffer_size)) {
        return invalid_arg(kInvalidBuffer);
    }
    return guarded([&]() -> GeaiResult {
        return write_text(game::blueprint_reference(), out_buffer, buffer_size, out_written);
    });
}

GeaiResult geai_blueprint_example(char* out_buffer, size_t buffer_size, size_t* out_written) {
    if (!is_buffer_valid(out_buffer, buffer_size)) {
        return invalid_arg(kInvalidBuffer);
    }
    return write_text(game::blueprint_example(), out_buffer, buffer_size, out_written);
}

GeaiResult geai_game_create(const char* json,
                            size_t json_size,
                            GeaiGame** out_game,
                            char* diagnostics_buffer,
                            size_t diagnostics_buffer_size,
                            size_t* out_diagnostics_size) {
    if (out_game == nullptr) {
        return invalid_arg("out_game is NULL");
    }
    *out_game = nullptr;
    if (json == nullptr) {
        return invalid_arg("json is NULL");
    }
    if (!is_buffer_valid(diagnostics_buffer, diagnostics_buffer_size)) {
        return invalid_arg(kInvalidBuffer);
    }
    if (diagnostics_buffer != nullptr && diagnostics_buffer_size > 0u) {
        diagnostics_buffer[0] = '\0';
    }
    if (out_diagnostics_size != nullptr) {
        *out_diagnostics_size = 0u;
    }
    return guarded([&]() -> GeaiResult {
        game::Blueprint blueprint;
        game::Diagnostics diagnostics;
        const bool valid = game::load_blueprint({json, json_size}, blueprint, diagnostics);
        std::unique_ptr<GeaiGame> game;
        if (valid) {
            game = std::make_unique<GeaiGame>();
            if (!game->runtime.init(blueprint)) {
                throw std::bad_alloc();
            }
            game->mixer.load(game->runtime.blueprint().sounds, game->runtime.blueprint().music);
            enqueue_audio_effects(*game);
        }
        write_diagnostics_buffer(diagnostics, diagnostics_buffer, diagnostics_buffer_size, out_diagnostics_size);
        if (!valid) {
            return fail_invalid_blueprint(diagnostics);
        }
        *out_game = game.release();
        return GEAI_OK;
    });
}

void geai_game_destroy(GeaiGame* game) {
    delete game;
}

GeaiResult geai_game_hot_reload(GeaiGame* game,
                                const char* json,
                                size_t json_size,
                                char* diagnostics_buffer,
                                size_t diagnostics_buffer_size,
                                size_t* out_diagnostics_size) {
    if (game == nullptr) {
        return null_game();
    }
    if (json == nullptr) {
        return invalid_arg("json is NULL");
    }
    if (!is_buffer_valid(diagnostics_buffer, diagnostics_buffer_size)) {
        return invalid_arg(kInvalidBuffer);
    }
    if (diagnostics_buffer != nullptr && diagnostics_buffer_size > 0u) {
        diagnostics_buffer[0] = '\0';
    }
    if (out_diagnostics_size != nullptr) {
        *out_diagnostics_size = 0u;
    }
    return guarded([&]() -> GeaiResult {
        game::Blueprint blueprint;
        game::Diagnostics diagnostics;
        const bool valid = game::load_blueprint({json, json_size}, blueprint, diagnostics);
        write_diagnostics_buffer(diagnostics, diagnostics_buffer, diagnostics_buffer_size, out_diagnostics_size);
        if (!valid) {
            return fail_invalid_blueprint(diagnostics);
        }
        if (!game->runtime.hot_reload(blueprint)) {
            throw std::bad_alloc();
        }
        game->mixer.load(game->runtime.blueprint().sounds, game->runtime.blueprint().music);
        enqueue_audio_effects(*game);
        game->playtest_report.clear();
        for (auto& snap : game->snapshots) {
            snap.release();
        }
        return GEAI_OK;
    });
}

GeaiResult geai_game_restart(GeaiGame* game) {
    if (game == nullptr) {
        return null_game();
    }
    return guarded([&]() -> GeaiResult {
        game->runtime.restart();
        game->mixer.stop_all();
        enqueue_audio_effects(*game);
        return GEAI_OK;
    });
}

GeaiResult geai_game_load_level(GeaiGame* game, uint32_t level_index) {
    if (game == nullptr) {
        return null_game();
    }
    if (level_index >= game->runtime.blueprint().levels.size()) {
        return invalid_arg("level_index is out of range");
    }
    return guarded([&]() -> GeaiResult {
        game->runtime.load_level(level_index);
        game->mixer.stop_all();
        enqueue_audio_effects(*game);
        return GEAI_OK;
    });
}

GeaiResult geai_game_step(GeaiGame* game,
                          uint32_t num_ticks,
                          uint32_t buttons,
                          float pointer_x,
                          float pointer_y,
                          GeaiGameInfo* out_info) {
    if (game == nullptr) {
        return null_game();
    }
    if ((buttons & ~(kAllButtons | GEAI_SECOND_PLAYER(kAllButtons))) != 0u) {
        return invalid_arg("buttons has bits that are not a GeaiButton");
    }
    if (!std::isfinite(pointer_x) || !std::isfinite(pointer_y)) {
        return invalid_arg("the pointer position must be finite");
    }
    return guarded([&]() -> GeaiResult {
        game::InputFrame input{};
        input.buttons = static_cast<u16>(buttons & kAllButtons);
        input.buttons2 = static_cast<u16>(buttons >> 16u);
        input.mouse = {pointer_x, pointer_y};
        for (uint32_t i = 0; i < num_ticks && game->runtime.status() == game::Status::Playing; ++i) {
            (void)game->runtime.tick(input);
            enqueue_audio_effects(*game);
        }
        if (out_info != nullptr) {
            fill_info(game->runtime, *out_info);
        }
        return GEAI_OK;
    });
}

GeaiResult geai_game_step_batch(GeaiGame* const* games,
                                const uint32_t* buttons_per_game,
                                uint32_t count,
                                uint32_t ticks) {
    if (count == 0u) {
        return GEAI_OK;
    }
    if (games == nullptr) {
        return invalid_arg("games is NULL");
    }
    for (uint32_t i = 0u; i < count; ++i) {
        if (games[i] == nullptr) {
            return invalid_arg("games contains a NULL element");
        }
        if (buttons_per_game != nullptr &&
            (buttons_per_game[i] & ~(kAllButtons | GEAI_SECOND_PLAYER(kAllButtons))) != 0u) {
            return invalid_arg("buttons has bits that are not a GeaiButton");
        }
    }
    if (ticks == 0u) {
        return GEAI_OK;
    }

    return guarded([&]() -> GeaiResult {
        GameBatchContext ctx{};
        ctx.games = games;
        ctx.buttons_per_game = buttons_per_game;
        ctx.count = count;
        ctx.ticks = ticks;

#if defined(_WIN32)
        if (count >= 4u) {
            PTP_WORK work = CreateThreadpoolWork(&game_batch_tp_callback, &ctx, nullptr);
            if (work != nullptr) {
                SYSTEM_INFO si{};
                GetSystemInfo(&si);
                const uint32_t hw = si.dwNumberOfProcessors > 1u ? static_cast<uint32_t>(si.dwNumberOfProcessors) : 1u;
                const uint32_t workers = std::min(count, hw);
                for (uint32_t w = 1u; w < workers; ++w) {
                    SubmitThreadpoolWork(work);
                }
                game_batch_worker(&ctx);
                WaitForThreadpoolWorkCallbacks(work, FALSE);
                CloseThreadpoolWork(work);
            } else {
                game_batch_worker(&ctx);
            }
        } else {
            game_batch_worker(&ctx);
        }
#else
        game_batch_worker(&ctx);
#endif

        if (ctx.any_exception.load(std::memory_order_relaxed)) {
            return fail(GEAI_ERR_OUT_OF_MEMORY, "batch step failed with exception", {});
        }
        return GEAI_OK;
    });
}

GeaiResult geai_game_info(const GeaiGame* game, GeaiGameInfo* out_info) {
    if (game == nullptr || out_info == nullptr) {
        return invalid_arg("game or out_info is NULL");
    }
    fill_info(game->runtime, *out_info);
    return GEAI_OK;
}

GeaiResult geai_game_variable(const GeaiGame* game, const char* name, int32_t* out_value) {
    if (game == nullptr || name == nullptr || out_value == nullptr) {
        return invalid_arg("game, name or out_value is NULL");
    }
    // The runtime already knows how to look up names, in texts such as "{score}": what comes back is
    // a number for a known name and the text itself for any other.
    const std::string_view key(name);
    char text[80];
    if (key.empty() || key.size() > sizeof(text) - 2u || key.find_first_of("{}") != std::string_view::npos) {
        return fail(GEAI_ERR_NOT_FOUND, "no such variable", key);
    }
    text[0] = '{';
    std::memcpy(text + 1, key.data(), key.size());
    text[key.size() + 1u] = '}';
    char number[80];
    const usize n = game->runtime.expand_text({text, key.size() + 2u}, number, sizeof(number));
    i32 value = 0;
    const auto res = std::from_chars(number, number + n, value);
    if (res.ec != std::errc{} || res.ptr != number + n) {
        return fail(GEAI_ERR_NOT_FOUND, "no such variable", key);
    }
    *out_value = value;
    return GEAI_OK;
}

GeaiResult geai_game_set_variable(GeaiGame* game, const char* name, int32_t value) {
    if (game == nullptr || name == nullptr) {
        return invalid_arg("game or name is NULL");
    }
    const std::string_view key(name);
    const auto& names = game->runtime.blueprint().var_names;
    for (u32 v = 0; v < names.size(); ++v) {
        if (names[v] == key) {
            game->runtime.set_variable(v, value);
            return GEAI_OK;
        }
    }
    return fail(GEAI_ERR_NOT_FOUND, "no such variable", key);
}

GeaiResult geai_game_poll_audio_pcm(GeaiGame* game, int16_t* out_stereo_pcm, uint32_t frame_count) {
    if (game == nullptr) {
        return null_game();
    }
    if (frame_count == 0u) {
        return GEAI_OK;
    }
    if (out_stereo_pcm == nullptr) {
        return invalid_arg("out_stereo_pcm is NULL");
    }
    const size_t max_frames = (std::numeric_limits<size_t>::max)() / (2u * sizeof(int16_t));
    if (static_cast<size_t>(frame_count) > max_frames) {
        return invalid_arg("frame_count is too large");
    }
    game->mixer.render({out_stereo_pcm, static_cast<size_t>(frame_count) * 2u});
    return GEAI_OK;
}

uint64_t geai_game_state_hash(const GeaiGame* game) {
    if (game == nullptr) {
        (void)null_game();
        return 0ULL;
    }
    return game->runtime.state_hash();
}

GeaiResult geai_game_observe_json(const GeaiGame* game,
                                  float radius,
                                  uint32_t max_things,
                                  char* out_buffer,
                                  size_t buffer_size,
                                  size_t* out_written) {
    if (game == nullptr) {
        return null_game();
    }
    if (!(radius >= 0.0f)) {
        return invalid_arg("radius must be 0 or more");
    }
    if (!is_buffer_valid(out_buffer, buffer_size)) {
        return invalid_arg(kInvalidBuffer);
    }
    return guarded([&]() -> GeaiResult {
        const std::string text = StateWriter(game->runtime).run(radius, max_things > 0u ? max_things : kDefaultThings);
        return write_text(text, out_buffer, buffer_size, out_written);
    });
}

GeaiResult geai_game_render(GeaiGame* game, uint32_t width, uint32_t height, uint8_t* out_rgb, size_t buffer_size) {
    if (game == nullptr || out_rgb == nullptr) {
        return invalid_arg("game or out_rgb is NULL");
    }
    if (!is_frame_valid(width, height)) {
        return invalid_arg(kInvalidFrame);
    }
    if (buffer_size < static_cast<size_t>(width) * height * 3u) {
        return ipc::buffer_too_small();
    }
    return guarded([&]() -> GeaiResult {
        if (!game::draw_game(game->canvas, game->runtime, width, height)) {
            return invalid_arg(kInvalidFrame);
        }
        std::memcpy(out_rgb, game->canvas.data(), game->canvas.byte_size());
        return GEAI_OK;
    });
}

GeaiResult geai_game_pixel_to_world(const GeaiGame* game,
                                    uint32_t width,
                                    uint32_t height,
                                    float pixel_x,
                                    float pixel_y,
                                    float* out_x,
                                    float* out_y) {
    if (game == nullptr || out_x == nullptr || out_y == nullptr) {
        return invalid_arg("game, out_x or out_y is NULL");
    }
    if (!is_frame_valid(width, height)) {
        return invalid_arg(kInvalidFrame);
    }
    const Vec2 world = game::compute_camera(game->runtime, width, height).to_world(pixel_x, pixel_y);
    if (!std::isfinite(world.x) || !std::isfinite(world.y)) {
        return invalid_arg("the pixel position must be finite");
    }
    *out_x = world.x;
    *out_y = world.y;
    return GEAI_OK;
}

GeaiResult geai_game_snapshot_save(GeaiGame* game, uint32_t slot) {
    if (game == nullptr) {
        return null_game();
    }
    if (slot >= GEAI_MAX_SNAPSHOT_SLOTS) {
        return fail(GEAI_ERR_INVALID_SLOT, "the snapshot slot does not exist", {});
    }
    return guarded([&]() -> GeaiResult {
        // All snapshots of a game have the same size, so this can only fail for a slot that was empty.
        if (!game->runtime.save_snapshot(game->snapshots[slot])) {
            game->snapshots[slot].release();
            return fail(GEAI_ERR_OUT_OF_MEMORY, "out of memory", {});
        }
        return GEAI_OK;
    });
}

GeaiResult geai_game_snapshot_restore(GeaiGame* game, uint32_t slot) {
    if (game == nullptr) {
        return null_game();
    }
    return guarded([&]() -> GeaiResult {
        if (slot >= GEAI_MAX_SNAPSHOT_SLOTS || !game->runtime.restore_snapshot(game->snapshots[slot])) {
            return fail(GEAI_ERR_INVALID_SLOT, "the snapshot slot does not exist or is empty", {});
        }
        game->mixer.stop_all();
        game->mixer.set_music(game->runtime.music());
        return GEAI_OK;
    });
}

GeaiResult geai_game_playtest(GeaiGame* game, const GeaiPlaytestConfig* config, uint32_t* out_errors) {
    if (game == nullptr) {
        return null_game();
    }
    game::PlaytestConfig cfg{};
    if (config != nullptr) {
        if (config->reserved != 0u) {
            return invalid_arg("GeaiPlaytestConfig::reserved must be 0");
        }
        const auto choose = [](auto wanted, auto& value) {
            if (wanted != 0u) {
                value = wanted;
            }
        };
        choose(config->idle_ticks, cfg.idle_ticks);
        choose(config->random_ticks, cfg.random_ticks);
        choose(config->search_ticks_per_level, cfg.search_ticks_per_level);
        choose(config->max_snapshot_bytes, cfg.max_snapshot_bytes);
        choose(config->seed, cfg.seed);
    }
    return guarded([&]() -> GeaiResult {
        const game::PlaytestReport report = game::run_playtest(game->runtime.blueprint(), cfg);
        game->playtest_report = report.to_json();
        if (out_errors != nullptr) {
            *out_errors = report.diagnostics.error_count;
        }
        return GEAI_OK;
    });
}

GeaiResult geai_game_playtest_json(const GeaiGame* game, char* out_buffer, size_t buffer_size, size_t* out_written) {
    if (game == nullptr) {
        return null_game();
    }
    if (!is_buffer_valid(out_buffer, buffer_size)) {
        return invalid_arg(kInvalidBuffer);
    }
    if (game->playtest_report.empty()) {
        return fail(GEAI_ERR_NOT_FOUND, "this game was not playtested yet", {});
    }
    return write_text(game->playtest_report, out_buffer, buffer_size, out_written);
}

}  // extern "C"
