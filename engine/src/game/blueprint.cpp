#include "geai/blueprint.hpp"

#include "geai/ecs.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <span>

namespace geai::game {

// ============================================================================
// Diagnostics
// ============================================================================

bool Diagnostics::has(std::string_view code) const noexcept {
    return std::any_of(items.begin(), items.end(), [&](const Diagnostic& d) { return d.code == code; });
}

void Diagnostics::add(Severity severity, std::string code, std::string path, std::string message,
                      std::string hint) {
    const bool is_error = severity == Severity::Error;
    ++(is_error ? error_count : warning_count);
    if (items.size() >= kMaxItems) {
        if (!is_error) {
            return;
        }
        const auto victim = std::find_if(items.rbegin(), items.rend(), [](const Diagnostic& d) {
            return d.severity == Severity::Warning;
        });
        if (victim == items.rend()) {
            return;
        }
        items.erase(std::next(victim).base());
    }
    items.push_back(Diagnostic{severity, std::move(code), std::move(path), std::move(message), std::move(hint)});
}

void Diagnostics::append(const Diagnostics& other) {
    const u32 errors = error_count + other.error_count;
    const u32 warnings = warning_count + other.warning_count;
    for (const Diagnostic& d : other.items) {
        add(d.severity, d.code, d.path, d.message, d.hint);
    }
    error_count = errors;
    warning_count = warnings;
}

std::string Diagnostics::to_json() const {
    std::string out = "{\"ok\":";
    out += ok() ? "true" : "false";
    out += ",\"errors\":" + std::to_string(error_count);
    out += ",\"warnings\":" + std::to_string(warning_count);
    out += ",\"items\":[";
    for (usize i = 0; i < items.size(); ++i) {
        const Diagnostic& d = items[i];
        out += i > 0u ? ",{" : "{";
        out += d.severity == Severity::Error ? "\"severity\":\"error\",\"code\":" : "\"severity\":\"warning\",\"code\":";
        json::append_quoted(out, d.code);
        out += ",\"path\":";
        json::append_quoted(out, d.path);
        out += ",\"message\":";
        json::append_quoted(out, d.message);
        if (!d.hint.empty()) {
            out += ",\"hint\":";
            json::append_quoted(out, d.hint);
        }
        out += "}";
    }
    out += "]}";
    return out;
}

std::string Diagnostics::to_text() const {
    std::string out;
    for (const Diagnostic& d : items) {
        out += d.severity == Severity::Error ? "[error] " : "[warning] ";
        out += d.code + " at " + (d.path.empty() ? std::string("/") : d.path) + ": " + d.message;
        if (!d.hint.empty()) {
            out += " (" + d.hint + ")";
        }
        out += "\n";
    }
    return out;
}

// ============================================================================
// Blueprint helpers
// ============================================================================

u32 Blueprint::find_prefab(std::string_view name) const noexcept {
    for (usize i = 0; i < prefabs.size(); ++i) {
        if (prefabs[i].name == name) {
            return static_cast<u32>(i);
        }
    }
    return kNone;
}

u32 Blueprint::max_level_entities() const noexcept {
    usize most = 0u;
    for (const Level& level : levels) {
        most = std::max(most, level.entities.size());
    }
    return static_cast<u32>(most);
}

namespace {

template <typename T>
struct Named {
    std::string_view name;
    T value;
};

constexpr Named<Shape> kShapes[] = {
    {"rect", Shape::Rect}, {"circle", Shape::Circle}, {"triangle", Shape::Triangle}, {"diamond", Shape::Diamond}};
constexpr Named<Body> kBodies[] = {
    {"static", Body::Static}, {"kinematic", Body::Kinematic}, {"dynamic", Body::Dynamic}, {"sensor", Body::Sensor}};
constexpr Named<ExitPolicy> kExits[] = {
    {"clamp", ExitPolicy::Clamp}, {"wrap", ExitPolicy::Wrap}, {"destroy", ExitPolicy::Destroy},
    {"lose_life", ExitPolicy::LoseLife}, {"ignore", ExitPolicy::Ignore}};
constexpr Named<u32> kTags[] = {
    {"none", ecs::TAG_NONE}, {"player", ecs::TAG_PLAYER}, {"enemy", ecs::TAG_ENEMY}, {"wall", ecs::TAG_WALL},
    {"projectile", ecs::TAG_PROJECTILE}, {"hazard", ecs::TAG_HAZARD}, {"goal", ecs::TAG_GOAL}};
constexpr Named<Axis> kAxes[] = {{"x", Axis::X}, {"y", Axis::Y}, {"both", Axis::Both}};
constexpr Named<Aim> kAims[] = {
    {"facing", Aim::Facing}, {"left", Aim::Left}, {"right", Aim::Right}, {"up", Aim::Up},
    {"down", Aim::Down}, {"mouse", Aim::Mouse}, {"target", Aim::Target}};
constexpr Named<ControllerType> kControllers[] = {
    {"platformer", ControllerType::Platformer}, {"topdown", ControllerType::TopDown},
    {"vehicle", ControllerType::Vehicle}, {"grid", ControllerType::Grid}};
constexpr Named<u16> kButtons[] = {
    {"left", BUTTON_LEFT}, {"right", BUTTON_RIGHT}, {"up", BUTTON_UP}, {"down", BUTTON_DOWN},
    {"jump", BUTTON_JUMP}, {"fire", BUTTON_FIRE}, {"action", BUTTON_ACTION}};
constexpr Named<u8> kSides[] = {
    {"left", SIDE_LEFT}, {"right", SIDE_RIGHT}, {"top", SIDE_TOP}, {"bottom", SIDE_BOTTOM}, {"any", SIDE_ANY}};
constexpr Named<CompareOp> kOps[] = {
    {"==", CompareOp::Eq}, {"!=", CompareOp::Ne}, {"<", CompareOp::Lt},
    {"<=", CompareOp::Le}, {">", CompareOp::Gt}, {">=", CompareOp::Ge}};
constexpr Named<Anchor> kAnchors[] = {
    {"top_left", Anchor::TopLeft}, {"top", Anchor::Top}, {"top_right", Anchor::TopRight},
    {"center", Anchor::Center}, {"bottom_left", Anchor::BottomLeft}, {"bottom", Anchor::Bottom},
    {"bottom_right", Anchor::BottomRight}};
constexpr Named<u32> kBuiltins[] = {
    {"lives", VAR_LIVES}, {"level", VAR_LEVEL}, {"time", VAR_TIME}, {"time_left", VAR_TIME_LEFT},
    {"health", VAR_HEALTH}};

constexpr Named<audio::Wave> kWaves[] = {
    {"square", audio::Wave::Square}, {"pulse", audio::Wave::Pulse}, {"triangle", audio::Wave::Triangle},
    {"saw", audio::Wave::Saw}, {"sine", audio::Wave::Sine}, {"noise", audio::Wave::Noise}};
constexpr Named<Pose> kPoses[] = {
    {"idle", Pose::Idle}, {"run", Pose::Run}, {"jump", Pose::Jump}, {"fall", Pose::Fall}, {"hurt", Pose::Hurt},
    {"climb", Pose::Climb}, {"shoot", Pose::Shoot}, {"up", Pose::Up}, {"down", Pose::Down}, {"idle_up", Pose::IdleUp},
    {"idle_down", Pose::IdleDown}};
constexpr Named<Cue> kCues[] = {
    {"jump", Cue::Jump}, {"shoot", Cue::Shoot}, {"hurt", Cue::Hurt}, {"destroyed", Cue::Destroyed},
    {"dash", Cue::Dash}, {"land", Cue::Land}};
constexpr Named<Turn> kTurns[] = {{"none", Turn::None}, {"facing", Turn::Facing}};
constexpr Named<CameraMode> kCameras[] = {
    {"follow", CameraMode::Follow}, {"fixed", CameraMode::Fixed}, {"rooms", CameraMode::Rooms},
    {"scroll", CameraMode::Scroll}};
constexpr Named<LayerKind> kLayers[] = {
    {"hills", LayerKind::Hills}, {"mountains", LayerKind::Mountains}, {"city", LayerKind::City},
    {"trees", LayerKind::Trees}, {"clouds", LayerKind::Clouds}};
constexpr Named<ParticleStyle> kParticles[] = {
    {"burst", ParticleStyle::Burst}, {"sparks", ParticleStyle::Sparks}, {"smoke", ParticleStyle::Smoke},
    {"confetti", ParticleStyle::Confetti}};

// Which members each behavior, event and action accepts. '!' marks required ones.
template <typename T>
struct Variant {
    std::string_view name;
    T value;
    std::string_view members;
};

constexpr Variant<BehaviorType> kBehaviors[] = {
    {"patrol", BehaviorType::Patrol, "axis speed range turn_at_edges"},
    {"chase", BehaviorType::Chase, "axis speed radius target pathfinding away sight view_angle"},
    {"path", BehaviorType::Path, "points! speed loop"},
    {"linear", BehaviorType::Linear, "velocity!"},
    {"bounce", BehaviorType::Bounce, "speed direction off"},
    {"shoot", BehaviorType::Shoot, "projectile! speed every aim target radius count spread sight view_angle"},
    {"hop", BehaviorType::Hop, "every height"},
    {"lifetime", BehaviorType::Lifetime, "seconds!"},
};
constexpr Variant<ZoneType> kZones[] = {
    {"ladder", ZoneType::Ladder, ""},
    {"water", ZoneType::Water, ""},
    {"wind", ZoneType::Wind, "speed!"},
};
constexpr Variant<EventType> kEvents[] = {
    {"touch", EventType::Touch, "a! b! side stay"},
    {"touch_end", EventType::TouchEnd, "a! b!"},
    {"timer", EventType::Timer, "every! delay"},
    {"level_start", EventType::LevelStart, ""},
    {"key", EventType::Key, "button!"},
    {"click", EventType::Click, "a"},
    {"destroyed", EventType::Destroyed, "a!"},
    {"leave_bounds", EventType::LeaveBounds, "a!"},
    {"condition", EventType::Condition, ""},
};
constexpr Variant<ActionType> kActions[] = {
    {"destroy", ActionType::Destroy, "target!"},
    {"damage", ActionType::Damage, "target! value"},
    {"heal", ActionType::Heal, "target! value"},
    {"spawn", ActionType::Spawn, "prefab! at! offset velocity"},
    {"become", ActionType::Become, "target! prefab!"},
    {"set_velocity", ActionType::SetVelocity, "target! x y"},
    {"teleport", ActionType::Teleport, "target! to! offset"},
    {"checkpoint", ActionType::Checkpoint, ""},
    {"set_var", ActionType::SetVar, "var! value!"},
    {"add_var", ActionType::AddVar, "var! value!"},
    {"sub_var", ActionType::SubVar, "var! value!"},
    {"mul_var", ActionType::MulVar, "var! value!"},
    {"div_var", ActionType::DivVar, "var! value!"},
    {"message", ActionType::Message, "text! seconds"},
    {"lose_life", ActionType::LoseLife, ""},
    {"win", ActionType::Win, ""},
    {"lose", ActionType::Lose, ""},
    {"next_level", ActionType::NextLevel, ""},
    {"goto_level", ActionType::GotoLevel, "level!"},
    {"restart_level", ActionType::RestartLevel, ""},
    {"push", ActionType::Push, "target! from! speed!"},
    {"wait", ActionType::Wait, "seconds!"},
    {"sound", ActionType::Sound, "sound! volume"},
    {"music", ActionType::Music, "music!"},
    {"particles", ActionType::Particles, "at! style color count"},
    {"shake", ActionType::Shake, "strength seconds"},
    {"flash", ActionType::Flash, "color seconds"},
    {"popup", ActionType::Popup, "text! at! color seconds"},
};

usize edit_distance(std::string_view a, std::string_view b) {
    std::vector<usize> row(b.size() + 1u);
    for (usize j = 0; j <= b.size(); ++j) {
        row[j] = j;
    }
    for (usize i = 1; i <= a.size(); ++i) {
        usize diagonal = row[0];
        row[0] = i;
        for (usize j = 1; j <= b.size(); ++j) {
            const usize above = row[j];
            row[j] = std::min({above + 1u, row[j - 1u] + 1u, diagonal + (a[i - 1u] == b[j - 1u] ? 0u : 1u)});
            diagonal = above;
        }
    }
    return row[b.size()];
}

std::string choices_hint(std::string_view given, const std::vector<std::string_view>& choices) {
    std::string_view best;
    usize best_distance = 3u;
    if (given.size() <= 64u) {
        for (const std::string_view c : choices) {
            const usize d = edit_distance(given, c);
            if (d < best_distance && d < c.size()) {
                best_distance = d;
                best = c;
            }
        }
    }
    std::string hint;
    if (!best.empty()) {
        hint = "did you mean \"" + std::string(best) + "\"? ";
    }
    hint += "allowed: ";
    for (usize i = 0; i < choices.size(); ++i) {
        hint += i > 0u ? ", " : "";
        hint += choices[i];
    }
    return hint;
}

template <typename Table>
std::vector<std::string_view> names_of(const Table& table) {
    std::vector<std::string_view> names;
    for (const auto& entry : table) {
        names.push_back(entry.name);
    }
    return names;
}

std::string pointer_token(std::string_view key) {
    std::string out;
    for (const char c : key) {
        if (c == '~') {
            out += "~0";
        } else if (c == '/') {
            out += "~1";
        } else {
            out.push_back(c);
        }
    }
    return out;
}

std::string join(const std::string& path, std::string_view key) {
    return path + "/" + pointer_token(key);
}

std::string join(const std::string& path, usize index) {
    return path + "/" + std::to_string(index);
}

bool is_valid_name(std::string_view name) noexcept {
    if (name.empty() || name.size() > 32u) {
        return false;
    }
    return std::all_of(name.begin(), name.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_';
    });
}

// ============================================================================
// Compiler
// ============================================================================

class Compiler {
public:
    explicit Compiler(Diagnostics& diagnostics) : diag_(diagnostics) {}

    void run(const json::Value& doc) {
        if (!check_object(doc, "", {"format", "title", "description", "seed", "settings", "vars", "save", "sprites",
                                    "sounds", "music", "prefabs", "levels", "rules", "hud"})) {
            return;
        }
        std::string format;
        if (text(doc, "", "format", format, 40u, true) && format != kBlueprintFormat) {
            error("bad_format", "/format", "unsupported format \"" + format + "\"",
                  "use \"" + std::string(kBlueprintFormat) + "\"");
        }
        text(doc, "", "title", bp_.title, 80u, true);
        text(doc, "", "description", bp_.description, 2000u);
        f64 seed = 1.0;
        if (number(doc, "", "seed", seed, 0.0, 4294967295.0, true)) {
            bp_.seed = static_cast<u64>(seed);
        }

        parse_sounds(doc.find("sounds"));
        parse_music(doc.find("music"));
        parse_sprites(doc.find("sprites"));
        parse_settings(member(doc, "", "settings", true));
        parse_vars(doc.find("vars"));
        parse_save(doc.find("save"));
        parse_prefabs(member(doc, "", "prefabs", true));
        parse_rules(doc.find("rules"));  // Before levels: rules decide which tiles may be merged
        find_mergeable_prefabs();
        parse_levels(member(doc, "", "levels", true));
        parse_hud(doc.find("hud"));
        check_rule_levels();
        if (diag_.ok()) {
            check_playability();
        }
    }

    Blueprint take() { return std::move(bp_); }

private:
    // ------------------------------------------------------------------------
    // Generic readers. Each reports its own problems and returns false if out was not set.
    // ------------------------------------------------------------------------

    void error(std::string code, std::string path, std::string message, std::string hint = {}) {
        diag_.add(Severity::Error, std::move(code), std::move(path), std::move(message), std::move(hint));
    }
    void warn(std::string code, std::string path, std::string message, std::string hint = {}) {
        diag_.add(Severity::Warning, std::move(code), std::move(path), std::move(message), std::move(hint));
    }

    void wrong_type(const std::string& path, std::string_view expected, const json::Value& got) {
        error("wrong_type", path,
              "expected " + std::string(expected) + ", got " + json::type_name(got.type()));
    }

    bool check_object(const json::Value& v, const std::string& path,
                      const std::vector<std::string_view>& allowed) {
        if (!v.is_object()) {
            wrong_type(path, "an object", v);
            return false;
        }
        for (const std::string& key : v.keys()) {
            if (std::find(allowed.begin(), allowed.end(), key) == allowed.end()) {
                error("unknown_member", join(path, key), "unknown member \"" + key + "\"",
                      choices_hint(key, allowed));
            }
        }
        return true;
    }

    const json::Value* member(const json::Value& obj, const std::string& path, std::string_view key,
                              bool required) {
        const json::Value* v = obj.find(key);
        if (v == nullptr && required) {
            error("missing_member", join(path, key), "\"" + std::string(key) + "\" is required");
        }
        return v;
    }

    bool number_value(const json::Value& v, const std::string& path, f64& out, f64 lo, f64 hi, bool whole) {
        if (!v.is_number()) {
            wrong_type(path, "a number", v);
            return false;
        }
        const f64 x = v.as_number();
        if (whole && x != std::floor(x)) {
            error("not_whole", path, "must be a whole number");
            return false;
        }
        if (!(x >= lo && x <= hi)) {
            std::string message = "must be between ";
            json::append_number(message, lo);
            message += " and ";
            json::append_number(message, hi);
            message += ", got ";
            json::append_number(message, x);
            error("out_of_range", path, std::move(message));
            return false;
        }
        out = x;
        return true;
    }

    bool number(const json::Value& obj, const std::string& path, std::string_view key, f64& out, f64 lo,
                f64 hi, bool whole = false, bool required = false) {
        const json::Value* v = member(obj, path, key, required);
        return v != nullptr && number_value(*v, join(path, key), out, lo, hi, whole);
    }

    bool number(const json::Value& obj, const std::string& path, std::string_view key, f32& out, f64 lo,
                f64 hi, bool required = false) {
        f64 x = 0.0;
        if (!number(obj, path, key, x, lo, hi, false, required)) {
            return false;
        }
        out = static_cast<f32>(x);
        return true;
    }

    bool integer(const json::Value& obj, const std::string& path, std::string_view key, i32& out, i32 lo,
                 i32 hi, bool required = false) {
        f64 x = 0.0;
        if (!number(obj, path, key, x, static_cast<f64>(lo), static_cast<f64>(hi), true, required)) {
            return false;
        }
        out = static_cast<i32>(x);
        return true;
    }

    // Reads seconds and stores ticks.
    bool seconds(const json::Value& obj, const std::string& path, std::string_view key, u32& ticks, f64 lo,
                 f64 hi, bool required = false) {
        f64 x = 0.0;
        if (!number(obj, path, key, x, lo, hi, false, required)) {
            return false;
        }
        ticks = static_cast<u32>(std::floor(x * static_cast<f64>(kTicksPerSecond) + 0.5));
        if (lo > 0.0) {
            ticks = std::max(ticks, 1u);
        }
        return true;
    }

    bool boolean(const json::Value& obj, const std::string& path, std::string_view key, bool& out) {
        const json::Value* v = obj.find(key);
        if (v == nullptr) {
            return false;
        }
        if (!v->is_bool()) {
            wrong_type(join(path, key), "true or false", *v);
            return false;
        }
        out = v->as_bool();
        return true;
    }

    bool text(const json::Value& obj, const std::string& path, std::string_view key, std::string& out,
              usize max_bytes, bool required = false) {
        const json::Value* v = member(obj, path, key, required);
        if (v == nullptr) {
            return false;
        }
        if (!v->is_string()) {
            wrong_type(join(path, key), "a string", *v);
            return false;
        }
        if (v->as_string().size() > max_bytes) {
            error("too_long", join(path, key), "text is longer than " + std::to_string(max_bytes) + " bytes");
            return false;
        }
        if (required && v->as_string().empty()) {
            error("empty_text", join(path, key), "must not be empty");
            return false;
        }
        out = v->as_string();
        return true;
    }

    template <typename Table, typename T>
    bool choice_value(const json::Value& v, const std::string& path, const Table& table, T& out) {
        if (!v.is_string()) {
            wrong_type(path, "a string", v);
            return false;
        }
        for (const auto& entry : table) {
            if (entry.name == v.as_string()) {
                out = entry.value;
                return true;
            }
        }
        error("unknown_value", path, "unknown value \"" + v.as_string() + "\"",
              choices_hint(v.as_string(), names_of(table)));
        return false;
    }

    template <typename Table, typename T>
    bool choice(const json::Value& obj, const std::string& path, std::string_view key, const Table& table,
                T& out, bool required = false) {
        const json::Value* v = member(obj, path, key, required);
        return v != nullptr && choice_value(*v, join(path, key), table, out);
    }

    bool numbers(const json::Value& v, const std::string& path, std::span<f32> out, f64 lo, f64 hi) {
        if (!v.is_array() || v.size() != out.size()) {
            error("wrong_type", path, "expected an array of " + std::to_string(out.size()) + " numbers");
            return false;
        }
        bool ok = true;
        for (usize i = 0; i < out.size(); ++i) {
            f64 x = 0.0;
            if (number_value(v[i], join(path, i), x, lo, hi, false)) {
                out[i] = static_cast<f32>(x);
            } else {
                ok = false;
            }
        }
        return ok;
    }

    bool vec2(const json::Value& obj, const std::string& path, std::string_view key, Vec2& out, f64 lo, f64 hi,
              bool required = false) {
        const json::Value* v = member(obj, path, key, required);
        f32 xy[2]{};
        if (v == nullptr || !numbers(*v, join(path, key), xy, lo, hi)) {
            return false;
        }
        out = {xy[0], xy[1]};
        return true;
    }

    bool size_member(const json::Value& obj, const std::string& path, Vec2& half) {
        Vec2 size{};
        if (!vec2(obj, path, "size", size, 0.05, 512.0)) {
            return false;
        }
        half = {size.x * 0.5f, size.y * 0.5f};
        return true;
    }

    bool color(const json::Value& obj, const std::string& path, std::string_view key, observer::Color& out) {
        const json::Value* v = obj.find(key);
        return v != nullptr && color_value(*v, join(path, key), out);
    }

    bool color_value(const json::Value& value, const std::string& path, observer::Color& out) {
        const json::Value* v = &value;
        const auto nibble = [](char c) noexcept -> i32 {
            if (c >= '0' && c <= '9') {
                return c - '0';
            }
            if (c >= 'a' && c <= 'f') {
                return c - 'a' + 10;
            }
            return (c >= 'A' && c <= 'F') ? c - 'A' + 10 : -1;
        };
        const std::string& s = v->as_string();
        bool ok = v->is_string() && s.size() == 7u && s[0] == '#';
        i32 n[6]{};
        for (usize i = 0; ok && i < 6u; ++i) {
            n[i] = nibble(s[i + 1u]);
            ok = n[i] >= 0;
        }
        if (!ok) {
            error("bad_color", path, "expected a color such as \"#4ec9ff\"");
            return false;
        }
        out = observer::Color{static_cast<u8>(n[0] * 16 + n[1]), static_cast<u8>(n[2] * 16 + n[3]),
                              static_cast<u8>(n[4] * 16 + n[5])};
        return true;
    }

    // Finds the variant named by obj[key] and checks that only its members are present.
    template <typename T, usize N>
    const Variant<T>* variant(const json::Value& obj, const std::string& path, std::string_view key,
                              const Variant<T> (&table)[N], std::string_view kind) {
        if (!obj.is_object()) {
            wrong_type(path, "an object", obj);
            return nullptr;
        }
        const Variant<T>* found = nullptr;
        T value{};
        if (!choice(obj, path, key, table, value, true)) {
            return nullptr;
        }
        for (const auto& entry : table) {
            if (entry.name == obj.string_at(key)) {
                found = &entry;
            }
        }
        std::vector<std::string_view> allowed{key};
        std::string_view rest = found->members;
        bool complete = true;
        while (!rest.empty()) {
            const usize space = std::min(rest.find(' '), rest.size());
            std::string_view name = rest.substr(0, space);
            rest.remove_prefix(std::min(space + 1u, rest.size()));
            if (name.back() == '!') {
                name.remove_suffix(1u);
                if (obj.find(name) == nullptr) {
                    error("missing_member", join(path, name),
                          std::string(kind) + " \"" + std::string(found->name) + "\" requires \"" +
                              std::string(name) + "\"");
                    complete = false;
                }
            }
            allowed.push_back(name);
        }
        return (check_object(obj, path, allowed) && complete) ? found : nullptr;
    }

    // ------------------------------------------------------------------------
    // References
    // ------------------------------------------------------------------------

    std::vector<std::string_view> prefab_names() const {
        std::vector<std::string_view> names;
        for (const Prefab& p : bp_.prefabs) {
            names.push_back(p.name);
        }
        return names;
    }

    bool prefab_value(const json::Value& v, const std::string& path, u32& out) {
        if (!v.is_string()) {
            wrong_type(path, "the name of a prefab", v);
            return false;
        }
        const u32 index = bp_.find_prefab(v.as_string());
        if (index == kNone) {
            error("unknown_prefab", path, "there is no prefab named \"" + v.as_string() + "\"",
                  choices_hint(v.as_string(), prefab_names()));
            return false;
        }
        used_prefabs_ |= 1ULL << index;
        out = index;
        return true;
    }

    // "coin", "tag:enemy", "any", or an array of those -> prefab mask
    bool selector_value(const json::Value& v, const std::string& path, u64& out) {
        if (v.is_array()) {
            if (v.size() == 0u) {
                error("empty_selector", path, "the list must not be empty");
                return false;
            }
            u64 all = 0u;
            for (usize i = 0; i < v.size(); ++i) {
                u64 one = 0u;
                if (v[i].is_array() || !selector_value(v[i], join(path, i), one)) {
                    if (v[i].is_array()) {
                        wrong_type(join(path, i), "a string", v[i]);
                    }
                    return false;
                }
                all |= one;
            }
            out = all;
            return true;
        }
        if (!v.is_string()) {
            wrong_type(path, "a prefab name, \"tag:...\", \"any\", or a list of those", v);
            return false;
        }
        const std::string& s = v.as_string();
        if (s == "any") {
            out = bp_.prefabs.size() >= 64u ? ~0ULL : ((1ULL << bp_.prefabs.size()) - 1ULL);
            return true;
        }
        if (s.rfind("tag:", 0) == 0) {
            u32 tag = 0u;
            if (!choice_value(json::Value::make_string(s.substr(4)), path, kTags, tag)) {
                return false;
            }
            u64 mask = 0u;
            for (usize i = 0; i < bp_.prefabs.size(); ++i) {
                mask |= bp_.prefabs[i].tag == tag ? (1ULL << i) : 0ULL;
            }
            if (mask == 0u) {
                error("empty_selector", path, "no prefab has the tag \"" + s.substr(4) + "\"");
                return false;
            }
            out = mask;
            return true;
        }
        const u32 index = bp_.find_prefab(s);
        if (index != kNone) {
            out = 1ULL << index;
            return true;
        }
        const bool is_tag = std::any_of(std::begin(kTags), std::end(kTags),
                                        [&](const auto& t) { return t.name == s; });
        error("unknown_prefab", path, "there is no prefab named \"" + s + "\"",
              is_tag ? "write \"tag:" + s + "\" to select by tag" : choices_hint(s, prefab_names()));
        return false;
    }

    bool selector(const json::Value& obj, const std::string& path, std::string_view key, u64& out) {
        const json::Value* v = obj.find(key);
        return v != nullptr && selector_value(*v, join(path, key), out);
    }

    bool variable(const json::Value& obj, const std::string& path, std::string_view key, u32& out,
                  bool for_writing) {
        const json::Value* v = obj.find(key);
        if (v == nullptr) {
            return false;
        }
        if (!v->is_string()) {
            wrong_type(join(path, key), "the name of a variable", *v);
            return false;
        }
        if (find_variable(v->as_string(), out)) {
            if (for_writing && out >= kMaxVars && out != VAR_LIVES) {
                error("read_only_variable", join(path, key),
                      "the built-in variable \"" + v->as_string() + "\" cannot be changed");
                return false;
            }
            return true;
        }
        error("unknown_variable", join(path, key), "there is no variable named \"" + v->as_string() + "\"",
              "declare it in \"vars\"; " + choices_hint(v->as_string(), variable_names()));
        return false;
    }

    std::vector<std::string_view> variable_names() const {
        std::vector<std::string_view> names(bp_.var_names.begin(), bp_.var_names.end());
        for (const auto& b : kBuiltins) {
            names.push_back(b.name);
        }
        return names;
    }

    bool find_variable(std::string_view name, u32& out) const noexcept {
        for (usize i = 0; i < bp_.var_names.size(); ++i) {
            if (bp_.var_names[i] == name) {
                out = static_cast<u32>(i);
                return true;
            }
        }
        for (const auto& b : kBuiltins) {
            if (b.name == name) {
                out = b.value;
                return true;
            }
        }
        return false;
    }

    // Checks the {name} placeholders and stores the text.
    bool template_text(const json::Value& obj, const std::string& path, std::string_view key, u32& out) {
        std::string s;
        if (!text(obj, path, key, s, 160u, true)) {
            return false;
        }
        for (usize open = s.find('{'); open != std::string::npos; open = s.find('{', open + 1u)) {
            const usize close = s.find('}', open);
            const std::string name = s.substr(open + 1u, close == std::string::npos ? close : close - open - 1u);
            u32 ignored = 0u;
            if (close == std::string::npos || !find_variable(name, ignored)) {
                error("unknown_variable", join(path, key), "\"{" + name + "}\" does not name a variable",
                      choices_hint(name, variable_names()));
                return false;
            }
        }
        out = static_cast<u32>(bp_.texts.size());
        bp_.texts.push_back(std::move(s));
        return true;
    }

    // ------------------------------------------------------------------------
    // Sections
    // ------------------------------------------------------------------------

    void parse_settings(const json::Value* v) {
        const std::string path = "/settings";
        if (v == nullptr || !check_object(*v, path, {"view", "gravity", "view_size", "background", "lives",
                                                     "time_limit", "on_death", "win_text", "lose_text",
                                                     "camera", "music", "default_effects", "continue"})) {
            return;
        }
        constexpr Named<bool> kViews[] = {{"side", true}, {"top", false}};
        constexpr Named<bool> kDeaths[] = {{"respawn", false}, {"restart_level", true}};
        choice(*v, path, "view", kViews, bp_.side_view, true);
        bp_.gravity = bp_.side_view ? 30.0f : 0.0f;
        number(*v, path, "gravity", bp_.gravity, 0.0, 200.0);
        if (!bp_.side_view && bp_.gravity > 0.0f) {
            error("gravity_in_top_view", "/settings/gravity", "a top view has no gravity",
                  "remove it or use \"view\": \"side\"");
        }
        vec2(*v, path, "view_size", bp_.view_size, 8.0, 200.0);
        background(*v, path, background_);
        camera(*v, path, camera_);
        music(*v, path, "music", music_);
        boolean(*v, path, "default_effects", bp_.default_effects);
        boolean(*v, path, "continue", bp_.continues);
        if (bp_.default_effects) {
            bp_.win_sound = default_sound("win");
            bp_.lose_sound = default_sound("lose");
            bp_.level_sound = default_sound("levelup");
            bp_.checkpoint_sound = default_sound("checkpoint");
        }
        integer(*v, path, "lives", bp_.lives, 1, 99);
        seconds(*v, path, "time_limit", bp_.time_limit_ticks, 0.0, 3600.0);
        choice(*v, path, "on_death", kDeaths, bp_.restart_on_death);
        text(*v, path, "win_text", bp_.win_text, 120u);
        text(*v, path, "lose_text", bp_.lose_text, 120u);
    }

    // ------------------------------------------------------------------------
    // Pictures and sounds
    // ------------------------------------------------------------------------

    // Goes through the members of an object of named things.
    template <typename Fn>
    void named_members(const json::Value* v, const std::string& path, usize most, Fn&& fn) {
        if (v == nullptr) {
            return;
        }
        if (!v->is_object()) {
            wrong_type(path, "an object", *v);
            return;
        }
        if (v->size() > most) {
            error("too_many", path, "at most " + std::to_string(most) + " are allowed");
            return;
        }
        for (usize i = 0; i < v->size(); ++i) {
            const std::string& name = v->keys()[i];
            const std::string at = join(path, name);
            if (!is_valid_name(name)) {
                error("bad_name", at, "names use a-z, 0-9 and _ (at most 32 characters)");
            } else if (name == "none") {
                error("reserved_name", at, "\"none\" means silence");
            }
            fn(name, (*v)[i], at);
        }
    }

    void notes(const json::Value& v, const std::string& path, std::vector<audio::Note>& out) {
        const json::Value* text = member(v, path, "notes", true);
        if (text == nullptr) {
            return;
        }
        std::string problem;
        if (!text->is_string()) {
            wrong_type(join(path, "notes"), "a string such as \"C4 E4:2 -\"", *text);
        } else if (!audio::parse_notes(text->as_string(), out, problem)) {
            error("bad_notes", join(path, "notes"), problem,
                  "a note is a letter, # or b if needed, and an octave, such as G#4; \"-\" is a rest; \":2\" makes it 2 steps long");
        }
    }

    void parse_sounds(const json::Value* v) {
        named_members(v, "/sounds", 32u, [&](const std::string& name, const json::Value& item, const std::string& path) {
            audio::Sound s{};
            s.name = name;
            if (check_object(item, path, {"wave", "notes", "step", "slide", "vibrato", "fade", "volume"})) {
                choice(item, path, "wave", kWaves, s.wave);
                notes(item, path, s.notes);
                number(item, path, "step", s.step_seconds, 0.01, 2.0);
                number(item, path, "slide", s.slide, -48.0, 48.0);
                number(item, path, "vibrato", s.vibrato, 0.0, 12.0);
                number(item, path, "fade", s.fade, 0.0, 1.0);
                number(item, path, "volume", s.volume, 0.0, 1.0);
                u64 steps = 0u;
                for (const audio::Note& n : s.notes) {
                    steps += n.steps;
                }
                if (static_cast<f64>(steps) * static_cast<f64>(s.step_seconds) > 10.0) {
                    error("too_long", path, "a sound can last 10 seconds at most", "use \"music\" for longer pieces");
                }
            }
            bp_.sounds.push_back(std::move(s));
        });
    }

    void parse_music(const json::Value* v) {
        named_members(v, "/music", kMaxMusic - 5u, [&](const std::string& name, const json::Value& item, const std::string& path) {
            audio::Music m{};
            m.name = name;
            if (check_object(item, path, {"tempo", "loop", "tracks"})) {
                number(item, path, "tempo", m.tempo, 20.0, 400.0);
                boolean(item, path, "loop", m.loop);
                const std::string list = join(path, "tracks");
                const json::Value* tracks = member(item, path, "tracks", true);
                if (tracks != nullptr && (!tracks->is_array() || tracks->size() == 0u || tracks->size() > audio::kMaxTracks)) {
                    error("wrong_type", list, "expected a list of 1 to " + std::to_string(audio::kMaxTracks) + " tracks");
                } else if (tracks != nullptr) {
                    for (usize i = 0; i < tracks->size(); ++i) {
                        const std::string at = join(list, i);
                        audio::Track t{};
                        if (check_object((*tracks)[i], at, {"wave", "volume", "notes"})) {
                            choice((*tracks)[i], at, "wave", kWaves, t.wave);
                            number((*tracks)[i], at, "volume", t.volume, 0.0, 1.0);
                            notes((*tracks)[i], at, t.notes);
                        }
                        m.tracks.push_back(std::move(t));
                    }
                }
            }
            bp_.music.push_back(std::move(m));
        });
    }

    // Finds an own thing by name, or takes over a built-in one.
    template <typename T>
    static u32 find_or_add(std::vector<T>& own, std::span<const T> builtin, std::string_view name) {
        for (usize i = 0; i < own.size(); ++i) {
            if (own[i].name == name) {
                return static_cast<u32>(i);
            }
        }
        for (const T& b : builtin) {
            if (b.name == name) {
                own.push_back(b);
                return static_cast<u32>(own.size() - 1u);
            }
        }
        return kNone;
    }

    template <typename T>
    static std::vector<std::string_view> names_with(const std::vector<T>& own, std::span<const T> builtin) {
        std::vector<std::string_view> names{"none"};
        for (const T& x : own) {
            names.push_back(x.name);
        }
        for (const T& x : builtin) {
            if (std::find(names.begin(), names.end(), x.name) == names.end()) {
                names.push_back(x.name);
            }
        }
        return names;
    }

    u32 default_sound(std::string_view name) { return find_or_add(bp_.sounds, audio::builtin_sounds(), name); }

    bool sound_value(const json::Value& v, const std::string& path, u32& out) {
        if (!v.is_string()) {
            wrong_type(path, "the name of a sound", v);
            return false;
        }
        out = v.as_string() == "none" ? kNone : default_sound(v.as_string());
        if (out == kNone && v.as_string() != "none") {
            error("unknown_sound", path, "there is no sound named \"" + v.as_string() + "\"",
                  choices_hint(v.as_string(), names_with(bp_.sounds, audio::builtin_sounds())));
            return false;
        }
        return true;
    }

    bool music(const json::Value& obj, const std::string& path, std::string_view key, u32& out) {
        const json::Value* v = obj.find(key);
        if (v == nullptr) {
            return false;
        }
        const std::string at = join(path, key);
        if (!v->is_string()) {
            wrong_type(at, "the name of a piece of music", *v);
            return false;
        }
        out = v->as_string() == "none" ? kNone : find_or_add(bp_.music, audio::builtin_music(), v->as_string());
        if (out == kNone && v->as_string() != "none") {
            error("unknown_music", at, "there is no music named \"" + v->as_string() + "\"",
                  choices_hint(v->as_string(), names_with(bp_.music, audio::builtin_music())));
            return false;
        }
        return true;
    }

    void parse_sprites(const json::Value* v) {
        named_members(v, "/sprites", kMaxSprites, [&](const std::string& name, const json::Value& item, const std::string& path) {
            Sprite s{};
            s.name = name;
            if (check_object(item, path, {"colors", "frames", "animations", "fps"})) {
                number(item, path, "fps", s.fps, 0.1, 60.0);
                parse_frames(item, path, s);
                parse_animations(item.find("animations"), join(path, "animations"), s);
            }
            bp_.sprites.push_back(std::move(s));
        });
    }

    void parse_frames(const json::Value& v, const std::string& path, Sprite& s) {
        u8 index_of[128]{};
        const json::Value* colors = member(v, path, "colors", true);
        const json::Value* frames = member(v, path, "frames", true);
        if (colors == nullptr || frames == nullptr) {
            return;
        }
        const std::string colors_path = join(path, "colors");
        if (!colors->is_object() || colors->size() == 0u || colors->size() > 64u) {
            error("wrong_type", colors_path, "expected an object with 1 to 64 colors, such as {\"a\": \"#ff8800\"}");
            return;
        }
        for (usize i = 0; i < colors->size(); ++i) {
            const std::string& key = colors->keys()[i];
            const std::string at = join(colors_path, key);
            observer::Color c{};
            if (key.size() != 1u || key[0] <= ' ' || key[0] > '~' || key == ".") {
                error("bad_legend", at, "color keys are single ASCII characters other than '.' and space");
                continue;
            }
            color_value((*colors)[i], at, c);
            s.palette.push_back(c);
            index_of[static_cast<u8>(key[0])] = static_cast<u8>(s.palette.size());
        }
        const std::string frames_path = join(path, "frames");
        const std::string shape = "expected a list of 1 to " + std::to_string(kMaxFrames) +
                                  " frames, each a list of strings (rows of pixels, the first is the top)";
        if (!frames->is_array() || frames->size() == 0u || frames->size() > kMaxFrames) {
            error("wrong_type", frames_path, shape);
            return;
        }
        usize width = 0u;
        const usize height = (*frames)[0].is_array() ? (*frames)[0].size() : 0u;
        for (usize f = 0; f < frames->size(); ++f) {
            const json::Value& rows = (*frames)[f];
            if (!rows.is_array() || rows.size() == 0u || rows.size() > kMaxSpriteSize) {
                error("wrong_type", join(frames_path, f), "expected a list of 1 to " + std::to_string(kMaxSpriteSize) + " strings",
                      "also a single frame is a list inside the list \"frames\"");
                return;
            }
            if (rows.size() != height) {
                error("frame_size", join(frames_path, f), "all frames must have the same height; this one has " +
                                                              std::to_string(rows.size()) + " rows, the first " + std::to_string(height));
                return;
            }
            for (usize r = 0; r < height; ++r) {
                if (!rows[r].is_string() || rows[r].as_string().size() > kMaxSpriteSize) {
                    error("wrong_type", join(join(frames_path, f), r),
                          "expected a string of at most " + std::to_string(kMaxSpriteSize) + " characters");
                    return;
                }
                width = std::max(width, rows[r].as_string().size());
            }
        }
        if (width == 0u) {
            error("wrong_type", frames_path, "the rows are empty");
            return;
        }
        s.width = static_cast<u32>(width);
        s.height = static_cast<u32>(height);
        s.frame_count = static_cast<u32>(frames->size());
        s.pixels.assign(width * height * frames->size(), 0u);
        for (usize f = 0; f < frames->size(); ++f) {
            for (usize r = 0; r < height; ++r) {
                const std::string& row = (*frames)[f][r].as_string();
                for (usize c = 0; c < row.size(); ++c) {
                    const u8 code = static_cast<u8>(row[c]);
                    if (code == '.' || code == ' ') {
                        continue;
                    }
                    if (code >= 128u || index_of[code] == 0u) {
                        error("unknown_color", join(join(frames_path, f), r),
                              "column " + std::to_string(c) + ": the character is not in \"colors\"",
                              "use '.' for transparent pixels");
                        break;
                    }
                    s.pixels[(f * height + r) * width + c] = index_of[code];
                }
            }
        }
    }

    void parse_animations(const json::Value* v, const std::string& path, Sprite& s) {
        if (v != nullptr && check_object(*v, path, names_of(kPoses))) {
            for (const auto& pose : kPoses) {
                const json::Value* list = v->find(pose.name);
                if (list == nullptr) {
                    continue;
                }
                const std::string at = join(path, pose.name);
                if (!list->is_array() || list->size() == 0u || list->size() > 64u) {
                    error("wrong_type", at, "expected a list of frame numbers such as [0, 1] (0 = first frame)");
                    continue;
                }
                for (usize i = 0; i < list->size(); ++i) {
                    f64 n = 0.0;
                    if (number_value((*list)[i], join(at, i), n, 0.0, static_cast<f64>(std::max(s.frame_count, 1u) - 1u), true)) {
                        s.poses[static_cast<usize>(pose.value)].push_back(static_cast<u8>(n));
                    }
                }
            }
        }
        // Without animations all frames play in a circle.
        std::vector<u8>& idle = s.poses[static_cast<usize>(Pose::Idle)];
        if (idle.empty()) {
            const std::vector<u8>& run = s.poses[static_cast<usize>(Pose::Run)];
            const bool still = v != nullptr;  // Others are given: stand on their first frame
            idle.resize(still ? 1u : std::max(s.frame_count, 1u));
            for (usize i = 0; i < idle.size(); ++i) {
                idle[i] = still && !run.empty() ? run[0] : static_cast<u8>(i);
            }
        }
    }

    // A color, or {"top": ..., "bottom": ..., "stars": 80, "layers": [...]}
    void background(const json::Value& obj, const std::string& parent, Background& out) {
        const json::Value* v = obj.find("background");
        const std::string path = join(parent, "background");
        if (v == nullptr) {
            return;
        }
        if (v->is_string()) {
            out = Background{};
            if (color_value(*v, path, out.top)) {
                out.bottom = out.top;
            }
            return;
        }
        if (!v->is_object()) {
            wrong_type(path, "a color or an object", *v);
            return;
        }
        if (!check_object(*v, path, {"top", "bottom", "stars", "layers"})) {
            return;
        }
        out = Background{};
        if (color(*v, path, "top", out.top)) {
            out.bottom = out.top;
        }
        color(*v, path, "bottom", out.bottom);
        i32 stars = 0;
        integer(*v, path, "stars", stars, 0, 400);
        out.stars = static_cast<u32>(std::max(stars, 0));
        const json::Value* layers = v->find("layers");
        if (layers == nullptr) {
            return;
        }
        const std::string list = join(path, "layers");
        if (!layers->is_array() || layers->size() > kMaxBackLayers) {
            error("wrong_type", list, "expected a list of at most " + std::to_string(kMaxBackLayers) + " layers, back to front");
            return;
        }
        for (usize i = 0; i < layers->size(); ++i) {
            const std::string at = join(list, i);
            BackLayer layer{};
            if (check_object((*layers)[i], at, {"kind", "color", "height", "parallax"})) {
                choice((*layers)[i], at, "kind", kLayers, layer.kind, true);
                color((*layers)[i], at, "color", layer.color);
                number((*layers)[i], at, "height", layer.height, 0.05, 1.0);
                number((*layers)[i], at, "parallax", layer.parallax, 0.0, 1.0);
            }
            out.layers.push_back(layer);
        }
    }

    void camera(const json::Value& obj, const std::string& parent, CameraSettings& out) {
        const json::Value* v = obj.find("camera");
        const std::string path = join(parent, "camera");
        if (v == nullptr || !check_object(*v, path, {"mode", "speed"})) {
            return;
        }
        out = CameraSettings{};
        choice(*v, path, "mode", kCameras, out.mode, true);
        vec2(*v, path, "speed", out.speed, -30.0, 30.0);
        if ((out.mode == CameraMode::Scroll) != (v->find("speed") != nullptr)) {
            error("camera_speed", path, "\"speed\": [x, y] belongs to the mode \"scroll\" and is required there");
        }
    }

    void parse_save(const json::Value* v) {
        if (v == nullptr) {
            return;
        }
        if (!v->is_array()) {
            wrong_type("/save", "a list of variable names", *v);
            return;
        }
        for (usize i = 0; i < v->size(); ++i) {
            const std::string path = join("/save", i);
            const auto it = (*v)[i].is_string() ? std::find(bp_.var_names.begin(), bp_.var_names.end(), (*v)[i].as_string())
                                                : bp_.var_names.end();
            if (it == bp_.var_names.end()) {
                error("unknown_variable", path, "expected the name of one of your variables",
                      "declare it in \"vars\"; built-in ones cannot be saved");
                continue;
            }
            bp_.saved_vars |= 1u << static_cast<u32>(it - bp_.var_names.begin());
        }
    }

    void parse_vars(const json::Value* v) {
        if (v == nullptr) {
            return;
        }
        if (!v->is_object()) {
            wrong_type("/vars", "an object", *v);
            return;
        }
        if (v->size() > kMaxVars) {
            error("too_many", "/vars", "at most " + std::to_string(kMaxVars) + " variables are allowed");
            return;
        }
        for (usize i = 0; i < v->size(); ++i) {
            const std::string& name = v->keys()[i];
            const std::string path = join("/vars", name);
            u32 existing = 0u;
            if (!is_valid_name(name)) {
                error("bad_name", path, "names use a-z, 0-9 and _ (at most 32 characters)");
            } else if (find_variable(name, existing)) {
                error("reserved_name", path, "\"" + name + "\" is a built-in variable",
                      "do not declare it; use it directly");
            }
            f64 x = 0.0;
            number_value((*v)[i], path, x, -1e9, 1e9, true);
            bp_.var_names.push_back(name);
            bp_.var_values.push_back(static_cast<i32>(x));
        }
    }

    void parse_prefabs(const json::Value* v) {
        if (v == nullptr) {
            return;
        }
        if (!v->is_object() || v->size() == 0u) {
            error("wrong_type", "/prefabs", "expected an object with at least one prefab");
            return;
        }
        if (v->size() > kMaxPrefabs) {
            error("too_many", "/prefabs", "at most " + std::to_string(kMaxPrefabs) + " prefabs are allowed");
            return;
        }
        // Names first: prefabs may refer to each other. Tags too, for "tag:" selectors.
        for (usize i = 0; i < v->size(); ++i) {
            Prefab p{};
            p.name = v->keys()[i];
            const std::string path = join("/prefabs", p.name);
            if (!is_valid_name(p.name)) {
                error("bad_name", path, "names use a-z, 0-9 and _ (at most 32 characters)");
            } else if (p.name == "a" || p.name == "b" || p.name == "any") {
                error("reserved_name", path, "\"" + p.name + "\" has a special meaning in rules");
            }
            const json::Value& item = (*v)[i];
            const bool has_controller = item.find("controller") != nullptr;
            p.tag = has_controller ? static_cast<u32>(ecs::TAG_PLAYER) : static_cast<u32>(ecs::TAG_NONE);
            if (item.is_object() && choice(item, path, "tag", kTags, p.tag) &&
                (p.tag == ecs::TAG_PLAYER) != has_controller) {
                error("player_needs_controller", join(path, "tag"),
                      "exactly the prefabs with a \"controller\" have the tag \"player\"");
            }
            if (has_controller) {
                bp_.player_mask |= 1ULL << i;
            }
            bp_.prefabs.push_back(std::move(p));
        }
        for (usize i = 0; i < v->size(); ++i) {
            parse_prefab((*v)[i], join("/prefabs", v->keys()[i]), bp_.prefabs[i]);
        }
    }

    void parse_prefab(const json::Value& v, const std::string& path, Prefab& p) {
        if (!check_object(v, path, {"tag", "size", "shape", "color", "body", "one_way", "visible",
                                    "destroy_on_solid", "health", "invulnerable", "gravity_scale", "bounciness",
                                    "on_exit", "controller", "weapon", "behaviors", "sprite", "sprite_scale",
                                    "rotate", "spin", "zone", "friction", "conveyor", "spring", "sounds",
                                    "text", "text_color", "text_size", "text_at", "health_bar"})) {
            return;
        }
        const bool is_player = v.find("controller") != nullptr;
        const observer::Color tag_color = observer::SoftwareRenderer::tag_color(p.tag);
        p.color = tag_color;
        p.body = is_player ? Body::Kinematic : Body::Static;
        size_member(v, path, p.half);
        choice(v, path, "shape", kShapes, p.shape);
        color(v, path, "color", p.color);
        choice(v, path, "body", kBodies, p.body);
        boolean(v, path, "one_way", p.one_way);
        boolean(v, path, "visible", p.visible);
        boolean(v, path, "destroy_on_solid", p.destroy_on_solid);
        integer(v, path, "health", p.health, 1, 100000);
        p.invulnerable_ticks = is_player ? 60u : 0u;
        seconds(v, path, "invulnerable", p.invulnerable_ticks, 0.0, 60.0);
        p.gravity_scale = p.body == Body::Sensor ? 0.0f : 1.0f;
        number(v, path, "gravity_scale", p.gravity_scale, -4.0, 4.0);
        number(v, path, "bounciness", p.bounciness, 0.0, 1.0);
        p.on_exit = !is_player ? ExitPolicy::Destroy
                               : (bp_.side_view ? ExitPolicy::LoseLife : ExitPolicy::Clamp);
        choice(v, path, "on_exit", kExits, p.on_exit);

        if (p.one_way && p.body != Body::Static) {
            error("one_way_not_static", join(path, "one_way"), "only static bodies can be one-way platforms");
        }
        if (p.one_way && !bp_.side_view) {
            error("one_way_in_top_view", join(path, "one_way"), "one-way platforms need a side view");
        }
        if (is_player && p.body != Body::Kinematic) {
            error("player_not_kinematic", join(path, "body"), "a prefab with a controller must be kinematic");
        }
        if (p.on_exit == ExitPolicy::LoseLife && !is_player) {
            error("exit_not_player", join(path, "on_exit"), "\"lose_life\" is for the player",
                  "use a leave_bounds rule for other prefabs");
        }

        if (const json::Value* c = v.find("controller")) {
            parse_controller(*c, join(path, "controller"), p.controller);
        }
        if (const json::Value* w = v.find("weapon")) {
            parse_weapon(*w, join(path, "weapon"), p.weapon);
            if (!is_player) {
                error("weapon_without_controller", join(path, "weapon"), "weapons are fired by the player",
                      "use the behavior \"shoot\" for others");
            }
        }
        parse_look_and_feel(v, path, p);
        parse_label(v, path, p);
        if (const json::Value* b = v.find("behaviors")) {
            const std::string list_path = join(path, "behaviors");
            if (!b->is_array()) {
                wrong_type(list_path, "an array", *b);
            } else if (b->size() > kMaxBehaviors) {
                error("too_many", list_path, "at most " + std::to_string(kMaxBehaviors) + " behaviors are allowed");
            } else {
                for (usize i = 0; i < b->size(); ++i) {
                    parse_behavior((*b)[i], join(list_path, i), p);
                }
            }
        }
        parse_cues(v.find("sounds"), join(path, "sounds"), p);
    }

    void parse_label(const json::Value& v, const std::string& path, Prefab& p) {
        constexpr Named<bool> kPlaces[] = {{"center", false}, {"above", true}};
        if (v.find("text") != nullptr) {
            template_text(v, path, "text", p.text);
        }
        color(v, path, "text_color", p.text_color);
        i32 scale = 1;
        if (integer(v, path, "text_size", scale, 1, 4)) {
            p.text_scale = static_cast<u32>(scale);
        }
        choice(v, path, "text_at", kPlaces, p.text_above);
        boolean(v, path, "health_bar", p.health_bar);
    }

    void parse_look_and_feel(const json::Value& v, const std::string& path, Prefab& p) {
        if (const json::Value* s = v.find("sprite")) {
            const std::string at = join(path, "sprite");
            if (!s->is_string()) {
                wrong_type(at, "the name of a sprite", *s);
            } else {
                std::vector<std::string_view> names;
                for (usize i = 0; i < bp_.sprites.size(); ++i) {
                    names.push_back(bp_.sprites[i].name);
                    p.sprite = bp_.sprites[i].name == s->as_string() ? static_cast<u32>(i) : p.sprite;
                }
                if (p.sprite == kNone) {
                    error("unknown_sprite", at, "there is no sprite named \"" + s->as_string() + "\"",
                          names.empty() ? "declare it in \"sprites\"" : choices_hint(s->as_string(), names));
                }
            }
        }
        number(v, path, "sprite_scale", p.sprite_scale, 0.1, 8.0);
        choice(v, path, "rotate", kTurns, p.turn);
        if (p.controller.type == ControllerType::Vehicle && v.find("rotate") == nullptr && v.find("spin") == nullptr) {
            p.turn = Turn::Facing;
        }
        if (number(v, path, "spin", p.spin, -3600.0, 3600.0) && p.spin != 0.0f) {
            if (p.turn == Turn::Facing) {
                error("rotate_and_spin", join(path, "spin"), "a prefab cannot both spin and turn to where it is facing");
            }
            p.turn = Turn::Spin;
        }
        if (const json::Value* z = v.find("zone")) {
            const std::string at = join(path, "zone");
            if (const auto* kind = variant(*z, at, "type", kZones, "zone")) {
                p.zone.type = kind->value;
                vec2(*z, at, "speed", p.zone.speed, -40.0, 40.0);
                if (p.body != Body::Sensor) {
                    error("zone_not_sensor", at, "a zone needs \"body\": \"sensor\"");
                }
                if (kind->value == ZoneType::Ladder && !bp_.side_view) {
                    error("ladder_in_top_view", at, "ladders need a side view");
                }
            }
        }
        number(v, path, "friction", p.friction, 0.0, 1.0);
        number(v, path, "conveyor", p.conveyor, -30.0, 30.0);
        number(v, path, "spring", p.spring, 0.0, 50.0);
        const bool solid = p.body == Body::Static || p.body == Body::Dynamic;
        for (const char* key : {"friction", "conveyor", "spring"}) {
            if (v.find(key) != nullptr && (!solid || !bp_.side_view)) {
                error("not_a_floor", join(path, key),
                      "\"" + std::string(key) + "\" is for static or dynamic bodies in a side view, which one can stand on");
            }
        }
        if (p.spring > 0.0f && std::sqrt(2.0f * bp_.gravity * p.spring) > kMaxSpeed) {
            error("jump_too_fast", join(path, "spring"), "gravity and spring give a launch speed above " +
                                                             std::to_string(static_cast<i32>(kMaxSpeed)), "lower one of them");
        }
    }

    // Sounds for what happens to the prefab. Without any, those of a typical game are used.
    void parse_cues(const json::Value* v, const std::string& path, Prefab& p) {
        const auto set = [&](Cue cue, std::string_view name) {
            p.cues[static_cast<usize>(cue)] = bp_.default_effects ? default_sound(name) : kNone;
        };
        if (p.zone.type == ZoneType::Water) {
            set(Cue::Land, "splash");
        } else if (p.spring > 0.0f) {
            set(Cue::Land, "bounce");
        }
        const bool is_ball = std::any_of(p.behaviors.begin(), p.behaviors.end(),
                                         [](const Behavior& b) { return b.type == BehaviorType::Bounce; });
        if (p.controller.type != ControllerType::None) {
            set(Cue::Hurt, "hurt");
            set(Cue::Destroyed, "hit");
            if (p.controller.type == ControllerType::Platformer) {
                set(Cue::Jump, "jump");
            }
            if (p.controller.dash_speed > 0.0f) {
                set(Cue::Dash, "dash");
            }
            if (p.weapon.projectile != kNone) {
                set(Cue::Shoot, "shoot");
            }
        } else if (p.tag == ecs::TAG_ENEMY) {
            set(Cue::Hurt, "hit");
            set(Cue::Destroyed, "explosion");
        } else if (is_ball) {
            set(Cue::Land, "bounce");
        } else if (p.body == Body::Sensor && p.tag == ecs::TAG_NONE && p.zone.type == ZoneType::None) {
            set(Cue::Destroyed, "coin");
        } else if (p.body != Body::Sensor && p.tag != ecs::TAG_PROJECTILE) {
            set(Cue::Destroyed, "hit");
        }
        if (v == nullptr || !check_object(*v, path, names_of(kCues))) {
            return;
        }
        for (const auto& cue : kCues) {
            if (const json::Value* s = v->find(cue.name)) {
                sound_value(*s, join(path, cue.name), p.cues[static_cast<usize>(cue.value)]);
            }
        }
    }

    void second_player(const json::Value& v, const std::string& path, Controller& c) {
        i32 player = 1;
        if (integer(v, path, "player", player, 1, 2) && player == 2) {
            c.player = 1u;
            bp_.two_players = true;
        }
    }

    void parse_controller(const json::Value& v, const std::string& path, Controller& c) {
        if (!v.is_object()) {
            wrong_type(path, "an object", v);
            return;
        }
        if (!choice(v, path, "type", kControllers, c.type, true)) {
            return;
        }
        if (c.type == ControllerType::Platformer) {
            check_object(v, path, {"type", "speed", "acceleration", "air_control", "jump_height", "jump_cut",
                                   "coyote_time", "jump_buffer", "max_jumps", "auto_run", "wall_jump",
                                   "climb_speed", "dash", "player"});
            if (!bp_.side_view) {
                error("platformer_in_top_view", join(path, "type"), "the platformer controller needs a side view");
            }
        } else if (c.type == ControllerType::TopDown) {
            check_object(v, path, {"type", "speed", "acceleration", "axis", "dash", "mouse", "player"});
        } else if (c.type == ControllerType::Vehicle) {
            c.acceleration = 20.0f;
            check_object(v, path, {"type", "speed", "acceleration", "turn_speed", "drag", "grip", "player"});
        } else {
            check_object(v, path, {"type", "cell", "step", "keep_moving", "player"});
            second_player(v, path, c);
            if (bp_.side_view) {
                error("grid_in_side_view", join(path, "type"), "the grid controller needs a top view");
            }
            number(v, path, "cell", c.cell, 0.25, 16.0);
            seconds(v, path, "step", c.step_ticks, 0.03, 2.0);
            boolean(v, path, "keep_moving", c.keep_moving);
            c.speed = c.cell * static_cast<f32>(kTicksPerSecond) / static_cast<f32>(c.step_ticks);
            if (c.speed > kMaxSpeed) {
                error("out_of_range", join(path, "step"), "the steps are too fast for this \"cell\"");
            }
            return;
        }
        number(v, path, "speed", c.speed, 0.0, static_cast<f64>(kMaxSpeed));
        number(v, path, "acceleration", c.acceleration, 1.0, 10000.0);
        if (c.type == ControllerType::Vehicle) {
            number(v, path, "turn_speed", c.turn_speed, 10.0, 1000.0);
            number(v, path, "drag", c.drag, 0.0, 20.0);
            number(v, path, "grip", c.grip, 0.0, 1.0);
            second_player(v, path, c);
            return;
        }
        if (const json::Value* dash = v.find("dash")) {
            const std::string at = join(path, "dash");
            c.dash_speed = 22.0f;
            if (check_object(*dash, at, {"speed", "time", "cooldown", "button"})) {
                number(*dash, at, "speed", c.dash_speed, 1.0, static_cast<f64>(kMaxSpeed));
                seconds(*dash, at, "time", c.dash_ticks, 0.02, 2.0);
                seconds(*dash, at, "cooldown", c.dash_cooldown_ticks, 0.0, 60.0);
                choice(*dash, at, "button", kButtons, c.dash_button);
            }
        }
        if (c.type == ControllerType::TopDown) {
            choice(v, path, "axis", kAxes, c.axis);
            boolean(v, path, "mouse", c.follow_mouse);
            second_player(v, path, c);
            if (c.follow_mouse && c.player != 0u) {
                error("one_mouse", join(path, "mouse"), "the mouse belongs to the first player");
            }
            return;
        }
        second_player(v, path, c);
        boolean(v, path, "wall_jump", c.wall_jump);
        number(v, path, "climb_speed", c.climb_speed, 0.1, static_cast<f64>(kMaxSpeed));
        number(v, path, "air_control", c.air_control, 0.0, 1.0);
        number(v, path, "jump_height", c.jump_height, 0.0, 50.0);
        number(v, path, "jump_cut", c.jump_cut, 0.0, 1.0);
        seconds(v, path, "coyote_time", c.coyote_ticks, 0.0, 1.0);
        seconds(v, path, "jump_buffer", c.buffer_ticks, 0.0, 1.0);
        i32 jumps = 1;
        if (integer(v, path, "max_jumps", jumps, 0, 1000)) {
            c.max_jumps = static_cast<u32>(jumps);
        }
        boolean(v, path, "auto_run", c.auto_run);
        const f64 launch_speed = std::sqrt(2.0 * static_cast<f64>(bp_.gravity) * static_cast<f64>(c.jump_height));
        if (launch_speed > static_cast<f64>(kMaxSpeed)) {
            error("jump_too_fast", join(path, "jump_height"),
                  "gravity and jump_height give a launch speed above " + std::to_string(static_cast<i32>(kMaxSpeed)),
                  "lower one of them");
        }
        if (bp_.gravity <= 0.0f) {
            error("no_gravity", "/settings/gravity", "the platformer controller needs gravity above 0");
        }
    }

    bool projectile(const json::Value& v, const std::string& path, u32& out) {
        const json::Value* name = member(v, path, "projectile", true);
        return name != nullptr && prefab_value(*name, join(path, "projectile"), out);
    }

    void shots(const json::Value& v, const std::string& path, u32& count, f32& spread) {
        i32 n = 1;
        if (integer(v, path, "count", n, 1, static_cast<i32>(kMaxShots))) {
            count = static_cast<u32>(n);
            spread = n > 1 ? 30.0f : 0.0f;
        }
        number(v, path, "spread", spread, 0.0, 360.0);
    }

    void parse_weapon(const json::Value& v, const std::string& path, Weapon& w) {
        if (!check_object(v, path, {"projectile", "speed", "cooldown", "aim", "count", "spread", "ammo", "ammo_per_shot"})) {
            return;
        }
        if (variable(v, path, "ammo", w.ammo, true)) {
            if (w.ammo >= kMaxVars) {
                error("read_only_variable", join(path, "ammo"), "expected one of your own variables", "declare it in \"vars\"");
                w.ammo = kNone;
            } else if (bp_.default_effects) {
                bp_.empty_sound = default_sound("click");
            }
        }
        if (v.find("ammo_per_shot") != nullptr && v.find("ammo") == nullptr) {
            error("missing_member", join(path, "ammo"), "\"ammo_per_shot\" needs \"ammo\", the variable with the ammunition");
        }
        i32 per_shot = 1;
        if (integer(v, path, "ammo_per_shot", per_shot, 1, 100000)) {
            w.ammo_per_shot = static_cast<u32>(per_shot);
        }
        projectile(v, path, w.projectile);
        number(v, path, "speed", w.speed, 0.1, static_cast<f64>(kMaxSpeed));
        seconds(v, path, "cooldown", w.cooldown_ticks, 0.02, 60.0);
        shots(v, path, w.count, w.spread);
        if (choice(v, path, "aim", kAims, w.aim) && w.aim == Aim::Target) {
            error("unknown_value", join(path, "aim"), "\"target\" is only for the behavior \"shoot\"",
                  "use facing, left, right, up, down or mouse");
        }
        projectile_users_.push_back({w.projectile, join(path, "projectile")});
    }

    // How well a creature sees its target.
    void eyesight(const json::Value& v, const std::string& path, Behavior& b) {
        constexpr Named<bool> kSights[] = {{"through", false}, {"clear", true}};
        choice(v, path, "sight", kSights, b.needs_sight);
        number(v, path, "view_angle", b.view_angle, 1.0, 360.0);
    }

    void parse_behavior(const json::Value& v, const std::string& path, Prefab& p) {
        const auto* kind = variant(v, path, "type", kBehaviors, "behavior");
        if (kind == nullptr) {
            return;
        }
        Behavior b{};
        b.type = kind->value;
        const f64 max_speed = static_cast<f64>(kMaxSpeed);
        b.targets = bp_.player_mask;
        switch (b.type) {
            case BehaviorType::Patrol:
                choice(v, path, "axis", kAxes, b.axis);
                if (b.axis == Axis::Both) {
                    error("unknown_value", join(path, "axis"), "patrol moves along \"x\" or \"y\"");
                }
                number(v, path, "speed", b.speed, 0.0, max_speed);
                number(v, path, "range", b.range, 0.0, 1000.0);
                boolean(v, path, "turn_at_edges", b.turn_at_edges);
                if (p.body == Body::Sensor && b.range <= 0.0f && p.on_exit != ExitPolicy::Clamp) {
                    warn("patrol_never_turns", path, "a sensor passes through solids and has no \"range\" to turn at",
                         "set \"range\", or use body \"kinematic\" to turn at walls");
                } else if (p.body == Body::Dynamic && b.range <= 0.0f && p.on_exit != ExitPolicy::Clamp) {
                    warn("patrol_never_turns", path, "a dynamic body does not notice walls and ledges and has no \"range\" to turn at",
                         "use body \"kinematic\", or set \"range\"");
                }
                break;
            case BehaviorType::Chase:
                b.axis = (bp_.side_view && p.gravity_scale != 0.0f) ? Axis::X : Axis::Both;
                choice(v, path, "axis", kAxes, b.axis);
                number(v, path, "speed", b.speed, 0.0, max_speed);
                number(v, path, "radius", b.radius, 0.0, 1000.0);
                selector(v, path, "target", b.targets);
                referenced_ |= b.targets;
                eyesight(v, path, b);
                boolean(v, path, "pathfinding", b.find_way);
                boolean(v, path, "away", b.away);
                if (b.find_way && (b.away || p.body != Body::Kinematic || (bp_.side_view && p.gravity_scale != 0.0f))) {
                    error("cannot_find_way", join(path, "pathfinding"),
                          "pathfinding is for kinematic bodies that do not fall and do not flee",
                          "use a top view, or \"gravity_scale\": 0 for fliers");
                }
                if (b.find_way && b.axis != Axis::Both) {
                    error("cannot_find_way", join(path, "axis"), "pathfinding needs \"axis\": \"both\"");
                }
                break;
            case BehaviorType::Path: {
                number(v, path, "speed", b.speed, 0.01, max_speed);
                boolean(v, path, "loop", b.loop);
                const json::Value& points = *v.find("points");
                const std::string points_path = join(path, "points");
                if (!points.is_array() || points.size() == 0u || points.size() > kMaxPathPoints) {
                    error("wrong_type", points_path,
                          "expected 1 to " + std::to_string(kMaxPathPoints) + " points [dx, dy]");
                    break;
                }
                for (usize i = 0; i < points.size(); ++i) {
                    f32 xy[2]{};
                    if (numbers(points[i], join(points_path, i), xy, -1000.0, 1000.0)) {
                        b.points[b.point_count++] = {xy[0], xy[1]};
                    }
                }
                break;
            }
            case BehaviorType::Linear:
                vec2(v, path, "velocity", b.direction, -max_speed, max_speed);
                break;
            case BehaviorType::Bounce:
                b.speed = 8.0f;
                b.direction = {1.0f, 1.0f};
                number(v, path, "speed", b.speed, 0.1, max_speed);
                vec2(v, path, "direction", b.direction, -1000.0, 1000.0);
                selector(v, path, "off", b.targets);
                referenced_ |= b.targets;
                if (b.direction.length_sq() < 1e-6f) {
                    error("zero_direction", join(path, "direction"), "the direction must not be [0, 0]");
                }
                if (p.body != Body::Kinematic) {
                    error("bounce_not_kinematic", path, "the behavior \"bounce\" needs \"body\": \"kinematic\"");
                }
                if (p.gravity_scale != 0.0f && bp_.side_view) {
                    p.gravity_scale = 0.0f;  // It keeps a constant speed
                }
                break;
            case BehaviorType::Shoot:
                b.speed = 8.0f;
                projectile(v, path, b.projectile);
                number(v, path, "speed", b.speed, 0.1, max_speed);
                seconds(v, path, "every", b.every_ticks, 0.05, 600.0);
                shots(v, path, b.count, b.spread);
                b.aim = Aim::Target;
                if (choice(v, path, "aim", kAims, b.aim) && b.aim == Aim::Mouse) {
                    error("unknown_value", join(path, "aim"), "\"mouse\" is only for the player's weapon");
                }
                number(v, path, "radius", b.radius, 0.0, 1000.0);
                selector(v, path, "target", b.targets);
                referenced_ |= b.targets;
                eyesight(v, path, b);
                projectile_users_.push_back({b.projectile, join(path, "projectile")});
                break;
            case BehaviorType::Hop:
                b.speed = 1.5f;  // Height until converted by the runtime
                seconds(v, path, "every", b.every_ticks, 0.1, 600.0);
                number(v, path, "height", b.speed, 0.1, 50.0);
                if (!bp_.side_view || p.body != Body::Kinematic) {
                    error("hop_needs_ground", path, "\"hop\" needs a side view and \"body\": \"kinematic\"");
                }
                break;
            case BehaviorType::Lifetime:
                seconds(v, path, "seconds", b.lifetime_ticks, 0.02, 3600.0);
                break;
            default:
                break;
        }
        const bool moves = b.type == BehaviorType::Patrol || b.type == BehaviorType::Chase ||
                           b.type == BehaviorType::Linear;
        if (moves && p.body == Body::Static) {
            error("static_cannot_move", path, "a static body cannot use \"" + std::string(kind->name) + "\"",
                  "use \"body\": \"kinematic\" or \"sensor\", or the behavior \"path\" for moving platforms");
        }
        if (p.body == Body::Dynamic && b.type == BehaviorType::Path) {
            error("dynamic_cannot_follow_path", path, "a dynamic body cannot follow a path");
        }
        if (p.controller.type != ControllerType::None && b.type != BehaviorType::Lifetime) {
            error("player_behavior", path, "a prefab with a controller cannot have movement behaviors");
        }
        p.behaviors.push_back(b);
    }

    // ------------------------------------------------------------------------
    // Rules
    // ------------------------------------------------------------------------

    void parse_rules(const json::Value* v) {
        if (v == nullptr) {
            return;
        }
        if (!v->is_array()) {
            wrong_type("/rules", "an array", *v);
            return;
        }
        if (v->size() > kMaxRules) {
            error("too_many", "/rules", "at most " + std::to_string(kMaxRules) + " rules are allowed");
            return;
        }
        for (usize i = 0; i < v->size(); ++i) {
            Rule rule{};
            parse_rule((*v)[i], join("/rules", i), rule);
            for (usize k = 0; k < bp_.rules.size() && !rule.id.empty(); ++k) {
                if (bp_.rules[k].id == rule.id) {
                    warn("duplicate_id", join(join("/rules", i), "id"),
                         "the rule " + std::to_string(k) + " already has the id \"" + rule.id + "\"",
                         "remove the rule if it is there twice by mistake, or give it another id");
                    break;
                }
            }
            bp_.rules.push_back(std::move(rule));
        }
    }

    void level_list(const json::Value& v, const std::string& path, u32& out) {
        const json::Value* levels = v.find("levels");
        if (levels == nullptr) {
            return;
        }
        out = 0u;
        const std::string levels_path = join(path, "levels");
        if (!levels->is_array() || levels->size() == 0u) {
            error("wrong_type", levels_path, "expected a list of level numbers such as [1, 2]");
            return;
        }
        for (usize i = 0; i < levels->size(); ++i) {
            f64 n = 0.0;
            if (number_value((*levels)[i], join(levels_path, i), n, 1.0, kMaxLevels, true)) {
                out |= 1u << (static_cast<u32>(n) - 1u);
            }
        }
    }

    void parse_rule(const json::Value& v, const std::string& path, Rule& rule) {
        if (!check_object(v, path, {"id", "when", "if", "do", "else", "once", "levels"})) {
            return;
        }
        text(v, path, "id", rule.id, 64u);
        boolean(v, path, "once", rule.once);
        level_list(v, path, rule.levels);

        bool has_a = false;
        bool has_b = false;
        if (const json::Value* when = member(v, path, "when", true)) {
            parse_event(*when, join(path, "when"), rule, has_a, has_b);
        }
        if (const json::Value* conditions = v.find("if")) {
            const std::string list_path = join(path, "if");
            if (!conditions->is_array() || conditions->size() > kMaxConditions) {
                error("wrong_type", list_path,
                      "expected a list of at most " + std::to_string(kMaxConditions) + " conditions");
            } else {
                for (usize i = 0; i < conditions->size(); ++i) {
                    parse_condition((*conditions)[i], join(list_path, i), rule, has_a, has_b);
                }
            }
        }
        if (rule.event == EventType::Condition && rule.conditions.empty()) {
            error("missing_member", join(path, "if"), "the event \"condition\" needs at least one condition in \"if\"");
        }
        for (const char* key : {"do", "else"}) {
            const json::Value* actions = member(v, path, key, key[0] == 'd');
            if (actions == nullptr) {
                continue;
            }
            const std::string list_path = join(path, key);
            std::vector<Action>& list = key[0] == 'd' ? rule.actions : rule.otherwise;
            if (key[0] == 'e' && (rule.conditions.empty() || rule.event == EventType::Condition)) {
                error("else_without_if", list_path, "\"else\" runs when the conditions in \"if\" do not hold",
                      rule.event == EventType::Condition ? "with the event \"condition\", write a second rule for the opposite"
                                                         : "add \"if\"");
            }
            if (!actions->is_array() || actions->size() == 0u || actions->size() > kMaxActions) {
                error("wrong_type", list_path,
                      "expected a list of 1 to " + std::to_string(kMaxActions) + " actions");
            } else {
                for (usize i = 0; i < actions->size(); ++i) {
                    parse_action((*actions)[i], join(list_path, i), rule, list, has_a, has_b);
                }
            }
        }
    }

    void parse_event(const json::Value& v, const std::string& path, Rule& rule, bool& has_a, bool& has_b) {
        const auto* kind = variant(v, path, "event", kEvents, "event");
        if (kind == nullptr) {
            has_a = has_b = true;  // Avoid follow-up errors about "a" and "b"
            return;
        }
        rule.event = kind->value;
        has_a = v.find("a") != nullptr;
        has_b = v.find("b") != nullptr;
        selector(v, path, "a", rule.a);
        selector(v, path, "b", rule.b);
        referenced_ |= rule.a | rule.b;
        switch (rule.event) {
            case EventType::Touch: {
                boolean(v, path, "stay", rule.stay);
                if (const json::Value* side = v.find("side")) {
                    const std::string side_path = join(path, "side");
                    rule.sides = 0u;
                    if (side->is_array() && side->size() > 0u) {
                        for (usize i = 0; i < side->size(); ++i) {
                            u8 one = 0u;
                            choice_value((*side)[i], join(side_path, i), kSides, one);
                            rule.sides = static_cast<u8>(rule.sides | one);
                        }
                    } else {
                        choice_value(*side, side_path, kSides, rule.sides);
                    }
                }
                const auto all_fixed = [&](u64 mask) {
                    for (usize i = 0; i < bp_.prefabs.size(); ++i) {
                        const Prefab& p = bp_.prefabs[i];
                        const bool fixed = p.body == Body::Static && p.behaviors.empty();
                        if ((mask >> i & 1u) != 0u && !fixed) {
                            return false;
                        }
                    }
                    return true;
                };
                if (rule.a != 0u && rule.b != 0u && all_fixed(rule.a) && all_fixed(rule.b)) {
                    warn("touch_never", path, "neither side of this touch rule ever moves");
                }
                break;
            }
            case EventType::Timer:
                seconds(v, path, "every", rule.every_ticks, 0.02, 3600.0);
                rule.delay_ticks = rule.every_ticks;
                seconds(v, path, "delay", rule.delay_ticks, 0.0, 3600.0);
                break;
            case EventType::Key:
                choice(v, path, "button", kButtons, rule.button);
                break;
            case EventType::Destroyed:
                if (rule.a != 0u && (rule.a & ~bp_.player_mask) == 0u) {
                    warn("player_not_destroyed", path, "the player is never destroyed; it loses a life instead",
                         "put these actions into the rule that hurts the player");
                }
                break;
            case EventType::LeaveBounds: {
                bool can_leave = rule.a == 0u;
                for (usize i = 0; i < bp_.prefabs.size(); ++i) {
                    const ExitPolicy exit = bp_.prefabs[i].on_exit;
                    can_leave = can_leave || ((rule.a >> i & 1u) != 0u && exit != ExitPolicy::Wrap && exit != ExitPolicy::Clamp);
                }
                if (!can_leave) {
                    warn("never_leaves", path, "with \"on_exit\": \"clamp\" or \"wrap\" this never leaves the level, so the rule never runs",
                         "use \"on_exit\": \"destroy\" and put walls at the edges where it should bounce");
                }
                break;
            }
            case EventType::LevelStart:
            case EventType::Click:
            case EventType::Condition:
            default:
                break;
        }
    }

    void parse_condition(const json::Value& v, const std::string& path, Rule& rule, bool has_a, bool has_b) {
        if (!v.is_object()) {
            wrong_type(path, "an object", v);
            return;
        }
        Condition c{};
        if (v.find("chance") != nullptr) {
            c.type = ConditionType::Chance;
            check_object(v, path, {"chance"});
            number(v, path, "chance", c.chance, 0.0, 1.0);
            if (rule.event == EventType::Condition) {
                error("chance_in_condition_event", path, "\"chance\" does not work with the event \"condition\"",
                      "use a timer event");
            }
        } else if (v.find("pressed") != nullptr || v.find("held") != nullptr) {
            const bool pressed = v.find("pressed") != nullptr;
            const std::string_view key = pressed ? "pressed" : "held";
            c.type = pressed ? ConditionType::Pressed : ConditionType::Held;
            check_object(v, path, {key});
            choice(v, path, key, kButtons, c.button);
        } else if (v.find("count") != nullptr || v.find("var") != nullptr || v.find("health") != nullptr) {
            const std::string_view key = v.find("count") != nullptr ? "count" : (v.find("var") != nullptr ? "var" : "health");
            c.type = key == "count" ? ConditionType::Count : (key == "var" ? ConditionType::Var : ConditionType::Health);
            check_object(v, path, {key, "op", "value"});
            const json::Value& what = *v.find(key);
            if (key == "var") {
                variable(v, path, "var", c.var, false);
            } else if (key == "health" && what.is_string() && (what.as_string() == "a" || what.as_string() == "b")) {
                c.party = what.as_string() == "a" ? 0u : 1u;
                if (c.party == 0u ? !has_a : !has_b) {
                    error("no_such_party", join(path, key), "this event has no \"" + what.as_string() + "\"");
                }
            } else {
                selector(v, path, key, c.selector);
                referenced_ |= c.selector;
            }
            choice(v, path, "op", kOps, c.op, true);
            operand(v, path, "value", c.value, true);
            if (c.value.random && rule.event == EventType::Condition) {
                error("chance_in_condition_event", join(path, "value"), "a random value does not work with the event \"condition\"",
                      "use a timer event");
            }
        } else {
            error("missing_member", path, "a condition needs \"var\", \"count\", \"health\", \"chance\", \"pressed\" or \"held\"");
        }
        rule.conditions.push_back(c);
    }

    bool parse_target(const json::Value& v, const std::string& path, Action& action, bool has_a, bool has_b) {
        const json::Value* t = v.find("target");
        if (t == nullptr) {
            return false;
        }
        const std::string target_path = join(path, "target");
        if (t->is_string() && (t->as_string() == "a" || t->as_string() == "b")) {
            const bool is_a = t->as_string() == "a";
            if (is_a ? !has_a : !has_b) {
                error("no_such_party", target_path, "this event has no \"" + t->as_string() + "\"");
                return false;
            }
            action.target = is_a ? Action::Target::A : Action::Target::B;
            return true;
        }
        if (!selector_value(*t, target_path, action.selector)) {
            return false;
        }
        action.target = Action::Target::Selector;
        referenced_ |= action.selector;
        return true;
    }

    void parse_place(const json::Value& v, const std::string& path, std::string_view key, Action& action,
                     bool has_a, bool has_b) {
        const json::Value* at = v.find(key);
        if (at == nullptr) {
            return;
        }
        const std::string at_path = join(path, key);
        const f64 limit = static_cast<f64>(kMaxCoordinate);
        if (at->is_array()) {
            f32 c[4]{};
            if (at->size() == 4u) {
                if (numbers(*at, at_path, c, -limit, limit)) {
                    if (c[0] > c[2] || c[1] > c[3]) {
                        error("inverted_box", at_path, "expected [min_x, min_y, max_x, max_y]");
                    }
                    action.place = Action::Place::Area;
                    action.area = AABB{{c[0], c[1]}, {c[2], c[3]}};
                }
            } else if (numbers(*at, at_path, std::span<f32>(c, 2u), -limit, limit)) {
                action.place = Action::Place::Point;
                action.area = AABB{{c[0], c[1]}, {c[0], c[1]}};
            }
            return;
        }
        const std::string& s = at->as_string();
        if (s == "a" && has_a) {
            action.place = Action::Place::A;
        } else if (s == "b" && has_b) {
            action.place = Action::Place::B;
        } else if (s == "player" && bp_.player_mask != 0u) {
            action.place = Action::Place::Player;
        } else if (s == "mouse") {
            action.place = Action::Place::Mouse;
        } else if (s == "start" && action.type == ActionType::Teleport) {
            action.place = Action::Place::Start;
        } else if (s == "link" && action.type == ActionType::Teleport) {
            action.place = Action::Place::Link;
            if (!has_a) {
                error("no_such_party", at_path, "\"link\" leads to where a thing of the event points with its \"to\", but this event has none");
            }
            link_users_.push_back(at_path);
        } else {
            error("bad_place", at_path,
                  "expected [x, y], a random area [min_x, min_y, max_x, max_y], \"a\", \"b\", \"mouse\" or \"player\"" +
                      std::string(action.type == ActionType::Teleport ? ", \"start\" or \"link\"" : ""),
                  "\"a\" and \"b\" exist only if the event has them");
        }
    }

    // A number, the name of a variable, or [min, max] for a random number.
    bool operand(const json::Value& obj, const std::string& path, std::string_view key, Operand& out, bool required = false) {
        const json::Value* v = member(obj, path, key, required);
        const std::string at = join(path, key);
        constexpr f64 kLimit = 1e9;
        if (v == nullptr) {
            return false;
        }
        if (v->is_string()) {
            return variable(obj, path, key, out.var, false);
        }
        f64 low = 0.0;
        if (v->is_array()) {
            f64 high = 0.0;
            if (v->size() != 2u) {
                error("wrong_type", at, "expected a number, the name of a variable, or [min, max] for a random number");
                return false;
            }
            if (!number_value((*v)[0], join(at, usize{0}), low, -kLimit, kLimit, true) ||
                !number_value((*v)[1], join(at, usize{1}), high, -kLimit, kLimit, true)) {
                return false;
            }
            if (low > high) {
                error("inverted_range", at, "expected [min, max]");
                return false;
            }
            out.random = true;
            out.max = static_cast<i32>(high);
        } else if (!number_value(*v, at, low, -kLimit, kLimit, true)) {
            return false;
        }
        out.value = static_cast<i32>(low);
        return true;
    }

    void parse_action(const json::Value& v, const std::string& path, Rule& rule, std::vector<Action>& list, bool has_a, bool has_b) {
        const auto* kind = variant(v, path, "action", kActions, "action");
        if (kind == nullptr) {
            return;
        }
        Action a{};
        a.type = kind->value;
        const f64 max_speed = static_cast<f64>(kMaxSpeed);
        parse_target(v, path, a, has_a, has_b);
        switch (a.type) {
            case ActionType::Damage:
            case ActionType::Heal:
                a.operand.value = 1;
                if (operand(v, path, "value", a.operand) && a.operand.var == kNone && (a.operand.value < 1 || a.operand.value > 100000)) {
                    error("out_of_range", join(path, "value"), "expected a number from 1 to 100000 or the name of a variable");
                }
                break;
            case ActionType::Spawn: {
                prefab_value(*v.find("prefab"), join(path, "prefab"), a.prefab);
                parse_place(v, path, "at", a, has_a, has_b);
                vec2(v, path, "offset", a.offset, -1000.0, 1000.0);
                a.has_x = a.has_y = vec2(v, path, "velocity", a.velocity, -max_speed, max_speed);
                break;
            }
            case ActionType::Become: {
                prefab_value(*v.find("prefab"), join(path, "prefab"), a.prefab);
                const u64 from = a.target == Action::Target::A   ? rule.a
                                 : a.target == Action::Target::B ? rule.b
                                                                 : a.selector;
                if (a.prefab != kNone && from != 0u) {
                    const bool to_player = (bp_.player_mask >> a.prefab & 1u) != 0u;
                    if (to_player ? (from & ~bp_.player_mask) != 0u : (from & bp_.player_mask) != 0u) {
                        error("become_player", path, "players can only become other player prefabs, and only players can");
                    }
                }
                break;
            }
            case ActionType::SetVelocity:
                a.has_x = number(v, path, "x", a.velocity.x, -max_speed, max_speed);
                a.has_y = number(v, path, "y", a.velocity.y, -max_speed, max_speed);
                if (v.find("x") == nullptr && v.find("y") == nullptr) {
                    error("missing_member", path, "set_velocity needs \"x\", \"y\" or both");
                }
                break;
            case ActionType::Teleport:
                parse_place(v, path, "to", a, has_a, has_b);
                vec2(v, path, "offset", a.offset, -1000.0, 1000.0);
                break;
            case ActionType::SetVar:
            case ActionType::AddVar:
            case ActionType::SubVar:
            case ActionType::MulVar:
            case ActionType::DivVar:
                variable(v, path, "var", a.var, true);
                operand(v, path, "value", a.operand);
                break;
            case ActionType::Message:
                a.ticks = 2u * kTicksPerSecond;
                template_text(v, path, "text", a.text);
                if (seconds(v, path, "seconds", a.ticks, 0.0, 60.0) && a.ticks == 0u) {
                    a.ticks = kUntilNext;
                }
                break;
            case ActionType::GotoLevel:
                integer(v, path, "level", a.value, 1, static_cast<i32>(kMaxLevels));
                break;
            case ActionType::Push:
                parse_place(v, path, "from", a, has_a, has_b);
                number(v, path, "speed", a.amount, 0.0, max_speed);
                break;
            case ActionType::Wait:
                a.ticks = 1u;
                seconds(v, path, "seconds", a.ticks, 0.02, 600.0);
                if (in_every_tick(rule, list)) {
                    warn("wait_every_tick", path, "with \"stay\" this rule starts again in every tick, while the earlier ones still wait");
                }
                break;
            case ActionType::Sound:
                sound_value(*v.find("sound"), join(path, "sound"), a.sound);
                a.amount = 1.0f;
                number(v, path, "volume", a.amount, 0.0, 1.0);
                break;
            case ActionType::Music:
                music(v, path, "music", a.sound);
                break;
            case ActionType::Particles: {
                parse_place(v, path, "at", a, has_a, has_b);
                choice(v, path, "style", kParticles, a.style);
                a.has_color = color(v, path, "color", a.color);
                i32 n = 12;
                integer(v, path, "count", n, 1, 100);
                a.count = static_cast<u32>(n);
                break;
            }
            case ActionType::Shake:
                a.amount = 0.3f;
                a.ticks = 18u;
                number(v, path, "strength", a.amount, 0.0, 4.0);
                seconds(v, path, "seconds", a.ticks, 0.02, 10.0);
                break;
            case ActionType::Flash:
                a.ticks = 10u;
                color(v, path, "color", a.color);
                seconds(v, path, "seconds", a.ticks, 0.02, 10.0);
                break;
            case ActionType::Popup:
                a.ticks = 48u;
                template_text(v, path, "text", a.text);
                parse_place(v, path, "at", a, has_a, has_b);
                color(v, path, "color", a.color);
                seconds(v, path, "seconds", a.ticks, 0.1, 10.0);
                break;
            case ActionType::Checkpoint:
                if (bp_.player_mask == 0u) {
                    error("no_player", path, "checkpoint needs a player");
                }
                break;
            case ActionType::Destroy:
            case ActionType::LoseLife:
            case ActionType::Win:
            case ActionType::Lose:
            case ActionType::NextLevel:
            case ActionType::RestartLevel:
            default:
                break;
        }
        list.push_back(a);
    }

    void find_mergeable_prefabs() {
        for (usize i = 0; i < bp_.prefabs.size(); ++i) {
            Prefab& p = bp_.prefabs[i];
            p.mergeable = (p.body == Body::Static || p.zone.type != ZoneType::None) && p.shape == Shape::Rect && !p.one_way &&
                          p.behaviors.empty() && p.turn == Turn::None && p.text == kNone && !p.health_bar &&
                          (referenced_ >> i & 1u) == 0u;
        }
    }

    // ------------------------------------------------------------------------
    // Levels
    // ------------------------------------------------------------------------

    void parse_levels(const json::Value* v) {
        if (v == nullptr) {
            return;
        }
        if (!v->is_array() || v->size() == 0u || v->size() > kMaxLevels) {
            error("wrong_type", "/levels", "expected a list of 1 to " + std::to_string(kMaxLevels) + " levels");
            return;
        }
        for (usize i = 0; i < v->size(); ++i) {
            Level level{};
            parse_level((*v)[i], join("/levels", i), level);
            bp_.levels.push_back(std::move(level));
        }
    }

    void parse_level(const json::Value& v, const std::string& path, Level& level) {
        if (!check_object(v, path, {"name", "message", "bounds", "entities", "tiles", "background", "camera", "music"})) {
            return;
        }
        level.background = background_;
        level.camera = camera_;
        level.music = music_;
        background(v, path, level.background);
        camera(v, path, level.camera);
        music(v, path, "music", level.music);
        text(v, path, "name", level.name, 80u);
        text(v, path, "message", level.message, 160u);
        const json::Value* bounds = member(v, path, "bounds", true);
        f32 b[4]{};
        const f64 limit = static_cast<f64>(kMaxCoordinate);
        if (bounds == nullptr || !numbers(*bounds, join(path, "bounds"), b, -limit, limit)) {
            return;
        }
        level.bounds = AABB{{b[0], b[1]}, {b[2], b[3]}};
        if (b[2] - b[0] < 4.0f || b[3] - b[1] < 4.0f) {
            error("bad_bounds", join(path, "bounds"),
                  "expected [min_x, min_y, max_x, max_y], at least 4 units wide and high");
            return;
        }
        if (level.camera.mode == CameraMode::Fixed &&
            (b[2] - b[0] > bp_.view_size.x + 0.5f || b[3] - b[1] > bp_.view_size.y + 0.5f)) {
            warn("fixed_camera", path, "the camera shows only the middle of this level, as the level is larger than \"view_size\"",
                 "use the camera mode \"follow\" or \"rooms\", or a larger \"view_size\"");
        }
        if (const json::Value* tiles = v.find("tiles")) {
            parse_tiles(*tiles, join(path, "tiles"), level);
        }
        ids_.clear();
        links_.clear();
        if (const json::Value* entities = v.find("entities")) {
            const std::string list_path = join(path, "entities");
            if (!entities->is_array()) {
                wrong_type(list_path, "an array", *entities);
                return;
            }
            for (usize i = 0; i < entities->size(); ++i) {
                parse_placement((*entities)[i], join(list_path, i), level);
            }
        }
        for (const Link& link : links_) {
            const auto to = std::find_if(ids_.begin(), ids_.end(), [&](const auto& id) { return id.first == link.to; });
            if (to == ids_.end()) {
                std::vector<std::string_view> known;
                for (const auto& id : ids_) {
                    known.push_back(id.first);
                }
                error("unknown_id", link.path, "no entity of this level has the id \"" + link.to + "\"", choices_hint(link.to, known));
            } else {
                level.entities[link.from].link = static_cast<u32>(to->second);
                has_links_ = true;
            }
        }
    }

    bool place(Level& level, const std::string& path, u32 prefab, Vec2 position, Vec2 half) {
        if (level.entities.size() >= kMaxEntitiesPerLevel) {
            if (level.entities.size() == kMaxEntitiesPerLevel) {
                error("too_many", path, "a level can hold at most " + std::to_string(kMaxEntitiesPerLevel) + " entities");
                level.entities.push_back(Placement{});  // Report this only once per level
            }
            return false;
        }
        if (!level.bounds.contains(position)) {
            std::string message = "the center (";
            json::append_number(message, static_cast<f64>(position.x));
            message += ", ";
            json::append_number(message, static_cast<f64>(position.y));
            message += ") is outside the level's bounds";
            error("outside_bounds", path, std::move(message));
            return false;
        }
        level.entities.push_back(Placement{prefab, position, half});
        sources_.push_back({level.entities.size() - 1u, bp_.levels.size(), path});
        return true;
    }

    void parse_placement(const json::Value& v, const std::string& path, Level& level) {
        if (!check_object(v, path, {"prefab", "at", "size", "repeat", "text", "id", "to"})) {
            return;
        }
        std::string id;
        std::string to;
        text(v, path, "id", id, 32u);
        text(v, path, "to", to, 32u);
        u32 label = kNone;
        if (v.find("text") != nullptr) {
            template_text(v, path, "text", label);
        }
        u32 prefab = kNone;
        Vec2 at{};
        const json::Value* name = member(v, path, "prefab", true);
        const bool has_prefab = name != nullptr && prefab_value(*name, join(path, "prefab"), prefab);
        const f64 limit = static_cast<f64>(kMaxCoordinate);
        const bool has_at = vec2(v, path, "at", at, -limit, limit, true);
        if (!has_prefab || !has_at) {
            return;
        }
        Vec2 half = bp_.prefabs[prefab].half;
        size_member(v, path, half);
        i32 count = 1;
        Vec2 step{};
        if (const json::Value* repeat = v.find("repeat")) {
            const std::string repeat_path = join(path, "repeat");
            if (check_object(*repeat, repeat_path, {"count", "step"})) {
                integer(*repeat, repeat_path, "count", count, 1, 200, true);
                vec2(*repeat, repeat_path, "step", step, -1000.0, 1000.0, true);
            }
        }
        if (count > 1 && !id.empty()) {
            error("repeated_id", join(path, "id"), "an entity with \"repeat\" cannot have an id");
        }
        for (i32 i = 0; i < count; ++i) {
            if (!place(level, path, prefab, at + step * static_cast<f32>(i), half)) {
                return;
            }
            const usize index = level.entities.size() - 1u;
            level.entities[index].text = label;
            if (!to.empty()) {
                links_.push_back({index, to, join(path, "to")});
            }
        }
        if (!id.empty()) {
            if (std::any_of(ids_.begin(), ids_.end(), [&](const auto& known) { return known.first == id; })) {
                error("duplicate_id", join(path, "id"), "another entity of this level already has the id \"" + id + "\"");
            }
            ids_.emplace_back(id, level.entities.size() - 1u);
        }
    }

    void parse_tiles(const json::Value& v, const std::string& path, Level& level) {
        if (!check_object(v, path, {"origin", "cell", "legend", "rows"})) {
            return;
        }
        Vec2 origin = level.bounds.min;
        f32 cell = 1.0f;
        const f64 limit = static_cast<f64>(kMaxCoordinate);
        vec2(v, path, "origin", origin, -limit, limit);
        number(v, path, "cell", cell, 0.25, 64.0);

        u32 legend[128];
        std::fill(std::begin(legend), std::end(legend), kNone);
        const json::Value* names = member(v, path, "legend", true);
        const json::Value* rows = member(v, path, "rows", true);
        if (names == nullptr || rows == nullptr) {
            return;
        }
        if (!names->is_object()) {
            wrong_type(join(path, "legend"), "an object", *names);
            return;
        }
        for (usize i = 0; i < names->size(); ++i) {
            const std::string& key = names->keys()[i];
            const std::string key_path = join(join(path, "legend"), key);
            if (key.size() != 1u || key[0] <= ' ' || key[0] > '~' || key == ".") {
                error("bad_legend", key_path, "legend keys are single ASCII characters other than '.' and space");
                continue;
            }
            prefab_value((*names)[i], key_path, legend[static_cast<u8>(key[0])]);
        }
        const std::string rows_path = join(path, "rows");
        if (!rows->is_array() || rows->size() == 0u || rows->size() > 512u) {
            error("wrong_type", rows_path, "expected a list of 1 to 512 strings");
            return;
        }

        usize width = 0u;
        for (usize r = 0; r < rows->size(); ++r) {
            if (!(*rows)[r].is_string()) {
                wrong_type(join(rows_path, r), "a string", (*rows)[r]);
                return;
            }
            width = std::max(width, (*rows)[r].as_string().size());
        }
        if (width > 2048u) {
            error("too_long", rows_path, "rows can have at most 2048 characters");
            return;
        }
        const usize height = rows->size();
        std::vector<u32> grid(width * height, kNone);
        for (usize r = 0; r < height; ++r) {
            const std::string& row = (*rows)[r].as_string();
            for (usize c = 0; c < row.size(); ++c) {
                if (row[c] == '.' || row[c] == ' ') {
                    continue;
                }
                const u8 code = static_cast<u8>(row[c]);
                if (code >= 128u || legend[code] == kNone) {
                    if (code >= 128u || names->find(std::string_view(&row[c], 1u)) == nullptr) {
                        error("unknown_tile", join(rows_path, r),
                              "column " + std::to_string(c) + ": the character is not in the legend",
                              "use '.' for empty cells");
                    }
                    break;
                }
                grid[r * width + c] = legend[code];
            }
        }

        // Row 0 is the top of the map.
        const f32 half_cell = cell * 0.5f;
        for (usize r = 0; r < height; ++r) {
            for (usize c = 0; c < width; ++c) {
                const u32 prefab = grid[r * width + c];
                if (prefab == kNone) {
                    continue;
                }
                const Prefab& p = bp_.prefabs[prefab];
                const bool fills_cell = p.half.x == half_cell && p.half.y == half_cell;
                usize w = 1u;
                usize h = 1u;
                if (p.mergeable && fills_cell) {
                    // Grow right, then down, over equal tiles; fewer and larger boxes are faster
                    // and leave no seams.
                    while (c + w < width && grid[r * width + c + w] == prefab) {
                        ++w;
                    }
                    // Only runs of the same extent: a wall must not cut the floor below it in two.
                    const auto row_matches = [&](usize y) {
                        if ((c > 0u && grid[y * width + c - 1u] == prefab) ||
                            (c + w < width && grid[y * width + c + w] == prefab)) {
                            return false;
                        }
                        for (usize x = c; x < c + w; ++x) {
                            if (grid[y * width + x] != prefab) {
                                return false;
                            }
                        }
                        return true;
                    };
                    while (r + h < height && row_matches(r + h)) {
                        ++h;
                    }
                }
                for (usize y = r; y < r + h; ++y) {
                    std::fill_n(grid.begin() + static_cast<isize>(y * width + c), w, kNone);
                }
                const f32 left = origin.x + static_cast<f32>(c) * cell;
                const f32 bottom = origin.y + static_cast<f32>(height - r - h) * cell;
                Vec2 half = p.half;
                Vec2 center{left + static_cast<f32>(w) * half_cell, bottom + static_cast<f32>(h) * half_cell};
                if (w > 1u || h > 1u) {
                    half = {static_cast<f32>(w) * half_cell, static_cast<f32>(h) * half_cell};
                } else if (bp_.side_view) {
                    center.y = bottom + half.y;  // Things stand on the floor of their cell
                }
                if (!place(level, join(rows_path, r), prefab, center, half)) {
                    return;
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // HUD
    // ------------------------------------------------------------------------

    // Does this list of a rule run in every tick, and not only when a button is pressed?
    static bool in_every_tick(const Rule& rule, const std::vector<Action>& list) {
        return rule.event == EventType::Touch && rule.stay && !rule.once &&
               (&list == &rule.otherwise ||
                std::none_of(rule.conditions.begin(), rule.conditions.end(),
                             [](const Condition& c) { return c.type == ConditionType::Pressed; }));
    }

    void hud_conditions(const json::Value& item, const std::string& path, HudItem& hud) {
        const json::Value* list = item.find("if");
        if (list == nullptr) {
            return;
        }
        const std::string list_path = join(path, "if");
        if (!list->is_array() || list->size() > kMaxHudConditions) {
            error("wrong_type", list_path, "expected a list of at most " + std::to_string(kMaxHudConditions) + " conditions");
            return;
        }
        Rule rule{};
        rule.event = EventType::Condition;  // Nothing random, as the picture must not change the game
        for (usize i = 0; i < list->size(); ++i) {
            const json::Value& c = (*list)[i];
            const json::Value* value = c.find("value");
            const std::string_view health = c.string_at("health");
            if (c.find("chance") != nullptr || c.find("pressed") != nullptr || c.find("held") != nullptr || health == "a" ||
                health == "b" || (value != nullptr && value->is_array())) {
                error("bad_hud_condition", join(list_path, i),
                      "the hud can only depend on \"var\", \"count\" and the \"health\" of a prefab or tag, compared with a "
                      "number or a variable");
                continue;
            }
            parse_condition(c, join(list_path, i), rule, false, false);
        }
        hud.conditions = std::move(rule.conditions);
    }

    void parse_hud(const json::Value* v) {
        if (v == nullptr) {
            return;
        }
        if (!v->is_array() || v->size() > kMaxHudItems) {
            error("wrong_type", "/hud", "expected a list of at most " + std::to_string(kMaxHudItems) + " items");
            return;
        }
        for (usize i = 0; i < v->size(); ++i) {
            const std::string path = join("/hud", i);
            const json::Value& item = (*v)[i];
            if (!check_object(item, path, {"text", "bar", "bar_of", "max", "width", "anchor", "color", "size", "levels", "if"})) {
                continue;
            }
            HudItem hud{};
            const bool of_thing = item.find("bar_of") != nullptr;
            const bool is_bar = item.find("bar") != nullptr || of_thing;
            const bool has_text = item.find("text") != nullptr;
            if (!is_bar && !has_text) {
                error("text_or_bar", path, "a hud item needs a \"text\", a \"bar\" or a \"bar_of\"");
                continue;
            }
            for (const char* key : {"max", "width"}) {
                if (!is_bar && item.find(key) != nullptr) {
                    error("text_or_bar", join(path, key), "\"" + std::string(key) + "\" is only for a \"bar\"");
                }
            }
            if (of_thing) {
                for (const char* key : {"bar", "max"}) {
                    if (item.find(key) != nullptr) {
                        error("text_or_bar", join(path, key), "\"bar_of\" shows the health of a thing and knows its maximum",
                              "remove \"" + std::string(key) + "\"");
                    }
                }
                selector(item, path, "bar_of", hud.bar_of);
                number(item, path, "width", hud.bar_width, 10.0, 600.0);
            } else if (is_bar) {
                variable(item, path, "bar", hud.bar_var, false);
                if (operand(item, path, "max", hud.bar_max, true) &&
                    (hud.bar_max.random || (hud.bar_max.var == kNone && hud.bar_max.value < 1))) {
                    error("out_of_range", join(path, "max"), "expected a number above 0 or the name of a variable");
                }
                number(item, path, "width", hud.bar_width, 10.0, 600.0);
            }
            if (has_text) {
                template_text(item, path, "text", hud.text);
            }
            choice(item, path, "anchor", kAnchors, hud.anchor);
            color(item, path, "color", hud.color);
            i32 scale = 1;
            if (integer(item, path, "size", scale, 1, 6)) {
                hud.scale = static_cast<u32>(scale);
            }
            level_list(item, path, hud.levels);
            hud_conditions(item, path, hud);
            bp_.hud.push_back(std::move(hud));
        }
    }

    // ------------------------------------------------------------------------
    // Checks across sections
    // ------------------------------------------------------------------------

    void check_rule_levels() {
        const u32 count = static_cast<u32>(bp_.levels.size());
        if (count == 0u) {
            return;
        }
        const u32 existing = count >= 32u ? 0xFFFFFFFFu : (1u << count) - 1u;
        for (usize i = 0; i < bp_.hud.size(); ++i) {
            if (bp_.hud[i].levels != 0xFFFFFFFFu && (bp_.hud[i].levels & ~existing) != 0u) {
                error("unknown_level", join(join("/hud", i), "levels"), "there are only " + std::to_string(count) + " levels");
            }
        }
        for (usize i = 0; i < bp_.rules.size(); ++i) {
            const Rule& rule = bp_.rules[i];
            if (rule.levels != 0xFFFFFFFFu && (rule.levels & ~existing) != 0u) {
                error("unknown_level", join(join("/rules", i), "levels"),
                      "there are only " + std::to_string(count) + " levels");
            }
            for (const char* key : {"do", "else"}) {
                const std::vector<Action>& list = key[0] == 'd' ? rule.actions : rule.otherwise;
                for (usize k = 0; k < list.size(); ++k) {
                    if (list[k].type == ActionType::GotoLevel && list[k].value > static_cast<i32>(count)) {
                        error("unknown_level", join(join(join("/rules", i), key), k),
                              "there are only " + std::to_string(count) + " levels");
                    }
                }
            }
        }
    }

    void check_playability() {
        for (const auto& [prefab, path] : projectile_users_) {
            if (prefab != kNone && bp_.prefabs[prefab].body == Body::Static) {
                error("static_projectile", path,
                      "the projectile \"" + bp_.prefabs[prefab].name + "\" is static and would not fly",
                      "give it \"body\": \"sensor\"");
            }
            if (prefab != kNone && (bp_.player_mask >> prefab & 1u) != 0u) {
                error("player_projectile", path, "a player prefab cannot be a projectile");
            }
        }

        bool has_input = bp_.player_mask != 0u;
        bool can_win = false;
        for (usize i = 0; i < bp_.rules.size(); ++i) {
            const Rule& rule = bp_.rules[i];
            has_input = has_input || rule.event == EventType::Key || rule.event == EventType::Click;
            for (const char* key : {"do", "else"}) {
                const std::vector<Action>& list = key[0] == 'd' ? rule.actions : rule.otherwise;
                for (usize k = 0; k < list.size(); ++k) {
                    const Action& a = list[k];
                    if (a.type == ActionType::Teleport && a.place == Action::Place::Link && in_every_tick(rule, list) &&
                        is_sent_on(rule, a)) {
                        warn("link_every_tick", join(join(join("/rules", i), key), k),
                             "with \"stay\" the partner sends it back in the next tick, again and again",
                             "remove \"stay\", or add the condition {\"pressed\": \"action\"}");
                    }
                    can_win = can_win || a.type == ActionType::Win || a.type == ActionType::NextLevel;
                    if (a.type == ActionType::Spawn && a.prefab != kNone && (bp_.player_mask >> a.prefab & 1u) != 0u) {
                        error("spawned_player", join(join(join("/rules", i), key), k),
                              "rules cannot spawn players", "place the player in the level, or use \"become\"");
                    }
                }
            }
        }
        check_shadowed_rules();
        if (!has_links_ && !link_users_.empty()) {
            warn("no_links", link_users_[0], "no entity leads anywhere, so this teleport does nothing",
                 "give the door in \"entities\" a \"to\" with the \"id\" of another entity of the level");
        }
        if (!has_input) {
            error("no_player_input", "/prefabs", "nothing in this game reacts to the user",
                  "give one prefab a \"controller\", or add rules with key or click events");
        }
        if (!can_win) {
            warn("no_win", "/rules", "no rule ever wins the game or advances to the next level",
                 "add a rule with the action \"win\" or \"next_level\", unless the game is meant to be endless");
        }

        for (usize l = 0; l < bp_.levels.size(); ++l) {
            check_level(l);
        }
        for (usize i = 0; i < bp_.prefabs.size(); ++i) {
            if ((used_prefabs_ >> i & 1u) == 0u) {
                warn("unused_prefab", join("/prefabs", bp_.prefabs[i].name), "this prefab is never placed or spawned");
            }
        }
    }

    // Does a teleport to "link" end on a door that leads on and starts the same rule?
    bool is_sent_on(const Rule& rule, const Action& a) const {
        const auto has = [](u64 mask, u32 prefab) { return mask == 0u || (mask >> prefab & 1u) != 0u; };
        const u64 doors = a.target == Action::Target::A ? rule.b : (a.target == Action::Target::B ? rule.a : rule.a | rule.b);
        const u64 movers = a.target == Action::Target::A ? rule.a : (a.target == Action::Target::B ? rule.b : a.selector);
        for (usize l = 0; l < bp_.levels.size(); ++l) {
            const std::vector<Placement>& all = bp_.levels[l].entities;
            for (const Placement& door : all) {
                if ((rule.levels >> l & 1u) == 0u || door.link >= all.size() || !has(doors, door.prefab)) {
                    continue;
                }
                const Placement& partner = all[door.link];
                for (u32 m = 0; partner.link < all.size() && has(doors, partner.prefab) && m < bp_.prefabs.size(); ++m) {
                    const Vec2 half = bp_.prefabs[m].half;
                    const f32 rise = bp_.side_view ? half.y - partner.half.y : 0.0f;  // Stands on the floor
                    if (has(movers, m) && std::fabs(a.offset.x) < half.x + partner.half.x &&
                        std::fabs(a.offset.y + rise) < half.y + partner.half.y) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    // Once a rule has destroyed something, the rules after it no longer see its touches.
    void check_shadowed_rules() {
        const auto destroys = [&](const Rule& rule) {
            for (const Action& a : rule.actions) {
                if (a.type == ActionType::Wait) {
                    return false;
                }
                const u64 party = a.target == Action::Target::A ? rule.a : (a.target == Action::Target::B ? rule.b : 0u);
                if (a.type == ActionType::Destroy && party != 0u && (party & bp_.player_mask) == 0u) {
                    return true;
                }
            }
            return false;
        };
        const auto within = [](u64 part, u64 whole) { return (part & ~whole) == 0u; };
        for (usize j = 1; j < bp_.rules.size(); ++j) {
            const Rule& later = bp_.rules[j];
            for (usize i = 0; i < j && later.event == EventType::Touch; ++i) {
                const Rule& first = bp_.rules[i];
                if (first.event != EventType::Touch || first.once || !first.conditions.empty() || first.sides != SIDE_ANY ||
                    (later.levels & ~first.levels) != 0u || !destroys(first) ||
                    !((within(later.a, first.a) && within(later.b, first.b)) || (within(later.a, first.b) && within(later.b, first.a)))) {
                    continue;
                }
                warn("rule_shadowed", join("/rules", j),
                     "this rule never runs: rule " + std::to_string(i) + (first.id.empty() ? std::string() : " \"" + first.id + "\"") +
                         " destroys one of the two first, and what is destroyed touches nothing anymore",
                     "move this rule before the other one, or put its actions into it");
                break;
            }
        }
    }

    void check_level(usize index) {
        const Level& level = bp_.levels[index];
        bool has_player = false;
        u32 players[2]{};
        for (const Source& source : sources_) {
            if (source.level != index) {
                continue;
            }
            const Placement& e = level.entities[source.entity];
            const Prefab& p = bp_.prefabs[e.prefab];
            const bool is_player = (bp_.player_mask >> e.prefab & 1u) != 0u;
            has_player = has_player || is_player;
            if (is_player && ++players[p.controller.player] == 2u) {
                warn("several_players", source.path, "the level has several players that all move with the same keys",
                     "for a second person, give one of them \"player\": 2 in its \"controller\"");
            }
            if (p.body != Body::Kinematic && p.body != Body::Dynamic) {
                continue;
            }
            for (const Placement& other : level.entities) {
                const Prefab& q = bp_.prefabs[other.prefab];
                if (q.body != Body::Static || q.one_way) {
                    continue;
                }
                const f32 overlap_x = e.half.x + other.half.x - std::fabs(e.position.x - other.position.x);
                const f32 overlap_y = e.half.y + other.half.y - std::fabs(e.position.y - other.position.y);
                if (overlap_x > 0.02f && overlap_y > 0.02f) {
                    diag_.add(is_player ? Severity::Error : Severity::Warning, "spawn_blocked", source.path,
                              "\"" + p.name + "\" starts inside the solid \"" + q.name + "\"",
                              "move it into free space");
                    break;
                }
            }
        }
        if (!has_player && bp_.player_mask != 0u) {
            error("no_player", join("/levels", index), "this level has no player",
                  "place a prefab that has a \"controller\"");
        }
    }

    struct Source {
        usize entity;
        usize level;
        std::string path;
    };

    Diagnostics& diag_;
    Blueprint bp_{};
    Background background_{};  // Defaults of the levels, from the settings
    CameraSettings camera_{};
    u32 music_ = kNone;
    u64 referenced_ = 0u;    // Prefabs that rules or behaviors look for individually
    u64 used_prefabs_ = 0u;  // Prefabs that can appear in the game
    std::vector<std::pair<u32, std::string>> projectile_users_;
    std::vector<Source> sources_;
    // Of the level that is being read.
    struct Link {
        usize from;
        std::string to;
        std::string path;
    };
    std::vector<std::pair<std::string, usize>> ids_;
    std::vector<Link> links_;
    std::vector<std::string> link_users_;  // Paths of the teleports to "link"
    bool has_links_ = false;
};

}  // namespace

std::vector<std::string_view> blueprint_keywords() {
    std::vector<std::string_view> all;
    const auto add = [&](const auto& table) {
        for (const auto& entry : table) {
            all.push_back(entry.name);
        }
    };
    const auto add_members = [&](const auto& table) {
        for (const auto& entry : table) {
            std::string_view rest = entry.members;
            while (!rest.empty()) {
                const usize end = std::min(rest.find(' '), rest.size());
                std::string_view name = rest.substr(0, end);
                rest.remove_prefix(std::min(end + 1u, rest.size()));
                if (name.back() == '!') {
                    name.remove_suffix(1u);
                }
                all.push_back(name);
            }
        }
    };
    add(kShapes);
    add(kBodies);
    add(kExits);
    add(kTags);
    add(kAxes);
    add(kAims);
    add(kControllers);
    add(kButtons);
    add(kSides);
    add(kOps);
    add(kAnchors);
    add(kBuiltins);
    add(kWaves);
    add(kPoses);
    add(kCues);
    add(kTurns);
    add(kCameras);
    add(kLayers);
    add(kParticles);
    add(kZones);
    add(kBehaviors);
    add(kEvents);
    add(kActions);
    add_members(kZones);
    add_members(kBehaviors);
    add_members(kEvents);
    add_members(kActions);
    return all;
}

bool compile_blueprint(const json::Value& document, Blueprint& out, Diagnostics& diagnostics) {
    Diagnostics found;
    Compiler compiler(found);
    compiler.run(document);
    const bool ok = found.ok();
    diagnostics.append(found);
    if (ok) {
        out = compiler.take();
    }
    return ok;
}

bool load_blueprint(std::string_view text, Blueprint& out, Diagnostics& diagnostics, json::Value* document) {
    json::Value doc;
    json::ParseError parse_error;
    if (!json::parse(text, doc, parse_error)) {
        diagnostics.add(Severity::Error, "invalid_json", "",
                        "line " + std::to_string(parse_error.line) + ", column " +
                            std::to_string(parse_error.column) + ": " + parse_error.message);
        return false;
    }
    if (!compile_blueprint(doc, out, diagnostics)) {
        return false;
    }
    if (document != nullptr) {
        *document = std::move(doc);
    }
    return true;
}

}  // namespace geai::game
