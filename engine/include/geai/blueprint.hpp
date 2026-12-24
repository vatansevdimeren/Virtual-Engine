#pragma once

#include "geai/audio.hpp"
#include "geai/json.hpp"
#include "geai/observer.hpp"
#include "geai/types.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace geai::game {

// ============================================================================
// GameBlueprint: the engine's declarative game format ("geai.blueprint/1")
//
// JSON text -> strict validation -> this compiled form, in which all names are resolved to indices.
// GameRuntime executes it. blueprint_reference() documents the JSON for authors (human or AI).
// ============================================================================

inline constexpr std::string_view kBlueprintFormat = "geai.blueprint/1";
inline constexpr u32 kTicksPerSecond = 60u;
inline constexpr f32 kTickSeconds = 1.0f / 60.0f;

inline constexpr u32 kMaxPrefabs = 64u;
inline constexpr u32 kMaxVars = 32u;
inline constexpr u32 kMaxRules = 128u;
inline constexpr u32 kMaxConditions = 6u;
inline constexpr u32 kMaxActions = 12u;
inline constexpr u32 kMaxBehaviors = 4u;
inline constexpr u32 kMaxPathPoints = 16u;
inline constexpr u32 kMaxLevels = 32u;
inline constexpr u32 kMaxEntitiesPerLevel = 2048u;
inline constexpr u32 kSpawnHeadroom = 512u;  // Entities that rules and weapons can add to a level
inline constexpr u32 kMaxHudItems = 32u;
inline constexpr u32 kMaxHudConditions = 3u;
inline constexpr u32 kMaxSprites = 64u;
inline constexpr u32 kMaxSpriteSize = 64u;   // Pixels
inline constexpr u32 kMaxFrames = 32u;       // Per sprite
inline constexpr u32 kMaxSounds = 64u;       // Built-in ones included
inline constexpr u32 kMaxMusic = 16u;
inline constexpr u32 kMaxBackLayers = 4u;
inline constexpr u32 kMaxShots = 16u;        // Projectiles per shot
inline constexpr f32 kMaxCoordinate = 4096.0f;
inline constexpr f32 kMaxSpeed = 60.0f;      // One unit per tick
inline constexpr u32 kNone = 0xFFFFFFFFu;
inline constexpr u32 kUntilNext = 0xFFFFFFFFu;  // Ticks of a message that stays until the next one

enum class Shape : u8 { Rect, Circle, Triangle, Diamond };
enum class Body : u8 { Static, Kinematic, Dynamic, Sensor };
enum class ExitPolicy : u8 { Clamp, Wrap, Destroy, LoseLife, Ignore };
enum class Axis : u8 { X, Y, Both };
enum class ControllerType : u8 { None, Platformer, TopDown, Vehicle, Grid };
enum class Aim : u8 { Facing, Left, Right, Up, Down, Mouse, Target };
enum class BehaviorType : u8 { Patrol, Chase, Path, Linear, Bounce, Shoot, Hop, Lifetime };
enum class EventType : u8 { Touch, Timer, LevelStart, Key, Click, Destroyed, LeaveBounds, Condition, TouchEnd };
enum class ConditionType : u8 { Var, Count, Chance, Pressed, Held, Health };
enum class CompareOp : u8 { Eq, Ne, Lt, Le, Gt, Ge };
enum class Anchor : u8 { TopLeft, Top, TopRight, Center, BottomLeft, Bottom, BottomRight };
enum class ActionType : u8 {
    Destroy, Damage, Heal, Spawn, Become, SetVelocity, Teleport, Checkpoint,
    SetVar, AddVar, Message, LoseLife, Win, Lose, NextLevel, GotoLevel, RestartLevel,
    Push, Wait, Sound, Music, Particles, Shake, Flash, Popup, SubVar, MulVar, DivVar
};
enum class CameraMode : u8 { Follow, Fixed, Rooms, Scroll };
enum class ZoneType : u8 { None, Ladder, Water, Wind };
enum class Turn : u8 { None, Facing, Spin };         // How the picture of a prefab is rotated
enum class Pose : u8 { Idle, Run, Jump, Fall, Hurt, Climb, Shoot, Up, Down, IdleUp, IdleDown };  // Animations of a sprite
inline constexpr u32 kPoseCount = 11u;
enum class LayerKind : u8 { Hills, Mountains, City, Trees, Clouds };
enum class ParticleStyle : u8 { Burst, Sparks, Smoke, Confetti };
// Moments for which a prefab can have a sound.
enum class Cue : u8 { Jump, Shoot, Hurt, Destroyed, Dash, Land };
inline constexpr u32 kCueCount = 6u;

// Sides of entity b on which entity a touches it (bit mask).
enum Side : u8 { SIDE_LEFT = 1, SIDE_RIGHT = 2, SIDE_TOP = 4, SIDE_BOTTOM = 8, SIDE_ANY = 15 };

// Logical input buttons (bit mask), independent of the physical keys.
enum Button : u16 {
    BUTTON_LEFT = 1u << 0u,
    BUTTON_RIGHT = 1u << 1u,
    BUTTON_UP = 1u << 2u,
    BUTTON_DOWN = 1u << 3u,
    BUTTON_JUMP = 1u << 4u,
    BUTTON_FIRE = 1u << 5u,
    BUTTON_ACTION = 1u << 6u,
    BUTTON_MOUSE = 1u << 7u,
};

// Variables: indices below kMaxVars are the blueprint's own, the rest are built in.
enum BuiltinVar : u32 {
    VAR_LIVES = 1000,
    VAR_LEVEL,      // 1-based
    VAR_TIME,       // Whole seconds since the level started
    VAR_TIME_LEFT,  // Whole seconds until settings.time_limit runs out
    VAR_HEALTH,     // Health of the player
};

struct Controller {
    ControllerType type = ControllerType::None;
    Axis axis = Axis::Both;       // TopDown only
    f32 speed = 8.0f;
    f32 acceleration = 80.0f;     // units/s^2; also used for braking
    f32 air_control = 0.7f;       // Fraction of the acceleration available in the air
    f32 jump_height = 3.0f;       // units
    f32 jump_cut = 0.45f;         // Upward speed kept when the jump button is released early
    u32 coyote_ticks = 6u;
    u32 buffer_ticks = 6u;
    u32 max_jumps = 1u;
    bool auto_run = false;
    bool wall_jump = false;       // Platformer: slides down walls and jumps off them
    f32 climb_speed = 5.0f;       // Platformer: on ladders
    f32 dash_speed = 0.0f;        // Platformer and TopDown; 0 = cannot dash
    u32 dash_ticks = 9u;
    u32 dash_cooldown_ticks = 36u;
    u16 dash_button = BUTTON_ACTION;
    f32 turn_speed = 200.0f;      // Vehicle: degrees per second
    f32 drag = 1.0f;              // Vehicle: share of the speed lost per second without thrust
    f32 grip = 1.0f;              // Vehicle: 0 = slides like a space ship, 1 = like on rails
    f32 cell = 1.0f;              // Grid: length of a step
    u32 step_ticks = 9u;          // Grid: duration of a step
    bool keep_moving = false;     // Grid: goes on in the last direction (snake)
    bool follow_mouse = false;    // TopDown: goes to the mouse pointer instead of using keys
    u32 player = 0u;              // 1 = controlled by the second player's keys
};

struct Weapon {
    u32 projectile = kNone;       // Prefab index
    f32 speed = 16.0f;
    u32 cooldown_ticks = 15u;
    Aim aim = Aim::Facing;
    u32 count = 1u;               // Projectiles per shot, spread evenly over an angle
    f32 spread = 0.0f;            // Degrees
    u32 ammo = kNone;             // Variable that every shot uses up
    u32 ammo_per_shot = 1u;
};

struct Behavior {
    BehaviorType type = BehaviorType::Patrol;
    Axis axis = Axis::X;
    Aim aim = Aim::Facing;
    bool turn_at_edges = true;
    bool find_way = false;        // Chase: goes around solids
    bool away = false;            // Chase: flees instead
    bool needs_sight = false;     // Chase / Shoot: solids hide the target
    f32 view_angle = 360.0f;      // Chase / Shoot: degrees around the direction it faces
    u32 count = 1u;               // Shoot
    f32 spread = 0.0f;            // Shoot: degrees
    bool loop = false;            // Path: return to the first point instead of reversing
    f32 speed = 2.0f;
    f32 range = 0.0f;             // Patrol: distance from the start (0 = until blocked)
    f32 radius = 0.0f;            // Chase / Shoot: sight distance (0 = unlimited)
    u32 every_ticks = 60u;        // Shoot / Hop
    u32 lifetime_ticks = 0u;
    u32 projectile = kNone;
    u64 targets = 0u;             // Prefab mask: chased, aimed at, or bounced off
    Vec2 direction{};
    u32 point_count = 0u;
    Vec2 points[kMaxPathPoints]{};
};

// Pixel art. Pixel 0 is transparent, others are palette index + 1.
struct Sprite {
    std::string name;
    u32 width = 0u;
    u32 height = 0u;
    u32 frame_count = 0u;
    f32 fps = 8.0f;
    std::vector<observer::Color> palette;
    std::vector<u8> pixels;                    // frame_count * height * width, first row on top
    std::vector<u8> poses[kPoseCount];         // Frame numbers; Idle is never empty
};

struct Zone {
    ZoneType type = ZoneType::None;
    Vec2 speed{};                 // Wind: carries things along with this speed
};

struct Prefab {
    std::string name;
    u32 text = kNone;             // Index into Blueprint::texts; drawn on it
    observer::Color text_color{255, 255, 255};
    u32 text_scale = 1u;
    bool text_above = false;      // Over the box instead of in it
    bool health_bar = false;      // Shown while it is damaged
    u32 tag = 0u;                 // ecs::EntityTag
    Vec2 half{0.5f, 0.5f};
    Shape shape = Shape::Rect;
    observer::Color color{200, 200, 200};
    Body body = Body::Static;
    bool one_way = false;
    bool visible = true;
    bool destroy_on_solid = false;
    bool mergeable = false;       // Computed: tiles of this prefab may be fused into larger boxes
    i32 health = 1;
    u32 invulnerable_ticks = 0u;
    f32 gravity_scale = 1.0f;
    f32 bounciness = 0.0f;        // Dynamic bodies
    ExitPolicy on_exit = ExitPolicy::Destroy;
    Controller controller{};
    Weapon weapon{};
    std::vector<Behavior> behaviors;
    u32 sprite = kNone;
    f32 sprite_scale = 1.0f;      // Size of the picture relative to the box
    Turn turn = Turn::None;
    f32 spin = 0.0f;              // Degrees per second, for Turn::Spin
    Zone zone{};                  // Sensors only
    f32 friction = 1.0f;          // Solids: 0 = ice; how fast those on top can change their speed
    f32 conveyor = 0.0f;          // Solids, side view: speed at which things on top are moved
    f32 spring = 0.0f;            // Solids, side view: throws what lands on it this high (units)
    u32 cues[kCueCount] = {kNone, kNone, kNone, kNone, kNone, kNone};  // Index into Blueprint::sounds
};

struct BackLayer {
    LayerKind kind = LayerKind::Hills;
    observer::Color color{40, 50, 70};
    f32 height = 0.4f;            // Share of the picture's height
    f32 parallax = 0.3f;          // 0 = does not move, 1 = moves like the level
};

struct Background {
    observer::Color top{16, 20, 30};
    observer::Color bottom{16, 20, 30};
    u32 stars = 0u;
    std::vector<BackLayer> layers;  // Back to front
};

struct CameraSettings {
    CameraMode mode = CameraMode::Follow;
    Vec2 speed{};                 // Scroll: units per second
};

struct Placement {
    u32 prefab = 0u;
    Vec2 position{};
    Vec2 half{};
    u32 text = kNone;             // Instead of the prefab's
    u32 link = kNone;             // Placement in the same level to which this one leads (a door)
};

struct Level {
    std::string name;
    std::string message;
    AABB bounds{};
    std::vector<Placement> entities;
    Background background{};
    CameraSettings camera{};
    u32 music = kNone;            // Index into Blueprint::music; kNone = silence
};

// A number in a rule: fixed, the value of a variable, or random between value and max.
struct Operand {
    i32 value = 0;
    i32 max = 0;
    u32 var = kNone;
    bool random = false;
};

struct Condition {
    ConditionType type = ConditionType::Var;
    CompareOp op = CompareOp::Eq;
    u32 var = kNone;
    u64 selector = 0u;
    Operand value{};
    f32 chance = 1.0f;
    u16 button = 0u;              // Pressed, Held
    u32 party = kNone;            // Health: 0 = a, 1 = b, kNone = the weakest of the selector
};

struct Action {
    enum class Target : u8 { None, A, B, Selector };
    enum class Place : u8 { None, Point, Area, A, B, Player, Start, Mouse, Link };

    ActionType type = ActionType::Destroy;
    Target target = Target::None;
    Place place = Place::None;
    bool has_x = false;
    bool has_y = false;
    u64 selector = 0u;
    u32 prefab = kNone;
    u32 var = kNone;
    i32 value = 0;
    Operand operand{};            // Damage, Heal, SetVar and the other calculations
    u32 ticks = 0u;
    u32 text = kNone;             // Index into Blueprint::texts
    u32 sound = kNone;            // Index into Blueprint::sounds or, for Music, ::music
    f32 amount = 0.0f;            // Push: speed; Shake: units; Sound: volume
    u32 count = 0u;               // Particles
    ParticleStyle style = ParticleStyle::Burst;
    bool has_color = false;
    observer::Color color{255, 255, 255};
    AABB area{};                  // Point uses area.min
    Vec2 offset{};
    Vec2 velocity{};
};

struct Rule {
    std::string id;
    EventType event = EventType::Touch;
    bool stay = false;            // Touch: every tick instead of only the first
    bool once = false;            // At most once per level start
    u8 sides = SIDE_ANY;
    u16 button = 0u;
    u32 every_ticks = 60u;
    u32 delay_ticks = 0u;
    u64 a = 0u;                   // Prefab masks
    u64 b = 0u;
    u32 levels = 0xFFFFFFFFu;     // Bit i = level i
    std::vector<Condition> conditions;
    std::vector<Action> actions;
    std::vector<Action> otherwise;  // "else": run when the conditions do not hold
};

struct HudItem {
    u32 text = kNone;
    Anchor anchor = Anchor::TopLeft;
    observer::Color color{255, 255, 255};
    u32 scale = 1u;
    u32 bar_var = kNone;          // A bar; the text is then its label
    Operand bar_max{};            // Fixed or a variable
    f32 bar_width = 60.0f;        // Pixels of the 640x360 picture
    u64 bar_of = 0u;              // A bar for the health of the first of these things, e.g. a boss
    u32 levels = 0xFFFFFFFFu;     // Bit i = level i
    std::vector<Condition> conditions;  // Only shown while they hold
};

struct Blueprint {
    std::string title;
    std::string description;
    u64 seed = 1u;

    bool side_view = false;
    bool restart_on_death = false;
    f32 gravity = 0.0f;
    Vec2 view_size{32.0f, 18.0f};
    i32 lives = 3;
    u32 time_limit_ticks = 0u;
    std::string win_text;
    std::string lose_text;

    std::vector<std::string> var_names;
    std::vector<i32> var_values;
    std::vector<Prefab> prefabs;
    std::vector<Level> levels;
    std::vector<Rule> rules;
    std::vector<HudItem> hud;
    std::vector<std::string> texts;
    std::vector<Sprite> sprites;
    std::vector<audio::Sound> sounds;   // Own sounds, then the built-in ones that are used
    std::vector<audio::Music> music;
    bool continues = false;             // Goes on at the reached level when it is opened again
    bool two_players = false;           // Some prefab belongs to the second player
    u32 saved_vars = 0u;                // Bit i: variable i is remembered between games
    bool default_effects = true;        // Usual sounds and particles without any rules
    // Sounds of the game itself; kNone = silent.
    u32 win_sound = kNone;
    u32 lose_sound = kNone;
    u32 level_sound = kNone;
    u32 checkpoint_sound = kNone;
    u32 empty_sound = kNone;            // Shooting without ammunition

    u64 player_mask = 0u;         // Prefabs with a controller
    u32 find_prefab(std::string_view name) const noexcept;
    u32 max_level_entities() const noexcept;
};

// ============================================================================
// Diagnostics (machine readable, made to be fed back to the author of the blueprint)
// ============================================================================

enum class Severity : u8 { Error, Warning };

struct Diagnostic {
    Severity severity = Severity::Error;
    std::string code;     // Stable identifier such as "unknown_member"
    std::string path;     // JSON pointer into the blueprint
    std::string message;
    std::string hint;     // How to fix it; may be empty
};

struct Diagnostics {
    static constexpr u32 kMaxItems = 60u;

    std::vector<Diagnostic> items;
    u32 error_count = 0u;
    u32 warning_count = 0u;

    bool ok() const noexcept { return error_count == 0u; }
    bool has(std::string_view code) const noexcept;

    // Counts everything but stores at most kMaxItems (errors replace warnings when full).
    void add(Severity severity, std::string code, std::string path, std::string message,
             std::string hint = {});
    void append(const Diagnostics& other);

    // {"ok":false,"errors":1,"warnings":0,"items":[{"severity":...,"code":...,"path":...}]}
    std::string to_json() const;
    std::string to_text() const;
};

// Validates the document and compiles it. out is only written if there are no errors.
bool compile_blueprint(const json::Value& document, Blueprint& out, Diagnostics& diagnostics);

// Parses and compiles JSON text. On success document (if given) receives the parsed JSON.
bool load_blueprint(std::string_view text, Blueprint& out, Diagnostics& diagnostics,
                    json::Value* document = nullptr);

// Complete description of the format, written for a language model.
const std::string& blueprint_reference();

// Every type, event, action, tag, ... name the parser accepts, to check the reference for gaps.
std::vector<std::string_view> blueprint_keywords();

// A small valid blueprint that shows most features.
std::string_view blueprint_example() noexcept;

}  // namespace geai::game
