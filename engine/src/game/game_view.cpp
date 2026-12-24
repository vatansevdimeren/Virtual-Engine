#include "geai/game_view.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace geai::game {

namespace {

using observer::Color;
using observer::SoftwareRenderer;

constexpr i32 kLineGap = 3;

enum class Align : u8 { Left, Center, Right };
struct TextBlock {
    i32 width;
    i32 height;  // With the gap after the last line
};
constexpr f32 kDt = kTickSeconds;

Color shade(Color c, i32 delta) noexcept {
    const auto channel = [&](u8 v) { return static_cast<u8>(std::clamp(static_cast<i32>(v) + delta, 0, 255)); };
    return {channel(c.r), channel(c.g), channel(c.b)};
}

i32 to_pixel(f32 v) noexcept {
    return static_cast<i32>(std::floor(std::clamp(v, -1.0e6f, 1.0e6f) + 0.5f));
}

struct PixelBox {
    i32 x0, y0, x1, y1;
};

PixelBox pixel_box(const Camera& camera, AABB box) noexcept {
    const Vec2 a = camera.to_screen({box.min.x, box.max.y});
    const Vec2 b = camera.to_screen({box.max.x, box.min.y});
    PixelBox p{to_pixel(a.x), to_pixel(a.y), to_pixel(b.x) - 1, to_pixel(b.y) - 1};
    p.x1 = std::max(p.x0, p.x1);  // Tiny things stay visible
    p.y1 = std::max(p.y0, p.y1);
    return p;
}

// ----------------------------------------------------------------------------
// Backgrounds
// ----------------------------------------------------------------------------

u32 hash_of(i32 a, i32 b) noexcept {
    return static_cast<u32>(splitmix64((static_cast<u64>(static_cast<u32>(a)) << 32u) | static_cast<u32>(b)) >> 32u);
}

// Smooth hills through random heights at whole numbers, 0 to 1.
f32 ridge(f32 x, i32 seed, bool pointed) noexcept {
    const f32 whole = std::floor(x);
    f32 t = x - whole;
    const f32 a = static_cast<f32>(hash_of(static_cast<i32>(whole), seed) % 1000u) / 999.0f;
    const f32 b = static_cast<f32>(hash_of(static_cast<i32>(whole) + 1, seed) % 1000u) / 999.0f;
    t = pointed ? t : t * t * (3.0f - 2.0f * t);
    return a + (b - a) * t;
}

i32 floor_div(i32 a, i32 b) noexcept {
    return a / b - (a % b != 0 && (a < 0) != (b < 0) ? 1 : 0);
}

void draw_layer(SoftwareRenderer& canvas, const BackLayer& layer, i32 seed, i32 w, i32 h, f32 shift, u64 tick) noexcept {
    const f32 size = layer.height * static_cast<f32>(h);
    const i32 offset = to_pixel(shift);
    const f32 unit = static_cast<f32>(h) / 360.0f;  // Looks the same at every resolution
    switch (layer.kind) {
        case LayerKind::Hills:
        case LayerKind::Mountains: {
            const bool pointed = layer.kind == LayerKind::Mountains;
            const f32 wide = (pointed ? 70.0f : 130.0f) * unit;
            for (i32 x = 0; x < w; ++x) {
                const f32 at = static_cast<f32>(x + offset) / wide;
                const f32 top = size * (0.45f + 0.4f * ridge(at, seed, pointed) + 0.15f * ridge(at * 2.7f, seed + 7, pointed));
                canvas.fill_rect(x, h - to_pixel(top), x, h - 1, layer.color);
                if (pointed && top > size * 0.8f) {
                    canvas.fill_rect(x, h - to_pixel(top), x, h - to_pixel(size * 0.8f), shade(layer.color, 45));  // Snow
                }
            }
            break;
        }
        case LayerKind::City: {
            const i32 wide = std::max(8, to_pixel(46.0f * unit));
            const Color window = shade(layer.color, 60);
            for (i32 n = floor_div(offset, wide); n * wide - offset < w; ++n) {
                const u32 dice = hash_of(n, seed);
                const i32 x0 = n * wide - offset;
                const i32 x1 = x0 + wide - 1 - static_cast<i32>(dice % 3u) * wide / 12;
                const i32 y0 = h - to_pixel(size * (0.4f + 0.6f * static_cast<f32>((dice >> 8u) % 100u) / 100.0f));
                canvas.fill_rect(x0, y0, x1, h - 1, layer.color);
                const i32 step = std::max(4, to_pixel(9.0f * unit));
                for (i32 y = y0 + step / 2; y + step / 2 < h; y += step) {
                    for (i32 x = x0 + step / 2; x + step / 2 <= x1; x += step) {
                        if (hash_of(n * 64 + (x - x0) / step, seed + (y - y0) / step) % 3u == 0u) {
                            canvas.fill_rect(x, y, x + step / 3, y + step / 2 - 1, window);
                        }
                    }
                }
            }
            break;
        }
        case LayerKind::Trees: {
            const i32 wide = std::max(6, to_pixel(34.0f * unit));
            canvas.fill_rect(0, h - to_pixel(size * 0.25f), w - 1, h - 1, layer.color);
            for (i32 n = floor_div(offset, wide) - 1; n * wide - offset < w; ++n) {
                const u32 dice = hash_of(n, seed);
                const i32 tall = to_pixel(size * (0.6f + 0.4f * static_cast<f32>(dice % 100u) / 100.0f));
                const i32 x = n * wide - offset + static_cast<i32>((dice >> 8u) % static_cast<u32>(wide / 3 + 1));
                for (i32 part = 0; part < 3; ++part) {  // A fir: three triangles
                    const i32 half = wide * (4 + 2 * part) / 14;
                    const i32 top = h - tall + tall * part * 22 / 100;
                    canvas.fill_triangle(x + wide / 2 - half, top, x + wide / 2 + half, top + tall * 45 / 100, layer.color);
                }
                canvas.fill_rect(x + wide / 2 - wide / 16, h - tall / 2, x + wide / 2 + wide / 16, h - 1, layer.color);
            }
            break;
        }
        case LayerKind::Clouds:
        default: {
            const i32 wide = std::max(16, to_pixel(170.0f * unit));
            const i32 moved = offset + to_pixel(static_cast<f32>(tick % 1000000u) * 0.12f * unit);
            for (i32 n = floor_div(moved, wide) - 1; n * wide - moved < w; ++n) {
                const u32 dice = hash_of(n, seed);
                const i32 x = n * wide - moved + static_cast<i32>(dice % static_cast<u32>(wide / 2));
                const i32 y = to_pixel(size * (0.1f + 0.8f * static_cast<f32>((dice >> 10u) % 100u) / 100.0f));
                const i32 big = std::max(4, to_pixel((14.0f + static_cast<f32>((dice >> 20u) % 12u)) * unit));
                canvas.fill_ellipse(x, y, x + big * 4, y + big, layer.color);
                canvas.fill_ellipse(x + big / 2, y - big / 2, x + big * 2, y + big / 2, layer.color);
                canvas.fill_ellipse(x + big * 3 / 2, y - big * 3 / 4, x + big * 7 / 2, y + big * 3 / 4, layer.color);
            }
            break;
        }
    }
}

Color mix(Color a, Color b, i32 part, i32 whole) noexcept {
    const auto channel = [&](u8 x, u8 y) {
        return static_cast<u8>(static_cast<i32>(x) + (static_cast<i32>(y) - static_cast<i32>(x)) * part / std::max(whole, 1));
    };
    return {channel(a.r, b.r), channel(a.g, b.g), channel(a.b, b.b)};
}

void draw_background(SoftwareRenderer& canvas, const Background& back, const Camera& camera, AABB bounds, u64 tick) noexcept {
    const i32 w = static_cast<i32>(camera.width);
    const i32 h = static_cast<i32>(camera.height);
    if (back.top.r != back.bottom.r || back.top.g != back.bottom.g || back.top.b != back.bottom.b) {
        for (i32 y = 0; y < h; ++y) {
            canvas.fill_rect(0, y, w - 1, y, mix(back.top, back.bottom, y, h - 1));
        }
    }
    const Vec2 moved = (camera.center - bounds.center()) * camera.scale;
    for (u32 n = 0; n < back.stars; ++n) {
        const u32 dice = hash_of(static_cast<i32>(n), 4711);
        const f32 depth = 0.02f + 0.06f * static_cast<f32>(n % 3u);
        const auto wrapped = [](f32 at, i32 size) noexcept {
            const f32 s = static_cast<f32>(size);
            return static_cast<i32>(at - std::floor(at / s) * s);
        };
        const i32 x = wrapped(static_cast<f32>(dice % 8192u) - moved.x * depth, w);
        const i32 y = wrapped(static_cast<f32>((dice >> 13u) % 8192u) + moved.y * depth, h);
        const i32 light = 110 + static_cast<i32>(n % 3u) * 50 + ((tick / 20u + n) % 13u == 0u ? -60 : 0);  // Some twinkle
        const u8 v = static_cast<u8>(std::clamp(light, 0, 255));
        canvas.set_pixel(x, y, {v, v, static_cast<u8>(std::min(light + 20, 255))});
    }
    for (usize i = 0; i < back.layers.size(); ++i) {
        draw_layer(canvas, back.layers[i], 100 + static_cast<i32>(i) * 31, w, h, moved.x * back.layers[i].parallax, tick);
    }
}

// ----------------------------------------------------------------------------
// Things
// ----------------------------------------------------------------------------

// Where a picture goes: center and half size in pixels, and how it is turned.
struct Placed {
    f32 x, y, half_w, half_h;
    f32 cos = 1.0f;
    f32 sin = 0.0f;
    bool turned = false;
};

// Calls plot(x, y, u, v) for all pixels, u and v from 0 to 1 (v downwards).
template <typename Fn>
void for_pixels(const Camera& camera, const Placed& p, Fn&& plot) noexcept {
    const f32 reach_x = p.turned ? std::fabs(p.cos) * p.half_w + std::fabs(p.sin) * p.half_h : p.half_w;
    const f32 reach_y = p.turned ? std::fabs(p.sin) * p.half_w + std::fabs(p.cos) * p.half_h : p.half_h;
    const i32 x0 = std::max(to_pixel(p.x - reach_x), 0);
    const i32 y0 = std::max(to_pixel(p.y - reach_y), 0);
    const i32 x1 = std::min(std::max(to_pixel(p.x + reach_x) - 1, to_pixel(p.x - reach_x)), static_cast<i32>(camera.width) - 1);
    const i32 y1 = std::min(std::max(to_pixel(p.y + reach_y) - 1, to_pixel(p.y - reach_y)), static_cast<i32>(camera.height) - 1);
    for (i32 y = y0; y <= y1; ++y) {
        for (i32 x = x0; x <= x1; ++x) {
            const f32 dx = static_cast<f32>(x) + 0.5f - p.x;
            const f32 dy = static_cast<f32>(y) + 0.5f - p.y;
            const f32 u = (dx * p.cos - dy * p.sin) / (2.0f * p.half_w) + 0.5f;
            const f32 v = (dx * p.sin + dy * p.cos) / (2.0f * p.half_h) + 0.5f;
            if (p.turned && (u < 0.0f || u >= 1.0f || v < 0.0f || v >= 1.0f)) {
                continue;
            }
            plot(x, y, std::clamp(u, 0.0f, 0.99999f), std::clamp(v, 0.0f, 0.99999f));
        }
    }
}

u32 frame_of(const Sprite& sprite, const GameRuntime& game, u32 dense) noexcept {
    const Actor& actor = game.actor_at(dense);
    const Prefab& prefab = game.prefab_at(dense);
    const Vec2 v{game.world().velocities().vel_x[dense], game.world().velocities().vel_y[dense]};
    const bool walks = game.blueprint().side_view && prefab.gravity_scale > 0.0f && prefab.body == Body::Kinematic;
    const auto has = [&](Pose p) { return !sprite.poses[static_cast<usize>(p)].empty(); };
    // For a moment after a shot of the player or of a creature.
    constexpr u32 kShotTicks = 10u;
    bool shoots = prefab.weapon.projectile != kNone && actor.cooldown > 0u && actor.cooldown + kShotTicks > prefab.weapon.cooldown_ticks;
    for (usize slot = 0; slot < prefab.behaviors.size(); ++slot) {
        shoots = shoots || (prefab.behaviors[slot].type == BehaviorType::Shoot && actor.timers[slot] < kShotTicks &&
                            actor.age > actor.timers[slot] + 1u);
    }
    const bool vertical = !walks && std::fabs(actor.facing.y) > std::fabs(actor.facing.x);
    Pose pose = Pose::Idle;
    if (actor.hurt > 0u && !sprite.poses[static_cast<usize>(Pose::Hurt)].empty()) {
        pose = Pose::Hurt;
    } else if (shoots && has(Pose::Shoot)) {
        pose = Pose::Shoot;
    } else if ((actor.flags & ACTOR_CLIMBING) != 0u && has(Pose::Climb)) {
        pose = Pose::Climb;
        if (v.length() < 0.3f) {
            return sprite.poses[static_cast<usize>(Pose::Climb)][0];  // Holds on
        }
    } else if (walks && (actor.flags & (ACTOR_GROUNDED | ACTOR_CLIMBING | ACTOR_SWIMMING)) == 0u && actor.age > 2u) {
        pose = v.y > 0.0f ? Pose::Jump : Pose::Fall;
        if (pose == Pose::Fall && sprite.poses[static_cast<usize>(pose)].empty()) {
            pose = Pose::Jump;
        }
    } else if ((walks && (actor.flags & ACTOR_CLIMBING) == 0u ? std::fabs(v.x) : v.length()) > 0.3f) {
        const Pose way = actor.facing.y > 0.0f ? Pose::Up : Pose::Down;
        pose = vertical && has(way) ? way : Pose::Run;
    } else if (vertical) {
        const Pose way = actor.facing.y > 0.0f ? Pose::IdleUp : Pose::IdleDown;
        pose = has(way) ? way : Pose::Idle;
        if (const Pose walk = actor.facing.y > 0.0f ? Pose::Up : Pose::Down; pose == Pose::Idle && has(walk)) {
            return sprite.poses[static_cast<usize>(walk)][0];  // Keeps looking there
        }
    }
    const std::vector<u8>& own = sprite.poses[static_cast<usize>(pose)];
    const std::vector<u8>& frames = own.empty() ? sprite.poses[static_cast<usize>(Pose::Idle)] : own;
    const u64 step = static_cast<u64>(static_cast<f32>(actor.age) * sprite.fps / static_cast<f32>(kTicksPerSecond));
    return frames[static_cast<usize>(step % frames.size())];
}

void draw_sprite(SoftwareRenderer& canvas, const Camera& camera, const Sprite& sprite, u32 frame, const Placed& placed,
                 u32 columns, u32 rows, bool flip, i32 light) noexcept {
    const u8* pixels = sprite.pixels.data() + static_cast<usize>(frame) * sprite.width * sprite.height;
    for_pixels(camera, placed, [&](i32 x, i32 y, f32 u, f32 v) {
        u32 px = static_cast<u32>(u * static_cast<f32>(columns * sprite.width)) % sprite.width;
        const u32 py = static_cast<u32>(v * static_cast<f32>(rows * sprite.height)) % sprite.height;
        px = flip ? sprite.width - 1u - px : px;
        if (const u8 index = pixels[py * sprite.width + px]; index != 0u) {
            canvas.set_pixel(x, y, light == 0 ? sprite.palette[index - 1u] : shade(sprite.palette[index - 1u], light));
        }
    });
}

void draw_zone(SoftwareRenderer& canvas, const Camera& camera, const GameRuntime& game, u32 dense, const PixelBox& p) noexcept {
    const Prefab& prefab = game.prefab_at(dense);
    const u64 tick = game.total_ticks();
    const i32 unit = std::max(2, to_pixel(camera.scale));
    if (prefab.zone.type == ZoneType::Ladder) {
        const i32 rail = std::max(1, unit / 8);
        const i32 wide = std::min(p.x1 - p.x0, unit) / 2;
        const i32 middle = (p.x0 + p.x1) / 2;
        for (i32 y = p.y0 + unit / 6; y <= p.y1; y += std::max(2, unit / 3)) {
            canvas.fill_rect(middle - wide, y, middle + wide, std::min(y + rail - 1, p.y1), shade(prefab.color, -30));
        }
        canvas.fill_rect(middle - wide, p.y0, middle - wide + rail - 1, p.y1, prefab.color);
        canvas.fill_rect(middle + wide - rail + 1, p.y0, middle + wide, p.y1, prefab.color);
    } else if (prefab.zone.type == ZoneType::Water) {
        canvas.blend_rect(p.x0, p.y0, p.x1, p.y1, prefab.color, 120u);
        const i32 wave = std::max(1, unit / 10);
        for (i32 x = std::max(p.x0, 0); x <= std::min(p.x1, static_cast<i32>(camera.width) - 1) && game.blueprint().side_view; ++x) {
            const i32 y = p.y0 + to_pixel(static_cast<f32>(wave) * std::sin(static_cast<f32>(x) * 0.15f + static_cast<f32>(tick % 100000u) * 0.08f));
            canvas.fill_rect(x, y, x, y + wave - 1, shade(prefab.color, 70));
        }
    } else {
        canvas.blend_rect(p.x0, p.y0, p.x1, p.y1, prefab.color, 26u);
        const i32 w = p.x1 - p.x0 + 1;
        const i32 h = p.y1 - p.y0 + 1;
        const Vec2 speed = prefab.zone.speed;
        const Vec2 along = speed.normalized() * static_cast<f32>(unit) * 0.4f;
        const i32 count = std::clamp(w * h / (unit * unit * 2), 3, 60);
        for (i32 n = 0; n < count; ++n) {
            const u32 dice = hash_of(n, 99);
            const f32 time = static_cast<f32>(tick % 1000000u) / 60.0f * camera.scale;
            const auto inside = [](f32 at, i32 size) noexcept {
                return static_cast<i32>(at - std::floor(at / static_cast<f32>(size)) * static_cast<f32>(size));
            };
            const i32 x = p.x0 + inside(static_cast<f32>(dice % 4096u) + speed.x * time, w);
            const i32 y = p.y0 + inside(static_cast<f32>((dice >> 12u) % 4096u) - speed.y * time, h);
            canvas.draw_line(x, y, std::clamp(x - to_pixel(along.x), p.x0, p.x1), std::clamp(y + to_pixel(along.y), p.y0, p.y1),
                             shade(prefab.color, 60));
        }
    }
}

// Static things that are larger than their prefab show the picture several times.
u32 copies_of(const Prefab& prefab, f32 size, f32 one) noexcept {
    const bool fixed = prefab.body == Body::Static || prefab.zone.type != ZoneType::None;
    return fixed && one > 0.0f ? static_cast<u32>(std::clamp(size / one + 0.5f, 1.0f, 4096.0f)) : 1u;
}

void draw_entity(SoftwareRenderer& canvas, const Camera& camera, const GameRuntime& game, u32 dense) noexcept {
    const Prefab& prefab = game.prefab_at(dense);
    const Actor& actor = game.actor_at(dense);
    const auto& tr = game.world().transforms();
    const auto& col = game.world().colliders();
    const Vec2 half{col.half_w[dense], col.half_h[dense]};
    const f32 grow = prefab.sprite != kNone ? prefab.sprite_scale : 1.0f;
    const f32 margin = prefab.turn != Turn::None ? 1.5f * std::max(half.x, half.y) * grow : 0.0f;
    const PixelBox p = pixel_box(camera, AABB::from_center_half_extents({tr.pos_x[dense], tr.pos_y[dense]}, half));
    // Twice, as a picture that is larger than its box is moved up below.
    const i32 more = to_pixel(std::max(margin, std::max(half.x, half.y) * 2.0f * std::max(grow - 1.0f, 0.0f)) * camera.scale);
    if (p.x1 + more < 0 || p.y1 + more < 0 || p.x0 - more >= static_cast<i32>(camera.width) ||
        p.y0 - more >= static_cast<i32>(camera.height)) {
        return;
    }
    const i32 light = actor.hurt > 0u && (actor.hurt / 3u) % 2u == 1u ? 90 : 0;  // Shows a hit
    const Color color = light != 0 ? shade(prefab.color, light) : prefab.color;

    Placed placed{0.0f, 0.0f, std::max(half.x * camera.scale, 0.5f) * grow, std::max(half.y * camera.scale, 0.5f) * grow};
    const Vec2 middle = camera.to_screen({tr.pos_x[dense], tr.pos_y[dense]});
    placed.x = middle.x;
    placed.y = middle.y;
    if (prefab.turn == Turn::Facing) {
        placed.cos = actor.facing.x;
        placed.sin = actor.facing.y;
        placed.turned = true;
    } else if (prefab.turn == Turn::Spin) {
        const f32 angle = std::fmod(static_cast<f32>(actor.age % 216000u) * prefab.spin / 60.0f, 360.0f) * 0.0174532925f;
        placed.cos = std::cos(angle);
        placed.sin = std::sin(angle);
        placed.turned = true;
    }

    if (prefab.sprite != kNone) {
        const Sprite& sprite = game.blueprint().sprites[prefab.sprite];
        const bool flip = prefab.turn == Turn::None && actor.facing.x < -0.1f;
        if (!placed.turned && grow == 1.0f) {  // The same pixels as without a sprite: neighbors fit together
            placed = Placed{static_cast<f32>(p.x0 + p.x1 + 1) * 0.5f, static_cast<f32>(p.y0 + p.y1 + 1) * 0.5f,
                            static_cast<f32>(p.x1 - p.x0 + 1) * 0.5f, static_cast<f32>(p.y1 - p.y0 + 1) * 0.5f};
        } else if (!placed.turned && game.blueprint().side_view) {
            placed.y -= (grow - 1.0f) * half.y * camera.scale;  // Its feet stay on the ground
        }
        const u32 columns = copies_of(prefab, half.x, prefab.half.x);
        const u32 rows = copies_of(prefab, half.y, prefab.half.y);
        const u32 frame = frame_of(sprite, game, dense);
        if (!placed.turned && grow != 1.0f && (columns > 1u || rows > 1u)) {  // Every copy grows around its own place
            const f32 cell_w = 2.0f * half.x * camera.scale / static_cast<f32>(columns);
            const f32 cell_h = 2.0f * half.y * camera.scale / static_cast<f32>(rows);
            const f32 left = middle.x - half.x * camera.scale;
            const f32 top = middle.y - half.y * camera.scale;
            const f32 up = game.blueprint().side_view ? (grow - 1.0f) * 0.5f * cell_h : 0.0f;
            Placed one{0.0f, 0.0f, std::max(cell_w * 0.5f, 0.5f) * grow, std::max(cell_h * 0.5f, 0.5f) * grow};
            // Only those that can be seen: there may be thousands.
            const auto index = [](f32 at, f32 size, u32 count) noexcept {
                return static_cast<u32>(std::clamp(std::floor(at / size), 0.0f, static_cast<f32>(count)));
            };
            const u32 c1 = index(static_cast<f32>(camera.width) - left + one.half_w + cell_w, cell_w, columns);
            const u32 r1 = index(static_cast<f32>(camera.height) - top + one.half_h + up + cell_h, cell_h, rows);
            for (u32 r = index(-top - one.half_h - cell_h, cell_h, rows); r < r1; ++r) {
                for (u32 c = index(-left - one.half_w - cell_w, cell_w, columns); c < c1; ++c) {
                    one.x = left + (static_cast<f32>(c) + 0.5f) * cell_w;
                    one.y = top + (static_cast<f32>(r) + 0.5f) * cell_h - up;
                    draw_sprite(canvas, camera, sprite, frame, one, 1u, 1u, flip, light);
                }
            }
            return;
        }
        draw_sprite(canvas, camera, sprite, frame, placed, columns, rows, flip, light);
        return;
    }
    if (prefab.zone.type != ZoneType::None) {
        draw_zone(canvas, camera, game, dense, p);
        return;
    }
    if (placed.turned) {
        const bool facing = prefab.turn == Turn::Facing;
        for_pixels(camera, placed, [&](i32 x, i32 y, f32 u, f32 v) {
            const f32 a = std::fabs(u - 0.5f) * 2.0f;
            const f32 b = std::fabs(v - 0.5f) * 2.0f;
            bool in = true;
            switch (prefab.shape) {
                case Shape::Circle: in = a * a + b * b <= 1.0f; break;
                case Shape::Diamond: in = a + b <= 1.0f; break;
                case Shape::Triangle: in = facing ? b <= 1.0f - u : a <= v; break;  // The tip shows the direction
                case Shape::Rect:
                default: break;
            }
            if (in) {
                const bool front = facing && prefab.shape != Shape::Triangle && u > 0.75f;
                canvas.set_pixel(x, y, front ? shade(color, 50) : color);
            }
        });
        return;
    }
    switch (prefab.shape) {
        case Shape::Circle: canvas.fill_ellipse(p.x0, p.y0, p.x1, p.y1, color); break;
        case Shape::Triangle: canvas.fill_triangle(p.x0, p.y0, p.x1, p.y1, color); break;
        case Shape::Diamond: canvas.fill_diamond(p.x0, p.y0, p.x1, p.y1, color); break;
        case Shape::Rect:
        default:
            canvas.fill_rect(p.x0, p.y0, p.x1, p.y1, color);
            if (p.x1 - p.x0 >= 5 && p.y1 - p.y0 >= 5) {
                canvas.draw_rect_outline(p.x0, p.y0, p.x1, p.y1, shade(color, -45));
                canvas.fill_rect(p.x0 + 1, p.y0 + 1, p.x1 - 1, p.y0 + 1, shade(color, 40));
            }
            break;
    }
    if (prefab.conveyor != 0.0f) {  // Marks that move along
        const i32 gap = std::max(4, to_pixel(camera.scale * 0.5f));
        const f32 way = static_cast<f32>(game.total_ticks() % 1000000u) / 60.0f * prefab.conveyor * camera.scale;
        const i32 start = to_pixel(way - std::floor(way / static_cast<f32>(gap)) * static_cast<f32>(gap));
        for (i32 x = p.x0 + start; x < p.x1; x += gap) {
            canvas.fill_rect(x, p.y0 + 1, std::min(x + gap / 3, p.x1), p.y0 + std::max(1, gap / 4), shade(color, 70));
        }
    } else if (prefab.friction < 0.5f) {
        canvas.fill_rect(p.x0, p.y0, p.x1, p.y0 + std::max(1, to_pixel(camera.scale * 0.12f)), shade(color, 80));  // Ice shines
    }

    // Eyes show where living things look.
    const bool alive = prefab.controller.type == ControllerType::Platformer ||
                       (prefab.body == Body::Kinematic && prefab.tag == ecs::TAG_ENEMY);
    const i32 w = p.x1 - p.x0 + 1;
    const i32 h = p.y1 - p.y0 + 1;
    if (alive && w >= 10 && h >= 10) {
        const i32 size = std::max(2, w / 7);
        const i32 look = actor.facing.x < -0.1f ? -w / 8 : (actor.facing.x > 0.1f ? w / 8 : 0);
        const i32 y = p.y0 + h / 4;
        for (const i32 side : {-1, 1}) {
            const i32 x = p.x0 + w / 2 + side * w / 5 + look - size / 2;
            canvas.fill_rect(x, y, x + size - 1, y + size, {245, 245, 245});
            canvas.fill_rect(x + (look > 0 ? size / 2 : 0), y + size / 2, x + (look > 0 ? size - 1 : size / 2), y + size,
                             {20, 20, 30});
        }
    }
}

// Lines that are at most max_width wide. x is the left end, the middle or the right end of them.
// Without a canvas nothing is drawn, only measured.
TextBlock lay_out(SoftwareRenderer* canvas, i32 x, i32 top, i32 max_width, i32 scale, std::string_view text, Color color,
                  Align align) noexcept {
    i32 y = top;
    i32 widest = 0;
    while (!text.empty()) {
        // Take as many words as fit; a word that is too long on its own is not broken.
        usize end = std::min(text.find('\n'), text.size());
        while (SoftwareRenderer::text_width(text.substr(0, end), scale) > max_width) {
            const usize space = text.substr(0, end).rfind(' ');
            if (space == std::string_view::npos || space == 0u) {
                break;
            }
            end = space;
        }
        const std::string_view line = text.substr(0, end);
        const i32 line_width = SoftwareRenderer::text_width(line, scale);
        widest = std::max(widest, line_width);
        if (canvas != nullptr) {
            const i32 left = align == Align::Left ? x : (align == Align::Right ? x - line_width : x - line_width / 2);
            canvas->draw_text(left + scale, y + scale, scale, line, {0, 0, 0});
            canvas->draw_text(left, y, scale, line, color);
        }
        y += SoftwareRenderer::kGlyphHeight * scale + kLineGap;
        text.remove_prefix(std::min(end + 1u, text.size()));
    }
    return {widest, y - top};
}

// Texts on things, and bars over those that are damaged.
void draw_labels(SoftwareRenderer& canvas, const Camera& camera, const GameRuntime& game) noexcept {
    const auto& tr = game.world().transforms();
    const auto& col = game.world().colliders();
    const u32 total = game.world().entity_count();
    const i32 zoom = std::max(1, static_cast<i32>(camera.height) / 360);
    for (u32 i = 0; i < total; ++i) {
        const Prefab& prefab = game.prefab_at(i);
        const std::string_view label = game.label(i);
        const bool damaged = prefab.health_bar && game.actor_at(i).health < prefab.health && game.actor_at(i).health > 0;
        if (label.empty() && !damaged) {
            continue;
        }
        const PixelBox p = pixel_box(camera, AABB::from_center_half_extents({tr.pos_x[i], tr.pos_y[i]}, {col.half_w[i], col.half_h[i]}));
        constexpr i32 kNear = 400;  // A long text may reach into the picture
        if (p.x1 < -kNear || p.y1 < -kNear || p.x0 > static_cast<i32>(camera.width) + kNear || p.y0 > static_cast<i32>(camera.height) + kNear) {
            continue;
        }
        const i32 middle = (p.x0 + p.x1) / 2;
        // A picture that is larger than its box reaches higher, see draw_entity().
        const f32 grow = prefab.sprite != kNone ? std::max(prefab.sprite_scale, 1.0f) : 1.0f;
        const u32 rows = prefab.turn == Turn::None ? copies_of(prefab, col.half_h[i], prefab.half.y) : 1u;
        const f32 one = col.half_h[i] / static_cast<f32>(rows);
        const f32 up = game.blueprint().side_view && prefab.turn == Turn::None ? 2.0f : 1.0f;
        i32 above = p.y0 - to_pixel((grow - 1.0f) * one * up * camera.scale) - 3 * zoom;
        if (damaged) {
            const i32 half = std::max((p.x1 - p.x0) / 2, 8 * zoom);
            const i32 high = 3 * zoom;
            const f32 part = static_cast<f32>(game.actor_at(i).health) / static_cast<f32>(prefab.health);
            canvas.fill_rect(middle - half - 1, above - high - 1, middle + half + 1, above, {20, 20, 26});
            canvas.fill_rect(middle - half, above - high, middle - half + std::max(to_pixel(part * static_cast<f32>(2 * half)), 1), above - 1,
                             part > 0.5f ? Color{110, 220, 110} : (part > 0.25f ? Color{240, 200, 80} : Color{235, 80, 70}));
            above -= high + 4 * zoom;
        }
        if (label.empty()) {
            continue;
        }
        char buffer[256];
        const std::string_view text(buffer, game.expand_text(label, buffer, sizeof(buffer)));
        const i32 scale = static_cast<i32>(prefab.text_scale) * zoom;
        const i32 widest = std::max(p.x1 - p.x0 + 1, 160 * zoom);
        const TextBlock block = lay_out(nullptr, 0, 0, widest, scale, text, {}, Align::Center);
        const i32 high = block.height - kLineGap;
        i32 at = middle;
        i32 top = prefab.text_above ? above - high : (p.y0 + p.y1 + 1 - high) / 2;
        const i32 width = static_cast<i32>(camera.width);
        const i32 height = static_cast<i32>(camera.height);
        if (middle >= 0 && middle < width && p.y1 >= 0 && p.y0 < height) {  // Readable as long as the thing is in the picture
            const i32 half = block.width / 2 + 2;
            at = 2 * half <= width ? std::clamp(middle, half, width - half) : width / 2;
            top = high + 4 <= height ? std::clamp(top, 2, height - high - 2) : 2;
        }
        (void)lay_out(&canvas, at, top, widest, scale, text, prefab.text_color, Align::Center);
    }
}

void draw_hud(SoftwareRenderer& canvas, const GameRuntime& game, i32 width, i32 height) noexcept {
    constexpr i32 kMargin = 6;
    i32 used[7]{};  // Items with the same anchor are stacked
    for (const HudItem& item : game.blueprint().hud) {
        if (!game.shows(item)) {
            continue;
        }
        char buffer[256];
        const bool is_bar = item.bar_var != kNone || item.bar_of != 0u;
        const usize n = item.text == kNone ? 0u : game.expand_text(game.blueprint().texts[item.text], buffer, sizeof(buffer));
        const std::string_view text(buffer, n);
        const i32 scale = static_cast<i32>(item.scale);
        const i32 bar = is_bar ? to_pixel(item.bar_width * static_cast<f32>(width) / 640.0f) : 0;
        // A text without a bar that is too long for the picture is broken into lines.
        const i32 widest = width - 2 * kMargin;
        const bool lines = !is_bar && (SoftwareRenderer::text_width(text, scale) > widest || text.find('\n') != std::string_view::npos);
        const i32 label = text.empty() ? 0 : SoftwareRenderer::text_width(text, scale) + (is_bar ? 4 * scale : 0);
        const TextBlock block = lines ? lay_out(nullptr, 0, 0, widest, scale, text, {}, Align::Center) : TextBlock{};
        const i32 tw = lines ? block.width : label + bar;
        const i32 bar_height = 6 * scale;
        const i32 th = lines                    ? block.height - kLineGap
                       : is_bar && text.empty() ? bar_height
                                                : SoftwareRenderer::kGlyphHeight * scale;
        i32& offset = used[static_cast<usize>(item.anchor)];
        i32 x = kMargin;
        i32 y = kMargin + offset;
        switch (item.anchor) {
            case Anchor::Top: x = (width - tw) / 2; break;
            case Anchor::TopRight: x = width - tw - kMargin; break;
            case Anchor::Center:
                x = (width - tw) / 2;
                y = (height - th) / 2 + offset;
                break;
            case Anchor::BottomLeft: y = height - th - kMargin - offset; break;
            case Anchor::Bottom:
                x = (width - tw) / 2;
                y = height - th - kMargin - offset;
                break;
            case Anchor::BottomRight:
                x = width - tw - kMargin;
                y = height - th - kMargin - offset;
                break;
            case Anchor::TopLeft:
            default: break;
        }
        offset += th + kLineGap;
        if (lines) {
            const bool left = item.anchor == Anchor::TopLeft || item.anchor == Anchor::BottomLeft;
            const bool right = item.anchor == Anchor::TopRight || item.anchor == Anchor::BottomRight;
            (void)lay_out(&canvas, left ? x : (right ? x + tw : x + tw / 2), y, widest, scale, text, item.color,
                          left ? Align::Left : (right ? Align::Right : Align::Center));
            continue;
        }
        if (is_bar) {
            i32 most = item.bar_max.var != kNone ? game.variable(item.bar_max.var) : item.bar_max.value;
            i32 now = item.bar_var != kNone ? game.variable(item.bar_var) : 0;
            u32 dense = 0u;
            if (item.bar_of != 0u && game.world().try_get_dense_index(game.find(item.bar_of), dense)) {
                most = game.prefab_at(dense).health;
                now = game.actor_at(dense).health;
            }
            const f32 part = std::clamp(static_cast<f32>(now) / static_cast<f32>(std::max(most, 1)), 0.0f, 1.0f);
            const i32 left = x + label;
            const i32 top = y + (th - bar_height) / 2;
            canvas.fill_rect(left, top, left + bar - 1, top + bar_height - 1, {20, 20, 26});
            const i32 filled = to_pixel(part * static_cast<f32>(bar - 2));
            if (filled > 0) {
                canvas.fill_rect(left + 1, top + 1, left + filled, top + bar_height - 2, item.color);
            }
            canvas.draw_rect_outline(left, top, left + bar - 1, top + bar_height - 1, {200, 200, 210});
        }
        canvas.draw_text(x + scale, y + scale, scale, text, {0, 0, 0});
        canvas.draw_text(x, y, scale, text, item.color);
    }
}

}  // namespace

Vec2 Camera::to_screen(Vec2 world) const noexcept {
    return {(world.x - center.x) * scale + static_cast<f32>(width) * 0.5f,
            static_cast<f32>(height) * 0.5f - (world.y - center.y) * scale};
}

Vec2 Camera::to_world(f32 pixel_x, f32 pixel_y) const noexcept {
    return {(pixel_x - static_cast<f32>(width) * 0.5f) / scale + center.x,
            (static_cast<f32>(height) * 0.5f - pixel_y) / scale + center.y};
}

Camera compute_camera(const GameRuntime& game, u32 width, u32 height) noexcept {
    const Blueprint& bp = game.blueprint();
    const AABB bounds = bp.levels[game.level()].bounds;
    Camera camera{};
    camera.width = width;
    camera.height = height;
    camera.scale = std::min(static_cast<f32>(width) / bp.view_size.x, static_cast<f32>(height) / bp.view_size.y);
    camera.scale = std::max(camera.scale, 0.01f);

    Vec2 focus = bounds.center();
    const EntityId player = game.player();
    u32 dense = 0u;
    if (game.world().try_get_dense_index(player, dense)) {
        focus = {game.world().transforms().pos_x[dense], game.world().transforms().pos_y[dense]};
    }
    Vec2 half{static_cast<f32>(width) * 0.5f / camera.scale, static_cast<f32>(height) * 0.5f / camera.scale};
    const auto follow = [](f32 at, f32 lo, f32 hi, f32 reach) noexcept {
        return hi - lo <= 2.0f * reach ? (lo + hi) * 0.5f : std::clamp(at, lo + reach, hi - reach);
    };
    if (bp.levels[game.level()].camera.mode != CameraMode::Follow) {
        camera.center = game.view().center();
        return camera;
    }
    if (bp.two_players) {  // Both people want to see themselves: look at the middle, from further away if necessary
        Vec2 low = focus;
        Vec2 high = focus;
        for (u32 i = 0; i < game.world().entity_count(); ++i) {
            if (game.prefab_at(i).controller.type != ControllerType::None) {
                const Vec2 at{game.world().transforms().pos_x[i], game.world().transforms().pos_y[i]};
                low = {std::min(low.x, at.x), std::min(low.y, at.y)};
                high = {std::max(high.x, at.x), std::max(high.y, at.y)};
            }
        }
        focus = (low + high) * 0.5f;
        constexpr f32 kAround = 6.0f;
        const Vec2 level = bounds.max - bounds.min;
        const Vec2 needed{std::min(high.x - low.x + kAround, level.x), std::min(high.y - low.y + kAround, level.y)};
        const f32 far_enough = std::min(static_cast<f32>(width) / std::max(needed.x, 1.0f), static_cast<f32>(height) / std::max(needed.y, 1.0f));
        camera.scale = std::max(std::min(camera.scale, far_enough), camera.scale * 0.4f);
        half = {static_cast<f32>(width) * 0.5f / camera.scale, static_cast<f32>(height) * 0.5f / camera.scale};
        if (game.world().try_get_dense_index(player, dense)) {  // Too far apart for one picture: the first one stays in it
            const Vec2 at{game.world().transforms().pos_x[dense], game.world().transforms().pos_y[dense]};
            const Vec2 reach{std::max(half.x - 2.0f, 0.0f), std::max(half.y - 2.0f, 0.0f)};
            focus = {std::clamp(focus.x, at.x - reach.x, at.x + reach.x), std::clamp(focus.y, at.y - reach.y, at.y + reach.y)};
        }
    }
    camera.center = {follow(focus.x, bounds.min.x, bounds.max.x, half.x),
                     follow(focus.y, bounds.min.y, bounds.max.y, half.y)};
    return camera;
}

i32 draw_text_block(SoftwareRenderer& canvas, i32 center_x, i32 top, i32 max_width, i32 scale,
                    std::string_view text, Color color) noexcept {
    return lay_out(&canvas, center_x, top, max_width, scale, text, color, Align::Center).height;
}

i32 text_block_height(i32 max_width, i32 scale, std::string_view text) noexcept {
    return lay_out(nullptr, 0, 0, max_width, scale, text, {}, Align::Center).height;
}

bool draw_level(SoftwareRenderer& canvas, const GameRuntime& game, const Camera& camera, const EffectsLayer* effects) {
    if (!game.is_initialized() || camera.width == 0u || camera.height == 0u) {
        return false;
    }
    const Blueprint& bp = game.blueprint();
    const Background& back = bp.levels[game.level()].background;
    if (!canvas.begin_frame(camera.width, camera.height, shade(back.bottom, -12))) {
        return false;
    }
    const AABB bounds = bp.levels[game.level()].bounds;
    const PixelBox level = pixel_box(camera, bounds);
    canvas.fill_rect(level.x0, level.y0, level.x1, level.y1, back.bottom);
    draw_background(canvas, back, camera, bounds, game.total_ticks());

    // Back to front: scenery, pickups and triggers, crates, creatures, player.
    const u32 total = game.world().entity_count();
    constexpr Body kLayers[] = {Body::Static, Body::Sensor, Body::Dynamic, Body::Kinematic};
    for (const Body layer : kLayers) {
        for (u32 i = 0; i < total; ++i) {
            const Prefab& prefab = game.prefab_at(i);
            if (prefab.body == layer && prefab.visible && prefab.controller.type == ControllerType::None &&
                prefab.zone.type != ZoneType::Water) {
                draw_entity(canvas, camera, game, i);
            }
        }
    }
    for (u32 i = 0; i < total; ++i) {
        const Prefab& prefab = game.prefab_at(i);
        const bool blink = (game.actor_at(i).invulnerable / 5u) % 2u != 0u;
        if (prefab.controller.type != ControllerType::None && prefab.visible && !blink) {
            draw_entity(canvas, camera, game, i);
        }
    }

    for (u32 i = 0; i < total; ++i) {  // In front of those who swim
        if (game.prefab_at(i).zone.type == ZoneType::Water && game.prefab_at(i).visible) {
            draw_entity(canvas, camera, game, i);
        }
    }
    draw_labels(canvas, camera, game);
    if (effects != nullptr) {
        effects->draw_world(canvas, camera, game);
        effects->draw_flash(canvas, camera);
    }
    return true;
}

bool draw_game(SoftwareRenderer& canvas, const GameRuntime& game, u32 width, u32 height, const EffectsLayer* effects,
               bool texts) {
    if (!game.is_initialized() || width == 0u || height == 0u) {
        return false;
    }
    Camera camera = compute_camera(game, width, height);
    camera.center += effects != nullptr ? effects->shake() : Vec2{};
    if (!draw_level(canvas, game, camera, effects)) {
        return false;
    }
    if (!texts) {
        return true;
    }
    const Blueprint& bp = game.blueprint();
    const i32 w = static_cast<i32>(width);
    const i32 h = static_cast<i32>(height);
    draw_hud(canvas, game, w, h);

    char buffer[512];
    const auto expand = [&](std::string_view text) {
        return std::string_view(buffer, game.expand_text(text, buffer, sizeof(buffer)));
    };
    if (game.status() == Status::Playing) {
        const std::string_view message = game.message();
        if (!message.empty()) {
            (void)draw_text_block(canvas, w / 2, h / 5, w - 40, 2, expand(message), {255, 255, 255});
        }
        return true;
    }
    canvas.darken_rect(0, 0, w - 1, h - 1, 110u);
    const bool won = game.status() == Status::Won;
    const std::string& custom = won ? bp.win_text : bp.lose_text;
    i32 y = h / 3;
    y += draw_text_block(canvas, w / 2, y, w - 40, 4, won ? "KAZANDIN!" : "OYUN B\xC4\xB0TT\xC4\xB0",
                         won ? Color{120, 230, 130} : Color{240, 110, 100});
    y += 8;
    y += draw_text_block(canvas, w / 2, y, w - 40, 2, expand(custom), {255, 255, 255});
    y += 8;
    (void)draw_text_block(canvas, w / 2, y, w - 40, 1, "Tekrar oynamak i\xC3\xA7in Enter ya da R", {190, 190, 200});
    return true;
}

void draw_debug(SoftwareRenderer& canvas, const GameRuntime& game, u32 width, u32 height) noexcept {
    if (!game.is_initialized() || canvas.width() != width || canvas.height() != height) {
        return;
    }
    const Camera camera = compute_camera(game, width, height);
    const auto& tr = game.world().transforms();
    const auto& vel = game.world().velocities();
    const auto& col = game.world().colliders();
    const u32 total = game.world().entity_count();
    for (u32 i = 0; i < total; ++i) {
        const Vec2 at{tr.pos_x[i], tr.pos_y[i]};
        const PixelBox p = pixel_box(camera, AABB::from_center_half_extents(at, {col.half_w[i], col.half_h[i]}));
        constexpr Color kColors[] = {{90, 200, 255}, {255, 220, 80}, {120, 255, 120}, {255, 90, 200}};  // By body
        canvas.draw_rect_outline(p.x0, p.y0, p.x1, p.y1, kColors[static_cast<usize>(game.prefab_at(i).body) % 4u]);
        const Vec2 v{vel.vel_x[i], vel.vel_y[i]};
        if (v.length_sq() > 0.01f) {
            const Vec2 a = camera.to_screen(at);
            const Vec2 b = camera.to_screen(at + v * 0.15f);
            canvas.draw_line(to_pixel(a.x), to_pixel(a.y), to_pixel(b.x), to_pixel(b.y), {255, 255, 255});
        }
    }
    char line[160];
    Vec2 at{};
    u32 dense = 0u;
    if (game.world().try_get_dense_index(game.player(), dense)) {
        at = {tr.pos_x[dense], tr.pos_y[dense]};
    }
    const int n = std::snprintf(line, sizeof(line), "tick %llu  things %u/%u  player %.1f, %.1f  lost %u",
                                static_cast<unsigned long long>(game.total_ticks()), total, game.capacity(),
                                static_cast<double>(at.x), static_cast<double>(at.y), game.dropped());
    if (n > 0) {
        const std::string_view text(line, std::min(static_cast<usize>(n), sizeof(line) - 1u));
        const i32 y = static_cast<i32>(height) - SoftwareRenderer::kGlyphHeight - 2;
        canvas.fill_rect(0, y - 2, SoftwareRenderer::text_width(text, 1) + 6, static_cast<i32>(height) - 1, {0, 0, 0});
        canvas.draw_text(3, y, 1, text, {160, 255, 160});
    }
}

// ============================================================================
// EffectsLayer
// ============================================================================

void EffectsLayer::clear() noexcept {
    std::fill(std::begin(particles_), std::end(particles_), Particle{});
    std::fill(std::begin(popups_), std::end(popups_), Popup{});
    shake_ticks_ = 0u;
    flash_ticks_ = 0u;
}

u32 EffectsLayer::particle_count() const noexcept {
    return static_cast<u32>(std::count_if(std::begin(particles_), std::end(particles_), [](const Particle& p) { return p.ticks > 0u; }));
}

Vec2 EffectsLayer::shake() const noexcept {
    if (shake_ticks_ == 0u) {
        return {};
    }
    const f32 strength = shake_strength_ * static_cast<f32>(shake_ticks_) / static_cast<f32>(shake_total_);
    const auto random = [&](i32 which) {
        return static_cast<f32>(hash_of(static_cast<i32>(shake_ticks_ / 2u), which) % 2001u) / 1000.0f - 1.0f;
    };
    return {random(1) * strength, random(2) * strength};
}

void EffectsLayer::burst(const Effect& e, f32 gravity) noexcept {
    for (u32 n = 0; n < e.count; ++n) {
        Particle& p = particles_[next_particle_];
        next_particle_ = (next_particle_ + 1u) % kParticles;
        const f32 angle = rng_.range_f32(0.0f, 6.2831853f);
        const Vec2 direction{std::cos(angle), std::sin(angle)};
        p = Particle{};
        p.position = e.at;
        p.color = e.color;
        f32 speed = rng_.range_f32(2.0f, 7.0f);
        p.total = 18u + rng_.bounded_u32(18u);
        p.size = rng_.range_f32(0.08f, 0.2f);
        p.gravity = gravity * 0.6f;
        switch (e.style) {
            case ParticleStyle::Sparks:
                speed = rng_.range_f32(3.0f, 9.0f);
                p.total = 10u + rng_.bounded_u32(12u);
                p.size = 0.07f;
                p.gravity = 0.0f;
                break;
            case ParticleStyle::Smoke:
                speed = rng_.range_f32(0.3f, 1.5f);
                p.total = 30u + rng_.bounded_u32(30u);
                p.size = rng_.range_f32(0.25f, 0.5f);
                p.gravity = -2.0f;
                p.smoke = true;
                break;
            case ParticleStyle::Confetti: {
                constexpr Color kPaper[] = {{255, 90, 90}, {255, 210, 80}, {90, 220, 120}, {90, 170, 255}, {220, 120, 255}};
                p.color = kPaper[rng_.bounded_u32(5u)];
                speed = rng_.range_f32(3.0f, 11.0f);
                p.total = 50u + rng_.bounded_u32(50u);
                p.gravity = 9.0f;
                break;
            }
            case ParticleStyle::Burst:
            default: break;
        }
        p.velocity = direction * speed;
        p.ticks = p.total;
    }
}

void EffectsLayer::update(const GameRuntime& game) noexcept {
    for (Particle& p : particles_) {
        if (p.ticks > 0u) {
            --p.ticks;
            p.position += p.velocity * kDt;
            p.velocity = p.velocity * 0.97f;
            p.velocity.y -= p.gravity * kDt;
        }
    }
    for (Popup& p : popups_) {
        if (p.ticks > 0u) {
            --p.ticks;
            p.position.y += 1.2f * kDt;
        }
    }
    shake_ticks_ -= shake_ticks_ > 0u ? 1u : 0u;
    flash_ticks_ -= flash_ticks_ > 0u ? 1u : 0u;

    for (const Effect& e : game.effects()) {
        switch (e.type) {
            case EffectType::Particles: burst(e, game.blueprint().side_view ? game.blueprint().gravity : 0.0f); break;
            case EffectType::Shake:
                shake_strength_ = e.amount;
                shake_ticks_ = shake_total_ = std::max(e.ticks, 1u);
                break;
            case EffectType::Flash:
                flash_color_ = e.color;
                flash_ticks_ = flash_total_ = std::max(e.ticks, 1u);
                break;
            case EffectType::Popup: {
                Popup& p = popups_[next_popup_];
                next_popup_ = (next_popup_ + 1u) % kPopups;
                p.position = e.at;
                p.ticks = p.total = std::max(e.ticks, 1u);
                p.color = e.color;
                p.length = static_cast<u32>(game.expand_text(game.blueprint().texts[e.index], p.text, sizeof(p.text)));
                break;
            }
            case EffectType::Sound:
            default: break;
        }
    }
}

void EffectsLayer::draw_world(SoftwareRenderer& canvas, const Camera& camera, const GameRuntime&) const noexcept {
    for (const Particle& p : particles_) {
        if (p.ticks == 0u) {
            continue;
        }
        const f32 left = static_cast<f32>(p.ticks) / static_cast<f32>(p.total);
        const f32 size = p.smoke ? p.size * (1.5f - left) : p.size * (0.4f + 0.6f * left);
        const PixelBox b = pixel_box(camera, AABB::from_center_half_extents(p.position, {size * 0.5f, size * 0.5f}));
        if (p.smoke) {
            canvas.blend_rect(b.x0, b.y0, b.x1, b.y1, p.color, static_cast<u32>(150.0f * left));
        } else {
            canvas.fill_rect(b.x0, b.y0, b.x1, b.y1, p.color);
        }
    }
    for (const Popup& p : popups_) {
        if (p.ticks == 0u) {
            continue;
        }
        const Vec2 at = camera.to_screen(p.position);
        const std::string_view text(p.text, p.length);
        const i32 scale = std::max(1, static_cast<i32>(camera.height) / 360);
        const i32 x = to_pixel(at.x) - SoftwareRenderer::text_width(text, scale) / 2;
        const i32 y = to_pixel(at.y) - SoftwareRenderer::kGlyphHeight * scale;
        canvas.draw_text(x + scale, y + scale, scale, text, {0, 0, 0});
        canvas.draw_text(x, y, scale, text, p.color);
    }
}

void EffectsLayer::draw_flash(SoftwareRenderer& canvas, const Camera& camera) const noexcept {
    if (flash_ticks_ > 0u) {
        const u32 alpha = 170u * flash_ticks_ / flash_total_;
        canvas.blend_rect(0, 0, static_cast<i32>(camera.width) - 1, static_cast<i32>(camera.height) - 1, flash_color_, alpha);
    }
}

}  // namespace geai::game
