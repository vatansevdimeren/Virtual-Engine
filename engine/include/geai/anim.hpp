#pragma once

#include "geai/types.hpp"

#include <cmath>
#include <type_traits>

namespace geai::anim {

// ============================================================================
// Easing Curves
// ============================================================================

enum class Ease : u8 {
    Linear = 0,
    InQuad,
    OutQuad,
    InOutQuad,
    InCubic,
    OutCubic,
    InOutCubic,
    InSine,
    OutSine,
    InOutSine,
    InBack,
    OutBack,
    OutBounce,
    OutElastic,
};

inline f32 eval_ease(Ease kind, f32 t) noexcept {
    if (std::isnan(t) || t <= 0.0f) {
        return 0.0f;
    }
    if (t >= 1.0f) {
        return 1.0f;
    }

    constexpr f32 kPi = 3.14159265358979323846f;
    constexpr f32 kHalfPi = kPi * 0.5f;

    switch (kind) {
        case Ease::Linear:
            return t;

        case Ease::InQuad:
            return t * t;

        case Ease::OutQuad: {
            const f32 u = 1.0f - t;
            return 1.0f - u * u;
        }

        case Ease::InOutQuad: {
            if (t < 0.5f) {
                return 2.0f * t * t;
            }
            const f32 u = -2.0f * t + 2.0f;
            return 1.0f - (u * u) * 0.5f;
        }

        case Ease::InCubic:
            return t * t * t;

        case Ease::OutCubic: {
            const f32 u = 1.0f - t;
            return 1.0f - u * u * u;
        }

        case Ease::InOutCubic: {
            if (t < 0.5f) {
                return 4.0f * t * t * t;
            }
            const f32 u = -2.0f * t + 2.0f;
            return 1.0f - (u * u * u) * 0.5f;
        }

        case Ease::InSine:
            return 1.0f - std::cos(t * kHalfPi);

        case Ease::OutSine:
            return std::sin(t * kHalfPi);

        case Ease::InOutSine:
            return 0.5f * (1.0f - std::cos(kPi * t));

        case Ease::InBack: {
            constexpr f32 c1 = 1.70158f;
            constexpr f32 c3 = c1 + 1.0f;
            return c3 * t * t * t - c1 * t * t;
        }

        case Ease::OutBack: {
            constexpr f32 c1 = 1.70158f;
            constexpr f32 c3 = c1 + 1.0f;
            const f32 u = t - 1.0f;
            return 1.0f + c3 * u * u * u + c1 * u * u;
        }

        case Ease::OutBounce: {
            constexpr f32 n1 = 7.5625f;
            constexpr f32 d1 = 2.75f;
            if (t < 1.0f / d1) {
                return n1 * t * t;
            }
            if (t < 2.0f / d1) {
                const f32 u = t - 1.5f / d1;
                return n1 * u * u + 0.75f;
            }
            if (t < 2.5f / d1) {
                const f32 u = t - 2.25f / d1;
                return n1 * u * u + 0.9375f;
            }
            const f32 u = t - 2.625f / d1;
            return n1 * u * u + 0.984375f;
        }

        case Ease::OutElastic: {
            constexpr f32 c4 = (2.0f * kPi) / 3.0f;
            return std::pow(2.0f, -10.0f * t) * std::sin((t * 10.0f - 0.75f) * c4) + 1.0f;
        }

        default:
            return t;
    }
}

// ============================================================================
// Loop Mode & Zero-Heap Tween Bank
// ============================================================================

enum class LoopMode : u8 {
    Once = 0,
    Loop = 1,
    PingPong = 2,
};

template <u32 MaxTweens>
class TweenBank {
    static_assert(MaxTweens > 0u && MaxTweens <= 65535u, "MaxTweens must be in [1, 65535]");

public:
    static constexpr u32 kInvalidId = 0u;

    u32 start(f32 from,
              f32 to,
              f32 duration,
              Ease ease = Ease::OutQuad,
              LoopMode loop = LoopMode::Once) noexcept {
        u32 slot_idx = MaxTweens;
        for (u32 i = 0; i < MaxTweens; ++i) {
            if (slots_[i].state == kStateFree) {
                slot_idx = i;
                break;
            }
        }
        if (slot_idx == MaxTweens) {
            for (u32 i = 0; i < MaxTweens; ++i) {
                if (slots_[i].state == kStateFinished) {
                    slot_idx = i;
                    break;
                }
            }
        }
        if (slot_idx == MaxTweens) {
            return kInvalidId;
        }

        Slot& s = slots_[slot_idx];
        ++s.generation;
        if (s.generation == 0u) {
            s.generation = 1u;
        }
        s.from = from;
        s.to = to;
        s.elapsed = 0.0f;
        s.ease = ease;
        s.loop = loop;
        s.direction = 1u;

        if (std::isnan(duration) || duration <= 0.0f) {
            s.duration = 0.0f;
            s.current_value = to;
            s.state = kStateFinished;
        } else {
            s.duration = duration;
            s.current_value = from;
            s.state = kStateRunning;
        }

        return make_id(slot_idx, s.generation);
    }

    void tick(f32 dt) noexcept {
        if (std::isnan(dt) || dt <= 0.0f) {
            return;
        }

        for (u32 i = 0; i < MaxTweens; ++i) {
            Slot& s = slots_[i];
            if (s.state != kStateRunning) {
                continue;
            }

            s.elapsed += dt;
            if (s.loop == LoopMode::Once) {
                if (s.elapsed >= s.duration) {
                    s.elapsed = s.duration;
                    s.current_value = s.to;
                    s.state = kStateFinished;
                } else {
                    const f32 t = s.elapsed / s.duration;
                    s.current_value = s.from + (s.to - s.from) * eval_ease(s.ease, t);
                }
            } else if (s.loop == LoopMode::Loop) {
                if (s.elapsed >= s.duration) {
                    s.elapsed = std::fmod(s.elapsed, s.duration);
                }
                const f32 t = s.elapsed / s.duration;
                s.current_value = s.from + (s.to - s.from) * eval_ease(s.ease, t);
            } else {
                // LoopMode::PingPong
                if (s.elapsed >= s.duration) {
                    const u32 flips = static_cast<u32>(s.elapsed / s.duration);
                    s.elapsed = std::fmod(s.elapsed, s.duration);
                    if ((flips & 1u) != 0u) {
                        s.direction = static_cast<u8>(s.direction != 0u ? 0u : 1u);
                    }
                }
                const f32 raw_t = s.elapsed / s.duration;
                const f32 t = (s.direction != 0u) ? raw_t : (1.0f - raw_t);
                s.current_value = s.from + (s.to - s.from) * eval_ease(s.ease, t);
            }
        }
    }

    f32 value(u32 id) const noexcept {
        const Slot* s = find_slot(id);
        if (s == nullptr || s->state == kStateFree) {
            return 0.0f;
        }
        return s->current_value;
    }

    bool is_finished(u32 id) const noexcept {
        const Slot* s = find_slot(id);
        if (s == nullptr) {
            return true;
        }
        return s->state != kStateRunning;
    }

    void cancel(u32 id) noexcept {
        Slot* s = find_slot_mut(id);
        if (s == nullptr) {
            return;
        }
        s->state = kStateFree;
        ++s->generation;
        if (s->generation == 0u) {
            s->generation = 1u;
        }
    }

    u32 active_count() const noexcept {
        u32 count = 0u;
        for (u32 i = 0; i < MaxTweens; ++i) {
            if (slots_[i].state == kStateRunning) {
                ++count;
            }
        }
        return count;
    }

private:
    static constexpr u8 kStateFree = 0u;
    static constexpr u8 kStateRunning = 1u;
    static constexpr u8 kStateFinished = 2u;

    struct Slot {
        f32 from = 0.0f;
        f32 to = 0.0f;
        f32 duration = 0.0f;
        f32 elapsed = 0.0f;
        f32 current_value = 0.0f;
        u16 generation = 0u;
        u8 state = kStateFree;
        u8 direction = 1u;
        Ease ease = Ease::Linear;
        LoopMode loop = LoopMode::Once;
        u8 pad_[2]{};
    };

    static constexpr u32 make_id(u32 index, u16 gen) noexcept {
        return (static_cast<u32>(gen) << 16u) | (index & 0xFFFFu);
    }

    const Slot* find_slot(u32 id) const noexcept {
        if (id == kInvalidId) {
            return nullptr;
        }
        const u32 idx = id & 0xFFFFu;
        const u16 gen = static_cast<u16>(id >> 16u);
        if (idx >= MaxTweens || gen == 0u) {
            return nullptr;
        }
        const Slot& s = slots_[idx];
        if (s.generation != gen) {
            return nullptr;
        }
        return &s;
    }

    Slot* find_slot_mut(u32 id) noexcept {
        return const_cast<Slot*>(find_slot(id));
    }

    Slot slots_[MaxTweens]{};
};

static_assert(std::is_trivially_copyable_v<TweenBank<32>>, "TweenBank must be trivially copyable");

// ============================================================================
// Sprite Flipbook Animation
// ============================================================================

struct SpriteClip {
    u16 start_frame = 0;
    u16 frame_count = 1;
    f32 fps = 10.0f;
    LoopMode loop = LoopMode::Loop;
};

struct SpriteAnimPlayer {
    u16 clip_id = 0;
    u16 frame = 0;
    f32 timer = 0.0f;
    u8 finished = 0;
    u8 ping_dir = 1;
};

static_assert(std::is_trivially_copyable_v<SpriteClip>, "SpriteClip must be trivially copyable");
static_assert(std::is_trivially_copyable_v<SpriteAnimPlayer>, "SpriteAnimPlayer must be trivially copyable");

inline void play_clip(SpriteAnimPlayer& p, u16 clip_id) noexcept {
    p.clip_id = clip_id;
    p.frame = 0u;
    p.timer = 0.0f;
    p.finished = 0u;
    p.ping_dir = 1u;
}

inline void tick_sprite_anim(SpriteAnimPlayer& p,
                             const SpriteClip* clips,
                             u32 clip_count,
                             f32 dt) noexcept {
    if (clips == nullptr || p.clip_id >= clip_count || std::isnan(dt) || dt <= 0.0f) {
        return;
    }

    const SpriteClip& clip = clips[p.clip_id];
    if (clip.frame_count <= 1u || std::isnan(clip.fps) || clip.fps <= 0.0f) {
        p.frame = clip.start_frame;
        if (clip.loop == LoopMode::Once) {
            p.finished = 1u;
        }
        return;
    }

    if (clip.loop == LoopMode::Once && p.finished != 0u) {
        p.frame = static_cast<u16>(clip.start_frame + clip.frame_count - 1u);
        return;
    }

    u16 local = 0u;
    if (p.frame >= clip.start_frame &&
        p.frame < static_cast<u16>(clip.start_frame + clip.frame_count)) {
        local = static_cast<u16>(p.frame - clip.start_frame);
    }

    p.timer += dt;
    const f32 frame_dur = 1.0f / clip.fps;

    while (p.timer >= frame_dur) {
        p.timer -= frame_dur;
        if (clip.loop == LoopMode::Once) {
            if (static_cast<u32>(local) + 1u < clip.frame_count) {
                ++local;
            } else {
                local = static_cast<u16>(clip.frame_count - 1u);
                p.finished = 1u;
                p.timer = 0.0f;
                break;
            }
        } else if (clip.loop == LoopMode::Loop) {
            local = static_cast<u16>((static_cast<u32>(local) + 1u) % clip.frame_count);
        } else {
            // LoopMode::PingPong
            if (p.ping_dir != 0u) {
                if (static_cast<u32>(local) + 1u < clip.frame_count) {
                    ++local;
                } else {
                    p.ping_dir = 0u;
                    if (local > 0u) {
                        --local;
                    }
                }
            } else {
                if (local > 0u) {
                    --local;
                } else {
                    p.ping_dir = 1u;
                    if (static_cast<u32>(local) + 1u < clip.frame_count) {
                        ++local;
                    }
                }
            }
        }
    }

    p.frame = static_cast<u16>(clip.start_frame + local);
}

// ============================================================================
// Deterministic Finite State Machine with Hitstop Support
// ============================================================================

struct StateMachine {
    u16 state = 0;
    u16 prev_state = 0;
    u32 state_ticks = 0;
    u32 hitstop_ticks = 0;
    bool just_entered = true;
};

static_assert(std::is_trivially_copyable_v<StateMachine>, "StateMachine must be trivially copyable");

inline void transition(StateMachine& sm, u16 next_state) noexcept {
    if (sm.state == next_state) {
        return;
    }
    sm.prev_state = sm.state;
    sm.state = next_state;
    sm.state_ticks = 0u;
    sm.just_entered = true;
}

inline void trigger_hitstop(StateMachine& sm, u32 ticks) noexcept {
    if (ticks > sm.hitstop_ticks) {
        sm.hitstop_ticks = ticks;
    }
}

inline bool tick_fsm(StateMachine& sm) noexcept {
    if (sm.hitstop_ticks > 0u) {
        --sm.hitstop_ticks;
        return false;
    }
    sm.just_entered = false;
    ++sm.state_ticks;
    return true;
}

}  // namespace geai::anim
