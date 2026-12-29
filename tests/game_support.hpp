#pragma once

#include "geai/game.hpp"
#include "test_support.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <new>
#include <string>
#include <string_view>

// Helpers for tests of the game layer. Include it in one source file of a test only: it replaces the
// global operator new.

using namespace geai;
using namespace geai::game;

// Counts heap allocations to prove that tick() performs none.
namespace {
std::size_t g_allocations = 0;
}

#if !defined(__SANITIZE_ADDRESS__)
void* operator new(std::size_t size) {
    ++g_allocations;
    if (void* p = std::malloc(size == 0u ? 1u : size)) {
        return p;
    }
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
#endif

namespace {

Blueprint compile(const std::string& text) {
    Blueprint bp;
    Diagnostics d;
    if (!load_blueprint(text, bp, d)) {
        std::fprintf(stderr, "[FAIL] test blueprint:\n%s", d.to_text().c_str());
        ++test::g_failures;
    }
    return bp;
}

// Shortens the tests: everything around prefabs, one level's entities, and rules.
std::string side_game(const std::string& prefabs, const std::string& entities, const std::string& rules = "",
                      const std::string& settings = "", const std::string& vars = R"("n": 0)") {
    return R"({"format":"geai.blueprint/1","title":"t","settings":{"view":"side","gravity":30)" + settings +
           R"(},"vars":{)" + vars + R"(},"prefabs":{
      "hero":{"size":[1,1],"controller":{"type":"platformer","speed":6,"jump_height":3}},
      "ground":{"tag":"wall"})" + (prefabs.empty() ? "" : "," + prefabs) + R"(},
      "levels":[{"bounds":[0,0,40,20],"entities":[{"prefab":"ground","at":[20,0.5],"size":[40,1]})" +
           (entities.empty() ? "" : "," + entities) + R"(]}],"rules":[)" + rules + "]}";
}

std::string top_game(const std::string& prefabs, const std::string& entities, const std::string& rules = "") {
    return R"({"format":"geai.blueprint/1","title":"t","settings":{"view":"top"},"vars":{"n":0},"prefabs":{
      "hero":{"size":[1,1],"controller":{"type":"topdown","speed":6}},"wall":{"tag":"wall"})" +
           (prefabs.empty() ? "" : "," + prefabs) + R"(},"levels":[{"bounds":[0,0,40,20],"entities":[)" + entities +
           R"(]}],"rules":[)" + rules + "]}";
}

struct Sim {
    GameRuntime game;

    explicit Sim(const std::string& text) { CHECK(game.init(compile(text))); }

    void run(u32 ticks, u32 buttons = 0u, Vec2 mouse = {}) {
        for (u32 i = 0; i < ticks; ++i) {
            (void)game.tick(InputFrame{static_cast<u16>(buttons), mouse});
        }
    }
    u32 count(std::string_view name) const { return game.count(1ULL << game.blueprint().find_prefab(name)); }
    u32 dense(std::string_view name) const {
        const u32 prefab = game.blueprint().find_prefab(name);
        for (u32 i = 0; i < game.world().entity_count(); ++i) {
            if (game.actor_at(i).prefab == prefab) {
                return i;
            }
        }
        std::fprintf(stderr, "[FAIL] no entity \"%s\"\n", std::string(name).c_str());
        ++test::g_failures;
        return 0u;
    }
    Vec2 pos(std::string_view name) const {
        const u32 i = dense(name);
        return {game.world().transforms().pos_x[i], game.world().transforms().pos_y[i]};
    }
    i32 var(u32 v = 0u) const { return game.variable(v); }
};

bool near(f32 a, f32 b, f32 tolerance = 0.02f) {
    if (std::fabs(a - b) > tolerance) {
        std::fprintf(stderr, "       %g is not close to %g\n", static_cast<double>(a), static_cast<double>(b));
        return false;
    }
    return true;
}

const std::string kHero = R"({"prefab":"hero","at":[5,1.5]})";

}  // namespace
