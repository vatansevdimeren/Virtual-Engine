#include "test_support.hpp"

#include "geai/reflection.hpp"

#include <cmath>
#include <limits>
#include <string>
#include <vector>

using namespace geai;
using namespace geai::reflect;

namespace {

struct Player {
    bool alive = true;
    i32 score = 0;
    u32 level = 1u;
    f32 hp = 100.0f;
    f64 precise_time = 0.0;
    std::string name;
};

struct Enemy {
    i32 hp = 50;
    f32 speed = 1.0f;
};

bool approx_eq(f64 a, f64 b, f64 eps = 1e-6) noexcept {
    return std::fabs(a - b) <= eps;
}

TypeRegistry make_registry() {
    TypeRegistry reg;
    reg.register_type<Player>("Player")
        .field("alive", &Player::alive)
        .field("score", &Player::score, -1000.0, 1000000.0)
        .field("level", &Player::level, 1.0, 99.0)
        .field("hp", &Player::hp, 0.0, 100.0)
        .field("precise_time", &Player::precise_time)
        .field("name", &Player::name);
    reg.register_type<Enemy>("Enemy")
        .field("hp", &Enemy::hp, 0.0, 500.0)
        .field("speed", &Enemy::speed);
    return reg;
}

}  // namespace

int main() {
    const TypeRegistry reg = make_registry();

    // 1. Metadata lookup & field type deduction
    const TypeInfo* info = reg.find("Player");
    CHECK(info != nullptr);
    CHECK(reg.find("NonExistent") == nullptr);
    if (info != nullptr) {
        CHECK(info->name == "Player");
        CHECK(info->size_bytes == sizeof(Player));
        CHECK(info->fields.size() == 6u);
        CHECK(info->fields[0].name == "alive" && info->fields[0].type == FieldType::Bool && !info->fields[0].has_range);
        CHECK(info->fields[1].name == "score" && info->fields[1].type == FieldType::I32 && info->fields[1].has_range);
        CHECK(info->fields[2].name == "level" && info->fields[2].type == FieldType::U32 && info->fields[2].has_range);
        CHECK(info->fields[3].name == "hp" && info->fields[3].type == FieldType::F32 && info->fields[3].has_range);
        CHECK(info->fields[4].name == "precise_time" && info->fields[4].type == FieldType::F64 &&
              !info->fields[4].has_range);
        CHECK(info->fields[5].name == "name" && info->fields[5].type == FieldType::String && !info->fields[5].has_range);
        CHECK(approx_eq(info->fields[3].min_val, 0.0));
        CHECK(approx_eq(info->fields[3].max_val, 100.0));
    }

    // 2. JSON round-trip (through dump & parse)
    Player src;
    src.alive = false;
    src.score = -42;
    src.level = 17u;
    src.hp = 73.5f;
    src.precise_time = 12345.678901234;
    src.name = "Hero \"Alpha\"";

    const json::Value serialized = reg.serialize_json("Player", &src);
    CHECK(serialized.is_object());
    const std::string text = json::dump(serialized, -1);

    json::Value parsed;
    json::ParseError parse_err;
    CHECK(json::parse(text, parsed, parse_err));

    Player dst;
    std::string err;
    CHECK(reg.deserialize_json("Player", &dst, parsed, err));
    CHECK(err.empty());
    CHECK(dst.alive == src.alive);
    CHECK(dst.score == src.score);
    CHECK(dst.level == src.level);
    CHECK(approx_eq(dst.hp, src.hp));
    CHECK(approx_eq(dst.precise_time, src.precise_time, 1e-12));
    CHECK(dst.name == src.name);

    // 3. Range clamping vs strict rejection
    json::Value out_of_range = json::Value::make_object();
    out_of_range.set("hp", json::Value::make_number(250.0));
    out_of_range.set("level", json::Value::make_number(0.0));
    out_of_range.set("score", json::Value::make_number(-5000.0));

    Player clamped;
    clamped.name = "KeepMe";
    CHECK(reg.deserialize_json("Player", &clamped, out_of_range, err, true));
    CHECK(approx_eq(clamped.hp, 100.0));
    CHECK(clamped.level == 1u);
    CHECK(clamped.score == -1000);
    CHECK(clamped.name == "KeepMe");  // partial update preserves unspecified field

    Player strict;
    CHECK(!reg.deserialize_json("Player", &strict, out_of_range, err, false));
    CHECK(!err.empty());

    // 3b. f32 overflow rejection and finite clamping for out-of-f32-range doubles (e.g. +-1e100)
    {
        json::Value huge_pos = json::Value::make_object();
        huge_pos.set("speed", json::Value::make_number(1e100));
        json::Value huge_neg = json::Value::make_object();
        huge_neg.set("speed", json::Value::make_number(-1e100));

        Enemy e_strict;
        CHECK(!reg.deserialize_json("Enemy", &e_strict, huge_pos, err, false));
        CHECK(!err.empty());
        CHECK(!reg.deserialize_json("Enemy", &e_strict, huge_neg, err, false));
        CHECK(!err.empty());

        Enemy e_clamped;
        CHECK(reg.deserialize_json("Enemy", &e_clamped, huge_pos, err, true));
        CHECK(std::isfinite(e_clamped.speed));
        CHECK(e_clamped.speed == std::numeric_limits<f32>::max());

        CHECK(reg.deserialize_json("Enemy", &e_clamped, huge_neg, err, true));
        CHECK(std::isfinite(e_clamped.speed));
        CHECK(e_clamped.speed == -std::numeric_limits<f32>::max());
    }

    // 4. Invalid JSON types & unknown type
    json::Value bad_type = json::Value::make_object();
    bad_type.set("alive", json::Value::make_string("yes"));
    CHECK(!reg.deserialize_json("Player", &strict, bad_type, err));
    CHECK(!reg.deserialize_json("Player", &strict, json::Value::make_array(), err));
    CHECK(!reg.deserialize_json("Missing", &strict, json::Value::make_object(), err));

    // 5. Binary round-trip (non-empty string and empty string)
    std::vector<u8> bytes;
    CHECK(reg.serialize_binary("Player", &src, bytes));
    CHECK(!bytes.empty());

    Player bin_dst;
    CHECK(reg.deserialize_binary("Player", &bin_dst, bytes.data(), bytes.size(), err));
    CHECK(err.empty());
    CHECK(bin_dst.alive == src.alive);
    CHECK(bin_dst.score == src.score);
    CHECK(bin_dst.level == src.level);
    CHECK(bin_dst.hp == src.hp);
    CHECK(bin_dst.precise_time == src.precise_time);
    CHECK(bin_dst.name == src.name);

    Player empty_name;
    empty_name.name.clear();
    empty_name.score = 999;
    std::vector<u8> empty_bytes;
    CHECK(reg.serialize_binary("Player", &empty_name, empty_bytes));
    Player empty_dst;
    empty_dst.name = "overwritten";
    CHECK(reg.deserialize_binary("Player", &empty_dst, empty_bytes.data(), empty_bytes.size(), err));
    CHECK(empty_dst.name.empty());
    CHECK(empty_dst.score == 999);

    // 6. Truncated binary rejection at every length < bytes.size()
    Player trunc_dst;
    for (usize len = 0; len < bytes.size(); ++len) {
        const bool ok = reg.deserialize_binary("Player", &trunc_dst, bytes.data(), len, err);
        CHECK(!ok);
    }

    // 7. Wrong type hash & corrupted magic rejection
    Enemy enemy;
    CHECK(!reg.deserialize_binary("Enemy", &enemy, bytes.data(), bytes.size(), err));
    CHECK(!err.empty());

    std::vector<u8> bad_magic = bytes;
    bad_magic[0] ^= 0xFFu;
    CHECK(!reg.deserialize_binary("Player", &trunc_dst, bad_magic.data(), bad_magic.size(), err));

    // 8. schema_json()
    CHECK(reg.schema_json("Unknown") == "{}");
    const std::string schema_str = reg.schema_json("Player");
    json::Value schema;
    CHECK(json::parse(schema_str, schema, parse_err));
    CHECK(schema.is_object());
    CHECK(schema.string_at("type") == "Player");
    const json::Value* fields = schema.find("fields");
    CHECK(fields != nullptr && fields->is_array() && fields->size() == 6u);
    if (fields != nullptr && fields->is_array() && fields->size() == 6u) {
        CHECK((*fields)[0].string_at("name") == "alive");
        CHECK((*fields)[0].string_at("type") == "bool");
        CHECK((*fields)[0].find("min") == nullptr);
        CHECK((*fields)[3].string_at("name") == "hp");
        CHECK((*fields)[3].string_at("type") == "f32");
        CHECK((*fields)[3].find("min") != nullptr && approx_eq((*fields)[3].find("min")->as_number(), 0.0));
        CHECK((*fields)[3].find("max") != nullptr && approx_eq((*fields)[3].find("max")->as_number(), 100.0));
        CHECK((*fields)[5].string_at("name") == "name");
        CHECK((*fields)[5].string_at("type") == "string");
    }

    return ::test::finish("test_reflection");
}
