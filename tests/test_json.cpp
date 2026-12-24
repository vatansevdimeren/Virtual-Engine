#include "geai/json.hpp"
#include "test_support.hpp"

#include <cmath>
#include <limits>
#include <string>

using geai::f64;
using geai::usize;
using namespace geai::json;

namespace {

bool parses(std::string_view text) {
    Value v;
    ParseError e;
    return parse(text, v, e);
}

Value must(std::string_view text) {
    Value v;
    ParseError e;
    if (!parse(text, v, e)) {
        std::fprintf(stderr, "cannot parse: %s\n", e.message.c_str());
        ++test::g_failures;
    }
    return v;
}

void test_accepts() {
    const Value v = must(R"( {"a": [1, -2.5e3, true, false, null], "b": {"c": "x\n\u00e7\ud83d\ude00"}} )");
    CHECK(v.is_object() && v.size() == 2u);
    const Value* a = v.find("a");
    CHECK(a != nullptr && a->is_array() && a->size() == 5u);
    CHECK((*a)[0].as_number() == 1.0);
    CHECK((*a)[1].as_number() == -2500.0);
    CHECK((*a)[2].as_bool());
    CHECK((*a)[4].is_null());
    CHECK(v.find("b")->string_at("c") == "x\n\xC3\xA7\xF0\x9F\x98\x80");
    CHECK(v.find("missing") == nullptr);
    CHECK(parses("0") && parses("-0.5") && parses("\"\"") && parses("[]") && parses("{}"));
}

void test_rejects() {
    const char* bad[] = {"", " ", "{", "[1,]", "{\"a\":1,}", "{a:1}", "01", "1.", ".5", "+1", "1e", "nul", "truex",
                         "\"abc", "\"\\x\"", "\"\\ud800\"", "\"\\udc00\"", "\"\t\"", "[1] 2", "{\"a\":1,\"a\":2}",
                         "1e999", "NaN", "[1 2]", "{\"a\" 1}", "\"\xff\"", "\"\xc0\x80\"", "// x\n1", "-"};
    for (const char* text : bad) {
        if (parses(text)) {
            std::fprintf(stderr, "accepted: %s\n", text);
            ++test::g_failures;
        }
    }
    CHECK(!parses(std::string_view("1\0", 2)));
    CHECK(parses(std::string(kMaxDepth - 1u, '[') + std::string(kMaxDepth - 1u, ']')));
    CHECK(!parses(std::string(kMaxDepth + 1u, '[') + std::string(kMaxDepth + 1u, ']')));
    CHECK(!parses(std::string(200000, '[')));

    Value v = Value::make_number(5.0);
    ParseError e;
    CHECK(!parse("{\n  \"a\": x\n}", v, e));
    CHECK(e.line == 2u && e.column == 8u && !e.message.empty());
}

void test_dump() {
    const char* text = R"({"a":[1,2.5,"q\"\\"],"b":{"c":null},"d":[],"e":{}})";
    const Value v = must(text);
    CHECK(dump(v) == text);
    CHECK(must(dump(v, 2)) == v);
    std::string s;
    append_number(s, 0.1);
    CHECK(s == "0.1");
    s.clear();
    append_number(s, std::numeric_limits<f64>::quiet_NaN());
    CHECK(s == "null");
    s.clear();
    append_quoted(s, "a\x01\xff\xC3\xA7");
    CHECK(s == "\"a\\u0001\xEF\xBF\xBD\xC3\xA7\"" || s == "\"a\\u0001\\ufffd\xC3\xA7\"");
    for (const f64 x : {1e300, -1e-300, 1.0 / 3.0, 123456789012345680.0, 5e-324}) {
        s.clear();
        append_number(s, x);
        CHECK(must(s).as_number() == x);
    }
}

void test_patch() {
    Value doc = must(R"({"a":{"b":[1,2,3]},"x/y":1,"m~n":2})");
    const Value original = doc;
    PatchError e;
    CHECK(resolve(doc, "/a/b/1")->as_number() == 2.0);
    CHECK(resolve(doc, "/x~1y")->as_number() == 1.0);
    CHECK(resolve(doc, "/m~0n")->as_number() == 2.0);
    CHECK(resolve(doc, "") == &doc);
    CHECK(resolve(doc, "/a/b/3") == nullptr && resolve(doc, "/a/b/01") == nullptr && resolve(doc, "a") == nullptr);

    CHECK(apply_patch(doc, must(R"([{"op":"add","path":"/a/b/1","value":9},{"op":"add","path":"/a/b/-","value":4},
        {"op":"remove","path":"/a/b/0"},{"op":"replace","path":"/x~1y","value":"z"},{"op":"add","path":"/new","value":{}},
        {"op":"test","path":"/a/b","value":[9,2,3,4]}])"), e));
    CHECK(dump(doc) == R"({"a":{"b":[9,2,3,4]},"x/y":"z","m~n":2,"new":{}})");

    doc = original;
    const char* bad[] = {R"([{"op":"remove","path":"/a"},{"op":"remove","path":"/nope"}])",
                         R"([{"op":"replace","path":"/a/b/7","value":1}])", R"([{"op":"add","path":"/a/b/5","value":1}])",
                         R"([{"op":"test","path":"/a/b/0","value":2}])", R"([{"op":"jump","path":"/a"}])",
                         R"([{"op":"add","path":"/q/r","value":1}])", R"([{"path":"/a"}])", R"([5])", R"({"op":"remove"})",
                         R"([{"op":"add","path":"/z"}])"};
    for (const char* text : bad) {
        e = {};
        CHECK(!apply_patch(doc, must(text), e));
        CHECK(!e.message.empty());
        CHECK(doc == original);
    }
}

void test_extract() {
    CHECK(extract_object("Sure!\n```json\n{\"a\":\"}\\\"{\"}\n```\nDone {x}") == "{\"a\":\"}\\\"{\"}");
    CHECK(extract_object("no object").empty());
    CHECK(extract_object("x {\"a\": [1, 2") == "{\"a\": [1, 2");  // Cut off: the parser reports it
    CHECK(extract_object("").empty());
}

}  // namespace

int main() {
    test_accepts();
    test_rejects();
    test_dump();
    test_patch();
    test_extract();
    return test::finish("test_json");
}
