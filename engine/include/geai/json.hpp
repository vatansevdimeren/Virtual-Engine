#pragma once

#include "geai/types.hpp"

#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace geai::json {

// ============================================================================
// JSON Document (RFC 8259, strict)
//
// Loading and editing documents uses the heap; nothing in here runs inside the simulation loop.
// ============================================================================

inline constexpr u32 kMaxDepth = 64u;
inline constexpr usize kMaxInputBytes = 16u * 1024u * 1024u;

enum class Type : u8 { Null, Bool, Number, String, Array, Object };

const char* type_name(Type type) noexcept;

class Value {
public:
    Value() = default;

    static Value make_null() { return Value{}; }
    static Value make_bool(bool v);
    static Value make_number(f64 v);
    static Value make_string(std::string v);
    static Value make_array() { return Value{Type::Array}; }
    static Value make_object() { return Value{Type::Object}; }

    Type type() const noexcept { return type_; }
    bool is_null() const noexcept { return type_ == Type::Null; }
    bool is_bool() const noexcept { return type_ == Type::Bool; }
    bool is_number() const noexcept { return type_ == Type::Number; }
    bool is_string() const noexcept { return type_ == Type::String; }
    bool is_array() const noexcept { return type_ == Type::Array; }
    bool is_object() const noexcept { return type_ == Type::Object; }

    // Each accessor returns a neutral value if the type does not match.
    bool as_bool(bool fallback = false) const noexcept { return is_bool() ? bool_ : fallback; }
    f64 as_number(f64 fallback = 0.0) const noexcept { return is_number() ? number_ : fallback; }
    const std::string& as_string() const noexcept { return string_; }

    // Array elements, or object members in document order (names in keys()).
    usize size() const noexcept { return items_.size(); }
    const std::vector<Value>& items() const noexcept { return items_; }
    const std::vector<std::string>& keys() const noexcept { return keys_; }
    const Value& operator[](usize i) const noexcept { return items_[i]; }
    Value& operator[](usize i) noexcept { return items_[i]; }

    const Value* find(std::string_view key) const noexcept;
    Value* find(std::string_view key) noexcept;

    // Text of a string member, or "" if it is missing or not a string.
    std::string_view string_at(std::string_view key) const noexcept;

    void push_back(Value v);
    void insert(usize index, Value v);              // Array; index <= size()
    void set(std::string_view key, Value v);        // Object; replaces or appends
    void append_member(std::string key, Value v);   // Object; the key must not exist yet
    bool erase(std::string_view key);               // Object
    bool erase_index(usize index);                  // Array

    bool operator==(const Value& rhs) const noexcept;
    bool operator!=(const Value& rhs) const noexcept { return !(*this == rhs); }

private:
    explicit Value(Type type) : type_(type) {}

    Type type_ = Type::Null;
    bool bool_ = false;
    f64 number_ = 0.0;
    std::string string_;
    std::vector<Value> items_;
    std::vector<std::string> keys_;
};

struct ParseError {
    std::string message;
    usize offset = 0;
    u32 line = 0;    // 1-based
    u32 column = 0;  // 1-based, in bytes
};

// Parses a complete document. Rejects trailing data, duplicate object keys, invalid UTF-8, numbers
// that do not fit a double, and nesting deeper than kMaxDepth.
bool parse(std::string_view text, Value& out, ParseError& error);

// Serializes. indent < 0 gives the compact form; otherwise objects and arrays of containers are
// broken into lines, while arrays of plain values stay on one line.
std::string dump(const Value& value, i32 indent = -1);

// Appends text as a quoted JSON string. Invalid UTF-8 bytes become U+FFFD.
void append_quoted(std::string& out, std::string_view text);

// Appends the shortest text that parses back to the same number ("null" if not finite).
void append_number(std::string& out, f64 value);

// ============================================================================
// JSON Pointer (RFC 6901) & JSON Patch (RFC 6902)
// ============================================================================

// Returns nullptr if the pointer is malformed or names nothing.
const Value* resolve(const Value& root, std::string_view pointer) noexcept;

struct PatchError {
    std::string path;     // JSON pointer to the offending operation, e.g. "/3"
    std::string message;
};

// Applies an array of {"op","path","value"} objects with op add, replace, remove or test.
// All or nothing: on failure the document is unchanged.
bool apply_patch(Value& document, const Value& operations, PatchError& error);

// Finds the first complete JSON object in free text, e.g. a model's answer wrapped in prose or a
// Markdown code fence. An object that is never closed is returned up to the end of the text, so that
// parse() can report where it was cut off. Returns an empty view if there is none.
std::string_view extract_object(std::string_view text) noexcept;

}  // namespace geai::json
