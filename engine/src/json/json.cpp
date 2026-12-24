#include "geai/json.hpp"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <system_error>
#include <unordered_set>

namespace geai::json {

const char* type_name(Type type) noexcept {
    switch (type) {
        case Type::Null: return "null";
        case Type::Bool: return "boolean";
        case Type::Number: return "number";
        case Type::String: return "string";
        case Type::Array: return "array";
        case Type::Object: return "object";
        default: return "unknown";
    }
}

// ============================================================================
// Value
// ============================================================================

Value Value::make_bool(bool v) {
    Value out{Type::Bool};
    out.bool_ = v;
    return out;
}

Value Value::make_number(f64 v) {
    Value out{Type::Number};
    out.number_ = v;
    return out;
}

Value Value::make_string(std::string v) {
    Value out{Type::String};
    out.string_ = std::move(v);
    return out;
}

const Value* Value::find(std::string_view key) const noexcept {
    if (type_ != Type::Object) {
        return nullptr;
    }
    for (usize i = 0; i < keys_.size(); ++i) {
        if (keys_[i] == key) {
            return &items_[i];
        }
    }
    return nullptr;
}

Value* Value::find(std::string_view key) noexcept {
    return const_cast<Value*>(static_cast<const Value*>(this)->find(key));
}

std::string_view Value::string_at(std::string_view key) const noexcept {
    const Value* v = find(key);
    return (v != nullptr && v->is_string()) ? std::string_view(v->string_) : std::string_view{};
}

void Value::push_back(Value v) {
    items_.push_back(std::move(v));
}

void Value::insert(usize index, Value v) {
    items_.insert(items_.begin() + static_cast<isize>(index), std::move(v));
}

void Value::set(std::string_view key, Value v) {
    if (Value* existing = find(key)) {
        *existing = std::move(v);
        return;
    }
    append_member(std::string(key), std::move(v));
}

void Value::append_member(std::string key, Value v) {
    keys_.push_back(std::move(key));
    try {
        items_.push_back(std::move(v));
    } catch (...) {
        keys_.pop_back();  // keep both lists the same length
        throw;
    }
}

bool Value::erase(std::string_view key) {
    for (usize i = 0; i < keys_.size(); ++i) {
        if (keys_[i] == key) {
            keys_.erase(keys_.begin() + static_cast<isize>(i));
            items_.erase(items_.begin() + static_cast<isize>(i));
            return true;
        }
    }
    return false;
}

bool Value::erase_index(usize index) {
    if (type_ != Type::Array || index >= items_.size()) {
        return false;
    }
    items_.erase(items_.begin() + static_cast<isize>(index));
    return true;
}

bool Value::operator==(const Value& rhs) const noexcept {
    if (type_ != rhs.type_) {
        return false;
    }
    switch (type_) {
        case Type::Null: return true;
        case Type::Bool: return bool_ == rhs.bool_;
        case Type::Number: return number_ == rhs.number_;
        case Type::String: return string_ == rhs.string_;
        case Type::Array: return items_ == rhs.items_;
        case Type::Object: {
            if (items_.size() != rhs.items_.size()) {
                return false;
            }
            for (usize i = 0; i < keys_.size(); ++i) {
                const Value* other = rhs.find(keys_[i]);
                if (other == nullptr || !(items_[i] == *other)) {
                    return false;
                }
            }
            return true;
        }
        default: return false;
    }
}

// ============================================================================
// UTF-8
// ============================================================================

namespace {

// Length of the valid UTF-8 sequence at text[pos] (1-4), or 0 if it is invalid.
usize utf8_sequence_length(std::string_view text, usize pos) noexcept {
    const auto at = [&](usize i) noexcept { return static_cast<u32>(static_cast<u8>(text[i])); };
    const usize left = text.size() - pos;
    const u32 b0 = at(pos);
    const auto is_tail = [&](usize i) noexcept { return (at(i) & 0xC0u) == 0x80u; };
    if (b0 < 0x80u) {
        return 1u;
    }
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        return (left >= 2u && is_tail(pos + 1u)) ? 2u : 0u;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (left < 3u || !is_tail(pos + 1u) || !is_tail(pos + 2u)) {
            return 0u;
        }
        const u32 b1 = at(pos + 1u);
        const bool overlong = b0 == 0xE0u && b1 < 0xA0u;
        const bool surrogate = b0 == 0xEDu && b1 > 0x9Fu;
        return (overlong || surrogate) ? 0u : 3u;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (left < 4u || !is_tail(pos + 1u) || !is_tail(pos + 2u) || !is_tail(pos + 3u)) {
            return 0u;
        }
        const u32 b1 = at(pos + 1u);
        const bool overlong = b0 == 0xF0u && b1 < 0x90u;
        const bool too_large = b0 == 0xF4u && b1 > 0x8Fu;
        return (overlong || too_large) ? 0u : 4u;
    }
    return 0u;
}

void append_utf8(std::string& out, u32 cp) {
    if (cp < 0x80u) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

// ============================================================================
// Parser
// ============================================================================

class Parser {
public:
    Parser(std::string_view text, ParseError& error) : text_(text), error_(error) {}

    bool run(Value& out) {
        if (text_.size() > kMaxInputBytes) {
            return fail("document is too large");
        }
        if (text_.substr(0, 3) == "\xEF\xBB\xBF") {
            pos_ = 3;  // UTF-8 byte order mark written by some editors
        }
        skip_space();
        if (!parse_value(out, 0u)) {
            return false;
        }
        skip_space();
        return pos_ == text_.size() ? true : fail("unexpected text after the end of the document");
    }

private:
    bool fail(std::string message) {
        error_.message = std::move(message);
        error_.offset = pos_;
        error_.line = 1u;
        error_.column = 1u;
        for (usize i = 0; i < pos_ && i < text_.size(); ++i) {
            if (text_[i] == '\n') {
                ++error_.line;
                error_.column = 1u;
            } else {
                ++error_.column;
            }
        }
        return false;
    }

    bool at_end() const noexcept { return pos_ >= text_.size(); }
    char peek() const noexcept { return at_end() ? '\0' : text_[pos_]; }

    void skip_space() noexcept {
        while (!at_end()) {
            const char c = text_[pos_];
            if (c != ' ' && c != '\t' && c != '\n' && c != '\r') {
                break;
            }
            ++pos_;
        }
    }

    bool parse_word(std::string_view word) {
        if (text_.substr(pos_, word.size()) != word) {
            return fail("invalid value");
        }
        pos_ += word.size();
        return true;
    }

    bool parse_value(Value& out, u32 depth) {
        if (depth >= kMaxDepth) {
            return fail("nesting is too deep");
        }
        if (at_end()) {
            return fail("unexpected end of text (the document may have been cut off)");
        }
        switch (peek()) {
            case '{': return parse_object(out, depth);
            case '[': return parse_array(out, depth);
            case '"': {
                std::string s;
                if (!parse_string(s)) {
                    return false;
                }
                out = Value::make_string(std::move(s));
                return true;
            }
            case 't':
                out = Value::make_bool(true);
                return parse_word("true");
            case 'f':
                out = Value::make_bool(false);
                return parse_word("false");
            case 'n':
                out = Value::make_null();
                return parse_word("null");
            default: return parse_number(out);
        }
    }

    bool parse_object(Value& out, u32 depth) {
        ++pos_;
        out = Value::make_object();
        std::unordered_set<std::string> seen;
        skip_space();
        if (peek() == '}') {
            ++pos_;
            return true;
        }
        for (;;) {
            skip_space();
            if (peek() != '"') {
                return fail(at_end() ? "unexpected end of text inside an object"
                                     : "expected a quoted member name");
            }
            const usize key_pos = pos_;
            std::string key;
            if (!parse_string(key)) {
                return false;
            }
            if (!seen.insert(key).second) {
                pos_ = key_pos;
                return fail("duplicate member name \"" + key + "\"");
            }
            skip_space();
            if (peek() != ':') {
                return fail("expected ':' after the member name");
            }
            ++pos_;
            skip_space();
            Value member;
            if (!parse_value(member, depth + 1u)) {
                return false;
            }
            out.append_member(std::move(key), std::move(member));
            skip_space();
            const char c = peek();
            if (c == '}') {
                ++pos_;
                return true;
            }
            if (c != ',') {
                return fail(at_end() ? "unexpected end of text inside an object"
                                     : "expected ',' or '}' after a member");
            }
            ++pos_;
        }
    }

    bool parse_array(Value& out, u32 depth) {
        ++pos_;
        out = Value::make_array();
        skip_space();
        if (peek() == ']') {
            ++pos_;
            return true;
        }
        for (;;) {
            skip_space();
            Value item;
            if (!parse_value(item, depth + 1u)) {
                return false;
            }
            out.push_back(std::move(item));
            skip_space();
            const char c = peek();
            if (c == ']') {
                ++pos_;
                return true;
            }
            if (c != ',') {
                return fail(at_end() ? "unexpected end of text inside an array"
                                     : "expected ',' or ']' after an element");
            }
            ++pos_;
        }
    }

    bool parse_hex4(u32& out) {
        if (text_.size() - pos_ < 4u) {
            return fail("incomplete \\u escape");
        }
        u32 value = 0u;
        const char* first = text_.data() + pos_;
        const auto res = std::from_chars(first, first + 4, value, 16);
        if (res.ec != std::errc{} || res.ptr != first + 4) {
            return fail("invalid \\u escape");
        }
        pos_ += 4;
        out = value;
        return true;
    }

    bool parse_string(std::string& out) {
        ++pos_;
        for (;;) {
            if (at_end()) {
                return fail("unexpected end of text inside a string");
            }
            const char c = text_[pos_];
            if (c == '"') {
                ++pos_;
                return true;
            }
            if (static_cast<u8>(c) < 0x20u) {
                return fail("control character inside a string (use an escape such as \\n)");
            }
            if (c != '\\') {
                const usize length = utf8_sequence_length(text_, pos_);
                if (length == 0u) {
                    return fail("invalid UTF-8");
                }
                out.append(text_, pos_, length);
                pos_ += length;
                continue;
            }
            ++pos_;
            const char esc = peek();
            ++pos_;
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    u32 cp = 0u;
                    if (!parse_hex4(cp)) {
                        return false;
                    }
                    if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        return fail("unpaired surrogate in \\u escape");
                    }
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        u32 low = 0u;
                        if (text_.substr(pos_, 2) != "\\u") {
                            return fail("unpaired surrogate in \\u escape");
                        }
                        pos_ += 2;
                        if (!parse_hex4(low)) {
                            return false;
                        }
                        if (low < 0xDC00u || low > 0xDFFFu) {
                            return fail("unpaired surrogate in \\u escape");
                        }
                        cp = 0x10000u + ((cp - 0xD800u) << 10u) + (low - 0xDC00u);
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    --pos_;
                    return fail("invalid escape sequence");
            }
        }
    }

    bool parse_number(Value& out) {
        // from_chars accepts forms JSON does not (".5", "1.", "inf"), so check the grammar first.
        const usize start = pos_;
        usize p = pos_;
        const auto digit = [&](usize i) noexcept {
            return i < text_.size() && text_[i] >= '0' && text_[i] <= '9';
        };
        if (p < text_.size() && text_[p] == '-') {
            ++p;
        }
        if (!digit(p)) {
            return fail("invalid value");
        }
        if (text_[p] == '0' && digit(p + 1u)) {
            return fail("numbers must not have leading zeros");
        }
        while (digit(p)) {
            ++p;
        }
        if (p < text_.size() && text_[p] == '.') {
            ++p;
            if (!digit(p)) {
                return fail("expected a digit after the decimal point");
            }
            while (digit(p)) {
                ++p;
            }
        }
        if (p < text_.size() && (text_[p] == 'e' || text_[p] == 'E')) {
            ++p;
            if (p < text_.size() && (text_[p] == '+' || text_[p] == '-')) {
                ++p;
            }
            if (!digit(p)) {
                return fail("expected a digit in the exponent");
            }
            while (digit(p)) {
                ++p;
            }
        }
        f64 value = 0.0;
        const auto res = std::from_chars(text_.data() + start, text_.data() + p, value);
        if (res.ec != std::errc{} || !std::isfinite(value)) {
            return fail("number is out of range");
        }
        pos_ = p;
        out = Value::make_number(value);
        return true;
    }

    std::string_view text_;
    ParseError& error_;
    usize pos_ = 0;
};

}  // namespace

bool parse(std::string_view text, Value& out, ParseError& error) {
    error = ParseError{};
    Value result;
    if (!Parser(text, error).run(result)) {
        return false;
    }
    out = std::move(result);
    return true;
}

// ============================================================================
// Writer
// ============================================================================

void append_quoted(std::string& out, std::string_view text) {
    out.push_back('"');
    for (usize i = 0; i < text.size();) {
        const char c = text[i];
        const u8 b = static_cast<u8>(c);
        if (b >= 0x80u) {
            const usize length = utf8_sequence_length(text, i);
            if (length == 0u) {
                out += "\xEF\xBF\xBD";
                ++i;
            } else {
                out.append(text, i, length);
                i += length;
            }
            continue;
        }
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (b < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(b));
                    out += buf;
                } else {
                    out.push_back(c);
                }
                break;
        }
        ++i;
    }
    out.push_back('"');
}

void append_number(std::string& out, f64 value) {
    if (!std::isfinite(value)) {
        out += "null";
        return;
    }
    if (value == 0.0) {
        out.push_back('0');  // also for -0
        return;
    }
    char buf[40];
    const auto res = std::to_chars(buf, buf + sizeof(buf), value);
    out.append(buf, res.ec == std::errc{} ? static_cast<usize>(res.ptr - buf) : 0u);
}

namespace {

void new_line(std::string& out, i32 indent, u32 depth) {
    out.push_back('\n');
    out.append(static_cast<usize>(indent) * depth, ' ');
}

void dump_value(std::string& out, const Value& value, i32 indent, u32 depth) {
    switch (value.type()) {
        case Type::Null: out += "null"; return;
        case Type::Bool: out += value.as_bool() ? "true" : "false"; return;
        case Type::Number: append_number(out, value.as_number()); return;
        case Type::String: append_quoted(out, value.as_string()); return;
        case Type::Array:
        case Type::Object:
        default: break;
    }

    const bool is_object = value.is_object();
    bool multi_line = indent >= 0 && value.size() > 0u;
    if (multi_line && !is_object) {
        bool all_plain = true;
        bool all_text = true;
        for (const Value& item : value.items()) {
            all_plain = all_plain && !item.is_array() && !item.is_object();
            all_text = all_text && item.is_string();
        }
        multi_line = !all_plain || (all_text && value.size() > 4u);  // e.g. rows of a tile map
    }

    out.push_back(is_object ? '{' : '[');
    for (usize i = 0; i < value.size(); ++i) {
        if (i > 0u) {
            out.push_back(',');
            if (indent >= 0 && !multi_line) {
                out.push_back(' ');
            }
        }
        if (multi_line) {
            new_line(out, indent, depth + 1u);
        }
        if (is_object) {
            append_quoted(out, value.keys()[i]);
            out += indent >= 0 ? ": " : ":";
        }
        dump_value(out, value[i], indent, depth + 1u);
    }
    if (multi_line) {
        new_line(out, indent, depth);
    }
    out.push_back(is_object ? '}' : ']');
}

}  // namespace

std::string dump(const Value& value, i32 indent) {
    std::string out;
    dump_value(out, value, indent, 0u);
    return out;
}

// ============================================================================
// JSON Pointer & Patch
// ============================================================================

namespace {

bool split_pointer(std::string_view pointer, std::vector<std::string>& out) {
    out.clear();
    if (pointer.empty()) {
        return true;
    }
    if (pointer[0] != '/') {
        return false;
    }
    std::string token;
    for (usize i = 1; i <= pointer.size(); ++i) {
        if (i == pointer.size() || pointer[i] == '/') {
            out.push_back(std::move(token));
            token.clear();
            continue;
        }
        if (pointer[i] != '~') {
            token.push_back(pointer[i]);
            continue;
        }
        ++i;
        if (i >= pointer.size() || (pointer[i] != '0' && pointer[i] != '1')) {
            return false;
        }
        token.push_back(pointer[i] == '0' ? '~' : '/');
    }
    return true;
}

bool parse_index(std::string_view token, usize& out) noexcept {
    if (token.empty() || (token.size() > 1u && token[0] == '0')) {
        return false;
    }
    const auto res = std::from_chars(token.data(), token.data() + token.size(), out);
    return res.ec == std::errc{} && res.ptr == token.data() + token.size();
}

const Value* child(const Value& parent, std::string_view token) noexcept {
    if (parent.is_object()) {
        return parent.find(token);
    }
    usize index = 0;
    if (parent.is_array() && parse_index(token, index) && index < parent.size()) {
        return &parent[index];
    }
    return nullptr;
}

bool apply_operation(Value& root, const Value& operation, std::string& message) {
    if (!operation.is_object()) {
        message = "each patch operation must be an object";
        return false;
    }
    const std::string_view op = operation.string_at("op");
    const Value* path = operation.find("path");
    const Value* value = operation.find("value");
    if (path == nullptr || !path->is_string()) {
        message = "missing \"path\"";
        return false;
    }
    const std::string quoted_path = "\"" + path->as_string() + "\"";
    const bool is_add = op == "add";
    const bool is_replace = op == "replace";
    const bool is_remove = op == "remove";
    const bool is_test = op == "test";
    if (!is_add && !is_replace && !is_remove && !is_test) {
        message = "\"op\" must be add, replace, remove or test";
        return false;
    }
    if (!is_remove && value == nullptr) {
        message = "missing \"value\"";
        return false;
    }

    std::vector<std::string> tokens;
    if (!split_pointer(path->as_string(), tokens) || tokens.size() > kMaxDepth) {
        message = "path " + quoted_path + " is not a valid JSON pointer";
        return false;
    }
    if (tokens.empty()) {
        if (is_remove) {
            message = "the whole document cannot be removed";
            return false;
        }
        if (is_test) {
            message = "test failed at " + quoted_path;
            return root == *value;
        }
        root = Value(*value);
        return true;
    }

    Value* parent = &root;
    for (usize i = 0; i + 1u < tokens.size(); ++i) {
        parent = const_cast<Value*>(child(*parent, tokens[i]));
        if (parent == nullptr) {
            message = "path " + quoted_path + " does not exist (at \"" + tokens[i] + "\")";
            return false;
        }
    }

    const std::string& last = tokens.back();
    if (is_add) {
        if (parent->is_object()) {
            parent->set(last, *value);
            return true;
        }
        if (parent->is_array()) {
            usize index = parent->size();
            if (last != "-" && (!parse_index(last, index) || index > parent->size())) {
                message = "path " + quoted_path + " has an array index that is out of range (use \"-\" to append)";
                return false;
            }
            parent->insert(index, *value);
            return true;
        }
        message = "path " + quoted_path + " points into a plain value";
        return false;
    }

    Value* target = const_cast<Value*>(child(*parent, last));
    if (target == nullptr) {
        message = "path " + quoted_path + " does not exist";
        return false;
    }
    if (is_test) {
        message = "test failed at " + quoted_path;
        return *target == *value;
    }
    if (is_replace) {
        *target = Value(*value);
        return true;
    }
    if (parent->is_object()) {
        return parent->erase(last);
    }
    usize index = 0;
    return parse_index(last, index) && parent->erase_index(index);
}

}  // namespace

const Value* resolve(const Value& root, std::string_view pointer) noexcept {
    try {
        std::vector<std::string> tokens;
        if (!split_pointer(pointer, tokens)) {
            return nullptr;
        }
        const Value* node = &root;
        for (const std::string& token : tokens) {
            node = child(*node, token);
            if (node == nullptr) {
                return nullptr;
            }
        }
        return node;
    } catch (...) {
        return nullptr;
    }
}

bool apply_patch(Value& document, const Value& operations, PatchError& error) {
    error = PatchError{};
    if (!operations.is_array()) {
        error.message = "a patch must be an array of operations";
        return false;
    }
    Value result = document;
    for (usize i = 0; i < operations.size(); ++i) {
        std::string message;
        if (!apply_operation(result, operations[i], message)) {
            error.path = "/" + std::to_string(i);
            error.message = std::move(message);
            return false;
        }
    }
    document = std::move(result);
    return true;
}

std::string_view extract_object(std::string_view text) noexcept {
    for (usize start = text.find('{'); start != std::string_view::npos; start = text.find('{', start + 1u)) {
        // Prose may contain braces too ("use {score}"): JSON objects start with '"' or '}'.
        const usize next = text.find_first_not_of(" \t\r\n", start + 1u);
        if (next == std::string_view::npos || (text[next] != '"' && text[next] != '}')) {
            continue;
        }
        u32 depth = 0u;
        bool in_string = false;
        for (usize i = start; i < text.size(); ++i) {
            const char c = text[i];
            if (in_string) {
                if (c == '\\') {
                    ++i;
                } else if (c == '"') {
                    in_string = false;
                }
            } else if (c == '"') {
                in_string = true;
            } else if (c == '{' || c == '[') {
                ++depth;
            } else if (c == '}' || c == ']') {
                if (--depth == 0u) {
                    return text.substr(start, i - start + 1u);
                }
            }
        }
        // Never closed: hand over the rest so that the parser can say where it was cut off.
        return text.substr(start);
    }
    return {};
}

}  // namespace geai::json
