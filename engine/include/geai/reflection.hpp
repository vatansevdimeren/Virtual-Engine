#pragma once

#include "geai/json.hpp"
#include "geai/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace geai::reflect {

// ============================================================================
// Runtime Type Reflection & Auto-JSON / Binary Serialization (ABI-independent)
//
// Uses typed member-pointer closures instead of offsetof/null-dereference so
// non-standard-layout structs (e.g., structs containing std::string) are
// reflected with 100% standards-compliant C++20 and zero undefined behavior.
// ============================================================================

enum class FieldType : u8 { Bool, I32, U32, F32, F64, String };

inline const char* field_type_name(FieldType type) noexcept {
    switch (type) {
        case FieldType::Bool:   return "bool";
        case FieldType::I32:    return "i32";
        case FieldType::U32:    return "u32";
        case FieldType::F32:    return "f32";
        case FieldType::F64:    return "f64";
        case FieldType::String: return "string";
    }
    return "unknown";
}

struct FieldInfo {
    std::string name;
    FieldType type = FieldType::Bool;
    usize offset = 0u;
    f64 min_val = 0.0;
    f64 max_val = 0.0;
    bool has_range = false;
};

struct TypeInfo {
    std::string name;
    usize size_bytes = 0u;
    std::vector<FieldInfo> fields;
};

namespace detail {

inline constexpr u32 kBinaryMagic = 0x47455246u;  // "GERF"
inline constexpr u16 kBinaryVersion = 1u;
inline constexpr usize kBinaryHeaderSize = sizeof(u32) + sizeof(u16) + sizeof(u16) + sizeof(u64);

template <typename M>
struct FieldTypeTraits {
    static_assert(!std::is_same_v<M, M>,
                  "Unsupported reflected field type. Supported: bool, i32, u32, f32, f64, std::string.");
};

template <>
struct FieldTypeTraits<bool> {
    static constexpr FieldType kType = FieldType::Bool;
};
template <>
struct FieldTypeTraits<i32> {
    static constexpr FieldType kType = FieldType::I32;
};
template <>
struct FieldTypeTraits<u32> {
    static constexpr FieldType kType = FieldType::U32;
};
template <>
struct FieldTypeTraits<f32> {
    static constexpr FieldType kType = FieldType::F32;
};
template <>
struct FieldTypeTraits<f64> {
    static constexpr FieldType kType = FieldType::F64;
};
template <>
struct FieldTypeTraits<std::string> {
    static constexpr FieldType kType = FieldType::String;
};

template <typename V>
inline void append_scalar_le(std::vector<u8>& out, const V& value) {
    static_assert(std::is_trivially_copyable_v<V>, "Scalar must be trivially copyable");
    const usize pos = out.size();
    out.resize(pos + sizeof(V));
    std::memcpy(out.data() + pos, &value, sizeof(V));
}

template <typename V>
inline bool read_scalar_le(const u8*& cursor, const u8* end, V& out) noexcept {
    static_assert(std::is_trivially_copyable_v<V>, "Scalar must be trivially copyable");
    if (static_cast<usize>(end - cursor) < sizeof(V)) {
        return false;
    }
    std::memcpy(&out, cursor, sizeof(V));
    cursor += sizeof(V);
    return true;
}

struct FieldOps {
    std::function<void(const void* instance, json::Value& out_obj, std::string_view name)> to_json;
    std::function<bool(void* instance, const json::Value& val, bool clamp_range, std::string& out_error)> from_json;
    std::function<void(const void* instance, std::vector<u8>& out_bytes)> to_bytes;
    std::function<bool(void* instance, const u8*& cursor, const u8* end, std::string& out_error)> from_bytes;
};

struct RegisteredType {
    TypeInfo info;
    std::vector<FieldOps> ops;
};

template <typename T, typename M>
inline FieldOps make_field_ops(M T::* member, std::string field_name, bool has_range, f64 min_val, f64 max_val) {
    FieldOps fops;

    fops.to_json = [member](const void* instance, json::Value& out_obj, std::string_view name) {
        const auto* obj = static_cast<const T*>(instance);
        const M& value = obj->*member;
        if constexpr (std::is_same_v<M, bool>) {
            out_obj.set(name, json::Value::make_bool(value));
        } else if constexpr (std::is_same_v<M, i32> || std::is_same_v<M, u32> ||
                             std::is_same_v<M, f32> || std::is_same_v<M, f64>) {
            out_obj.set(name, json::Value::make_number(static_cast<f64>(value)));
        } else if constexpr (std::is_same_v<M, std::string>) {
            out_obj.set(name, json::Value::make_string(value));
        }
    };

    fops.from_json = [member, field_name, has_range, min_val, max_val](
                         void* instance, const json::Value& val, bool clamp_range, std::string& out_error) -> bool {
        (void)has_range;
        (void)min_val;
        (void)max_val;
        (void)clamp_range;
        auto* obj = static_cast<T*>(instance);
        M& target = obj->*member;

        if constexpr (std::is_same_v<M, bool>) {
            if (!val.is_bool()) {
                out_error = "field '" + field_name + "' expected bool";
                return false;
            }
            target = val.as_bool();
            return true;
        } else if constexpr (std::is_same_v<M, std::string>) {
            if (!val.is_string()) {
                out_error = "field '" + field_name + "' expected string";
                return false;
            }
            target = val.as_string();
            return true;
        } else {
            if (!val.is_number()) {
                out_error = "field '" + field_name + "' expected number";
                return false;
            }
            f64 n = val.as_number();
            if (!std::isfinite(n)) {
                out_error = "field '" + field_name + "' must be finite";
                return false;
            }
            if (has_range) {
                if (clamp_range) {
                    n = std::clamp(n, min_val, max_val);
                } else if (n < min_val || n > max_val) {
                    out_error = "field '" + field_name + "' out of range";
                    return false;
                }
            }
            if constexpr (std::is_same_v<M, i32>) {
                constexpr f64 kMin = static_cast<f64>(std::numeric_limits<i32>::min());
                constexpr f64 kMax = static_cast<f64>(std::numeric_limits<i32>::max());
                if (clamp_range) {
                    n = std::clamp(n, kMin, kMax);
                } else if (n < kMin || n > kMax) {
                    out_error = "field '" + field_name + "' overflows i32";
                    return false;
                }
                target = static_cast<i32>(n);
            } else if constexpr (std::is_same_v<M, u32>) {
                constexpr f64 kMax = static_cast<f64>(std::numeric_limits<u32>::max());
                if (clamp_range) {
                    n = std::clamp(n, 0.0, kMax);
                } else if (n < 0.0 || n > kMax) {
                    out_error = "field '" + field_name + "' overflows u32";
                    return false;
                }
                target = static_cast<u32>(n);
            } else if constexpr (std::is_same_v<M, f32>) {
                constexpr f64 kMin = -static_cast<f64>(std::numeric_limits<f32>::max());
                constexpr f64 kMax = static_cast<f64>(std::numeric_limits<f32>::max());
                if (clamp_range) {
                    n = std::clamp(n, kMin, kMax);
                } else if (n < kMin || n > kMax) {
                    out_error = "field '" + field_name + "' overflows f32";
                    return false;
                }
                target = static_cast<f32>(n);
            } else if constexpr (std::is_same_v<M, f64>) {
                target = n;
            }
            return true;
        }
    };

    fops.to_bytes = [member](const void* instance, std::vector<u8>& out_bytes) {
        const auto* obj = static_cast<const T*>(instance);
        const M& value = obj->*member;
        const u8 tag = static_cast<u8>(FieldTypeTraits<M>::kType);
        out_bytes.push_back(tag);
        if constexpr (std::is_same_v<M, bool>) {
            out_bytes.push_back(value ? 1u : 0u);
        } else if constexpr (std::is_same_v<M, std::string>) {
            const u32 len = static_cast<u32>(value.size());
            append_scalar_le(out_bytes, len);
            if (len > 0u) {
                const usize pos = out_bytes.size();
                out_bytes.resize(pos + len);
                std::memcpy(out_bytes.data() + pos, value.data(), len);
            }
        } else {
            append_scalar_le(out_bytes, value);
        }
    };

    fops.from_bytes = [member, field_name](
                          void* instance, const u8*& cursor, const u8* end, std::string& out_error) -> bool {
        auto* obj = static_cast<T*>(instance);
        M& target = obj->*member;
        u8 tag = 0u;
        if (!read_scalar_le(cursor, end, tag)) {
            out_error = "truncated binary field tag for '" + field_name + "'";
            return false;
        }
        if (tag != static_cast<u8>(FieldTypeTraits<M>::kType)) {
            out_error = "binary field type mismatch for '" + field_name + "'";
            return false;
        }
        if constexpr (std::is_same_v<M, bool>) {
            u8 b = 0u;
            if (!read_scalar_le(cursor, end, b)) {
                out_error = "truncated bool field '" + field_name + "'";
                return false;
            }
            if (b > 1u) {
                out_error = "invalid bool byte for field '" + field_name + "'";
                return false;
            }
            target = (b != 0u);
            return true;
        } else if constexpr (std::is_same_v<M, std::string>) {
            u32 len = 0u;
            if (!read_scalar_le(cursor, end, len)) {
                out_error = "truncated string length for field '" + field_name + "'";
                return false;
            }
            if (static_cast<usize>(end - cursor) < static_cast<usize>(len)) {
                out_error = "truncated string payload for field '" + field_name + "'";
                return false;
            }
            target.assign(reinterpret_cast<const char*>(cursor), static_cast<usize>(len));
            cursor += len;
            return true;
        } else {
            if (!read_scalar_le(cursor, end, target)) {
                out_error = "truncated scalar field '" + field_name + "'";
                return false;
            }
            return true;
        }
    };

    return fops;
}

}  // namespace detail

template <typename T>
class TypeBuilder {
public:
    explicit TypeBuilder(detail::RegisteredType& entry) noexcept : entry_(&entry) {}

    template <typename M>
    TypeBuilder& field(std::string name, M T::* member) {
        FieldInfo info;
        info.name = name;
        info.type = detail::FieldTypeTraits<M>::kType;
        info.offset = 0u;
        info.has_range = false;
        entry_->info.fields.push_back(std::move(info));
        entry_->ops.push_back(detail::make_field_ops<T, M>(member, std::move(name), false, 0.0, 0.0));
        return *this;
    }

    template <typename M>
    TypeBuilder& field(std::string name, M T::* member, f64 min_val, f64 max_val) {
        if (min_val > max_val) {
            std::swap(min_val, max_val);
        }
        FieldInfo info;
        info.name = name;
        info.type = detail::FieldTypeTraits<M>::kType;
        info.offset = 0u;
        info.min_val = min_val;
        info.max_val = max_val;
        info.has_range = true;
        entry_->info.fields.push_back(std::move(info));
        entry_->ops.push_back(detail::make_field_ops<T, M>(member, std::move(name), true, min_val, max_val));
        return *this;
    }

private:
    detail::RegisteredType* entry_ = nullptr;
};

class TypeRegistry {
public:
    template <typename T>
    TypeBuilder<T> register_type(std::string name) {
        for (auto& existing : entries_) {
            if (existing->info.name == name) {
                existing->info.size_bytes = sizeof(T);
                existing->info.fields.clear();
                existing->ops.clear();
                return TypeBuilder<T>(*existing);
            }
        }
        auto entry = std::make_unique<detail::RegisteredType>();
        entry->info.name = std::move(name);
        entry->info.size_bytes = sizeof(T);
        detail::RegisteredType* ptr = entry.get();
        entries_.push_back(std::move(entry));
        return TypeBuilder<T>(*ptr);
    }

    const TypeInfo* find(std::string_view name) const noexcept {
        const detail::RegisteredType* entry = find_entry(name);
        return entry != nullptr ? &entry->info : nullptr;
    }

    json::Value serialize_json(std::string_view type_name, const void* instance) const {
        json::Value obj = json::Value::make_object();
        const detail::RegisteredType* entry = find_entry(type_name);
        if (entry == nullptr || instance == nullptr) {
            return obj;
        }
        for (usize i = 0; i < entry->info.fields.size(); ++i) {
            entry->ops[i].to_json(instance, obj, entry->info.fields[i].name);
        }
        return obj;
    }

    bool deserialize_json(std::string_view type_name,
                          void* instance,
                          const json::Value& obj,
                          std::string& out_error,
                          bool clamp_ranges = true) const {
        out_error.clear();
        const detail::RegisteredType* entry = find_entry(type_name);
        if (entry == nullptr) {
            out_error = "unknown reflected type: " + std::string(type_name);
            return false;
        }
        if (instance == nullptr) {
            out_error = "null instance pointer";
            return false;
        }
        if (!obj.is_object()) {
            out_error = "expected JSON object";
            return false;
        }
        for (usize i = 0; i < entry->info.fields.size(); ++i) {
            const json::Value* val = obj.find(entry->info.fields[i].name);
            if (val == nullptr) {
                continue;
            }
            if (!entry->ops[i].from_json(instance, *val, clamp_ranges, out_error)) {
                return false;
            }
        }
        return true;
    }

    bool serialize_binary(std::string_view type_name, const void* instance, std::vector<u8>& out_bytes) const {
        const detail::RegisteredType* entry = find_entry(type_name);
        if (entry == nullptr || instance == nullptr) {
            return false;
        }
        const u16 field_count = static_cast<u16>(entry->info.fields.size());
        const u64 type_hash = fnv1a_64(entry->info.name.data(), entry->info.name.size());
        detail::append_scalar_le(out_bytes, detail::kBinaryMagic);
        detail::append_scalar_le(out_bytes, detail::kBinaryVersion);
        detail::append_scalar_le(out_bytes, field_count);
        detail::append_scalar_le(out_bytes, type_hash);
        for (usize i = 0; i < entry->ops.size(); ++i) {
            entry->ops[i].to_bytes(instance, out_bytes);
        }
        return true;
    }

    bool deserialize_binary(std::string_view type_name,
                            void* instance,
                            const u8* data,
                            usize size,
                            std::string& out_error) const {
        out_error.clear();
        const detail::RegisteredType* entry = find_entry(type_name);
        if (entry == nullptr) {
            out_error = "unknown reflected type: " + std::string(type_name);
            return false;
        }
        if (instance == nullptr) {
            out_error = "null instance pointer";
            return false;
        }
        if (data == nullptr || size < detail::kBinaryHeaderSize) {
            out_error = "truncated binary header";
            return false;
        }
        const u8* cursor = data;
        const u8* const end = data + size;

        u32 magic = 0u;
        u16 version = 0u;
        u16 field_count = 0u;
        u64 type_hash = 0u;
        if (!detail::read_scalar_le(cursor, end, magic) ||
            !detail::read_scalar_le(cursor, end, version) ||
            !detail::read_scalar_le(cursor, end, field_count) ||
            !detail::read_scalar_le(cursor, end, type_hash)) {
            out_error = "truncated binary header";
            return false;
        }
        if (magic != detail::kBinaryMagic) {
            out_error = "invalid binary magic";
            return false;
        }
        if (version != detail::kBinaryVersion) {
            out_error = "unsupported binary version";
            return false;
        }
        const u64 expected_hash = fnv1a_64(entry->info.name.data(), entry->info.name.size());
        if (type_hash != expected_hash) {
            out_error = "binary type hash mismatch";
            return false;
        }
        if (static_cast<usize>(field_count) != entry->info.fields.size()) {
            out_error = "binary field count mismatch";
            return false;
        }
        for (usize i = 0; i < entry->ops.size(); ++i) {
            if (!entry->ops[i].from_bytes(instance, cursor, end, out_error)) {
                return false;
            }
        }
        return true;
    }

    std::string schema_json(std::string_view type_name) const {
        const TypeInfo* info = find(type_name);
        if (info == nullptr) {
            return "{}";
        }
        json::Value root = json::Value::make_object();
        root.set("type", json::Value::make_string(info->name));
        root.set("size_bytes", json::Value::make_number(static_cast<f64>(info->size_bytes)));
        json::Value fields = json::Value::make_array();
        for (const FieldInfo& f : info->fields) {
            json::Value item = json::Value::make_object();
            item.set("name", json::Value::make_string(f.name));
            item.set("type", json::Value::make_string(field_type_name(f.type)));
            if (f.has_range) {
                item.set("min", json::Value::make_number(f.min_val));
                item.set("max", json::Value::make_number(f.max_val));
            }
            fields.push_back(std::move(item));
        }
        root.set("fields", std::move(fields));
        return json::dump(root, -1);
    }

private:
    const detail::RegisteredType* find_entry(std::string_view name) const noexcept {
        for (const auto& entry : entries_) {
            if (entry->info.name == name) {
                return entry.get();
            }
        }
        return nullptr;
    }

    std::vector<std::unique_ptr<detail::RegisteredType>> entries_;
};

}  // namespace geai::reflect
