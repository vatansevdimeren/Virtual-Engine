#include "agent/agent_common.hpp"

#include "geai/asset_cook.hpp"
#include "geai/gltf.hpp"
#include "geai/image.hpp"
#include "geai/materials_assets.hpp"
#include "geai/picture.hpp"

#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>

namespace geai::agent {

// ============================================================================
// Command: asset-cook (Auto Background Removal, Crop & Resize Pipeline)
// ============================================================================

int cmd_asset_cook(int argc, char** argv) {
    if (argc < 4) {
        print_json_error("Usage: geai_agent asset-cook <in.png> <out.png> [--tolerance N] [--no-remove-bg] [--no-crop] [--width W] [--height H] [--pixel-art]");
        return 1;
    }
    const std::string in_path = argv[2];
    const std::string out_path = argv[3];
    geai::cook::CookOptions opts{};

    for (int i = 4; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--tolerance" && i + 1 < argc) {
            u32 tol = 28u;
            if (!parse_u32_arg(argv[++i], tol) || tol > 255u) {
                print_json_error("Invalid --tolerance (0..255)");
                return 1;
            }
            opts.bg_tolerance = static_cast<u8>(tol);
        } else if (arg == "--width" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], opts.target_w) || opts.target_w > 4096u) {
                print_json_error("Invalid --width (0..4096)");
                return 1;
            }
        } else if (arg == "--height" && i + 1 < argc) {
            if (!parse_u32_arg(argv[++i], opts.target_h) || opts.target_h > 4096u) {
                print_json_error("Invalid --height (0..4096)");
                return 1;
            }
        } else if (arg == "--no-remove-bg") {
            opts.remove_bg = false;
        } else if (arg == "--no-crop") {
            opts.auto_crop = false;
        } else if (arg == "--pixel-art") {
            opts.pixel_art = true;
        } else {
            print_json_error("Unknown argument: " + std::string(arg));
            return 1;
        }
    }

    geai::platform::Picture src{};
    if (!geai::platform::load_picture(in_path, src)) {
        print_json_error("Failed to load input image: " + in_path);
        return 1;
    }

    geai::platform::Picture dst{};
    const geai::cook::CookReport rep = geai::cook::cook_picture(src, opts, dst);
    if (dst.width == 0u || dst.height == 0u) {
        print_json_error("Cooked image is empty");
        return 1;
    }

    const fs::path dst_path(out_path);
    std::error_code ec;
    if (dst_path.has_parent_path()) {
        fs::create_directories(dst_path.parent_path(), ec);
    }

    if (dst.rgba.size() < static_cast<usize>(dst.width) * static_cast<usize>(dst.height) * 4u ||
        !geai::observer::write_png_rgba(out_path.c_str(), dst.rgba.data(), dst.width, dst.height)) {
        print_json_error("Failed to write cooked PNG: " + out_path);
        return 1;
    }

    std::cout << "{\"ok\":true,\"command\":\"asset-cook\""
              << ",\"src_w\":" << rep.src_w << ",\"src_h\":" << rep.src_h
              << ",\"out_w\":" << rep.out_w << ",\"out_h\":" << rep.out_h
              << ",\"bg_pixels_removed\":" << rep.bg_pixels_removed
              << ",\"out\":\"" << json_escape(normalize_slashes(out_path)) << "\"}\n";
    return 0;
}

// ============================================================================
// Command: asset-verify (Central Asset Manifest & Integrity Gate)
// ============================================================================

int cmd_asset_verify(int argc, char** argv) {
    std::string manifest_path;
    std::string repo_root = ".";
    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--repo-root" && i + 1 < argc) {
            repo_root = argv[++i];
        } else if (arg.starts_with("--")) {
            print_json_error("Unknown or incomplete argument: " + std::string(arg));
            return 1;
        } else if (manifest_path.empty()) {
            manifest_path = std::string(arg);
        } else {
            print_json_error("Unexpected argument: " + std::string(arg));
            return 1;
        }
    }
    if (manifest_path.empty()) {
        print_json_error("Usage: geai_agent asset-verify <assets.manifest.json> [--repo-root <dir>]");
        return 1;
    }
    std::string text, io_err;
    if (!read_text_file(manifest_path, text, io_err)) {
        print_json_error(io_err);
        return 1;
    }
    geai::assets::AssetVerifyReport rep{};
    const bool ok = geai::assets::verify_asset_manifest_json(text, fs::path(repo_root), rep);
    std::cout << "{\"ok\":" << (ok ? "true" : "false")
              << ",\"command\":\"asset-verify\""
              << ",\"assets_checked\":" << rep.assets_checked
              << ",\"errors\":[";
    for (usize i = 0u; i < rep.errors.size(); ++i) {
        if (i > 0u) std::cout << ',';
        std::cout << '"' << json_escape(rep.errors[i]) << '"';
    }
    std::cout << "]}\n";
    return ok ? 0 : 1;
}

// ============================================================================
// Command: asset-cook-3d (Inspect .glb, Extract Images, Write model.asset.json)
// ============================================================================

int cmd_asset_cook_3d(int argc, char** argv) {
    if (argc < 5) {
        print_json_error("Usage: geai_agent asset-cook-3d <in.glb> --out <dir>");
        return 1;
    }
    const std::filesystem::path in_path = argv[2];
    std::filesystem::path out_dir;
    for (int i = 3; i < argc; ++i) {
        const std::string_view a = argv[i];
        if (a == "--out" && i + 1 < argc) {
            out_dir = argv[++i];
        } else {
            print_json_error("Unknown or incomplete flag for asset-cook-3d: " + std::string(a));
            return 1;
        }
    }
    std::error_code exists_ec;
    if (out_dir.empty() || !std::filesystem::exists(in_path, exists_ec) || exists_ec) {
        print_json_error("Missing --out <dir> or input .glb does not exist.");
        return 1;
    }
    geai::gltf::GltfScene scene{};
    std::string err;
    if (!geai::gltf::load_glb_scene_file(in_path.string(), scene, err)) {
        print_json_error("Failed to parse .glb: " + err);
        return 1;
    }
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) {
        print_json_error("Failed to create output dir: " + ec.message());
        return 1;
    }
    u32 extracted_images = 0u;
    for (usize i = 0u; i < scene.images.size(); ++i) {
        const auto& img = scene.images[i];
        if (img.bytes.empty()) continue;
        const std::string ext = (img.mime_type.find("jpeg") != std::string::npos || img.mime_type.find("jpg") != std::string::npos) ? ".jpg" : ".png";
        const std::filesystem::path img_out = out_dir / ("tex_" + std::to_string(i) + ext);
        std::ofstream f(img_out, std::ios::binary | std::ios::trunc);
        if (!f) {
            print_json_error("Failed to open extracted image for writing: " + img_out.string());
            return 1;
        }
        f.write(reinterpret_cast<const char*>(img.bytes.data()), static_cast<std::streamsize>(img.bytes.size()));
        f.flush();
        if (!f.good()) {
            print_json_error("Failed to write extracted image: " + img_out.string());
            return 1;
        }
        ++extracted_images;
    }
    auto safe_f32 = [](f32 v) noexcept -> f32 { return std::isfinite(v) ? v : 0.0f; };
    const std::filesystem::path manifest_path = out_dir / "model.asset.json";
    {
        std::ofstream mf(manifest_path, std::ios::binary | std::ios::trunc);
        mf << "{\n"
           << "  \"source\": \"" << json_escape(in_path.filename().string()) << "\",\n"
           << "  \"vertices\": " << scene.verts.size() << ",\n"
           << "  \"triangles\": " << (scene.indices.size() / 3u) << ",\n"
           << "  \"materials\": " << scene.materials.size() << ",\n"
           << "  \"embedded_images\": " << extracted_images << ",\n"
           << "  \"skins\": " << scene.skins.size() << ",\n"
           << "  \"animations\": " << scene.animations.size() << ",\n"
           << "  \"bounds_min\": [" << safe_f32(scene.bounds_min.x) << ", "
           << safe_f32(scene.bounds_min.y) << ", " << safe_f32(scene.bounds_min.z) << "],\n"
           << "  \"bounds_max\": [" << safe_f32(scene.bounds_max.x) << ", "
           << safe_f32(scene.bounds_max.y) << ", " << safe_f32(scene.bounds_max.z) << "]\n"
           << "}\n";
        mf.flush();
        if (!mf.good()) {
            print_json_error("Failed to write model.asset.json: " + manifest_path.string());
            return 1;
        }
    }
    std::cout << "{\"ok\":true,\"command\":\"asset-cook-3d\""
              << ",\"vertices\":" << scene.verts.size()
              << ",\"triangles\":" << (scene.indices.size() / 3u)
              << ",\"materials\":" << scene.materials.size()
              << ",\"images\":" << extracted_images
              << ",\"skins\":" << scene.skins.size()
              << ",\"animations\":" << scene.animations.size()
              << ",\"manifest\":\"" << json_escape(manifest_path.generic_string()) << "\"}\n";
    return 0;
}

}  // namespace geai::agent
