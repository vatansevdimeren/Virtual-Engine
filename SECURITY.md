# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `10.0.x` | Yes |
| `< 10.0.0` | No |

## Security Architecture & Trust Boundaries

GameEngineForAI is designed as a **zero-dependency, local-first C++20 game engine**:

1. **API Key & Network Isolation (`geai_ai` / WinHTTP):**
   - API keys are never hardcoded or logged; error strings automatically redact secrets to `[key]`.
   - Non-loopback requests carrying API keys require **HTTPS (TLS 1.2/1.3)** with certificate validation enabled.
   - HTTP redirects are strictly disabled (`WINHTTP_OPTION_REDIRECT_POLICY_NEVER`) so credentials can never be forwarded to another host.
   - `geai.config.json` is listed in `.gitignore` and never combines a file-provided `base_url` with an environment API key.
2. **Gameplay DLL Trust Boundary (`geai_module`):**
   - Loading a compiled `.dll` via `geai_agent module-run` executes native machine code by design. Only load gameplay DLLs compiled from trusted source code.
   - Atomic hot-reload validates ABI version (`GEAI_MODULE_API_VERSION == 5`, `struct_size`, `abi_minor`), manifest contracts, and `on_hot_reload` status before swapping live handles.
3. **Path & Input Hardening (`conflict_checker`, `geai_agent`, `dx11_renderer`, `pak_archive`, `gltf`):**
   - Manifest `owned_files` paths reject absolute paths, drive letters, UNC paths, and `..` directory traversal escapes.
   - Host asset callbacks enforce `asset_root` sandboxing, and `.gpak` / `.glb` / `.wav` / replay (`GEAIINP1`) / `.obj` / PNG parsers enforce strict decompression, size, and integer-overflow bounds before allocation.
   - `geai_agent scaffold` restricts system names to safe identifier characters (`[a-zA-Z0-9_-]`) to prevent path traversal.

## Reporting a Vulnerability

If you discover a security vulnerability (memory corruption, path traversal, credential leak, or crash on untrusted input):

1. **Do not** open a public issue with exploit details.
2. Report it privately via GitHub Security Advisories (*Security -> Advisories -> Report a vulnerability*) once the repository is public, or contact the maintainer directly.
3. Include reproduction steps, preset (`debug`/`release`/`release-avx2`), and expected vs. actual behavior.
