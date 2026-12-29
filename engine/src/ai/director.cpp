#include "geai/director.hpp"

#include <algorithm>
#include <exception>
#include <map>
#include <tuple>
#include <utility>

namespace geai::ai {

namespace {

using game::Diagnostic;
using game::Diagnostics;
using game::Severity;

constexpr const char* kInterviewSystem = R"PROMPT(You are the game director inside a small 2D game engine. A person tells you what game they want. You find out what is needed, then write a design. You do not build the game yet.

What the engine can do: 2D side view (platformer, runner, flapping) or top view (maze, collector, shooter, paddle and ball, car race, space ship, crate puzzle, snake). Small animated pixel pictures and simple shapes, backgrounds with moving layers, particles, screen shake; sound effects and simple music made by the engine. Double jump, wall jump, dash, ladders, water, wind, ice, conveyor belts, springs. Enemies that patrol, chase (also around walls), flee, follow paths, shoot, hop. Moving platforms and traps, pushing crates, keys and doors, coins, score, high score, health, lives, time limits, checkpoints, several levels, waves of enemies, bosses with health. Keyboard, gamepad, and mouse (aim, click on things, place things where one clicks, or steer the player). One person, or two at the same keyboard.
What it cannot do: 3D, image, sound or video files, typing text, playing over the internet, more than two people.

Answer with ONE JSON object and nothing else, in one of these two forms:

{"questions": [{"text": "...", "options": ["...", "..."]}]}
  2 to 5 short, concrete questions about what is still open and matters most: genre and view, what the player does, how the controls should feel, how to win and lose, difficulty, look, number of levels. Give 2 to 4 options for each question. Do not ask about things that were already said, and nothing technical.

{"spec": {
  "title": "...",
  "genre": "...",
  "view": "side" or "top",
  "summary": "two or three sentences",
  "controls": "how the player moves and how it feels",
  "mechanics": ["..."],
  "enemies": ["name: how it behaves"],
  "win": "...",
  "lose": "...",
  "difficulty": "easy" or "normal" or "hard",
  "visual_style": "colors and shapes",
  "levels": [{"name": "...", "description": "..."}]
}}
  Every member is required. enemies may be []. Only plan what the engine can do; replace anything else with the closest possible thing and say so in the summary. 1 to 5 levels unless the person wants more.

If the person leaves something to you, decide it yourself. Write all texts in the language of the person (defaulting to English if unspecified).)PROMPT";

std::string preferred_language() {
    const std::string raw = read_environment("GEAI_LANG");
    std::string clean;
    clean.reserve(std::min<usize>(raw.size(), 32u));
    for (const char c : raw) {
        const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                        (c >= '0' && c <= '9') || c == '-' || c == ' ';
        if (ok) {
            clean.push_back(c);
            if (clean.size() >= 32u) {
                break;
            }
        }
    }
    const usize first = clean.find_first_not_of(' ');
    if (first == std::string::npos) {
        return {};
    }
    const usize last = clean.find_last_not_of(' ');
    return clean.substr(first, last - first + 1u);
}

std::string interview_system() {
    std::string text(kInterviewSystem);
    const std::string lang = preferred_language();
    if (!lang.empty()) {
        text += "\nPreferred user language: " + lang +
                ". Write all user-facing questions, design text, and in-game text in this language.";
    }
    return text;
}

constexpr const char* kChangeFormat =
    "Answer with ONE JSON object and nothing else:\n"
    "{\"note\": \"one short sentence for the person, in their language: what you changed\", \"patch\": [...]}\n"
    "patch is an RFC 6902 JSON patch on the current blueprint: op is add, replace, remove or test; paths are JSON "
    "pointers; list indices start at 0 and shift after each add or remove; \"/rules/-\" appends. If the engine cannot "
    "do what is asked, or if it was no request for a change, send an empty patch and say so in the note.\n";

std::string builder_system() {
    static const std::string base =
        std::string(R"PROMPT(You are the game builder inside a small 2D game engine. You write games as data in the engine's own format, which is described below. The engine validates your data, plays it with an automatic player, and tells you about problems.

How to build a good game:
- Follow the design exactly. Everything it promises must exist in the data: every mechanic needs prefabs and rules.
- Make every level possible to finish. Check jumps against the formulas in the reference. Leave space around the player's start.
- Give every level a purpose and raise the difficulty slowly. Use the width of the level; avoid long empty stretches.
- Tell the player what to do: a message at the start of each level and a HUD for score, lives, health.
- Choose a small set of colors that contrast with the background. Dangers, rewards and scenery must look different.
- Make it look and sound good: small sprites for the player, enemies and rewards, a background with one to three layers, music that fits, and effects (popup, particles, shake) for what matters. The usual sounds come by themselves. Do not overdo it: the game itself comes first.
- Give every rule an id.
- Write texts for the player in the language of the design (defaulting to English if unspecified).

)PROMPT") + game::blueprint_reference() + "\n# A complete example\n\n" + std::string(game::blueprint_example());
    const std::string lang = preferred_language();
    if (lang.empty()) {
        return base;
    }
    return base + "\n\nPreferred user language: " + lang +
           ". Write all user-facing questions, design text, and in-game text in this language.";
}

constexpr const char* kFixFormat =
    "Answer with ONE JSON object and nothing else, in one of these forms:\n"
    "{\"patch\": [{\"op\": \"replace\", \"path\": \"/prefabs/hero/controller/speed\", \"value\": 9}, ...]}\n"
    "  An RFC 6902 patch on the current blueprint: op is add, replace, remove or test. Paths are JSON pointers; list "
    "indices start at 0 and shift after each add or remove; \"/rules/-\" appends. Prefer this for small corrections.\n"
    "or the complete corrected blueprint, starting with {\"format\": \"geai.blueprint/1\", ...}.\n";

bool contains(const std::vector<std::string_view>& list, std::string_view item) {
    return std::find(list.begin(), list.end(), item) != list.end();
}

// Small slips of models that leave no doubt about what is meant: comments, a comma after the last
// element, and line breaks or tabs inside strings.
std::string without_slips(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    bool in_string = false;
    for (usize i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (in_string) {
            if (c == '\\' && i + 1u < text.size()) {
                out.push_back(c);
                out.push_back(text[++i]);
            } else if (c == '\n' || c == '\r' || c == '\t') {
                out += c == '\n' ? "\\n" : (c == '\r' ? "\\r" : "\\t");
            } else {
                in_string = c != '"';
                out.push_back(c);
            }
            continue;
        }
        if (c == '/' && i + 1u < text.size() && (text[i + 1u] == '/' || text[i + 1u] == '*')) {
            const bool line = text[i + 1u] == '/';
            const usize end = text.find(line ? std::string_view("\n") : std::string_view("*/"), i + 2u);
            if (end == std::string_view::npos) {
                break;
            }
            i = line ? end : end + 1u;
            continue;
        }
        if (c == '}' || c == ']') {
            const usize last = out.find_last_not_of(" \t\r\n");
            if (last != std::string::npos && out[last] == ',') {
                out.resize(last);
            }
        }
        in_string = c == '"';
        out.push_back(c);
    }
    return out;
}

// The text without the thoughts before it.
std::string_view without_thoughts(std::string_view text) {
    for (const std::string_view end : {std::string_view("</think>"), std::string_view("</thinking>")}) {
        const usize at = text.rfind(end);
        if (at != std::string_view::npos && !json::extract_object(text.substr(at + end.size())).empty()) {
            text.remove_prefix(at + end.size());
        }
    }
    return text;
}

// Parses the JSON object in a model's answer. Around it there may be thoughts, prose and small
// examples: the longest object is the answer.
bool read_object(const std::string& answer, json::Value& out, std::string& error) {
    const std::string_view text = without_thoughts(answer);
    std::string_view object;
    for (std::string_view rest = text; !rest.empty();) {
        const std::string_view found = json::extract_object(rest);
        if (found.empty()) {
            break;
        }
        object = found.size() > object.size() ? found : object;
        rest.remove_prefix(static_cast<usize>(found.data() - rest.data()) + found.size());
    }
    if (object.empty()) {
        error = "the answer contains no JSON object";
        return false;
    }
    json::ParseError e;
    json::ParseError ignored;
    if (!json::parse(object, out, e) && !json::parse(without_slips(object), out, ignored)) {
        const usize from = e.offset > 60u ? e.offset - 60u : 0u;
        error = "the JSON is invalid at line " + std::to_string(e.line) + ", column " + std::to_string(e.column) + ": " +
                e.message + ". Near: " + std::string(object.substr(from, 90u));
        return false;
    }
    return true;
}

bool parse_lenient(std::string_view text, json::Value& out, json::ParseError& e) {
    json::ParseError ignored;
    return json::parse(text, out, e) || json::parse(without_slips(text), out, ignored);
}

bool is_operation(const json::Value& v) {
    return v.find("levels") == nullptr && !v.string_at("op").empty() && !v.string_at("path").empty();
}

// Also one with a slip in a name, so that the patch is refused with a reason. Conditions have an "op" too.
bool is_like_operation(const json::Value& v) {
    const std::string_view op = v.string_at("op");
    return op == "add" || op == "replace" || op == "remove" || op == "test" || op == "move" || op == "copy" ||
           v.string_at("path").substr(0, 1u) == "/";
}

// From the bracket at the start to the one that closes it, or everything if none does.
std::string_view bracketed(std::string_view text) {
    u32 depth = 0u;
    bool in_string = false;
    for (usize i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (in_string) {
            i += c == '\\' ? 1u : 0u;
            in_string = c != '"';
        } else if (c == '"') {
            in_string = true;
        } else if (c == '{' || c == '[') {
            ++depth;
        } else if ((c == '}' || c == ']') && --depth == 0u) {
            return text.substr(0, i + 1u);
        }
    }
    return text;
}

// The operations in an answer that has them without {"patch": ...}: a list with prose around it, or one
// operation per line. What cannot be told apart from an example or a draft is refused: indices shift, so
// an operation must neither run twice nor get lost.
bool collect_operations(std::string_view text, json::Value& out, std::string& error) {
    json::Value found;  // The list
    json::Value loose = json::Value::make_array();
    std::vector<bool> alone;  // For each loose one: no prose in its line
    json::Value patch;        // The longest {"patch": [...]}
    usize patch_size = 0u;
    std::string broken;
    bool several = false;
    usize last_end = 0u;
    bool last_alone = false;
    for (usize i = 0; i < text.size(); ++i) {
        const usize next = text.find_first_not_of(" \t\r\n", i + 1u);
        const char after = next == std::string_view::npos ? '\0' : text[next];
        const bool is_list = text[i] == '[' && after == '{';
        if (!is_list && !(text[i] == '{' && (after == '"' || after == '}'))) {
            continue;
        }
        const std::string_view part = bracketed(text.substr(i));
        json::Value v;
        json::ParseError e;
        if (!parse_lenient(part, v, e)) {
            if (part.find("\"op\"") != std::string_view::npos && part.find("\"patch\"") == std::string_view::npos && broken.empty()) {
                broken = "one of the operations is not valid JSON: " + e.message + ". Near: " + std::string(part.substr(0, 90u));
            }
            i += is_list ? 0u : part.size() - 1u;
            continue;
        }
        if (is_list) {
            bool any = false;
            for (usize k = 0; k < v.size(); ++k) {
                any = any || is_like_operation(v[k]);
            }
            if (!any) {
                continue;
            }
            several = several || (found.is_array() && !(found == v));
            found = std::move(v);
        } else if (const json::Value* list = v.find("patch"); list != nullptr && list->is_array()) {
            if (part.size() > patch_size) {
                patch_size = part.size();
                patch = std::move(v);
            }
        } else if (is_like_operation(v)) {
            const usize line = text.substr(0, i).rfind('\n');
            const usize from = std::max(line == std::string_view::npos ? 0u : line + 1u, last_alone ? last_end : 0u);
            const usize behind = text.find_first_not_of(" \t\r,;`", i + part.size());
            last_alone = text.substr(from, i - from).find_first_not_of(" \t\r,;`-*0123456789.)") == std::string_view::npos &&
                         (behind == std::string_view::npos || text[behind] == '\n' || text[behind] == '{' || text[behind] == '/');
            last_end = i + part.size();
            alone.push_back(last_alone);
            loose.push_back(std::move(v));
        }
        i += part.size() - 1u;
    }
    if (patch_size > 0u) {
        out = std::move(patch);
        return true;
    }
    if (!broken.empty()) {
        error = broken;
        return false;
    }
    bool clear = !several;
    for (usize i = 0; i < loose.size(); ++i) {
        if (!found.is_array()) {
            clear = clear && (alone[i] || loose.size() == 1u);
            continue;
        }
        bool listed = !alone[i];  // Within a sentence it only talks about the list
        for (usize k = 0; k < found.size(); ++k) {
            listed = listed || found[k] == loose[i];
        }
        clear = clear && listed;
    }
    if (!clear) {
        error = "it is not clear which of the operations in it count. Send all of them once, in one {\"patch\": [...]}";
        return false;
    }
    out = json::Value::make_object();
    out.set("patch", found.is_array() ? std::move(found) : std::move(loose));
    return true;
}

// Brings the forms in which models send changes into the one that was asked for: {"patch": [...]}.
bool read_answer(const std::string& answer, json::Value& out, std::string& error) {
    // A list of operations without anything around it.
    const usize first = answer.find_first_not_of(" \t\r\n");
    usize start = first;
    if (first != std::string::npos && answer.compare(first, 3u, "```") == 0) {
        start = answer.find_first_not_of(" \t\r\n", std::min(answer.find('\n', first), answer.size()));
    }
    const usize end = answer.rfind(']');
    if (start != std::string::npos && answer[start] == '[' && end != std::string::npos && end > start) {
        json::Value list;
        json::ParseError e;
        const std::string_view text = std::string_view(answer).substr(start, end - start + 1u);
        if ((json::parse(text, list, e) || json::parse(without_slips(text), list, e)) && list.size() > 0u &&
            !list[0].string_at("op").empty()) {
            out = json::Value::make_object();
            out.set("patch", std::move(list));
            return true;
        }
    }
    if (!read_object(answer, out, error)) {
        return false;
    }
    return !is_operation(out) || collect_operations(without_thoughts(answer), out, error);
}

// ----------------------------------------------------------------------------
// The blueprint in a prompt. Imported pictures can be many times larger than the rest of the game and
// are of no use to a model: a marker stands for them, and is replaced again in its answer.
// ----------------------------------------------------------------------------

constexpr usize kMaxPictureInPrompt = 3000u;  // Bytes
constexpr std::string_view kMarker = "<picture ";

std::string marker_of(const std::string& name, const json::Value& frames) {
    return std::string(kMarker) + name + ": " + std::to_string(frames.size()) + " frame(s), left out>";
}

std::string describe_blueprint(const json::Value& document) {
    json::Value shown = document;
    bool left_out = false;
    if (json::Value* sprites = shown.find("sprites"); sprites != nullptr && sprites->is_object()) {
        for (usize i = 0; i < sprites->size(); ++i) {
            json::Value* frames = (*sprites)[i].find("frames");
            if (frames != nullptr && frames->is_array() && json::dump(*frames).size() > kMaxPictureInPrompt) {
                *frames = json::Value::make_string(marker_of(sprites->keys()[i], *frames));
                left_out = true;
            }
        }
    }
    std::string text = "\n\nThe current blueprint:\n" + json::dump(shown);
    if (left_out) {
        text += "\nThe \"frames\" that are left out are large pictures of the person. They exist: use, rename or remove "
                "such sprites, but do not draw them again, and keep the text \"<picture ...>\" exactly as it is.";
    }
    return text;
}

void put_pictures_back(json::Value& document, const json::Value& from) {
    json::Value* sprites = document.find("sprites");
    const json::Value* pictures = from.find("sprites");
    if (sprites == nullptr || !sprites->is_object() || pictures == nullptr || !pictures->is_object()) {
        return;
    }
    for (usize i = 0; i < sprites->size(); ++i) {
        json::Value* frames = (*sprites)[i].find("frames");
        if (frames == nullptr || !frames->is_string() || frames->as_string().compare(0, kMarker.size(), kMarker) != 0) {
            continue;
        }
        for (usize k = 0; k < pictures->size(); ++k) {
            const json::Value* original = (*pictures)[k].find("frames");
            if (original != nullptr && original->is_array() && frames->as_string() == marker_of(pictures->keys()[k], *original)) {
                *frames = *original;
                break;
            }
        }
    }
}

// Added to a failure if the server has read only a part of what it was sent.
constexpr const char* kPromptCut =
    " The local server appears not to have read the full prompt; the context length may be too short: for Ollama, "
    "set OLLAMA_CONTEXT_LENGTH=32768 and restart; in LM Studio, increase Context Length.";

std::string short_text(std::string_view text, usize limit) {
    if (text.size() <= limit) {
        return std::string(text);
    }
    while (limit > 0u && (static_cast<u8>(text[limit]) & 0xC0u) == 0x80u) {
        --limit;  // Not in the middle of a character
    }
    return std::string(text.substr(0, limit)) + "...";
}

}  // namespace

// ============================================================================
// GameDesignSpec
// ============================================================================

json::Value GameDesignSpec::to_json() const {
    const auto list = [](const std::vector<std::string>& items) {
        json::Value v = json::Value::make_array();
        for (const std::string& item : items) {
            v.push_back(json::Value::make_string(item));
        }
        return v;
    };
    json::Value v = json::Value::make_object();
    v.set("title", json::Value::make_string(title));
    v.set("genre", json::Value::make_string(genre));
    v.set("view", json::Value::make_string(view));
    v.set("summary", json::Value::make_string(summary));
    v.set("controls", json::Value::make_string(controls));
    v.set("mechanics", list(mechanics));
    v.set("enemies", list(enemies));
    v.set("win", json::Value::make_string(win));
    v.set("lose", json::Value::make_string(lose));
    v.set("difficulty", json::Value::make_string(difficulty));
    v.set("visual_style", json::Value::make_string(visual_style));
    json::Value all = json::Value::make_array();
    for (const LevelIdea& level : levels) {
        json::Value l = json::Value::make_object();
        l.set("name", json::Value::make_string(level.name));
        l.set("description", json::Value::make_string(level.description));
        all.push_back(std::move(l));
    }
    v.set("levels", std::move(all));
    return v;
}

std::string GameDesignSpec::to_text() const {
    const char* level_of_difficulty = difficulty == "easy" ? "easy" : (difficulty == "hard" ? "hard" : "normal");
    std::string s = title + "\n" + summary + "\n\n";
    s += "  Genre:        " + genre + "\n";
    s += std::string("  View:         ") + (view == "side" ? "side" : "top-down") + "\n";
    s += "  Controls:     " + controls + "\n";
    s += "  Win:          " + win + "\n";
    s += "  Lose:         " + lose + "\n";
    s += std::string("  Difficulty:   ") + level_of_difficulty + "\n";
    s += "  Visual style: " + visual_style + "\n";
    s += "  Mechanics:\n";
    for (const std::string& m : mechanics) {
        s += "    - " + m + "\n";
    }
    if (!enemies.empty()) {
        s += "  Enemies:\n";
        for (const std::string& e : enemies) {
            s += "    - " + e + "\n";
        }
    }
    s += "  Levels:\n";
    for (usize i = 0; i < levels.size(); ++i) {
        s += "    " + std::to_string(i + 1u) + ". " + levels[i].name + ": " + levels[i].description + "\n";
    }
    return s;
}

bool parse_spec(const json::Value& document, GameDesignSpec& out, Diagnostics& diagnostics) {
    Diagnostics d;
    const auto error = [&](std::string code, std::string path, std::string message) {
        d.add(Severity::Error, std::move(code), std::move(path), std::move(message));
    };
    const auto check_members = [&](const json::Value& v, const std::string& path, const std::vector<std::string_view>& all) {
        if (!v.is_object()) {
            error("wrong_type", path, "expected an object");
            return false;
        }
        for (const std::string& key : v.keys()) {
            if (!contains(all, key)) {
                error("unknown_member", path + "/" + key, "unknown member");
            }
        }
        for (const std::string_view key : all) {
            if (v.find(key) == nullptr) {
                error("missing_member", path + "/" + std::string(key), "this member is required");
            }
        }
        return true;
    };
    const auto text = [&](const json::Value& v, const std::string& path, std::string& target) {
        if (!v.is_string() || v.as_string().empty() || v.as_string().size() > 4000u) {
            error("wrong_type", path, "expected a text that is neither empty nor very long");
            return;
        }
        target = v.as_string();
    };

    GameDesignSpec s{};
    if (check_members(document, "", {"title", "genre", "view", "summary", "controls", "mechanics", "enemies", "win", "lose",
                                     "difficulty", "visual_style", "levels"})) {
        const std::pair<const char*, std::string*> texts[] = {
            {"title", &s.title}, {"genre", &s.genre}, {"view", &s.view}, {"summary", &s.summary},
            {"controls", &s.controls}, {"win", &s.win}, {"lose", &s.lose}, {"difficulty", &s.difficulty},
            {"visual_style", &s.visual_style}};
        for (const auto& [key, target] : texts) {
            if (const json::Value* v = document.find(key)) {
                text(*v, std::string("/") + key, *target);
            }
        }
        if (!s.view.empty() && s.view != "side" && s.view != "top") {
            error("unknown_value", "/view", "must be \"side\" or \"top\"");
        }
        if (!s.difficulty.empty() && s.difficulty != "easy" && s.difficulty != "normal" && s.difficulty != "hard") {
            error("unknown_value", "/difficulty", "must be \"easy\", \"normal\" or \"hard\"");
        }
        const std::tuple<const char*, std::vector<std::string>*, usize> lists[] = {{"mechanics", &s.mechanics, 1u},
                                                                                  {"enemies", &s.enemies, 0u}};
        for (const auto& [key, target, least] : lists) {
            const json::Value* v = document.find(key);
            const std::string path = std::string("/") + key;
            if (v == nullptr) {
                continue;
            }
            if (!v->is_array() || v->size() < least || v->size() > 30u) {
                error("wrong_type", path, "expected a list of texts");
                continue;
            }
            for (usize i = 0; i < v->size(); ++i) {
                target->emplace_back();
                text((*v)[i], path + "/" + std::to_string(i), target->back());
            }
        }
        if (const json::Value* v = document.find("levels")) {
            if (!v->is_array() || v->size() == 0u || v->size() > game::kMaxLevels) {
                error("wrong_type", "/levels", "expected a list of 1 to " + std::to_string(game::kMaxLevels) + " levels");
            } else {
                for (usize i = 0; i < v->size(); ++i) {
                    const std::string path = "/levels/" + std::to_string(i);
                    s.levels.emplace_back();
                    if (check_members((*v)[i], path, {"name", "description"})) {
                        if (const json::Value* n = (*v)[i].find("name")) {
                            text(*n, path + "/name", s.levels.back().name);
                        }
                        if (const json::Value* n = (*v)[i].find("description")) {
                            text(*n, path + "/description", s.levels.back().description);
                        }
                    }
                }
            }
        }
    }
    const bool ok = d.ok();
    diagnostics.append(d);
    if (ok) {
        out = std::move(s);
    }
    return ok;
}

// ============================================================================
// GameDirector: interview
// ============================================================================

GameDirector::GameDirector(LanguageModel& model, DirectorConfig config) : model_(model), config_(std::move(config)) {}

LlmResult GameDirector::ask(const std::string& system, const std::string& user, u32 attempt, const CancelToken& cancel,
                            const ProgressCallback& progress) {
    DirectorProgress p{DirectorProgress::Stage::Thinking, attempt, 0u};
    if (progress) {
        progress(p);
    }
    return model_.complete(LlmRequest{system, user, true}, cancel, [&](const LlmProgress& llm) {
        p.stage = llm.waiting_to_retry ? DirectorProgress::Stage::Waiting : DirectorProgress::Stage::Thinking;
        p.unreachable = llm.unreachable;
        p.characters = llm.characters;
        if (progress) {
            progress(p);
        }
    });
}

InterviewStep GameDirector::begin_interview(std::string wish, const CancelToken& cancel, const ProgressCallback& progress) {
    transcript_ = "The person's wish:\n" + short_text(wish, kMaxWish) + "\n";
    question_rounds_ = 0u;
    return interview_step(false, cancel, progress);
}

InterviewStep GameDirector::answer(std::string answers, const CancelToken& cancel, const ProgressCallback& progress) {
    transcript_ += "\nThe person's answers:\n" + short_text(answers, 8000u) + "\n";
    return interview_step(question_rounds_ >= config_.max_question_rounds, cancel, progress);
}

InterviewStep GameDirector::revise_spec(std::string feedback, const CancelToken& cancel, const ProgressCallback& progress) {
    transcript_ += "\nThe person wants changes to this spec:\n" + short_text(feedback, 8000u) + "\n";
    return interview_step(true, cancel, progress);
}

InterviewStep GameDirector::retry(const CancelToken& cancel, const ProgressCallback& progress) {
    return interview_step(must_decide_, cancel, progress);
}

InterviewStep GameDirector::interview_step(bool must_decide, const CancelToken& cancel, const ProgressCallback& progress) {
    must_decide_ = must_decide;
    InterviewStep step{};
    const bool first = question_rounds_ == 0u && !must_decide;
    std::string instruction;
    if (must_decide) {
        instruction = "\nDo not ask anything else. Answer with the spec now and decide everything that is still open yourself.";
    } else if (first) {
        instruction = "\nAnswer with your first questions.";
    } else {
        instruction = "\nAnswer with the spec if everything important is clear, otherwise with the questions that are left.";
    }

    std::string correction;
    constexpr u32 kTries = 4u;
    for (u32 n = 0; n < kTries; ++n) {
        const LlmResult answer = ask(interview_system(), transcript_ + instruction + correction, n + 1u, cancel, progress);
        if (answer.status == LlmResult::Status::BadResponse) {  // Empty, for example
            correction = "\n\nYour previous answer could not be used: " + answer.error;
            step.error = answer.error;
            continue;
        }
        if (!answer.ok()) {
            step.status = answer.status;
            step.error = answer.error;
            return step;
        }
        const auto retry = [&](const std::string& problem) {
            correction = "\n\nYour previous answer could not be used: " + problem + "\nIt was:\n" + short_text(answer.text, 6000u);
            step.error = "model response is not in the expected format";
        };
        json::Value v;
        std::string problem;
        if (!read_object(answer.text, v, problem)) {
            retry(problem);
            continue;
        }
        if (const json::Value* spec = v.find("spec")) {
            if (first && n == 0u) {
                retry("ask the person questions first; do not decide on your own yet");
                continue;
            }
            Diagnostics d;
            if (!parse_spec(*spec, step.spec, d)) {
                retry("the spec has errors: " + d.to_json());
                continue;
            }
            transcript_ += "\nYour spec:\n" + json::dump(*spec) + "\n";
            step.has_spec = true;
            step.ok = true;
            step.error.clear();
            return step;
        }
        const json::Value* questions = v.find("questions");
        if (questions == nullptr || !questions->is_array() || questions->size() == 0u) {
            retry("expected an object with \"questions\" or \"spec\"");
            continue;
        }
        if (must_decide) {
            retry("no more questions are allowed; answer with the spec");
            continue;
        }
        step.questions.clear();
        for (const json::Value& item : questions->items()) {
            Question q{};
            q.text = item.is_string() ? item.as_string() : std::string(item.string_at("text"));
            if (const json::Value* options = item.find("options")) {
                for (const json::Value& option : options->items()) {
                    if (option.is_string() && !option.as_string().empty() && q.options.size() < 6u) {
                        q.options.push_back(option.as_string());
                    }
                }
            }
            if (!q.text.empty() && step.questions.size() < 6u) {
                step.questions.push_back(std::move(q));
            }
        }
        if (step.questions.empty()) {
            retry("each question needs a \"text\"");
            continue;
        }
        ++question_rounds_;
        transcript_ += "\nYour questions:\n" + json::dump(*questions) + "\n";
        step.ok = true;
        step.error.clear();
        return step;
    }
    step.status = LlmResult::Status::BadResponse;
    step.error = "no usable response after " + std::to_string(kTries) + " attempts: " + step.error;
    return step;
}

// ============================================================================
// GameDirector: building and changing
// ============================================================================

namespace {

// How much of two versions of something is the same, from 0 to 1. Its own name does not count.
class Likeness {
public:
    // work: how many elements may still be looked for in another order; is used up.
    static f64 of(const json::Value& a, const json::Value& b, usize& work) {
        Likeness l(work);
        l.compare(a, b, true);
        return l.total_ == 0u ? 1.0 : static_cast<f64>(l.equal_) / static_cast<f64>(l.total_);
    }

private:
    explicit Likeness(usize& work) : work_(work) {}

    void compare(const json::Value& a, const json::Value& b, bool is_top) {
        if (a.is_object() && b.is_object()) {
            for (usize i = 0; i < a.size(); ++i) {
                const std::string& key = a.keys()[i];
                if (is_top && (key == "name" || key == "id")) {
                    continue;
                }
                if (const json::Value* other = b.find(key)) {
                    compare(a[i], *other, false);
                } else {
                    ++total_;
                }
            }
            for (const std::string& key : b.keys()) {
                total_ += a.find(key) == nullptr && !(is_top && (key == "name" || key == "id")) ? 1u : 0u;
            }
        } else if (a.is_array() && b.is_array()) {
            total_ += std::max(a.size(), b.size());
            const bool in_order = a.size() == 0u || a[0].is_number() || a.size() * b.size() > work_;
            work_ -= in_order ? 0u : a.size() * b.size();
            std::vector<bool> used(b.size(), false);
            for (usize i = 0; i < a.size(); ++i) {
                usize j = i;
                if (!in_order) {
                    for (j = 0; j < b.size() && (used[j] || a[i] != b[j]); ++j) {
                    }
                }
                if (j < b.size() && a[i] == b[j]) {
                    used[j] = true;
                    ++equal_;
                }
            }
        } else {
            ++total_;
            equal_ += a == b ? 1u : 0u;
        }
    }

    usize& work_;
    usize equal_ = 0u;
    usize total_ = 0u;
};

// Do two JSON pointers, each into its own version of a document, mean the same thing? Indices may
// have shifted because something was added or removed, and names may have been given anew.
class Places {
public:
    Places(const json::Value& was, const json::Value& is) : was_(was), is_(is) {}

    bool same(std::string_view old_path, std::string_view new_path) {
        const json::Value* a = &was_;
        const json::Value* b = &is_;
        while (!old_path.empty() && !new_path.empty()) {
            const std::string_view i = next(old_path);
            const std::string_view j = next(new_path);
            if (a != nullptr && b != nullptr && a->is_array() && b->is_array()) {
                const usize x = to_index(i, *a);
                const usize y = to_index(j, *b);
                if (x >= a->size() || y >= b->size()) {
                    return i == j;
                }
                auto& known = pairs_[{a, b}];
                if (known.empty()) {
                    known = pair_up(*a, *b);
                }
                if (known[x] != y) {
                    return false;
                }
                a = &(*a)[x];
                b = &(*b)[y];
            } else {
                if (i != j) {
                    return false;
                }
                a = a != nullptr ? a->find(i) : nullptr;
                b = b != nullptr ? b->find(j) : nullptr;
            }
        }
        return old_path.empty() && new_path.empty();
    }

private:
    static constexpr usize kNobody = ~static_cast<usize>(0u);

    static std::string_view next(std::string_view& path) {
        path.remove_prefix(path.empty() ? 0u : 1u);
        const std::string_view token = path.substr(0, path.find('/'));
        path.remove_prefix(token.size());
        return token;
    }

    static usize to_index(std::string_view token, const json::Value& list) noexcept {
        usize n = 0u;
        for (const char c : token) {
            if (c < '0' || c > '9' || n > list.size()) {
                return list.size();
            }
            n = n * 10u + static_cast<usize>(c - '0');
        }
        return token.empty() ? list.size() : n;
    }

    // For each element of the old list its index in the new one. The surest signs come first.
    static std::vector<usize> pair_up(const json::Value& was, const json::Value& is) {
        std::vector<usize> partner(was.size(), kNobody);
        std::vector<bool> taken(is.size(), false);
        const auto join = [&](usize x, usize y) {
            partner[x] = y;
            taken[y] = true;
        };
        const auto is_free = [&](usize x, usize y) { return y < is.size() && partner[x] == kNobody && !taken[y]; };
        // Unchanged, best of all in the same place.
        for (usize x = 0; x < was.size(); ++x) {
            if (is_free(x, x) && was[x] == is[x]) {
                join(x, x);
            }
        }
        for (usize x = 0; x < was.size(); ++x) {
            for (usize y = 0; partner[x] == kNobody && y < is.size(); ++y) {
                if (is_free(x, y) && was[x] == is[y]) {
                    join(x, y);
                }
            }
        }
        // The model is told to keep ids. Names of levels are often just numbers.
        const auto by_label = [&](const char* key) {
            const auto only = [&](const json::Value& list, std::string_view label) {
                return std::count_if(list.items().begin(), list.items().end(),
                                     [&](const json::Value& v) { return v.string_at(key) == label; }) == 1;
            };
            for (usize x = 0; x < was.size(); ++x) {
                const std::string_view label = was[x].string_at(key);
                for (usize y = 0; !label.empty() && partner[x] == kNobody && y < is.size(); ++y) {
                    if (is_free(x, y) && is[y].string_at(key) == label && only(was, label) && only(is, label)) {
                        join(x, y);
                    }
                }
            }
        };
        by_label("id");
        // Mostly the same content.
        struct Pair {
            f64 likeness;
            usize x;
            usize y;
        };
        std::vector<Pair> alike;
        usize work = 4000000u;
        const usize left = static_cast<usize>(std::count(partner.begin(), partner.end(), kNobody));
        if (left * is.size() <= 100000u) {
            for (usize x = 0; x < was.size(); ++x) {
                for (usize y = 0; y < is.size(); ++y) {
                    if (is_free(x, y) && was[x].is_object() && is[y].is_object()) {
                        if (const f64 l = Likeness::of(was[x], is[y], work); l >= 0.5) {
                            alike.push_back({l, x, y});
                        }
                    }
                }
            }
        }
        const auto distance = [](const Pair& p) { return p.x > p.y ? p.x - p.y : p.y - p.x; };
        std::stable_sort(alike.begin(), alike.end(), [&](const Pair& a, const Pair& b) {
            return a.likeness != b.likeness ? a.likeness > b.likeness : distance(a) < distance(b);
        });
        for (const Pair& p : alike) {
            if (is_free(p.x, p.y)) {
                join(p.x, p.y);
            }
        }
        by_label("name");
        for (usize x = 0; x < was.size(); ++x) {
            if (is_free(x, x)) {
                join(x, x);
            }
        }
        return partner;
    }

    const json::Value& was_;
    const json::Value& is_;
    std::map<std::pair<const json::Value*, const json::Value*>, std::vector<usize>> pairs_;
};

}  // namespace

struct GameDirector::Candidate {
    json::Value document;
    game::Blueprint blueprint;
    game::PlaytestReport report;
    Diagnostics diagnostics;          // Validation and playtest together
    Diagnostics fresh;                // Those of them that were not there before the change
    std::string note;                 // What the model says about it (changes only)
    u32 new_warnings = 0u;            // Among fresh, those worth a repair
    bool playable = false;
    bool cancelled = false;

    // Lower is better.
    std::pair<u32, u32> badness() const noexcept { return {fresh.error_count, new_warnings}; }
};

void GameDirector::evaluate(Candidate& c, const Candidate* before, u32 attempt, const CancelToken& cancel,
                            const ProgressCallback& progress) {
    if (!game::compile_blueprint(c.document, c.blueprint, c.diagnostics)) {
        c.fresh = c.diagnostics;
        return;
    }
    if (progress) {
        progress(DirectorProgress{DirectorProgress::Stage::Testing, attempt, 0u});
    }
    game::PlaytestConfig config = config_.playtest;
    config.cancelled = [&cancel] { return cancel.is_cancelled(); };
    c.report = game::run_playtest(c.blueprint, config);
    c.diagnostics.append(c.report.diagnostics);
    c.cancelled = c.report.cancelled;
    // Each known problem excuses one of the same kind in the same place, not more.
    const std::vector<Diagnostic> known = before != nullptr ? before->diagnostics.items : std::vector<Diagnostic>{};
    std::vector<bool> used(known.size(), false);
    Places places(before != nullptr ? before->document : c.document, c.document);
    for (const Diagnostic& d : c.diagnostics.items) {
        usize k = 0u;
        while (k < known.size() && (used[k] || known[k].code != d.code || !places.same(known[k].path, d.path))) {
            ++k;
        }
        if (k < known.size()) {
            used[k] = true;
            continue;
        }
        c.fresh.add(d.severity, d.code, d.path, d.message, d.hint);
        // A rule that never ran is often just a danger the automatic player avoided. Worth telling
        // the model if it has to repair something anyway, but not worth a repair of its own.
        c.new_warnings += d.severity == Severity::Warning && d.code != "rule_never_ran" ? 1u : 0u;
    }
    c.playable = c.fresh.ok() && !c.cancelled;
}

BuildResult GameDirector::repair_loop(std::string prompt, const std::string& goal, const json::Value* original,
                                      const json::Value* unfinished, const CancelToken& cancel,
                                      const ProgressCallback& progress) {
    BuildResult result{};
    const auto cancelled = [&]() {
        BuildResult r{};
        r.status = LlmResult::Status::Cancelled;
        r.error = "cancelled";
        r.attempts = result.attempts;
        return r;
    };

    // A change should not be blamed for what was already wrong.
    std::unique_ptr<Candidate> before;
    if (original != nullptr) {
        before = std::make_unique<Candidate>();
        before->document = *original;
        evaluate(*before, nullptr, 1u, cancel, progress);
        if (before->cancelled) {
            return cancelled();
        }
    }
    const std::string format =
        original == nullptr ? std::string(kFixFormat)
                            : std::string(kChangeFormat) +
                                  "The person only sees the note of your last answer: if this repairs your earlier change, describe the "
                                  "whole change compared with the game being played, not just the repair. If nothing needs to be "
                                  "repaired, send an empty patch.\n";

    json::Value current = original != nullptr ? *original : json::Value{};
    bool has_current = original != nullptr;
    bool is_playable = false;         // The current version, as far as it has been tested
    std::unique_ptr<Candidate> best;
    u32 warning_repairs = 0u;
    std::string note;                 // Of the current version
    std::string findings;             // What the engine says about the current version
    bool prompt_cut = false;

    // The goal, the current version and what is known about it.
    const auto situation = [&] {
        std::string text = goal;
        if (has_current) {
            if (original != nullptr && current != *original) {
                text += "\n\nThe blueprint below already contains your earlier answer to this wish" +
                        (note.empty() ? std::string() : " (your note: \"" + note + "\")") +
                        "; the person still plays the version before it. Do not carry out the wish a second time: only repair "
                        "what is reported, or complete what is still missing.";
            }
            text += describe_blueprint(current) + findings;
        }
        return text;
    };
    const auto describe_findings = [](const Candidate& c) {
        return std::string("\n\nThe engine ") +
               (c.playable ? "can run it, but its automatic player reports possible problems. Fix those that are real; keep everything else as it is."
                           : "found errors. Fix all of them; keep everything else as it is.") +
               " Paths are JSON pointers into the blueprint.\n" + c.fresh.to_json();
    };
    if (unfinished != nullptr && original == nullptr) {
        Candidate start;
        start.document = *unfinished;
        evaluate(start, nullptr, 1u, cancel, progress);
        if (start.cancelled) {
            return cancelled();
        }
        current = std::move(start.document);
        has_current = true;
        findings = describe_findings(start);
        prompt = situation() + "\n\n" + format;
    }
    // What there is stays available for another try.
    const auto keep_unfinished = [&] {
        if (has_current && original == nullptr) {
            result.unfinished = current;
        }
    };

    for (u32 attempt = 1u; attempt <= config_.max_attempts; ++attempt) {
        const LlmResult answer = ask(builder_system(), prompt, attempt, cancel, progress);
        result.attempts = attempt;
        prompt_cut = prompt_cut || answer.prompt_cut;
        if (answer.status == LlmResult::Status::Cancelled) {
            return cancelled();
        }
        // The problem is for the model, the other text for the person.
        const auto again = [&](const std::string& problem, std::string shown) {
            result.error = std::move(shown);
            prompt = situation() + "\n\nYour last answer could not be used: " + problem + "\n\n" +
                      (has_current ? format : std::string("Answer with the complete blueprint as ONE JSON object and nothing else."));
        };
        if (answer.status == LlmResult::Status::Truncated) {
            again(has_current ? "it was cut off because it was too long. Send only a short patch with the operations that are needed, "
                                "not the complete blueprint; do not remove anything from the game for this."
                              : "it was cut off because it was too long. Be more compact: use tile maps, \"repeat\", and fewer levels or details.",
                  "response was truncated at the length limit");
            continue;
        }
        if (answer.status == LlmResult::Status::BadResponse) {  // Empty, for example
            again(answer.error, answer.error);
            continue;
        }
        if (!answer.ok()) {
            if (best != nullptr) {
                break;  // There is something to show; do not throw it away because of the network
            }
            result.status = answer.status;
            result.error = answer.error;
            keep_unfinished();
            return result;
        }

        json::Value v;
        std::string problem;
        if (!read_answer(answer.text, v, problem)) {
            again(problem, "model response does not contain valid JSON");
            if (!has_current && answer.text.size() <= 60000u && !json::extract_object(answer.text).empty()) {
                prompt += "\n\nIt was:\n" + answer.text + "\n\nSend it again complete, with only the syntax corrected.";
            }
            continue;
        }
        auto candidate = std::make_unique<Candidate>();
        if (const json::Value* patch = v.find("patch"); patch != nullptr && v.find("levels") == nullptr) {
            if (!has_current) {
                again("there is no blueprint to patch yet; send the complete blueprint", "model did not send the complete game");
                continue;
            }
            const std::string said = short_text(v.string_at("note"), 600u);
            if (patch->is_array() && patch->size() == 0u && original != nullptr && best == nullptr && current == *original) {
                result.note = said;
                result.document = *original;
                if (game::compile_blueprint(result.document, result.blueprint, result.diagnostics)) {
                    result.ok = true;
                    result.unchanged = true;
                    result.error.clear();
                } else {
                    result.ok = false;
                    result.unchanged = false;
                    result.status = LlmResult::Status::BadResponse;
                    result.error = "baseline blueprint failed to compile";
                }
                return result;
            }
            if (patch->is_array() && patch->size() == 0u) {
                if (is_playable) {
                    break;  // The model sees nothing to repair
                }
                again("the patch is empty, but the engine still finds errors", "game still has errors");
                continue;
            }
            candidate->document = current;
            json::PatchError patch_error;
            if (!json::apply_patch(candidate->document, *patch, patch_error)) {
                again("the patch does not fit (operation " + patch_error.path + "): " + patch_error.message +
                      ". Nothing of it was applied.",
                      "model patch did not apply cleanly");
                continue;
            }
            put_pictures_back(candidate->document, current);
            note = said.empty() || (candidate->document == current && !note.empty()) ? note : said;
        } else {
            const json::Value* wrapped = v.find("format") == nullptr ? v.find("blueprint") : nullptr;
            // Anything else must not take the place of the game.
            const json::Value& whole = wrapped != nullptr ? *wrapped : v;
            if (whole.find("levels") == nullptr || whole.find("prefabs") == nullptr) {
                if (!has_current) {
                    result.diagnostics = Diagnostics{};
                    game::Blueprint ignored;
                    (void)game::compile_blueprint(whole, ignored, result.diagnostics);
                }
                again(has_current ? "this is neither {\"patch\": [...]} nor a complete blueprint; nothing was changed"
                                  : "this is not a complete blueprint: it needs at least \"format\", \"title\", \"prefabs\", \"levels\" and \"rules\"",
                      has_current ? "model response is not in the expected format" : "model did not send the complete game");
                continue;
            }
            note = wrapped != nullptr ? short_text(v.string_at("note"), 600u) : std::string();
            candidate->document = whole;
            put_pictures_back(candidate->document, current);
        }

        candidate->note = note;
        evaluate(*candidate, before.get(), attempt, cancel, progress);
        if (candidate->cancelled) {
            return cancelled();
        }
        current = candidate->document;
        has_current = true;
        const bool playable = candidate->playable;
        is_playable = playable;
        findings = describe_findings(*candidate);
        const u32 warnings = candidate->new_warnings;
        if (!playable) {
            result.diagnostics = candidate->diagnostics;
            result.error = "game still has errors";
        }
        if (playable && (best == nullptr || candidate->badness() <= best->badness())) {
            best = std::move(candidate);
        }
        if (playable && (warnings == 0u || warning_repairs >= config_.max_warning_repairs)) {
            break;
        }
        warning_repairs += playable ? 1u : 0u;
        prompt = situation() + "\n\n" + format;
    }

    if (best == nullptr) {
        result.status = LlmResult::Status::BadResponse;
        result.error = "could not produce a playable game after " + std::to_string(result.attempts) + " attempts: " + result.error +
                       (prompt_cut ? kPromptCut : "");
        keep_unfinished();
        return result;
    }
    result.ok = true;
    result.status = LlmResult::Status::Ok;
    result.error.clear();
    result.note = std::move(best->note);
    result.document = std::move(best->document);
    result.blueprint = std::move(best->blueprint);
    result.report = std::move(best->report);
    result.diagnostics = std::move(best->diagnostics);
    return result;
}

BuildResult GameDirector::build(const GameDesignSpec& spec, const CancelToken& cancel, const ProgressCallback& progress,
                                const json::Value* unfinished) {
    const std::string goal = "Build the game for this design, which the person has approved:\n" + json::dump(spec.to_json());
    return repair_loop(goal + "\n\nAnswer with the complete blueprint as ONE JSON object and nothing else. Only if something in the "
                              "design had to be built differently, answer {\"note\": \"one short sentence for the person, in their "
                              "language: what is different\", \"blueprint\": {...}} instead.",
                       goal, nullptr, unfinished, cancel, progress);
}

BuildResult GameDirector::change(const json::Value& document, const std::string& instruction, u32 level,
                                 const CancelToken& cancel, const ProgressCallback& progress, const std::string& earlier) {
    const std::string goal =
        (earlier.empty() ? std::string()
                         : "Earlier wishes of the person, oldest first. The blueprint already contains them, except those marked "
                           "as undone; they are only here so that you understand the new wish:\n" + earlier + "\n") +
        "The person is playing this game right now, in level " + std::to_string(level + 1u) +
        " (rule and message numbering: 1 = first; JSON index " + std::to_string(level) +
        "), and wants a change:\n" + short_text(instruction, 8000u) +
        "\n\nChange only what is needed for that. Keep the ids of prefabs and rules, so that the running game can continue.";
    const std::string prompt =
        goal + describe_blueprint(document) + "\n\n" + kChangeFormat;
    return repair_loop(prompt, goal, &document, nullptr, cancel, progress);
}

// ============================================================================
// LiveSession
// ============================================================================

LiveSession::LiveSession(LanguageModel* model, DirectorConfig config) : model_(model), config_(std::move(config)) {}

LiveSession::~LiveSession() {
    cancel_.cancel();
    join();
}

void LiveSession::join() noexcept {
    if (worker_.joinable()) {
        worker_.join();
    }
}

bool LiveSession::load(const json::Value& document, Diagnostics& diagnostics) {
    game::Blueprint blueprint;
    if (busy_ || !game::compile_blueprint(document, blueprint, diagnostics)) {
        return false;
    }
    game::GameRuntime fresh;
    if (!fresh.init(blueprint)) {
        diagnostics.add(Severity::Error, "out_of_memory", "", "the game does not fit into memory");
        return false;
    }
    game_ = std::move(fresh);
    document_ = document;
    history_.clear();
    wishes_.clear();
    return true;
}

DirectorProgress LiveSession::progress() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return progress_;
}

bool LiveSession::request_change(std::string instruction) {
    if (model_ == nullptr || busy_ || !game_.is_initialized() || instruction.empty()) {
        return false;
    }
    join();
    cancel_.reset();
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        progress_ = {};
        result_.reset();
    }
    std::string earlier;
    for (const Wish& w : wishes_) {
        earlier += "- " + w.text + (w.note.empty() ? "" : "  -> " + w.note) + (w.undone ? "  (undone)" : "") + "\n";
    }
    wish_ = short_text(instruction, 300u);
    worker_ = std::thread([this, instruction = std::move(instruction), document = document_, level = game_.level(),
                           earlier = std::move(earlier)] {
        auto result = std::make_unique<BuildResult>();
        try {
            GameDirector director(*model_, config_);
            *result = director.change(document, instruction, level, cancel_, [this](const DirectorProgress& p) {
                const std::lock_guard<std::mutex> lock(mutex_);
                progress_ = p;
            }, earlier);
        } catch (const std::exception& e) {  // Out of memory must not take the game down
            result->ok = false;
            result->status = LlmResult::Status::BadResponse;
            result->error = e.what();
        }
        const std::lock_guard<std::mutex> lock(mutex_);
        result_ = std::move(result);
    });
    busy_ = true;
    return true;
}

LiveSession::Update LiveSession::poll() {
    Update update{};
    if (!busy_) {
        return update;
    }
    std::unique_ptr<BuildResult> result;
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        result = std::move(result_);
    }
    if (result == nullptr) {
        return update;
    }
    join();
    busy_ = false;
    if (cancel_.is_cancelled() || result->status == LlmResult::Status::Cancelled) {
        update.kind = Update::Kind::Cancelled;
        return update;
    }
    if (!result->ok) {
        update.kind = Update::Kind::Failed;
        update.status = result->status;
        update.message = result->error;
        return update;
    }
    update.message = result->note;
    if (result->unchanged || result->document == document_) {
        update.kind = Update::Kind::Unchanged;
        return update;
    }

    const u32 level_tick = game_.level_tick();
    if (!take_over(std::move(result->document), result->blueprint)) {
        update.kind = Update::Kind::Failed;
        update.status = LlmResult::Status::BadResponse;
        update.message = "out of memory";
        return update;
    }
    remember(std::move(wish_), short_text(update.message, 300u));
    update.level_restarted = game_.level_tick() < level_tick;
    update.kind = Update::Kind::Applied;
    return update;
}

void LiveSession::remember(std::string wish, std::string note) {
    wishes_.push_back(Wish{std::move(wish), std::move(note), false});
    if (wishes_.size() > kMaxWishes) {
        wishes_.erase(wishes_.begin());
    }
}

bool LiveSession::take_over(json::Value document, const game::Blueprint& blueprint) {
    Version before{};
    before.document = document_;
    before.blueprint = game_.blueprint();
    before.capacity = game_.capacity();
    if (!game_.save_snapshot(before.snapshot) || !game_.hot_reload(blueprint)) {
        return false;
    }
    document_ = std::move(document);
    history_.push_back(std::move(before));
    if (history_.size() > kMaxUndo) {
        history_.erase(history_.begin());
    }
    return true;
}

bool LiveSession::replace(json::Value document, u32 level, Diagnostics& diagnostics) {
    game::Blueprint blueprint;
    if (busy_ || !game_.is_initialized() || !game::compile_blueprint(document, blueprint, diagnostics)) {
        return false;
    }
    if (!take_over(std::move(document), blueprint)) {
        diagnostics.add(Severity::Error, "out_of_memory", "", "the game does not fit into memory");
        return false;
    }
    remember("(the person changed the levels by hand)", {});
    if (game_.status() != game::Status::Playing) {
        game_.restart(true);  // The lives are used up
    }
    // The level starts again, so what was collected in it does not count anymore.
    for (u32 v = 0; v < game_.blueprint().var_names.size(); ++v) {
        if ((game_.blueprint().saved_vars >> v & 1u) == 0u) {
            game_.set_variable(v, game_.level_start_variable(v));
        }
    }
    game_.load_level(level);
    return true;
}

bool LiveSession::undo() {
    if (busy_ || history_.empty()) {
        return false;
    }
    Version& version = history_.back();
    game::GameRuntime old;
    if (!old.init(version.blueprint, version.capacity) || !old.restore_snapshot(version.snapshot)) {
        return false;
    }
    game_ = std::move(old);
    document_ = std::move(version.document);
    history_.pop_back();
    const auto last = std::find_if(wishes_.rbegin(), wishes_.rend(), [](const Wish& w) { return !w.undone; });
    if (last != wishes_.rend()) {
        last->undone = true;
    }
    return true;
}

}  // namespace geai::ai
