#include "geai/studio.hpp"

#include "geai/json.hpp"
#include "geai/playtest.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <initializer_list>
#include <utility>

namespace geai::studio {

namespace {

using ai::DirectorProgress;
using ai::LlmResult;

constexpr const char* kConfigName = "geai.config.json";

constexpr const char* kHelp = R"TEXT(geai_studio - build and play games with your own AI

Usage:
  geai_studio new ["what you want"]  asks questions, builds, playtests, and opens the game
        [--out file.json]              output path (defaults to a name from the title)
        [--no-play]                    finish without opening the game window
        [--design design.json]         skip questions and build from a saved design
  geai_studio play game.json         open a game; press Tab to request AI changes
  geai_studio export game.json [game.exe]
                                     bundle the game into a standalone executable; no AI required
  geai_studio sprite game.json NAME image.png
                                     use an image (PNG, JPG, BMP) as the sprite for prefab NAME
        [--frames N]                   split a horizontal strip of N frames into an animation
  geai_studio check game.json        validate and run automated playtest [--json]
  geai_studio models                 list models available on the configured provider
  geai_studio config                 show the active provider configuration
  geai_studio schema                 print the game blueprint format reference
  geai_studio help

Options: --provider anthropic|openai|gemini|ollama  --model NAME  --base-url URL
         --config FILE  --lang CODE (preferred language for AI-generated games, e.g. en, tr; sets GEAI_LANG)

Provider setup (any one is enough):
  - Environment variable: ANTHROPIC_API_KEY, OPENAI_API_KEY, or GEMINI_API_KEY
    (OpenAI and Gemini also require a model: GEAI_MODEL or --model)
  - A local server such as Ollama or LM Studio; Ollama is detected automatically
  - geai.config.json in this folder:
    {"provider": "anthropic", "api_key": "...", "model": "claude-sonnet-4-6"}
)TEXT";

struct Arguments {
    std::string command;
    std::vector<std::string> values;
    ai::ConfigOverrides overrides;
    std::string config_path;
    std::string out_path;
    std::string design_path;
    std::string frames;
    std::string lang;
    bool no_play = false;
    bool as_json = false;
};

bool parse_arguments(const std::vector<std::string>& args, Arguments& out, std::string& error) {
    const std::pair<const char*, std::string*> with_value[] = {{"--provider", &out.overrides.provider},
                                                               {"--model", &out.overrides.model},
                                                               {"--base-url", &out.overrides.base_url},
                                                               {"--config", &out.config_path},
                                                               {"--design", &out.design_path},
                                                               {"--frames", &out.frames},
                                                               {"--lang", &out.lang},
                                                               {"--out", &out.out_path}};
    for (usize i = 0; i < args.size(); ++i) {
        const std::string& arg = args[i];
        const auto* option = std::find_if(std::begin(with_value), std::end(with_value),
                                          [&](const auto& o) { return arg == o.first; });
        if (option != std::end(with_value)) {
            if (i + 1u >= args.size() || args[i + 1u].empty()) {
                error = arg + " requires a value";
                return false;
            }
            *option->second = args[++i];
        } else if (arg == "--no-play") {
            out.no_play = true;
        } else if (arg == "--json") {
            out.as_json = true;
        } else if (arg == "--help" || arg == "-h") {
            out.command = "help";
            return true;
        } else if (arg.rfind("--", 0) == 0u) {
            error = "unknown option: " + arg;
            return false;
        } else if (out.command.empty()) {
            out.command = arg;
        } else {
            out.values.push_back(arg);
        }
    }
    return true;
}

std::string sanitize_lang(std::string_view raw) {
    std::string out;
    out.reserve(std::min<usize>(raw.size(), 32u));
    for (const char c : raw) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_';
        if (ok && out.size() < 32u) {
            out.push_back(c);
        }
    }
    return out;
}

// ----------------------------------------------------------------------------
// Answers to yes/no questions
// ----------------------------------------------------------------------------

enum class Answer : u8 { Empty, Yes, No, Other };

// Only whole answers count: "no, make it harder" is feedback and not a no.
Answer classify(std::string_view text) {
    constexpr std::pair<std::string_view, char> kLetters[] = {
        {"I", 'i'}, {"\u0130", 'i'}, {"\u0131", 'i'}, {"\u00C7", 'c'}, {"\u00E7", 'c'}};
    std::string s;
    while (!text.empty()) {
        usize length = 1u;
        char next = text[0] >= 'A' && text[0] <= 'Z' ? static_cast<char>(text[0] - 'A' + 'a') : text[0];
        for (const auto& [from, to] : kLetters) {
            if (text.substr(0, from.size()) == from) {
                next = to;
                length = from.size();
            }
        }
        s.push_back(next);
        text.remove_prefix(length);
    }
    const usize first = s.find_first_not_of(" \t");
    const usize last = s.find_last_not_of(" \t.!");
    s = first == std::string::npos || last == std::string::npos ? std::string() : s.substr(first, last - first + 1u);
    const auto is_one_of = [&s](std::initializer_list<std::string_view> words) {
        return std::find(words.begin(), words.end(), s) != words.end();
    };
    return s.empty()                                                                        ? Answer::Empty
           : is_one_of({"y", "yes", "ok", "e", "evet", "tamam", "olur"})                    ? Answer::Yes
           : is_one_of({"n", "no", "cancel", "h", "hayir", "vazgec", "iptal", "kaydetme"}) ? Answer::No
                                                                                            : Answer::Other;
}

// What a config still lacks before it can be used, in English; "" if nothing.
std::string missing_setting(const ai::LlmConfig& c) {
    const std::string name = ai::provider_name(c.provider);
    const bool local = c.provider == ai::Provider::Compatible;
    if (c.api_key.empty() && !local) {
        const char* variable = c.provider == ai::Provider::OpenAI   ? "OPENAI_API_KEY"
                               : c.provider == ai::Provider::Gemini ? "GEMINI_API_KEY"
                                                                    : "ANTHROPIC_API_KEY";
        return "Missing API key for " + name + ". Set the " + variable + " environment variable or add \"api_key\" to geai.config.json.";
    }
    if (const LlmResult r = ai::check_config(c); !r.ok()) {
        return "Invalid provider configuration: " + r.error;
    }
    return c.model.empty() && !local ? "No model selected for " + name + ": pass --model NAME or set GEAI_MODEL. List models with: geai_studio models"
                                     : std::string();
}

constexpr const char* kNothingConfigured =
    "No AI provider is configured and Ollama was not found locally. Any one is enough:\n"
    "  - Claude: set ANTHROPIC_API_KEY\n"
    "  - OpenAI or Gemini: set OPENAI_API_KEY or GEMINI_API_KEY, plus GEAI_MODEL\n"
    "  - Free and offline: install Ollama, then download a model with \"ollama pull MODEL\"\n"
    "Details: geai_studio help";

class Studio {
public:
    Studio(const Arguments& args, const StudioIo& io) : args_(args), io_(io) {}

    int run() {
        const std::string& c = args_.command;
        const usize values = args_.values.size();
        if (c == "help") {
            io_.print(kHelp);
            return 0;
        }
        if (c == "schema" && values == 0u) {
            io_.print(game::blueprint_reference());
            io_.print("\n");
            return 0;
        }
        if (c.empty() || c == "new") {
            return create();
        }
        if (c == "play" && values == 1u) {
            return play_file(args_.values[0]);
        }
        if (values == 0u && c.size() > 5u && c.compare(c.size() - 5u, 5u, ".json") == 0) {
            return play_file(c);  // A file dropped onto the program
        }
        if (c == "export" && (values == 1u || values == 2u)) {
            return export_file();
        }
        if (c == "sprite" && values == 3u) {
            return import_sprite();
        }
        if (c == "check" && values == 1u) {
            return check();
        }
        if (c == "models" && values == 0u) {
            return models();
        }
        if (c == "config" && values == 0u) {
            return show_config();
        }
        line("Unknown command. Run: geai_studio help");
        return 2;
    }

private:
    void line(std::string_view text) const {
        io_.print(text);
        io_.print("\n");
    }

    bool configure(ai::LlmConfig& config) const {
        std::string text;
        if (!args_.config_path.empty()) {
            if (!read_text_file(args_.config_path, text)) {
                line("Could not read config file: " + args_.config_path);
                return false;
            }
        } else if (!read_text_file(kConfigName, text) && !io_.program_path.empty()) {
            const usize slash = io_.program_path.find_last_of("/\\");
            (void)read_text_file(join_path(io_.program_path.substr(0, slash == std::string::npos ? 0u : slash), kConfigName), text);
        }
        std::string error;
        if (!ai::resolve_config(args_.overrides, text, io_.environment, config, error)) {
            line("Invalid provider configuration: " + error);
            return false;
        }
        return true;
    }

    static std::string describe(const ai::LlmConfig& c) {
        return std::string(ai::provider_name(c.provider)) + ", model: " + (c.model.empty() ? "(not set)" : c.model) +
               ", url: " + c.base_url;
    }

    int show_config() const {
        ai::LlmConfig c;
        if (!configure(c)) {
            return 1;
        }
        line((c.is_fallback ? "No provider configured; will try local Ollama: " : "Provider: ") + describe(c));
        line("API key: " + (c.api_key.empty() ? std::string("none") : "set (source: " + c.key_source + ")"));
        if (const std::string missing = missing_setting(c); !missing.empty()) {
            line("Missing: " + missing);
        }
        return 0;
    }

    int models() const {
        ai::LlmConfig c;
        if (!configure(c)) {
            return 1;
        }
        std::vector<std::string> names;
        if (io_.list_models) {
            const LlmResult r = io_.list_models(c, names);
            if (!r.ok()) {
                line(c.is_fallback && r.status == LlmResult::Status::Network ? kNothingConfigured
                                                                             : describe_failure(r.status, r.error));
                return 1;
            }
        }
        for (const std::string& name : names) {
            line(name);
        }
        if (names.empty()) {
            line("No models available on this provider.");
        }
        return 0;
    }

    int check() const {
        // With --json every outcome has the same form, also an unreadable file.
        std::string text;
        game::Blueprint blueprint;
        game::PlaytestReport report;
        if (!read_text_file(args_.values[0], text)) {
            if (args_.as_json) {
                report.diagnostics.add(game::Severity::Error, "cannot_read", "", "the file \"" + args_.values[0] + "\" cannot be read");
                line(report.to_json());
            } else {
                line("Could not read file: " + args_.values[0]);
            }
            return 1;
        }
        game::Diagnostics diagnostics;
        const bool loaded = game::load_blueprint(text, blueprint, diagnostics);
        if (loaded) {
            report = game::run_playtest(blueprint, io_.director.playtest);
        }
        diagnostics.append(report.diagnostics);
        report.diagnostics = std::move(diagnostics);
        if (args_.as_json) {
            line(report.to_json());
            return report.ok() ? 0 : 1;
        }
        io_.print(report.diagnostics.to_text());
        if (!loaded) {
            line("Game file has errors.");
            return 1;
        }
        for (const game::LevelReport& level : report.levels) {
            const std::string name = "Level " + std::to_string(level.level + 1u) + ": ";
            line(name + (level.completed ? "completable (bot finished in " + std::to_string((level.completion_ticks + 59u) / 60u) + "s)"
                                         : std::string("bot could not finish")));
        }
        line(report.ok() ? "Game passed all checks." : "Game has errors.");
        return report.ok() ? 0 : 1;
    }

    // ------------------------------------------------------------------------

    // Forgets keys that were pressed while nothing was asked, so that they do not answer a question.
    void discard_input() const {
        if (io_.discard_input) {
            io_.discard_input();
        }
    }

    bool ask(std::string_view prompt, std::string& answer) const {
        io_.print(prompt);
        answer.clear();
        if (!io_.read_line(answer)) {
            io_.print("\n");
            return false;
        }
        while (!answer.empty() && (answer.back() == ' ' || answer.back() == '\r' || answer.back() == '\t')) {
            answer.pop_back();
        }
        answer.erase(0, std::min(answer.find_first_not_of(" \t"), answer.size()));
        return true;
    }

    // The same for texts that may be pasted: takes all lines that are waiting already. Otherwise the
    // second line would answer the next question.
    bool ask_text(std::string_view prompt, std::string& answer) const {
        if (!ask(prompt, answer)) {
            return false;
        }
        std::string more;
        while (answer.size() < ai::kMaxWish && io_.has_more_input && io_.has_more_input() && io_.read_line(more)) {
            answer += (answer.empty() || more.empty() ? "" : "\n") + more;
        }
        return true;
    }

    // Asks until the answer is Yes (also an empty one) or No. Other: the input has ended.
    Answer confirm(std::string_view prompt) const {
        discard_input();
        for (std::string text; ask(prompt, text);) {
            const Answer answer = classify(text);
            if (answer != Answer::Other) {
                return answer == Answer::No ? Answer::No : Answer::Yes;
            }
            line("Please answer y or n.");
        }
        return Answer::Other;
    }

    ai::GameDirector::ProgressCallback progress() const {
        if (!io_.is_interactive) {
            return {};
        }
        using Clock = std::chrono::steady_clock;
        return [this, last = std::string(), start = Clock::now()](const DirectorProgress& p) mutable {
            std::string text = "  ";
            if (p.stage == DirectorProgress::Stage::Testing) {
                text += "playtesting game...";
            } else if (p.stage == DirectorProgress::Stage::Waiting) {
                text += p.unreachable ? "connection failed, retrying..." : "service busy, retrying...";
            } else if (p.characters == 0u) {
                text += "AI is thinking...";
            } else {
                const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - start).count();
                text += "AI is writing... " + std::to_string(p.characters / 500u * 500u) + " chars, " +
                        std::to_string(seconds / 5 * 5) + "s";
            }
            if (p.attempt > 1u) {
                text += " (attempt " + std::to_string(p.attempt) + ")";
            }
            text += "  Ctrl+C: cancel";
            if (text != last) {
                io_.print("\r" + text + std::string(text.size() < 85u ? 85u - text.size() : 1u, ' '));
                last = text;
            }
        };
    }

    void end_progress() const {
        if (io_.is_interactive) {
            io_.print("\r" + std::string(90u, ' ') + "\r");
        }
    }

    // Reports a failure and asks whether to try again.
    bool wants_retry(LlmResult::Status status, const std::string& details) const {
        line(describe_failure(status, details));
        if (status == LlmResult::Status::BadConfig) {
            line("See setup instructions: geai_studio help");
            return false;
        }
        return confirm("Try again? [Y/n] ") == Answer::Yes;
    }

    // The answer to one question: free text, or the number of an option.
    bool ask_question(usize number, const ai::Question& q, std::string& answers) const {
        line("");
        line(std::to_string(number) + ") " + q.text);
        for (usize i = 0; i < q.options.size(); ++i) {
            line("     " + std::to_string(i + 1u) + ". " + q.options[i]);
        }
        std::string answer;
        if (!ask_text("   > ", answer)) {
            return false;
        }
        if (answer.empty()) {
            answer = "(decide yourself)";
        } else if (answer.size() == 1u && answer[0] >= '1' && static_cast<usize>(answer[0] - '0') <= q.options.size()) {
            answer = q.options[static_cast<usize>(answer[0] - '1')];
        }
        answers += "- " + q.text + "\n  " + answer + "\n";
        return true;
    }

    // A design in a file, from the moment it is shown until the game is made: the interview has cost
    // time and money, and whatever happens it can go on from here.
    struct DesignFile {
        std::string folder;
        std::string path;

        void store(const ai::GameDesignSpec& spec) {
            const std::string text = json::dump(spec.to_json(), 2) + "\n";
            if (!path.empty()) {
                (void)write_text_file(path, text);
                return;
            }
            std::string free = free_path(join_path(folder, file_name_from_title(spec.title) + "_design.json"));
            if (write_new_text_file(free, text) == WriteResult::Ok) {
                path = std::move(free);
            }
        }
        void remove() {
            (void)remove_file(path);
            path.clear();
        }
    };

    void tell_about(const DesignFile& design) const {
        if (!design.path.empty()) {
            line("Design saved. Resume with: geai_studio new --design \"" + design.path + "\"");
        }
    }

    // Returns false if the user gave up or it did not work.
    bool interview(ai::GameDirector& director, std::string wish, ai::GameDesignSpec& spec, DesignFile& design) const {
        const ai::CancelToken cancel;
        ai::InterviewStep step = director.begin_interview(std::move(wish), cancel, progress());
        for (;;) {
            end_progress();
            if (!step.ok) {
                if (!wants_retry(step.status, step.error)) {
                    return false;
                }
                step = director.retry(cancel, progress());
                continue;
            }
            discard_input();
            if (!step.has_spec) {
                line("");
                line("A few questions (pick a number or write your own answer; leave blank to let AI decide):");
                std::string answers;
                for (usize i = 0; i < step.questions.size(); ++i) {
                    if (!ask_question(i + 1u, step.questions[i], answers)) {
                        return false;
                    }
                }
                line("");
                step = director.answer(std::move(answers), cancel, progress());
                continue;
            }
            line("");
            line("---------------- Game design ----------------");
            io_.print(step.spec.to_text());
            line("---------------------------------------------");
            design.store(step.spec);
            std::string answer;
            if (!ask_text("Build this game? (Enter: yes, n: cancel, or describe changes)\n> ", answer)) {
                return false;
            }
            if (classify(answer) == Answer::No) {
                design.remove();
                return false;
            }
            if (classify(answer) != Answer::Other) {
                spec = std::move(step.spec);
                return true;
            }
            step = director.revise_spec(std::move(answer), cancel, progress());
        }
    }

    // Saves a new game and returns where; "" if that is not possible anywhere. The game has cost the
    // user time and money, so this does not give up easily.
    std::string save_new_game(const json::Value& document, const std::string& wanted) const {
        const std::string text = json::dump(document, 2) + "\n";
        const std::string name = file_name_from_title(document.string_at("title")) + ".json";
        std::string path = wanted;
        bool last_resort = false;
        for (;;) {
            const WriteResult written = write_new_text_file(path, text);
            if (written == WriteResult::Ok) {
                return path;
            }
            if (written == WriteResult::Exists) {
                line("File already exists, will not overwrite: " + path);
                path = free_path(path);
                continue;
            }
            line("Could not save to: " + path);
            if (last_resort) {
                return {};
            }
            std::string answer;
            if (ask("Where should I save it? (enter a path; leave blank for temporary folder)\n> ", answer) && !answer.empty()) {
                path = is_folder(answer) ? free_path(join_path(answer, name)) : with_ending(std::move(answer), ".json");
                (void)prepare_folder_of(path);
            } else {
                last_resort = true;
                path = free_path(join_path(temporary_folder(), name));
            }
        }
    }

    // The wish, also one of several lines that was pasted.
    bool ask_wish(std::string& wish) const {
        while (wish.empty()) {
            if (!ask_text("What kind of game would you like to build?\n> ", wish)) {
                return false;
            }
        }
        if (wish.size() > ai::kMaxWish) {
            line("Prompt is too long; only the first " + std::to_string(ai::kMaxWish) + " bytes will be used.");
        }
        return true;
    }

    bool load_design(ai::GameDesignSpec& spec) const {
        std::string text;
        json::Value document;
        json::ParseError error;
        game::Diagnostics diagnostics;
        if (!read_text_file(args_.design_path, text)) {
            line("Could not read file: " + args_.design_path);
            return false;
        }
        if (!json::parse(text, document, error)) {
            line("Invalid design JSON, line " + std::to_string(error.line) + ": " + error.message);
            return false;
        }
        if (!ai::parse_spec(document, spec, diagnostics)) {
            io_.print(diagnostics.to_text());
            line("Design file has errors.");
            return false;
        }
        return true;
    }

    // Finds out before the first question whether the service can be used at all.
    bool is_reachable(const ai::LlmConfig& config) const {
        if (const std::string missing = missing_setting(config); !missing.empty()) {
            line(missing);
            return false;
        }
        std::vector<std::string> names;
        if (config.is_fallback && io_.list_models && !io_.list_models(config, names).ok()) {
            line(kNothingConfigured);
            return false;
        }
        if (config.is_fallback && io_.list_models && config.model.empty() && names.empty()) {
            line("Ollama is running but has no models. Pull one first: ollama pull MODEL");
            return false;
        }
        return true;
    }

    int create() const {
        const bool in_folder = !args_.out_path.empty() && is_folder(args_.out_path);
        const std::string out_path = args_.out_path.empty() || in_folder ? args_.out_path : with_ending(args_.out_path, ".json");
        if (!out_path.empty() && !in_folder && file_exists(out_path)) {
            line("File already exists, will not overwrite: " + out_path);
            return 1;
        }
        ai::LlmConfig config;
        if (!configure(config) || !is_reachable(config)) {
            return 1;
        }
        // Find out now, not after the game has been built.
        if (!prepare_folder_of(out_path.empty() || in_folder ? join_path(out_path, "game.json") : out_path)) {
            line(out_path.empty() ? "Cannot write to this folder. Choose another location with --out."
                                  : "Cannot write to: " + out_path);
            return 1;
        }
        const std::unique_ptr<ai::LanguageModel> model = io_.make_model(config);
        line("AI: " + describe(config));
        std::string wish;
        for (const std::string& part : args_.values) {
            wish += (wish.empty() ? "" : " ") + part;
        }
        ai::GameDirector director(*model, io_.director);
        ai::GameDesignSpec spec;
        DesignFile design;
        const usize slash = out_path.find_last_of("/\\");
        design.folder = in_folder ? out_path : out_path.substr(0, slash == std::string::npos ? 0u : slash + 1u);
        if (!args_.design_path.empty()) {
            if (!load_design(spec)) {
                return 1;
            }
            io_.print(spec.to_text());
        } else if (!ask_wish(wish)) {
            return 1;
        } else if (!interview(director, std::move(wish), spec, design)) {
            line("Cancelled.");
            tell_about(design);
            return 1;
        }
        tell_about(design);  // Now, as Ctrl+C ends the program at once
        line("Building game. This may take a few minutes.");
        const ai::CancelToken cancel;
        ai::BuildResult built = director.build(spec, cancel, progress());
        end_progress();
        while (!built.ok) {
            io_.print(built.diagnostics.to_text());
            if (!wants_retry(built.status, built.error)) {
                tell_about(design);
                return 1;
            }
            const json::Value unfinished = std::move(built.unfinished);
            built = director.build(spec, cancel, progress(), unfinished.is_object() ? &unfinished : nullptr);
            end_progress();
        }
        const std::string name = file_name_from_title(built.blueprint.title) + ".json";
        const std::string wanted =
            out_path.empty() || in_folder ? free_path(join_path(out_path, name)) : out_path;
        const std::string path = save_new_game(built.document, wanted);
        if (path.empty()) {
            line("Game is ready, but could not be saved anywhere.");
        } else {
            design.remove();
            line("Game ready: " + path + " (attempt " + std::to_string(built.attempts) + ")");
        }
        if (!built.note.empty()) {
            line("AI note: " + built.note);
        }
        if (!built.report.all_levels_completed()) {
            line("Note: the playtest bot could not finish every level. It may be tough; press Tab in-game to ask AI to make it easier.");
        }
        if (args_.no_play) {
            return path.empty() ? 1 : 0;
        }
        return play(built.document, path.empty() ? wanted : path, model.get(), !path.empty());
    }

    int export_file() const {
        const std::string& path = args_.values[0];
        std::string text;
        game::Blueprint blueprint;
        game::Diagnostics diagnostics;
        if (!read_text_file(path, text)) {
            line("Could not read file: " + path);
            return 1;
        }
        if (!game::load_blueprint(text, blueprint, diagnostics)) {
            io_.print(diagnostics.to_text());
            line("Game file has errors.");
            return 1;
        }
#if defined(_WIN32)
        constexpr std::string_view kExeExt = ".exe";
#else
        constexpr std::string_view kExeExt = "";
#endif
        const std::string beside_game = beside(path, "", kExeExt);
        std::string target = free_path(beside_game);
        if (args_.values.size() == 2u) {
            const usize name = beside_game.find_last_of("/\\");
            target = is_folder(args_.values[1])
                         ? free_path(join_path(args_.values[1], beside_game.substr(name == std::string::npos ? 0u : name + 1u)))
                         : (kExeExt.empty() ? args_.values[1] : with_ending(args_.values[1], kExeExt));
            if (!prepare_folder_of(target)) {
                line("Could not write to: " + target);
                return 1;
            }
        }
        switch (export_game(io_.program_path, target, text)) {
            case WriteResult::Ok:
                line("Executable ready: " + target);
                line("You can share it as a single file; no AI or installation required.");
                return 0;
            case WriteResult::Exists: line("File already exists, will not overwrite: " + target); return 1;
            case WriteResult::Failed: break;
        }
        line("Could not write to: " + target);
        return 1;
    }

    int import_sprite() const {
        const std::string& path = args_.values[0];
        const std::string& name = args_.values[1];
        std::string text;
        json::Value document;
        json::ParseError broken;
        game::Blueprint blueprint;
        game::Diagnostics diagnostics;
        if (!read_text_file(path, text)) {
            line("Could not read file: " + path);
            return 1;
        }
        if (!game::load_blueprint(text, blueprint, diagnostics) || !json::parse(text, document, broken)) {
            io_.print(diagnostics.to_text());
            line("Game file has errors.");
            return 1;
        }
        json::Value* prefabs = document.find("prefabs");
        json::Value* prefab = prefabs != nullptr ? prefabs->find(name) : nullptr;
        if (prefab == nullptr) {
            std::string names;
            for (const game::Prefab& p : blueprint.prefabs) {
                names += (names.empty() ? "" : ", ") + p.name;
            }
            line("Prefab \"" + name + "\" not found in this game. Available: " + names);
            return 1;
        }
        u32 frames = 1u;
        if (!args_.frames.empty()) {
            const char* end = args_.frames.data() + args_.frames.size();
            const auto r = std::from_chars(args_.frames.data(), end, frames);
            frames = r.ec == std::errc() && r.ptr == end ? frames : 0u;
        }
        platform::Picture picture;
        if (!platform::load_picture(args_.values[2], picture)) {
            line("Could not open image: " + args_.values[2]);
            return 1;
        }
        json::Value sprite;
        std::string error;
        if (!sprite_from_picture(std::move(picture), frames, sprite, error)) {
            line("Failed: " + error);
            return 1;
        }
        const json::Value& rows = (*sprite.find("frames"))[0];
        const usize columns = rows[0].as_string().size();
        const usize lines = rows.size();
        const std::string size = std::to_string(columns) + "x" + std::to_string(lines);
        // Never changes a sprite that another prefab uses as well.
        const auto is_shared = [&](const std::string& id) {
            return std::any_of(blueprint.prefabs.begin(), blueprint.prefabs.end(), [&](const game::Prefab& p) {
                return p.name != name && p.sprite != game::kNone && blueprint.sprites[p.sprite].name == id;
            });
        };
        std::string id = name;
        for (u32 n = 2u; is_shared(id); ++n) {
            id = name + "_" + std::to_string(n);
        }
        if (document.find("sprites") == nullptr) {
            document.set("sprites", json::Value::make_object());
        }
        document.find("sprites")->set(id, std::move(sprite));
        document.find("prefabs")->find(name)->set("sprite", json::Value::make_string(id));
        const std::string changed = json::dump(document, 2) + "\n";
        diagnostics = {};
        if (!game::load_blueprint(changed, blueprint, diagnostics)) {
            io_.print(diagnostics.to_text());
            line("Could not add sprite to this game; file unchanged.");
            return 1;
        }
        if (!write_text_file(path, changed)) {
            line("Could not write to: " + path);
            return 1;
        }
        line("\"" + name + "\" now uses this sprite (" + size + " pixels): " + path);
        const Vec2 box = blueprint.prefabs[blueprint.find_prefab(name)].half;
        const f32 shape = static_cast<f32>(columns) * box.y / (static_cast<f32>(lines) * box.x);
        if (shape > 1.3f || shape < 1.0f / 1.3f) {
            line("Note: image aspect ratio does not match the prefab box, so it may look squashed or stretched. "
                 "Try another image or press Tab in-game to resize the prefab.");
        }
        return 0;
    }

    int play_file(const std::string& path) const {
        std::string text;
        if (!read_text_file(path, text)) {
            line("Could not read file: " + path);
            return 1;
        }
        game::Blueprint blueprint;
        game::Diagnostics diagnostics;
        json::Value document;
        if (!game::load_blueprint(text, blueprint, diagnostics, &document)) {
            io_.print(diagnostics.to_text());
            line("Game file has errors.");
            return 1;
        }
        // Playing works without a model, too.
        ai::LlmConfig config;
        const bool usable = configure(config) && missing_setting(config).empty();
        const std::unique_ptr<ai::LanguageModel> model = usable ? io_.make_model(config) : nullptr;
        return play(document, path, model.get());
    }

    int play(const json::Value& document, const std::string& path, ai::LanguageModel* model, bool is_saved = true) const {
        ai::LiveSession session(model, io_.director);
        game::Diagnostics diagnostics;
        if (!session.load(document, diagnostics)) {
            io_.print(diagnostics.to_text());
            return 1;
        }
        PlayScreen screen(session, path);
        if (!is_saved) {
            screen.mark_unsaved();
        }
        if (!io_.play(screen, session.game().blueprint().title)) {
            line("Could not open window.");
            return 1;
        }
        if (io_.is_closing && io_.is_closing()) {
            if (const std::string rescued = screen.rescue(); !rescued.empty()) {
                line("Unsaved changes saved to: " + rescued);
            }
            return 0;
        }
        if (screen.has_unsaved_changes()) {
            // First into a file of their own, as the console may be closed instead of an answer.
            const std::string rescued = screen.rescue();
            const auto tell = [&] {
                line(rescued.empty() ? "Changes were not saved." : "Unsaved changes saved to: " + rescued);
            };
            std::string answer;
            const Answer wanted = confirm("Save changes? (" + path + ") [Y/n] ");
            if (wanted == Answer::Yes) {
                bool saved = screen.save();
                line(screen.notice());
                while (!saved && ask("Enter another file path (blank to cancel)\n> ", answer) && !answer.empty()) {
                    if (is_folder(answer)) {
                        answer = free_path(join_path(answer, file_name_from_title(session.game().blueprint().title) + ".json"));
                    }
                    answer = with_ending(std::move(answer), ".json");
                    if (file_exists(answer)) {
                        line("File already exists, will not overwrite: " + answer);
                        continue;
                    }
                    (void)prepare_folder_of(answer);
                    saved = screen.save_as(answer);
                    line(screen.notice());
                }
                if (saved) {
                    (void)remove_file(rescued);
                } else {
                    tell();
                }
                return saved ? 0 : 1;
            }
            if (wanted == Answer::No) {
                (void)remove_file(rescued);
                line("Changes were not saved.");
            } else {
                tell();
            }
        }
        return 0;
    }

    const Arguments& args_;
    const StudioIo& io_;
};

}  // namespace

int run_studio(const std::vector<std::string>& args, const StudioIo& io) {
    Arguments parsed;
    std::string error;
    if (!parse_arguments(args, parsed, error)) {
        io.print("Error: " + error + "\n");
        return 2;
    }
    struct LangEnvGuard {
        bool active = false;
        bool had_prev = false;
        std::string prev;

        ~LangEnvGuard() {
            if (!active) {
                return;
            }
#if defined(_WIN32)
            (void)_putenv_s("GEAI_LANG", had_prev ? prev.c_str() : "");
#else
            if (had_prev) {
                (void)setenv("GEAI_LANG", prev.c_str(), 1);
            } else {
                (void)unsetenv("GEAI_LANG");
            }
#endif
        }
    } lang_guard;
    if (!parsed.lang.empty()) {
        const std::string clean = sanitize_lang(parsed.lang);
        if (clean.empty()) {
            io.print("Error: invalid --lang value\n");
            return 2;
        }
#if defined(_WIN32)
        char* raw_prev = nullptr;
        size_t raw_len = 0u;
        if (_dupenv_s(&raw_prev, &raw_len, "GEAI_LANG") == 0 && raw_prev != nullptr) {
            lang_guard.had_prev = true;
            lang_guard.prev = raw_prev;
            std::free(raw_prev);
        }
        (void)_putenv_s("GEAI_LANG", clean.c_str());
#else
        if (const char* raw_prev = std::getenv("GEAI_LANG"); raw_prev != nullptr) {
            lang_guard.had_prev = true;
            lang_guard.prev = raw_prev;
        }
        (void)setenv("GEAI_LANG", clean.c_str(), 1);
#endif
        lang_guard.active = true;
    }
    return Studio(parsed, io).run();
}

int run_exported(std::string_view game, const StudioIo& io) {
    json::Value document;
    json::ParseError error;
    game::Diagnostics diagnostics;
    ai::LiveSession session(nullptr, io.director);
    if (!json::parse(game, document, error) || !session.load(document, diagnostics)) {
        io.print("Could not open game.\n" + diagnostics.to_text());
        return 1;
    }
    PlayScreen::Options options{};
    options.player_only = true;
    PlayScreen screen(session, io.program_path, options);
    if (!io.play(screen, session.game().blueprint().title)) {
        io.print("Could not open window.\n");
        return 1;
    }
    return 0;
}

}  // namespace geai::studio
