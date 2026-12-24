#include "geai/studio.hpp"

#include "geai/json.hpp"
#include "geai/playtest.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <initializer_list>
#include <utility>

namespace geai::studio {

namespace {

using ai::DirectorProgress;
using ai::LlmResult;

constexpr const char* kConfigName = "geai.config.json";

constexpr const char* kHelp = R"TEXT(geai_studio - kendi yapay zekanla oyun yap ve oyna

Kullanım:
  geai_studio new ["ne istediğin"]   sorular sorar, oyunu yapar, test eder ve açar
        [--out dosya.json]             kayıt yeri (yoksa oyunun adından üretilir)
        [--no-play]                    pencereyi açmadan bitirir
        [--design tasarim.json]        soruları atlar, saklanmış bir tasarımdan devam eder
  geai_studio play oyun.json         oyunu açar; Tab ile değişiklik istenir
  geai_studio export oyun.json [oyun.exe]
                                     oyunu tek başına açılan bir programa çevirir; yapay zeka gerekmez
  geai_studio sprite oyun.json AD resim.png
                                     resmi (PNG, JPG, BMP) oyundaki AD nesnesinin görünüşü yapar
        [--frames N]                   resimde yan yana N kare varsa hareketli olur
  geai_studio check oyun.json        denetler ve otomatik oynatarak test eder [--json]
  geai_studio models                 bağlı servisteki modelleri listeler
  geai_studio config                 hangi bağlantının kullanıldığını gösterir
  geai_studio schema                 oyun dosyası biçimini yazar
  geai_studio help

Bağlantı seçenekleri: --provider anthropic|openai|gemini|ollama  --model AD  --base-url ADRES
                      --config DOSYA

Bağlantı ayarı (biri yeterli):
  - Ortam değişkeni: ANTHROPIC_API_KEY, OPENAI_API_KEY veya GEMINI_API_KEY
    (OpenAI ve Gemini için model de gerekir: GEAI_MODEL ya da --model)
  - Ollama ya da LM Studio gibi yerel bir sunucu; Ollama kendiliğinden bulunur
  - Bu klasörde geai.config.json:
    {"provider": "anthropic", "api_key": "...", "model": "claude-opus-5-6"}
)TEXT";

struct Arguments {
    std::string command;
    std::vector<std::string> values;
    ai::ConfigOverrides overrides;
    std::string config_path;
    std::string out_path;
    std::string design_path;
    std::string frames;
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
                                                               {"--out", &out.out_path}};
    for (usize i = 0; i < args.size(); ++i) {
        const std::string& arg = args[i];
        const auto* option = std::find_if(std::begin(with_value), std::end(with_value),
                                          [&](const auto& o) { return arg == o.first; });
        if (option != std::end(with_value)) {
            if (i + 1u >= args.size() || args[i + 1u].empty()) {
                error = arg + " için bir değer gerekli";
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
            error = "bilinmeyen seçenek: " + arg;
            return false;
        } else if (out.command.empty()) {
            out.command = arg;
        } else {
            out.values.push_back(arg);
        }
    }
    return true;
}

// ----------------------------------------------------------------------------
// Answers to yes/no questions
// ----------------------------------------------------------------------------

enum class Answer : u8 { Empty, Yes, No, Other };

// Only whole answers count: "hayır, daha zor olsun" is a wish and not a no.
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
    return s.empty()                                                              ? Answer::Empty
           : is_one_of({"e", "evet", "y", "yes", "tamam", "ok", "olur"})          ? Answer::Yes
           : is_one_of({"h", "hayir", "n", "no", "vazgec", "iptal", "kaydetme"}) ? Answer::No
                                                                                  : Answer::Other;
}

// What a config still lacks before it can be used, in Turkish; "" if nothing.
std::string missing_setting(const ai::LlmConfig& c) {
    const std::string name = ai::provider_name(c.provider);
    const bool local = c.provider == ai::Provider::Compatible;
    if (c.api_key.empty() && !local) {
        const char* variable = c.provider == ai::Provider::OpenAI   ? "OPENAI_API_KEY"
                               : c.provider == ai::Provider::Gemini ? "GEMINI_API_KEY"
                                                                    : "ANTHROPIC_API_KEY";
        return name + " için API anahtarı yok. " + variable + " ortam değişkenini ayarla ya da geai.config.json içine \"api_key\" yaz.";
    }
    if (const LlmResult r = ai::check_config(c); !r.ok()) {
        return "Bağlantı ayarı hatalı: " + r.error;
    }
    return c.model.empty() && !local ? name + " için model seçilmedi: --model AD ya da GEAI_MODEL. Modeller için: geai_studio models"
                                     : std::string();
}

constexpr const char* kNothingConfigured =
    "Yapay zeka bağlantısı ayarlı değil, bu bilgisayarda Ollama da bulunamadı. Biri yeterli:\n"
    "  - Claude: ANTHROPIC_API_KEY ortam değişkenine API anahtarını yaz\n"
    "  - OpenAI ya da Gemini: OPENAI_API_KEY ya da GEMINI_API_KEY, bir de GEAI_MODEL\n"
    "  - Ücretsiz ve internetsiz: Ollama kur, sonra \"ollama pull MODEL\" ile bir model indir\n"
    "Ayrıntılar: geai_studio help";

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
        line("Bu komut anlaşılmadı. Yardım için: geai_studio help");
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
                line("Ayar dosyası okunamadı: " + args_.config_path);
                return false;
            }
        } else if (!read_text_file(kConfigName, text) && !io_.program_path.empty()) {
            const usize slash = io_.program_path.find_last_of("/\\");
            (void)read_text_file(join_path(io_.program_path.substr(0, slash == std::string::npos ? 0u : slash), kConfigName), text);
        }
        std::string error;
        if (!ai::resolve_config(args_.overrides, text, io_.environment, config, error)) {
            line("Bağlantı ayarı hatalı: " + error);
            return false;
        }
        return true;
    }

    static std::string describe(const ai::LlmConfig& c) {
        return std::string(ai::provider_name(c.provider)) + ", model: " + (c.model.empty() ? "(seçilmedi)" : c.model) +
               ", adres: " + c.base_url;
    }

    int show_config() const {
        ai::LlmConfig c;
        if (!configure(c)) {
            return 1;
        }
        line((c.is_fallback ? "Hiçbir servis ayarlı değil; yerel Ollama denenecek: " : "Servis: ") + describe(c));
        line("API anahtarı: " + (c.api_key.empty() ? std::string("yok") : "var (kaynak: " + c.key_source + ")"));
        if (const std::string missing = missing_setting(c); !missing.empty()) {
            line("Eksik: " + missing);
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
            line("Bu serviste model yok.");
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
                line("Dosya okunamadı: " + args_.values[0]);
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
            line("Oyun dosyasında hata var.");
            return 1;
        }
        for (const game::LevelReport& level : report.levels) {
            const std::string name = "Bölüm " + std::to_string(level.level + 1u) + ": ";
            line(name + (level.completed ? "bitirilebiliyor (bot " + std::to_string((level.completion_ticks + 59u) / 60u) + " saniyede bitirdi)"
                                         : std::string("bot bitiremedi")));
        }
        line(report.ok() ? "Oyun çalışıyor." : "Oyunda hata var.");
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
            line("Lütfen e ya da h yaz.");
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
                text += "oyun test ediliyor...";
            } else if (p.stage == DirectorProgress::Stage::Waiting) {
                text += p.unreachable ? "bağlanılamadı, tekrar denenecek..." : "servis meşgul, tekrar denenecek...";
            } else if (p.characters == 0u) {
                text += "yapay zeka düşünüyor...";
            } else {
                const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - start).count();
                text += "yapay zeka yazıyor... " + std::to_string(p.characters / 500u * 500u) + " karakter, " +
                        std::to_string(seconds / 5 * 5) + " sn";
            }
            if (p.attempt > 1u) {
                text += " (deneme " + std::to_string(p.attempt) + ")";
            }
            text += "  Ctrl+C: vazgeç";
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
            line("Ayar için: geai_studio help");
            return false;
        }
        return confirm("Tekrar deneyeyim mi? [E/h] ") == Answer::Yes;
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
            std::string free = free_path(join_path(folder, file_name_from_title(spec.title) + "_tasarim.json"));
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
            line("Tasarım saklandı. Kaldığın yerden devam: geai_studio new --design \"" + design.path + "\"");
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
                line("Birkaç soru (numara ya da kendi cevabın; boş bırakırsan ben karar veririm):");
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
            line("---------------- Oyun tasarımı ----------------");
            io_.print(step.spec.to_text());
            line("-----------------------------------------------");
            design.store(step.spec);
            std::string answer;
            if (!ask_text("Böyle yapayım mı? (Enter: evet, h: vazgeç, ya da değişmesini istediğini yaz)\n> ", answer)) {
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
                line("Bu dosya zaten var, üzerine yazmıyorum: " + path);
                path = free_path(path);
                continue;
            }
            line("Buraya kaydedilemedi: " + path);
            if (last_resort) {
                return {};
            }
            std::string answer;
            if (ask("Nereye kaydedeyim? (dosya yolu yaz; boş bırakırsan geçici klasöre)\n> ", answer) && !answer.empty()) {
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
            if (!ask_text("Nasıl bir oyun istiyorsun?\n> ", wish)) {
                return false;
            }
        }
        if (wish.size() > ai::kMaxWish) {
            line("Bu istek çok uzun; yalnızca baştaki " + std::to_string(ai::kMaxWish) + " bayt kullanılacak.");
        }
        return true;
    }

    bool load_design(ai::GameDesignSpec& spec) const {
        std::string text;
        json::Value document;
        json::ParseError error;
        game::Diagnostics diagnostics;
        if (!read_text_file(args_.design_path, text)) {
            line("Dosya okunamadı: " + args_.design_path);
            return false;
        }
        if (!json::parse(text, document, error)) {
            line("Tasarım dosyası bozuk, satır " + std::to_string(error.line) + ": " + error.message);
            return false;
        }
        if (!ai::parse_spec(document, spec, diagnostics)) {
            io_.print(diagnostics.to_text());
            line("Tasarım dosyasında hata var.");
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
            line("Ollama çalışıyor ama içinde model yok. Önce bir model indir: ollama pull MODEL");
            return false;
        }
        return true;
    }

    int create() const {
        const bool in_folder = !args_.out_path.empty() && is_folder(args_.out_path);
        const std::string out_path = args_.out_path.empty() || in_folder ? args_.out_path : with_ending(args_.out_path, ".json");
        if (!out_path.empty() && !in_folder && file_exists(out_path)) {
            line("Bu dosya zaten var, üzerine yazmıyorum: " + out_path);
            return 1;
        }
        ai::LlmConfig config;
        if (!configure(config) || !is_reachable(config)) {
            return 1;
        }
        // Find out now, not after the game has been built.
        if (!prepare_folder_of(out_path.empty() || in_folder ? join_path(out_path, "oyun.json") : out_path)) {
            line(out_path.empty() ? "Bu klasöre dosya yazılamıyor. --out ile başka bir yer seç."
                                  : "Buraya dosya yazılamıyor: " + out_path);
            return 1;
        }
        const std::unique_ptr<ai::LanguageModel> model = io_.make_model(config);
        line("Yapay zeka: " + describe(config));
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
            line("Vazgeçildi.");
            tell_about(design);
            return 1;
        }
        tell_about(design);  // Now, as Ctrl+C ends the program at once
        line("Oyun yapılıyor. Bu birkaç dakika sürebilir.");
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
            line("Oyun hazır ama hiçbir yere kaydedilemedi.");
        } else {
            design.remove();
            line("Oyun hazır: " + path + " (" + std::to_string(built.attempts) + ". denemede)");
        }
        if (!built.note.empty()) {
            line("Yapay zekanın notu: " + built.note);
        }
        if (!built.report.all_levels_completed()) {
            line("Not: Test botu her bölümü bitiremedi. Zor olabilir; çok zorsa oyunda Tab ile kolaylaştırmasını iste.");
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
            line("Dosya okunamadı: " + path);
            return 1;
        }
        if (!game::load_blueprint(text, blueprint, diagnostics)) {
            io_.print(diagnostics.to_text());
            line("Oyun dosyasında hata var.");
            return 1;
        }
        const std::string beside_game = beside(path, "", ".exe");
        std::string target = free_path(beside_game);
        if (args_.values.size() == 2u) {
            const usize name = beside_game.find_last_of("/\\");
            target = is_folder(args_.values[1])
                         ? free_path(join_path(args_.values[1], beside_game.substr(name == std::string::npos ? 0u : name + 1u)))
                         : with_ending(args_.values[1], ".exe");
            if (!prepare_folder_of(target)) {
                line("Buraya yazılamadı: " + target);
                return 1;
            }
        }
        switch (export_game(io_.program_path, target, text)) {
            case WriteResult::Ok:
                line("Program hazır: " + target);
                line("Tek dosya olarak paylaşabilirsin; açmak için yapay zeka ya da kurulum gerekmez.");
                return 0;
            case WriteResult::Exists: line("Bu dosya zaten var, üzerine yazmıyorum: " + target); return 1;
            case WriteResult::Failed: break;
        }
        line("Buraya yazılamadı: " + target);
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
            line("Dosya okunamadı: " + path);
            return 1;
        }
        if (!game::load_blueprint(text, blueprint, diagnostics) || !json::parse(text, document, broken)) {
            io_.print(diagnostics.to_text());
            line("Oyun dosyasında hata var.");
            return 1;
        }
        json::Value* prefabs = document.find("prefabs");
        json::Value* prefab = prefabs != nullptr ? prefabs->find(name) : nullptr;
        if (prefab == nullptr) {
            std::string names;
            for (const game::Prefab& p : blueprint.prefabs) {
                names += (names.empty() ? "" : ", ") + p.name;
            }
            line("Bu oyunda \"" + name + "\" yok. Olanlar: " + names);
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
            line("Resim açılamadı: " + args_.values[2]);
            return 1;
        }
        json::Value sprite;
        std::string error;
        if (!sprite_from_picture(std::move(picture), frames, sprite, error)) {
            line("Olmadı: " + error);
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
            line("Resim bu oyuna eklenemedi, dosya değişmedi.");
            return 1;
        }
        if (!write_text_file(path, changed)) {
            line("Buraya yazılamadı: " + path);
            return 1;
        }
        line("\"" + name + "\" artık bu resimle görünüyor (" + size + " piksel): " + path);
        const Vec2 box = blueprint.prefabs[blueprint.find_prefab(name)].half;
        const f32 shape = static_cast<f32>(columns) * box.y / (static_cast<f32>(lines) * box.x);
        if (shape > 1.3f || shape < 1.0f / 1.3f) {
            line("Not: resmin eni boyu nesneninkine uymuyor, oyunda ezik ya da uzamış görünebilir. Başka oranda bir resim dene "
                 "ya da oyunda Tab ile nesnenin boyunu değiştirmesini iste.");
        }
        return 0;
    }

    int play_file(const std::string& path) const {
        std::string text;
        if (!read_text_file(path, text)) {
            line("Dosya okunamadı: " + path);
            return 1;
        }
        game::Blueprint blueprint;
        game::Diagnostics diagnostics;
        json::Value document;
        if (!game::load_blueprint(text, blueprint, diagnostics, &document)) {
            io_.print(diagnostics.to_text());
            line("Oyun dosyasında hata var.");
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
            line("Pencere açılamadı.");
            return 1;
        }
        if (io_.is_closing && io_.is_closing()) {
            if (const std::string rescued = screen.rescue(); !rescued.empty()) {
                line("Kaydedilmemiş değişiklikler burada: " + rescued);
            }
            return 0;
        }
        if (screen.has_unsaved_changes()) {
            // First into a file of their own, as the console may be closed instead of an answer.
            const std::string rescued = screen.rescue();
            const auto tell = [&] {
                line(rescued.empty() ? "Değişiklikler kaydedilmedi." : "Kaydedilmemiş değişiklikler burada: " + rescued);
            };
            std::string answer;
            const Answer wanted = confirm("Değişiklikler kaydedilsin mi? (" + path + ") [E/h] ");
            if (wanted == Answer::Yes) {
                bool saved = screen.save();
                line(screen.notice());
                while (!saved && ask("Başka bir dosya adı yaz (boş: vazgeç)\n> ", answer) && !answer.empty()) {
                    if (is_folder(answer)) {
                        answer = free_path(join_path(answer, file_name_from_title(session.game().blueprint().title) + ".json"));
                    }
                    answer = with_ending(std::move(answer), ".json");
                    if (file_exists(answer)) {
                        line("Bu dosya zaten var, üzerine yazmıyorum: " + answer);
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
                line("Değişiklikler kaydedilmedi.");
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
        io.print("Hata: " + error + "\n");
        return 2;
    }
    return Studio(parsed, io).run();
}

int run_exported(std::string_view game, const StudioIo& io) {
    json::Value document;
    json::ParseError error;
    game::Diagnostics diagnostics;
    ai::LiveSession session(nullptr, io.director);
    if (!json::parse(game, document, error) || !session.load(document, diagnostics)) {
        io.print("Oyun açılamadı.\n" + diagnostics.to_text());
        return 1;
    }
    PlayScreen::Options options{};
    options.player_only = true;
    PlayScreen screen(session, io.program_path, options);
    if (!io.play(screen, session.game().blueprint().title)) {
        io.print("Pencere açılamadı.\n");
        return 1;
    }
    return 0;
}

}  // namespace geai::studio
