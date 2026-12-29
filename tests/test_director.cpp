#include "geai/director.hpp"
#include "test_support.hpp"

#include <chrono>
#include <deque>
#include <string>
#include <thread>
#include <vector>

using namespace geai;
using namespace geai::ai;
using Status = LlmResult::Status;
using Kind = LiveSession::Update::Kind;

namespace {

// Plays the model: hands out prepared answers and records what it was asked.
class ScriptedModel final : public LanguageModel {
public:
    std::deque<std::string> answers;
    std::vector<LlmRequest> requests;
    u32 delay_ms = 0u;

    LlmResult complete(const LlmRequest& request, const CancelToken& cancel,
                       const std::function<void(const LlmProgress&)>& on_progress) override {
        requests.push_back(request);
        LlmResult r{};
        for (u32 waited = 0u; waited < delay_ms; ++waited) {
            if (cancel.is_cancelled()) {
                r.status = Status::Cancelled;
                return r;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (answers.empty()) {
            r.status = Status::Network;
            r.error = "no more answers";
            return r;
        }
        r.text = std::move(answers.front());
        answers.pop_front();
        if (r.text == "<empty>") {
            r.status = Status::BadResponse;
            r.error = "empty answer";
            return r;
        }
        if (r.text == "<truncated>") {
            r.status = Status::Truncated;
            return r;
        }
        r.status = Status::Ok;
        if (on_progress) {
            on_progress({r.text.size(), 1u, false});
        }
        return r;
    }
};

const char* kQuestions = R"(Tabii! {"questions":[{"text":"Yandan mi?","options":["yandan","ustten"]},{"text":"Zorluk?"}]})";
const char* kSpec = R"({"spec":{"title":"Tepe","genre":"platform","view":"side","summary":"Topla ve kac.","controls":"hizli",
  "mechanics":["altin toplama"],"enemies":[],"win":"bayrak","lose":"can biter","difficulty":"normal","visual_style":"gece","levels":[{"name":"Bir","description":"kisa"}]}})";

bool contains(const std::string& text, std::string_view part) {
    return text.find(part) != std::string::npos;
}

DirectorConfig quick() {
    DirectorConfig c{};
    c.playtest.search_ticks_per_level = 40000u;
    c.playtest.idle_ticks = 200u;
    c.playtest.random_ticks = 200u;
    return c;
}

GameDesignSpec spec() {
    json::Value v;
    json::ParseError e;
    GameDesignSpec s;
    game::Diagnostics d;
    CHECK(json::parse(kSpec, v, e) && parse_spec(*v.find("spec"), s, d));
    return s;
}

json::Value example() {
    json::Value v;
    json::ParseError e;
    CHECK(json::parse(game::blueprint_example(), v, e));
    return v;
}

json::Value parsed(const std::string& text) {
    json::Value v;
    json::ParseError e;
    CHECK(json::parse(text, v, e));
    return v;
}

void test_interview() {
    ScriptedModel model;
    GameDirector director(model, quick());
    const CancelToken cancel;
    model.answers = {kSpec, kQuestions};  // Decides too early: has to ask first
    InterviewStep step = director.begin_interview("bana bir oyun yap", cancel);
    CHECK(step.ok && !step.has_spec && step.questions.size() == 2u && step.questions[0].options.size() == 2u);
    CHECK(model.requests.size() == 2u && contains(model.requests[0].user, "bana bir oyun yap"));

    model.answers = {"no json", R"({"spec":{"title":"x"}})", kSpec};  // Broken answers are sent back with the reason
    step = director.answer("1) yandan 2) zor", cancel);
    CHECK(step.ok && step.has_spec && step.spec.title == "Tepe");
    CHECK(contains(model.requests.back().user, "missing_member") && contains(model.requests.back().user, "2) zor"));
    const std::string spec_text = step.spec.to_text();
    CHECK(contains(spec_text, "bayrak") && contains(spec_text, "Genre:") && contains(spec_text, "View:") &&
          contains(spec_text, "Visual style:") && contains(spec_text, "Levels:") && !step.spec.to_json().string_at("view").empty());

    model.answers = {kQuestions, kSpec};  // No questions while revising
    step = director.revise_spec("daha zor olsun", cancel);
    CHECK(step.ok && step.has_spec && contains(model.requests.back().user, "daha zor olsun"));

    // After the last round the model has to decide.
    model.answers = {kQuestions, kQuestions, kQuestions, kQuestions, kSpec};
    step = director.begin_interview("oyun", cancel);
    CHECK(step.ok && !step.has_spec);
    step = director.answer("a", cancel);
    step = director.answer("b", cancel);
    CHECK(step.ok && !step.has_spec);
    step = director.answer("c", cancel);
    CHECK(step.ok && step.has_spec && model.answers.empty());

    model.answers = {"a", "b", "c", "d"};
    step = director.begin_interview("oyun", cancel);
    CHECK(!step.ok && step.status == Status::BadResponse && !step.error.empty());
    model.answers.clear();
    step = director.begin_interview("oyun", cancel);
    CHECK(!step.ok && step.status == Status::Network);
}

void test_build_and_repair() {
    ScriptedModel model;
    GameDirector director(model, quick());
    const CancelToken cancel;

    model.answers = {std::string(game::blueprint_example())};
    BuildResult r = director.build(spec(), cancel);
    CHECK(r.ok && r.attempts == 1u && r.report.all_levels_completed() && r.blueprint.title == "Coin Hill");
    CHECK(contains(model.requests[0].system, "geai.blueprint/1") && contains(model.requests[0].user, "Tepe"));

    // Text instead of JSON -> cut off -> schema error -> logic error found by playing -> bad patch -> fixed.
    json::Value broken = example();
    broken.find("rules")->operator[](0).find("when")->set("b", json::Value::make_string("coins"));
    model.requests.clear();
    model.answers = {"Hemen yapiyorum!", "<truncated>", "```json\n" + json::dump(broken) + "\n```",
                     R"({"patch":[{"op":"replace","path":"/rules/0/when/b","value":"coin"},{"op":"replace","path":"/levels/0/tiles/rows/12","value":""},{"op":"replace","path":"/levels/0/tiles/rows/13","value":""}]})",
                     R"({"patch":[{"op":"remove","path":"/nothing"}]})",
                     R"({"patch":[{"op":"replace","path":"/levels/0/tiles/rows/12","value":"########################################"}]})"};
    u32 tests = 0u;
    r = director.build(spec(), cancel, [&](const DirectorProgress& p) { tests += p.stage == DirectorProgress::Stage::Testing ? 1u : 0u; });
    if (!r.ok) {
        std::fprintf(stderr, "[FAIL] %s\n%s", r.error.c_str(), r.diagnostics.to_text().c_str());
        ++test::g_failures;
    }
    CHECK(r.attempts == 6u && tests == 2u && r.diagnostics.ok());
    CHECK(contains(model.requests[2].user, "cut off"));
    CHECK(contains(model.requests[3].user, "unknown_prefab") && contains(model.requests[3].user, "did you mean"));
    CHECK(contains(model.requests[4].user, "dies_at_start"));
    CHECK(contains(model.requests[5].user, "does not fit") && contains(model.requests[5].user, "dies_at_start"));

    // A playable game with warnings gets repairs, but the best version is kept if they do not help.
    json::Value hard = example();
    hard.find("prefabs")->find("hero")->find("controller")->set("jump_height", json::Value::make_number(0.5));
    model.answers = {json::dump(hard), R"({"patch":[{"op":"replace","path":"/settings/view","value":"x"}]})"};
    r = director.build(spec(), cancel);
    CHECK(r.ok && r.diagnostics.has("not_completed") && r.document == hard);
    model.requests.clear();
    model.answers.assign(8u, json::dump(hard));
    CHECK(director.build(spec(), cancel).ok && model.requests.size() == 3u);  // max_warning_repairs = 2

    // Never playable.
    model.answers = {"{}", "{}", "{}", "{}", "{}", "{}", "{}"};
    r = director.build(spec(), cancel);
    CHECK(!r.ok && r.status == Status::BadResponse && r.attempts == 6u && !r.diagnostics.ok() && model.answers.size() == 1u);
}

void test_changes_and_known_problems() {
    ScriptedModel model;
    GameDirector director(model, quick());
    const CancelToken cancel;
    const auto rule = [](const char* text) {
        json::Value v;
        json::ParseError e;
        CHECK(json::parse(text, v, e));
        return v;
    };
    const char* kFaster = R"({"note":"Hizlandi","patch":[{"op":"replace","path":"/prefabs/hero/controller/speed","value":9}]})";

    // The level has no ground at the start: an error of the game, not of the change.
    json::Value deadly = example();
    json::Value& rows = *deadly.find("levels")->operator[](0).find("tiles")->find("rows");
    rows[12] = rows[13] = json::Value::make_string("");
    model.answers = {kFaster};
    BuildResult r = director.change(deadly, "hizlandir", 0u, cancel);
    CHECK(r.ok && r.attempts == 1u && r.note == "Hizlandi" && r.diagnostics.has("dies_at_start"));

    // The other way round it is one, and the model hears about it, also after a useless answer.
    model.requests.clear();
    model.answers = {R"({"note":"Zemin gitti","patch":[{"op":"replace","path":"/levels/0/tiles/rows/12","value":""},{"op":"replace","path":"/levels/0/tiles/rows/13","value":""}]})",
                     "hmm", R"({"note":"Geri koydum","patch":[{"op":"replace","path":"/levels/0/tiles/rows/12","value":"########################################"}]})"};
    r = director.change(example(), "zemini kaldir", 0u, cancel);
    CHECK(r.ok && r.attempts == 3u && r.note == "Geri koydum");
    CHECK(contains(model.requests[1].user, "dies_at_start") && contains(model.requests[1].user, "\"note\""));
    CHECK(contains(model.requests[2].user, "dies_at_start") && contains(model.requests[2].user, "could not be used"));

    // The note belongs to the version that is used, not to a later one that was worse.
    model.answers = {R"({"note":"Alcak zipliyor","patch":[{"op":"replace","path":"/prefabs/hero/controller/jump_height","value":0.5}]})",
                     R"({"note":"Bozuk","patch":[{"op":"replace","path":"/settings/view","value":"x"}]})"};
    r = director.change(example(), "alcalt", 0u, cancel);
    CHECK(r.ok && r.note == "Alcak zipliyor" && r.diagnostics.has("not_completed"));

    // Old warnings stay old when the lists they are in shift, with and without an id.
    json::Value odd = example();
    odd.find("rules")->push_back(rule(R"({"id":"odd","when":{"event":"touch","a":"ground","b":"ledge"},"do":[{"action":"win"}]})"));
    odd.find("rules")->push_back(rule(R"({"when":{"event":"touch","a":"ledge","b":"ledge"},"do":[{"action":"win"}]})"));
    const char* kInsert = R"({"note":"Eklendi","patch":[{"op":"add","path":"/rules/0","value":{"id":"new","when":{"event":"level_start"},"do":[{"action":"message","text":"x"}]}}]})";
    model.answers = {kInsert};
    r = director.change(odd, "mesaj", 0u, cancel);
    CHECK(r.ok && r.attempts == 1u && r.diagnostics.has("touch_never") && r.note == "Eklendi");
    // A new one of the same kind is new.
    model.answers = {R"({"note":"n","patch":[{"op":"add","path":"/rules/0","value":{"id":"new","when":{"event":"touch","a":"ground","b":"ground"},"do":[{"action":"win"}]}}]})",
                     R"({"note":"m","patch":[{"op":"remove","path":"/rules/0"}]})"};
    r = director.change(odd, "x", 0u, cancel);
    CHECK(r.ok && r.attempts == 2u);

    // Levels are recognized by what is in them, as their names may be numbers.
    const auto level = [](const char* name, bool ground, bool wall = false, const char* at = "3") {
        return std::string("{\"name\":\"") + name + R"(","bounds":[0,0,30,12],"entities":[)" +
               (ground ? R"({"prefab":"ground","at":[15,0.5],"size":[30,1]},)" : "") +
               (wall ? R"({"prefab":"ground","at":[10,6],"size":[1,12]},)" : "") + R"({"prefab":"hero","at":[)" + at +
               R"(,1.5]},{"prefab":"flag","at":[20,1.5]}]})";
    };
    const auto with = [&](const std::string& levels) {
        return rule((R"({"format":"geai.blueprint/1","title":"t","settings":{"view":"side"},"prefabs":{"hero":{"controller":{"type":"platformer"}},
          "ground":{},"flag":{"tag":"goal","body":"sensor"}},"levels":[)" + levels +
                     R"(],"rules":[{"id":"f","when":{"event":"touch","a":"hero","b":"flag"},"do":[{"action":"next_level"}]}]})").c_str());
    };
    const std::string kNothing = R"({"note":"nothing","patch":[]})";
    const std::string tutorial = R"({"note":"n","patch":[{"op":"add","path":"/levels/0","value":)" + level("Level 1", true) +
        R"(},{"op":"replace","path":"/levels/1/name","value":"Level 2"},{"op":"replace","path":"/levels/2/name","value":"Level 3"}]})";
    for (const bool ground : {false, true}) {  // A known error, a known warning
        model.answers = {tutorial};
        r = director.change(with(level("Level 1", ground, ground) + "," + level("Level 2", true)), "x", 0u, cancel);
        CHECK(r.ok && r.attempts == 1u && r.diagnostics.has(ground ? "not_completed" : "dies_at_start"));
    }
    // A new level with the old name and the old problem is a new problem.
    model.answers = {R"({"note":"n","patch":[{"op":"add","path":"/levels/0","value":)" + level("Level 1", false, true, "5") +
                         R"(},{"op":"replace","path":"/levels/1","value":)" + level("Level 2", true) +
                         R"(},{"op":"replace","path":"/levels/2/name","value":"Level 3"}]})",
                     kNothing, R"({"note":"m","patch":[{"op":"remove","path":"/levels/0"}]})"};
    r = director.change(with(level("Level 1", false) + "," + level("Level 2", true)), "x", 0u, cancel);
    CHECK(r.ok && r.attempts == 3u && r.note == "m" && !r.diagnostics.has("dies_at_start"));
    // Levels with the same name do not hide each other's problems.
    model.answers = {R"({"note":"n","patch":[{"op":"remove","path":"/levels/1/entities/0"}]})",
                     R"({"note":"m","patch":[{"op":"add","path":"/levels/1/entities/0","value":{"prefab":"ground","at":[15,0.5],"size":[30,1]}}]})"};
    r = director.change(with(level("Arena", false) + "," + level("Arena", true)), "x", 0u, cancel);
    CHECK(r.ok && r.attempts == 2u);

    // The explanation arrives whatever form the answer has.
    model.answers = {R"({"note":"Zaten 8","patch":[{"op":"test","path":"/title","value":"t"}]})"};
    r = director.change(with(level("Level 1", true)), "x", 0u, cancel);
    CHECK(r.ok && r.note == "Zaten 8");
    model.answers = {R"({"note":"Yeni","blueprint":)" + json::dump(with(level("Level 1", true, false, "4"))) + "}"};
    r = director.change(with(level("Level 1", true)), "x", 0u, cancel);
    CHECK(r.ok && r.note == "Yeni");

    // "Nothing to repair" ends the work and does not become the note.
    model.requests.clear();
    model.answers = {R"({"note":"Added a wall","patch":[{"op":"add","path":"/levels/0/entities/-","value":{"prefab":"ground","at":[10,6],"size":[1,12]}}]})", kNothing};
    r = director.change(with(level("Level 1", true)), "duvar", 0u, cancel);
    CHECK(r.ok && r.attempts == 2u && r.note == "Added a wall" && r.diagnostics.has("not_completed"));
    CHECK(contains(model.requests[1].user, "whole change"));

    // Empty patch on an uncompilable baseline blueprint must return ok == false.
    model.answers = {kNothing};
    r = director.change(json::Value::make_object(), "noop", 0u, cancel);
    CHECK(!r.ok && r.status == Status::BadResponse);
}

LiveSession::Update wait_for(LiveSession& session) {
    const auto start = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - start < std::chrono::seconds(60)) {
        (void)session.game().tick({game::BUTTON_RIGHT, {}});
        LiveSession::Update u = session.poll();
        if (u.kind != Kind::None) {
            return u;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(!"the change did not finish");
    return {};
}

void test_live_session() {
    ScriptedModel model;
    LiveSession session(&model, quick());
    game::Diagnostics d;
    CHECK(!session.request_change("x"));
    CHECK(!session.load(json::Value::make_object(), d) && !d.ok());
    d = {};
    CHECK(session.load(example(), d));

    model.answers = {R"({"note":"Daha yuksek zipliyor","patch":[{"op":"replace","path":"/prefabs/hero/controller/jump_height","value":5}]})"};
    CHECK(session.request_change("zıplamayı sertleştir") && session.is_busy() && !session.request_change("again") && !session.undo());
    LiveSession::Update u = wait_for(session);
    CHECK(u.kind == Kind::Applied && u.message == "Daha yuksek zipliyor" && !session.is_busy() && session.undo_steps() == 1u);
    const auto jump_height = [&] {
        const game::Blueprint& bp = session.game().blueprint();
        return bp.prefabs[bp.find_prefab("hero")].controller.jump_height;
    };
    CHECK(jump_height() == 5.0f && session.game().level_tick() > 0u);

    // A new trap changes the layout; undoing brings back the exact earlier state.
    const u64 before = session.game().state_hash();
    model.answers = {R"({"note":"Tuzak","patch":[{"op":"add","path":"/levels/0/entities/-","value":{"prefab":"spike","at":[35,2.3]}}]})"};
    CHECK(session.request_change("tuzak ekle"));
    u = LiveSession::Update{};
    while (u.kind == Kind::None) {  // Without ticking, so that the state can be compared
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        u = session.poll();
    }
    CHECK(u.kind == Kind::Applied && session.undo_steps() == 2u);
    for (u32 i = 0; i < 50u; ++i) {
        (void)session.game().tick({});
    }
    CHECK(session.undo() && session.game().state_hash() == before && jump_height() == 5.0f);
    CHECK(session.undo() && jump_height() != 5.0f && session.document() == example() && !session.undo());

    // Not possible, failed, and cancelled requests leave the game alone.
    model.answers = {R"({"note":"Ses desteklenmiyor","patch":[]})"};
    CHECK(session.request_change("müzik ekle"));
    u = wait_for(session);
    CHECK(u.kind == Kind::Unchanged && u.message == "Ses desteklenmiyor" && session.undo_steps() == 0u);
    model.answers.clear();
    CHECK(session.request_change("x"));
    u = wait_for(session);
    CHECK(u.kind == Kind::Failed && !u.message.empty() && session.document() == example());
    model.answers = {"{}"};
    model.delay_ms = 30000u;
    CHECK(session.request_change("x"));
    session.cancel_change();
    CHECK(wait_for(session).kind == Kind::Cancelled);

    // Leaving while the model is still thinking must neither hang nor crash.
    CHECK(session.request_change("x"));

    LiveSession offline(nullptr);
    d = {};
    CHECK(offline.load(example(), d) && !offline.request_change("x") && offline.poll().kind == Kind::None);
}

}  // namespace

// Forms of answers that are not quite what was asked for.
void test_forms_of_answers() {
    const CancelToken cancel;
    std::string broken = json::dump(example());
    const usize at = broken.find("\"a\":\"hero\"");
    CHECK(at != std::string::npos);
    broken.replace(std::min(at, broken.size()), 10u, "\"a\":\"hera\"");
    const json::Value document = parsed(broken);
    // Where the wrong name is.
    std::string pointer;
    const json::Value& rules = *document.find("rules");
    for (usize i = 0; i < rules.size(); ++i) {
        pointer = rules[i].find("when")->string_at("a") == "hera" ? "/rules/" + std::to_string(i) + "/when/a" : pointer;
    }
    CHECK(!pointer.empty());
    const std::string fix = R"({"op":"replace","path":")" + pointer + R"(","value":"hero"})";
    const std::string note = R"({"op":"test","path":"/format","value":"geai.blueprint/1"})";
    const std::string whole = json::dump(example());
    const std::string slips = "{\n// a comment\n\"patch\": [" + fix + ",], /* done */ \"note\": \"two\nlines\",}";
    for (const std::string& answer :
         {"[" + note + "," + fix + "]", "```json\n[" + note + "," + fix + "]\n```", fix,
          R"({"format":"geai.blueprint/1","patch":[)" + fix + "]}", slips,
          "<think>The form is {\"patch\": [...]}. Good.</think>{\"patch\":[" + fix + "]}",
          "The form {\"speed\": 9} is not enough. " + whole, "hm {\"patch\": []}</think>\n" + whole}) {
        ScriptedModel model;
        model.answers = {broken, answer};
        GameDirector director(model, quick());
        const BuildResult r = director.build(spec(), cancel);
        CHECK(r.ok && r.attempts == 2u);
    }
    // All operations count, whatever stands around them.
    const std::string title = R"({"op":"replace","path":"/title","value":"Ikinci"})";
    for (const std::string& answer : {"Here is the patch:\n[" + fix + "," + title + "]", "```json\n[" + title + "," + fix + "]\n```\nNote: levels[0] did not change.",
                                      fix + "\n" + title}) {
        ScriptedModel model;
        model.answers = {broken, answer};
        GameDirector director(model, quick());
        const BuildResult r = director.build(spec(), cancel);
        CHECK(r.ok && r.attempts == 2u && r.blueprint.title == "Ikinci");
    }
    // An operation must neither run twice nor get lost, as the numbers in the paths shift.
    const json::Value game = example();
    const std::string remove = R"({"op":"remove","path":"/hud/0"})";
    const std::string unwanted = R"({"op":"remove","path":"/hud/1"})";
    const std::string heavy = R"({"op":"replace","path":"/settings/gravity","value":25})";
    const std::string slip = R"({"op":"replace","pth":"/title","value":"X"})";
    struct Form {
        std::string answer;
        std::string meant;  // Empty: it has to be refused
    };
    const Form forms[] = {
        {"I will use " + remove + " for this.\n```json\n[" + remove + "]\n```", "[" + remove + "]"},
        {"Draft:\n[" + remove + "," + title + "]\nFinal:\n[" + remove + "," + title + "]", "[" + remove + "," + title + "]"},
        {"The operation " + unwanted + " would remove the line, but that is not wanted:\n[" + title + "]", "[" + title + "]"},
        {"The rule had [{\"var\":\"score\",\"op\":\">=\",\"value\":3}].\n[" + title + "]", "[" + title + "]"},
        {"1. `" + title + "`\n2. `" + heavy + "`\n", "[" + title + "," + heavy + "]"},
        {title + ", " + heavy, "[" + title + "," + heavy + "]"},
        {"I do " + title + " now.", "[" + title + "]"},
        {"Instead of " + heavy + " this:\n{\"patch\":[" + title + "]}", "[" + title + "]"},
        {"Here:\n[" + title + "," + slip + "]", ""},
        {title + "\n" + slip, ""},
        {"First [" + title + "] and then [" + heavy + "]", ""},
        {"Here:\n[" + title + ",{\"op\":\"replace\",\"path\":\"/settings/gra", ""},
    };
    for (const Form& form : forms) {
        ScriptedModel model;
        model.answers = {form.answer};
        DirectorConfig config = quick();
        config.max_attempts = 1u;
        GameDirector director(model, config);
        const BuildResult r = director.change(game, "wish", 0u, cancel);
        json::Value meant = game;
        json::PatchError e;
        CHECK(form.meant.empty() || json::apply_patch(meant, parsed(form.meant), e));
        CHECK(form.meant.empty() ? !r.ok : r.ok && r.document == meant);
    }
    // Useless answers do not take the place of the game, and neither does an empty one.
    ScriptedModel model;
    model.answers = {broken, R"({"note":"done"})", "<empty>", R"({"speed":9})", "<truncated>", fix};
    GameDirector director(model, quick());
    BuildResult r = director.build(spec(), cancel);
    CHECK(r.ok && r.attempts == 6u);
    for (usize i = 1; i < model.requests.size(); ++i) {
        CHECK(contains(model.requests[i].user, "\"hera\""));
    }
    CHECK(contains(model.requests[5].user, "cut off") && !contains(model.requests[5].user, "fewer levels"));

    // A broken first answer is shown again, and a build that failed can go on.
    ScriptedModel second;
    second.answers = {"{\"format\": \"geai.blueprint/1\" \"title\"}", broken};
    GameDirector other(second, quick());
    r = other.build(spec(), cancel);
    CHECK(!r.ok && r.status == Status::Network && r.unfinished == document);
    CHECK(contains(second.requests[1].user, "only the syntax"));
    second.answers = {fix};
    r = other.build(spec(), cancel, {}, &r.unfinished);
    CHECK(r.ok && r.attempts == 1u && contains(second.requests.back().user, "\"hera\""));

    // The interview goes on after an empty answer.
    second.answers = {"<empty>", kQuestions};
    CHECK(other.begin_interview("bir oyun", cancel).ok);
}

void test_what_the_model_is_told() {
    const CancelToken cancel;
    // A repair must not carry out the wish again.
    ScriptedModel model;
    const std::string wrong = R"({"note":"Yarisi","patch":[{"op":"replace","path":"/prefabs/hero/controller/jump_height","value":4},{"op":"add","path":"/levels/0/entities/-","value":{"prefab":"nobody","at":[3,3]}}]})";
    model.answers = {wrong, R"({"note":"Yarisi","patch":[{"op":"remove","path":"/levels/0/entities/)" +
                                std::to_string(json::resolve(example(), "/levels/0/entities")->size()) + R"("}]})"};
    GameDirector director(model, quick());
    const BuildResult r = director.change(example(), "zıplamayı yarıya indir", 0u, cancel);
    CHECK(r.ok && r.attempts == 2u && r.note == "Yarisi");
    CHECK(!contains(model.requests[0].user, "a second time") && contains(model.requests[1].user, "a second time"));
    CHECK(contains(model.requests[1].user, "(your note: \"Yarisi\")"));

    // Large pictures stay out of the prompt and come back into the game.
    json::Value document = example();
    json::Value rows = json::Value::make_array();
    for (u32 i = 0; i < 64u; ++i) {
        rows.push_back(json::Value::make_string(std::string(64u, i % 2u == 0u ? 'a' : '.')));
    }
    json::Value frames = json::Value::make_array();
    frames.push_back(rows);
    json::Value picture = parsed(R"({"colors":{"a":"#ff0000"}})");
    picture.set("frames", frames);
    if (document.find("sprites") == nullptr) {
        document.set("sprites", json::Value::make_object());
    }
    document.find("sprites")->set("photo", picture);
    document.find("prefabs")->find("hero")->set("sprite", json::Value::make_string("photo"));
    json::Value rewritten = document;
    rewritten.set("title", json::Value::make_string("Yeni"));
    rewritten.find("sprites")->find("photo")->set("frames", json::Value::make_string("<picture photo: 1 frame(s), left out>"));
    ScriptedModel painter;
    painter.answers = {R"({"patch":[{"op":"replace","path":"/title","value":"Yeni"}]})", json::dump(rewritten)};
    GameDirector third(painter, quick());
    for (u32 i = 0; i < 2u; ++i) {
        const BuildResult changed = third.change(document, "adı Yeni olsun", 0u, cancel);
        CHECK(changed.ok && !contains(painter.requests[i].user, "a.a.") && !contains(painter.requests[i].user, "aaaaaaaa"));
        CHECK(contains(painter.requests[i].user, "<picture photo: 1 frame(s), left out>"));
        CHECK(changed.document.string_at("title") == "Yeni" && *json::resolve(changed.document, "/sprites/photo/frames") == frames);
    }

    // "A bit more" needs to know of what.
    ScriptedModel live;
    LiveSession session(&live, quick());
    game::Diagnostics d;
    CHECK(session.load(example(), d));
    live.answers = {R"({"note":"Daha yuksek","patch":[{"op":"replace","path":"/prefabs/hero/controller/jump_height","value":5}]})"};
    CHECK(session.request_change("daha yüksek zıpla") && wait_for(session).kind == Kind::Applied);
    CHECK(!contains(live.requests.back().user, "Earlier wishes"));
    CHECK(session.undo());
    live.answers = {R"({"note":"yok","patch":[]})"};
    CHECK(session.request_change("biraz daha") && wait_for(session).kind == Kind::Unchanged);
    CHECK(contains(live.requests.back().user, "- daha yüksek zıpla  -> Daha yuksek  (undone)"));
    json::Value by_hand = example();
    by_hand.set("title", json::Value::make_string("Elle"));
    CHECK(session.replace(by_hand, 0u, d) && session.game().level_tick() == 0u && session.document() == by_hand);
    CHECK(!session.replace(json::Value::make_object(), 0u, d) && session.document() == by_hand);
    CHECK(session.undo() && session.document() == example());
}

int main() {
    test_forms_of_answers();
    test_what_the_model_is_told();
    test_interview();
    test_build_and_repair();
    test_changes_and_known_problems();
    test_live_session();
    return test::finish("test_director");
}
