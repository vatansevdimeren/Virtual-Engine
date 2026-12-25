#pragma once

#include "geai/blueprint.hpp"
#include "geai/json.hpp"
#include "geai/llm.hpp"
#include "geai/playtest.hpp"

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace geai::ai {

// ============================================================================
// GameDesignSpec: what the user and the AI agreed on before anything is built
// ============================================================================

struct GameDesignSpec {
    struct LevelIdea {
        std::string name;
        std::string description;
    };
    std::string title;
    std::string genre;
    std::string view;                 // "side" or "top"
    std::string summary;
    std::string controls;             // How the player moves and how it should feel
    std::vector<std::string> mechanics;
    std::vector<std::string> enemies; // May be empty
    std::string win;
    std::string lose;
    std::string difficulty;           // "easy", "normal" or "hard"
    std::string visual_style;
    std::vector<LevelIdea> levels;

    json::Value to_json() const;
    std::string to_text() const;      // For the user (English labels)
};

// Strict: every member is required and nothing else is allowed.
bool parse_spec(const json::Value& document, GameDesignSpec& out, game::Diagnostics& diagnostics);

// ============================================================================
// GameDirector: interview -> spec -> blueprint -> playtest -> repair, and changes to running games
//
// All calls block while the model answers, so interactive programs run them on a worker thread.
// ============================================================================

struct DirectorConfig {
    u32 max_question_rounds = 3u;
    u32 max_attempts = 6u;            // Answers of the model per blueprint, including repairs
    u32 max_warning_repairs = 2u;     // Repairs that are only about playtest warnings
    game::PlaytestConfig playtest{};
};

struct DirectorProgress {
    enum class Stage : u8 { Thinking, Waiting, Testing };
    Stage stage = Stage::Thinking;
    u32 attempt = 1u;                 // 1-based
    usize characters = 0u;            // Of the current answer
    bool unreachable = false;         // Waiting: there was no connection, otherwise the service is busy
};

struct Question {
    std::string text;
    std::vector<std::string> options; // Suggestions; free answers are always possible
};

struct InterviewStep {
    bool ok = false;
    LlmResult::Status status = LlmResult::Status::Ok;
    std::string error;
    std::vector<Question> questions;  // Empty once the spec is ready
    GameDesignSpec spec{};
    bool has_spec = false;
};

struct BuildResult {
    bool ok = false;                  // blueprint and document hold a playable game
    LlmResult::Status status = LlmResult::Status::Ok;
    std::string error;
    std::string note;                 // What the model says about its work (changes only)
    json::Value document;
    game::Blueprint blueprint;
    game::PlaytestReport report;
    game::Diagnostics diagnostics;    // Of the returned version, or of the last failed one
    u32 attempts = 0u;
    bool unchanged = false;           // Changes: the model decided to change nothing
    json::Value unfinished;           // Builds that failed: the last version, for another try; may be null
};

inline constexpr usize kMaxWish = 24000u;   // Bytes of the first wish that reach the model

class GameDirector {
public:
    using ProgressCallback = std::function<void(const DirectorProgress&)>;

    explicit GameDirector(LanguageModel& model, DirectorConfig config = {});

    // Stage A. The first step always asks; after max_question_rounds the model has to decide.
    InterviewStep begin_interview(std::string wish, const CancelToken& cancel, const ProgressCallback& progress = {});
    InterviewStep answer(std::string answers, const CancelToken& cancel, const ProgressCallback& progress = {});
    // The user wants something in the proposed spec to be different.
    InterviewStep revise_spec(std::string feedback, const CancelToken& cancel, const ProgressCallback& progress = {});

    // Asks again after a step that failed, e.g. because the network was down.
    InterviewStep retry(const CancelToken& cancel, const ProgressCallback& progress = {});

    // Stage B.
    // unfinished: goes on with BuildResult::unfinished of a try that failed instead of from nothing.
    BuildResult build(const GameDesignSpec& spec, const CancelToken& cancel, const ProgressCallback& progress = {},
                      const json::Value* unfinished = nullptr);

    // Stage C. The document must be a valid blueprint. level is the one being played (0-based).
    // earlier: what was asked for before, so that "a bit more" can be understood; may be empty.
    BuildResult change(const json::Value& document, const std::string& instruction, u32 level, const CancelToken& cancel,
                       const ProgressCallback& progress = {}, const std::string& earlier = {});

private:
    struct Candidate;

    InterviewStep interview_step(bool must_decide, const CancelToken& cancel, const ProgressCallback& progress);
    LlmResult ask(const std::string& system, const std::string& user, u32 attempt, const CancelToken& cancel,
                  const ProgressCallback& progress);
    // before: the version a change started from, with what was already wrong with it; may be null.
    void evaluate(Candidate& candidate, const Candidate* before, u32 attempt, const CancelToken& cancel,
                  const ProgressCallback& progress);
    BuildResult repair_loop(std::string first_prompt, const std::string& goal, const json::Value* original,
                            const json::Value* unfinished, const CancelToken& cancel, const ProgressCallback& progress);

    LanguageModel& model_;
    DirectorConfig config_;
    std::string transcript_;          // Interview so far
    u32 question_rounds_ = 0u;
    bool must_decide_ = false;        // Of the last step
};

// ============================================================================
// LiveSession: a running game that can be changed by asking for it
//
// tick(), poll(), undo() and the accessors belong to one thread. The model works on another one, and
// its result is applied inside poll(), i.e. between two ticks.
// ============================================================================

class LiveSession {
public:
    // model may be null: the game can then be played but not changed.
    explicit LiveSession(LanguageModel* model, DirectorConfig config = {});
    ~LiveSession();                   // Cancels a running request and waits for it
    LiveSession(const LiveSession&) = delete;
    LiveSession& operator=(const LiveSession&) = delete;

    bool load(const json::Value& document, game::Diagnostics& diagnostics);

    game::GameRuntime& game() noexcept { return game_; }
    const json::Value& document() const noexcept { return document_; }

    // Returns false if there is no model, no game, or a request is still running.
    bool request_change(std::string instruction);
    void cancel_change() noexcept { cancel_.cancel(); }
    bool is_busy() const noexcept { return busy_; }
    bool has_model() const noexcept { return model_ != nullptr; }
    DirectorProgress progress() const;

    struct Update {
        enum class Kind : u8 { None, Applied, Unchanged, Failed, Cancelled };
        Kind kind = Kind::None;
        std::string message;          // Note of the model, or the reason of the failure
        LlmResult::Status status = LlmResult::Status::Ok;  // Failed: the kind of failure
        bool level_restarted = false; // Applied: the level could not go on and started again
    };
    // Applies a finished change. Call once per frame.
    Update poll();

    // Takes over a document that was changed by hand; undo() works as after any other change. The
    // game goes on at the start of the given level. False if it is not a valid game or a request is running.
    bool replace(json::Value document, u32 level, game::Diagnostics& diagnostics);

    // Goes back to the version and the exact moment before the last change.
    bool undo();
    usize undo_steps() const noexcept { return history_.size(); }

    static constexpr usize kMaxUndo = 20u;

private:
    struct Version {
        json::Value document;
        game::Blueprint blueprint;
        game::GameSnapshot snapshot;
        u32 capacity = 0u;
    };

    void join() noexcept;
    bool take_over(json::Value document, const game::Blueprint& blueprint);
    void remember(std::string wish, std::string note);

    struct Wish {
        std::string text;
        std::string note;
        bool undone = false;
    };
    static constexpr usize kMaxWishes = 5u;

    LanguageModel* model_;
    DirectorConfig config_;
    json::Value document_;
    game::GameRuntime game_;
    std::vector<Version> history_;
    std::vector<Wish> wishes_;        // The last ones that were carried out
    std::string wish_;                // The running one

    std::thread worker_;
    CancelToken cancel_;
    bool busy_ = false;
    mutable std::mutex mutex_;        // Guards the members below
    DirectorProgress progress_{};
    std::unique_ptr<BuildResult> result_;
};

}  // namespace geai::ai
