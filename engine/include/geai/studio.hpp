#pragma once

#include "geai/audio.hpp"
#include "geai/director.hpp"
#include "geai/level_editor.hpp"
#include "geai/game_view.hpp"
#include "geai/json.hpp"
#include "geai/picture.hpp"
#include "geai/window.hpp"

#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace geai::studio {

// ============================================================================
// Files (paths are UTF-8; anything else is treated like a path that cannot be used)
// ============================================================================

bool read_text_file(const std::string& path, std::string& out);
bool file_exists(const std::string& path);
// Writes a temporary file first and then renames it, so that a crash cannot destroy the old version.
bool write_text_file(const std::string& path, std::string_view text);
enum class WriteResult : u8 { Ok, Exists, Failed };
// The same for a new file: never touches one that is already there.
WriteResult write_new_text_file(const std::string& path, std::string_view text);
bool remove_file(const std::string& path);
// Creates missing folders and tries whether a file could be created next to path.
bool prepare_folder_of(const std::string& path);
// The path itself or, if it is taken, the first free one of name_2.json, name_3.json, ...
std::string free_path(const std::string& path);
std::string temporary_folder();
// Is this a folder, or meant to be one because it ends with a slash?
bool is_folder(const std::string& path);
// Appends the ending, such as ".json", unless the name already has it in upper or lower case.
std::string with_ending(std::string path, std::string_view ending);
std::string join_path(const std::string& folder, const std::string& name);
// "Altın Tepeler!" -> "altin_tepeler"
std::string file_name_from_title(std::string_view title);

// "games/oyun.json", "_resim", ".png" -> "games/oyun_resim.png"
std::string beside(const std::string& path, std::string_view ending, std::string_view extension);

// ----------------------------------------------------------------------------
// Games as programs: a copy of this program with a game attached to its end, which it opens at once.
// ----------------------------------------------------------------------------

// Never replaces a file. On Windows the copy opens no console window.
WriteResult export_game(const std::string& program, const std::string& target, std::string_view game);
// The game attached to a program; false if there is none.
bool read_attached_game(const std::string& program, std::string& game);

// Turns a picture into an entry for "sprites": cuts off empty edges, reduces large pictures and the
// number of colors. frames = pictures of an animation side by side. error is in Turkish.
bool sprite_from_picture(platform::Picture picture, u32 frames, json::Value& out, std::string& error);

// What went wrong, in Turkish, for the user.
std::string describe_failure(ai::LlmResult::Status status, const std::string& details);

// ============================================================================
// PlayScreen: the running game with title screen, sound, effects, prompt box, status line, pause,
// undo and saving
//
// Knows nothing about windows or speakers: it is given events and ticks, draws into a canvas and
// gives its sounds to a mixer that somebody else plays.
// ============================================================================

class PlayScreen {
public:
    static constexpr u32 kWidth = 640u;
    static constexpr u32 kHeight = 360u;

    struct Options {
        bool title_screen = true;    // Wait for a key before the game starts
        bool player_only = false;    // An exported game: nothing to change, to save or to look into
    };

    // path: where F2 saves the game. The values a game remembers and pictures go into files beside it.
    PlayScreen(ai::LiveSession& session, std::string path, Options options);
    PlayScreen(ai::LiveSession& session, std::string path) : PlayScreen(session, std::move(path), Options{}) {}

    // clipboard is only asked for when the user pastes.
    void handle(const platform::WindowEvent& event, const std::function<std::string()>& clipboard);
    // Runs the ticks that are due and applies finished changes. The pointer is in canvas pixels.
    void update(u32 ticks, game::InputFrame input);
    bool draw(observer::SoftwareRenderer& canvas) const;

    bool is_typing() const noexcept { return typing_; }
    bool is_paused() const noexcept { return paused_; }
    bool is_at_title() const noexcept { return title_; }
    bool is_editing() const noexcept { return editor_.is_open(); }
    LevelEditor& editor() noexcept { return editor_; }
    bool has_two_players() const { return session_.game().blueprint().two_players; }
    audio::Mixer& mixer() noexcept { return mixer_; }
    bool has_unsaved_changes() const noexcept { return unsaved_; }
    const std::string& prompt() const noexcept { return prompt_; }
    const std::string& notice() const noexcept { return notice_; }
    bool save();
    bool save_as(std::string path);
    void mark_unsaved() noexcept { unsaved_ = true; }
    // Keeps unsaved changes in a new file beside the game when there is no time to ask. Returns
    // where; "" if that was not necessary or not possible.
    std::string rescue();
    // Call when the window is closed: writes the values the game remembers.
    void finish();

private:
    void open_prompt();
    void open_editor();
    void close_editor();
    void submit_prompt();
    void type(u32 codepoint);
    void show(std::string text, bool is_error = false);
    void handle_command(platform::Key key);
    void start_game();
    void restart();
    void play_again();
    void change_volume(i32 steps);
    void take_picture();
    void game_replaced(bool everything);
    void apply(ai::LiveSession::Update update);
    void play_effects();
    void load_values();
    void store_values();
    void load_progress();
    void store_progress(json::Value& values) const;
    std::vector<std::pair<std::string, i32>> saved_values() const;
    void set_saved_values(const std::vector<std::pair<std::string, i32>>& values);
    void draw_title(observer::SoftwareRenderer& canvas) const;
    void draw_help(observer::SoftwareRenderer& canvas, i32 top) const;

    static constexpr usize kMaxPrompt = 600u;  // Bytes
    static constexpr i32 kVolumeSteps = 10;

    ai::LiveSession& session_;
    std::string path_;
    Options options_;
    audio::Mixer mixer_;
    game::EffectsLayer effects_;
    LevelEditor editor_;
    std::string prompt_;
    std::string sent_;               // The running request; comes back if it fails
    std::string notice_;
    bool notice_is_error_ = false;
    u32 notice_frames_ = 0u;
    bool typing_ = false;
    bool paused_ = false;
    bool title_ = true;
    bool debug_ = false;
    bool muted_ = false;
    i32 volume_ = 8;                 // Of kVolumeSteps
    bool unsaved_ = false;
    bool wait_for_release_ = false;  // Keys used for typing must not steer the player afterwards
    u32 busy_frames_ = 0u;
    u32 stored_level_ = 0u;          // Level at the last time the progress was written
    bool brought_ = false;           // The variables the level began with come from playing, not from the blueprint
    std::vector<bool> brought_before_;  // The same before each change, for undoing it
    u32 ended_frames_ = 0u;          // Since the game was won or lost
    u32 frame_ = 0u;
};

struct WindowOptions {
    bool visible = true;
    bool sound = true;
    u32 max_frames = 0u;             // 0 = until the user closes the window (tests use a limit)
};

// Opens a window and plays until it is closed. Returns false if there is no window system.
bool run_window(PlayScreen& screen, const std::string& title, const WindowOptions& options = {});

// ============================================================================
// Command line
// ============================================================================

// Everything the program needs from outside, so that tests can stand in for user, model and window.
// The members marked with * may be empty.
struct StudioIo {
    std::function<void(std::string_view)> print;
    std::function<bool(std::string&)> read_line;      // Returns false at the end of the input
    std::function<void()> discard_input;              // * Forgets keys pressed before a question
    std::function<bool()> has_more_input;             // * Is another line waiting, e.g. pasted text?
    // * Asks the service for its models.
    std::function<ai::LlmResult(const ai::LlmConfig&, std::vector<std::string>&)> list_models;
    // * The console is being closed: there is only time to save.
    std::function<bool()> is_closing;
    std::function<std::unique_ptr<ai::LanguageModel>(const ai::LlmConfig&)> make_model;
    std::function<bool(PlayScreen&, const std::string& title)> play;
    ai::EnvironmentLookup environment;
    std::string program_path;                         // Second place to look for the configuration
    bool is_interactive = true;                       // Show progress that overwrites itself
    ai::DirectorConfig director{};
};

// args without the program name. Returns the exit code: 0 success, 1 failure, 2 wrong usage.
int run_studio(const std::vector<std::string>& args, const StudioIo& io);

// Plays the game attached to the program at io.program_path.
int run_exported(std::string_view game, const StudioIo& io);

}  // namespace geai::studio
