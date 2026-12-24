#include "geai/blueprint.hpp"

namespace geai::game {

namespace {

// Split into parts because MSVC limits the length of a single string literal.

constexpr const char* kReferenceFormat = R"REF(# Game blueprint format "geai.blueprint/1"

A game is ONE JSON object. The engine validates it strictly: unknown members, unknown names and
values out of range are errors. There is no scripting; everything is prefabs, levels and rules.

Units: 1 unit is about one tile. x grows to the right, y grows UP. Positions are centers.
Speeds are units per second, times are seconds. The engine runs 60 ticks per second.
Names (prefabs, variables) use only a-z, 0-9 and _.
Colors are "#rrggbb". There are no image or sound files: pictures and sounds are written as text.

## Top level
{
  "format": "geai.blueprint/1",        required
  "title": "...",                      required
  "description": "...",
  "seed": 1,                           whole number; the same seed gives the same random numbers
  "settings": {...},                   required
  "vars": {"score": 0},                your own whole-number variables, at most 32
  "save": ["best"],                    variables that are kept when the game is closed (high scores)
  "sprites": {...}, "sounds": {...}, "music": {...}      optional, see below
  "prefabs": {"hero": {...}},          required, at most 64
  "levels": [{...}],                   required, at most 32
  "rules": [{...}],                    at most 128
  "hud": [{...}]                       at most 32
}

## settings
"view": "side" | "top"                 required. side = gravity pulls down; top = no gravity
"gravity": 30                          side view only; 20 is floaty, 40 is heavy
"view_size": [32, 18]                  part of the level that is visible; the camera follows the player
"background": "#10141e"                or {"top": "#...", "bottom": "#...", "stars": 40, "layers": [
        {"kind": "mountains", "color": "#...", "height": 0.4, "parallax": 0.3}]}
        kind: hills, mountains, city, trees, clouds. At most 4 layers, the farthest first. height =
        part of the picture; parallax = how far it moves with the level (0 = stands still, 1 = all)
"camera": {"mode": "follow"}           follow = stays with the player; two players are both shown up to about 2 times
        view_size apart, beyond that it stays with player 1; "fixed" = stands still in the middle of the level, for levels
        that fit into view_size; "rooms" = jumps from screen to screen; "scroll" with "speed": [3, 0]
        = moves by itself, pushes the player along and costs a life when the player is squeezed. Every
        lost life restarts such a level, so checkpoints and on_death have no effect there
"music": "adventure"                   built in: adventure, calm, action, mystery, boss; or your own;
                                       default: "none"
"default_effects": true                the usual sounds and particles for jumping, shooting, being
                                       hurt, destroying, winning ... without any rules
"lives": 3
"time_limit": 0                        seconds per level, 0 = none; running out costs a life and
                                       restarts the level
"on_death": "respawn" | "restart_level"  respawn = back to the start or last checkpoint
"win_text": "...", "lose_text": "..."
"continue": false                      true = whoever opens the game again goes on at the level they had reached, with the
                                       variables as they were at its start; winning or F5 ends that

## sprites (optional pictures made of pixels)
"sprites": {"hero": {
  "colors": {"r": "#d04040", "s": "#f0c090"},           one character each; '.' = transparent
  "frames": [[".rr.", ".ss.", "rrrr", "r..r"],          a frame is a list of rows, the first is the top
             [".rr.", ".ss.", "rrrr", ".rr."]],         1 to 32 frames of the same size, at most 64x64
  "animations": {"idle": [0], "run": [0, 1]},           also jump, fall, hurt, climb, shoot and, for a
        top view, up, down, idle_up, idle_down (run and idle then show the way to the side);
        what is missing falls back to run or idle; without "animations" all frames loop
  "fps": 8}}
Draw things looking to the right; they are mirrored when they face left. 8x8 to 16x16 pixels are enough.
Give a sprite the proportions of the prefab's box, as it is stretched to it.

## prefabs
"tag": "none" | "player" | "enemy" | "wall" | "projectile" | "hazard" | "goal"
        A label for selectors. A prefab with a controller has the tag player automatically,
        and no other prefab may have it.
"size": [1, 1]                         width, height (0.05 to 512)
"shape": "rect" | "circle" | "triangle" | "diamond"     only the look; collisions use the box
"color": "#4ec9ff"
"body": "static"                       solid, does not move (except with the behavior "path")
        "kinematic"                    moves by controller or behaviors, stopped by solids
        "dynamic"                      crate-like: falls, can be pushed and stood on
        "sensor"                       not solid: coins, goals, spikes, bullets, ghosts
        Default: static; kinematic for a prefab with a controller.
        Kinematic bodies are stopped by static and dynamic ones, not by each other.
"one_way": false                       static, side view: can be jumped through from below;
                                       the player drops through by holding down
"visible": true
"sprite": "hero", "sprite_scale": 1    picture instead of the shape; the scale changes only the look
"text": "Shop", "text_color": "#ffffff", "text_size": 1, "text_at": "center" | "above"
                                       a text on the thing: signs, names, buttons, prices like "{price}".
                                       With "visible": false only the text is seen
"health_bar": false                    a small bar above it while it is damaged
"rotate": "none" | "facing"            turns the picture to the direction of movement (ships, bullets);
                                       draw it pointing right
"spin": 0                              degrees per second, only the look (saws, coins)
"zone": {"type": "ladder"}             sensors only. ladder: the player climbs with up and down;
        {"type": "water"}              things sink slowly, the player swims up with jump;
        {"type": "wind", "speed": [0, 6]}     carries players, creatures and crates along, no sensors
"friction": 1                          solids in side view; 0.05 = ice
"conveyor": 0                          solids in side view; moves what stands on it, in units per second; no sensors
"spring": 0                            solids in side view; throws what lands on it this many units high
"sounds": {"jump": "jump"}             other sounds than the usual: jump, shoot, hurt, destroyed, dash,
                                       land; "none" = silent
"destroy_on_solid": false              disappears when it hits a static or dynamic body (bullets)
"health": 1
"invulnerable": 0                      seconds without damage after taking damage (player: 1)
"gravity_scale": 1                     0 = floats. Default for sensors: 0
"bounciness": 0                        0 to 1, dynamic bodies
"on_exit": "clamp" | "wrap" | "destroy" | "lose_life" | "ignore"
        What happens at the edge of the level. Default: destroy; for the player lose_life in side
        view (falling out at the bottom; the sides block) and clamp in top view. The player also
        loses a life with destroy. With clamp, patrols turn and balls bounce at the edge;
        only for the player the top of a side view is open.
"controller": {...}                    makes this the player
"weapon": {...}                        only with a controller
"behaviors": [{...}]                   at most 4, not for the player

### controller
{"type": "platformer", "speed": 8, "acceleration": 80, "air_control": 0.7, "jump_height": 3,
 "jump_cut": 0.45, "coyote_time": 0.1, "jump_buffer": 0.1, "max_jumps": 1, "auto_run": false}
        jump_height is in units. A jump at speed v covers about 2*v*sqrt(2*jump_height/gravity)
        units; keep gaps at 70% of that and ledges at 80% of jump_height. jump_cut is the upward
        speed kept when the button is released early (1 = every jump is a full jump).
        max_jumps 2 = double jump. auto_run = always runs to the right. Sizes in the way: a gap to
        walk through must be larger than the player.
        "wall_jump": true = slides down walls and jumps off them. "climb_speed": 5 on ladders.
{"type": "topdown", "speed": 8, "acceleration": 80, "axis": "both", "mouse": false}
        axis "x" or "y" restricts the movement, e.g. for a paddle or a space ship.
        mouse = follows the mouse pointer instead of the keys.
Both can have "dash": {"speed": 22, "time": 0.15, "cooldown": 0.6, "button": "action"}
{"type": "vehicle", "speed": 8, "acceleration": 20, "turn_speed": 200, "drag": 1, "grip": 1}
        top view: up = forward, down = back, left and right turn. grip 0.3 = drifts, grip 0 and
        drag 0 = a space ship that keeps sliding.
{"type": "grid", "cell": 1, "step": 0.15, "keep_moving": false}
        top view: moves from cell to cell; step = seconds per cell. Place it at the center of a cell and
        make it a little smaller than a cell. It pushes one dynamic body (crate) at a time.
        keep_moving = goes on by itself (snake).
Every controller can have "player": 2 for a second person at the same keyboard: the first one plays with
W A S D, space (jump), F (fire) and E (action), the second with the arrows (up also jumps), right Ctrl
(fire) and Enter (action). Without a second player, both sets of keys work for the first.

### weapon (fires while the fire button is held)
{"projectile": "bullet", "speed": 16, "cooldown": 0.25, "aim": "facing", "count": 1, "spread": 30}
        aim: facing, left, right, up, down, mouse. count = projectiles per shot (at most 16), spread over
        this many degrees (360 = all around).
        "ammo": "arrows", "ammo_per_shot": 1: every shot takes this much from one of your variables, and
        without enough of it nothing is fired. Rules fill it up with add_var; show it in the hud.

### behaviors
{"type": "patrol", "axis": "x", "speed": 2, "range": 0, "turn_at_edges": true}
        Back and forth; turns at solids, range units from the start (0 = no limit), and at ledges.
        Only kinematic bodies notice solids and ledges; a sensor or a dynamic body needs a range.
{"type": "chase", "speed": 2, "radius": 0, "axis": "both", "target": "tag:player"}
        radius 0 = sees everything. Default axis x for prefabs that fall. "pathfinding": true = finds the
        way around walls (not for prefabs that fall). "away": true = flees.
        "sight": "clear" = solids hide the target (default "through"); "view_angle": 90 = sees only this
        many degrees around the direction it faces (default 360). Together: a guard to sneak past.
        With a patrol: it patrols until it has a target, in whatever order the two are listed.
{"type": "path", "points": [[4, 0], [4, 3]], "speed": 2, "loop": false}
        Points are offsets from the start position, which is the first point. Goes back and forth,
        or in a circle with loop. This is how to make moving platforms (body static) and moving
        traps (body sensor). Ignores solids.
{"type": "linear", "velocity": [-4, 0]}
        Constant speed. With y = 0, a kinematic prefab still falls; give fliers "gravity_scale": 0.
{"type": "bounce", "speed": 8, "direction": [1, 1], "off": "tag:player"}
        A ball: constant speed, reflected by solids and by the prefabs in "off". Needs body
        kinematic. The place where it hits the player's paddle steers it.
{"type": "shoot", "projectile": "bullet", "speed": 8, "every": 1, "aim": "target", "radius": 0,
 "target": "tag:player"}
        aim: facing, left, right, up, down, target. "count" and "spread" as for weapons, "sight" and
        "view_angle" as for chase.
{"type": "hop", "every": 1, "height": 1.5}          side view, body kinematic
{"type": "lifetime", "seconds": 2}                  then it is destroyed

)REF";

constexpr const char* kReferenceLevels = R"REF(## levels
{
  "name": "...",
  "message": "...",                    shown for 3 seconds at the start
  "background": ..., "camera": ..., "music": ...       optional, instead of those in the settings
  "bounds": [0, 0, 60, 18],            required: min_x, min_y, max_x, max_y
  "tiles": {
    "origin": [0, 0],                  bottom left corner of the map; default: the bounds' corner
    "cell": 1,                         size of a cell
    "legend": {"#": "ground", "o": "coin", "P": "hero"},
    "rows": ["..........",
             "..P..o....",
             "##########"]            the first row is the top; '.' and space are empty
  },
  "entities": [
    {"prefab": "hero", "at": [3, 2]},
    {"prefab": "ground", "at": [30, 0.5], "size": [60, 1]},
    {"prefab": "coin", "at": [8, 3], "repeat": {"count": 5, "step": [2, 0]}},
    {"prefab": "sign", "at": [5, 2], "text": "Beware!"},            instead of the prefab's text
    {"prefab": "door", "at": [9, 2], "id": "in", "to": "out"},      doors that lead to each other, for the
    {"prefab": "door", "at": [50, 9], "id": "out", "to": "in"}      action teleport with "to": "link"
  ]
}
Use tiles, entities, or both. "size" overrides the prefab's size. In side view, tiles smaller or
larger than a cell stand on the bottom of their cell; in top view they are centered.
Each level needs one player (unless the game is played only with clicks or keys). Do not place the
player or enemies inside solids: a tile map is the easiest way to get this right. The size of the map
is rows * cell; make the bounds match it. A level may hold 2048 entities; rules can add about 512.
In side view every pit needs a way out (steps, a ladder, less depth than the jump height), something
deadly at the bottom, or no floor at all: otherwise the player is trapped.

## rules
{
  "id": "collect_coin",                give every rule an id; edits to a running game rely on it
  "when": {"event": ...},              required
  "if": [conditions],                  all must hold, at most 6
  "do": [actions],                     required, 1 to 12, executed in order
  "else": [actions],                   when the event happens but the conditions do not hold
  "once": false,                       at most once per start of the level
  "levels": [1, 2]                     only in these levels (1 = first); default: all
}

Selectors name groups of things: "coin", "tag:enemy", "any", or a list ["coin", "gem"].

### events
{"event": "touch", "a": SELECTOR, "b": SELECTOR, "side": "top", "stay": false}
        a and b start touching. side = the side of b on which a is: "left", "right", "top",
        "bottom", "any" or a list. Stomping: a = player, b = enemy, side = "top". Then hurt the player
        with a second rule for side ["left", "right", "bottom"].
        stay = every tick while they touch, instead of once. Something solid is touched by standing
        against it.
{"event": "touch_end", "a": SELECTOR, "b": SELECTOR}
        they do not touch anymore, or one of them was destroyed: pressure plates, doors that close again
{"event": "timer", "every": 2, "delay": 2}
{"event": "level_start"}
{"event": "key", "button": "action"}   left, right, up, down, jump, fire, action
{"event": "click", "a": SELECTOR}      mouse click on a thing; without "a": anywhere
{"event": "destroyed", "a": SELECTOR}  destroyed by a rule, damage, lifetime or destroy_on_solid;
        not for the player, which loses a life instead
{"event": "leave_bounds", "a": SELECTOR}      never happens with on_exit clamp or wrap. A ball that can
        get lost needs on_exit "destroy", with walls at the edges where it should bounce.
{"event": "condition"}                 when all conditions in "if" become true

Rules run in the order of the list. What "a" and "b" are is judged as it was when the event happened: two
touch or click rules, b = "off" becomes "on" and b = "on" becomes "off", do not undo each other. But conditions
(var, count, health) and selectors as TARGET see what the rules before have changed. So write a switch with a
key, a variable or a count as ONE rule with "if", "do" and "else", not as two. And what one rule has
destroyed touches nothing anymore for the rules after it, so put everything a bullet does into one rule, or
the special case first.

### conditions
{"var": "score", "op": ">=", "value": 10}
{"count": SELECTOR, "op": "==", "value": 0}      how many exist in the level
{"health": SELECTOR, "op": "<=", "value": 10}    of a thing, the weakest if there are several, or of "a" or
        "b"; does not hold if there is none. Second phase of a boss: event condition with this
{"chance": 0.25}                                 random; not with the event "condition"
{"pressed": "action"}  {"held": "action"}        a button, in this moment or for as long as it is held.
        "Press the action key at the door": touch with a = player, b = door, stay = true, if pressed.
"value" can also be the name of a variable or [min, max] for a random number.
op: == != < <= > >=
Built-in variables: lives, level (1 = first), time (seconds in this level), time_left, health
(of the player). Only lives can be changed by rules.

### actions
TARGET is "a" or "b" (the things of the event) or a selector (all of them).
PLACE is [x, y], a random free spot in [min_x, min_y, max_x, max_y], "a", "b", "player" or "mouse".
{"action": "destroy", "target": TARGET}          destroying the player costs a life
{"action": "damage", "target": TARGET, "value": 1}
{"action": "heal", "target": TARGET, "value": 1}           up to the prefab's health; both also take a
        variable or [min, max] as value
{"action": "spawn", "prefab": "coin", "at": PLACE, "offset": [0, 1], "velocity": [0, 0]}
{"action": "become", "target": TARGET, "prefab": "big_hero"}     turns into another prefab and shows its text;
        players can only become prefabs that have a controller too, and keep the damage they have taken
{"action": "set_velocity", "target": TARGET, "x": 0, "y": 15}    x, y or both; e.g. a bounce
{"action": "push", "target": TARGET, "from": PLACE, "speed": 12}     throws it away from there (knock-back)
{"action": "teleport", "target": TARGET, "to": PLACE, "offset": [0, 0]}      also to "start", or to
        "link": to the partner of the door in the event, which does not send it back at once
        (with "stay" only together with "pressed")
{"action": "checkpoint"}                         the player respawns here from now on
        (side view: at the last place where it stood on ground that does not move)
{"action": "set_var", "var": "score", "value": 0}
{"action": "add_var", "var": "score", "value": 1}
{"action": "sub_var", ...}  {"action": "mul_var", ...}  {"action": "div_var", ...}     as add_var; results are
        whole numbers, and dividing by 0 changes nothing. "value" may be a variable: prices, damage, combos
{"action": "message", "text": "Score {score}", "seconds": 2}     0 seconds = until the next message or level
{"action": "wait", "seconds": 1}                 the actions after it follow later; a new level cancels them.
        "a" and "b" as a PLACE still work then, even if the thing is gone: this is how to respawn it
{"action": "sound", "sound": "coin", "volume": 1}
{"action": "music", "music": "boss"}             changes the music; "none" = silence
{"action": "particles", "at": PLACE, "style": "burst", "count": 12, "color": "#ffd84a"}
        style: burst, sparks, smoke, confetti
{"action": "popup", "text": "+10", "at": PLACE, "color": "#ffffff"}     small text that rises and fades
{"action": "shake", "strength": 0.3, "seconds": 0.3}      shakes the picture
{"action": "flash", "color": "#ffffff", "seconds": 0.15}
{"action": "lose_life"}
{"action": "win"}                                wins the whole game
{"action": "lose"}                               loses the whole game
{"action": "next_level"}                         wins the game in the last level
{"action": "goto_level", "level": 2}
{"action": "restart_level"}                      variables get back their value from its start, except saved ones

Variables and lives keep their value from one level to the next. Where each level counts for itself,
set the variable back with a level_start rule. Projectiles never touch the one who fired them in the
moment of the shot.

What happens without rules: the player stands on solids, and falling out of a side view costs a life.
Everything else needs a rule: picking up coins, being hurt by enemies and spikes, reaching the goal.
Without lives left, the game is lost.

## hud
{"text": "Score {score}  Lives {lives}", "anchor": "top_left", "color": "#ffffff", "size": 1}
{"bar": "health", "max": 5, "text": "Health", "width": 120}     a bar; max is a number or a variable
{"bar_of": "boss", "text": "Boss", "anchor": "top"}               the health of a thing; hidden without one
Every item can have "levels": [2] and "if": [conditions], at most 3 with var, count or health: it is only
shown there and while they hold.
anchor: top_left, top, top_right, center, bottom_left, bottom, bottom_right. size: 1 to 6.
Texts can contain Turkish letters. {name} inserts a variable, also in messages.

## sounds and music
Built-in sounds: jump, land, dash, bounce, step, splash, coin, gem, key, powerup, checkpoint, levelup,
shoot, laser, hit, hurt, explosion, door, click, alarm, win, lose. Your own ones, also with these names:
"sounds": {"zap": {"wave": "saw", "notes": "C6 G5 C5:3", "step": 0.05, "slide": -12, "vibrato": 0,
                   "fade": 1, "volume": 0.4}}
        wave: square, pulse, triangle, saw, sine, noise. A note is a letter, # or b if needed, and an
        octave (0 to 8); "-" is a rest; ":3" = three steps long. step = seconds per step; slide = semitones
        over the length of a note; fade = 0 (even) to 1 (dies away).
"music": {"theme": {"tempo": 120, "loop": true, "tracks": [
        {"wave": "square", "volume": 0.25, "notes": "C4:2 E4:2 G4:4 -:8"},
        {"wave": "triangle", "volume": 0.4, "notes": "C2:4 G2:4"}]}}
        1 to 4 tracks; a step is a quarter of a beat; shorter tracks repeat on their own.
)REF";

constexpr const char* kExample = R"EXAMPLE({
  "format": "geai.blueprint/1",
  "title": "Coin Hill",
  "description": "A tiny platformer: collect every coin, then reach the flag.",
  "seed": 7,
  "settings": {
    "view": "side",
    "gravity": 32,
    "background": {"top": "#1a2238", "bottom": "#3a4a78", "stars": 30,
                   "layers": [{"kind": "mountains", "color": "#232d4c", "height": 0.45, "parallax": 0.2},
                              {"kind": "hills", "color": "#1f3a3a", "height": 0.25, "parallax": 0.5}]},
    "music": "adventure",
    "lives": 3,
    "on_death": "respawn",
    "win_text": "You made it!",
    "lose_text": "Try again"
  },
  "vars": {"score": 0},
  "sprites": {
    "hero": {
      "colors": {"h": "#6a3d24", "s": "#f2c79a", "e": "#20242c", "b": "#3f8fe0", "p": "#2b3a67", "k": "#1a1a1a"},
      "frames": [
        ["..hhhh..", ".hhhhhh.", ".hsssss.", ".hsesse.", "..ssss..", ".bbbbbb.", "sbbbbbbs", "s.bbbb.s", "..pppp..", "..p..p..", "..p..p..", "..kk.kk."],
        ["..hhhh..", ".hhhhhh.", ".hsssss.", ".hsesse.", "..ssss..", ".bbbbbb.", ".sbbbbs.", "..bbbb..", "..pppp..", ".pp..pp.", ".p....p.", "kk....kk"],
        ["..hhhh..", ".hhhhhh.", ".hsssss.", "shsesses", "s.ssss.s", ".bbbbbb.", "..bbbb..", "..bbbb..", "..pppp..", ".pp..p..", ".k...pp.", "......k."]
      ],
      "animations": {"idle": [0], "run": [0, 1], "jump": [2], "fall": [2]},
      "fps": 8
    }
  },
  "prefabs": {
    "hero": {
      "size": [0.8, 1.2],
      "color": "#4ec9ff",
      "sprite": "hero",
      "controller": {"type": "platformer", "speed": 8, "jump_height": 3.2}
    },
    "ground": {"tag": "wall", "color": "#5b6b4a"},
    "ledge": {"tag": "wall", "size": [3, 0.4], "color": "#8a6d3b", "one_way": true},
    "lift": {
      "tag": "wall",
      "size": [3, 0.5],
      "color": "#c0a060",
      "behaviors": [{"type": "path", "points": [[0, 4]], "speed": 2}]
    },
    "slime": {
      "tag": "enemy",
      "size": [1, 0.8],
      "color": "#e05a5a",
      "body": "kinematic",
      "behaviors": [{"type": "patrol", "speed": 2}]
    },
    "coin": {"size": [0.6, 0.6], "shape": "circle", "color": "#ffd84a", "body": "sensor"},
    "spike": {"tag": "hazard", "size": [1, 0.6], "shape": "triangle", "color": "#d0d0d0", "body": "sensor"},
    "flag": {"tag": "goal", "size": [0.6, 2], "color": "#6fe07a", "body": "sensor"}
  },
  "levels": [
    {
      "name": "The hill",
      "message": "Collect the coins, then reach the flag",
      "bounds": [0, 0, 40, 14],
      "tiles": {
        "legend": {"#": "ground", "P": "hero", "o": "coin", "s": "slime", "^": "spike", "F": "flag"},
        "rows": [
          "........................................",
          "........................................",
          "........................................",
          "........................................",
          "........................................",
          "................................o.......",
          "..............................#####.....",
          "........................................",
          "..........o.............................",
          "........................................",
          "..............o......##.................",
          "..P..........###.....##..........s.....F",
          "########################################",
          "########################################"
        ]
      },
      "entities": [
        {"prefab": "ledge", "at": [10, 4.8]},
        {"prefab": "spike", "at": [18.5, 2.3], "repeat": {"count": 2, "step": [1, 0]}},
        {"prefab": "lift", "at": [27, 3.6]}
      ]
    }
  ],
  "rules": [
    {
      "id": "collect",
      "when": {"event": "touch", "a": "hero", "b": "coin"},
      "do": [{"action": "destroy", "target": "b"}, {"action": "add_var", "var": "score", "value": 1},
             {"action": "popup", "text": "+1", "at": "b", "color": "#ffd84a"}]
    },
    {
      "id": "stomp",
      "when": {"event": "touch", "a": "hero", "b": "tag:enemy", "side": "top"},
      "do": [{"action": "destroy", "target": "b"}, {"action": "set_velocity", "target": "a", "y": 12}]
    },
    {
      "id": "hurt",
      "when": {"event": "touch", "a": "hero", "b": "tag:enemy", "side": ["left", "right", "bottom"]},
      "do": [{"action": "damage", "target": "a"}]
    },
    {
      "id": "spikes",
      "when": {"event": "touch", "a": "hero", "b": "spike", "stay": true},
      "do": [{"action": "damage", "target": "a"}]
    },
    {
      "id": "finish",
      "when": {"event": "touch", "a": "hero", "b": "flag", "stay": true},
      "if": [{"count": "coin", "op": "==", "value": 0}],
      "do": [{"action": "win"}]
    }
  ],
  "hud": [
    {"text": "Coins {score}/3", "anchor": "top_left", "color": "#ffd84a"},
    {"text": "Lives {lives}", "anchor": "top_right"}
  ]
}
)EXAMPLE";

}  // namespace

const std::string& blueprint_reference() {
    static const std::string text = std::string(kReferenceFormat) + kReferenceLevels;
    return text;
}

std::string_view blueprint_example() noexcept {
    return kExample;
}

}  // namespace geai::game
