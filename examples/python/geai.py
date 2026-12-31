"""Thin wrapper around geai.dll, the C API of GameEngineForAI (engine/include/geai/engine_api.h).

Needs nothing but Python 3.8 or newer (64-bit). The library is looked up in this order: the file named by
the environment variable GEAI_LIBRARY, the folder of this file, the newest one below build/.

    import geai

    with geai.Game.from_file("games/golden_hills.json") as game:
        while game.info.status == geai.PLAYING:
            game.step(geai.RIGHT | geai.JUMP, ticks=10)
        print(game.observe())

A World or Game must not be used by two threads at the same time.
"""

import ctypes
import json
import math
import os
import subprocess
import threading
from collections import deque
from ctypes import POINTER, byref, c_char_p, c_float, c_int16, c_int32, c_size_t, c_uint8, c_uint32, c_uint64, c_void_p
from pathlib import Path

# Result codes
OK, INVALID_ARG, OUT_OF_MEMORY, BUFFER_TOO_SMALL, INVALID_SLOT = 0, -1, -2, -3, -4
IO_FAILED, CAPACITY, NOT_FOUND, INVALID_BLUEPRINT = -5, -6, -7, -8

# Entity tags; ALL_TAGS is the filter that accepts everything
TAG_NONE, TAG_PLAYER, TAG_ENEMY, TAG_WALL, TAG_PROJECTILE, TAG_HAZARD, TAG_GOAL = range(7)
ALL_TAGS = 0xFFFFFFFF

# Entity flags
STATIC, ACTIVE = 1, 2

# Buttons, to be combined with |
LEFT, RIGHT, UP, DOWN, JUMP, FIRE, ACTION, MOUSE = (1 << i for i in range(8))

# Game status
PLAYING, WON, LOST = 0, 1, 2

SNAPSHOT_SLOTS = 16


class Error(Exception):
    """A call failed. `code` is the result code."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class BlueprintError(Error):
    """The blueprint is not valid. `diagnostics` says where and why."""

    def __init__(self, message, diagnostics):
        super().__init__(INVALID_BLUEPRINT, message)
        self.diagnostics = diagnostics


class _Struct(ctypes.Structure):
    def __repr__(self):
        values = ", ".join(f"{name}={getattr(self, name)!r}" for name, *_ in self._fields_ if name != "reserved")
        return f"{type(self).__name__}({values})"


class WorldConfig(_Struct):
    _fields_ = [("max_entities", c_uint32), ("rng_seed", c_uint64),
                ("bounds_min_x", c_float), ("bounds_min_y", c_float),
                ("bounds_max_x", c_float), ("bounds_max_y", c_float)]


class EntityDesc(_Struct):
    _fields_ = [("pos_x", c_float), ("pos_y", c_float), ("vel_x", c_float), ("vel_y", c_float),
                ("half_w", c_float), ("half_h", c_float), ("tag", c_uint32), ("is_static", c_uint8)]


class RenderConfig(_Struct):
    _fields_ = [("width", c_uint32), ("height", c_uint32),
                ("view_min_x", c_float), ("view_min_y", c_float),
                ("view_max_x", c_float), ("view_max_y", c_float),
                ("draw_velocities", c_uint8), ("draw_collisions", c_uint8), ("draw_grid", c_uint8)]


class EntityState(_Struct):
    _fields_ = [("id", c_uint64), ("pos_x", c_float), ("pos_y", c_float), ("vel_x", c_float), ("vel_y", c_float),
                ("half_w", c_float), ("half_h", c_float), ("inv_mass", c_float), ("restitution", c_float),
                ("tag", c_uint32), ("flags", c_uint32)]


class RayHit(_Struct):
    _fields_ = [("entity", c_uint64), ("point_x", c_float), ("point_y", c_float),
                ("normal_x", c_float), ("normal_y", c_float), ("distance", c_float), ("reserved", c_uint32)]


class Collision(_Struct):
    _fields_ = [("entity_a", c_uint64), ("entity_b", c_uint64), ("normal_x", c_float), ("normal_y", c_float),
                ("point_x", c_float), ("point_y", c_float), ("penetration", c_float), ("impulse", c_float),
                ("tick", c_uint64)]


class GameInfo(_Struct):
    _fields_ = [("tick", c_uint64), ("status", c_uint32), ("level", c_uint32), ("level_count", c_uint32),
                ("level_tick", c_uint32), ("lives", c_int32), ("lives_lost", c_uint32),
                ("entity_count", c_uint32), ("dropped", c_uint32), ("player_id", c_uint64),
                ("player_x", c_float), ("player_y", c_float), ("player_vel_x", c_float), ("player_vel_y", c_float),
                ("player_half_w", c_float), ("player_half_h", c_float),
                ("player_health", c_int32), ("player_on_ground", c_uint32)]


class PlaytestConfig(_Struct):
    _fields_ = [("idle_ticks", c_uint32), ("random_ticks", c_uint32), ("search_ticks_per_level", c_uint32),
                ("reserved", c_uint32), ("max_snapshot_bytes", c_uint64), ("seed", c_uint64)]


# ============================================================================
# Library
# ============================================================================

_World = c_void_p
_Game = c_void_p
_Size = POINTER(c_size_t)
_Count = POINTER(c_uint32)

# Functions that return a GeaiResult. ctypes checks and converts the arguments.
_RESULT_FUNCTIONS = {
    "geai_destroy_entity": [_World, c_uint64],
    "geai_get_entity": [_World, c_uint64, POINTER(EntityState)],
    "geai_set_entity_position": [_World, c_uint64, c_float, c_float],
    "geai_set_entity_velocity": [_World, c_uint64, c_float, c_float],
    "geai_add_entity_velocity": [_World, c_uint64, c_float, c_float],
    "geai_add_entity_impulse": [_World, c_uint64, c_float, c_float],
    "geai_set_entity_active": [_World, c_uint64, c_uint8],
    "geai_list_entities": [_World, c_uint32, c_uint32, POINTER(c_uint64), c_uint32, _Count],
    "geai_raycast": [_World, c_float, c_float, c_float, c_float, c_float, c_uint32, c_uint64, POINTER(RayHit)],
    "geai_query_box": [_World, c_float, c_float, c_float, c_float, c_uint32, c_uint64, POINTER(c_uint64), c_uint32,
                       _Count],
    "geai_step": [_World, c_uint32, c_float],
    "geai_list_collisions": [_World, c_uint32, POINTER(Collision), c_uint32, _Count],
    "geai_snapshot_save": [_World, c_uint32],
    "geai_snapshot_restore": [_World, c_uint32],
    "geai_observe_json": [_World, c_char_p, c_size_t, _Size],
    "geai_render_ppm": [_World, POINTER(RenderConfig), c_char_p],
    "geai_blueprint_validate": [c_char_p, c_size_t, _Count, c_char_p, c_size_t, _Size],
    "geai_blueprint_reference": [c_char_p, c_size_t, _Size],
    "geai_blueprint_example": [c_char_p, c_size_t, _Size],
    "geai_game_create": [c_char_p, c_size_t, POINTER(_Game), c_char_p, c_size_t, _Size],
    "geai_game_hot_reload": [_Game, c_char_p, c_size_t, c_char_p, c_size_t, _Size],
    "geai_game_restart": [_Game],
    "geai_game_load_level": [_Game, c_uint32],
    "geai_game_step": [_Game, c_uint32, c_uint32, c_float, c_float, POINTER(GameInfo)],
    "geai_game_info": [_Game, POINTER(GameInfo)],
    "geai_game_variable": [_Game, c_char_p, POINTER(c_int32)],
    "geai_game_set_variable": [_Game, c_char_p, c_int32],
    "geai_game_poll_audio_pcm": [_Game, POINTER(c_int16), c_uint32],
    "geai_game_observe_json": [_Game, c_float, c_uint32, c_char_p, c_size_t, _Size],
    "geai_game_render": [_Game, c_uint32, c_uint32, c_void_p, c_size_t],
    "geai_game_pixel_to_world": [_Game, c_uint32, c_uint32, c_float, c_float, POINTER(c_float), POINTER(c_float)],
    "geai_game_snapshot_save": [_Game, c_uint32],
    "geai_game_snapshot_restore": [_Game, c_uint32],
    "geai_game_playtest": [_Game, POINTER(PlaytestConfig), _Count],
    "geai_game_playtest_json": [_Game, c_char_p, c_size_t, _Size],
    "geai_world_step_batch": [POINTER(_World), c_uint32, c_float, c_uint32],
    "geai_game_step_batch": [POINTER(_Game), POINTER(c_uint32), c_uint32, c_uint32],
}

_OTHER_FUNCTIONS = {
    "geai_api_version": (c_uint32, []),
    "geai_last_error": (c_char_p, []),
    "geai_world_create": (_World, [POINTER(WorldConfig)]),
    "geai_world_destroy": (None, [_World]),
    "geai_spawn_entity": (c_uint64, [_World, POINTER(EntityDesc)]),
    "geai_state_hash": (c_uint64, [_World]),
    "geai_world_tick": (c_uint64, [_World]),
    "geai_world_entity_count": (c_uint32, [_World]),
    "geai_game_destroy": (None, [_Game]),
    "geai_game_state_hash": (c_uint64, [_Game]),
}

_library = None


def _find_library():
    if os.environ.get("GEAI_LIBRARY"):
        return Path(os.environ["GEAI_LIBRARY"]).resolve()
    name = "geai.dll" if os.name == "nt" else "libgeai.so"
    here = Path(__file__).resolve().parent
    if (here / name).exists():
        return here / name
    found = list((here.parents[1] / "build").glob(f"**/{name}"))
    if not found:
        raise FileNotFoundError(f"{name} not found. Build the engine first, or set GEAI_LIBRARY to the file.")
    return max(found, key=lambda path: path.stat().st_mtime)


def load(path=None):
    """Loads the library, on first use automatically. Returns the raw ctypes functions."""
    global _library
    if _library is None:
        library = ctypes.CDLL(str(path or _find_library()))
        for name, arguments in _RESULT_FUNCTIONS.items():
            function = getattr(library, name)
            function.argtypes = arguments
            function.restype = c_int32
        for name, (result, arguments) in _OTHER_FUNCTIONS.items():
            function = getattr(library, name)
            function.argtypes = arguments
            function.restype = result
        _library = library
    return _library


_MAX_READ_RETRIES = 8
_MAX_TEXT_BUFFER_BYTES = 64 * 1024 * 1024
_MAX_QUERY_ITEMS = (64 * 1024 * 1024) // ctypes.sizeof(c_uint64)
_MAX_RENDER_DIM = 16384
_MAX_AUDIO_FRAMES = 44100 * 60


def last_error():
    """Text of the last failure on this thread."""
    raw = load().geai_last_error()
    if not raw:
        return ""
    return raw.decode("utf-8", "replace")


def _check(code):
    if code != OK:
        raise Error(code, last_error())


def _read_text(call, size=16384):
    """call(buffer, size, out_written) -> text, with the size the library asks for."""
    written = c_size_t()
    for _ in range(_MAX_READ_RETRIES):
        if size <= 0 or size > _MAX_TEXT_BUFFER_BYTES:
            raise Error(OUT_OF_MEMORY, f"text buffer size {size} exceeds cap of {_MAX_TEXT_BUFFER_BYTES} bytes")
        buffer = ctypes.create_string_buffer(size)
        code = call(buffer, size, byref(written))
        if code != BUFFER_TOO_SMALL:
            _check(code)
            if written.value > size:
                raise Error(BUFFER_TOO_SMALL, "library reported written size larger than buffer")
            return buffer.raw[:written.value].decode("utf-8")
        next_size = written.value
        if next_size <= size or next_size > _MAX_TEXT_BUFFER_BYTES:
            raise Error(BUFFER_TOO_SMALL, f"invalid required buffer size {next_size} (previous {size})")
        size = next_size
    raise Error(BUFFER_TOO_SMALL, f"text buffer did not stabilize after {_MAX_READ_RETRIES} retries")


def _read_list(item, call):
    """call(offset, items, capacity, out_total) -> list, one page after the other."""
    total = c_uint32()
    result = []
    page = (item * 1024)()
    while True:
        _check(call(len(result), page, len(page), byref(total)))
        new = min(len(page), max(total.value - len(result), 0))
        # Structures are views into the page, so each needs its own copy.
        result += page[:new] if item is c_uint64 else [item.from_buffer_copy(page[i]) for i in range(new)]
        if len(result) >= total.value or new == 0:
            return result


class _Handle:
    _destroy = ""
    _handle = None

    def close(self):
        """Frees the memory in the library. Also done at the end of a `with` block."""
        if self._handle is not None:
            handle, self._handle = self._handle, None
            getattr(self._lib, self._destroy)(handle)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        self.close()


# ============================================================================
# World: a bare physics world
# ============================================================================

class World(_Handle):
    _destroy = "geai_world_destroy"

    def __init__(self, max_entities=0, seed=42, bounds=(0.0, 0.0, 0.0, 0.0)):
        """max_entities 0 and all-zero bounds (min_x, min_y, max_x, max_y) select the defaults."""
        self._lib = load()
        self._handle = self._lib.geai_world_create(byref(WorldConfig(max_entities, seed, *bounds)))
        if self._handle is None:
            raise Error(INVALID_ARG, last_error())

    def spawn(self, x, y, vx=0.0, vy=0.0, half_w=0.5, half_h=0.5, tag=TAG_NONE, static=False):
        """Returns the id of the new entity."""
        desc = EntityDesc(x, y, vx, vy, half_w, half_h, tag, 1 if static else 0)
        entity = self._lib.geai_spawn_entity(self._handle, byref(desc))
        if entity == 0:
            raise Error(CAPACITY, last_error())
        return entity

    def destroy(self, entity):
        _check(self._lib.geai_destroy_entity(self._handle, entity))

    def get(self, entity):
        state = EntityState()
        _check(self._lib.geai_get_entity(self._handle, entity, byref(state)))
        return state

    def set_position(self, entity, x, y):
        _check(self._lib.geai_set_entity_position(self._handle, entity, x, y))

    def set_velocity(self, entity, x, y):
        _check(self._lib.geai_set_entity_velocity(self._handle, entity, x, y))

    def add_velocity(self, entity, x, y):
        _check(self._lib.geai_add_entity_velocity(self._handle, entity, x, y))

    def add_impulse(self, entity, x, y):
        _check(self._lib.geai_add_entity_impulse(self._handle, entity, x, y))

    def set_active(self, entity, active):
        _check(self._lib.geai_set_entity_active(self._handle, entity, 1 if active else 0))

    def entities(self, tag=ALL_TAGS):
        """Ids of all entities, or of those with one tag."""
        return _read_list(c_uint64, lambda offset, ids, capacity, total: self._lib.geai_list_entities(
            self._handle, tag, offset, ids, capacity, total))

    def raycast(self, x, y, dx, dy, max_distance=math.inf, tag_mask=ALL_TAGS, ignore=0):
        """Returns a RayHit, or None. tag_mask is made of bits such as 1 << TAG_WALL."""
        hit = RayHit()
        _check(self._lib.geai_raycast(self._handle, x, y, dx, dy, max_distance, tag_mask, ignore, byref(hit)))
        return hit if hit.entity != 0 else None

    def query_box(self, min_x, min_y, max_x, max_y, tag_mask=ALL_TAGS, ignore=0):
        """Ids of the active entities that touch the box, in ascending order."""
        total = c_uint32()
        capacity = 256
        for _ in range(_MAX_READ_RETRIES):
            if capacity <= 0 or capacity > _MAX_QUERY_ITEMS:
                raise Error(OUT_OF_MEMORY, f"query_box capacity {capacity} exceeds cap of {_MAX_QUERY_ITEMS}")
            ids = (c_uint64 * capacity)()
            _check(self._lib.geai_query_box(self._handle, min_x, min_y, max_x, max_y, tag_mask, ignore,
                                            ids, capacity, byref(total)))
            if total.value <= capacity:
                return ids[:total.value]
            next_capacity = total.value
            if next_capacity <= capacity or next_capacity > _MAX_QUERY_ITEMS:
                raise Error(BUFFER_TOO_SMALL, f"invalid query_box capacity {next_capacity} (previous {capacity})")
            capacity = next_capacity
        raise Error(BUFFER_TOO_SMALL, f"query_box did not stabilize after {_MAX_READ_RETRIES} retries")

    def step(self, ticks=1, dt=1.0 / 60.0):
        _check(self._lib.geai_step(self._handle, ticks, dt))

    def collisions(self):
        """Collisions of the last tick."""
        return _read_list(Collision, lambda offset, items, capacity, total: self._lib.geai_list_collisions(
            self._handle, offset, items, capacity, total))

    def save(self, slot=0):
        _check(self._lib.geai_snapshot_save(self._handle, slot))

    def restore(self, slot=0):
        _check(self._lib.geai_snapshot_restore(self._handle, slot))

    @property
    def tick(self):
        return self._lib.geai_world_tick(self._handle)

    @property
    def state_hash(self):
        return self._lib.geai_state_hash(self._handle)

    def __len__(self):
        return self._lib.geai_world_entity_count(self._handle)

    def observe_text(self):
        return _read_text(lambda *buffer: self._lib.geai_observe_json(self._handle, *buffer))

    def observe(self):
        return json.loads(self.observe_text())

    def render_ppm(self, path, config=None):
        cfg_ptr = byref(config) if config is not None else None
        _check(self._lib.geai_render_ppm(self._handle, cfg_ptr, os.fsencode(path)))


# ============================================================================
# Game: a complete game made from a blueprint
# ============================================================================

def _blueprint_bytes(blueprint):
    if isinstance(blueprint, bytes):
        return blueprint
    text = blueprint if isinstance(blueprint, str) else json.dumps(blueprint, ensure_ascii=False)
    return text.encode("utf-8")


def validate(blueprint):
    """Checks a blueprint (JSON text or dict) without running it and returns the diagnostics as a dict."""
    data = _blueprint_bytes(blueprint)
    lib = load()
    return json.loads(_read_text(lambda *buffer: lib.geai_blueprint_validate(data, len(data), None, *buffer)))


def blueprint_reference():
    """Returns the full geai.blueprint/1 format reference text."""
    lib = load()
    return _read_text(lambda *buffer: lib.geai_blueprint_reference(*buffer))


def blueprint_example():
    """Returns a small valid geai.blueprint/1 example JSON string."""
    lib = load()
    return _read_text(lambda *buffer: lib.geai_blueprint_example(*buffer))


class Game(_Handle):
    _destroy = "geai_game_destroy"

    def __init__(self, blueprint, seed=None):
        """blueprint is JSON text or a dict. seed replaces the blueprint's own seed for random numbers."""
        self._lib = load()
        if seed is not None:
            document = blueprint if isinstance(blueprint, dict) else json.loads(blueprint)
            blueprint = {**document, "seed": seed}
        data = _blueprint_bytes(blueprint)
        handle = _Game()
        code = self._lib.geai_game_create(data, len(data), byref(handle), None, 0, None)
        if code == INVALID_BLUEPRINT:
            raise BlueprintError(last_error(), validate(data))
        _check(code)
        self._handle = handle.value
        self.info = GameInfo()  # Brought up to date by restart(), step() and restore()
        self._update()

    @classmethod
    def from_file(cls, path, seed=None):
        return cls(Path(path).read_text(encoding="utf-8"), seed)

    def _update(self):
        _check(self._lib.geai_game_info(self._handle, byref(self.info)))
        return self.info

    def hot_reload(self, blueprint):
        """Compiles and hot-reloads a new blueprint into this running game, preserving live state."""
        data = _blueprint_bytes(blueprint)
        size = 16384
        diag_buf = ctypes.create_string_buffer(size)
        diag_size = c_size_t()
        code = self._lib.geai_game_hot_reload(self._handle, data, len(data), diag_buf, size, byref(diag_size))
        if code == INVALID_BLUEPRINT:
            if diag_buf.value and diag_size.value <= size:
                diag = json.loads(diag_buf.value.decode("utf-8"))
            else:
                diag = validate(data)
            raise BlueprintError(last_error(), diag)
        _check(code)
        self._update()
        if diag_size.value > size:
            # Diagnostics (e.g. many warnings) exceeded the initial buffer; fetch full diagnostics via _read_text.
            return validate(data)
        return json.loads(diag_buf.value.decode("utf-8")) if diag_buf.value else {"ok": True}

    def restart(self):
        _check(self._lib.geai_game_restart(self._handle))
        return self._update()

    def load_level(self, level_index):
        """Loads a level by 0-based index, keeping lives and variables."""
        _check(self._lib.geai_game_load_level(self._handle, level_index))
        return self._update()

    def step(self, buttons=0, ticks=1, pointer=(0.0, 0.0), buttons2=0):
        """Plays with the same input for a number of ticks (60 per second). Stops when the game ends.
        buttons2 are those of the second player, in games for two."""
        _check(self._lib.geai_game_step(self._handle, ticks, buttons | buttons2 << 16, pointer[0], pointer[1], byref(self.info)))
        return self.info

    def variable(self, name):
        value = c_int32()
        _check(self._lib.geai_game_variable(self._handle, name.encode("utf-8"), byref(value)))
        return value.value

    def set_variable(self, name, value):
        """Sets one of the blueprint's declared variables (and its level-start value)."""
        _check(self._lib.geai_game_set_variable(self._handle, name.encode("utf-8"), value))

    def poll_audio_pcm(self, frame_count=735, buffer=None):
        """Renders frame_count stereo 44.1 kHz int16 PCM frames (frame_count * 4 bytes)."""
        if isinstance(frame_count, bool) or not isinstance(frame_count, int):
            raise ValueError("frame_count must be an integer")
        if not (0 <= frame_count <= _MAX_AUDIO_FRAMES):
            raise ValueError(f"frame_count must be in 0..{_MAX_AUDIO_FRAMES}, got {frame_count}")
        byte_len = frame_count * 4
        if buffer is None:
            buffer = bytearray(byte_len)
        elif len(buffer) < byte_len:
            raise ValueError(f"buffer must be at least {byte_len} bytes for {frame_count} stereo frames")
        if frame_count > 0:
            view = (c_int16 * (frame_count * 2)).from_buffer(buffer)
            _check(self._lib.geai_game_poll_audio_pcm(self._handle, view, frame_count))
        return buffer

    def observe_text(self, radius=0.0, max_things=0):
        """The state as compact JSON, e.g. for a language model. See geai_game_observe_json()."""
        return _read_text(lambda *buffer: self._lib.geai_game_observe_json(self._handle, radius, max_things, *buffer))

    def observe(self, radius=0.0, max_things=0):
        return json.loads(self.observe_text(radius, max_things))

    def render(self, width, height, buffer=None):
        """RGB bytes, row by row from the top. Pass a bytearray of the right size to use it again."""
        if isinstance(width, bool) or isinstance(height, bool) or not isinstance(width, int) or not isinstance(height, int):
            raise ValueError("width and height must be integers")
        if not (0 < width <= _MAX_RENDER_DIM) or not (0 < height <= _MAX_RENDER_DIM):
            raise ValueError(f"width and height must be in 1..{_MAX_RENDER_DIM}, got ({width}, {height})")
        required = width * height * 3
        if buffer is None:
            buffer = bytearray(required)
        elif len(buffer) < required:
            raise ValueError(f"buffer must be at least {required} bytes for {width}x{height} RGB")
        view = (c_uint8 * len(buffer)).from_buffer(buffer)
        _check(self._lib.geai_game_render(self._handle, width, height, view, len(buffer)))
        return buffer

    def pixel_to_world(self, width, height, x, y):
        """World position of a point in a picture made by render(), for the pointer of step()."""
        out_x, out_y = c_float(), c_float()
        _check(self._lib.geai_game_pixel_to_world(self._handle, width, height, x, y, byref(out_x), byref(out_y)))
        return out_x.value, out_y.value

    def save(self, slot=0):
        _check(self._lib.geai_game_snapshot_save(self._handle, slot))

    def restore(self, slot=0):
        _check(self._lib.geai_game_snapshot_restore(self._handle, slot))
        return self._update()

    @property
    def state_hash(self):
        return self._lib.geai_game_state_hash(self._handle)

    def playtest(self, **config):
        """Lets the engine test the game by itself, which can take a while. Takes the members of
        PlaytestConfig and returns the report as a dict."""
        _check(self._lib.geai_game_playtest(self._handle, byref(PlaytestConfig(**config)), None))
        return json.loads(_read_text(lambda *buffer: self._lib.geai_game_playtest_json(self._handle, *buffer)))


def api_version():
    """Returns the native C ABI version integer (4 for v4.0)."""
    return int(load().geai_api_version())


def step_world_batch(worlds, dt=1.0 / 60.0, substeps=1):
    """Steps a list of World instances in parallel across the C++ JobSystem in one native call."""
    n = len(worlds)
    if n == 0:
        return
    arr = (_World * n)(*(w._handle for w in worlds))
    _check(load().geai_world_step_batch(arr, n, dt, substeps))


def step_game_batch(games, buttons=None, ticks=1):
    """Steps a list of Game instances in parallel across the C++ JobSystem in one native call."""
    n = len(games)
    if n == 0:
        return
    g_arr = (_Game * n)(*(g._handle for g in games))
    b_arr = None
    if buttons is not None:
        if len(buttons) != n:
            raise ValueError(f"buttons length ({len(buttons)}) must match games length ({n})")
        b_arr = (c_uint32 * n)(*buttons)
    _check(load().geai_game_step_batch(g_arr, b_arr, n, ticks))


# ============================================================================
# CLI Agent & Persistent JSON-RPC Daemon Clients (v10.5.0 / ABI v5.5, stdlib only)
# ============================================================================

def _find_agent_exe():
    if os.environ.get("GEAI_AGENT"):
        return Path(os.environ["GEAI_AGENT"]).resolve()
    name = "geai_agent.exe" if os.name == "nt" else "geai_agent"
    here = Path(__file__).resolve().parent
    if (here / name).exists():
        return here / name
    found = list((here.parents[1] / "build").glob(f"**/{name}"))
    if not found:
        raise FileNotFoundError(f"{name} not found. Build the engine first, or set GEAI_AGENT to the executable.")
    return max(found, key=lambda path: path.stat().st_mtime)


def _try_parse_json(text):
    stripped = text.strip()
    if not stripped or stripped[0] not in "{[":
        return None
    try:
        return json.loads(stripped)
    except ValueError:
        return None


class AgentClient:
    """Zero-dependency subprocess wrapper for `geai_agent` CLI commands (v10.5.0 / ABI v5.5)."""

    def __init__(self, agent_path=None, cwd=None, timeout=60.0):
        self.agent_path = str(agent_path) if agent_path is not None else str(_find_agent_exe())
        self.cwd = str(cwd) if cwd is not None else None
        self.timeout = timeout

    def run(self, args, timeout=None):
        """Runs `geai_agent` with the given argument list and returns a result dict."""
        cmd = [self.agent_path, *(str(a) for a in args)]
        proc = subprocess.run(
            cmd,
            cwd=self.cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=self.timeout if timeout is None else timeout,
            check=False,
        )
        return {
            "exit_code": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "json": _try_parse_json(proc.stdout),
        }

    def capabilities(self):
        return self.run(["capabilities"])

    def module_run(
        self,
        dlls,
        *,
        ticks=None,
        frames=None,
        width=None,
        height=None,
        debug=False,
        shader=None,
        style=None,
        verify_determinism=False,
        verify_snapshot=False,
        fuzz_ticks=None,
        seed=None,
        pak=None,
        profile=False,
        trace=None,
        trace_out=None,
        som=False,
        som_json=None,
        multi_cam=False,
        debug_view=None,
        window=False,
        context_window=False,
        record_inputs=None,
        replay_inputs=None,
        export_wav=None,
        out=None,
    ):
        dll_list = [dlls] if isinstance(dlls, (str, os.PathLike)) else list(dlls)
        if not dll_list:
            raise ValueError("At least one DLL path is required")
        args = ["module-run", *(str(d) for d in dll_list)]
        if ticks is not None:
            args += ["--ticks", str(ticks)]
        if frames is not None:
            args += ["--frames", str(frames)]
        if width is not None:
            args += ["--width", str(width)]
        if height is not None:
            args += ["--height", str(height)]
        if debug:
            args.append("--debug")
        if shader is not None:
            args += ["--shader", str(shader)]
        if style is not None:
            args += ["--style", str(style)]
        if verify_determinism:
            args.append("--verify-determinism")
        if verify_snapshot:
            args.append("--verify-snapshot")
        if fuzz_ticks is not None:
            args += ["--fuzz-ticks", str(fuzz_ticks)]
        if seed is not None:
            args += ["--seed", str(seed)]
        if pak is not None:
            args += ["--pak", str(pak)]
        if profile:
            args.append("--profile")
        if isinstance(trace, (str, os.PathLike)) and str(trace):
            args += ["--trace", str(trace)]
        if isinstance(trace_out, (str, os.PathLike)) and str(trace_out):
            args += ["--trace-out", str(trace_out)]
        if som:
            args.append("--som")
        if som_json is not None:
            args += ["--som-json", str(som_json)]
        if multi_cam:
            args.append("--multi-cam")
        if debug_view is not None:
            args += ["--debug-view", str(debug_view)]
        if window:
            args.append("--window")
        if context_window:
            args.append("--context-window")
        if record_inputs is not None:
            args += ["--record-inputs", str(record_inputs)]
        if replay_inputs is not None:
            args += ["--replay-inputs", str(replay_inputs)]
        if export_wav is not None:
            args += ["--export-wav", str(export_wav)]
        if out is not None:
            args += ["--out", str(out)]
        return self.run(args)

    def qa_gate(self, dll_path, manifests, scenario, *, style=None, out=None, repo_root=None):
        args = [
            "qa-gate",
            str(dll_path),
            "--manifests",
            str(manifests),
            "--scenario",
            str(scenario),
        ]
        if style is not None:
            args += ["--style", str(style)]
        if out is not None:
            args += ["--out", str(out)]
        if repo_root is not None:
            args += ["--repo-root", str(repo_root)]
        return self.run(args)

    def playtest_bot(
        self,
        dll_path,
        *,
        persona="explorer",
        ticks=None,
        seed=None,
        visual_audit=False,
        style=None,
        out_heatmap=None,
    ):
        args = ["playtest-bot", str(dll_path), "--persona", str(persona)]
        if ticks is not None:
            args += ["--ticks", str(ticks)]
        if seed is not None:
            args += ["--seed", str(seed)]
        if visual_audit:
            args.append("--visual-audit")
        if style is not None:
            args += ["--style", str(style)]
        if out_heatmap is not None:
            args += ["--out", str(out_heatmap)]
        return self.run(args)

    def new_game(self, game_dir, *, name, template=None, style=None, is_3d=False):
        args = ["new-game", str(game_dir), "--name", str(name)]
        if template is not None:
            args += ["--template", str(template)]
        if style is not None:
            args += ["--style", str(style)]
        if is_3d:
            args.append("--3d")
        return self.run(args)

    def build_game(self, game_dir, *, config=None, engine_include=None):
        args = ["build-game", str(game_dir)]
        if config is not None:
            args += ["--config", str(config)]
        if engine_include is not None:
            args += ["--engine-include", str(engine_include)]
        return self.run(args)

    def scaffold(
        self,
        game_dir,
        system_name,
        *,
        phase,
        owner,
        is_3d=False,
        with_shader=False,
    ):
        args = [
            "scaffold",
            str(game_dir),
            str(system_name),
            "--phase",
            str(phase),
            "--owner",
            str(owner),
        ]
        if is_3d:
            args.append("--3d")
        if with_shader:
            args.append("--with-shader")
        return self.run(args)

    def style_init(self, out_path, *, preset="tactical_clean"):
        return self.run(["style-init", str(out_path), "--preset", str(preset)])

    def asset_gen(
        self,
        out_path,
        *,
        kind="hd_hero",
        vector_json=None,
        size=None,
        style=None,
        seed=None,
    ):
        args = ["asset-gen", str(out_path), "--kind", str(kind)]
        if vector_json is not None:
            args += ["--vector-json", str(vector_json)]
        if size is not None:
            args += ["--size", str(size)]
        if style is not None:
            args += ["--style", str(style)]
        if seed is not None:
            args += ["--seed", str(seed)]
        return self.run(args)

    def asset_cook(
        self,
        in_path,
        out_path,
        *,
        tolerance=None,
        no_remove_bg=False,
        no_crop=False,
        width=None,
        height=None,
        pixel_art=False,
    ):
        args = ["asset-cook", str(in_path), str(out_path)]
        if tolerance is not None:
            args += ["--tolerance", str(tolerance)]
        if no_remove_bg:
            args.append("--no-remove-bg")
        if no_crop:
            args.append("--no-crop")
        if width is not None:
            args += ["--width", str(width)]
        if height is not None:
            args += ["--height", str(height)]
        if pixel_art:
            args.append("--pixel-art")
        return self.run(args)

    def verify_conflicts(self, manifest_dir, *, check_files=False, repo_root=None, mermaid=False):
        args = ["verify-conflicts", str(manifest_dir)]
        if check_files:
            args.append("--check-files")
        if repo_root is not None:
            args += ["--repo-root", str(repo_root)]
        if mermaid:
            args.append("--mermaid")
        return self.run(args)

    def package(self, dll_path, out_dir, *, assets=None, name=None):
        args = ["package", str(dll_path), "--out", str(out_dir)]
        if assets is not None:
            args += ["--assets", str(assets)]
        if name is not None:
            args += ["--name", str(name)]
        return self.run(args)

    def asset_cook_3d(self, in_glb, out_dir):
        return self.run(["asset-cook-3d", str(in_glb), "--out", str(out_dir)])

    def asset_gen_3d(
        self,
        out_path,
        *,
        kind="crate",
        color=None,
        scale=None,
        metallic=None,
        roughness=None,
        mesh_json=None,
        preview_out=None,
    ):
        args = ["asset-gen-3d", str(out_path), "--kind", str(kind)]
        if color is not None:
            args += ["--color", str(color)]
        if scale is not None:
            args += ["--scale", str(scale)]
        if metallic is not None:
            args += ["--metallic", str(metallic)]
        if roughness is not None:
            args += ["--roughness", str(roughness)]
        if mesh_json is not None:
            args += ["--mesh-json", str(mesh_json)]
        if preview_out is not None:
            args += ["--preview-out", str(preview_out)]
        return self.run(args)

    def sfx_gen(
        self,
        out_path,
        *,
        kind="laser",
        duration=None,
        seed=None,
    ):
        args = ["sfx-gen", str(out_path), "--kind", str(kind)]
        if duration is not None:
            args += ["--duration", str(duration)]
        if seed is not None:
            args += ["--seed", str(seed)]
        return self.run(args)

    def asset_verify(self, manifest_path, *, repo_root=None):
        args = ["asset-verify", str(manifest_path)]
        if repo_root is not None:
            args += ["--repo-root", str(repo_root)]
        return self.run(args)

    def audit_visual(self, image_path, *, frames=None, style=None):
        args = ["audit-visual", str(image_path)]
        if frames is not None:
            args += ["--frames", str(frames)]
        if style is not None:
            args += ["--style", str(style)]
        return self.run(args)

    def scene_validate(self, scene_path):
        return self.run(["scene-validate", str(scene_path)])

    def scene_patch(self, scene_path, patch_path, *, out=None):
        args = ["scene-patch", str(scene_path), str(patch_path)]
        if out is not None:
            args += ["--out", str(out)]
        return self.run(args)

    def input_validate(self, input_map_path):
        return self.run(["input-validate", str(input_map_path)])

    def level_validate(self, level_path):
        return self.run(["level-validate", str(level_path)])

    def level3d_validate(self, level3d_path):
        return self.run(["level3d-validate", str(level3d_path)])

    def level3d_preview(
        self,
        level3d_path,
        out_path,
        *,
        multi_cam=False,
        som=False,
        width=None,
        height=None,
        audit_visual=False,
    ):
        args = ["level3d-preview", str(level3d_path), "--out", str(out_path)]
        if multi_cam:
            args.append("--multi-cam")
        if som:
            args.append("--som")
        if width is not None:
            args += ["--width", str(width)]
        if height is not None:
            args += ["--height", str(height)]
        if audit_visual:
            args.append("--audit-visual")
        return self.run(args)

    def level3d_patch(self, level3d_path, patch_path, *, out=None):
        args = ["level3d-patch", str(level3d_path), str(patch_path)]
        if out is not None:
            args += ["--out", str(out)]
        return self.run(args)

    def test_scenario(self, dll_path, scenario_path):
        return self.run(["test-scenario", str(dll_path), str(scenario_path)])

    def context_dump(self, dlls, *, ticks=None):
        dll_list = [dlls] if isinstance(dlls, (str, os.PathLike)) else list(dlls)
        if not dll_list:
            raise ValueError("At least one DLL path is required")
        args = ["context-dump", *(str(d) for d in dll_list)]
        if ticks is not None:
            args += ["--ticks", str(ticks)]
        return self.run(args)

    def diff_png(self, a_path, b_path, *, out=None, threshold=None):
        args = ["diff-png", str(a_path), str(b_path)]
        if out is not None:
            args += ["--out", str(out)]
        if threshold is not None:
            args += ["--threshold", str(threshold)]
        return self.run(args)

    def inspect_dll(self, dll_path):
        return self.run(["inspect-dll", str(dll_path)])

    def benchmark(self, dlls, *, ticks=None, trace_out=None):
        dll_list = [dlls] if isinstance(dlls, (str, os.PathLike)) else list(dlls)
        if not dll_list:
            raise ValueError("At least one DLL path is required")
        args = ["benchmark", *(str(d) for d in dll_list)]
        if ticks is not None:
            args += ["--ticks", str(ticks)]
        if trace_out is not None:
            args += ["--trace-out", str(trace_out)]
        return self.run(args)

    def render_3d_demo(self, out_path=None, *, width=None, height=None, obj_path=None):
        args = ["render-3d-demo"]
        if out_path is not None:
            args += ["--out", str(out_path)]
        if width is not None:
            args += ["--width", str(width)]
        if height is not None:
            args += ["--height", str(height)]
        if obj_path is not None:
            args += ["--obj", str(obj_path)]
        return self.run(args)

    def check_shader(self, hlsl_path, *, entry=None, profile=None):
        args = ["check-shader", str(hlsl_path)]
        if entry is not None:
            args += ["--entry", str(entry)]
        if profile is not None:
            args += ["--profile", str(profile)]
        return self.run(args)


class DaemonClient:
    """Persistent newline-delimited JSON-RPC client for `geai_agent daemon` (stdlib only)."""

    def __init__(self, agent_path=None, cwd=None):
        self.agent_path = str(agent_path) if agent_path is not None else str(_find_agent_exe())
        self.cwd = str(cwd) if cwd is not None else None
        self._proc = None
        self._next_id = 1
        self._stderr_lines = deque(maxlen=256)
        self._stderr_thread = None

    @property
    def stderr(self):
        return "".join(self._stderr_lines)

    def _drain_stderr(self, pipe):
        try:
            for line in pipe:
                self._stderr_lines.append(line)
        except (OSError, ValueError):
            pass

    def start(self):
        if self._proc is not None and self._proc.poll() is None:
            return self
        if self._proc is not None:
            self.close()
        self._stderr_lines.clear()
        self._proc = subprocess.Popen(
            [self.agent_path, "daemon"],
            cwd=self.cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        if self._proc.stderr is not None:
            self._stderr_thread = threading.Thread(
                target=self._drain_stderr, args=(self._proc.stderr,), daemon=True
            )
            self._stderr_thread.start()
        return self

    def send(self, request):
        if self._proc is None or self._proc.poll() is not None:
            self.start()
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("geai_agent daemon failed to initialize stdio pipes")
        if "id" not in request or request["id"] is None:
            payload = {**request, "id": self._next_id}
            self._next_id += 1
        else:
            payload = request
        line = json.dumps(payload, separators=(",", ":"))
        self._proc.stdin.write(line + "\n")
        self._proc.stdin.flush()
        raw = self._proc.stdout.readline()
        if not raw:
            raise RuntimeError("geai_agent daemon closed stdout unexpectedly")
        return json.loads(raw)

    def ping(self):
        return self.send({"cmd": "ping"})

    def exec(self, subcommand, args=None, *, unwrap=True):
        if isinstance(subcommand, (list, tuple)):
            payload_args = [str(a) for a in subcommand]
        else:
            payload_args = [str(subcommand)]
        if args:
            payload_args.extend(str(a) for a in args)
        resp = self.send({"cmd": "exec", "args": payload_args})
        if unwrap and isinstance(resp, dict) and resp.get("ok") and isinstance(resp.get("result"), dict):
            return resp["result"]
        return resp

    def session_open(self, dll, *, width=None, height=None, pak=None, style=None, shader=None):
        req = {"cmd": "session_open", "dll": str(dll)}
        if width is not None:
            req["width"] = int(width)
        if height is not None:
            req["height"] = int(height)
        if pak is not None:
            req["pak"] = str(pak)
        if style is not None:
            req["style"] = str(style)
        if shader is not None:
            req["shader"] = str(shader)
        return self.send(req)

    def session_step(
        self,
        *,
        ticks=None,
        buttons=None,
        mouse_buttons=None,
        mouse_x=None,
        mouse_y=None,
        keys=None,
        mouse_dx=None,
        mouse_dy=None,
        gamepad_buttons=None,
        gamepad_lx=None,
        gamepad_ly=None,
        gamepad_rx=None,
        gamepad_ry=None,
        gamepad_lt=None,
        gamepad_rt=None,
        text=None,
    ):
        req = {"cmd": "session_step"}
        if ticks is not None:
            req["ticks"] = int(ticks)
        if buttons is not None:
            req["buttons"] = int(buttons)
        if mouse_buttons is not None:
            req["mouse_buttons"] = int(mouse_buttons)
        if mouse_x is not None:
            req["mouse_x"] = float(mouse_x)
        if mouse_y is not None:
            req["mouse_y"] = float(mouse_y)
        if keys is not None:
            req["keys"] = [int(k) for k in keys]
        if mouse_dx is not None:
            req["mouse_dx"] = float(mouse_dx)
        if mouse_dy is not None:
            req["mouse_dy"] = float(mouse_dy)
        if gamepad_buttons is not None:
            req["gamepad_buttons"] = int(gamepad_buttons)
        if gamepad_lx is not None:
            req["gamepad_lx"] = float(gamepad_lx)
        if gamepad_ly is not None:
            req["gamepad_ly"] = float(gamepad_ly)
        if gamepad_rx is not None:
            req["gamepad_rx"] = float(gamepad_rx)
        if gamepad_ry is not None:
            req["gamepad_ry"] = float(gamepad_ry)
        if gamepad_lt is not None:
            req["gamepad_lt"] = float(gamepad_lt)
        if gamepad_rt is not None:
            req["gamepad_rt"] = float(gamepad_rt)
        if text is not None:
            req["text"] = str(text)
        return self.send(req)

    def session_inspect(self):
        return self.send({"cmd": "session_inspect"})

    def session_screenshot(self, out_path, *, som=False, debug=False, multi_cam=False, debug_view=None):
        req = {"cmd": "session_screenshot", "out": str(out_path)}
        if som:
            req["som"] = True
        if debug:
            req["debug"] = True
        if multi_cam:
            req["multi_cam"] = True
        if debug_view is not None:
            req["debug_view"] = str(debug_view)
        return self.send(req)

    def session_snapshot_save(self):
        return self.send({"cmd": "session_snapshot_save"})

    def session_snapshot_restore(self):
        return self.send({"cmd": "session_snapshot_restore"})

    def session_close(self):
        return self.send({"cmd": "session_close"})

    def quit(self):
        try:
            return self.send({"cmd": "quit"})
        finally:
            self.close()

    def close(self):
        if self._proc is None:
            return
        proc, self._proc = self._proc, None
        stderr_thread, self._stderr_thread = self._stderr_thread, None
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.0)
        for pipe in (proc.stdout, proc.stderr):
            try:
                if pipe is not None and not pipe.closed:
                    pipe.close()
            except (OSError, ValueError):
                pass
        if stderr_thread is not None and stderr_thread is not threading.current_thread():
            stderr_thread.join(timeout=1.0)

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        self.close()

