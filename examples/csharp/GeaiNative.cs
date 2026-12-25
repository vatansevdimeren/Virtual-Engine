// GameEngineForAI — Complete .NET / Unity / Godot C# P/Invoke bindings for geai.dll
// Matches engine/include/geai/engine_api.h (C11 ABI, x64 / Cdecl, zero third-party dependencies).

using System;
using System.Runtime.InteropServices;
using System.Text;

namespace GameEngineForAI
{
    public enum GeaiResult : int
    {
        Ok = 0,
        ErrInvalidArg = -1,
        ErrOutOfMemory = -2,
        ErrBufferTooSmall = -3,
        ErrInvalidSlot = -4,
        ErrIoFailed = -5,
        ErrCapacity = -6,
        ErrNotFound = -7,
        ErrInvalidBlueprint = -8,
    }

    public enum GeaiEntityTag : uint
    {
        None = 0,
        Player = 1,
        Enemy = 2,
        Wall = 3,
        Projectile = 4,
        Hazard = 5,
        Goal = 6,
    }

    [Flags]
    public enum GeaiEntityFlag : uint
    {
        None = 0,
        Static = 1,
        Active = 2,
    }

    public enum GeaiGameStatus : uint
    {
        Playing = 0,
        Won = 1,
        Lost = 2,
    }

    [Flags]
    public enum GeaiButton : uint
    {
        None = 0,
        Left = 1,
        Right = 2,
        Up = 4,
        Down = 8,
        Jump = 16,
        Fire = 32,
        Action = 64,
        Mouse = 128,
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct GeaiWorldConfig
    {
        public uint MaxEntities;
        public ulong RngSeed;
        public float BoundsMinX;
        public float BoundsMinY;
        public float BoundsMaxX;
        public float BoundsMaxY;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct GeaiEntityDesc
    {
        public float PosX;
        public float PosY;
        public float VelX;
        public float VelY;
        public float HalfW;
        public float HalfH;
        public uint Tag;
        public byte IsStatic;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct GeaiRenderConfig
    {
        public uint Width;
        public uint Height;
        public float ViewMinX;
        public float ViewMinY;
        public float ViewMaxX;
        public float ViewMaxY;
        public byte DrawVelocities;
        public byte DrawCollisions;
        public byte DrawGrid;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct GeaiEntityState
    {
        public ulong Id;
        public float PosX;
        public float PosY;
        public float VelX;
        public float VelY;
        public float HalfW;
        public float HalfH;
        public float InvMass;
        public float Restitution;
        public uint Tag;
        public uint Flags;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct GeaiRayHit
    {
        public ulong Entity;
        public float PointX;
        public float PointY;
        public float NormalX;
        public float NormalY;
        public float Distance;
        public uint Reserved;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct GeaiCollision
    {
        public ulong EntityA;
        public ulong EntityB;
        public float NormalX;
        public float NormalY;
        public float PointX;
        public float PointY;
        public float Penetration;
        public float Impulse;
        public ulong Tick;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct GeaiGameInfo
    {
        public ulong Tick;
        public uint Status;
        public uint Level;
        public uint LevelCount;
        public uint LevelTick;
        public int Lives;
        public uint LivesLost;
        public uint EntityCount;
        public uint Dropped;
        public ulong PlayerId;
        public float PlayerX;
        public float PlayerY;
        public float PlayerVelX;
        public float PlayerVelY;
        public float PlayerHalfW;
        public float PlayerHalfH;
        public int PlayerHealth;
        public uint PlayerOnGround;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct GeaiPlaytestConfig
    {
        public uint IdleTicks;
        public uint RandomTicks;
        public uint SearchTicksPerLevel;
        public uint Reserved;
        public ulong MaxSnapshotBytes;
        public ulong Seed;
    }

    public static class GeaiNative
    {
        public const string LibraryName = "geai.dll";
        public const uint MaxSnapshotSlots = 16;
        public const uint AllTags = 0xFFFFFFFFu;

        public static uint TagBit(GeaiEntityTag tag) => 1u << (int)tag;
        public static uint SecondPlayer(GeaiButton buttons) => ((uint)buttons) << 16;

        // ====================================================================
        // Error reporting
        // ====================================================================

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr geai_last_error();

        public static string GetLastError()
        {
            IntPtr ptr = geai_last_error();
            return ptr == IntPtr.Zero ? string.Empty : Marshal.PtrToStringUTF8(ptr) ?? string.Empty;
        }

        // ====================================================================
        // GeaiWorld (bare deterministic 2D physics world)
        // ====================================================================

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr geai_world_create(IntPtr config);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern IntPtr geai_world_create(in GeaiWorldConfig config);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern void geai_world_destroy(IntPtr world);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern ulong geai_spawn_entity(IntPtr world, in GeaiEntityDesc desc);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_destroy_entity(IntPtr world, ulong entityId);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_get_entity(IntPtr world, ulong entityId, out GeaiEntityState outState);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_set_entity_position(IntPtr world, ulong entityId, float x, float y);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_set_entity_velocity(IntPtr world, ulong entityId, float x, float y);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_add_entity_velocity(IntPtr world, ulong entityId, float x, float y);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_add_entity_impulse(IntPtr world, ulong entityId, float x, float y);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_set_entity_active(IntPtr world, ulong entityId, byte active);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_list_entities(
            IntPtr world,
            uint tag,
            uint offset,
            [Out] ulong[]? outIds,
            uint capacity,
            out uint outTotal);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_raycast(
            IntPtr world,
            float originX,
            float originY,
            float dirX,
            float dirY,
            float maxDistance,
            uint tagMask,
            ulong ignoreEntity,
            out GeaiRayHit outHit);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_query_box(
            IntPtr world,
            float minX,
            float minY,
            float maxX,
            float maxY,
            uint tagMask,
            ulong ignoreEntity,
            [Out] ulong[]? outIds,
            uint capacity,
            out uint outTotal);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_step(IntPtr world, uint numSteps, float dt);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_list_collisions(
            IntPtr world,
            uint offset,
            [Out] GeaiCollision[]? outCollisions,
            uint capacity,
            out uint outTotal);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_snapshot_save(IntPtr world, uint slot);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_snapshot_restore(IntPtr world, uint slot);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern ulong geai_state_hash(IntPtr world);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern ulong geai_world_tick(IntPtr world);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern uint geai_world_entity_count(IntPtr world);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_observe_json(
            IntPtr world,
            [Out] byte[]? outBuffer,
            nuint bufferSize,
            out nuint outWritten);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_render_ppm(
            IntPtr world,
            IntPtr config,
            [MarshalAs(UnmanagedType.LPUTF8Str)] string filePath);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_render_ppm(
            IntPtr world,
            in GeaiRenderConfig config,
            [MarshalAs(UnmanagedType.LPUTF8Str)] string filePath);

        // ====================================================================
        // Blueprint docs & validation
        // ====================================================================

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_blueprint_validate(
            byte[] json,
            nuint jsonSize,
            out uint outErrors,
            [Out] byte[]? outBuffer,
            nuint bufferSize,
            out nuint outWritten);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_blueprint_reference(
            [Out] byte[]? outBuffer,
            nuint bufferSize,
            out nuint outWritten);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_blueprint_example(
            [Out] byte[]? outBuffer,
            nuint bufferSize,
            out nuint outWritten);

        // ====================================================================
        // GeaiGame (full blueprint runtime + hot-reload + audio + rendering)
        // ====================================================================

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_game_create(
            byte[] json,
            nuint jsonSize,
            out IntPtr outGame,
            [Out] byte[]? diagnosticsBuffer,
            nuint diagnosticsBufferSize,
            out nuint outDiagnosticsSize);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern void geai_game_destroy(IntPtr game);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_game_hot_reload(
            IntPtr game,
            byte[] json,
            nuint jsonSize,
            [Out] byte[]? diagnosticsBuffer,
            nuint diagnosticsBufferSize,
            out nuint outDiagnosticsSize);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_game_restart(IntPtr game);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_game_load_level(IntPtr game, uint levelIndex);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_game_step(
            IntPtr game,
            uint numTicks,
            uint buttons,
            float pointerX,
            float pointerY,
            out GeaiGameInfo outInfo);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_game_info(IntPtr game, out GeaiGameInfo outInfo);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_game_variable(
            IntPtr game,
            [MarshalAs(UnmanagedType.LPUTF8Str)] string name,
            out int outValue);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_game_set_variable(
            IntPtr game,
            [MarshalAs(UnmanagedType.LPUTF8Str)] string name,
            int value);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_game_poll_audio_pcm(
            IntPtr game,
            [Out] short[] outStereoPcm,
            uint frameCount);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern ulong geai_game_state_hash(IntPtr game);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_game_observe_json(
            IntPtr game,
            float radius,
            uint maxThings,
            [Out] byte[]? outBuffer,
            nuint bufferSize,
            out nuint outWritten);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_game_render(
            IntPtr game,
            uint width,
            uint height,
            [Out] byte[] outRgb,
            nuint bufferSize);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_game_pixel_to_world(
            IntPtr game,
            uint width,
            uint height,
            float pixelX,
            float pixelY,
            out float outX,
            out float outY);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_game_snapshot_save(IntPtr game, uint slot);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_game_snapshot_restore(IntPtr game, uint slot);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_game_playtest(
            IntPtr game,
            IntPtr config,
            out uint outErrors);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_game_playtest(
            IntPtr game,
            in GeaiPlaytestConfig config,
            out uint outErrors);

        [DllImport(LibraryName, CallingConvention = CallingConvention.Cdecl)]
        public static extern GeaiResult geai_game_playtest_json(
            IntPtr game,
            [Out] byte[]? outBuffer,
            nuint bufferSize,
            out nuint outWritten);

        // ====================================================================
        // Managed UTF-8 Text Helpers
        // ====================================================================

        public delegate GeaiResult TextQueryDelegate(byte[]? buffer, nuint size, out nuint written);

        public static string ReadUtf8(TextQueryDelegate query)
        {
            GeaiResult res = query(null, 0, out nuint needed);
            if (res == GeaiResult.Ok)
            {
                return string.Empty;
            }
            if (res != GeaiResult.ErrBufferTooSmall)
            {
                throw new InvalidOperationException($"GEAI call failed ({res}): {GetLastError()}");
            }
            byte[] buf = new byte[(int)needed];
            res = query(buf, (nuint)buf.Length, out nuint written);
            if (res != GeaiResult.Ok)
            {
                throw new InvalidOperationException($"GEAI call failed ({res}): {GetLastError()}");
            }
            return Encoding.UTF8.GetString(buf, 0, (int)written);
        }

        public static string GetBlueprintReference() =>
            ReadUtf8((byte[]? buf, nuint size, out nuint written) => geai_blueprint_reference(buf, size, out written));

        public static string GetBlueprintExample() =>
            ReadUtf8((byte[]? buf, nuint size, out nuint written) => geai_blueprint_example(buf, size, out written));
    }

    /// <summary>Safe IDisposable wrapper around a native GeaiGame* handle.</summary>
    public sealed class GeaiGameHandle : IDisposable
    {
        private IntPtr _handle;

        public IntPtr DangerousHandle => _handle;

        public GeaiGameHandle(string blueprintJson)
        {
            byte[] bytes = Encoding.UTF8.GetBytes(blueprintJson);
            GeaiResult res = GeaiNative.geai_game_create(bytes, (nuint)bytes.Length, out _handle, null, 0, out _);
            if (res != GeaiResult.Ok || _handle == IntPtr.Zero)
            {
                throw new InvalidOperationException($"geai_game_create failed ({res}): {GeaiNative.GetLastError()}");
            }
        }

        public GeaiGameInfo Step(uint ticks = 1, GeaiButton buttons = GeaiButton.None, float pointerX = 0f, float pointerY = 0f)
        {
            Check(GeaiNative.geai_game_step(_handle, ticks, (uint)buttons, pointerX, pointerY, out GeaiGameInfo info));
            return info;
        }

        public void HotReload(string blueprintJson)
        {
            byte[] bytes = Encoding.UTF8.GetBytes(blueprintJson);
            Check(GeaiNative.geai_game_hot_reload(_handle, bytes, (nuint)bytes.Length, null, 0, out _));
        }

        public void LoadLevel(uint levelIndex) => Check(GeaiNative.geai_game_load_level(_handle, levelIndex));

        public void SetVariable(string name, int value) => Check(GeaiNative.geai_game_set_variable(_handle, name, value));

        public int GetVariable(string name)
        {
            Check(GeaiNative.geai_game_variable(_handle, name, out int value));
            return value;
        }

        public short[] PollAudioPcm(uint frameCount = 735)
        {
            short[] pcm = new short[frameCount * 2];
            Check(GeaiNative.geai_game_poll_audio_pcm(_handle, pcm, frameCount));
            return pcm;
        }

        public string ObserveJson(float radius = 0f, uint maxThings = 0) =>
            GeaiNative.ReadUtf8((byte[]? buf, nuint size, out nuint written) =>
                GeaiNative.geai_game_observe_json(_handle, radius, maxThings, buf, size, out written));

        public byte[] RenderRgb24(uint width, uint height)
        {
            byte[] rgb = new byte[width * height * 3];
            Check(GeaiNative.geai_game_render(_handle, width, height, rgb, (nuint)rgb.Length));
            return rgb;
        }

        public ulong StateHash => GeaiNative.geai_game_state_hash(_handle);

        private static void Check(GeaiResult res)
        {
            if (res != GeaiResult.Ok)
            {
                throw new InvalidOperationException($"GEAI call failed ({res}): {GeaiNative.GetLastError()}");
            }
        }

        public void Dispose()
        {
            if (_handle != IntPtr.Zero)
            {
                GeaiNative.geai_game_destroy(_handle);
                _handle = IntPtr.Zero;
            }
            GC.SuppressFinalize(this);
        }

        ~GeaiGameHandle() => Dispose();
    }
}
