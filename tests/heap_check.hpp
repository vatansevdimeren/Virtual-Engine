#pragma once

#if defined(_MSC_VER) && defined(_DEBUG) && !defined(__SANITIZE_ADDRESS__)
    #include <crtdbg.h>
    #include <initializer_list>

// Debug builds let the CRT list every heap block that is still allocated at exit; CTest treats that
// report ("Detected memory leaks!") as a failure. Including this file is enough.
namespace test {

struct HeapLeakCheck {
    HeapLeakCheck() {
        _CrtSetDbgFlag(_CrtSetDbgFlag(_CRTDBG_REPORT_FLAG) | _CRTDBG_LEAK_CHECK_DF);
        for (const int kind : {_CRT_WARN, _CRT_ERROR, _CRT_ASSERT}) {
            _CrtSetReportMode(kind, _CRTDBG_MODE_FILE);
            _CrtSetReportFile(kind, _CRTDBG_FILE_STDERR);
        }
    }
};
inline const HeapLeakCheck g_heap_leak_check{};

}  // namespace test
#endif
