#pragma once

#if defined(_WIN32)
#  if defined(JARVIS_NATIVE_BUILD)
#    define JARVIS_NATIVE_API __declspec(dllexport)
#  else
#    define JARVIS_NATIVE_API __declspec(dllimport)
#  endif
#else
#  define JARVIS_NATIVE_API __attribute__((visibility("default")))
#endif
