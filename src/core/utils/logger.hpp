#pragma once

// Log levels: DEBUG=0  INFO=1  WARN=2  ERROR=3
// Enable by compiling with -DENABLE_LOGGING and optionally -DLOG_LEVEL=<n> (default: INFO).

#ifdef ENABLE_LOGGING
    #include <print>

    #ifndef LOG_LEVEL
        #define LOG_LEVEL 1
    #endif

    #if LOG_LEVEL <= 0
        #define LOG_DEBUG(fmt, ...) std::println("[DEBUG] " fmt __VA_OPT__(, ) __VA_ARGS__)
    #else
        #define LOG_DEBUG(fmt, ...)                                                                \
            do                                                                                     \
            {                                                                                      \
            } while (0)
    #endif

    #if LOG_LEVEL <= 1
        #define LOG_INFO(fmt, ...) std::println("[INFO]  " fmt __VA_OPT__(, ) __VA_ARGS__)
    #else
        #define LOG_INFO(fmt, ...)                                                                 \
            do                                                                                     \
            {                                                                                      \
            } while (0)
    #endif

    #if LOG_LEVEL <= 2
        #define LOG_WARN(fmt, ...) std::println("[WARN]  " fmt __VA_OPT__(, ) __VA_ARGS__)
    #else
        #define LOG_WARN(fmt, ...)                                                                 \
            do                                                                                     \
            {                                                                                      \
            } while (0)
    #endif

    #if LOG_LEVEL <= 3
        #define LOG_ERROR(fmt, ...) std::println("[ERROR] " fmt __VA_OPT__(, ) __VA_ARGS__)
    #else
        #define LOG_ERROR(fmt, ...)                                                                \
            do                                                                                     \
            {                                                                                      \
            } while (0)
    #endif

#else // !ENABLE_LOGGING
    #define LOG_DEBUG(fmt, ...)                                                                    \
        do                                                                                         \
        {                                                                                          \
        } while (0)
    #define LOG_INFO(fmt, ...)                                                                     \
        do                                                                                         \
        {                                                                                          \
        } while (0)
    #define LOG_WARN(fmt, ...)                                                                     \
        do                                                                                         \
        {                                                                                          \
        } while (0)
    #define LOG_ERROR(fmt, ...)                                                                    \
        do                                                                                         \
        {                                                                                          \
        } while (0)
#endif
