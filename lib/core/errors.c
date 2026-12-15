#include "errors.h"

#include "logBuffer.h" // for log_buffer_append_f, log_buffer_on

#include <pthread.h> // for pthread_mutex_t, pthread_mutex_lock, pthread_mutex_unlock
#include <signal.h>  // for raise, SIGTERM
#include <stdarg.h>  // for va_copy, va_end, va_list, va_start

// Default values for log levels.
int _global_log_level = 3;
int __enable_syslog = 1;
enum ReturnCode __status_code = CLEAN_EXIT;

static pthread_mutex_t status_mutex = PTHREAD_MUTEX_INITIALIZER;

void internal_logging_f(int log, const char* format, ...) {
    va_list args;
    va_start(args, format);
    if (__enable_syslog == 1) {
        va_list copy;
        va_copy(copy, args);
        vsyslog(log, format, copy);
        va_end(copy);
    }
    if (__enable_syslog != 1 || log_buffer_on()) {
        char log_buf[MAX_LOG_MSG_LEN];
        (void)vsnprintf(log_buf, sizeof(log_buf), format, args);
        if (__enable_syslog != 1)
            fprintf(stderr, "%s: %s\n", get_log_level_string(log), log_buf);
        log_buffer_append_f(log, log_buf);
    }
    va_end(args);
}

// Starts kotekan shutdown and sets a status code.
// If multiple calls to exit_kotekan are made, the one with the highest
// priority will be used.
void exit_kotekan(enum ReturnCode code) {
    pthread_mutex_lock(&status_mutex);
    if (return_code_priority(code) >= return_code_priority(__status_code)) {
        __status_code = code;
    }
    pthread_mutex_unlock(&status_mutex);
    raise(SIGTERM);
}

enum ReturnCode get_exit_code() {
    pthread_mutex_lock(&status_mutex);
    enum ReturnCode code = __status_code;
    pthread_mutex_unlock(&status_mutex);
    return code;
}

// Return log level as string
const char* get_log_level_string(int log) {
    switch (log) {
        case LOG_EMERG:
            return "EMERGENCY";
        case LOG_ALERT:
            return "ALERT";
        case LOG_CRIT:
            return "CRITICAL";
        case LOG_ERR:
            return "ERROR";
        case LOG_WARNING:
            return "WARNING";
        case LOG_NOTICE:
            return "NOTICE";
        case LOG_INFO:
            return "INFO";
        case LOG_DEBUG:
            return "DEBUG";
        default:
            return "(unknown log level)";
    }
}

// Return error code as string
char* get_exit_code_string(enum ReturnCode code) {

    switch (code) {
        case CLEAN_EXIT:
            return "CLEAN_EXIT";
        case FATAL_ERROR:
            return "FATAL_ERROR";
        case TEST_PASSED:
            return "TEST_PASSED";
        case TEST_FAILED:
            return "TEST_FAILED";
        default:
            return "INVALID_CODE";
    }
}
