/*****************************************
@file
@brief Class to get values from and update the running config
- Config
*****************************************/
#ifndef CONFIG_HPP
#define CONFIG_HPP

#include "kotekanLogging.hpp" // for ERROR_NON_OO, FATAL_ERROR_NON_OO

#include "fmt.hpp"  // for compile_string_to_view, fmt, format, format_string
#include "json.hpp" // for json

#include <assert.h>    // for assert
#include <cmath>       // for isinf, isnan
#include <complex>     // for complex  // IWYU pragma: keep
#include <cstdint>     // for int32_t
#include <cxxabi.h>    // for __cxa_demangle, abi
#include <exception>   // for exception
#include <limits>      // for numeric_limits
#include <list>        // for list
#include <map>         // for map
#include <regex>       // for regex, regex_match, cmatch, sregex_token_iterator
#include <set>         // for set
#include <stdexcept>   // for runtime_error
#include <stdlib.h>    // for free
#include <string>      // for basic_string, operator==, string, char_traits, allocator
#include <type_traits> // for is_arithmetic, is_integral, enable_if, is_same, conditional
#include <typeinfo>    // for type_info
#include <vector>      // for vector


namespace kotekan {

// Define a "large" type for every arithmetic type
template<typename Type>
using LargeType =
    typename std::conditional<std::is_integral<Type>::value,
                              // "long double" will have at least 64bits for the significant plus an
                              // additional sign bit, enough to hold both int64_t and uint64_t
                              // do not use "unsigned long long" to avoid unsigned(-1) ==
                              // unsigned_max issues
                              long double, double>::type;

// Convert types, with checking for overflows
template<typename Ret, typename Type>
Ret checked_conversion(const Type& value) {
    if (std::is_integral<Ret>::value) {
        if (std::is_unsigned<Ret>::value) {
            assert(value <= std::numeric_limits<Ret>::max());
        } else {
            assert(value >= std::numeric_limits<Ret>::min()
                   && value <= std::numeric_limits<Ret>::max());
        }
    } else {
        assert(std::isinf(value) || std::isnan(value)
               || std::fabs(value) <= std::numeric_limits<Ret>::max());
    }
    return value;
}

/**
 * @class Config
 * @brief Access the running config.
 *
 * Provides access to values from the running config and allows to update the
 * config.
 *
 * @author Andre Renard
 */
class Config {
public:
    Config();

    virtual ~Config();

    /**
     * @brief Get a config value for a simple arithmetic type.
     *
     * This function is used if the requested type T is arithmetic type (int or float/double type)
     * and the value in the config isn't an arithmetic value, then this function will
     * attempt to evaluate it as an arithmetic expression using other values
     * declared in the config, or any constants in the expression.
     *
     * @param base_path Path to the value in the config.
     * @param name      Name of the value.
     * @return  The requested value.
     */
    template<class T,
             typename std::enable_if<std::is_arithmetic<T>::value && !std::is_same<bool, T>::value,
                                     T>::type* = nullptr>
    T get(const std::string& base_path, const std::string& name) const {
        nlohmann::json json_value = get_value(base_path, name);
        try {
            return eval<T>(base_path, json_value);
        } catch (std::exception const& ex) {
            throw std::runtime_error(fmt::format(
                fmt("The value {:s} in path {:s} is not of type '{:s}' or doesn't exist: {:s}"),
                name, base_path, demangle<T>(), ex.what()));
        }
    }

    /**
     * @brief Get a config value for a non-arithmetic type (string, vector, bool, etc.)
     * @param base_path Path to the value in the config.
     * @param name      Name of the value.
     * @return  The requested value.
     */
    template<class T,
             typename std::enable_if<!std::is_arithmetic<T>::value || std::is_same<bool, T>::value,
                                     T>::type* = nullptr>
    T get(const std::string& base_path, const std::string& name) const {
        nlohmann::json json_value = get_value(base_path, name);
        T value;
        try {
            value = json_value.get<T>();
        } catch (std::exception const& ex) {
            throw std::runtime_error(fmt::format(
                fmt("The value {:s} in path {:s} is not of type '{:s}' or doesn't exist"), name,
                base_path, demangle<T>()));
        }

        return value;
    }

    /**
     * @brief Evaluate a JSON value (a number, or an arithmetic expression
     *        string) in the config scope given by @c base_path.
     *
     * Like @c get() for arithmetic types, but operates on a value that is
     * not directly addressable by a config path -- e.g. the elements of an
     * array value, inside which @c get() cannot evaluate expressions.
     * Variables in the expression are resolved with the usual config
     * scoping rules, relative to @c base_path.
     *
     * @param base_path Config scope used to resolve variables in the expression.
     * @param value     The JSON value to evaluate (a number or an expression string).
     * @return  The evaluated value.
     */
    template<class T,
             typename std::enable_if<std::is_arithmetic<T>::value && !std::is_same<bool, T>::value,
                                     T>::type* = nullptr>
    T eval(const std::string& base_path, const nlohmann::json& value) const {
        if (value.is_number())
            return checked_conversion<T>(value.get<LargeType<T>>());
        try {
            Config::configEval<T> evaluator(*this, base_path, value);
            return evaluator.compute_result();
        } catch (std::exception const& ex) {
            throw std::runtime_error(
                fmt::format(fmt("Failed to evaluate: '{:s}' with message: '{:s}' in path {:s}"),
                            value.dump(), ex.what(), base_path));
        }
    }

    /**
     * @brief Get a config value or return the default value.
     *
     * A value that is not set anywhere on the path returns @c default_value silently.
     * A value that is set but cannot be read as @c T is fatal: substituting the default
     * for a malformed entry would leave the pipeline running an unintended
     * configuration, which is worse than refusing to start.
     *
     * @param base_path     Path to the value in the config.
     * @param name          Name of the value.
     * @param default_value The default value.
     * @return  The value requested or the default value.
     */
    template<typename T>
    T get_default(const std::string& base_path, const std::string& name, T default_value) const;

    /**
     * @brief Checks if a value exists at the given location "base_path" + "name"
     *
     * @param base_path JSON pointer string were the value should be searched for.
     * @param name The name of the value (the key)
     * @return true if the key exists in the path, and false otherwise.
     */
    bool exists(const std::string& base_path, const std::string& name) const;

    /**
     * @brief Reads the config from a JSON file.
     *
     * @param file_name The file containing the JSON config.
     */
    void parse_file(const std::string& file_name);

    /**
     * @brief Updates the config with a new JSON string
     *
     * @param updates Json object with values to be replaced.
     */
    void update_config(nlohmann::json updates);

    // This function should be moved, it doesn't really belong here...
    int32_t num_links_per_gpu(const int32_t& gpu_id) const;

    /**
     * @brief Finds the value with key "name" starts looking at the
     * "base_pointer" location, and then works backwards up the config tree.
     *
     * @throws  std::runtime_error  If the value was not found.
     *
     * @param base_pointer  Contains a JSON pointer which points to the
     *                      stage's location in the config tree. i.e.
     *                      /vdif_cap/disk_write
     * @param name          The name of the property i.e. num_frequencies
     *
     * @return              The value that was found.
     **/
    nlohmann::json get_value(const std::string& base_pointer, const std::string& name) const;

    /**
     * @brief Finds all values with key "name". Searches the whole config tree.
     *
     * @note This should only be used by internal (core framework) systems.
     * Usage by normal stages risks unexpected side effects in the config
     * scoping logic.
     *
     * @param name  The name of the property i.e. num_frequencies
     *
     * @return      The values found or an empty list if nothing was found.
     **/
    std::vector<nlohmann::json> get_value(const std::string& name) const;

    /**
     * @brief Updates a config value at an existing config option
     *
     * Only accepts updates to known config locations, and should only be used
     * to update config within a stages' own @c unique_name path.
     *
     * @todo This currently will not update inherited config options.
     *       So any updatable config options must be given in the stage block.
     *       The way around this is likely to copy inherited, either on access or
     *       on update with this function.
     *
     * @todo Currently this will take any type that can translate to json,
     *       we should likely make this a bit more restrictive and/or require
     *       the update type matches the base value type already in the config.
     *
     * @param base_path The unique name of the stage, or "/" for the root stage
     * @param name The name of the value
     * @param value The value to assign to the json pointer formed by base_path/name
     */
    template<typename T>
    void update_value(const std::string& base_path, const std::string& name, const T& value);

#ifdef WITH_SSL
    /**
     * @brief Generate an MD5 hash of the config
     *
     * The HASH is based on the json string dump with no spaces or newlines
     *
     * Only available if OpenSSL was installed on a system,
     * so wrap any uses in @c #ifdef WITH_SSL
     *
     * @return The MD5sum as 32 char hex std::string
     */
    std::string get_md5sum() const;
    /// Use the same encoding for a snapshot including shared updates.
    static std::string get_md5sum(const nlohmann::json& snapshot);
#endif

    /**
     * @brief Returns the full json data structure (for internal framework use)
     * @warning This shouldn't be called outside of the core framework
     * @return A reference to the full JSON
     */
    const nlohmann::json& get_full_config_json() const;

    /**
     * @brief Dumps the config to INFO in JSON format.
     */
    void dump_config() const;

    /**
     * @brief Severity of the config-usage report logged at shutdown, and
     *        whether unused items are treated as an error.
     *
     * Selected from the top-level @c log_config_usage config value (see
     * @c parse_usage_report_level()).
     */
    enum class UsageReportLevel {
        off,   ///< Disabled (default): no tracking, no report.
        info,  ///< Track; log the summary at INFO.
        warn,  ///< Track; log the summary at WARN if any item was unused.
        error, ///< Track; log the summary at ERROR if any item was unused.
        fatal, ///< Track; fail kotekan (non-zero exit) if any item was unused.
    };

    /**
     * @brief Set the config-usage report level (and thereby enable or disable
     *        access tracking).
     *
     * Any level other than @c off records every leaf value returned by
     * @c get_value(), together with the base path (typically a stage's unique
     * name) that requested it. Branch (object) reads are not recorded; only
     * leaf values count as "used". @c log_access_summary() then reports which
     * items were and were not used, at the severity given here.
     *
     * Intended to be set once at startup, before any values are read, so the
     * summary covers all framework and stage accesses.
     */
    void set_usage_report_level(UsageReportLevel level);

    /**
     * @brief Parse a @c log_config_usage config value into a UsageReportLevel.
     *
     * Accepts a boolean (@c false -> off, @c true -> info) or a string
     * ("off"/"none", "info"/"true", "warn", "error", "fatal"/"fatal_error",
     * case-insensitive).
     *
     * @throws std::runtime_error on any other value.
     */
    static UsageReportLevel parse_usage_report_level(const nlohmann::json& value);

    /**
     * @brief Log a summary of which config leaf items were accessed and which
     *        were not, listing for each used item the base paths (stages) that
     *        accessed it.
     *
     * The summary is logged at the level set via @c set_usage_report_level():
     * @c info always logs at INFO; @c warn / @c error escalate to that
     * severity when any item went unused; @c fatal additionally fails kotekan
     * (non-zero exit) when any item went unused. Does nothing if tracking is
     * @c off.
     */
    void log_access_summary() const;

private:
    /// Internal json object
    nlohmann::json _json;

    /// Config-usage report level (see @c set_usage_report_level()). Tracking is
    /// active for any level other than @c off. Set once at startup before
    /// stages run, so reads of it need no locking.
    UsageReportLevel _usage_report_level = UsageReportLevel::off;

    /// Resolved JSON pointer of each accessed leaf -> the base paths (stages)
    /// that requested it. Only populated while tracking is active.
    mutable std::map<std::string, std::set<std::string>> _accessed;

    /// Record an access of the value at resolved @c path, requested from
    /// @c base_path. If @c value is an object the caller fetched a whole block
    /// (e.g. gpuProcess reading its @c in_buffers map), so every descendant
    /// leaf is recorded; otherwise @c path itself is recorded. Called by
    /// @c get_value() when tracking is enabled.
    void record_access(const std::string& path, const nlohmann::json& value,
                       const std::string& base_path) const;

    /// Recursive worker for @c record_access(); caller must hold the access lock.
    void record_access_locked(const std::string& path, const nlohmann::json& value,
                              const std::string& base_path) const;

    /// Append the JSON pointer of every leaf (non-object) node reachable from
    /// @c j (built under @c path) to @c leaves. Skips framework markers and
    /// configUpdater-managed (@c kotekan_update_endpoint) blocks, which are not
    /// read through get(). Helper for @c log_access_summary().
    void collect_leaf_paths(const nlohmann::json& j, const std::string& path,
                            std::vector<std::string>& leaves) const;

    /**
     * @brief Finds all values with key "name". Searches the given json.
     *
     * @param j         The json to look in.
     * @param name      The name of the property i.e. num_frequencies
     * @param results   Vector found values are added to.
     **/
    void get_value_recursive(const nlohmann::json& j, const std::string& name,
                             std::vector<nlohmann::json>& results) const;

    /// get demangled type name string
    template<typename T>
    static std::string demangle() {
        int status;
        char* c_typename = abi::__cxa_demangle(typeid(T).name(), nullptr, nullptr, &status);
        std::string demangled_typename(c_typename);
        free(c_typename);
        return demangled_typename;
    }

    /**
     * @brief Helper class, gets an arithmetic expression from the config.
     *
     * Treats the value as an arithmetic expression with other variables,
     * and return the result of evaluating it.
     * Matches and computes the following EBNF grammar:
     * EXP := ['+'|'-'] TERM {('+'|'-') TERM}
     * TERM := FACTOR {('*'|'/') FACTOR}
     * FACTOR := number | var | '(' EXP ')'
     *
     * @author Andre Renard
     */
    template<class Type>
    class configEval {

    public:
        configEval(const Config& _config, const std::string& base_path,
                   const nlohmann::json& value);

        ~configEval();

        Type compute_result();

    private:
        const Config& config;
        std::string unique_name;

        bool isNumber();
        bool isVar();

        void next();
        void expect(const std::string& symbol);
        Type factor();
        Type term();
        Type exp();

        std::list<std::string> tokens;
        std::string current_token = "";
    };
};

template<typename T>
void Config::update_value(const std::string& base_path, const std::string& name, const T& value) {
    std::string update_path = fmt::format(fmt("{:s}/{:s}"), base_path, name);
    nlohmann::json::json_pointer path(update_path);

    try {
        _json.at(path) = value;
    } catch (std::exception const& ex) {
        throw std::runtime_error(fmt::format(
            fmt("Failed to update config value at: {:s} message: {:s}"), update_path, ex.what()));
    }
}

template<typename T>
T Config::get_default(const std::string& base_path, const std::string& name,
                      T default_value) const {
    try {
        T value = get<T>(base_path, name);
        return value;
    } catch (std::runtime_error const& ex) {
        // get<T>() fails both for an absent value and for one of the wrong type.
        // get_value() repeats the lookup without the conversion, and throws only in
        // the former case.
        try {
            get_value(base_path, name);
        } catch (std::runtime_error const&) {
            return default_value;
        }
        FATAL_ERROR_NON_OO("Config: '{:s}' at {:s} is set but cannot be read as '{:s}'. The value "
                           "found was: {:s}",
                           name, base_path, demangle<T>(), get_value(base_path, name).dump());
        return default_value;
    }
}

template<class Type>
Config::configEval<Type>::configEval(const Config& _config, const std::string& base_path,
                                     const nlohmann::json& value) :
    config(_config), unique_name(base_path) {

    if (!value.is_string()) {
        throw std::runtime_error(
            fmt::format(fmt("The value '{:s}' in path {:s} isn't a string to evaluate."),
                        value.dump(), base_path));
    }
    const std::string expression = value.get<std::string>();

    static const std::regex re(
        R"((-?(?:0|[1-9][0-9]*)(?:\.[0-9]*)?(?:[eE][+\-]?[0-9]+)?|\+|\*|\-|\/|\)|\(|[a-zA-Z][a-zA-Z0-9_]*))",
        std::regex::ECMAScript);

    tokens = {std::sregex_token_iterator(expression.begin(), expression.end(), re, 1),
              std::sregex_token_iterator()};

    if (!tokens.empty())
        current_token = tokens.front();
}

template<class Type>
Config::configEval<Type>::~configEval() {}

template<class Type>
Type Config::configEval<Type>::compute_result() {
    Type result = exp();
    if (current_token != "") {
        std::string error_msg = fmt::format("Unexpected symbol: {:s}", current_token);
        ERROR_NON_OO("{:s}", error_msg);
        throw std::runtime_error(error_msg);
    }
    return result;
}

template<class Type>
void Config::configEval<Type>::next() {
    tokens.pop_front();
    if (!tokens.empty()) {
        current_token = tokens.front();
    } else {
        current_token = "";
    }
}

template<class Type>
bool Config::configEval<Type>::isNumber() {
    std::regex re(R"(-?(?:0|[1-9][0-9]*)(?:\.[0-9]*)?(?:[eE][+\-]?[0-9]+)?)",
                  std::regex::ECMAScript);
    std::cmatch m;
    return std::regex_match(tokens.front().c_str(), m, re);
}

template<class Type>
bool Config::configEval<Type>::isVar() {
    std::regex re(R"([a-zA-Z][a-zA-Z0-9_]*)", std::regex::ECMAScript);
    std::cmatch m;
    return std::regex_match(tokens.front().c_str(), m, re);
}

template<class Type>
void Config::configEval<Type>::expect(const std::string& symbol) {
    if (current_token == symbol) {
        next();
    } else {
        ERROR_NON_OO("Expected symbol {:s}, got {:s}", symbol, tokens.front());
        throw std::runtime_error("Unexpected symbol");
    }
}

template<class Type>
Type Config::configEval<Type>::exp() {
    Type ret;
    if (current_token == "+" || current_token == "-") {
        if (current_token == "+") {
            next();
            ret = checked_conversion<Type>(+LargeType<Type>(term()));
        } else {
            next();
            ret = checked_conversion<Type>(-LargeType<Type>(term()));
        }
    } else {
        ret = term();
    }
    while (current_token == "+" || current_token == "-") {
        if (current_token == "+") {
            next();
            ret = checked_conversion<Type>(LargeType<Type>(ret) + LargeType<Type>(term()));
        } else {
            next();
            ret = checked_conversion<Type>(LargeType<Type>(ret) - LargeType<Type>(term()));
        }
    }
    // DEBUG_NON_OO("exp={}", ret);
    return ret;
}

template<class Type>
Type Config::configEval<Type>::term() {
    Type ret = factor();
    while (current_token == "*" || current_token == "/") {
        if (current_token == "*") {
            next();
            ret = checked_conversion<Type>(LargeType<Type>(ret) * LargeType<Type>(factor()));
        } else {
            next();
            const auto value = factor();
            if (std::is_integral<Type>::value)
                assert(value != 0);
            ret = checked_conversion<Type>(LargeType<Type>(ret) / LargeType<Type>(value));
        }
    }
    // DEBUG_NON_OO("  term={}", ret);
    return ret;
}

template<class Type>
Type Config::configEval<Type>::factor() {
    Type ret;

    if (current_token == "") {
        ERROR_NON_OO("Expected another value/symbol in expression but found none");
        throw std::runtime_error("Expected another value/symbol in expression but found none");
    } else if (isVar()) {
        ret = config.get<Type>(unique_name, current_token);
        next();
    } else if (isNumber()) {
        ret = (Type)stod(current_token);
        next();
    } else if (current_token == "(") {
        next();
        ret = exp();
        expect(")");
    } else {
        ERROR_NON_OO("Unexpected symbol '{:s}'", current_token);
        throw std::runtime_error("Unexpected symbol");
    }
    // DEBUG_NON_OO("    factor={}", ret);
    return ret;
}

// Tell the compiler that all those are instantiated in Config.cpp,
// so that they are not built inline everywhere they are used
// (would add >60MB to the binary).
extern template float Config::get(const std::string& base_path, const std::string& name) const;
extern template double Config::get(const std::string& base_path, const std::string& name) const;
extern template unsigned char Config::get(const std::string& base_path,
                                          const std::string& name) const;
extern template unsigned short Config::get(const std::string& base_path,
                                           const std::string& name) const;
extern template unsigned int Config::get(const std::string& base_path,
                                         const std::string& name) const;
extern template unsigned long Config::get(const std::string& base_path,
                                          const std::string& name) const;
extern template unsigned long long Config::get(const std::string& base_path,
                                               const std::string& name) const;
extern template char Config::get(const std::string& base_path, const std::string& name) const;
extern template short Config::get(const std::string& base_path, const std::string& name) const;
extern template int Config::get(const std::string& base_path, const std::string& name) const;
extern template long Config::get(const std::string& base_path, const std::string& name) const;
extern template long long Config::get(const std::string& base_path, const std::string& name) const;
extern template bool Config::get(const std::string& base_path, const std::string& name) const;
extern template std::string Config::get(const std::string& base_path,
                                        const std::string& name) const;
extern template std::vector<unsigned char> Config::get(const std::string& base_path,
                                                       const std::string& name) const;
extern template std::vector<unsigned short> Config::get(const std::string& base_path,
                                                        const std::string& name) const;
extern template std::vector<unsigned int> Config::get(const std::string& base_path,
                                                      const std::string& name) const;
extern template std::vector<unsigned long> Config::get(const std::string& base_path,
                                                       const std::string& name) const;
extern template std::vector<unsigned long long> Config::get(const std::string& base_path,
                                                            const std::string& name) const;
extern template std::vector<char> Config::get(const std::string& base_path,
                                              const std::string& name) const;
extern template std::vector<short> Config::get(const std::string& base_path,
                                               const std::string& name) const;
extern template std::vector<int> Config::get(const std::string& base_path,
                                             const std::string& name) const;
extern template std::vector<long> Config::get(const std::string& base_path,
                                              const std::string& name) const;
extern template std::vector<long long> Config::get(const std::string& base_path,
                                                   const std::string& name) const;
extern template std::vector<std::string> Config::get(const std::string& base_path,
                                                     const std::string& name) const;
extern template std::vector<nlohmann::json> Config::get(const std::string& base_path,
                                                        const std::string& name) const;

} // namespace kotekan

#endif /* CONFIG_HPP */
