#pragma once

#if defined(_WIN32) && defined(_MSC_VER)
#include <winsqlite/winsqlite3.h>
#else
#include <sqlite3.h>
#endif

#include <cstdint>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>

namespace sim::db {

using Database = std::unique_ptr<sqlite3, decltype(&sqlite3_close_v2)>;

inline void check(sqlite3* db, int result) {
    if (result != SQLITE_OK) {
        throw std::runtime_error(std::string("SQLite: ") + (db ? sqlite3_errmsg(db) : "open failed"));
    }
}

inline void exec(sqlite3* db, const char* sql) {
    check(db, sqlite3_exec(db, sql, nullptr, nullptr, nullptr));
}

inline Database open(const std::filesystem::path& path, int mode) {
    const auto utf8 = path.u8string();
    sqlite3* raw = nullptr;
    const int rc = sqlite3_open_v2(reinterpret_cast<const char*>(utf8.c_str()), &raw,
                                  mode, nullptr);
    Database db(raw, sqlite3_close_v2);
    check(raw, rc);
    check(raw, sqlite3_busy_timeout(raw, 1500));
    return db;
}

class Statement {
public:
    Statement(sqlite3* db, const char* sql) : db_(db) {
        sqlite3_stmt* raw = nullptr;
        check(db_, sqlite3_prepare_v2(db_, sql, -1, &raw, nullptr));
        stmt_.reset(raw);
    }

    void parameters(const auto&... values) {
        check(db_, sqlite3_reset(stmt_.get()));
        int column = 1;
        (bind(column++, values), ...);
    }

    bool next() {
        const int rc = sqlite3_step(stmt_.get());
        if (rc == SQLITE_ROW) return true;
        if (rc != SQLITE_DONE) check(db_, rc);
        return false;
    }

    std::int64_t integer(int i) const { return sqlite3_column_int64(stmt_.get(), i); }
    double number(int i) const { return sqlite3_column_double(stmt_.get(), i); }
    std::string text(int i) const {
        const auto* value = sqlite3_column_text(stmt_.get(), i);
        if (!value) throw std::runtime_error("missing SQLite text field");
        return {reinterpret_cast<const char*>(value),
                static_cast<std::size_t>(sqlite3_column_bytes(stmt_.get(), i))};
    }

    void insert(const auto&... values) {
        parameters(values...);
        const int result = sqlite3_step(stmt_.get());
        if (result != SQLITE_DONE) check(db_, result);
    }

private:
    void bind(int index, std::int64_t value) {
        check(db_, sqlite3_bind_int64(stmt_.get(), index, value));
    }
    void bind(int index, double value) {
        check(db_, sqlite3_bind_double(stmt_.get(), index, value));
    }
    void bind(int index, const std::string& value) {
        check(db_, sqlite3_bind_text(stmt_.get(), index, value.data(),
                                     static_cast<int>(value.size()), SQLITE_TRANSIENT));
    }

    sqlite3* db_;
    std::unique_ptr<sqlite3_stmt, decltype(&sqlite3_finalize)> stmt_{nullptr, sqlite3_finalize};
};

}  // namespace sim::db
