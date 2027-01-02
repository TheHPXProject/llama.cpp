// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// The files through which the host's tt-metal and a program on the card's CPUs
// pass a command queue (ggml-tensix's handover_file.hpp). Needs no chip.

#include "command_queue.hpp"    // tt_metal_replay
#include "bundle.hpp"
#include "chip.hpp"
#include "handover_file.hpp"
#include "journal.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

namespace fs     = std::filesystem;
namespace replay = tt::tt_metal::replay;

static int failures = 0;

static void check(bool ok, char const * what) {
    std::printf("%s: %s\n", what, ok ? "OK" : "FAIL");
    failures += ok ? 0 : 1;
}

template <typename F> static bool throws(F && f) {
    try {
        f();
    } catch (std::exception const & e) {
        std::printf("  refused: %s\n", e.what());
        return true;
    }
    return false;
}

// The chip's memory, as far as check_queue() looks at it: one word
class one_word final : public replay::DeviceMemory {
  public:
    std::uint32_t x = 0, y = 0;
    std::uint64_t address = 0;
    std::uint32_t value   = 0;

    void write(uint32_t, uint32_t, uint64_t, void const *, size_t) override { throw std::runtime_error("a write"); }

    void read(uint32_t noc_x, uint32_t noc_y, uint64_t from, void * dst, size_t size) override {
        if (noc_x != x || noc_y != y || from != address || size != sizeof(value)) {
            throw std::runtime_error("a read of something else");
        }
        std::memcpy(dst, &value, size);
    }

    void fence() override {}
};

// The chip's memory, all of it, whichever the core
class words final : public replay::DeviceMemory {
  public:
    void write(uint32_t, uint32_t, uint64_t address, void const * src, size_t size) override {
        for (size_t i = 0; i < size; i += 4) {
            std::memcpy(&values_[address + i], static_cast<char const *>(src) + i, 4);
        }
    }

    void read(uint32_t, uint32_t, uint64_t address, void * dst, size_t size) override {
        for (size_t i = 0; i < size; i += 4) {
            std::memcpy(static_cast<char *>(dst) + i, &values_[address + i], 4);
        }
    }

    void fence() override {}

  private:
    std::map<std::uint64_t, std::uint32_t> values_;
};

// A chip that finds out if two threads use it at once, or if a thread's writes
// aren't fenced before another one uses it
class watched_words final : public replay::DeviceMemory {
  public:
    std::atomic<int> overlaps{0}, unfenced{0};

    void write(uint32_t x, uint32_t y, uint64_t address, void const * src, size_t size) override {
        used([&] {
            memory_.write(x, y, address, src, size);
            written_by_ = std::this_thread::get_id();
        });
    }
    void read(uint32_t x, uint32_t y, uint64_t address, void * dst, size_t size) override {
        used([&] { memory_.read(x, y, address, dst, size); });
    }
    void fence() override {
        used([&] { written_by_ = {}; });
    }
    void yield() override { std::this_thread::yield(); }

  private:
    template <typename F> void used(F && f) {
        if (users_.fetch_add(1) != 0) {
            ++overlaps;
        }
        {
            // so that the test itself has no race if the lock is missing
            std::lock_guard<std::mutex> l(mutex_);
            if (written_by_ != std::thread::id() && written_by_ != std::this_thread::get_id()) {
                ++unfenced;
            }
            f();
        }
        users_.fetch_sub(1);
    }

    words            memory_;
    std::mutex       mutex_;
    std::thread::id  written_by_;
    std::atomic<int> users_{0};
};

// One thread copies tiles while another one writes commands
static void test_two_threads(replay::CommandQueueSettings const & cq) {
    watched_words              chip;
    ggml_tensix::one_at_a_time memory(chip);
    auto &                     queue = memory.for_queue(cq);

    // each write is several pieces long
    int const                  writes = 4;
    std::uint64_t const        tensor = std::uint64_t(1) << 40, size = 5 * 512 * 1024;
    std::vector<std::uint32_t> tiles(size / 4);
    std::iota(tiles.begin(), tiles.end(), 1);
    std::atomic<bool> copied{false};
    std::thread       copying([&] {
        for (int i = 0; i != writes; ++i) {
            memory.write(cq.dram_noc_x, cq.dram_noc_y, tensor + i * size, tiles.data(), size);
        }
        copied.store(true);
    });
    std::uint32_t commands = 0, last = 0;
    do {
        ++commands;
        queue.write(cq.dram_noc_x, cq.dram_noc_y, cq.dram_base, &commands, sizeof(commands));
        queue.read(cq.dram_noc_x, cq.dram_noc_y, cq.dram_base, &last, sizeof(last));
    } while (last == commands && (!copied.load() || commands < 1000));
    copying.join();

    check(last == commands, "the queue reads what it wrote while another thread copies");
    check(chip.overlaps == 0, "the two never use the chip at once");
    check(chip.unfenced == 0, "the writes of one have arrived before the other uses the chip");
    bool same = true;
    for (int i = 0; i != writes; ++i) {
        std::vector<std::uint32_t> there(tiles.size());
        memory.read(cq.dram_noc_x, cq.dram_noc_y, tensor + i * size, there.data(), size);
        same = same && there == tiles;
    }
    check(same, "the tiles are there");
}

// A chip that takes some time for each piece, and counts them
class slow_chip final : public replay::DeviceMemory {
  public:
    explicit slow_chip(std::chrono::microseconds time) : time_(time) {}

    std::atomic<int> pieces{ 0 };

    void write(uint32_t, uint32_t, uint64_t, void const *, size_t) override { work(); }

    void read(uint32_t, uint32_t, uint64_t, void * dst, size_t size) override {
        std::memset(dst, 0, size);
        work();
    }

    void fence() override {}

    void yield() override { std::this_thread::yield(); }

  private:
    void work() {
        std::this_thread::sleep_for(time_);
        ++pieces;
    }

    std::chrono::microseconds time_;
};

// How many pieces of a thread that copies all the time go before one of another
// thread, at most
template <typename Copy, typename Other> static int most_before(slow_chip & chip, Copy && copy, Other && other) {
    std::atomic<bool> copying{ true };
    std::thread       t([&] {
        while (copying.load()) {
            copy();
        }
    });
    while (chip.pieces.load() < 10) {
        std::this_thread::yield();
    }
    int most = 0;
    for (int i = 0; i != 50; ++i) {
        int const before = chip.pieces.load();
        other();
        most = std::max(most, chip.pieces.load() - before - 1);
    }
    copying.store(false);
    t.join();
    return most;
}

// A thread that copies a conversation doesn't hold up the model's steps, and
// waiting for the chip doesn't hold up the copy
static void test_turns(replay::CommandQueueSettings const & cq) {
    slow_chip                  chip(std::chrono::microseconds(200));
    ggml_tensix::one_at_a_time memory(chip);
    auto &                     queue  = memory.for_queue(cq);
    std::uint64_t const        tensor = std::uint64_t(1) << 40;
    std::vector<char>          tiles(20 << 20);    // 20 pieces
    std::uint32_t              word = 0;

    auto const copy       = [&] { memory.write(0, 0, tensor, tiles.data(), tiles.size()); };
    auto const write_word = [&] { memory.write(0, 0, tensor, &word, sizeof(word)); };
    auto const command    = [&] { queue.write(cq.dram_noc_x, cq.dram_noc_y, cq.dram_base, &word, sizeof(word)); };
    auto const look       = [&] { queue.read(cq.dram_noc_x, cq.dram_noc_y, cq.dram_base, &word, sizeof(word)); };

    // the piece being written, and one that starts before the other is in line
    int const few = 3;
    check(most_before(chip, copy, write_word) <= few, "a small write doesn't wait for all of a copy");
    check(most_before(chip, copy, command) <= few, "a command doesn't wait for all of a copy");
    check(most_before(chip, copy, look) <= few, "looking at the queue doesn't wait for all of a copy");
    check(most_before(chip, look, write_word) <= few, "a write doesn't wait until the queue is done waiting");
}

// Waiting for longer than the limit is no error while others get their turns
static void test_many_wait() {
    slow_chip                  chip(std::chrono::milliseconds(10));
    ggml_tensix::one_at_a_time memory(chip, std::chrono::milliseconds(60));
    std::atomic<int>           refused{ 0 };
    std::vector<std::thread>   threads;
    for (int i = 0; i != 16; ++i) {
        threads.emplace_back([&] {
            std::uint32_t const word = 0;
            try {
                for (int k = 0; k != 3; ++k) {
                    memory.write(0, 0, 0, &word, sizeof(word));
                }
            } catch (std::exception const &) {
                ++refused;
            }
        });
    }
    for (auto & t : threads) {
        t.join();
    }
    check(refused == 0 && chip.pieces == 48, "a long line is no error");
}

// A chip where one thread stops in the middle of a write, and another one while
// it waits, until they may go on
class stopping_chip final : public replay::DeviceMemory {
  public:
    std::atomic<std::uint64_t> stop_at{ ~std::uint64_t(0) };    // address of the write
    std::atomic<bool>          writing{ false }, waiting{ false }, go_on_writing{ false }, go_on_waiting{ false };

    void write(uint32_t, uint32_t, uint64_t address, void const *, size_t) override {
        if (address == stop_at.load()) {
            stop(writing, go_on_writing);
        }
    }

    void read(uint32_t, uint32_t, uint64_t, void * dst, size_t size) override { std::memset(dst, 0, size); }

    void fence() override {}

    void yield() override {
        if (stops_waiting) {
            stop(waiting, go_on_waiting);
        }
        std::this_thread::yield();
    }

    static thread_local bool stops_waiting;

  private:
    static void stop(std::atomic<bool> & stopped, std::atomic<bool> const & go_on) {
        stopped.store(true);
        while (!go_on.load()) {
            std::this_thread::yield();
        }
    }
};

thread_local bool stopping_chip::stops_waiting = false;

// A caller that mustn't wait comes back until it's possible. Once it is in line,
// nobody else goes before it, however late it comes
static void test_try(replay::CommandQueueSettings const & cq) {
    stopping_chip              chip;
    ggml_tensix::one_at_a_time memory(chip);
    auto &                     queue  = memory.for_queue(cq);
    std::uint32_t              word   = 0;
    std::uint64_t const        tensor = std::uint64_t(1) << 40;
    auto const look = [&] { return memory.try_turn([&] { queue.read(0, 0, 0, &word, sizeof(word)); }); };
    check(look(), "a free chip can be used at once");

    chip.stop_at.store(tensor);
    std::thread writing([&] { memory.write(0, 0, tensor, &word, sizeof(word)); });
    while (!chip.writing.load()) {
        std::this_thread::yield();
    }
    // often enough to get in line, as each try can fail
    bool refused = true;
    for (int i = 0; i != 1000; ++i) {
        refused = !look() && refused;
    }
    check(refused, "not while another thread uses it");
    std::atomic<bool> started{ false }, written{ false };
    std::thread       next([&] {
        std::uint32_t const value = 0;
        started.store(true);
        queue.write(0, 0, 0, &value, sizeof(value));
        written.store(true);
    });
    while (!started.load()) {
        std::this_thread::yield();
    }
    chip.go_on_writing.store(true);
    writing.join();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    check(!written.load(), "another thread waits for the one in line");
    while (!look()) {
        std::this_thread::yield();
    }
    next.join();
    check(written.load(), "and goes on after it");
}

// A thread that stops while it uses the chip: the one that only tries doesn't
// wait for ever either, and nobody waits for it afterwards
static void test_try_stalled(replay::CommandQueueSettings const & cq) {
    stopping_chip              chip;
    ggml_tensix::one_at_a_time memory(chip, std::chrono::milliseconds(200));
    auto &                     queue  = memory.for_queue(cq);
    std::uint32_t              word   = 0;
    std::uint64_t const        tensor = std::uint64_t(1) << 40;
    auto const look = [&] { return memory.try_turn([&] { queue.read(0, 0, 0, &word, sizeof(word)); }); };

    chip.stop_at.store(tensor);
    std::thread writing([&] { memory.write(0, 0, tensor, &word, sizeof(word)); });
    while (!chip.writing.load()) {
        std::this_thread::yield();
    }
    auto const start   = std::chrono::steady_clock::now();
    auto const passed  = [&] { return std::chrono::steady_clock::now() - start; };
    bool       refused = true;
    bool const gave_up = throws([&] {
        while (passed() < std::chrono::seconds(20)) {
            refused = !look() && refused;
            std::this_thread::yield();
        }
    });
    check(gave_up && refused && passed() >= std::chrono::milliseconds(200), "no turn for too long is an error");
    check(!throws([&] { refused = !look(); }) && refused, "the next try has all of the time again");
    check(throws([&] {
        while (passed() < std::chrono::seconds(20)) {
            look();
            std::this_thread::yield();
        }
    }), "and ends the same way");

    chip.go_on_writing.store(true);
    writing.join();
    check(!throws([&] { memory.write(0, 0, 0, &word, sizeof(word)); }), "others don't wait for the one that gave up");
    check(look(), "which can use the chip again");
}

// At the end of the process a thread may be in line that never runs again. The
// queue has to be given back nevertheless.
static void test_dead_waiter(replay::CommandQueueSettings const & cq, bool of_queue, char const * what) {
    stopping_chip              chip;
    ggml_tensix::one_at_a_time memory(chip, std::chrono::seconds(1));
    auto &                     queue = memory.for_queue(cq);
    std::uint32_t const        word  = 0;
    std::uint64_t const        tensor = std::uint64_t(1) << 40;
    chip.stop_at.store(tensor);

    std::thread writing([&] { memory.write(0, 0, tensor, &word, sizeof(word)); });
    while (!chip.writing.load()) {
        std::this_thread::yield();
    }
    std::thread dead([&] {
        stopping_chip::stops_waiting = true;
        if (of_queue) {
            queue.write(0, 0, 0, &word, sizeof(word));
        } else {
            memory.write(0, 0, 0, &word, sizeof(word));
        }
    });
    while (!chip.waiting.load()) {
        std::this_thread::yield();
    }
    chip.go_on_writing.store(true);

    check(!throws([&] {
        memory.stop_writes();
        std::uint32_t there = 1;
        queue.write(0, 0, 0, &word, sizeof(word));
        queue.read(0, 0, 0, &there, sizeof(there));
    }),
          what);
    chip.go_on_waiting.store(true);
    writing.join();
    dead.join();
}

// A chip whose prefetcher takes one entry of the fetch queue each time somebody
// waits, and runs it at once: only markers are queued here
class running_chip final : public replay::DeviceMemory {
  public:
    explicit running_chip(replay::CommandQueueSettings const & cq) : cq_(cq) {}

    void write(uint32_t x, uint32_t y, uint64_t address, void const * src, size_t size) override {
        if (address == stuck_at) {
            stuck.store(true, std::memory_order_release);
            while (stuck.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            return;
        }
        // all that a program may write before everything has run that was queued:
        // the queue with its notes, and the prefetcher's entries
        auto const [begin, end] = replay::queue_region(cq_);
        bool const prefetcher = address >= cq_.fetch_queue.base && address < cq_.fetch_queue.limit;
        if ((address < begin || address >= end) && !prefetcher) {
            ++other_writes;
        }
        memory_.write(x, y, address, src, size);
    }

    void read(uint32_t x, uint32_t y, uint64_t address, void * dst, size_t size) override {
        memory_.read(x, y, address, dst, size);
    }

    void fence() override {}

    void yield() override {
        std::uint32_t const next = get(cq_.prefetch_q_rd_addr) + 4;
        if (!hangs && get(next) != 0) {
            set(next, 0);
            set(cq_.prefetch_q_rd_addr, next);
            std::uint64_t const marker = replay::queue_region(cq_).first + cq_.marker_addr;
            set(marker, get(marker) + 1);
        }
    }

    std::uint32_t get(std::uint64_t address) {
        std::uint32_t value = 0;
        memory_.read(0, 0, address, &value, 4);
        return value;
    }

    void set(std::uint64_t address, std::uint32_t value) { memory_.write(0, 0, address, &value, 4); }

    bool hangs        = false;
    int  other_writes = 0;

    // a write to this address doesn't end until somebody clears stuck
    std::uint64_t     stuck_at = ~std::uint64_t(0);
    std::atomic<bool> stuck{ false };

  private:
    replay::CommandQueueSettings cq_;
    words                        memory_;
};

// Everything that take_back() uses gets a value of its own, depending on n
static void set_state(replay::Handover & h, std::uint32_t n) {
    h.cq_state.issue_fifo_wr_ptr     = 1000 + n;
    h.cq_state.issue_fifo_wr_toggle  = n % 2 != 0;
    h.cq_state.fetch_queue.write_ptr = 2000 + n;
    h.cq_state.fetch_queue.fence     = 3000 + n;
    h.cq_state.fetch_queue.phase     = n % 2;
    for (std::size_t i = 0; i != h.workers.expected_num_workers_completed.size(); ++i) {
        h.workers.expected_num_workers_completed[i] = std::uint32_t(4000 + 10 * i + n);
        h.workers.launch_message_buffer_state[i].set_mcast_wptr(std::uint32_t(i + n));
        h.workers.launch_message_buffer_state[i].set_unicast_wptr(std::uint32_t(i + n + 1));
    }
}

static bool same_state(replay::Handover const & a, replay::Handover const & b) {
    auto const & p = a.cq_state;
    auto const & q = b.cq_state;
    bool         same = p.issue_fifo_wr_ptr == q.issue_fifo_wr_ptr && p.issue_fifo_wr_toggle == q.issue_fifo_wr_toggle &&
                p.fetch_queue.write_ptr == q.fetch_queue.write_ptr && p.fetch_queue.fence == q.fetch_queue.fence &&
                p.fetch_queue.phase == q.fetch_queue.phase;
    for (std::size_t i = 0; i != a.workers.expected_num_workers_completed.size(); ++i) {
        auto const & m = a.workers.launch_message_buffer_state[i];
        auto const & n = b.workers.launch_message_buffer_state[i];
        same = same && a.workers.expected_num_workers_completed[i] == b.workers.expected_num_workers_completed[i] &&
               m.get_mcast_wptr() == n.get_mcast_wptr() && m.get_unicast_wptr() == n.get_unicast_wptr();
    }
    return same;
}

int main() {
    // a directory of this process alone
    fs::path const dir = fs::temp_directory_path() / ("test-tensix-handover-" + std::to_string(::getpid()));
    fs::create_directories(dir);
    std::string const in  = (dir / "in.bin").string();
    std::string const out = (dir / "out.bin").string();

    using ggml_tensix::handover_file;
    using ggml_tensix::option;
    using tt::tt_metal::replay::read_handover;

    replay::Handover host;    // what the host hands over
    host.device.dram_banks.resize(4);
    set_state(host, 1);
    replay::Handover later = host;    // where a run leaves the queue
    set_state(later, 2);
    auto const hand_over = [&] {
        std::ofstream file(in, std::ios::binary);
        replay::save_handover(host, file);
    };
    check(!same_state(host, later), "the two states differ");

    test_two_threads(host.cq);
    test_turns(host.cq);
    test_many_wait();
    test_try(host.cq);
    test_try_stalled(host.cq);
    test_dead_waiter(host.cq, false, "a copy that waits for ever doesn't stop the queue at the end");
    test_dead_waiter(host.cq, true, "nor does a command that waits for ever");

    check(option("handover=a,handover-out=b", "handover") == "a" &&
              option("handover=a,handover-out=b", "handover-out") == "b" &&
              option("handover-out=b", "handover").empty() && option("", "handover").empty(),
          "the options are found by their whole name");
    check(throws([&] { handover_file f("", out); }), "a missing option is refused");
    check(throws([&] { handover_file f(in, out); }), "a missing handover is refused");
    hand_over();
    check(throws([&] { handover_file f(in, in); }) && fs::exists(in), "the same file twice is refused, and kept");

    // what a bundle was recorded on: read back as written, and refused by the other kind of chip
    using ggml_tensix::bundle::target;
    for (target const t : {target::simulator, target::card}) {
        ggml_tensix::bundle::contents bundle;
        bundle.description = "test";
        bundle.recorded_on = t;
        std::stringstream file;
        ggml_tensix::bundle::save(bundle, file);
        check(ggml_tensix::bundle::load(file).recorded_on == t, "a bundle says what it was recorded on");
        target const other = t == target::card ? target::simulator : target::card;
        check(!throws([&] { ggml_tensix::check_target(t, t); }) && throws([&] { ggml_tensix::check_target(t, other); }),
              "its recordings are only for that");
    }
    {
        ggml_tensix::bundle::contents bundle;
        bundle.recorded_on = target(0);
        std::stringstream file;
        ggml_tensix::bundle::save(bundle, file);
        check(throws([&] { ggml_tensix::bundle::load(file); }), "a bundle that doesn't say it is refused");
    }

    // nothing replayed: the host gets back what it handed over
    std::ofstream(out) << "old";
    {
        handover_file f(in, out);
        check(!fs::exists(out), "a file of an earlier run is removed");
        check(throws([&] { handover_file second(in, out); }), "of two programs, one gets the queue");
        check(same_state(f.handover(), host) && f.handover().device.dram_banks.size() == 4, "the handover is read");
        f.save();
    }
    check(same_state(read_handover(out), host), "an unused queue goes back as it was");
    check(throws([&] { handover_file f(in, out); }) && fs::exists(out),
          "a handover can be used once, and trying again leaves the host's file");

    // replayed and waited for
    hand_over();
    {
        handover_file f(in, out);
        f.note_replaying();
        f.note_state(later.cq_state, later.workers);
        f.save();
        check(same_state(read_handover(out), later), "the host gets the state noted last");
        // another thread that is still computing at exit
        check(throws([&] { f.note_replaying(); }), "nothing is replayed once the queue was given back");
    }

    // replayed again, not waited for: there must be no file
    hand_over();
    {
        handover_file f(in, out);
        f.note_replaying();
        f.note_state(later.cq_state, later.workers);
        f.note_replaying();
        f.save_at_exit();
        check(!fs::exists(out), "a queue with commands nobody waited for isn't given back");
        check(throws([&] { f.note_replaying(); }), "and nothing is replayed after that either");
    }

    // a forked child has copies of everything, but the queue isn't its own
    hand_over();
    {
        handover_file f(in, out);
        std::fflush(stdout);
        pid_t const child = ::fork();
        if (child == 0) {
            f.save_at_exit();
            bool const refused = throws([&] { f.note_replaying(); });
            std::fflush(stdout);
            ::_exit(refused ? 0 : 1);
        }
        int status = 0;
        check(child > 0 && ::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0 &&
                  !fs::exists(out),
              "a forked child neither replays nor gives the queue back");
    }

    // is the queue on the chip where the handover says?
    {
        replay::Handover h   = host;
        h.cq.cq_id           = 1;
        h.cq.cq_size         = 4096;
        h.cq.dram_base       = 65536;
        h.cq.issue_q_wr_addr = 64;
        h.cq.dram_noc_x      = 17;
        h.cq.dram_noc_y      = 12;
        one_word chip;
        chip.x       = 17;
        chip.y       = 12;
        chip.address = 65536 + 4096 + 64;
        chip.value   = h.cq_state.issue_fifo_wr_ptr;
        check(!throws([&] { replay::check_queue(chip, h); }), "the queue is where the handover says");
        chip.value += 4;
        check(throws([&] { replay::check_queue(chip, h); }), "an old handover is refused");
    }

    // the replayer's own queue: after every push, wherever the ring wraps, the
    // word on the chip is the write pointer of the state it hands on
    {
        replay::Handover h           = host;
        h.cq                         = {};
        h.cq.cq_id                   = 1;
        h.cq.cq_size                 = 64 * 1024;
        h.cq.cq_start                = 4096;
        h.cq.dram_base               = 1024 * 1024;
        h.cq.issue_alignment         = 64;
        h.cq.issue_q_wr_addr         = 64;
        h.cq.fetch_queue.entry_size_B = 4;
        h.cq_state                   = {};
        h.cq_state.issue_fifo_wr_ptr = (1024 * 1024 + 64 * 1024 + 4096) >> 4;
        words                chip;
        replay::CommandQueue queue(chip, h.cq, h.cq_state);
        bool                 same = true;
        int                  laps = 0;
        for (int i = 0; i != 200; ++i) {
            std::uint32_t const size = 64 * (1 + i % 37);
            queue.issue_queue_reserve(size);
            queue.issue_queue_push_back(size);
            replay::CommandQueueState const now = queue.state();
            laps += now.issue_fifo_wr_ptr < h.cq_state.issue_fifo_wr_ptr ? 1 : 0;
            h.cq_state = now;
            same       = !throws([&] { replay::check_queue(chip, h); }) && same;
        }
        check(same && laps > 2, "the replayer's queue passes the check after every push");
    }

    // a program that ends without giving the queue back, and the next one
    {
        host                              = {};
        host.device.dram_alignment        = 64;
        host.device.replay.alignments     = {.pcie = 64, .l1 = 16};
        host.device.replay.num_worker_cores[0] = 1;
        host.device.dram_banks.resize(4);
        for (std::uint32_t i = 0; i != 4; ++i) {
            host.device.dram_banks[i].noc_x = 17;
            host.device.dram_banks[i].noc_y = 12 + 3 * i;
        }
        auto & cq             = host.cq;
        cq.dram_noc_x         = 17;
        cq.dram_noc_y         = 12;
        cq.cq_size            = 64 * 1024;
        cq.cq_start           = 4096;
        cq.dram_base          = 1024 * 1024;
        cq.issue_alignment    = 64;
        cq.issue_q_wr_addr    = 64;
        cq.marker_addr        = 128;
        cq.fetch_queue        = {.base = 4096, .limit = 4096 + 64 * 4, .entry_size_B = 4, .max_command_size_B = 4096};
        cq.prefetch_q_rd_addr = 2048;
        cq.journal_addr       = cq.dram_base + cq.cq_size - replay::Journal::size_B;
        cq.session            = 7;
        // the runtime has queued one command, which has run
        host.cq_state.issue_fifo_wr_ptr = (cq.dram_base + cq.cq_start + 64) >> 4;
        host.cq_state.fetch_queue       = {.write_ptr = 4096 + 4, .fence = 4096 + 64 * 4};
        running_chip chip(cq);
        chip.set(cq.dram_base + cq.issue_q_wr_addr, host.cq_state.issue_fifo_wr_ptr);
        chip.set(cq.prefetch_q_rd_addr, 4096);

        std::uint32_t const marker = std::uint32_t(cq.dram_base + cq.marker_addr);
        fs::remove(out);
        hand_over();
        check(throws([&] { handover_file f(in, out, true); }) && fs::exists(in), "there is nothing to take over yet");
        {
            handover_file f(in, out);
            f.start(chip);
            f.note_replaying();
            // as after a replay with 5 workers
            auto workers = f.handover().workers;
            workers.expected_num_workers_completed[0] += 5;
            f.queue().record_marker(f.handover().device, workers);
        }
        check(chip.get(marker) == 0, "a program ends with a command queued");
        std::uint32_t const written = chip.get(cq.dram_base + cq.issue_q_wr_addr);
        // the chip never gets there
        chip.hangs = true;
        {
            handover_file f(in, out, true);
            check(throws([&] { f.start(chip, std::chrono::milliseconds(50)); }), "it isn't waited for without a limit");
            f.save_at_exit();
            check(!fs::exists(out), "and then the queue isn't given back");
        }
        chip.hangs = false;
        {
            handover_file f(in, out, true);
            f.start(chip);
            check(chip.other_writes == 0, "nothing else is written before");
            check(f.handover().workers.expected_num_workers_completed[0] == 5, "it knows what the workers have done");
            check(chip.get(marker) == 2, "the next one starts when it has run");
            check(f.handover().cq_state.issue_fifo_wr_ptr == chip.get(cq.dram_base + cq.issue_q_wr_addr) &&
                      f.handover().cq_state.issue_fifo_wr_ptr > written,
                  "and knows where the queue is");
            // no file: then the next one has to be able to go on
            fs::create_directory(out + ".part");
            f.save_at_exit();
            check(!fs::exists(out), "the file can't be written");
            fs::remove(out + ".part");
        }
        {
            // at exit another thread is in the middle of a tensor, and its write doesn't end: takes 10 s
            handover_file f(in, out, true);
            f.start(chip);
            std::uint64_t const        tensor = std::uint64_t(1) << 40, piece = std::uint64_t(1) << 20;
            std::vector<std::uint32_t> data(2 * piece / 4, 1);
            chip.stuck_at = tensor;
            std::thread copying([&] { f.memory().write(cq.dram_noc_x, cq.dram_noc_y, tensor, data.data(), 2 * piece); });
            while (!chip.stuck.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            f.save_at_exit();
            check(!fs::exists(out), "the queue isn't given back while another thread is stuck in a write");
            chip.stuck.store(false, std::memory_order_release);
            copying.join();
            check(chip.get(tensor + piece) == 0, "and that thread writes nothing more");
        }
        {
            handover_file f(in, out, true);
            check(!throws([&] { f.start(chip); }), "the queue can still be taken over then");
            f.save();
            // for instance by a thread that was still copying a tensor
            std::uint32_t const before = chip.get(cq.dram_base), other = before + 1;
            f.memory().write(cq.dram_noc_x, cq.dram_noc_y, cq.dram_base, &other, sizeof(other));
            check(chip.get(cq.dram_base) == before, "nothing is written any more once it was given back");
        }
        check(!throws([&] { replay::check_given_back(chip, read_handover(in + ".used"), read_handover(out)); }),
              "it gives the queue back, and the notes say the same");
        check(throws([&] { handover_file f(in, out, true); }) && fs::exists(out),
              "a queue that was given back isn't taken over");
        fs::remove(out);
        check(throws([&] {
                  handover_file f(in, out, true);
                  f.start(chip);
              }),
              "also if the file is gone");
        check(!fs::exists(out), "and what was refused isn't given back");

        // the write pointer where the host left it, as if the earlier program had queued nothing: only its notes tell
        chip.set(cq.dram_base + cq.issue_q_wr_addr, host.cq_state.issue_fifo_wr_ptr);
        hand_over();
        check(throws([&] {
                  handover_file f(in, out);
                  f.start(chip);
              }),
              "a queue that somebody has used isn't started as a new one");

        // the same without a place for notes, as from an older host's program
        cq.journal_addr = 0;
        chip.set(cq.dram_base + cq.issue_q_wr_addr, host.cq_state.issue_fifo_wr_ptr);
        hand_over();
        {
            handover_file f(in, out);
            check(!throws([&] { f.start(chip); }), "a handover without notes can be used");
        }
        check(throws([&] {
                  handover_file f(in, out, true);
                  f.start(chip);
              }),
              "but not taken over");
        check(!throws([] { ggml_tensix::this_boot(); }) && ggml_tensix::this_boot() == ggml_tensix::this_boot() &&
                  !(ggml_tensix::this_boot() == replay::QueueOwner{}),
              "this start of the machine has a number");
    }

    // only the DRAM channels 0 to 3, each once, and the queue in one of them
    {
        replay::Handover h = host;
        for (std::uint32_t i = 0; i != 4; ++i) {
            h.device.dram_banks[i].noc_x = 17;
            h.device.dram_banks[i].noc_y = 12 + 3 * i + i % 3;    // any port
        }
        h.cq.dram_noc_x = 17;
        h.cq.dram_noc_y = 12;
        auto const refused = [](replay::Handover const & x) {
            return throws([&] { replay::check_banks(x); });
        };
        check(!refused(h), "the channels 0 to 3 are fine");
        auto other = h;
        other.device.dram_banks[3].noc_x = 18;
        check(refused(other), "a bank in the memory of the nodes' Linux is refused");
        other = h;
        other.device.dram_banks[3].noc_y = 24;
        check(refused(other), "a core beyond channel 3 is refused");
        other = h;
        other.device.dram_banks[3].noc_y = 12;
        check(refused(other), "a channel named twice is refused");
        other = h;
        other.cq.dram_noc_x = 18;
        check(refused(other), "a queue in the memory of the nodes' Linux is refused");
        other = h;
        other.device.dram_banks.clear();
        check(refused(other), "no banks are refused");
    }

    fs::remove_all(dir);
    std::printf("%d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
