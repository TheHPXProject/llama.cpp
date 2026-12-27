// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// The files through which the host's tt-metal and a program on the card's CPUs
// pass a command queue (ggml-tensix's handover_file.hpp). Needs no chip.

#include "command_queue.hpp"    // tt_metal_replay
#include "bundle.hpp"
#include "chip.hpp"
#include "handover_file.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>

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
    using ggml_tensix::read_handover;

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
        check(!throws([&] { ggml_tensix::check_queue(chip, h); }), "the queue is where the handover says");
        chip.value += 4;
        check(throws([&] { ggml_tensix::check_queue(chip, h); }), "an old handover is refused");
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
            same       = !throws([&] { ggml_tensix::check_queue(chip, h); }) && same;
        }
        check(same && laps > 2, "the replayer's queue passes the check after every push");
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
            return throws([&] { ggml_tensix::check_banks(x); });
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
