// Copyright (c) 2026 TheHPXProject
//
// SPDX-License-Identifier: MIT

// The programs on the Tensix cores as zones on a timeline (ggml-tensix's
// program_zones.hpp), with a made-up device whose dispatcher notes when they
// run. Needs no chip and no Tracy.

#include "program_zones.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace replay = tt::tt_metal::replay;

static int failures = 0;

static void check(bool ok, char const * what) {
    std::printf("%s: %s\n", what, ok ? "OK" : "FAIL");
    failures += ok ? 0 : 1;
}

static std::uint64_t now_ns() {
    auto const t = std::chrono::steady_clock::now().time_since_epoch();
    return std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(t).count());
}

// What the device keeps for a reader (tt-metal's program_times_ring.hpp). Its
// clock counts 1.35 times in a nanosecond, or as often as the test wants
class device final : public replay::DeviceMemory {
  public:
    static constexpr std::uint32_t capacity = replay::ProgramTimesReader::capacity;
    static constexpr std::uint32_t go = 14, flush = 19;

    std::uint64_t cycles() const { return base + std::uint64_t(double(now_ns() - start) * speed); }

    void set_speed(double per_ns) {
        base = cycles();
        start = now_ns();
        speed = per_ns;
    }

    // The dispatcher has done a command: the record of the time since the one
    // before. A program in it ended at end, 0 if there was none
    void command(std::uint32_t id, std::uint64_t end = 0) {
        std::uint64_t const time = cycles();
        if (drop > 0) {
            --drop;
            ++dropped;
        } else {
            std::uint32_t * const r = &memory[16 + std::size_t(written % capacity) * 8];
            std::uint32_t const values[8] = { std::uint32_t(last >> 32), std::uint32_t(last), 0, id,
                                              std::uint32_t(end >> 32),  std::uint32_t(end),  0, dropped };
            std::copy(values, values + 8, r);
            ++written;
        }
        last = time;
    }

    // One that lasts for some time
    void run(std::uint32_t us) {
        std::this_thread::sleep_for(std::chrono::microseconds(us));
        ended = cycles();
    }

    // A replay: the workers are reset, then its programs run one after the
    // other. Each command waits for the program before it
    void replayed(int programs, std::uint32_t us = 200) {
        command(go, ended);
        for (int i = 0; i != programs; ++i) {
            command(go, ended);
            run(us);
        }
    }

    void write(std::uint32_t, std::uint32_t, std::uint64_t, void const *, std::size_t) override { ++writes; }
    void read(std::uint32_t x, std::uint32_t y, std::uint64_t address, void * dst, std::size_t size) override {
        std::uint64_t const time = cycles();
        memory[0] = std::uint32_t(written);
        memory[1] = 1;
        memory[2] = memory[4] = std::uint32_t(time >> 32);
        memory[3] = std::uint32_t(time);
        if (torn)
            ++memory[2];
        bool const inside = x == 3 && y == 4 && address >= at && address - at + size <= memory.size() * 4;
        outside += inside ? 0 : 1;
        if (inside)
            std::memcpy(dst, reinterpret_cast<char const *>(memory.data()) + (address - at), size);
    }
    void fence() override {}

    static constexpr std::uint32_t at = 0x1000;
    std::vector<std::uint32_t> memory = std::vector<std::uint32_t>(16 + std::size_t(capacity) * 8);
    // its lower half begins again during the test
    std::uint64_t base = (std::uint64_t(52000) << 32) - 40000000;
    std::uint64_t start = now_ns();
    double speed = 1.35;
    std::uint64_t written = 0, last = base, ended = 0;
    std::uint32_t dropped = 0;
    int drop = 0, outside = 0, writes = 0;
    bool torn = false;
};

struct shown {
    std::string name;
    std::uint64_t begin, end;
};

static bool recording = false;
static std::vector<shown> zones;

struct test_timeline {
    explicit test_timeline(char const *) {}
    static bool is_recording() { return recording; }
    void zone(char const * name, std::uint64_t begin, std::uint64_t end) { zones.push_back({ name, begin, end }); }
};

using program_zones = ggml_tensix::program_zones<test_timeline>;

static std::string names() {
    std::string all;
    for (shown const & z : zones) {
        all += (all.empty() ? "" : " ") + z.name;
    }
    return all;
}

static void show_all(program_zones & p) {
    // the clock's next point can take 15 ms
    for (int i = 0; i != 80; ++i) {
        while (p.show_some()) {
        }
        std::this_thread::sleep_for(std::chrono::microseconds(250));
    }
}

int main() {
    replay::ProgramTimesPlace const place{ 3, 4, device::at };

    {
        device d;
        program_zones p(d, {});
        recording = true;
        p.all_done();
        check(!p.active() && !p.show_some() && zones.empty(), "a device that notes nothing");
    }

    device d;
    program_zones p(d, place);
    recording = false;
    d.replayed(3);
    p.all_done();
    check(!p.active(), "nothing without a recording");

    // the first step only finds out where the dispatcher is
    recording = true;
    d.replayed(2);
    p.all_done();
    check(p.active() && zones.empty(), "a recording begins with the next step");

    std::uint64_t const begin = now_ns();
    d.replayed(3);
    p.sent({ "q", "k", "v" }, 3);
    d.replayed(1);
    p.sent({ "norm" }, 1);
    std::uint64_t const end = now_ns();
    show_all(p);
    p.all_done();
    check(names() == "q k v", "the names, but for the last program");
    bool times = zones.size() == 3;
    std::uint64_t before = begin;
    for (shown const & z : zones) {
        // they took 200 us each, and clocks are compared to some us
        times = times && z.begin + 50000 >= before && z.end >= z.begin + 150000 && z.end <= end + 50000;
        before = z.end;
    }
    check(times, "the times");

    zones.clear();
    d.replayed(2);
    p.sent({ "kv_write" }, 2);
    d.replayed(3);
    p.sent({ "add", "glu" }, 3);
    show_all(p);
    p.all_done();
    check(names() == "norm kv_write kv_write program program", "operations of several programs");
    check(p.misaligned() == 0, "the numbers of commands agree");

    // the device counts slowly while it is idle, and hardly at all for a while
    d.replayed(1);
    p.sent({ "before" }, 1);
    show_all(p);
    p.all_done();
    d.set_speed(0.5);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    zones.clear();
    d.set_speed(1.35);
    p.sent({ "x", "y", "z" }, 3);
    std::uint64_t const busy = now_ns();
    d.replayed(1, 2000);
    d.set_speed(0.001);
    d.command(device::go, d.ended);
    d.run(8000);
    d.set_speed(1.35);
    d.command(device::go, d.ended);
    d.run(2000);
    show_all(p);
    p.all_done();
    check(names() == "before x y", "the names with an uneven clock");
    check(zones.size() == 3 && zones[1].begin + 100000 >= busy && zones[1].end >= zones[1].begin + 1000000 &&
              zones[2].end > zones[2].begin,
          "the times with an uneven clock");

    // records that the dispatcher had no room for
    zones.clear();
    d.drop = 2;
    d.replayed(3);
    p.sent({ "a", "b", "c" }, 3);
    d.replayed(2);
    p.sent({ "d", "e" }, 2);
    show_all(p);
    p.all_done();
    // those of the program before a, and of the reset
    check(names() == "a b c d", "the names after records were dropped");

    // the same, and nobody has read any record before the end of the step
    zones.clear();
    d.drop = 2;
    d.replayed(4);
    p.sent({ "i", "j", "k", "l" }, 4);
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    p.all_done();
    d.replayed(2);
    p.sent({ "m", "n" }, 2);
    show_all(p);
    p.all_done();
    check(names() == "i j k l m" && p.misaligned() == 0, "dropped records that nobody has read yet");

    // only the last record of a step, that of the end of b
    zones.clear();
    d.replayed(2);
    d.drop = 1;
    d.command(device::go, d.ended);
    d.run(200);
    p.sent({ "a", "b", "c" }, 3);
    show_all(p);
    p.all_done();
    d.replayed(4);
    p.sent({ "i", "j", "k", "l" }, 4);
    show_all(p);
    p.all_done();
    check(names() == "n a c i j k" && p.misaligned() == 0, "the last record of a step was dropped");

    // a device that is always done before anybody looks
    zones.clear();
    for (int i = 0; i != 50; ++i) {
        d.replayed(1);
        p.sent({ "s" }, 1);
        std::this_thread::sleep_for(std::chrono::microseconds(300));
        p.all_done();
    }
    check(zones.size() > 40 && p.misaligned() == 0, "programs are shown when nobody waits");

    // somebody else's commands
    zones.clear();
    d.replayed(1);
    d.replayed(1);
    p.sent({ "f" }, 1);
    show_all(p);
    p.all_done();
    check(p.misaligned() == 1, "other commands are noticed");
    zones.clear();
    d.replayed(2);
    p.sent({ "g", "h" }, 2);
    d.command(device::flush, d.ended);
    show_all(p);
    check(names() == "program g h", "and the names are right again after them");

    // the time was just being written
    d.torn = true;
    p.all_done();
    check(!p.show_some(), "a time in two halves");
    d.torn = false;

    // a reader that comes much too late
    p.all_done();
    zones.clear();
    for (int i = 0; i != 2 * 20000; ++i) {
        d.command(device::go, d.ended);
    }
    show_all(p);
    p.all_done();
    d.replayed(1);
    p.sent({ "late" }, 1);
    d.replayed(1);
    p.sent({ "last" }, 1);
    zones.clear();
    show_all(p);
    check(!zones.empty() && zones.back().name == "late", "records that are gone");

    bool ordered = true;
    for (std::size_t i = 1; i < zones.size(); ++i) {
        ordered = ordered && zones[i].begin >= zones[i - 1].end;
    }
    check(ordered, "zones don't overlap");
    check(d.outside == 0 && d.writes == 0, "nothing else is read, and nothing written");

    std::printf("%s\n", failures == 0 ? "VERDICT passed" : "VERDICT failed");
    return failures == 0 ? 0 : 1;
}
