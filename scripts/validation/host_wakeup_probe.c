/* Copyright (c) 2026, C.K. Wolfe. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-Proprietary
 * Independent host scheduling diagnostic; never opens control sockets. */
#define _GNU_SOURCE
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <time.h>

static uint64_t now_ns(clockid_t clock)
{
    struct timespec stamp;
    if (clock_gettime(clock, &stamp) != 0) exit(2);
    return (uint64_t)stamp.tv_sec * 1000000000ULL + stamp.tv_nsec;
}

int main(int argc, char **argv)
{
    if (argc != 2) return 2;
    const double duration = strtod(argv[1], NULL);
    if (!isfinite(duration) || duration < 1 || duration > 3600) return 2;
    if (prctl(PR_SET_TIMERSLACK, 1UL) != 0) return 2;
    const uint64_t period = 125000;
    const uint64_t started = now_ns(CLOCK_MONOTONIC);
    uint64_t previous = started, count = 0, worst = 0, over10 = 0, over50 = 0;
    uint64_t histogram[2001] = {0};
    double slow[1000][3];
    unsigned stored = 0;
    const uint64_t cpu_start = now_ns(CLOCK_THREAD_CPUTIME_ID);
    while (now_ns(CLOCK_MONOTONIC) - started < (uint64_t)(duration * 1e9)) {
        const uint64_t target = previous + period;
        const struct timespec deadline = {target / 1000000000, target % 1000000000};
        int result;
        do { result = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &deadline, NULL); }
        while (result == EINTR);
        if (result) return 2;
        const uint64_t current = now_ns(CLOCK_MONOTONIC);
        const uint64_t gap = current - previous;
        const uint64_t bin = gap / 1000;
        histogram[bin < 2000 ? bin : 2000]++;
        if (gap > worst) worst = gap;
        if (gap > 10000000) {
            over10++;
            if (stored < 1000) {
                slow[stored][0] = (current - started) * 1e-9;
                slow[stored][1] = gap * 1e-9;
                slow[stored][2] = (now_ns(CLOCK_THREAD_CPUTIME_ID) - cpu_start) * 1e-9;
                stored++;
            }
        }
        if (gap > 50000000) over50++;
        previous = current;
        count++;
    }
    const uint64_t cpu_end = now_ns(CLOCK_THREAD_CPUTIME_ID);
    struct rusage usage;
    getrusage(RUSAGE_THREAD, &usage);
    printf("{\"scope\":\"125us native host wakeup probe, no firmware or physics\",\"duration_s\":%.3f,\"samples\":%" PRIu64 ",\"thread_cpu_s\":%.9f,\"worst_gap_s\":%.9f,\"over_10ms\":%" PRIu64 ",\"over_50ms\":%" PRIu64 ",\"minor_faults\":%ld,\"major_faults\":%ld,\"slow_elapsed_gap_cpu_s\":[", duration, count, (cpu_end-cpu_start)*1e-9, worst*1e-9, over10, over50, usage.ru_minflt, usage.ru_majflt);
    for (unsigned i = 0; i < stored; i++) {
        printf("%s[%.9f,%.9f,%.9f]", i ? "," : "", slow[i][0], slow[i][1], slow[i][2]);
    }
    printf("],\"gap_histogram_us_0_to_1999_then_overflow\":[");
    for (unsigned i = 0; i <= 2000; i++) printf("%s%" PRIu64, i ? "," : "", histogram[i]);
    puts("]}");
    return 0;
}
