#include <omp.h>
#include <stdint.h>
#include <stdio.h>

#define MEMREF void *, void *, int64_t
#define PASS(buf) (void *)(buf), (void *)(buf), (int64_t)0

extern void mutex_init(MEMREF);
extern void mutex_op(MEMREF, int32_t);
extern int64_t mutex_value(MEMREF);
extern void rwlock_init(MEMREF);
extern void rwlock_read_op(MEMREF, int32_t);
extern void rwlock_write_op(MEMREF, int32_t);
extern int64_t rwlock_value(MEMREF);
extern void comb_init(MEMREF);
extern void comb_op(MEMREF, int32_t);
extern void comb_op_limit1(MEMREF, int32_t);
extern void comb_op_limit3(MEMREF, int32_t);
extern int64_t comb_value(MEMREF);
extern void raw_rwlock_init(MEMREF);
extern int32_t raw_try_read_op(MEMREF, int32_t);
extern int32_t raw_try_write_op(MEMREF, int32_t);
extern void raw_read_op(MEMREF, int32_t);
extern void raw_write_op(MEMREF, int32_t);
extern void raw_mutex_init(MEMREF);
extern int32_t raw_mutex_try_op(MEMREF, int32_t);
extern void raw_mutex_op(MEMREF, int32_t);
extern void once_init(MEMREF);
extern void once_op(MEMREF, int32_t);

enum { kThreads = 8, kRounds = 8, kOps = 2000, kOnceWords = 16 };

// Storage for the locks. 128 bytes is larger than each lowered lock type.
_Alignas(128) static unsigned char mutex_buf[128];
_Alignas(128) static unsigned char rwlock_buf[128];
_Alignas(128) static unsigned char comb_buf[128];
_Alignas(128) static unsigned char raw_rwlock_buf[128];
_Alignas(128) static unsigned char raw_mutex_buf[128];
_Alignas(128) static unsigned char once_buf[128];

// Plain data guarded by each lock: `a` and `b` change together, and the
// payload of a typed lock must equal `a` after each increment.
struct guarded {
  _Alignas(128) int64_t a;
  int64_t b;
  int32_t owner;
};

static struct guarded g_mutex, g_rw, g_comb, g_raw_rw, g_raw_mutex;
static int64_t once_data[kOnceWords];
static int32_t once_runs;
static int64_t once_round;
static int failures;

static void fail(const char *what, int64_t x, int64_t y) {
  if (__atomic_fetch_add(&failures, 1, __ATOMIC_RELAXED) < 8)
    fprintf(stderr, "FAIL %s: %lld vs %lld\n", what, (long long)x,
            (long long)y);
}

static void delay(uint64_t n) {
  for (volatile uint64_t i = 0; i < n % 64; ++i) {
  }
}

static void exclusive_update(struct guarded *g, int64_t payload, int32_t tid,
                             const char *name) {
  if (g->owner != -1)
    fail(name, g->owner, -1);
  g->owner = tid;
  int64_t a = g->a + 1;
  g->a = a;
  delay((uint64_t)a * 7);
  g->b = g->b + 1;
  if (g->a != g->b)
    fail(name, g->a, g->b);
  if (payload >= 0 && payload != a)
    fail(name, payload, a);
  if (g->owner != tid)
    fail(name, g->owner, tid);
  g->owner = -1;
}

static void shared_read(struct guarded *g, int64_t payload, const char *name) {
  int64_t a = g->a;
  delay((uint64_t)a * 5);
  int64_t b = g->b;
  if (a != b)
    fail(name, a, b);
  if (g->owner != -1)
    fail(name, g->owner, -1);
  if (payload >= 0 && payload != a)
    fail(name, payload, a);
}

static int64_t load_payload(int64_t address) {
  return *(int64_t *)(intptr_t)address;
}

void cs_mutex(int64_t p, int32_t tid) {
  exclusive_update(&g_mutex, load_payload(p), tid, "mutex");
}
void cs_write(int64_t p, int32_t tid) {
  exclusive_update(&g_rw, load_payload(p), tid, "rwlock write");
}
void cs_read(int64_t p, int32_t tid) {
  (void)tid;
  shared_read(&g_rw, load_payload(p), "rwlock read");
}
void cs_comb(int64_t p, int32_t tid) {
  exclusive_update(&g_comb, load_payload(p), tid, "combining lock");
}
void cs_raw_read(int32_t tid) {
  (void)tid;
  shared_read(&g_raw_rw, -1, "raw rwlock read");
}
void cs_raw_write(int32_t tid) {
  exclusive_update(&g_raw_rw, -1, tid, "raw rwlock write");
}
void cs_raw_mutex(int32_t tid) {
  exclusive_update(&g_raw_mutex, -1, tid, "raw mutex");
}

void once_body(int32_t tid) {
  (void)tid;
  once_runs = once_runs + 1;
  for (int i = 0; i < kOnceWords; ++i)
    once_data[i] = once_round * 1000 + i;
}

void once_after(int32_t tid) {
  (void)tid;
  if (once_runs != 1)
    fail("once runs", once_runs, 1);
  for (int i = 0; i < kOnceWords; ++i)
    if (once_data[i] != once_round * 1000 + i)
      fail("once data", once_data[i], once_round * 1000 + i);
}

struct counts {
  int64_t mutex, write, comb, raw_write, raw_mutex;
};

static struct counts per_thread[kThreads];

static uint64_t next_random(uint64_t *state) {
  *state ^= *state << 13;
  *state ^= *state >> 7;
  *state ^= *state << 17;
  return *state;
}

static void reset_round(int round) {
  mutex_init(PASS(mutex_buf));
  rwlock_init(PASS(rwlock_buf));
  comb_init(PASS(comb_buf));
  raw_rwlock_init(PASS(raw_rwlock_buf));
  raw_mutex_init(PASS(raw_mutex_buf));
  once_init(PASS(once_buf));
  struct guarded *all[] = {&g_mutex, &g_rw, &g_comb, &g_raw_rw, &g_raw_mutex};
  for (int i = 0; i < 5; ++i)
    *all[i] = (struct guarded){.a = 0, .b = 0, .owner = -1};
  once_runs = 0;
  once_round = round + 1;
  for (int t = 0; t < kThreads; ++t)
    per_thread[t] = (struct counts){0};
}

static void check_round(void) {
  struct counts total = {0};
  for (int t = 0; t < kThreads; ++t) {
    total.mutex += per_thread[t].mutex;
    total.write += per_thread[t].write;
    total.comb += per_thread[t].comb;
    total.raw_write += per_thread[t].raw_write;
    total.raw_mutex += per_thread[t].raw_mutex;
  }
  if (mutex_value(PASS(mutex_buf)) != total.mutex || g_mutex.a != total.mutex)
    fail("mutex total", g_mutex.a, total.mutex);
  if (rwlock_value(PASS(rwlock_buf)) != total.write || g_rw.a != total.write)
    fail("rwlock total", g_rw.a, total.write);
  if (comb_value(PASS(comb_buf)) != total.comb || g_comb.a != total.comb)
    fail("combining lock total", g_comb.a, total.comb);
  if (g_raw_rw.a != total.raw_write)
    fail("raw rwlock total", g_raw_rw.a, total.raw_write);
  if (g_raw_mutex.a != total.raw_mutex)
    fail("raw mutex total", g_raw_mutex.a, total.raw_mutex);
  if (once_runs != 1)
    fail("once total", once_runs, 1);
}

static void run_ops(int32_t tid, uint64_t *rng) {
  struct counts *c = &per_thread[tid];
  if (next_random(rng) % 2)
    once_op(PASS(once_buf), tid);
  for (int i = 0; i < kOps; ++i) {
    switch (next_random(rng) % 16) {
    case 0:
    case 1:
      mutex_op(PASS(mutex_buf), tid);
      ++c->mutex;
      break;
    case 2:
    case 3:
      rwlock_read_op(PASS(rwlock_buf), tid);
      break;
    case 4:
      rwlock_write_op(PASS(rwlock_buf), tid);
      ++c->write;
      break;
    case 5:
      comb_op(PASS(comb_buf), tid);
      ++c->comb;
      break;
    case 6:
      comb_op_limit1(PASS(comb_buf), tid);
      ++c->comb;
      break;
    case 7:
      comb_op_limit3(PASS(comb_buf), tid);
      ++c->comb;
      break;
    case 8:
      raw_try_read_op(PASS(raw_rwlock_buf), tid);
      break;
    case 9:
      c->raw_write += raw_try_write_op(PASS(raw_rwlock_buf), tid);
      break;
    case 10:
      raw_read_op(PASS(raw_rwlock_buf), tid);
      break;
    case 11:
      raw_write_op(PASS(raw_rwlock_buf), tid);
      ++c->raw_write;
      break;
    case 12:
      c->raw_mutex += raw_mutex_try_op(PASS(raw_mutex_buf), tid);
      break;
    case 13:
      raw_mutex_op(PASS(raw_mutex_buf), tid);
      ++c->raw_mutex;
      break;
    default:
      once_op(PASS(once_buf), tid);
      break;
    }
    if (next_random(rng) % 4 == 0)
      delay(next_random(rng));
  }
}

int main(void) {
#pragma omp parallel num_threads(kThreads)
  {
    int32_t tid = (int32_t)omp_get_thread_num();
    uint64_t rng = 0x9E3779B97F4A7C15ull * (uint64_t)(tid + 1);
    for (int round = 0; round < kRounds; ++round) {
#pragma omp single
      reset_round(round);
      run_ops(tid, &rng);
#pragma omp barrier
#pragma omp single
      check_round();
    }
  }
  if (failures) {
    fprintf(stderr, "%d failures\n", failures);
    return 1;
  }
  return 0;
}
