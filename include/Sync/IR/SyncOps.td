#ifndef SYNC_IR_SYNCOPS_TD
#define SYNC_IR_SYNCOPS_TD

include "Sync/IR/SyncDialect.td"
include "Sync/IR/SyncTypes.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

class SyncOp<string mnemonic, list<Trait> traits = []>
    : Op<SyncDialect, mnemonic, traits>;

class SyncRawMutexOp<string mnemonic, list<Trait> traits = []>
    : SyncOp<"raw_mutex." # mnemonic, traits>;

class SyncRawRwLockOp<string mnemonic, list<Trait> traits = []>
    : SyncOp<"raw_rwlock." # mnemonic, traits>;

class SyncOnceOp<string mnemonic, list<Trait> traits = []>
    : SyncOp<"once." # mnemonic, traits>;

class SyncMutexOp<string mnemonic, list<Trait> traits = []>
    : SyncOp<"mutex." # mnemonic, traits>;

class SyncRwLockOp<string mnemonic, list<Trait> traits = []>
    : SyncOp<"rwlock." # mnemonic, traits>;

class SyncCombiningLockOp<string mnemonic, list<Trait> traits = []>
    : SyncOp<"combining_lock." # mnemonic, traits>;

def SyncMutexInitOp : SyncMutexOp<"init"> {
  let summary = "Initialize a typed mutex";
  let description = [{
    `sync.mutex.init` initializes the raw mutex header of a zero-ranked memref
    containing `!sync.mutex<T>` to the unlocked state and optionally stores an
    initial payload value.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$mutex,
                       Optional<AnyType>:$initialValue);
  let assemblyFormat = "$mutex attr-dict `:` type($mutex) (`,` $initialValue^ `:` type($initialValue))?";
  let hasVerifier = 1;
}

def SyncRawMutexInitOp : SyncRawMutexOp<"init"> {
  let summary = "Initialize a raw mutex";
  let description = [{
    `sync.raw_mutex.init` initializes a zero-ranked memref containing a
    `!sync.raw_mutex` to the unlocked state.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$mutex);
  let assemblyFormat = "$mutex attr-dict `:` type($mutex)";
  let hasVerifier = 1;
}

def SyncRawMutexTryLockOp : SyncRawMutexOp<"try_lock"> {
  let summary = "Try to acquire a raw mutex";
  let description = [{
    `sync.raw_mutex.try_lock` attempts to acquire a raw mutex and returns `true`
    on success.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$mutex);
  let results = (outs I1:$acquired);
  let assemblyFormat = "$mutex attr-dict `:` type($mutex)";
  let hasVerifier = 1;
}

def SyncRawMutexLockOp : SyncRawMutexOp<"lock"> {
  let summary = "Acquire a raw mutex";
  let description = [{
    `sync.raw_mutex.lock` acquires a raw mutex, using the runtime slow path when
    contention is observed.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$mutex);
  let assemblyFormat = "$mutex attr-dict `:` type($mutex)";
  let hasVerifier = 1;
}

def SyncRawMutexUnlockFastOp : SyncRawMutexOp<"unlock_fast"> {
  let summary = "Release a raw mutex fast path";
  let description = [{
    `sync.raw_mutex.unlock_fast` releases a raw mutex and returns `true` when
    the slow path wake-up is required.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$mutex);
  let results = (outs I1:$needsWake);
  let assemblyFormat = "$mutex attr-dict `:` type($mutex)";
  let hasVerifier = 1;
}

def SyncRawMutexUnlockOp : SyncRawMutexOp<"unlock"> {
  let summary = "Release a raw mutex";
  let description = [{
    `sync.raw_mutex.unlock` releases a raw mutex and wakes a waiter via the
    runtime slow path when the mutex was contended.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$mutex);
  let assemblyFormat = "$mutex attr-dict `:` type($mutex)";
  let hasVerifier = 1;
}

def SyncRawRwLockInitOp : SyncRawRwLockOp<"init"> {
  let summary = "Initialize a raw rwlock";
  let description = [{
    `sync.raw_rwlock.init` initializes a zero-ranked memref containing a
    `!sync.raw_rwlock` to the unlocked state.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$rwlock);
  let assemblyFormat = "$rwlock attr-dict `:` type($rwlock)";
  let hasVerifier = 1;
}

def SyncRawRwLockLoadStateOp : SyncRawRwLockOp<"load_state"> {
  let summary = "Load the raw rwlock state word";
  let description = [{
    `sync.raw_rwlock.load_state` is an internal helper that loads the primary
    rwlock state word used by the fast path state machine.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$rwlock);
  let results = (outs I32:$state);
  let assemblyFormat = "$rwlock attr-dict `:` type($rwlock)";
  let hasVerifier = 1;
}

def SyncRawRwLockCmpxchgStateOp : SyncRawRwLockOp<"cmpxchg_state"> {
  let summary = "Compare-exchange the raw rwlock state word";
  let description = [{
    `sync.raw_rwlock.cmpxchg_state` is an internal helper that performs the
    acquire/monotonic compare-exchange used by the rwlock fast paths and
    returns whether it succeeded.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$rwlock,
                       I32:$expected,
                       I32:$desired);
  let results = (outs I1:$success);
  let assemblyFormat =
      "$rwlock `,` $expected `,` $desired attr-dict `:` type($rwlock)";
  let hasVerifier = 1;
}

def SyncRawRwLockTryReadLockOp : SyncRawRwLockOp<"try_read_lock"> {
  let summary = "Try to acquire a raw rwlock for reading";
  let description = [{
    `sync.raw_rwlock.try_read_lock` attempts to acquire a shared read lock and
    returns `true` on success.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$rwlock);
  let results = (outs I1:$acquired);
  let assemblyFormat = "$rwlock attr-dict `:` type($rwlock)";
  let hasVerifier = 1;
}

def SyncRawRwLockReadLockOp : SyncRawRwLockOp<"read_lock"> {
  let summary = "Acquire a raw rwlock for reading";
  let description = [{
    `sync.raw_rwlock.read_lock` acquires a raw rwlock for shared read access,
    using the runtime slow path when contention is observed.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$rwlock);
  let assemblyFormat = "$rwlock attr-dict `:` type($rwlock)";
  let hasVerifier = 1;
}

def SyncRawRwLockReadUnlockFastOp : SyncRawRwLockOp<"read_unlock_fast"> {
  let summary = "Release one raw rwlock read lock fast path";
  let description = [{
    `sync.raw_rwlock.read_unlock_fast` performs the atomic fast path for
    releasing one read lock and returns the post-unlock state word needed by
    the wrapper slow path.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$rwlock);
  let results = (outs I32:$state);
  let assemblyFormat = "$rwlock attr-dict `:` type($rwlock)";
  let hasVerifier = 1;
}

def SyncRawRwLockReadUnlockOp : SyncRawRwLockOp<"read_unlock"> {
  let summary = "Release one raw rwlock read lock";
  let description = [{
    `sync.raw_rwlock.read_unlock` releases one held read lock and dispatches to
    the runtime slow path when wake-up is required.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$rwlock);
  let assemblyFormat = "$rwlock attr-dict `:` type($rwlock)";
  let hasVerifier = 1;
}

def SyncRawRwLockTryWriteLockOp : SyncRawRwLockOp<"try_write_lock"> {
  let summary = "Try to acquire a raw rwlock for writing";
  let description = [{
    `sync.raw_rwlock.try_write_lock` attempts to acquire an exclusive write lock
    and returns `true` on success.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$rwlock);
  let results = (outs I1:$acquired);
  let assemblyFormat = "$rwlock attr-dict `:` type($rwlock)";
  let hasVerifier = 1;
}

def SyncRawRwLockWriteLockOp : SyncRawRwLockOp<"write_lock"> {
  let summary = "Acquire a raw rwlock for writing";
  let description = [{
    `sync.raw_rwlock.write_lock` acquires a raw rwlock for exclusive write
    access, using the runtime slow path when contention is observed.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$rwlock);
  let assemblyFormat = "$rwlock attr-dict `:` type($rwlock)";
  let hasVerifier = 1;
}

def SyncRawRwLockWriteUnlockFastOp : SyncRawRwLockOp<"write_unlock_fast"> {
  let summary = "Release a raw rwlock write lock fast path";
  let description = [{
    `sync.raw_rwlock.write_unlock_fast` performs the atomic fast path for
    releasing the write lock and returns the post-unlock state word needed by
    the wrapper slow path.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$rwlock);
  let results = (outs I32:$state);
  let assemblyFormat = "$rwlock attr-dict `:` type($rwlock)";
  let hasVerifier = 1;
}

def SyncRawRwLockWriteUnlockOp : SyncRawRwLockOp<"write_unlock"> {
  let summary = "Release a raw rwlock write lock";
  let description = [{
    `sync.raw_rwlock.write_unlock` releases the write lock and dispatches to
    the runtime slow path when wake-up is required.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$rwlock);
  let assemblyFormat = "$rwlock attr-dict `:` type($rwlock)";
  let hasVerifier = 1;
}

def SyncOnceInitOp : SyncOnceOp<"init"> {
  let summary = "Initialize a once state";
  let description = [{
    `sync.once.init` initializes a zero-ranked memref containing a
    `!sync.once` to the incomplete state.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$once);
  let assemblyFormat = "$once attr-dict `:` type($once)";
  let hasVerifier = 1;
}

def SyncOnceCompletedOp : SyncOnceOp<"completed"> {
  let summary = "Check whether once initialization has completed";
  let description = [{
    `sync.once.completed` returns `true` when the once state is complete.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$once);
  let results = (outs I1:$completed);
  let assemblyFormat = "$once attr-dict `:` type($once)";
  let hasVerifier = 1;
}

def SyncOnceExecuteOp : SyncOnceOp<"execute", [
      RecursiveMemoryEffects,
      SingleBlockImplicitTerminator<"SyncYieldOp">
    ]> {
  let summary = "Execute a region at most once";
  let description = [{
    `sync.once.execute` expands to the split once protocol:
    first check `sync.once.completed`, then call the runtime once prologue,
    execute the region only for the winning thread, and finally call the
    runtime epilogue.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$once);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = "$once attr-dict `:` type($once) regions";
  let hasVerifier = 1;
  let hasRegionVerifier = 1;
}

def SyncRwLockInitOp : SyncRwLockOp<"init"> {
  let summary = "Initialize a typed rwlock";
  let description = [{
    `sync.rwlock.init` initializes the raw rwlock header of a zero-ranked
    memref containing `!sync.rwlock<T>` and optionally stores an initial
    payload value.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$rwlock,
                       Optional<AnyType>:$initialValue);
  let assemblyFormat = "$rwlock attr-dict `:` type($rwlock) (`,` $initialValue^ `:` type($initialValue))?";
  let hasVerifier = 1;
}

def SyncYieldOp : SyncOp<"yield", [ParentOneOf<["SyncMutexCriticalSectionOp",
                                                "SyncRwLockReadCriticalSectionOp",
                                                "SyncRwLockWriteCriticalSectionOp",
                                                "SyncCombiningLockCriticalSectionOp",
                                                "SyncOnceExecuteOp"]>,
                                   Terminator]> {
  let summary = "Terminate a sync region";
  let description = [{
    `sync.yield` terminates the body region of `sync.mutex.critical_section`.
  }];
  let arguments = (ins Variadic<AnyType>:$values);
  let builders = [
    OpBuilder<(ins), [{ build($_builder, $_state, ValueRange{}); }]>
  ];
  let assemblyFormat = "($values^ `:` type($values))? attr-dict";
}

def SyncMutexGetRawMutexOp : SyncMutexOp<"get_raw_mutex"> {
  let summary = "Project the raw mutex header";
  let description = [{
    `sync.mutex.get_raw_mutex` projects a zero-ranked memref containing
    `!sync.mutex<T>` to a zero-ranked memref containing the raw mutex header.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$mutex);
  let results = (outs MemRefRankOf<[AnyType], [0]>:$rawMutex);
  let assemblyFormat = "$mutex attr-dict `:` type($mutex) `->` type($rawMutex)";
  let hasVerifier = 1;
}

def SyncMutexGetPayloadOp : SyncMutexOp<"get_payload"> {
  let summary = "Project the inline payload";
  let description = [{
    `sync.mutex.get_payload` projects a zero-ranked memref containing
    `!sync.mutex<T>` to a zero-ranked memref containing the payload `T`.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$mutex);
  let results = (outs MemRefRankOf<[AnyType], [0]>:$payload);
  let assemblyFormat = "$mutex attr-dict `:` type($mutex) `->` type($payload)";
  let hasVerifier = 1;
}

def SyncRwLockGetRawRwLockOp : SyncRwLockOp<"get_raw_rwlock"> {
  let summary = "Project the raw rwlock header";
  let description = [{
    `sync.rwlock.get_raw_rwlock` projects a zero-ranked memref containing
    `!sync.rwlock<T>` to a zero-ranked memref containing the raw rwlock header.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$rwlock);
  let results = (outs MemRefRankOf<[AnyType], [0]>:$rawRwLock);
  let assemblyFormat = "$rwlock attr-dict `:` type($rwlock) `->` type($rawRwLock)";
  let hasVerifier = 1;
}

def SyncRwLockGetPayloadOp : SyncRwLockOp<"get_payload"> {
  let summary = "Project the inline payload";
  let description = [{
    `sync.rwlock.get_payload` projects a zero-ranked memref containing
    `!sync.rwlock<T>` to a zero-ranked memref containing the payload `T`.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$rwlock);
  let results = (outs MemRefRankOf<[AnyType], [0]>:$payload);
  let assemblyFormat = "$rwlock attr-dict `:` type($rwlock) `->` type($payload)";
  let hasVerifier = 1;
}

def SyncMutexCriticalSectionOp : SyncMutexOp<"critical_section", [
      RecursiveMemoryEffects,
      SingleBlockImplicitTerminator<"SyncYieldOp">
    ]> {
  let summary = "Execute a critical section over a mutex payload";
  let description = [{
    `sync.mutex.critical_section` acquires the mutex, executes the region with a
    zero-ranked memref to the payload, and releases the mutex on exit.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$mutex);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = "$mutex attr-dict `:` type($mutex) (`->` type($results)^)? regions";
  let hasVerifier = 1;
  let hasRegionVerifier = 1;
}

def SyncRwLockReadCriticalSectionOp : SyncRwLockOp<"read_critical_section", [
      RecursiveMemoryEffects,
      SingleBlockImplicitTerminator<"SyncYieldOp">
    ]> {
  let summary = "Execute a read critical section over an rwlock payload";
  let description = [{
    `sync.rwlock.read_critical_section` acquires the rwlock for reading,
    executes the region with a zero-ranked memref to the payload, and releases
    the read lock on exit.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$rwlock);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = "$rwlock attr-dict `:` type($rwlock) (`->` type($results)^)? regions";
  let hasVerifier = 1;
  let hasRegionVerifier = 1;
}

def SyncRwLockWriteCriticalSectionOp : SyncRwLockOp<"write_critical_section", [
      RecursiveMemoryEffects,
      SingleBlockImplicitTerminator<"SyncYieldOp">
    ]> {
  let summary = "Execute a write critical section over an rwlock payload";
  let description = [{
    `sync.rwlock.write_critical_section` acquires the rwlock for writing,
    executes the region with a zero-ranked memref to the payload, and releases
    the write lock on exit.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$rwlock);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = "$rwlock attr-dict `:` type($rwlock) (`->` type($results)^)? regions";
  let hasVerifier = 1;
  let hasRegionVerifier = 1;
}

def SyncCombiningLockInitOp : SyncCombiningLockOp<"init"> {
  let summary = "Initialize a combining lock";
  let description = [{
    `sync.combining_lock.init` initializes a zero-ranked memref containing
    `!sync.combining_lock<T>` and optionally stores an initial payload value.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$lock,
                       Optional<AnyType>:$initialValue);
  let assemblyFormat = "$lock attr-dict `:` type($lock) (`,` $initialValue^ `:` type($initialValue))?";
  let hasVerifier = 1;
}

def SyncCombiningLockHasTailOp
    : SyncCombiningLockOp<"has_tail"> {
  let summary = "Check whether the combining lock has a tail";
  let description = [{
    `sync.combining_lock.has_tail` returns true when the runtime tail pointer is
    non-null.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$lock);
  let results = (outs I1:$hasTail);
  let assemblyFormat = "$lock attr-dict `:` type($lock)";
  let hasVerifier = 1;
}

def SyncCombiningLockTryAcquireOp
    : SyncCombiningLockOp<"try_acquire"> {
  let summary = "Attempt to acquire the combining lock status bit";
  let description = [{
    `sync.combining_lock.try_acquire` performs the acquire test-and-set on the
    runtime status flag and returns true on success.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$lock);
  let results = (outs I1:$acquired);
  let assemblyFormat = "$lock attr-dict `:` type($lock)";
  let hasVerifier = 1;
}

def SyncCombiningLockReleaseOp : SyncCombiningLockOp<"release"> {
  let summary = "Release a combining lock fast path";
  let description = [{
    `sync.combining_lock.release` stores `false` into the lock status with
    release ordering.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$lock);
  let assemblyFormat = "$lock attr-dict `:` type($lock)";
  let hasVerifier = 1;
}

def SyncCombiningLockGetPayloadOp : SyncCombiningLockOp<"get_payload"> {
  let summary = "Project a combining lock or node payload";
  let description = [{
    `sync.combining_lock.get_payload` projects either a combining lock payload
    or the payload-plus-capture tuple materialized in a slow-path node.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$source);
  let results = (outs Variadic<AnyType>:$results);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($results)";
  let hasVerifier = 1;
}

def SyncCombiningLockRecoverOp : SyncCombiningLockOp<"recover"> {
  let summary = "Recover payload and captures from a raw slow-path node pointer";
  let description = [{
    `sync.combining_lock.recover` is an internal helper used by outlined
    slow-path wrappers to reconstruct the payload memref and captured SSA values
    from the raw callback pointer.
  }];
  let arguments = (ins AnyType:$node);
  let results = (outs Variadic<AnyType>:$results);
  let hasVerifier = 1;
}

def SyncCombiningLockCaptureOp : SyncCombiningLockOp<"capture"> {
  let summary = "Materialize a combining lock slow-path node";
  let description = [{
    `sync.combining_lock.capture` creates a stack-allocated slow-path node that
    stores a callback, a payload pointer, and the captured SSA values. It
    returns both a zero-ranked memref view of the node and the raw stack pointer
    so the lifetime can be ended on the original allocation value.
  }];
  let arguments = (ins AnyType:$callee,
                       MemRefRankOf<[AnyType], [0]>:$payload,
                       Variadic<AnyType>:$captures);
  let results = (outs MemRefRankOf<[AnyType], [0]>:$node,
                      AnyType:$rawNode);
  let hasVerifier = 1;
}

def SyncCombiningLockCaptureEndOp : SyncCombiningLockOp<"capture_end"> {
  let summary = "End the lifetime of a captured slow-path node";
  let description = [{
    `sync.combining_lock.capture_end` is an internal helper that marks the end
    of the stack lifetime created by `sync.combining_lock.capture`.
  }];
  let arguments = (ins AnyType:$rawNode);
  let assemblyFormat = "$rawNode attr-dict `:` type($rawNode)";
  let hasVerifier = 1;
}

def SyncCombiningLockCriticalSectionOp : SyncCombiningLockOp<"critical_section", [
      RecursiveMemoryEffects,
      SingleBlockImplicitTerminator<"SyncYieldOp">
    ]> {
  let summary = "Execute a combining-lock critical section";
  let description = [{
    `sync.combining_lock.critical_section` tries the combining-lock fast path
    inline and outlines a slow-path callback when contention is observed.

    The optional `combine_limit` operand is the largest number of queued
    critical sections, its own included, that the thread which becomes the
    combiner runs before it passes the lock on. The value is unsigned, and 0
    has the same effect as 1. Without the operand, the combiner has no limit.
  }];
  let arguments = (ins MemRefRankOf<[AnyType], [0]>:$lock,
                       Optional<I64>:$combine_limit);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = [{
    $lock (`combine_limit` `(` $combine_limit^ `)`)? attr-dict `:` type($lock)
    regions
  }];
  let hasVerifier = 1;
  let hasRegionVerifier = 1;
}

#endif // SYNC_IR_SYNCOPS_TD
