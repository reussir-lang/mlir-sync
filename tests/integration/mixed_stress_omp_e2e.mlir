// Random mix of every primitive on 8 OpenMP threads. Each critical section
// increments its i64 payload and calls a C hook that checks the plain C data
// guarded by the same lock. A missing happens-before edge or a lost critical
// section shows up as a torn pair, a stale value or a wrong total.
// RUN: %sync-opt %s --attach-host-llvm-layout --convert-sync-to-std --convert-scf-to-cf --convert-to-llvm > %t
// RUN: %mlir-translate --mlir-to-llvmir %t | %clang -Wno-override-module -O2 -c -x ir -o %t.o -
// RUN: %clang -std=c11 -O2 -fopenmp %S/mixed_stress_omp_e2e_main.c %t.o %sync-runtime-lib -o %t.exe
// RUN: %t.exe

module {
  func.func private @cs_mutex(i64, i32)
  func.func private @cs_read(i64, i32)
  func.func private @cs_write(i64, i32)
  func.func private @cs_comb(i64, i32)
  func.func private @cs_raw_read(i32)
  func.func private @cs_raw_write(i32)
  func.func private @cs_raw_mutex(i32)
  func.func private @once_body(i32)
  func.func private @once_after(i32)

  func.func @mutex_init(%m: memref<!sync.mutex<i64>>) {
    %c0 = arith.constant 0 : i64
    sync.mutex.init %m : memref<!sync.mutex<i64>>, %c0 : i64
    return
  }

  func.func @mutex_op(%m: memref<!sync.mutex<i64>>, %tid: i32) {
    %c1 = arith.constant 1 : i64
    sync.mutex.critical_section %m : memref<!sync.mutex<i64>> {
    ^bb0(%p: memref<i64>):
      %v = memref.load %p[] : memref<i64>
      %n = arith.addi %v, %c1 : i64
      memref.store %n, %p[] : memref<i64>
      %addr = memref.extract_aligned_pointer_as_index %p : memref<i64> -> index
      %a = arith.index_cast %addr : index to i64
      func.call @cs_mutex(%a, %tid) : (i64, i32) -> ()
      sync.yield
    }
    return
  }

  func.func @rwlock_init(%l: memref<!sync.rwlock<i64>>) {
    %c0 = arith.constant 0 : i64
    sync.rwlock.init %l : memref<!sync.rwlock<i64>>, %c0 : i64
    return
  }

  func.func @rwlock_read_op(%l: memref<!sync.rwlock<i64>>, %tid: i32) {
    sync.rwlock.read_critical_section %l : memref<!sync.rwlock<i64>> {
    ^bb0(%p: memref<i64>):
      %addr = memref.extract_aligned_pointer_as_index %p : memref<i64> -> index
      %a = arith.index_cast %addr : index to i64
      func.call @cs_read(%a, %tid) : (i64, i32) -> ()
      sync.yield
    }
    return
  }

  func.func @rwlock_write_op(%l: memref<!sync.rwlock<i64>>, %tid: i32) {
    %c1 = arith.constant 1 : i64
    sync.rwlock.write_critical_section %l : memref<!sync.rwlock<i64>> {
    ^bb0(%p: memref<i64>):
      %v = memref.load %p[] : memref<i64>
      %n = arith.addi %v, %c1 : i64
      memref.store %n, %p[] : memref<i64>
      %addr = memref.extract_aligned_pointer_as_index %p : memref<i64> -> index
      %a = arith.index_cast %addr : index to i64
      func.call @cs_write(%a, %tid) : (i64, i32) -> ()
      sync.yield
    }
    return
  }

  func.func @comb_init(%l: memref<!sync.combining_lock<i64>>) {
    %c0 = arith.constant 0 : i64
    sync.combining_lock.init %l : memref<!sync.combining_lock<i64>>, %c0 : i64
    return
  }

  func.func @comb_op(%l: memref<!sync.combining_lock<i64>>, %tid: i32) {
    %c1 = arith.constant 1 : i64
    sync.combining_lock.critical_section %l : memref<!sync.combining_lock<i64>> {
    ^bb0(%p: memref<i64>):
      %v = memref.load %p[] : memref<i64>
      %n = arith.addi %v, %c1 : i64
      memref.store %n, %p[] : memref<i64>
      %addr = memref.extract_aligned_pointer_as_index %p : memref<i64> -> index
      %a = arith.index_cast %addr : index to i64
      func.call @cs_comb(%a, %tid) : (i64, i32) -> ()
      sync.yield
    }
    return
  }

  func.func @comb_op_limit1(%l: memref<!sync.combining_lock<i64>>, %tid: i32) {
    %c1 = arith.constant 1 : i64
    %limit = arith.constant 1 : i64
    sync.combining_lock.critical_section %l combine_limit(%limit) : memref<!sync.combining_lock<i64>> {
    ^bb0(%p: memref<i64>):
      %v = memref.load %p[] : memref<i64>
      %n = arith.addi %v, %c1 : i64
      memref.store %n, %p[] : memref<i64>
      %addr = memref.extract_aligned_pointer_as_index %p : memref<i64> -> index
      %a = arith.index_cast %addr : index to i64
      func.call @cs_comb(%a, %tid) : (i64, i32) -> ()
      sync.yield
    }
    return
  }

  func.func @comb_op_limit3(%l: memref<!sync.combining_lock<i64>>, %tid: i32) {
    %c1 = arith.constant 1 : i64
    %limit = arith.constant 3 : i64
    sync.combining_lock.critical_section %l combine_limit(%limit) : memref<!sync.combining_lock<i64>> {
    ^bb0(%p: memref<i64>):
      %v = memref.load %p[] : memref<i64>
      %n = arith.addi %v, %c1 : i64
      memref.store %n, %p[] : memref<i64>
      %addr = memref.extract_aligned_pointer_as_index %p : memref<i64> -> index
      %a = arith.index_cast %addr : index to i64
      func.call @cs_comb(%a, %tid) : (i64, i32) -> ()
      sync.yield
    }
    return
  }

  func.func @raw_rwlock_init(%l: memref<!sync.raw_rwlock>) {
    sync.raw_rwlock.init %l : memref<!sync.raw_rwlock>
    return
  }

  func.func @raw_try_read_op(%l: memref<!sync.raw_rwlock>, %tid: i32) -> i32 {
    %ok = sync.raw_rwlock.try_read_lock %l : memref<!sync.raw_rwlock>
    scf.if %ok {
      func.call @cs_raw_read(%tid) : (i32) -> ()
      sync.raw_rwlock.read_unlock %l : memref<!sync.raw_rwlock>
    }
    %r = arith.extui %ok : i1 to i32
    return %r : i32
  }

  func.func @raw_try_write_op(%l: memref<!sync.raw_rwlock>, %tid: i32) -> i32 {
    %ok = sync.raw_rwlock.try_write_lock %l : memref<!sync.raw_rwlock>
    scf.if %ok {
      func.call @cs_raw_write(%tid) : (i32) -> ()
      sync.raw_rwlock.write_unlock %l : memref<!sync.raw_rwlock>
    }
    %r = arith.extui %ok : i1 to i32
    return %r : i32
  }

  func.func @raw_read_op(%l: memref<!sync.raw_rwlock>, %tid: i32) {
    sync.raw_rwlock.read_lock %l : memref<!sync.raw_rwlock>
    func.call @cs_raw_read(%tid) : (i32) -> ()
    sync.raw_rwlock.read_unlock %l : memref<!sync.raw_rwlock>
    return
  }

  func.func @raw_write_op(%l: memref<!sync.raw_rwlock>, %tid: i32) {
    sync.raw_rwlock.write_lock %l : memref<!sync.raw_rwlock>
    func.call @cs_raw_write(%tid) : (i32) -> ()
    sync.raw_rwlock.write_unlock %l : memref<!sync.raw_rwlock>
    return
  }

  func.func @raw_mutex_init(%m: memref<!sync.raw_mutex>) {
    sync.raw_mutex.init %m : memref<!sync.raw_mutex>
    return
  }

  func.func @raw_mutex_try_op(%m: memref<!sync.raw_mutex>, %tid: i32) -> i32 {
    %ok = sync.raw_mutex.try_lock %m : memref<!sync.raw_mutex>
    scf.if %ok {
      func.call @cs_raw_mutex(%tid) : (i32) -> ()
      sync.raw_mutex.unlock %m : memref<!sync.raw_mutex>
    }
    %r = arith.extui %ok : i1 to i32
    return %r : i32
  }

  func.func @raw_mutex_op(%m: memref<!sync.raw_mutex>, %tid: i32) {
    sync.raw_mutex.lock %m : memref<!sync.raw_mutex>
    func.call @cs_raw_mutex(%tid) : (i32) -> ()
    sync.raw_mutex.unlock %m : memref<!sync.raw_mutex>
    return
  }

  func.func @once_init(%o: memref<!sync.once>) {
    sync.once.init %o : memref<!sync.once>
    return
  }

  func.func @once_op(%o: memref<!sync.once>, %tid: i32) {
    sync.once.execute %o : memref<!sync.once> {
      func.call @once_body(%tid) : (i32) -> ()
      sync.yield
    }
    func.call @once_after(%tid) : (i32) -> ()
    return
  }

  func.func @mutex_value(%m: memref<!sync.mutex<i64>>) -> i64 {
    %v = sync.mutex.critical_section %m : memref<!sync.mutex<i64>> -> i64 {
    ^bb0(%p: memref<i64>):
      %x = memref.load %p[] : memref<i64>
      sync.yield %x : i64
    }
    return %v : i64
  }

  func.func @rwlock_value(%l: memref<!sync.rwlock<i64>>) -> i64 {
    %v = sync.rwlock.read_critical_section %l : memref<!sync.rwlock<i64>> -> i64 {
    ^bb0(%p: memref<i64>):
      %x = memref.load %p[] : memref<i64>
      sync.yield %x : i64
    }
    return %v : i64
  }

  // Only called while no thread uses the lock.
  func.func @comb_value(%l: memref<!sync.combining_lock<i64>>) -> i64 {
    %p = sync.combining_lock.get_payload %l : memref<!sync.combining_lock<i64>> -> memref<i64>
    %x = memref.load %p[] : memref<i64>
    return %x : i64
  }
}
