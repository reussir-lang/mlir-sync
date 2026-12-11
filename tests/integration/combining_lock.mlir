// RUN: %sync-opt %s | %FileCheck %s --check-prefix=ROUNDTRIP
// RUN: %sync-opt %s --convert-sync-to-std | %FileCheck %s --check-prefix=STD
// RUN: %sync-opt %s --attach-host-llvm-layout --convert-sync-to-std --convert-scf-to-cf --convert-to-llvm | %FileCheck %s --check-prefix=LLVM
// RUN: %sync-opt %s --attach-host-llvm-layout --convert-sync-to-std --convert-scf-to-cf --convert-to-llvm | %FileCheck %s --check-prefix=NOIG

module {
  func.func @combining_lock_capture_shape(%external: i32) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c7_i64 = arith.constant 7 : i64
    %lock = memref.alloca() : memref<!sync.combining_lock<i64>>

    sync.combining_lock.init %lock : memref<!sync.combining_lock<i64>>, %c0_i64 : i64
    sync.combining_lock.critical_section %lock combine_limit(%c7_i64)
      : memref<!sync.combining_lock<i64>> {
    ^bb0(%payload: memref<i64>):
      %value = memref.load %payload[] : memref<i64>
      %external_i64 = arith.extsi %external : i32 to i64
      %sum = arith.addi %value, %external_i64 : i64
      %next = arith.addi %sum, %c1_i64 : i64
      memref.store %next, %payload[] : memref<i64>
      sync.yield
    }
    return
  }

  func.func @combining_lock_default_limit() {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %lock = memref.alloca() : memref<!sync.combining_lock<i64>>

    sync.combining_lock.init %lock : memref<!sync.combining_lock<i64>>, %c0_i64 : i64
    sync.combining_lock.critical_section %lock : memref<!sync.combining_lock<i64>> {
    ^bb0(%payload: memref<i64>):
      %value = memref.load %payload[] : memref<i64>
      %next = arith.addi %value, %c1_i64 : i64
      memref.store %next, %payload[] : memref<i64>
      sync.yield
    }
    return
  }

  // The captured value changes on each iteration, and every slow path
  // reuses one node allocated in the entry block.
  func.func @combining_lock_in_loop(%n: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c0_i64 = arith.constant 0 : i64
    %lock = memref.alloca() : memref<!sync.combining_lock<i64>>

    sync.combining_lock.init %lock : memref<!sync.combining_lock<i64>>, %c0_i64 : i64
    scf.for %i = %c0 to %n step %c1 {
      %step = arith.index_cast %i : index to i64
      sync.combining_lock.critical_section %lock : memref<!sync.combining_lock<i64>> {
      ^bb0(%payload: memref<i64>):
        %value = memref.load %payload[] : memref<i64>
        %next = arith.addi %value, %step : i64
        memref.store %next, %payload[] : memref<i64>
        sync.yield
      }
    }
    return
  }

  // The limit is a run-time value: it goes to the slow-path call as it is.
  func.func @combining_lock_runtime_limit(%limit: i64) {
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %lock = memref.alloca() : memref<!sync.combining_lock<i64>>

    sync.combining_lock.init %lock : memref<!sync.combining_lock<i64>>, %c0_i64 : i64
    sync.combining_lock.critical_section %lock combine_limit(%limit)
      : memref<!sync.combining_lock<i64>> {
    ^bb0(%payload: memref<i64>):
      %value = memref.load %payload[] : memref<i64>
      %next = arith.addi %value, %c1_i64 : i64
      memref.store %next, %payload[] : memref<i64>
      sync.yield
    }
    return
  }
}

// ROUNDTRIP: sync.combining_lock.init
// ROUNDTRIP: sync.combining_lock.critical_section %{{.*}} combine_limit(%{{.*}}) : memref<!sync.combining_lock<i64>>
// ROUNDTRIP-LABEL: func.func @combining_lock_default_limit
// ROUNDTRIP: sync.combining_lock.critical_section %{{.*}} : memref<!sync.combining_lock<i64>>

// STD-LABEL: func.func private @__sync_combining_lock_slow_{{[0-9]+}}(%arg0: !ptr.ptr<#ptr.generic_space>) attributes {llvm.linkage = #llvm.linkage<internal>, no_inline, sync.passthrough = ["cold"]}
// STD: %[[RECOVERED_PAYLOAD:.+]]:3 = "sync.combining_lock.recover"(%{{.*}}) : (!ptr.ptr<#ptr.generic_space>) -> (memref<i64>, i32, i64)
// STD-LABEL: func.func @combining_lock_capture_shape
// STD-DAG: %[[PAYLOAD:.+]] = sync.combining_lock.get_payload %{{.*}} : memref<!sync.combining_lock<i64>> -> memref<i64>
// STD-DAG: %[[TRUE:.+]] = arith.constant true
// STD-DAG: %[[FALSE:.+]] = arith.constant false
// STD: %[[HAS_TAIL:.+]] = sync.combining_lock.has_tail
// STD: %[[SHOULD_SLOW:.+]] = scf.if %[[HAS_TAIL]] -> (i1)
// STD: scf.yield %[[TRUE]] : i1
// STD: %[[TRY_ACQUIRE:.+]] = sync.combining_lock.try_acquire
// STD: %[[NO_FAST_PATH:.+]] = scf.if %[[TRY_ACQUIRE]] -> (i1)
// STD: scf.yield %[[FALSE]] : i1
// STD: scf.yield %[[TRUE]] : i1
// STD: scf.yield %[[NO_FAST_PATH]] : i1
// STD: scf.if %[[SHOULD_SLOW]]
// STD: %[[NODE:.+]], %[[RAW_NODE:.+]] = "sync.combining_lock.capture"(%{{.*}}, %[[PAYLOAD]], %arg0, %c1_i64) : ((!ptr.ptr<#ptr.generic_space>) -> (), memref<i64>, i32, i64) -> (memref<!sync.combining_lock_node<i32, i64>, #ptr.generic_space>, !ptr.ptr<#ptr.generic_space>)
// STD: func.call @__sync_trampoline_mlir_sync_combining_lock_attach_slow_path
// STD-SAME: {CConv = #llvm.cconv<preserve_mostcc>}
// STD: sync.combining_lock.capture_end %[[RAW_NODE]] : !ptr.ptr<#ptr.generic_space>
// STD: sync.combining_lock.release

// STD-LABEL: func.func @combining_lock_default_limit
// STD: arith.constant -1 : i64

// LLVM-LABEL: llvm.func internal @__sync_combining_lock_slow_{{[0-9]+}}(%arg0: !llvm.ptr) attributes {passthrough = ["cold"], sym_visibility = "private"}
// LLVM: llvm.func internal preserve_mostcc @__sync_trampoline_mlir_sync_combining_lock_attach_slow_path(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: i64) attributes {passthrough = ["cold", "nounwind", "noinline"], sym_visibility = "private"}
// LLVM: llvm.call @mlir_sync_combining_lock_attach_slow_path(%arg0, %arg1, %arg2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
// LLVM: llvm.func @mlir_sync_combining_lock_attach_slow_path(!llvm.ptr, !llvm.ptr, i64) attributes {passthrough = ["cold", "nounwind", "noinline"], sym_visibility = "private"}
// LLVM-LABEL: llvm.func @combining_lock_capture_shape
// LLVM-NOT: ^bb
// LLVM: llvm.alloca
// LLVM: llvm.atomicrmw xchg
// LLVM: llvm.intr.lifetime.start
// LLVM: llvm.store %{{.*}}, %{{.*}} : !llvm.ptr, !llvm.ptr
// LLVM: llvm.call preserve_mostcc @__sync_trampoline_mlir_sync_combining_lock_attach_slow_path
// LLVM: llvm.intr.lifetime.end

// LLVM-LABEL: llvm.func @combining_lock_default_limit
// LLVM: llvm.mlir.constant(-1 : i64)

// LLVM-LABEL: llvm.func @combining_lock_in_loop
// LLVM-NOT: ^bb
// LLVM: llvm.alloca %{{.*}} x !llvm.struct<(i32, ptr, ptr, ptr, i64)>
// LLVM: ^bb
// LLVM-NOT: llvm.alloca
// LLVM: llvm.intr.lifetime.start
// LLVM-NOT: llvm.alloca
// LLVM: llvm.intr.lifetime.end

// Different iterations store different captures into the same node slot, so
// the node accesses must not carry invariant.group.
// NOIG-NOT: invariant_group

// STD-LABEL: func.func @combining_lock_runtime_limit(%arg0: i64)
// STD: func.call @__sync_trampoline_mlir_sync_combining_lock_attach_slow_path(%{{.*}}, %{{.*}}, %arg0)

// LLVM-LABEL: llvm.func @combining_lock_runtime_limit(%arg0: i64)
// LLVM: llvm.call preserve_mostcc @__sync_trampoline_mlir_sync_combining_lock_attach_slow_path(%{{.*}}, %{{.*}}, %arg0)
