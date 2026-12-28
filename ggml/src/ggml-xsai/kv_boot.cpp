extern "C" void kv_report();
#include <xsai/ame/tile.hpp>

#include <riscv_vector.h>

extern "C" int __real_main(const char *);
extern "C" int printf_(const char *, ...);

#if defined(PP256_TRACE)
extern "C" void __real_am_gemm_sample(size_t, size_t);

extern "C" void __wrap_am_gemm_sample(size_t elapsed, size_t scratch) {
  static unsigned calls;
  __real_am_gemm_sample(elapsed, scratch);
  ++calls;
  if (calls <= 8 || calls % 8 == 0) {
    printf_("PP256_GEMM completed=%u\n", calls);
  }
}
#endif

extern "C" [[gnu::aligned(4), noreturn]] void pp256_trap() {
  uintptr_t cause, address, value;
  asm volatile("csrr %0, mcause\n\tcsrr %1, mepc\n\tcsrr %2, mtval"
               : "=r"(cause), "=r"(address), "=r"(value));
  printf_("PP256 FAIL cause=%lu pc=%p value=%p\n",
          cause,
          reinterpret_cast<void *>(address),
          reinterpret_cast<void *>(value));
  for (;;) {
    asm volatile("wfi");
  }
}

extern "C" int __wrap_main(const char *args) {
  asm volatile("csrw mtvec, %0" : : "r"(pp256_trap) : "memory");
  asm volatile("csrs mstatus, %0" : : "r"(0x2006600UL) : "memory");
  const auto hardware = xsai::ame::Capacity::current();
  printf_("PP256_BOOT rows=%lu row_bytes=%lu acc_bytes=%lu\n",
          hardware.rows,
          hardware.row_bytes,
          hardware.accumulator_element_bytes());
  if (!xsai::ame::Q8Tile<128>::fits<int8_t>(hardware)) {
    return 1;
  }
  constexpr uintptr_t begin = 0x81000000UL;
  constexpr uintptr_t end = 0x100000000UL;
  const size_t length = __riscv_vsetvlmax_e8m8();
  const auto zeros = __riscv_vmv_v_x_u8m8(0, length);
  for (uintptr_t address = begin; address < end; address += length) {
    __riscv_vse8_v_u8m8(reinterpret_cast<uint8_t *>(address), zeros, length);
  }
  asm volatile("fence rw, rw" : : : "memory");
  const int result = __real_main(args);
  kv_report();
  if (result == 0) {
    printf_("XSAI PP256 model channel PASS\n");
  }
  return result;
}
