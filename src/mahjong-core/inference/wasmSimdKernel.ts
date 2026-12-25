/**
 * 零依赖全算子 WebAssembly SIMD128 (f32x4) 独立二进制内核 (`pureOnnxKernel.wasm`)：
 * - 优先直接加载预编译的独立二进制 `pureOnnxKernel.wasm`（支持离线单文件部署，约 1.8 KB）；
 * - 内置 6 个硬件 SIMD128 函数：
 *   1) sgemm_nn:              16-float SIMD 展开通用矩阵乘 A @ B
 *   2) sgemm_nt:              4 行寄存器分块 SIMD128 矩阵乘 A @ B^T（权重带宽直降 4×！）
 *   3) im2col_k3_p1_l9:       Wasm 内存内原生 Conv1d(k=3, pad=1, L=9) 展开，零 JS 循环
 *   4) conv_transpose_bias:   Wasm 内存内原生输出转置 + 偏置融合
 *   5) layernorm_f32:         4-wide SIMD128 LayerNormalization（均值/方差/缩放全向量化）
 *   6) add_bias_f32:          4-wide SIMD128 行广播偏置加法
 * - Per-Session 持久化 Wasm 权重区（WasmSessionArena）：会话加载时一次性将 ONNX 常量权重
 *   固定在 Wasm 线性内存中（并对 2D MatMul 权重预转置），推理全程零权重拷贝、零 GC 抖动。
 */
import { existsSync, readFileSync } from 'node:fs';

function uleb(n: number): number[] {
  const out: number[] = [];
  let v = n >>> 0;
  do {
    let b = v & 0x7f;
    v >>>= 7;
    if (v !== 0) b |= 0x80;
    out.push(b);
  } while (v !== 0);
  return out;
}

function sleb(n: number): number[] {
  const out: number[] = [];
  let v = n | 0;
  let more = true;
  while (more) {
    let b = v & 0x7f;
    v >>= 7;
    if ((v === 0 && (b & 0x40) === 0) || (v === -1 && (b & 0x40) !== 0)) {
      more = false;
    } else {
      b |= 0x80;
    }
    out.push(b);
  }
  return out;
}

function f32Const(val: number): number[] {
  const buf = new ArrayBuffer(4);
  new DataView(buf).setFloat32(0, val, true);
  return [0x43, ...new Uint8Array(buf)];
}

function strBytes(s: string): number[] {
  const arr = Array.from(s, (ch) => ch.charCodeAt(0));
  return [...uleb(arr.length), ...arr];
}

function section(id: number, body: number[]): number[] {
  return [id, ...uleb(body.length), ...body];
}

function encodeFunc(locals: Array<[number, number]>, body: number[]): number[] {
  const lbytes: number[] = [...uleb(locals.length)];
  for (const [cnt, typ] of locals) lbytes.push(...uleb(cnt), typ);
  const full = [...lbytes, ...body, 0x0b];
  return [...uleb(full.length), ...full];
}

// Wasm 类型与指令常量
const I32 = 0x7f;
const F32 = 0x7d;
const V128 = 0x7b;
const BLOCK = 0x02;
const LOOP = 0x03;
const IF = 0x04;
const ELSE = 0x05;
const END = 0x0b;
const BR = 0x0c;
const BR_IF = 0x0d;
const LGET = 0x20;
const LSET = 0x21;
const LTEE = 0x22;
const F32_LOAD = (off = 0) => [0x2a, 0x02, ...uleb(off)];
const F32_STORE = (off = 0) => [0x38, 0x02, ...uleb(off)];
const I32_CONST = (v: number) => [0x41, ...sleb(v)];
const I32_LT_S = 0x48;
const I32_GE_S = 0x4e;
const I32_ADD = 0x6a;
const I32_SUB = 0x6b;
const I32_MUL = 0x6c;
const I32_SHL = 0x74;
const F32_SQRT = 0x91;
const F32_ADD = 0x92;
const F32_SUB = 0x93;
const F32_MUL = 0x94;
const F32_DIV = 0x95;
const F32_CONVERT_I32_S = 0xb2;
const V128_LOAD = (off = 0) => [0xfd, 0x00, 0x02, ...uleb(off)];
const V128_STORE = (off = 0) => [0xfd, 0x0b, 0x02, ...uleb(off)];
const V128_ZERO = [0xfd, 0x0c, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
const F32X4_SPLAT = [0xfd, 0x13];
const F32X4_EXTRACT = (lane: number) => [0xfd, 0x1f, lane];
const F32X4_ADD = [0xfd, 0xe4, 0x01];
const F32X4_SUB = [0xfd, 0xe5, 0x01];
const F32X4_MUL = [0xfd, 0xe6, 0x01];

/**
 * 编译生成独立的 `pureOnnxKernel.wasm` 全算子 SIMD128 二进制字节流。
 */
export function buildWasmSimdKernelBytes(initialPages = 64): Uint8Array<ArrayBuffer> {
  // Type 0: (i32, i32, i32, i32, i32, i32) -> ()  [sgemm_nn, sgemm_nt, conv_transpose_bias]
  // Type 1: (i32, i32, i32, i32) -> ()            [im2col_k3_p1_l9, add_bias_f32]
  // Type 2: (i32, i32, i32, i32, i32, i32, f32) -> () [layernorm_f32]
  const typeSec = section(1, [
    ...uleb(3),
    0x60, ...uleb(6), I32, I32, I32, I32, I32, I32, ...uleb(0),
    0x60, ...uleb(4), I32, I32, I32, I32, ...uleb(0),
    0x60, ...uleb(7), I32, I32, I32, I32, I32, I32, F32, ...uleb(0),
  ]);

  // 6 个导出函数对应的类型索引
  const funcSec = section(3, [...uleb(6), 0, 0, 1, 0, 2, 1]);

  // 线性内存（默认 64 页 = 4 MB，按需动态 grow）
  const memSec = section(5, [...uleb(1), 0x00, ...uleb(initialPages)]);

  const expSec = section(7, [
    ...uleb(7),
    ...strBytes('memory'), 0x02, 0,
    ...strBytes('sgemm_nn'), 0x00, 0,
    ...strBytes('sgemm_nt'), 0x00, 1,
    ...strBytes('im2col_k3_p1_l9'), 0x00, 2,
    ...strBytes('conv_transpose_bias'), 0x00, 3,
    ...strBytes('layernorm_f32'), 0x00, 4,
    ...strBytes('add_bias_f32'), 0x00, 5,
  ]);

  // =========================================================================
  // Func 0: sgemm_nn(M=0, N=1, K=2, aPtr=3, bPtr=4, cPtr=5)
  // C[m, n] += sum_k A[m, k] * B[k, n]（16-float SIMD 展开）
  // =========================================================================
  const nnBody: number[] = [
    LGET, 1, ...I32_CONST(15), I32_SUB, LSET, 12,
    LGET, 1, ...I32_CONST(3), I32_SUB, LSET, 13,
    ...I32_CONST(0), LSET, 6,
    BLOCK, 0x40,
    LOOP, 0x40,
      LGET, 6, LGET, 0, I32_GE_S, BR_IF, 1,
      LGET, 3, LGET, 6, LGET, 2, I32_MUL, ...I32_CONST(2), I32_SHL, I32_ADD, LSET, 9,
      LGET, 5, LGET, 6, LGET, 1, I32_MUL, ...I32_CONST(2), I32_SHL, I32_ADD, LSET, 11,
      ...I32_CONST(0), LSET, 7,
      BLOCK, 0x40,
      LOOP, 0x40,
        LGET, 7, LGET, 2, I32_GE_S, BR_IF, 1,
        LGET, 9, LGET, 7, ...I32_CONST(2), I32_SHL, I32_ADD, ...F32_LOAD(), LTEE, 16,
        ...F32X4_SPLAT, LSET, 17,
        LGET, 4, LGET, 7, LGET, 1, I32_MUL, ...I32_CONST(2), I32_SHL, I32_ADD, LSET, 10,
        ...I32_CONST(0), LSET, 8,
        LGET, 10, LSET, 14,
        LGET, 11, LSET, 15,
        BLOCK, 0x40,
        LOOP, 0x40,
          LGET, 8, LGET, 12, I32_GE_S, BR_IF, 1,
          ...[0, 16, 32, 48].flatMap((off) => [
            LGET, 15,
            LGET, 15, ...V128_LOAD(off),
            LGET, 14, ...V128_LOAD(off),
            LGET, 17, ...F32X4_MUL,
            ...F32X4_ADD,
            ...V128_STORE(off),
          ]),
          LGET, 14, ...I32_CONST(64), I32_ADD, LSET, 14,
          LGET, 15, ...I32_CONST(64), I32_ADD, LSET, 15,
          LGET, 8, ...I32_CONST(16), I32_ADD, LSET, 8,
          BR, 0,
        END,
        END,
        BLOCK, 0x40,
        LOOP, 0x40,
          LGET, 8, LGET, 13, I32_GE_S, BR_IF, 1,
          LGET, 15,
          LGET, 15, ...V128_LOAD(0),
          LGET, 14, ...V128_LOAD(0),
          LGET, 17, ...F32X4_MUL,
          ...F32X4_ADD,
          ...V128_STORE(0),
          LGET, 14, ...I32_CONST(16), I32_ADD, LSET, 14,
          LGET, 15, ...I32_CONST(16), I32_ADD, LSET, 15,
          LGET, 8, ...I32_CONST(4), I32_ADD, LSET, 8,
          BR, 0,
        END,
        END,
        BLOCK, 0x40,
        LOOP, 0x40,
          LGET, 8, LGET, 1, I32_GE_S, BR_IF, 1,
          LGET, 15,
          LGET, 15, ...F32_LOAD(),
          LGET, 14, ...F32_LOAD(),
          LGET, 16, F32_MUL, F32_ADD,
          ...F32_STORE(),
          LGET, 14, ...I32_CONST(4), I32_ADD, LSET, 14,
          LGET, 15, ...I32_CONST(4), I32_ADD, LSET, 15,
          LGET, 8, ...I32_CONST(1), I32_ADD, LSET, 8,
          BR, 0,
        END,
        END,
        LGET, 7, ...I32_CONST(1), I32_ADD, LSET, 7,
        BR, 0,
      END,
      END,
      LGET, 6, ...I32_CONST(1), I32_ADD, LSET, 6,
      BR, 0,
    END,
    END,
  ];
  const func0 = encodeFunc([[10, I32], [1, F32], [1, V128]], nnBody);

  // =========================================================================
  // Func 1: sgemm_nt(M=0, N=1, K=2, aPtr=3, bPtr=4, cPtr=5)
  // 4 行寄存器分块微内核：每读取一次权重 B[n, k..k+3]，同时累加 A[m..m+3] 的 4 行点积，
  // 将大权重矩阵的内存带宽需求直降 4×！尾部剩余 <4 行再走 1 行双累加器 SIMD。
  // Locals (i32):
  //   6=m, 7=n, 8=k, 9=kBytes, 10=nBytes, 11=m4, 12=k4, 13=k8
  //   14=a0, 15=a1, 16=a2, 17=a3, 18=bRow, 19=bCur, 20=cRow0, 21=cOff
  // Locals (f32): 22=s0, 23=s1, 24=s2, 25=s3, 26=bv
  // Locals (v128): 27=acc0, 28=acc1, 29=acc2, 30=acc3, 31=vb
  // =========================================================================
  const extractSum = (vIdx: number) => [
    LGET, vIdx, ...F32X4_EXTRACT(0),
    LGET, vIdx, ...F32X4_EXTRACT(1), F32_ADD,
    LGET, vIdx, ...F32X4_EXTRACT(2), F32_ADD,
    LGET, vIdx, ...F32X4_EXTRACT(3), F32_ADD,
  ];

  const ntBody: number[] = [
    LGET, 2, ...I32_CONST(2), I32_SHL, LSET, 9,    // kBytes = K * 4
    LGET, 1, ...I32_CONST(2), I32_SHL, LSET, 10,   // nBytes = N * 4
    LGET, 0, ...I32_CONST(3), I32_SUB, LSET, 11,   // m4 = M - 3
    LGET, 2, ...I32_CONST(3), I32_SUB, LSET, 12,   // k4 = K - 3
    LGET, 2, ...I32_CONST(7), I32_SUB, LSET, 13,   // k8 = K - 7
    ...I32_CONST(0), LSET, 6,                      // m = 0

    // --- 4 行寄存器分块主循环 (m += 4) ---
    BLOCK, 0x40,
    LOOP, 0x40,
      LGET, 6, LGET, 11, I32_GE_S, BR_IF, 1,
      // cRow0 = cPtr + m * nBytes
      LGET, 5, LGET, 6, LGET, 10, I32_MUL, I32_ADD, LSET, 20,
      ...I32_CONST(0), LSET, 7,                    // n = 0
      LGET, 4, LSET, 18,                           // bRow = bPtr
      BLOCK, 0x40,
      LOOP, 0x40,
        LGET, 7, LGET, 1, I32_GE_S, BR_IF, 1,
        ...V128_ZERO, LSET, 27,
        ...V128_ZERO, LSET, 28,
        ...V128_ZERO, LSET, 29,
        ...V128_ZERO, LSET, 30,
        // a0..a3 指向 A[m..m+3, 0]
        LGET, 3, LGET, 6, LGET, 9, I32_MUL, I32_ADD, LTEE, 14,
        LGET, 9, I32_ADD, LTEE, 15,
        LGET, 9, I32_ADD, LTEE, 16,
        LGET, 9, I32_ADD, LSET, 17,
        LGET, 18, LSET, 19,                        // bCur = bRow
        ...I32_CONST(0), LSET, 8,                  // k = 0
        // 8-float (2×v128) 内循环：每次只读 2 个 vb，供 4 行共享！
        BLOCK, 0x40,
        LOOP, 0x40,
          LGET, 8, LGET, 13, I32_GE_S, BR_IF, 1,
          // 第 1 组 [0..15]
          LGET, 19, ...V128_LOAD(0), LSET, 31,
          LGET, 27, LGET, 14, ...V128_LOAD(0), LGET, 31, ...F32X4_MUL, ...F32X4_ADD, LSET, 27,
          LGET, 28, LGET, 15, ...V128_LOAD(0), LGET, 31, ...F32X4_MUL, ...F32X4_ADD, LSET, 28,
          LGET, 29, LGET, 16, ...V128_LOAD(0), LGET, 31, ...F32X4_MUL, ...F32X4_ADD, LSET, 29,
          LGET, 30, LGET, 17, ...V128_LOAD(0), LGET, 31, ...F32X4_MUL, ...F32X4_ADD, LSET, 30,
          // 第 2 组 [16..31]
          LGET, 19, ...V128_LOAD(16), LSET, 31,
          LGET, 27, LGET, 14, ...V128_LOAD(16), LGET, 31, ...F32X4_MUL, ...F32X4_ADD, LSET, 27,
          LGET, 28, LGET, 15, ...V128_LOAD(16), LGET, 31, ...F32X4_MUL, ...F32X4_ADD, LSET, 28,
          LGET, 29, LGET, 16, ...V128_LOAD(16), LGET, 31, ...F32X4_MUL, ...F32X4_ADD, LSET, 29,
          LGET, 30, LGET, 17, ...V128_LOAD(16), LGET, 31, ...F32X4_MUL, ...F32X4_ADD, LSET, 30,
          LGET, 14, ...I32_CONST(32), I32_ADD, LSET, 14,
          LGET, 15, ...I32_CONST(32), I32_ADD, LSET, 15,
          LGET, 16, ...I32_CONST(32), I32_ADD, LSET, 16,
          LGET, 17, ...I32_CONST(32), I32_ADD, LSET, 17,
          LGET, 19, ...I32_CONST(32), I32_ADD, LSET, 19,
          LGET, 8, ...I32_CONST(8), I32_ADD, LSET, 8,
          BR, 0,
        END,
        END,
        // 4-float 尾循环
        BLOCK, 0x40,
        LOOP, 0x40,
          LGET, 8, LGET, 12, I32_GE_S, BR_IF, 1,
          LGET, 19, ...V128_LOAD(0), LSET, 31,
          LGET, 27, LGET, 14, ...V128_LOAD(0), LGET, 31, ...F32X4_MUL, ...F32X4_ADD, LSET, 27,
          LGET, 28, LGET, 15, ...V128_LOAD(0), LGET, 31, ...F32X4_MUL, ...F32X4_ADD, LSET, 28,
          LGET, 29, LGET, 16, ...V128_LOAD(0), LGET, 31, ...F32X4_MUL, ...F32X4_ADD, LSET, 29,
          LGET, 30, LGET, 17, ...V128_LOAD(0), LGET, 31, ...F32X4_MUL, ...F32X4_ADD, LSET, 30,
          LGET, 14, ...I32_CONST(16), I32_ADD, LSET, 14,
          LGET, 15, ...I32_CONST(16), I32_ADD, LSET, 15,
          LGET, 16, ...I32_CONST(16), I32_ADD, LSET, 16,
          LGET, 17, ...I32_CONST(16), I32_ADD, LSET, 17,
          LGET, 19, ...I32_CONST(16), I32_ADD, LSET, 19,
          LGET, 8, ...I32_CONST(4), I32_ADD, LSET, 8,
          BR, 0,
        END,
        END,
        // 水平归约 4 行
        ...extractSum(27), LSET, 22,
        ...extractSum(28), LSET, 23,
        ...extractSum(29), LSET, 24,
        ...extractSum(30), LSET, 25,
        // 标量尾部
        BLOCK, 0x40,
        LOOP, 0x40,
          LGET, 8, LGET, 2, I32_GE_S, BR_IF, 1,
          LGET, 19, ...F32_LOAD(), LSET, 26,
          LGET, 22, LGET, 14, ...F32_LOAD(), LGET, 26, F32_MUL, F32_ADD, LSET, 22,
          LGET, 23, LGET, 15, ...F32_LOAD(), LGET, 26, F32_MUL, F32_ADD, LSET, 23,
          LGET, 24, LGET, 16, ...F32_LOAD(), LGET, 26, F32_MUL, F32_ADD, LSET, 24,
          LGET, 25, LGET, 17, ...F32_LOAD(), LGET, 26, F32_MUL, F32_ADD, LSET, 25,
          LGET, 14, ...I32_CONST(4), I32_ADD, LSET, 14,
          LGET, 15, ...I32_CONST(4), I32_ADD, LSET, 15,
          LGET, 16, ...I32_CONST(4), I32_ADD, LSET, 16,
          LGET, 17, ...I32_CONST(4), I32_ADD, LSET, 17,
          LGET, 19, ...I32_CONST(4), I32_ADD, LSET, 19,
          LGET, 8, ...I32_CONST(1), I32_ADD, LSET, 8,
          BR, 0,
        END,
        END,
        // 写回 C[m..m+3, n]
        LGET, 20, LGET, 7, ...I32_CONST(2), I32_SHL, I32_ADD, LTEE, 21, LGET, 22, ...F32_STORE(),
        LGET, 21, LGET, 10, I32_ADD, LTEE, 21, LGET, 23, ...F32_STORE(),
        LGET, 21, LGET, 10, I32_ADD, LTEE, 21, LGET, 24, ...F32_STORE(),
        LGET, 21, LGET, 10, I32_ADD, LGET, 25, ...F32_STORE(),
        LGET, 18, LGET, 9, I32_ADD, LSET, 18,
        LGET, 7, ...I32_CONST(1), I32_ADD, LSET, 7,
        BR, 0,
      END,
      END,
      LGET, 6, ...I32_CONST(4), I32_ADD, LSET, 6,
      BR, 0,
    END,
    END,

    // --- 尾部剩余 1~3 行 (m += 1) ---
    BLOCK, 0x40,
    LOOP, 0x40,
      LGET, 6, LGET, 0, I32_GE_S, BR_IF, 1,
      LGET, 5, LGET, 6, LGET, 10, I32_MUL, I32_ADD, LSET, 20,
      ...I32_CONST(0), LSET, 7,
      LGET, 4, LSET, 18,
      BLOCK, 0x40,
      LOOP, 0x40,
        LGET, 7, LGET, 1, I32_GE_S, BR_IF, 1,
        ...V128_ZERO, LSET, 27,
        ...V128_ZERO, LSET, 28,
        LGET, 3, LGET, 6, LGET, 9, I32_MUL, I32_ADD, LSET, 14,
        LGET, 18, LSET, 19,
        ...I32_CONST(0), LSET, 8,
        BLOCK, 0x40,
        LOOP, 0x40,
          LGET, 8, LGET, 13, I32_GE_S, BR_IF, 1,
          LGET, 27, LGET, 14, ...V128_LOAD(0), LGET, 19, ...V128_LOAD(0), ...F32X4_MUL, ...F32X4_ADD, LSET, 27,
          LGET, 28, LGET, 14, ...V128_LOAD(16), LGET, 19, ...V128_LOAD(16), ...F32X4_MUL, ...F32X4_ADD, LSET, 28,
          LGET, 14, ...I32_CONST(32), I32_ADD, LSET, 14,
          LGET, 19, ...I32_CONST(32), I32_ADD, LSET, 19,
          LGET, 8, ...I32_CONST(8), I32_ADD, LSET, 8,
          BR, 0,
        END,
        END,
        BLOCK, 0x40,
        LOOP, 0x40,
          LGET, 8, LGET, 12, I32_GE_S, BR_IF, 1,
          LGET, 27, LGET, 14, ...V128_LOAD(0), LGET, 19, ...V128_LOAD(0), ...F32X4_MUL, ...F32X4_ADD, LSET, 27,
          LGET, 14, ...I32_CONST(16), I32_ADD, LSET, 14,
          LGET, 19, ...I32_CONST(16), I32_ADD, LSET, 19,
          LGET, 8, ...I32_CONST(4), I32_ADD, LSET, 8,
          BR, 0,
        END,
        END,
        LGET, 27, LGET, 28, ...F32X4_ADD, LSET, 27,
        ...extractSum(27), LSET, 22,
        BLOCK, 0x40,
        LOOP, 0x40,
          LGET, 8, LGET, 2, I32_GE_S, BR_IF, 1,
          LGET, 22, LGET, 14, ...F32_LOAD(), LGET, 19, ...F32_LOAD(), F32_MUL, F32_ADD, LSET, 22,
          LGET, 14, ...I32_CONST(4), I32_ADD, LSET, 14,
          LGET, 19, ...I32_CONST(4), I32_ADD, LSET, 19,
          LGET, 8, ...I32_CONST(1), I32_ADD, LSET, 8,
          BR, 0,
        END,
        END,
        LGET, 20, LGET, 7, ...I32_CONST(2), I32_SHL, I32_ADD, LGET, 22, ...F32_STORE(),
        LGET, 18, LGET, 9, I32_ADD, LSET, 18,
        LGET, 7, ...I32_CONST(1), I32_ADD, LSET, 7,
        BR, 0,
      END,
      END,
      LGET, 6, ...I32_CONST(1), I32_ADD, LSET, 6,
      BR, 0,
    END,
    END,
  ];
  const func1 = encodeFunc([[16, I32], [5, F32], [5, V128]], ntBody);

  // =========================================================================
  // Func 2: im2col_k3_p1_l9(N=0, Cin=1, xPtr=2, colPtr=3)
  // 将 X[N, Cin, 9] 展开为 col[N*9, Cin*3]（pad=1, stride=1），零 JS 循环！
  // Locals (i32): 4=n, 5=ci, 6=rowBytes(Cin*12), 7=xc, 8=dst
  // Locals (f32): 9=x0, 10=x1, 11=x2, 12=x3, 13=x4, 14=x5, 15=x6, 16=x7, 17=x8
  // =========================================================================
  const im2colBody: number[] = [
    LGET, 1, ...I32_CONST(12), I32_MUL, LSET, 6, // rowBytes = Cin * 3 * 4
    ...I32_CONST(0), LSET, 4,                    // n = 0
    BLOCK, 0x40,
    LOOP, 0x40,
      LGET, 4, LGET, 0, I32_GE_S, BR_IF, 1,
      ...I32_CONST(0), LSET, 5,                  // ci = 0
      BLOCK, 0x40,
      LOOP, 0x40,
        LGET, 5, LGET, 1, I32_GE_S, BR_IF, 1,
        // xc = xPtr + ((n * Cin + ci) * 9) << 2
        LGET, 2, LGET, 4, LGET, 1, I32_MUL, LGET, 5, I32_ADD, ...I32_CONST(36), I32_MUL, I32_ADD, LSET, 7,
        // 一次读完 9 个通道元素到寄存器
        LGET, 7, ...F32_LOAD(0), LSET, 9,
        LGET, 7, ...F32_LOAD(4), LSET, 10,
        LGET, 7, ...F32_LOAD(8), LSET, 11,
        LGET, 7, ...F32_LOAD(12), LSET, 12,
        LGET, 7, ...F32_LOAD(16), LSET, 13,
        LGET, 7, ...F32_LOAD(20), LSET, 14,
        LGET, 7, ...F32_LOAD(24), LSET, 15,
        LGET, 7, ...F32_LOAD(28), LSET, 16,
        LGET, 7, ...F32_LOAD(32), LSET, 17,
        // dst = colPtr + (n * 9) * rowBytes + ci * 12
        LGET, 3, LGET, 4, ...I32_CONST(9), I32_MUL, LGET, 6, I32_MUL, I32_ADD,
        LGET, 5, ...I32_CONST(12), I32_MUL, I32_ADD, LSET, 8,
        // l=0: [0, x0, x1]
        LGET, 8, ...f32Const(0), ...F32_STORE(0),
        LGET, 8, LGET, 9, ...F32_STORE(4),
        LGET, 8, LGET, 10, ...F32_STORE(8),
        // l=1..7: [x_{l-1}, x_l, x_{l+1}]
        ...[0, 1, 2, 3, 4, 5, 6].flatMap((idx) => [
          LGET, 8, LGET, 6, I32_ADD, LTEE, 8, LGET, 9 + idx, ...F32_STORE(0),
          LGET, 8, LGET, 10 + idx, ...F32_STORE(4),
          LGET, 8, LGET, 11 + idx, ...F32_STORE(8),
        ]),
        // l=8: [x7, x8, 0]
        LGET, 8, LGET, 6, I32_ADD, LTEE, 8, LGET, 16, ...F32_STORE(0),
        LGET, 8, LGET, 17, ...F32_STORE(4),
        LGET, 8, ...f32Const(0), ...F32_STORE(8),
        LGET, 5, ...I32_CONST(1), I32_ADD, LSET, 5,
        BR, 0,
      END,
      END,
      LGET, 4, ...I32_CONST(1), I32_ADD, LSET, 4,
      BR, 0,
    END,
    END,
  ];
  const func2 = encodeFunc([[5, I32], [9, F32]], im2colBody);

  // =========================================================================
  // Func 3: conv_transpose_bias(N=0, Cout=1, L=2, srcPtr=3, biasPtr=4, dstPtr=5)
  // 将 src[N, L, Cout] 转置为 dst[N, Cout, L] 并加上 bias[Cout] (biasPtr < 0 时不加偏置)
  // Locals (i32): 6=n, 7=co, 8=l, 9=srcBase, 10=dstCur, 11=srcCur, 12=coutBytes | (f32): 13=bv
  // =========================================================================
  const ctbBody: number[] = [
    LGET, 1, ...I32_CONST(2), I32_SHL, LSET, 12,  // coutBytes = Cout * 4
    ...I32_CONST(0), LSET, 6,                     // n = 0
    LGET, 5, LSET, 10,                            // dstCur = dstPtr
    BLOCK, 0x40,
    LOOP, 0x40,
      LGET, 6, LGET, 0, I32_GE_S, BR_IF, 1,
      // srcBase = srcPtr + (n * L) * coutBytes
      LGET, 3, LGET, 6, LGET, 2, I32_MUL, LGET, 12, I32_MUL, I32_ADD, LSET, 9,
      ...I32_CONST(0), LSET, 7,                   // co = 0
      BLOCK, 0x40,
      LOOP, 0x40,
        LGET, 7, LGET, 1, I32_GE_S, BR_IF, 1,
        LGET, 4, ...I32_CONST(0), I32_GE_S,
        IF, 0x40,
          LGET, 4, LGET, 7, ...I32_CONST(2), I32_SHL, I32_ADD, ...F32_LOAD(), LSET, 13,
        ELSE,
          ...f32Const(0), LSET, 13,
        END,
        LGET, 9, LGET, 7, ...I32_CONST(2), I32_SHL, I32_ADD, LSET, 11, // srcCur
        ...I32_CONST(0), LSET, 8,                 // l = 0
        BLOCK, 0x40,
        LOOP, 0x40,
          LGET, 8, LGET, 2, I32_GE_S, BR_IF, 1,
          LGET, 10, LGET, 11, ...F32_LOAD(), LGET, 13, F32_ADD, ...F32_STORE(),
          LGET, 10, ...I32_CONST(4), I32_ADD, LSET, 10,
          LGET, 11, LGET, 12, I32_ADD, LSET, 11,
          LGET, 8, ...I32_CONST(1), I32_ADD, LSET, 8,
          BR, 0,
        END,
        END,
        LGET, 7, ...I32_CONST(1), I32_ADD, LSET, 7,
        BR, 0,
      END,
      END,
      LGET, 6, ...I32_CONST(1), I32_ADD, LSET, 6,
      BR, 0,
    END,
    END,
  ];
  const func3 = encodeFunc([[7, I32], [1, F32]], ctbBody);

  // =========================================================================
  // Func 4: layernorm_f32(rows=0, cols=1, xPtr=2, wPtr=3, bPtr=4, outPtr=5, eps=6)
  // 4-wide SIMD128 完整 LayerNormalization（含可选 biasPtr < 0 支持）
  // Locals (i32): 7=r, 8=c, 9=c4, 10=rowBytes, 11=xRow, 12=oRow, 13=xCur, 14=wCur, 15=bCur, 16=oCur
  // Locals (f32): 17=invCols, 18=mean, 19=invStd, 20=tmp
  // Locals (v128): 21=vsum, 22=vmean, 23=vstd, 24=vd
  // =========================================================================
  const lnBody: number[] = [
    LGET, 1, ...I32_CONST(2), I32_SHL, LSET, 10,           // rowBytes = cols * 4
    LGET, 1, ...I32_CONST(3), I32_SUB, LSET, 9,            // c4 = cols - 3
    ...f32Const(1), LGET, 1, F32_CONVERT_I32_S, F32_DIV, LSET, 17, // invCols = 1 / cols
    ...I32_CONST(0), LSET, 7,                              // r = 0
    BLOCK, 0x40,
    LOOP, 0x40,
      LGET, 7, LGET, 0, I32_GE_S, BR_IF, 1,
      LGET, 2, LGET, 7, LGET, 10, I32_MUL, I32_ADD, LTEE, 11, LSET, 13,
      LGET, 5, LGET, 7, LGET, 10, I32_MUL, I32_ADD, LSET, 12,
      // Pass 1: mean
      ...V128_ZERO, LSET, 21,
      ...I32_CONST(0), LSET, 8,
      BLOCK, 0x40,
      LOOP, 0x40,
        LGET, 8, LGET, 9, I32_GE_S, BR_IF, 1,
        LGET, 21, LGET, 13, ...V128_LOAD(0), ...F32X4_ADD, LSET, 21,
        LGET, 13, ...I32_CONST(16), I32_ADD, LSET, 13,
        LGET, 8, ...I32_CONST(4), I32_ADD, LSET, 8,
        BR, 0,
      END,
      END,
      ...extractSum(21), LSET, 18,
      BLOCK, 0x40,
      LOOP, 0x40,
        LGET, 8, LGET, 1, I32_GE_S, BR_IF, 1,
        LGET, 18, LGET, 13, ...F32_LOAD(), F32_ADD, LSET, 18,
        LGET, 13, ...I32_CONST(4), I32_ADD, LSET, 13,
        LGET, 8, ...I32_CONST(1), I32_ADD, LSET, 8,
        BR, 0,
      END,
      END,
      LGET, 18, LGET, 17, F32_MUL, LTEE, 18, ...F32X4_SPLAT, LSET, 22,
      // Pass 2: variance
      ...V128_ZERO, LSET, 21,
      LGET, 11, LSET, 13,
      ...I32_CONST(0), LSET, 8,
      BLOCK, 0x40,
      LOOP, 0x40,
        LGET, 8, LGET, 9, I32_GE_S, BR_IF, 1,
        LGET, 13, ...V128_LOAD(0), LGET, 22, ...F32X4_SUB, LTEE, 24,
        LGET, 24, ...F32X4_MUL, LGET, 21, ...F32X4_ADD, LSET, 21,
        LGET, 13, ...I32_CONST(16), I32_ADD, LSET, 13,
        LGET, 8, ...I32_CONST(4), I32_ADD, LSET, 8,
        BR, 0,
      END,
      END,
      ...extractSum(21), LSET, 19,
      BLOCK, 0x40,
      LOOP, 0x40,
        LGET, 8, LGET, 1, I32_GE_S, BR_IF, 1,
        LGET, 13, ...F32_LOAD(), LGET, 18, F32_SUB, LTEE, 20,
        LGET, 20, F32_MUL, LGET, 19, F32_ADD, LSET, 19,
        LGET, 13, ...I32_CONST(4), I32_ADD, LSET, 13,
        LGET, 8, ...I32_CONST(1), I32_ADD, LSET, 8,
        BR, 0,
      END,
      END,
      // invStd = 1 / sqrt(var * invCols + eps)
      ...f32Const(1), LGET, 19, LGET, 17, F32_MUL, LGET, 6, F32_ADD, F32_SQRT, F32_DIV,
      LTEE, 19, ...F32X4_SPLAT, LSET, 23,
      // Pass 3: normalize + scale + optional bias
      LGET, 11, LSET, 13,
      LGET, 3, LSET, 14,
      LGET, 4, LSET, 15,
      LGET, 12, LSET, 16,
      ...I32_CONST(0), LSET, 8,
      LGET, 4, ...I32_CONST(0), I32_GE_S,
      IF, 0x40,
        BLOCK, 0x40,
        LOOP, 0x40,
          LGET, 8, LGET, 9, I32_GE_S, BR_IF, 1,
          LGET, 16,
          LGET, 13, ...V128_LOAD(0), LGET, 22, ...F32X4_SUB, LGET, 23, ...F32X4_MUL,
          LGET, 14, ...V128_LOAD(0), ...F32X4_MUL,
          LGET, 15, ...V128_LOAD(0), ...F32X4_ADD,
          ...V128_STORE(0),
          LGET, 13, ...I32_CONST(16), I32_ADD, LSET, 13,
          LGET, 14, ...I32_CONST(16), I32_ADD, LSET, 14,
          LGET, 15, ...I32_CONST(16), I32_ADD, LSET, 15,
          LGET, 16, ...I32_CONST(16), I32_ADD, LSET, 16,
          LGET, 8, ...I32_CONST(4), I32_ADD, LSET, 8,
          BR, 0,
        END,
        END,
        BLOCK, 0x40,
        LOOP, 0x40,
          LGET, 8, LGET, 1, I32_GE_S, BR_IF, 1,
          LGET, 16,
          LGET, 13, ...F32_LOAD(), LGET, 18, F32_SUB, LGET, 19, F32_MUL,
          LGET, 14, ...F32_LOAD(), F32_MUL,
          LGET, 15, ...F32_LOAD(), F32_ADD,
          ...F32_STORE(),
          LGET, 13, ...I32_CONST(4), I32_ADD, LSET, 13,
          LGET, 14, ...I32_CONST(4), I32_ADD, LSET, 14,
          LGET, 15, ...I32_CONST(4), I32_ADD, LSET, 15,
          LGET, 16, ...I32_CONST(4), I32_ADD, LSET, 16,
          LGET, 8, ...I32_CONST(1), I32_ADD, LSET, 8,
          BR, 0,
        END,
        END,
      ELSE,
        BLOCK, 0x40,
        LOOP, 0x40,
          LGET, 8, LGET, 9, I32_GE_S, BR_IF, 1,
          LGET, 16,
          LGET, 13, ...V128_LOAD(0), LGET, 22, ...F32X4_SUB, LGET, 23, ...F32X4_MUL,
          LGET, 14, ...V128_LOAD(0), ...F32X4_MUL,
          ...V128_STORE(0),
          LGET, 13, ...I32_CONST(16), I32_ADD, LSET, 13,
          LGET, 14, ...I32_CONST(16), I32_ADD, LSET, 14,
          LGET, 16, ...I32_CONST(16), I32_ADD, LSET, 16,
          LGET, 8, ...I32_CONST(4), I32_ADD, LSET, 8,
          BR, 0,
        END,
        END,
        BLOCK, 0x40,
        LOOP, 0x40,
          LGET, 8, LGET, 1, I32_GE_S, BR_IF, 1,
          LGET, 16,
          LGET, 13, ...F32_LOAD(), LGET, 18, F32_SUB, LGET, 19, F32_MUL,
          LGET, 14, ...F32_LOAD(), F32_MUL,
          ...F32_STORE(),
          LGET, 13, ...I32_CONST(4), I32_ADD, LSET, 13,
          LGET, 14, ...I32_CONST(4), I32_ADD, LSET, 14,
          LGET, 16, ...I32_CONST(4), I32_ADD, LSET, 16,
          LGET, 8, ...I32_CONST(1), I32_ADD, LSET, 8,
          BR, 0,
        END,
        END,
      END,
      LGET, 7, ...I32_CONST(1), I32_ADD, LSET, 7,
      BR, 0,
    END,
    END,
  ];
  const func4 = encodeFunc([[10, I32], [4, F32], [4, V128]], lnBody);

  // =========================================================================
  // Func 5: add_bias_f32(rows=0, cols=1, xPtr=2, biasPtr=3)
  // X[r, c] += bias[c]（4-wide SIMD128 原地加偏置）
  // Locals (i32): 4=r, 5=c, 6=c4, 7=xCur, 8=bCur
  // =========================================================================
  const biasBody: number[] = [
    LGET, 1, ...I32_CONST(3), I32_SUB, LSET, 6,
    LGET, 2, LSET, 7,
    ...I32_CONST(0), LSET, 4,
    BLOCK, 0x40,
    LOOP, 0x40,
      LGET, 4, LGET, 0, I32_GE_S, BR_IF, 1,
      LGET, 3, LSET, 8,
      ...I32_CONST(0), LSET, 5,
      BLOCK, 0x40,
      LOOP, 0x40,
        LGET, 5, LGET, 6, I32_GE_S, BR_IF, 1,
        LGET, 7, LGET, 7, ...V128_LOAD(0), LGET, 8, ...V128_LOAD(0), ...F32X4_ADD, ...V128_STORE(0),
        LGET, 7, ...I32_CONST(16), I32_ADD, LSET, 7,
        LGET, 8, ...I32_CONST(16), I32_ADD, LSET, 8,
        LGET, 5, ...I32_CONST(4), I32_ADD, LSET, 5,
        BR, 0,
      END,
      END,
      BLOCK, 0x40,
      LOOP, 0x40,
        LGET, 5, LGET, 1, I32_GE_S, BR_IF, 1,
        LGET, 7, LGET, 7, ...F32_LOAD(), LGET, 8, ...F32_LOAD(), F32_ADD, ...F32_STORE(),
        LGET, 7, ...I32_CONST(4), I32_ADD, LSET, 7,
        LGET, 8, ...I32_CONST(4), I32_ADD, LSET, 8,
        LGET, 5, ...I32_CONST(1), I32_ADD, LSET, 5,
        BR, 0,
      END,
      END,
      LGET, 4, ...I32_CONST(1), I32_ADD, LSET, 4,
      BR, 0,
    END,
    END,
  ];
  const func5 = encodeFunc([[5, I32]], biasBody);

  const codeSec = section(10, [...uleb(6), ...func0, ...func1, ...func2, ...func3, ...func4, ...func5]);
  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...typeSec,
    ...funcSec,
    ...memSec,
    ...expSec,
    ...codeSec,
  ]);
}

interface WasmExports {
  memory: WebAssembly.Memory;
  sgemm_nn: (m: number, n: number, k: number, ap: number, bp: number, cp: number) => void;
  sgemm_nt: (m: number, n: number, k: number, ap: number, bp: number, cp: number) => void;
  im2col_k3_p1_l9: (n: number, cin: number, xp: number, colp: number) => void;
  conv_transpose_bias: (n: number, cout: number, l: number, sp: number, bp: number, dp: number) => void;
  layernorm_f32: (rows: number, cols: number, xp: number, wp: number, bp: number, op: number, eps: number) => void;
  add_bias_f32: (rows: number, cols: number, xp: number, bp: number) => void;
}

let cachedModule: WebAssembly.Module | null | undefined;
let cachedBytes: Uint8Array<ArrayBuffer> | null = null;

function loadKernelModule(): { mod: WebAssembly.Module; bytes: Uint8Array<ArrayBuffer> } | null {
  if (cachedModule !== undefined) {
    return cachedModule && cachedBytes ? { mod: cachedModule, bytes: cachedBytes } : null;
  }
  try {
    if (typeof WebAssembly === 'undefined') {
      cachedModule = null;
      return null;
    }
    let bytes: Uint8Array<ArrayBuffer> | null = null;
    try {
      const wasmUrl = new URL('./pureOnnxKernel.wasm', import.meta.url);
      if (existsSync(wasmUrl)) {
        const raw = readFileSync(wasmUrl);
        const copy = new Uint8Array(raw.byteLength);
        copy.set(raw);
        if (WebAssembly.validate(copy)) bytes = copy;
      }
    } catch {
      // 无文件系统或打包环境下自动回退内存编译
    }
    if (!bytes) {
      bytes = buildWasmSimdKernelBytes(64);
      if (!WebAssembly.validate(bytes)) {
        cachedModule = null;
        return null;
      }
    }
    cachedBytes = bytes;
    cachedModule = new WebAssembly.Module(bytes);
    return { mod: cachedModule, bytes };
  } catch {
    cachedModule = null;
    return null;
  }
}

/**
 * Per-Session 持久化 Wasm 线性内存推理引擎：
 * - 常量权重一次性 pin 到 [0 .. staticEnd)（字节偏移），推理期间零权重拷贝；
 * - 临时激活复用 [staticEnd ..) 刮擦区，零 GC 抖动；
 * - 会话 release() 时丢弃实例即可完整释放内存。
 */
export class WasmSessionArena {
  private readonly exports: WasmExports;
  private f32: Float32Array;
  private staticFloats = 0;

  constructor(mod: WebAssembly.Module) {
    const inst = new WebAssembly.Instance(mod);
    this.exports = inst.exports as unknown as WasmExports;
    this.f32 = new Float32Array(this.exports.memory.buffer);
  }

  private ensureFloats(neededFloats: number): void {
    const neededBytes = neededFloats * 4;
    const curBytes = this.exports.memory.buffer.byteLength;
    if (neededBytes > curBytes) {
      const extraPages = Math.ceil((neededBytes - curBytes) / 65536) + 32;
      this.exports.memory.grow(extraPages);
      this.f32 = new Float32Array(this.exports.memory.buffer);
    }
  }

  /** 将常量权重一次性固定到 Wasm 静态区，返回 16 字节对齐的 byte pointer。 */
  pin(data: Float32Array): number {
    const pos = (this.staticFloats + 3) & ~3;
    const end = pos + data.length;
    this.ensureFloats(end + 4);
    this.f32.set(data, pos);
    this.staticFloats = (end + 3) & ~3;
    return pos * 4;
  }

  /** 将 [K, N] 常量矩阵一次性预转置为 [N, K] 并固定到 Wasm 静态区，供零拷贝 4-row sgemm_nt 调用。 */
  pinTransposed2D(data: Float32Array, K: number, N: number): number {
    const pos = (this.staticFloats + 3) & ~3;
    const end = pos + K * N;
    this.ensureFloats(end + 4);
    const dst = this.f32;
    for (let k = 0; k < K; k++) {
      const srcRow = k * N;
      for (let n = 0; n < N; n++) {
        dst[pos + n * K + k] = data[srcRow + n];
      }
    }
    this.staticFloats = (end + 3) & ~3;
    return pos * 4;
  }

  /** 零权重拷贝 sgemm_nt: out[M, N] = a[M, K] @ W_pinned[N, K]^T (+ optional bias_pinned[N])。 */
  sgemmNT_pinned(
    M: number,
    N: number,
    K: number,
    a: Float32Array,
    aOff: number,
    wPtr: number,
    biasPtr: number,
    out: Float32Array,
    outOff: number,
  ): void {
    const aPos = this.staticFloats;
    const cPos = (aPos + M * K + 3) & ~3;
    this.ensureFloats(cPos + M * N + 4);
    this.f32.set(a.subarray(aOff, aOff + M * K), aPos);
    this.exports.sgemm_nt(M, N, K, aPos * 4, wPtr, cPos * 4);
    if (biasPtr >= 0) this.exports.add_bias_f32(M, N, cPos * 4, biasPtr);
    out.set(this.f32.subarray(cPos, cPos + M * N), outOff);
  }

  /** 零权重拷贝 Conv1d(k=1): out[N, Cout, L] = W_pinned[Cout, Cin] @ X[N, Cin, L] (+ optional bias)。 */
  conv1dK1_pinned(
    N: number,
    Cin: number,
    Cout: number,
    L: number,
    x: Float32Array,
    wPtr: number,
    bPtr: number,
    out: Float32Array,
  ): void {
    const xLen = Cin * L;
    const oLen = Cout * L;
    const xPos = this.staticFloats;
    const oPos = (xPos + xLen + 3) & ~3;
    this.ensureFloats(oPos + oLen + 4);
    for (let n = 0; n < N; n++) {
      this.f32.set(x.subarray(n * xLen, (n + 1) * xLen), xPos);
      this.f32.fill(0, oPos, oPos + oLen);
      this.exports.sgemm_nn(Cout, L, Cin, wPtr, xPos * 4, oPos * 4);
      if (bPtr >= 0) {
        const bStart = bPtr >>> 2;
        for (let co = 0; co < Cout; co++) {
          const bv = this.f32[bStart + co];
          const row = oPos + co * L;
          for (let l = 0; l < L; l++) this.f32[row + l] += bv;
        }
      }
      out.set(this.f32.subarray(oPos, oPos + oLen), n * oLen);
    }
  }

  /**
   * 全 Wasm 零拷贝 Conv1d(k=3, pad=1, L=9)：
   * X -> Wasm im2col_k3_p1_l9 -> 4-row SIMD128 sgemm_nt (pinned W) -> Wasm conv_transpose_bias -> out
   * 全程零 JS 循环、零权重拷贝、零中间 Float32Array 分配！
   */
  conv1dK3L9_pinned(
    N: number,
    Cin: number,
    Cout: number,
    x: Float32Array,
    wPtr: number,
    bPtr: number,
    out: Float32Array,
  ): void {
    const rows = N * 9;
    const kDim = Cin * 3;
    const xPos = this.staticFloats;
    const colPos = (xPos + N * Cin * 9 + 3) & ~3;
    const outTPos = (colPos + rows * kDim + 3) & ~3;
    const outPos = (outTPos + rows * Cout + 3) & ~3;
    this.ensureFloats(outPos + N * Cout * 9 + 4);
    this.f32.set(x, xPos);
    this.exports.im2col_k3_p1_l9(N, Cin, xPos * 4, colPos * 4);
    this.exports.sgemm_nt(rows, Cout, kDim, colPos * 4, wPtr, outTPos * 4);
    this.exports.conv_transpose_bias(N, Cout, 9, outTPos * 4, bPtr, outPos * 4);
    out.set(this.f32.subarray(outPos, outPos + N * Cout * 9));
  }

  /** 零权重拷贝 SIMD128 LayerNormalization。 */
  layerNorm_pinned(
    rows: number,
    cols: number,
    x: Float32Array,
    wPtr: number,
    bPtr: number,
    out: Float32Array,
    eps: number,
  ): void {
    const len = rows * cols;
    const xPos = this.staticFloats;
    const oPos = (xPos + len + 3) & ~3;
    this.ensureFloats(oPos + len + 4);
    this.f32.set(x, xPos);
    this.exports.layernorm_f32(rows, cols, xPos * 4, wPtr, bPtr, oPos * 4, eps);
    out.set(this.f32.subarray(oPos, oPos + len));
  }

  /** 通用动态矩阵乘 A @ B（用于 Q@K^T、Attn@V 等双动态张量）。 */
  sgemmNN(M: number, N: number, K: number, a: Float32Array, aOff: number, b: Float32Array, bOff: number, out: Float32Array, outOff: number): void {
    const aPos = this.staticFloats;
    const bPos = (aPos + M * K + 3) & ~3;
    const cPos = (bPos + K * N + 3) & ~3;
    this.ensureFloats(cPos + M * N + 4);
    this.f32.set(a.subarray(aOff, aOff + M * K), aPos);
    this.f32.set(b.subarray(bOff, bOff + K * N), bPos);
    this.f32.fill(0, cPos, cPos + M * N);
    this.exports.sgemm_nn(M, N, K, aPos * 4, bPos * 4, cPos * 4);
    out.set(this.f32.subarray(cPos, cPos + M * N), outOff);
  }

  /** 通用动态矩阵乘 A @ B^T。 */
  sgemmNT(M: number, N: number, K: number, a: Float32Array, aOff: number, b: Float32Array, bOff: number, out: Float32Array, outOff: number): void {
    const aPos = this.staticFloats;
    const bPos = (aPos + M * K + 3) & ~3;
    const cPos = (bPos + N * K + 3) & ~3;
    this.ensureFloats(cPos + M * N + 4);
    this.f32.set(a.subarray(aOff, aOff + M * K), aPos);
    this.f32.set(b.subarray(bOff, bOff + N * K), bPos);
    this.exports.sgemm_nt(M, N, K, aPos * 4, bPos * 4, cPos * 4);
    out.set(this.f32.subarray(cPos, cPos + M * N), outOff);
  }
}

export function createWasmSessionArena(): WasmSessionArena | null {
  const loaded = loadKernelModule();
  if (!loaded) return null;
  try {
    return new WasmSessionArena(loaded.mod);
  } catch {
    return null;
  }
}

export interface WasmSimdKernel {
  readonly bytes: Uint8Array<ArrayBuffer>;
  sgemmNN(M: number, N: number, K: number, a: Float32Array, aOff: number, b: Float32Array, bOff: number, out: Float32Array, outOff: number): void;
  sgemmNT(M: number, N: number, K: number, a: Float32Array, aOff: number, b: Float32Array, bOff: number, out: Float32Array, outOff: number): void;
}

let cachedKernel: WasmSimdKernel | null | undefined;

/** 全局便捷 SIMD 内核入口（向后兼容单元测试与无状态调用）。 */
export function getWasmSimdKernel(): WasmSimdKernel | null {
  if (cachedKernel !== undefined) return cachedKernel;
  const loaded = loadKernelModule();
  if (!loaded) {
    cachedKernel = null;
    return null;
  }
  const arena = new WasmSessionArena(loaded.mod);
  cachedKernel = {
    bytes: loaded.bytes,
    sgemmNN: (M, N, K, a, aOff, b, bOff, out, outOff) => arena.sgemmNN(M, N, K, a, aOff, b, bOff, out, outOff),
    sgemmNT: (M, N, K, a, aOff, b, bOff, out, outOff) => arena.sgemmNT(M, N, K, a, aOff, b, bOff, out, outOff),
  };
  return cachedKernel;
}
