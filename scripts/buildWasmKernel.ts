/** 编译并落盘零依赖纯二进制 WebAssembly SIMD128 算子内核 (pureOnnxKernel.wasm)。 */
import { writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { buildWasmSimdKernelBytes } from '../src/mahjong-core/inference/wasmSimdKernel.ts';

const outPath = resolve('src/mahjong-core/inference/pureOnnxKernel.wasm');
const bytes = buildWasmSimdKernelBytes(64);
if (!WebAssembly.validate(bytes)) {
  throw new Error('Wasm SIMD128 二进制校验失败');
}
writeFileSync(outPath, bytes);
console.log(`已编译生成独立 Wasm SIMD128 二进制内核: ${outPath} (${bytes.byteLength} bytes)`);
