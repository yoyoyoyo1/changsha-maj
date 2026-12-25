import type { Runtime } from './onnx.ts';
import { createWasmSessionArena, getWasmSimdKernel, type WasmSessionArena } from './wasmSimdKernel.ts';

/** IEEE-754 float16 (uint16) 无依赖精确转 float32，供半精度 FP16 ONNX 权重解码。 */
function float16ToFloat32(h: number): number {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

/** 零依赖纯 TypeScript ONNX 推理张量（兼容 loadPolicy Runtime 接口）。 */
export class PureOnnxTensor {
  readonly type: 'float32';
  readonly data: Float32Array;
  readonly dims: number[];

  constructor(type: 'float32', data: Float32Array, dims: number[]) {
    this.type = type;
    this.data = data;
    this.dims = dims.slice();
  }
}

interface InternalTensor {
  data: Float32Array;
  dims: number[];
  dtype: number; // 1=FLOAT, 6=INT32, 7=INT64, 9=BOOL
}

interface OnnxAttr {
  f?: number;
  i?: number;
  ints?: number[];
  t?: InternalTensor;
}

interface OnnxNode {
  op: string;
  inputs: string[];
  outputs: string[];
  attrs: Record<string, OnnxAttr>;
}

interface OnnxGraph {
  initializers: Map<string, InternalTensor>;
  nodes: OnnxNode[];
  outputs: string[];
}

const DECODER = new TextDecoder();

/** 解码 Protobuf 无符号变长整数（支持 64 位负数转有符号 JS 整数）。 */
function readVarint64(buf: Uint8Array, pos: number): { val: number; pos: number } {
  let lo = 0n;
  let shift = 0n;
  while (true) {
    const b = buf[pos++];
    lo |= BigInt(b & 0x7f) << shift;
    if ((b & 0x80) === 0) break;
    shift += 7n;
  }
  if (lo >= 0x8000000000000000n) lo -= 0x10000000000000000n;
  return { val: Number(lo), pos };
}

function readVarint32(buf: Uint8Array, pos: number): { val: number; pos: number } {
  let val = 0;
  let shift = 0;
  while (true) {
    const b = buf[pos++];
    val |= (b & 0x7f) << shift;
    if ((b & 0x80) === 0) break;
    shift += 7;
  }
  return { val: val >>> 0, pos };
}

function skipField(buf: Uint8Array, pos: number, wt: number): number {
  if (wt === 0) return readVarint64(buf, pos).pos;
  if (wt === 1) return pos + 8;
  if (wt === 2) {
    const r = readVarint32(buf, pos);
    return r.pos + r.val;
  }
  if (wt === 5) return pos + 4;
  throw new Error(`不支持的 Protobuf wire type: ${wt}`);
}

function decodeTensorProto(buf: Uint8Array): { name: string; tensor: InternalTensor } {
  const dims: number[] = [];
  let dtype = 1;
  let name = '';
  let raw: Uint8Array | null = null;
  const f32List: number[] = [];
  const iList: number[] = [];
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);

  let pos = 0;
  while (pos < buf.length) {
    const tag = readVarint32(buf, pos);
    pos = tag.pos;
    const fn = tag.val >>> 3;
    const wt = tag.val & 7;
    if (fn === 1) {
      if (wt === 0) {
        const v = readVarint64(buf, pos);
        dims.push(v.val);
        pos = v.pos;
      } else if (wt === 2) {
        const len = readVarint32(buf, pos);
        let p = len.pos;
        const end = p + len.val;
        while (p < end) {
          const v = readVarint64(buf, p);
          dims.push(v.val);
          p = v.pos;
        }
        pos = end;
      }
    } else if (fn === 2 && wt === 0) {
      const v = readVarint32(buf, pos);
      dtype = v.val;
      pos = v.pos;
    } else if (fn === 4) {
      if (wt === 5) {
        f32List.push(view.getFloat32(pos, true));
        pos += 4;
      } else if (wt === 2) {
        const len = readVarint32(buf, pos);
        for (let p = len.pos; p < len.pos + len.val; p += 4) f32List.push(view.getFloat32(p, true));
        pos = len.pos + len.val;
      }
    } else if (fn === 5 || fn === 7) {
      if (wt === 0) {
        const v = readVarint64(buf, pos);
        iList.push(v.val);
        pos = v.pos;
      } else if (wt === 2) {
        const len = readVarint32(buf, pos);
        let p = len.pos;
        const end = p + len.val;
        while (p < end) {
          const v = readVarint64(buf, p);
          iList.push(v.val);
          p = v.pos;
        }
        pos = end;
      }
    } else if (fn === 8 && wt === 2) {
      const len = readVarint32(buf, pos);
      name = DECODER.decode(buf.subarray(len.pos, len.pos + len.val));
      pos = len.pos + len.val;
    } else if (fn === 9 && wt === 2) {
      const len = readVarint32(buf, pos);
      raw = buf.subarray(len.pos, len.pos + len.val);
      pos = len.pos + len.val;
    } else if (fn === 10) {
      if (wt === 1) {
        f32List.push(view.getFloat64(pos, true));
        pos += 8;
      } else if (wt === 2) {
        const len = readVarint32(buf, pos);
        for (let p = len.pos; p < len.pos + len.val; p += 8) f32List.push(view.getFloat64(p, true));
        pos = len.pos + len.val;
      }
    } else {
      pos = skipField(buf, pos, wt);
    }
  }

  let data: Float32Array;
  if (raw) {
    const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
    if (dtype === 1) {
      data = new Float32Array(raw.byteLength / 4);
      for (let i = 0; i < data.length; i++) data[i] = dv.getFloat32(i * 4, true);
    } else if (dtype === 7) {
      data = new Float32Array(raw.byteLength / 8);
      for (let i = 0; i < data.length; i++) data[i] = Number(dv.getBigInt64(i * 8, true));
    } else if (dtype === 6) {
      data = new Float32Array(raw.byteLength / 4);
      for (let i = 0; i < data.length; i++) data[i] = dv.getInt32(i * 4, true);
    } else if (dtype === 9) {
      data = new Float32Array(raw.byteLength);
      for (let i = 0; i < data.length; i++) data[i] = raw[i] ? 1 : 0;
    } else if (dtype === 10) {
      data = new Float32Array(raw.byteLength / 2);
      for (let i = 0; i < data.length; i++) data[i] = float16ToFloat32(dv.getUint16(i * 2, true));
    } else if (dtype === 11) {
      data = new Float32Array(raw.byteLength / 8);
      for (let i = 0; i < data.length; i++) data[i] = dv.getFloat64(i * 8, true);
    } else {
      throw new Error(`不支持的 ONNX Tensor 数据类型: ${dtype}`);
    }
  } else if (f32List.length > 0) {
    data = Float32Array.from(f32List);
  } else if (iList.length > 0) {
    data = Float32Array.from(iList);
  } else {
    const size = dims.reduce((a, b) => a * b, 1);
    data = new Float32Array(size);
  }

  // FP16/FP64 权重已解码为 Float32Array，统一标为 dtype=1 以便全部驻留 Wasm SIMD128 高速权重区
  const outDtype = dtype === 10 || dtype === 11 ? 1 : dtype;
  return { name, tensor: { data, dims, dtype: outDtype } };
}

function decodeAttributeProto(buf: Uint8Array): { name: string; attr: OnnxAttr } {
  let name = '';
  const attr: OnnxAttr = {};
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  let pos = 0;
  while (pos < buf.length) {
    const tag = readVarint32(buf, pos);
    pos = tag.pos;
    const fn = tag.val >>> 3;
    const wt = tag.val & 7;
    if (fn === 1 && wt === 2) {
      const len = readVarint32(buf, pos);
      name = DECODER.decode(buf.subarray(len.pos, len.pos + len.val));
      pos = len.pos + len.val;
    } else if (fn === 2 && wt === 5) {
      attr.f = view.getFloat32(pos, true);
      pos += 4;
    } else if (fn === 3 && wt === 0) {
      const v = readVarint64(buf, pos);
      attr.i = v.val;
      pos = v.pos;
    } else if (fn === 5 && wt === 2) {
      const len = readVarint32(buf, pos);
      attr.t = decodeTensorProto(buf.subarray(len.pos, len.pos + len.val)).tensor;
      pos = len.pos + len.val;
    } else if (fn === 8) {
      attr.ints ??= [];
      if (wt === 0) {
        const v = readVarint64(buf, pos);
        attr.ints.push(v.val);
        pos = v.pos;
      } else if (wt === 2) {
        const len = readVarint32(buf, pos);
        let p = len.pos;
        const end = p + len.val;
        while (p < end) {
          const v = readVarint64(buf, p);
          attr.ints.push(v.val);
          p = v.pos;
        }
        pos = end;
      }
    } else {
      pos = skipField(buf, pos, wt);
    }
  }
  return { name, attr };
}

function decodeNodeProto(buf: Uint8Array): OnnxNode {
  const inputs: string[] = [];
  const outputs: string[] = [];
  let op = '';
  const attrs: Record<string, OnnxAttr> = {};
  let pos = 0;
  while (pos < buf.length) {
    const tag = readVarint32(buf, pos);
    pos = tag.pos;
    const fn = tag.val >>> 3;
    const wt = tag.val & 7;
    if (fn === 1 && wt === 2) {
      const len = readVarint32(buf, pos);
      inputs.push(DECODER.decode(buf.subarray(len.pos, len.pos + len.val)));
      pos = len.pos + len.val;
    } else if (fn === 2 && wt === 2) {
      const len = readVarint32(buf, pos);
      outputs.push(DECODER.decode(buf.subarray(len.pos, len.pos + len.val)));
      pos = len.pos + len.val;
    } else if (fn === 4 && wt === 2) {
      const len = readVarint32(buf, pos);
      op = DECODER.decode(buf.subarray(len.pos, len.pos + len.val));
      pos = len.pos + len.val;
    } else if (fn === 5 && wt === 2) {
      const len = readVarint32(buf, pos);
      const { name, attr } = decodeAttributeProto(buf.subarray(len.pos, len.pos + len.val));
      attrs[name] = attr;
      pos = len.pos + len.val;
    } else {
      pos = skipField(buf, pos, wt);
    }
  }
  return { op, inputs, outputs, attrs };
}

function decodeNameFromValueInfo(buf: Uint8Array): string {
  let pos = 0;
  while (pos < buf.length) {
    const tag = readVarint32(buf, pos);
    pos = tag.pos;
    const fn = tag.val >>> 3;
    const wt = tag.val & 7;
    if (fn === 1 && wt === 2) {
      const len = readVarint32(buf, pos);
      return DECODER.decode(buf.subarray(len.pos, len.pos + len.val));
    }
    pos = skipField(buf, pos, wt);
  }
  return '';
}

function parseOnnxModel(bytes: Uint8Array): OnnxGraph {
  let graphBuf: Uint8Array | null = null;
  let pos = 0;
  while (pos < bytes.length) {
    const tag = readVarint32(bytes, pos);
    pos = tag.pos;
    const fn = tag.val >>> 3;
    const wt = tag.val & 7;
    if (fn === 7 && wt === 2) {
      const len = readVarint32(bytes, pos);
      graphBuf = bytes.subarray(len.pos, len.pos + len.val);
      break;
    }
    pos = skipField(bytes, pos, wt);
  }
  if (!graphBuf) throw new Error('无效的 ONNX 文件：缺少 GraphProto');

  const initializers = new Map<string, InternalTensor>();
  const nodes: OnnxNode[] = [];
  const outputs: string[] = [];
  pos = 0;
  while (pos < graphBuf.length) {
    const tag = readVarint32(graphBuf, pos);
    pos = tag.pos;
    const fn = tag.val >>> 3;
    const wt = tag.val & 7;
    if (fn === 1 && wt === 2) {
      const len = readVarint32(graphBuf, pos);
      nodes.push(decodeNodeProto(graphBuf.subarray(len.pos, len.pos + len.val)));
      pos = len.pos + len.val;
    } else if (fn === 5 && wt === 2) {
      const len = readVarint32(graphBuf, pos);
      const { name, tensor } = decodeTensorProto(graphBuf.subarray(len.pos, len.pos + len.val));
      initializers.set(name, tensor);
      pos = len.pos + len.val;
    } else if (fn === 12 && wt === 2) {
      const len = readVarint32(graphBuf, pos);
      outputs.push(decodeNameFromValueInfo(graphBuf.subarray(len.pos, len.pos + len.val)));
      pos = len.pos + len.val;
    } else {
      pos = skipField(graphBuf, pos, wt);
    }
  }
  return { initializers, nodes, outputs };
}

// ==================== Tensor Ops ====================

function totalSize(dims: number[]): number {
  let n = 1;
  for (let i = 0; i < dims.length; i++) n *= dims[i];
  return n;
}

function stridesFor(dims: number[]): number[] {
  const s = new Array<number>(dims.length);
  let acc = 1;
  for (let i = dims.length - 1; i >= 0; i--) {
    s[i] = acc;
    acc *= dims[i];
  }
  return s;
}

function broadcastShape(a: number[], b: number[]): number[] {
  const rank = Math.max(a.length, b.length);
  const out = new Array<number>(rank);
  for (let i = 0; i < rank; i++) {
    const da = a[a.length - 1 - i] ?? 1;
    const db = b[b.length - 1 - i] ?? 1;
    if (da !== db && da !== 1 && db !== 1) throw new Error(`广播维度不兼容: [${a}] vs [${b}]`);
    out[rank - 1 - i] = Math.max(da, db);
  }
  return out;
}

function broadcastStrides(dims: number[], outRank: number): number[] {
  const s = stridesFor(dims);
  const out = new Array<number>(outRank).fill(0);
  const pad = outRank - dims.length;
  for (let i = 0; i < dims.length; i++) {
    out[pad + i] = dims[i] === 1 ? 0 : s[i];
  }
  return out;
}

function binaryOp(
  a: InternalTensor,
  b: InternalTensor,
  fn: (x: number, y: number) => number,
  outDtype = 1,
): InternalTensor {
  if (a.dims.length === b.dims.length && a.dims.every((d, i) => d === b.dims[i])) {
    const out = new Float32Array(a.data.length);
    const ad = a.data;
    const bd = b.data;
    for (let i = 0; i < out.length; i++) out[i] = fn(ad[i], bd[i]);
    return { data: out, dims: a.dims.slice(), dtype: outDtype };
  }
  if (b.data.length === 1) {
    const out = new Float32Array(a.data.length);
    const ad = a.data;
    const bv = b.data[0];
    for (let i = 0; i < out.length; i++) out[i] = fn(ad[i], bv);
    return { data: out, dims: a.dims.slice(), dtype: outDtype };
  }
  if (a.data.length === 1) {
    const out = new Float32Array(b.data.length);
    const av = a.data[0];
    const bd = b.data;
    for (let i = 0; i < out.length; i++) out[i] = fn(av, bd[i]);
    return { data: out, dims: b.dims.slice(), dtype: outDtype };
  }
  const dims = broadcastShape(a.dims, b.dims);
  const rank = dims.length;
  const n = totalSize(dims);
  const out = new Float32Array(n);
  const sa = broadcastStrides(a.dims, rank);
  const sb = broadcastStrides(b.dims, rank);
  const so = stridesFor(dims);
  const ad = a.data;
  const bd = b.data;
  for (let idx = 0; idx < n; idx++) {
    let rem = idx;
    let ia = 0;
    let ib = 0;
    for (let d = 0; d < rank; d++) {
      const c = (rem / so[d]) | 0;
      rem -= c * so[d];
      ia += c * sa[d];
      ib += c * sb[d];
    }
    out[idx] = fn(ad[ia], bd[ib]);
  }
  return { data: out, dims, dtype: outDtype };
}

function whereOp(cond: InternalTensor, x: InternalTensor, y: InternalTensor): InternalTensor {
  const dims = broadcastShape(broadcastShape(cond.dims, x.dims), y.dims);
  const rank = dims.length;
  const n = totalSize(dims);
  const out = new Float32Array(n);
  const sc = broadcastStrides(cond.dims, rank);
  const sx = broadcastStrides(x.dims, rank);
  const sy = broadcastStrides(y.dims, rank);
  const so = stridesFor(dims);
  for (let idx = 0; idx < n; idx++) {
    let rem = idx;
    let ic = 0;
    let ix = 0;
    let iy = 0;
    for (let d = 0; d < rank; d++) {
      const c = (rem / so[d]) | 0;
      rem -= c * so[d];
      ic += c * sc[d];
      ix += c * sx[d];
      iy += c * sy[d];
    }
    out[idx] = cond.data[ic] ? x.data[ix] : y.data[iy];
  }
  return { data: out, dims, dtype: x.dtype };
}

interface PinnedWasmPlan {
  arena: WasmSessionArena;
  raw: Map<string, number>;
  trans2D: Map<string, number>;
}

/** 会话创建时一次性将全部 Conv/Gemm/MatMul/LayerNorm 常量权重固定至 Wasm 静态区，推理零权重拷贝。 */
function buildPinnedPlan(graph: OnnxGraph): PinnedWasmPlan | null {
  const arena = createWasmSessionArena();
  if (!arena) return null;
  const raw = new Map<string, number>();
  const trans2D = new Map<string, number>();
  // 识别 Transpose(2D initializer, perm=[1,0]) 常量折叠，避免推理期重复转置大权重
  const transposedInitSource = new Map<string, string>();
  for (const node of graph.nodes) {
    if (node.op === 'Transpose' && node.inputs.length === 1) {
      const srcName = node.inputs[0];
      const srcT = graph.initializers.get(srcName);
      const perm = node.attrs.perm?.ints;
      if (srcT && srcT.dtype === 1 && srcT.dims.length === 2 && (!perm || (perm.length === 2 && perm[0] === 1 && perm[1] === 0))) {
        transposedInitSource.set(node.outputs[0], srcName);
      }
    }
  }
  const pinRaw = (name?: string) => {
    if (!name || raw.has(name)) return;
    const t = graph.initializers.get(name);
    if (t && t.dtype === 1 && t.data.length > 0) raw.set(name, arena.pin(t.data));
  };
  const pinTrans = (name?: string) => {
    if (!name || trans2D.has(name)) return;
    const foldedSrc = transposedInitSource.get(name);
    if (foldedSrc) {
      pinRaw(foldedSrc);
      const ptr = raw.get(foldedSrc);
      if (ptr !== undefined) trans2D.set(name, ptr);
      return;
    }
    const t = graph.initializers.get(name);
    if (t && t.dtype === 1 && t.dims.length === 2 && t.data.length > 0) {
      trans2D.set(name, arena.pinTransposed2D(t.data, t.dims[0], t.dims[1]));
    }
  };

  for (const node of graph.nodes) {
    if (node.op === 'Conv') {
      pinRaw(node.inputs[1]);
      pinRaw(node.inputs[2]);
    } else if (node.op === 'Gemm') {
      const transB = (node.attrs.transB?.i ?? 0) !== 0;
      if (transB) pinRaw(node.inputs[1]);
      else pinTrans(node.inputs[1]);
      pinRaw(node.inputs[2]);
    } else if (node.op === 'MatMul') {
      pinTrans(node.inputs[1]);
    } else if (node.op === 'LayerNormalization') {
      pinRaw(node.inputs[1]);
      pinRaw(node.inputs[2]);
    }
  }
  return { arena, raw, trans2D };
}

function conv1dOp(
  x: InternalTensor,
  w: InternalTensor,
  b: InternalTensor | null,
  attrs: Record<string, OnnxAttr>,
  plan: PinnedWasmPlan | null = null,
  wName?: string,
  bName?: string,
): InternalTensor {
  const [N, Cin, Lin] = x.dims;
  const [Cout, wCin, K] = w.dims;
  const group = attrs.group?.i ?? 1;
  if (group !== 1 || wCin !== Cin) throw new Error(`暂不支持分组卷积 group=${group}`);
  const stride = attrs.strides?.ints?.[0] ?? 1;
  const dilation = attrs.dilations?.ints?.[0] ?? 1;
  const padL = attrs.pads?.ints?.[0] ?? 0;
  const padR = attrs.pads?.ints?.[1] ?? padL;
  const Lout = Math.floor((Lin + padL + padR - dilation * (K - 1) - 1) / stride + 1);
  const out = new Float32Array(N * Cout * Lout);
  const xd = x.data;
  const wd = w.data;
  const bd = b ? b.data : null;

  if (K === 1 && stride === 1 && padL === 0 && Lin === 9) {
    for (let n = 0; n < N; n++) {
      const xBase = n * Cin * 9;
      const oBase = n * Cout * 9;
      for (let co = 0; co < Cout; co++) {
        const bias = bd ? bd[co] : 0;
        let o0 = bias, o1 = bias, o2 = bias, o3 = bias, o4 = bias, o5 = bias, o6 = bias, o7 = bias, o8 = bias;
        const wBase = co * Cin;
        for (let ci = 0; ci < Cin; ci++) {
          const wv = wd[wBase + ci];
          const xc = xBase + ci * 9;
          o0 += wv * xd[xc];     o1 += wv * xd[xc + 1]; o2 += wv * xd[xc + 2];
          o3 += wv * xd[xc + 3]; o4 += wv * xd[xc + 4]; o5 += wv * xd[xc + 5];
          o6 += wv * xd[xc + 6]; o7 += wv * xd[xc + 7]; o8 += wv * xd[xc + 8];
        }
        const oc = oBase + co * 9;
        out[oc] = o0;     out[oc + 1] = o1; out[oc + 2] = o2;
        out[oc + 3] = o3; out[oc + 4] = o4; out[oc + 5] = o5;
        out[oc + 6] = o6; out[oc + 7] = o7; out[oc + 8] = o8;
      }
    }
    return { data: out, dims: [N, Cout, 9], dtype: 1 };
  }

  const simd = getWasmSimdKernel();
  const wPtr = plan && wName ? (plan.raw.get(wName) ?? -1) : -1;
  const bPtr = plan && bName ? (plan.raw.get(bName) ?? -1) : -1;
  if (K === 3 && stride === 1 && dilation === 1 && padL === 1 && padR === 1 && Lin === 9) {
    // 零拷贝全 Wasm 路径：im2col + 4-row SIMD128 sgemm_nt + 转置加偏置全程留在 Wasm 线性内存中！
    if (plan && wPtr >= 0 && (!b || bPtr >= 0) && N * Cout * Cin * 27 >= 16384) {
      plan.arena.conv1dK3L9_pinned(N, Cin, Cout, xd, wPtr, bPtr, out);
      return { data: out, dims: [N, Cout, 9], dtype: 1 };
    }
    // 兼容无 plan 回退路径
    if (simd && N * Cout * Cin * 27 >= 32768) {
      const kDim = Cin * 3;
      const rows = N * 9;
      const col = new Float32Array(rows * kDim);
      for (let n = 0; n < N; n++) {
        const xBase = n * Cin * 9;
        for (let ci = 0; ci < Cin; ci++) {
          const xc = xBase + ci * 9;
          const x0 = xd[xc], x1 = xd[xc + 1], x2 = xd[xc + 2], x3 = xd[xc + 3], x4 = xd[xc + 4],
            x5 = xd[xc + 5], x6 = xd[xc + 6], x7 = xd[xc + 7], x8 = xd[xc + 8];
          const r0 = (n * 9) * kDim + ci * 3;
          col[r0 + 1] = x0; col[r0 + 2] = x1;
          const r1 = r0 + kDim; col[r1] = x0; col[r1 + 1] = x1; col[r1 + 2] = x2;
          const r2 = r1 + kDim; col[r2] = x1; col[r2 + 1] = x2; col[r2 + 2] = x3;
          const r3 = r2 + kDim; col[r3] = x2; col[r3 + 1] = x3; col[r3 + 2] = x4;
          const r4 = r3 + kDim; col[r4] = x3; col[r4 + 1] = x4; col[r4 + 2] = x5;
          const r5 = r4 + kDim; col[r5] = x4; col[r5 + 1] = x5; col[r5 + 2] = x6;
          const r6 = r5 + kDim; col[r6] = x5; col[r6 + 1] = x6; col[r6 + 2] = x7;
          const r7 = r6 + kDim; col[r7] = x6; col[r7 + 1] = x7; col[r7 + 2] = x8;
          const r8 = r7 + kDim; col[r8] = x7; col[r8 + 1] = x8;
        }
      }
      const outT = new Float32Array(rows * Cout);
      simd.sgemmNT(rows, Cout, kDim, col, 0, wd, 0, outT, 0);
      for (let n = 0; n < N; n++) {
        const oBase = n * Cout * 9;
        const tBase = n * 9 * Cout;
        for (let co = 0; co < Cout; co++) {
          const bias = bd ? bd[co] : 0;
          const oc = oBase + co * 9;
          for (let l = 0; l < 9; l++) out[oc + l] = outT[tBase + l * Cout + co] + bias;
        }
      }
      return { data: out, dims: [N, Cout, 9], dtype: 1 };
    }
    for (let n = 0; n < N; n++) {
      const xBase = n * Cin * 9;
      const oBase = n * Cout * 9;
      for (let co = 0; co < Cout; co++) {
        const bias = bd ? bd[co] : 0;
        let o0 = bias, o1 = bias, o2 = bias, o3 = bias, o4 = bias, o5 = bias, o6 = bias, o7 = bias, o8 = bias;
        const wCoBase = co * Cin * 3;
        for (let ci = 0; ci < Cin; ci++) {
          const wb = wCoBase + ci * 3;
          const w0 = wd[wb], w1 = wd[wb + 1], w2 = wd[wb + 2];
          const xc = xBase + ci * 9;
          const x0 = xd[xc],     x1 = xd[xc + 1], x2 = xd[xc + 2];
          const x3 = xd[xc + 3], x4 = xd[xc + 4], x5 = xd[xc + 5];
          const x6 = xd[xc + 6], x7 = xd[xc + 7], x8 = xd[xc + 8];
          o0 += w1 * x0 + w2 * x1;
          o1 += w0 * x0 + w1 * x1 + w2 * x2;
          o2 += w0 * x1 + w1 * x2 + w2 * x3;
          o3 += w0 * x2 + w1 * x3 + w2 * x4;
          o4 += w0 * x3 + w1 * x4 + w2 * x5;
          o5 += w0 * x4 + w1 * x5 + w2 * x6;
          o6 += w0 * x5 + w1 * x6 + w2 * x7;
          o7 += w0 * x6 + w1 * x7 + w2 * x8;
          o8 += w0 * x7 + w1 * x8;
        }
        const oc = oBase + co * 9;
        out[oc] = o0;     out[oc + 1] = o1; out[oc + 2] = o2;
        out[oc + 3] = o3; out[oc + 4] = o4; out[oc + 5] = o5;
        out[oc + 6] = o6; out[oc + 7] = o7; out[oc + 8] = o8;
      }
    }
    return { data: out, dims: [N, Cout, 9], dtype: 1 };
  }

  if (K === 1 && stride === 1 && padL === 0) {
    if (plan && wPtr >= 0 && (!b || bPtr >= 0) && Cout * Lin * Cin >= 4096) {
      plan.arena.conv1dK1_pinned(N, Cin, Cout, Lout, xd, wPtr, bPtr, out);
      return { data: out, dims: [N, Cout, Lout], dtype: 1 };
    }
    if (simd && Cout * Lin * Cin >= 8192) {
      for (let n = 0; n < N; n++) {
        const xOff = n * Cin * Lin;
        const oOff = n * Cout * Lout;
        simd.sgemmNN(Cout, Lout, Cin, wd, 0, xd, xOff, out, oOff);
        if (bd) {
          for (let co = 0; co < Cout; co++) {
            const bias = bd[co];
            const ocBase = oOff + co * Lout;
            for (let l = 0; l < Lout; l++) out[ocBase + l] += bias;
          }
        }
      }
      return { data: out, dims: [N, Cout, Lout], dtype: 1 };
    }
    for (let n = 0; n < N; n++) {
      const xBase = n * Cin * Lin;
      const oBase = n * Cout * Lout;
      for (let co = 0; co < Cout; co++) {
        const bias = bd ? bd[co] : 0;
        const wBase = co * Cin;
        const ocBase = oBase + co * Lout;
        for (let l = 0; l < Lout; l++) out[ocBase + l] = bias;
        for (let ci = 0; ci < Cin; ci++) {
          const wv = wd[wBase + ci];
          const xcBase = xBase + ci * Lin;
          for (let l = 0; l < Lout; l++) out[ocBase + l] += wv * xd[xcBase + l];
        }
      }
    }
    return { data: out, dims: [N, Cout, Lout], dtype: 1 };
  }

  for (let n = 0; n < N; n++) {
    const xBase = n * Cin * Lin;
    const oBase = n * Cout * Lout;
    for (let co = 0; co < Cout; co++) {
      const bias = bd ? bd[co] : 0;
      const wCoBase = co * Cin * K;
      const ocBase = oBase + co * Lout;
      for (let l = 0; l < Lout; l++) out[ocBase + l] = bias;
      for (let ci = 0; ci < Cin; ci++) {
        const wBase = wCoBase + ci * K;
        const xcBase = xBase + ci * Lin;
        for (let k = 0; k < K; k++) {
          const wv = wd[wBase + k];
          const kOff = k * dilation - padL;
          for (let l = 0; l < Lout; l++) {
            const il = l * stride + kOff;
            if (il >= 0 && il < Lin) out[ocBase + l] += wv * xd[xcBase + il];
          }
        }
      }
    }
  }
  return { data: out, dims: [N, Cout, Lout], dtype: 1 };
}

function gemmOp(
  a: InternalTensor,
  b: InternalTensor,
  c: InternalTensor | null,
  attrs: Record<string, OnnxAttr>,
  plan: PinnedWasmPlan | null = null,
  bName?: string,
  cName?: string,
): InternalTensor {
  const transA = (attrs.transA?.i ?? 0) !== 0;
  const transB = (attrs.transB?.i ?? 0) !== 0;
  const alpha = attrs.alpha?.f ?? 1;
  const beta = attrs.beta?.f ?? 1;
  const M = transA ? a.dims[1] : a.dims[0];
  const K = transA ? a.dims[0] : a.dims[1];
  const N = transB ? b.dims[0] : b.dims[1];
  const out = new Float32Array(M * N);
  const ad = a.data;
  const bd = b.data;
  const cd = c ? c.data : null;

  // 零权重拷贝持久化 Wasm 路径（所有预固定的线性层直奔 4-row SIMD128 sgemm_nt）
  if (plan && !transA && alpha === 1 && M * N * K >= 2048) {
    const wPtr = transB
      ? (bName ? (plan.raw.get(bName) ?? -1) : -1)
      : (bName ? (plan.trans2D.get(bName) ?? -1) : -1);
    if (wPtr >= 0) {
      const canWasmBias = Boolean(cd && beta === 1 && cd.length === N && cName && plan.raw.has(cName));
      const biasPtr = canWasmBias ? plan.raw.get(cName!)! : -1;
      plan.arena.sgemmNT_pinned(M, N, K, ad, 0, wPtr, biasPtr, out, 0);
      if (cd && beta !== 0 && !canWasmBias) {
        if (cd.length === N) {
          for (let m = 0; m < M; m++) {
            const row = m * N;
            for (let n = 0; n < N; n++) out[row + n] += beta * cd[n];
          }
        } else if (cd.length === 1) {
          const b0 = beta * cd[0];
          for (let i = 0; i < out.length; i++) out[i] += b0;
        } else {
          for (let i = 0; i < out.length; i++) out[i] += beta * cd[i];
        }
      }
      return { data: out, dims: [M, N], dtype: 1 };
    }
  }

  const simd = getWasmSimdKernel();
  if (simd && !transA && M * N * K >= 4096) {
    if (transB) simd.sgemmNT(M, N, K, ad, 0, bd, 0, out, 0);
    else simd.sgemmNN(M, N, K, ad, 0, bd, 0, out, 0);
    if (alpha !== 1) {
      for (let i = 0; i < out.length; i++) out[i] *= alpha;
    }
    if (cd && beta !== 0) {
      if (cd.length === N) {
        for (let m = 0; m < M; m++) {
          const row = m * N;
          for (let n = 0; n < N; n++) out[row + n] += beta * cd[n];
        }
      } else if (cd.length === 1) {
        const b0 = beta * cd[0];
        for (let i = 0; i < out.length; i++) out[i] += b0;
      } else {
        for (let i = 0; i < out.length; i++) out[i] += beta * cd[i];
      }
    }
    return { data: out, dims: [M, N], dtype: 1 };
  }

  for (let m = 0; m < M; m++) {
    for (let n = 0; n < N; n++) {
      let sum = 0;
      if (!transA && transB) {
        const aOff = m * K;
        const bOff = n * K;
        for (let k = 0; k < K; k++) sum += ad[aOff + k] * bd[bOff + k];
      } else if (!transA && !transB) {
        const aOff = m * K;
        for (let k = 0; k < K; k++) sum += ad[aOff + k] * bd[k * N + n];
      } else if (transA && !transB) {
        for (let k = 0; k < K; k++) sum += ad[k * M + m] * bd[k * N + n];
      } else {
        const bOff = n * K;
        for (let k = 0; k < K; k++) sum += ad[k * M + m] * bd[bOff + k];
      }
      let val = alpha * sum;
      if (cd && beta !== 0) {
        const cVal = cd.length === N ? cd[n] : cd.length === 1 ? cd[0] : cd[m * N + n];
        val += beta * cVal;
      }
      out[m * N + n] = val;
    }
  }
  return { data: out, dims: [M, N], dtype: 1 };
}

function matmulOp(
  a: InternalTensor,
  b: InternalTensor,
  plan: PinnedWasmPlan | null = null,
  bName?: string,
): InternalTensor {
  const aRank = a.dims.length;
  const bRank = b.dims.length;
  if (aRank === 2 && bRank === 2) return gemmOp(a, b, null, {}, plan, bName);
  const M = a.dims[aRank - 2];
  const K = a.dims[aRank - 1];
  const N = b.dims[bRank - 1];
  // 高频 Transformer nn.Linear 路径: A[..., K] @ W_const[K, N] -> 展平所有前导维一次性零拷贝 4-row sgemm_nt！
  if (plan && bRank === 2 && bName) {
    const wTPtr = plan.trans2D.get(bName);
    if (wTPtr !== undefined) {
      const mTotal = a.data.length / K;
      const outDims = [...a.dims.slice(0, -1), N];
      const out = new Float32Array(mTotal * N);
      plan.arena.sgemmNT_pinned(mTotal, N, K, a.data, 0, wTPtr, -1, out, 0);
      return { data: out, dims: outDims, dtype: 1 };
    }
  }
  const batchDims = broadcastShape(a.dims.slice(0, -2), b.dims.slice(0, -2));
  const batchSize = totalSize(batchDims);
  const outDims = [...batchDims, M, N];
  const out = new Float32Array(batchSize * M * N);
  const sa = broadcastStrides(a.dims.slice(0, -2), batchDims.length);
  const sb = broadcastStrides(b.dims.slice(0, -2), batchDims.length);
  const so = stridesFor(batchDims);
  const ad = a.data;
  const bd = b.data;
  const simd = getWasmSimdKernel();
  const useSimd = Boolean(simd && M * N * K >= 4096);
  for (let bi = 0; bi < batchSize; bi++) {
    let rem = bi;
    let aBatch = 0;
    let bBatch = 0;
    for (let d = 0; d < batchDims.length; d++) {
      const c = (rem / so[d]) | 0;
      rem -= c * so[d];
      aBatch += c * sa[d];
      bBatch += c * sb[d];
    }
    const aBase = aBatch * M * K;
    const bBase = bBatch * K * N;
    const oBase = bi * M * N;
    if (useSimd) {
      simd!.sgemmNN(M, N, K, ad, aBase, bd, bBase, out, oBase);
      continue;
    }
    for (let m = 0; m < M; m++) {
      const aRow = aBase + m * K;
      const oRow = oBase + m * N;
      for (let k = 0; k < K; k++) {
        const av = ad[aRow + k];
        const bRow = bBase + k * N;
        for (let n = 0; n < N; n++) out[oRow + n] += av * bd[bRow + n];
      }
    }
  }
  return { data: out, dims: outDims, dtype: 1 };
}

function reduceMeanOp(x: InternalTensor, axesInput: InternalTensor | null, attrs: Record<string, OnnxAttr>): InternalTensor {
  const rank = x.dims.length;
  const rawAxes = axesInput ? Array.from(axesInput.data, (v) => Math.trunc(v)) : (attrs.axes?.ints ?? []);
  const axes = new Set(rawAxes.map((a) => (a < 0 ? a + rank : a)));
  if (axes.size === 0) for (let i = 0; i < rank; i++) axes.add(i);
  const keepdims = (attrs.keepdims?.i ?? 1) !== 0;

  const outDims: number[] = [];
  const reducedDims: number[] = [];
  let reduceCount = 1;
  for (let i = 0; i < rank; i++) {
    if (axes.has(i)) {
      reduceCount *= x.dims[i];
      reducedDims.push(1);
      if (keepdims) outDims.push(1);
    } else {
      reducedDims.push(x.dims[i]);
      outDims.push(x.dims[i]);
    }
  }
  const out = new Float32Array(totalSize(outDims));
  const sx = stridesFor(x.dims);
  const sr = stridesFor(reducedDims);
  const xd = x.data;
  for (let idx = 0; idx < xd.length; idx++) {
    let rem = idx;
    let oi = 0;
    for (let d = 0; d < rank; d++) {
      const c = (rem / sx[d]) | 0;
      rem -= c * sx[d];
      if (!axes.has(d)) oi += c * sr[d];
    }
    out[oi] += xd[idx];
  }
  const inv = 1 / reduceCount;
  for (let i = 0; i < out.length; i++) out[i] *= inv;
  return { data: out, dims: outDims, dtype: 1 };
}

function transposeOp(x: InternalTensor, attrs: Record<string, OnnxAttr>): InternalTensor {
  const rank = x.dims.length;
  const perm = attrs.perm?.ints ?? Array.from({ length: rank }, (_, i) => rank - 1 - i);
  const outDims = perm.map((p) => x.dims[p]);
  const out = new Float32Array(x.data.length);
  const sx = stridesFor(x.dims);
  const so = stridesFor(outDims);
  const xd = x.data;
  for (let oi = 0; oi < out.length; oi++) {
    let rem = oi;
    let xi = 0;
    for (let d = 0; d < rank; d++) {
      const c = (rem / so[d]) | 0;
      rem -= c * so[d];
      xi += c * sx[perm[d]];
    }
    out[oi] = xd[xi];
  }
  return { data: out, dims: outDims, dtype: x.dtype };
}

function reshapeOp(x: InternalTensor, shapeTensor: InternalTensor): InternalTensor {
  const total = x.data.length;
  const raw = Array.from(shapeTensor.data, (v) => Math.trunc(v));
  const dims = raw.slice();
  let negIdx = -1;
  let known = 1;
  for (let i = 0; i < dims.length; i++) {
    if (dims[i] === 0) dims[i] = x.dims[i];
    if (dims[i] === -1) negIdx = i;
    else known *= dims[i];
  }
  if (negIdx >= 0) dims[negIdx] = total / known;
  return { data: x.data, dims, dtype: x.dtype };
}

function concatOp(inputs: InternalTensor[], attrs: Record<string, OnnxAttr>): InternalTensor {
  const rank = inputs[0].dims.length;
  let axis = attrs.axis?.i ?? 0;
  if (axis < 0) axis += rank;
  const outDims = inputs[0].dims.slice();
  outDims[axis] = inputs.reduce((sum, t) => sum + t.dims[axis], 0);
  const out = new Float32Array(totalSize(outDims));
  let outer = 1;
  for (let i = 0; i < axis; i++) outer *= outDims[i];
  let inner = 1;
  for (let i = axis + 1; i < rank; i++) inner *= outDims[i];

  let outOff = 0;
  for (let o = 0; o < outer; o++) {
    for (const t of inputs) {
      const chunk = t.dims[axis] * inner;
      const srcOff = o * chunk;
      out.set(t.data.subarray(srcOff, srcOff + chunk), outOff);
      outOff += chunk;
    }
  }
  return { data: out, dims: outDims, dtype: inputs[0].dtype };
}

function sliceOp(inputs: InternalTensor[]): InternalTensor {
  const x = inputs[0];
  const rank = x.dims.length;
  const starts = Array.from(inputs[1].data, (v) => Math.trunc(v));
  const ends = Array.from(inputs[2].data, (v) => Math.trunc(v));
  const axes = inputs[3] ? Array.from(inputs[3].data, (v) => Math.trunc(v)) : starts.map((_, i) => i);
  const steps = inputs[4] ? Array.from(inputs[4].data, (v) => Math.trunc(v)) : starts.map(() => 1);

  const sArr = new Array<number>(rank).fill(0);
  const eArr = x.dims.slice();
  const stArr = new Array<number>(rank).fill(1);
  for (let i = 0; i < axes.length; i++) {
    let ax = axes[i];
    if (ax < 0) ax += rank;
    const dim = x.dims[ax];
    const step = steps[i];
    let s = starts[i];
    let e = ends[i];
    if (s < 0) s += dim;
    if (e < 0) e += dim;
    s = Math.max(0, Math.min(dim, s));
    e = Math.max(0, Math.min(dim, e));
    sArr[ax] = s;
    eArr[ax] = e;
    stArr[ax] = step;
  }
  const outDims = x.dims.map((_, d) => Math.max(0, Math.ceil((eArr[d] - sArr[d]) / stArr[d])));
  const n = totalSize(outDims);
  const out = new Float32Array(n);
  const sx = stridesFor(x.dims);
  const so = stridesFor(outDims);
  for (let oi = 0; oi < n; oi++) {
    let rem = oi;
    let xi = 0;
    for (let d = 0; d < rank; d++) {
      const c = (rem / so[d]) | 0;
      rem -= c * so[d];
      xi += (sArr[d] + c * stArr[d]) * sx[d];
    }
    out[oi] = x.data[xi];
  }
  return { data: out, dims: outDims, dtype: x.dtype };
}

function softmaxOp(x: InternalTensor, attrs: Record<string, OnnxAttr>): InternalTensor {
  const rank = x.dims.length;
  let axis = attrs.axis?.i ?? -1;
  if (axis < 0) axis += rank;
  const dim = x.dims[axis];
  let outer = 1;
  for (let i = 0; i < axis; i++) outer *= x.dims[i];
  let inner = 1;
  for (let i = axis + 1; i < rank; i++) inner *= x.dims[i];
  const out = new Float32Array(x.data.length);
  const xd = x.data;
  for (let o = 0; o < outer; o++) {
    for (let inIdx = 0; inIdx < inner; inIdx++) {
      let maxV = -Infinity;
      for (let d = 0; d < dim; d++) {
        const v = xd[(o * dim + d) * inner + inIdx];
        if (v > maxV) maxV = v;
      }
      let sum = 0;
      for (let d = 0; d < dim; d++) {
        const e = Math.exp(xd[(o * dim + d) * inner + inIdx] - maxV);
        out[(o * dim + d) * inner + inIdx] = e;
        sum += e;
      }
      const inv = 1 / sum;
      for (let d = 0; d < dim; d++) out[(o * dim + d) * inner + inIdx] *= inv;
    }
  }
  return { data: out, dims: x.dims.slice(), dtype: 1 };
}

function layerNormOp(
  x: InternalTensor,
  scale: InternalTensor,
  bias: InternalTensor | null,
  attrs: Record<string, OnnxAttr>,
  plan: PinnedWasmPlan | null = null,
  wName?: string,
  bName?: string,
): InternalTensor {
  const rank = x.dims.length;
  let axis = attrs.axis?.i ?? -1;
  if (axis < 0) axis += rank;
  const eps = attrs.epsilon?.f ?? 1e-5;
  let outer = 1;
  for (let i = 0; i < axis; i++) outer *= x.dims[i];
  let normSize = 1;
  for (let i = axis; i < rank; i++) normSize *= x.dims[i];
  const out = new Float32Array(x.data.length);
  if (plan && wName && plan.raw.has(wName) && (!bias || (bName && plan.raw.has(bName))) && outer * normSize >= 256) {
    const wPtr = plan.raw.get(wName)!;
    const bPtr = bias && bName ? plan.raw.get(bName)! : -1;
    plan.arena.layerNorm_pinned(outer, normSize, x.data, wPtr, bPtr, out, eps);
    return { data: out, dims: x.dims.slice(), dtype: 1 };
  }
  const xd = x.data;
  const sd = scale.data;
  const bd = bias ? bias.data : null;
  for (let o = 0; o < outer; o++) {
    const base = o * normSize;
    let mean = 0;
    for (let i = 0; i < normSize; i++) mean += xd[base + i];
    mean /= normSize;
    let varSum = 0;
    for (let i = 0; i < normSize; i++) {
      const diff = xd[base + i] - mean;
      varSum += diff * diff;
    }
    const invStd = 1 / Math.sqrt(varSum / normSize + eps);
    for (let i = 0; i < normSize; i++) {
      out[base + i] = (xd[base + i] - mean) * invStd * sd[i] + (bd ? bd[i] : 0);
    }
  }
  return { data: out, dims: x.dims.slice(), dtype: 1 };
}

function executeGraph(
  graph: OnnxGraph,
  feeds: Record<string, PureOnnxTensor>,
  plan: PinnedWasmPlan | null = null,
): Record<string, PureOnnxTensor> {
  const values = new Map<string, InternalTensor>(graph.initializers);
  for (const [name, tensor] of Object.entries(feeds)) {
    values.set(name, { data: tensor.data, dims: tensor.dims.slice(), dtype: 1 });
  }
  const get = (name: string): InternalTensor => {
    const t = values.get(name);
    if (!t) throw new Error(`找不到 ONNX 张量: ${name}`);
    return t;
  };
  const opt = (name?: string): InternalTensor | null => (name ? (values.get(name) ?? null) : null);

  for (const node of graph.nodes) {
    let result: InternalTensor;
    switch (node.op) {
      case 'Constant':
        if (!node.attrs.value?.t) throw new Error('Constant 节点缺少 value 张量');
        result = node.attrs.value.t;
        break;
      case 'Identity':
      case 'Dropout':
        result = get(node.inputs[0]);
        break;
      case 'Neg': {
        const x = get(node.inputs[0]);
        const out = new Float32Array(x.data.length);
        for (let i = 0; i < out.length; i++) out[i] = -x.data[i];
        result = { data: out, dims: x.dims.slice(), dtype: x.dtype };
        break;
      }
      case 'Abs': {
        const x = get(node.inputs[0]);
        const out = new Float32Array(x.data.length);
        for (let i = 0; i < out.length; i++) out[i] = Math.abs(x.data[i]);
        result = { data: out, dims: x.dims.slice(), dtype: x.dtype };
        break;
      }
      case 'Exp': {
        const x = get(node.inputs[0]);
        const out = new Float32Array(x.data.length);
        for (let i = 0; i < out.length; i++) out[i] = Math.exp(x.data[i]);
        result = { data: out, dims: x.dims.slice(), dtype: 1 };
        break;
      }
      case 'Log': {
        const x = get(node.inputs[0]);
        const out = new Float32Array(x.data.length);
        for (let i = 0; i < out.length; i++) out[i] = Math.log(x.data[i]);
        result = { data: out, dims: x.dims.slice(), dtype: 1 };
        break;
      }
      case 'Not': {
        const x = get(node.inputs[0]);
        const out = new Float32Array(x.data.length);
        for (let i = 0; i < out.length; i++) out[i] = x.data[i] ? 0 : 1;
        result = { data: out, dims: x.dims.slice(), dtype: 9 };
        break;
      }
      case 'Conv':
        result = conv1dOp(get(node.inputs[0]), get(node.inputs[1]), opt(node.inputs[2]), node.attrs, plan, node.inputs[1], node.inputs[2]);
        break;
      case 'Gemm':
        result = gemmOp(get(node.inputs[0]), get(node.inputs[1]), opt(node.inputs[2]), node.attrs, plan, node.inputs[1], node.inputs[2]);
        break;
      case 'MatMul':
        result = matmulOp(get(node.inputs[0]), get(node.inputs[1]), plan, node.inputs[1]);
        break;
      case 'Add':
        result = binaryOp(get(node.inputs[0]), get(node.inputs[1]), (a, b) => a + b);
        break;
      case 'Sub':
        result = binaryOp(get(node.inputs[0]), get(node.inputs[1]), (a, b) => a - b);
        break;
      case 'Mul':
        result = binaryOp(get(node.inputs[0]), get(node.inputs[1]), (a, b) => a * b);
        break;
      case 'Div':
        result = binaryOp(get(node.inputs[0]), get(node.inputs[1]), (a, b) => a / b);
        break;
      case 'Pow':
        result = binaryOp(get(node.inputs[0]), get(node.inputs[1]), (a, b) => Math.pow(a, b));
        break;
      case 'Less':
        result = binaryOp(get(node.inputs[0]), get(node.inputs[1]), (a, b) => (a < b ? 1 : 0), 9);
        break;
      case 'Greater':
        result = binaryOp(get(node.inputs[0]), get(node.inputs[1]), (a, b) => (a > b ? 1 : 0), 9);
        break;
      case 'GreaterOrEqual':
        result = binaryOp(get(node.inputs[0]), get(node.inputs[1]), (a, b) => (a >= b ? 1 : 0), 9);
        break;
      case 'LessOrEqual':
        result = binaryOp(get(node.inputs[0]), get(node.inputs[1]), (a, b) => (a <= b ? 1 : 0), 9);
        break;
      case 'Equal':
        result = binaryOp(get(node.inputs[0]), get(node.inputs[1]), (a, b) => (a === b ? 1 : 0), 9);
        break;
      case 'Where':
        result = whereOp(get(node.inputs[0]), get(node.inputs[1]), get(node.inputs[2]));
        break;
      case 'Sigmoid': {
        const x = get(node.inputs[0]);
        const out = new Float32Array(x.data.length);
        for (let i = 0; i < out.length; i++) out[i] = 1 / (1 + Math.exp(-x.data[i]));
        result = { data: out, dims: x.dims.slice(), dtype: 1 };
        break;
      }
      case 'Tanh': {
        const x = get(node.inputs[0]);
        const out = new Float32Array(x.data.length);
        for (let i = 0; i < out.length; i++) out[i] = Math.tanh(x.data[i]);
        result = { data: out, dims: x.dims.slice(), dtype: 1 };
        break;
      }
      case 'Relu': {
        const x = get(node.inputs[0]);
        const out = new Float32Array(x.data.length);
        for (let i = 0; i < out.length; i++) out[i] = x.data[i] > 0 ? x.data[i] : 0;
        result = { data: out, dims: x.dims.slice(), dtype: 1 };
        break;
      }
      case 'Clip': {
        const x = get(node.inputs[0]);
        const lo = opt(node.inputs[1])?.data[0] ?? node.attrs.min?.f ?? -Infinity;
        const hi = opt(node.inputs[2])?.data[0] ?? node.attrs.max?.f ?? Infinity;
        const out = new Float32Array(x.data.length);
        for (let i = 0; i < out.length; i++) {
          const v = x.data[i];
          out[i] = v < lo ? lo : v > hi ? hi : v;
        }
        result = { data: out, dims: x.dims.slice(), dtype: 1 };
        break;
      }
      case 'ConstantOfShape': {
        const shapeT = get(node.inputs[0]);
        const dims = Array.from(shapeT.data, (v) => Math.trunc(v));
        const fillVal = node.attrs.value?.t?.data[0] ?? 0;
        const out = new Float32Array(totalSize(dims));
        if (fillVal !== 0) out.fill(fillVal);
        result = { data: out, dims, dtype: node.attrs.value?.t?.dtype ?? 1 };
        break;
      }
      case 'ReduceSum': {
        const x = get(node.inputs[0]);
        const axesT = opt(node.inputs[1]);
        const rank = x.dims.length;
        const rawAxes = axesT ? Array.from(axesT.data, (v) => Math.trunc(v)) : (node.attrs.axes?.ints ?? []);
        const axes = new Set(rawAxes.map((a) => (a < 0 ? a + rank : a)));
        if (axes.size === 0) for (let i = 0; i < rank; i++) axes.add(i);
        const keepdims = (node.attrs.keepdims?.i ?? 1) !== 0;
        const outDims: number[] = [];
        const reducedDims: number[] = [];
        for (let i = 0; i < rank; i++) {
          if (axes.has(i)) {
            reducedDims.push(1);
            if (keepdims) outDims.push(1);
          } else {
            reducedDims.push(x.dims[i]);
            outDims.push(x.dims[i]);
          }
        }
        const out = new Float32Array(totalSize(outDims));
        const sx = stridesFor(x.dims);
        const sr = stridesFor(reducedDims);
        const xd = x.data;
        for (let idx = 0; idx < xd.length; idx++) {
          let rem = idx;
          let oi = 0;
          for (let d = 0; d < rank; d++) {
            const c = (rem / sx[d]) | 0;
            rem -= c * sx[d];
            if (!axes.has(d)) oi += c * sr[d];
          }
          out[oi] += xd[idx];
        }
        result = { data: out, dims: outDims, dtype: 1 };
        break;
      }
      case 'ReduceMax': {
        const x = get(node.inputs[0]);
        const axesT = opt(node.inputs[1]);
        const rank = x.dims.length;
        const rawAxes = axesT ? Array.from(axesT.data, (v) => Math.trunc(v)) : (node.attrs.axes?.ints ?? []);
        const axes = new Set(rawAxes.map((a) => (a < 0 ? a + rank : a)));
        if (axes.size === 0) for (let i = 0; i < rank; i++) axes.add(i);
        const keepdims = (node.attrs.keepdims?.i ?? 1) !== 0;
        const outDims: number[] = [];
        const reducedDims: number[] = [];
        for (let i = 0; i < rank; i++) {
          if (axes.has(i)) {
            reducedDims.push(1);
            if (keepdims) outDims.push(1);
          } else {
            reducedDims.push(x.dims[i]);
            outDims.push(x.dims[i]);
          }
        }
        const out = new Float32Array(totalSize(outDims)).fill(-Infinity);
        const sx = stridesFor(x.dims);
        const sr = stridesFor(reducedDims);
        const xd = x.data;
        for (let idx = 0; idx < xd.length; idx++) {
          let rem = idx;
          let oi = 0;
          for (let d = 0; d < rank; d++) {
            const c = (rem / sx[d]) | 0;
            rem -= c * sx[d];
            if (!axes.has(d)) oi += c * sr[d];
          }
          if (xd[idx] > out[oi]) out[oi] = xd[idx];
        }
        result = { data: out, dims: outDims, dtype: 1 };
        break;
      }
      case 'Sqrt': {
        const x = get(node.inputs[0]);
        const out = new Float32Array(x.data.length);
        for (let i = 0; i < out.length; i++) out[i] = Math.sqrt(x.data[i]);
        result = { data: out, dims: x.dims.slice(), dtype: 1 };
        break;
      }
      case 'ReduceMean':
        result = reduceMeanOp(get(node.inputs[0]), opt(node.inputs[1]), node.attrs);
        break;
      case 'Reshape':
        result = reshapeOp(get(node.inputs[0]), get(node.inputs[1]));
        break;
      case 'Transpose':
        result = transposeOp(get(node.inputs[0]), node.attrs);
        break;
      case 'Concat':
        result = concatOp(node.inputs.map(get), node.attrs);
        break;
      case 'Slice':
        result = sliceOp(node.inputs.map(get));
        break;
      case 'Unsqueeze': {
        const x = get(node.inputs[0]);
        const rawAxes = node.inputs[1]
          ? Array.from(get(node.inputs[1]).data, (v) => Math.trunc(v))
          : (node.attrs.axes?.ints ?? []);
        const newRank = x.dims.length + rawAxes.length;
        const axes = rawAxes.map((a) => (a < 0 ? a + newRank : a)).sort((a, b) => a - b);
        const dims = x.dims.slice();
        for (const ax of axes) dims.splice(ax, 0, 1);
        result = { data: x.data, dims, dtype: x.dtype };
        break;
      }
      case 'Squeeze': {
        const x = get(node.inputs[0]);
        const rawAxes = node.inputs[1]
          ? Array.from(get(node.inputs[1]).data, (v) => Math.trunc(v))
          : (node.attrs.axes?.ints ?? []);
        const axes = new Set(rawAxes.map((a) => (a < 0 ? a + x.dims.length : a)));
        const dims = x.dims.filter((d, i) => (axes.size ? !axes.has(i) : d !== 1));
        result = { data: x.data, dims, dtype: x.dtype };
        break;
      }
      case 'Flatten': {
        const x = get(node.inputs[0]);
        let axis = node.attrs.axis?.i ?? 1;
        if (axis < 0) axis += x.dims.length;
        let d0 = 1;
        for (let i = 0; i < axis; i++) d0 *= x.dims[i];
        result = { data: x.data, dims: [d0, x.data.length / d0], dtype: x.dtype };
        break;
      }
      case 'Cast': {
        const x = get(node.inputs[0]);
        result = { data: x.data, dims: x.dims.slice(), dtype: node.attrs.to?.i ?? 1 };
        break;
      }
      case 'Shape': {
        const x = get(node.inputs[0]);
        result = { data: Float32Array.from(x.dims), dims: [x.dims.length], dtype: 7 };
        break;
      }
      case 'Gather': {
        const x = get(node.inputs[0]);
        const idxT = get(node.inputs[1]);
        let axis = node.attrs.axis?.i ?? 0;
        if (axis < 0) axis += x.dims.length;
        const idxDims = idxT.dims;
        const outDims = [...x.dims.slice(0, axis), ...idxDims, ...x.dims.slice(axis + 1)];
        const out = new Float32Array(totalSize(outDims));
        let outer = 1;
        for (let i = 0; i < axis; i++) outer *= x.dims[i];
        let inner = 1;
        for (let i = axis + 1; i < x.dims.length; i++) inner *= x.dims[i];
        const axisDim = x.dims[axis];
        let p = 0;
        for (let o = 0; o < outer; o++) {
          for (let k = 0; k < idxT.data.length; k++) {
            let gi = Math.trunc(idxT.data[k]);
            if (gi < 0) gi += axisDim;
            const src = (o * axisDim + gi) * inner;
            out.set(x.data.subarray(src, src + inner), p);
            p += inner;
          }
        }
        result = { data: out, dims: outDims, dtype: x.dtype };
        break;
      }
      case 'Expand': {
        const x = get(node.inputs[0]);
        const target = Array.from(get(node.inputs[1]).data, (v) => Math.trunc(v));
        const dims = broadcastShape(x.dims, target);
        const rank = dims.length;
        const n = totalSize(dims);
        const out = new Float32Array(n);
        const sx = broadcastStrides(x.dims, rank);
        const so = stridesFor(dims);
        for (let oi = 0; oi < n; oi++) {
          let rem = oi;
          let xi = 0;
          for (let d = 0; d < rank; d++) {
            const c = (rem / so[d]) | 0;
            rem -= c * so[d];
            xi += c * sx[d];
          }
          out[oi] = x.data[xi];
        }
        result = { data: out, dims, dtype: x.dtype };
        break;
      }
      case 'Softmax':
        result = softmaxOp(get(node.inputs[0]), node.attrs);
        break;
      case 'LayerNormalization':
        result = layerNormOp(get(node.inputs[0]), get(node.inputs[1]), opt(node.inputs[2]), node.attrs, plan, node.inputs[1], node.inputs[2]);
        break;
      default:
        throw new Error(`纯 TS ONNX 运行时不支持的算子: ${node.op}`);
    }
    values.set(node.outputs[0], result);
  }

  const out: Record<string, PureOnnxTensor> = {};
  for (const name of graph.outputs) {
    const t = get(name);
    out[name] = new PureOnnxTensor('float32', new Float32Array(t.data), t.dims);
  }
  return out;
}

/** 构造零第三方依赖的纯 TypeScript ONNX 运行时，兼容 V1 (1D-ResNet) 与 V2 (Conv+Transformer)。 */
export function createPureOnnxRuntime(): Runtime<PureOnnxTensor> {
  return {
    Tensor: PureOnnxTensor,
    InferenceSession: {
      async create(bytes: Uint8Array) {
        const graph = parseOnnxModel(bytes);
        let plan = buildPinnedPlan(graph);
        return {
          async run(feeds: Record<string, PureOnnxTensor>) {
            return executeGraph(graph, feeds, plan);
          },
          async release() {
            graph.initializers.clear();
            if (plan) {
              plan.raw.clear();
              plan.trans2D.clear();
              plan = null;
            }
          },
        };
      },
    },
  };
}
