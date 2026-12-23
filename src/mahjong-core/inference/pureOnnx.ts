/**
 * 零依赖轻量级纯 TypeScript ONNX 推理引擎（CPU Float32）。
 * 支持 MahjongNet V1（1D ResidualSE）与 V2（Conv + Multi-Head Attention）导出模型，
 * 无需 290MB+ 的 onnxruntime-node 原生二进制依赖即可执行完全一致的 ONNX 前向计算。
 */
import type { Runtime } from './onnx.ts';

type DType = 'float32' | 'int64' | 'bool';

export interface PureTensor {
  readonly type: DType;
  readonly data: Float32Array | Int32Array | Uint8Array;
  readonly dims: number[];
}

export class PureOnnxTensor implements PureTensor {
  readonly type: DType;
  readonly data: Float32Array | Int32Array | Uint8Array;
  readonly dims: number[];

  constructor(type: DType, data: Float32Array | Int32Array | Uint8Array, dims: number[]) {
    this.type = type;
    this.data = data;
    this.dims = dims.slice();
  }
}

interface ParsedAttr {
  f?: number;
  i?: number;
  ints?: number[];
  floats?: number[];
  t?: PureTensor;
}

interface ParsedNode {
  opType: string;
  inputs: string[];
  outputs: string[];
  attrs: Record<string, ParsedAttr>;
}

interface ParsedGraph {
  nodes: ParsedNode[];
  initializers: Map<string, PureTensor>;
  outputs: string[];
}

// ==================== Minimal Protobuf Wire Reader ====================

const textDecoder = new TextDecoder('utf-8');

function readVarintBig(buf: Uint8Array, pos: number): [bigint, number] {
  let result = 0n;
  let shift = 0n;
  while (pos < buf.length) {
    const byte = buf[pos++];
    result |= BigInt(byte & 0x7f) << shift;
    if ((byte & 0x80) === 0) break;
    shift += 7n;
  }
  return [result, pos];
}

function toSignedInt(v: bigint): number {
  const signed = v >= 0x8000000000000000n ? v - 0x10000000000000000n : v;
  if (signed > 2147483647n) return 2147483647;
  if (signed < -2147483648n) return -2147483648;
  return Number(signed);
}

function readVarintNum(buf: Uint8Array, pos: number): [number, number] {
  const [v, next] = readVarintBig(buf, pos);
  return [toSignedInt(v), next];
}

function readFloat32LE(buf: Uint8Array, pos: number): number {
  const dv = new DataView(buf.buffer, buf.byteOffset + pos, 4);
  return dv.getFloat32(0, true);
}

function skipField(buf: Uint8Array, pos: number, wireType: number): number {
  if (wireType === 0) {
    while (pos < buf.length && (buf[pos++] & 0x80) !== 0) {
      // skip varint
    }
    return pos;
  }
  if (wireType === 1) return pos + 8;
  if (wireType === 2) {
    const [len, next] = readVarintNum(buf, pos);
    return next + len;
  }
  if (wireType === 5) return pos + 4;
  throw new Error(`Unsupported protobuf wireType: ${wireType}`);
}

function parsePackedVarints(slice: Uint8Array): number[] {
  const out: number[] = [];
  let p = 0;
  while (p < slice.length) {
    const [v, next] = readVarintNum(slice, p);
    out.push(v);
    p = next;
  }
  return out;
}

function parsePackedFloats(slice: Uint8Array): number[] {
  const count = slice.byteLength >> 2;
  const dv = new DataView(slice.buffer, slice.byteOffset, slice.byteLength);
  const out = new Array<number>(count);
  for (let i = 0; i < count; i++) out[i] = dv.getFloat32(i * 4, true);
  return out;
}

function parseTensorProto(buf: Uint8Array): { name: string; tensor: PureTensor } {
  const dims: number[] = [];
  let dataType = 1; // FLOAT
  let name = '';
  let rawData: Uint8Array | null = null;
  const floatVals: number[] = [];
  const intVals: number[] = [];

  let p = 0;
  while (p < buf.length) {
    const [tag, p1] = readVarintNum(buf, p);
    p = p1;
    const fn = tag >>> 3;
    const wt = tag & 7;
    if (fn === 1) {
      if (wt === 0) {
        const [d, p2] = readVarintNum(buf, p);
        dims.push(d);
        p = p2;
      } else if (wt === 2) {
        const [len, p2] = readVarintNum(buf, p);
        dims.push(...parsePackedVarints(buf.subarray(p2, p2 + len)));
        p = p2 + len;
      } else {
        p = skipField(buf, p, wt);
      }
    } else if (fn === 2 && wt === 0) {
      const [dt, p2] = readVarintNum(buf, p);
      dataType = dt;
      p = p2;
    } else if (fn === 4) {
      if (wt === 5) {
        floatVals.push(readFloat32LE(buf, p));
        p += 4;
      } else if (wt === 2) {
        const [len, p2] = readVarintNum(buf, p);
        floatVals.push(...parsePackedFloats(buf.subarray(p2, p2 + len)));
        p = p2 + len;
      } else {
        p = skipField(buf, p, wt);
      }
    } else if (fn === 5 || fn === 7) {
      if (wt === 0) {
        const [v, p2] = readVarintNum(buf, p);
        intVals.push(v);
        p = p2;
      } else if (wt === 2) {
        const [len, p2] = readVarintNum(buf, p);
        intVals.push(...parsePackedVarints(buf.subarray(p2, p2 + len)));
        p = p2 + len;
      } else {
        p = skipField(buf, p, wt);
      }
    } else if (fn === 8 && wt === 2) {
      const [len, p2] = readVarintNum(buf, p);
      name = textDecoder.decode(buf.subarray(p2, p2 + len));
      p = p2 + len;
    } else if (fn === 9 && wt === 2) {
      const [len, p2] = readVarintNum(buf, p);
      rawData = buf.subarray(p2, p2 + len);
      p = p2 + len;
    } else {
      p = skipField(buf, p, wt);
    }
  }

  const size = dims.reduce((a, b) => a * b, 1);
  if (dataType === 1) {
    // FLOAT
    if (rawData) {
      const out = new Float32Array(rawData.byteLength >> 2);
      const dv = new DataView(rawData.buffer, rawData.byteOffset, rawData.byteLength);
      for (let i = 0; i < out.length; i++) out[i] = dv.getFloat32(i * 4, true);
      return { name, tensor: new PureOnnxTensor('float32', out, dims) };
    }
    const out = floatVals.length > 0 ? new Float32Array(floatVals) : new Float32Array(size);
    return { name, tensor: new PureOnnxTensor('float32', out, dims) };
  }
  if (dataType === 6 || dataType === 7) {
    // INT32 / INT64
    if (rawData) {
      const dv = new DataView(rawData.buffer, rawData.byteOffset, rawData.byteLength);
      if (dataType === 6) {
        const out = new Int32Array(rawData.byteLength >> 2);
        for (let i = 0; i < out.length; i++) out[i] = dv.getInt32(i * 4, true);
        return { name, tensor: new PureOnnxTensor('int64', out, dims) };
      }
      const count = rawData.byteLength >> 3;
      const out = new Int32Array(count);
      for (let i = 0; i < count; i++) {
        const v = dv.getBigInt64(i * 8, true);
        out[i] = v > 2147483647n ? 2147483647 : v < -2147483648n ? -2147483648 : Number(v);
      }
      return { name, tensor: new PureOnnxTensor('int64', out, dims) };
    }
    const out = intVals.length > 0 ? new Int32Array(intVals) : new Int32Array(size);
    return { name, tensor: new PureOnnxTensor('int64', out, dims) };
  }
  if (dataType === 9) {
    // BOOL
    if (rawData) {
      return { name, tensor: new PureOnnxTensor('bool', Uint8Array.from(rawData), dims) };
    }
    const out = intVals.length > 0 ? new Uint8Array(intVals) : new Uint8Array(size);
    return { name, tensor: new PureOnnxTensor('bool', out, dims) };
  }
  throw new Error(`Unsupported ONNX TensorProto dataType: ${dataType}`);
}

function parseAttributeProto(buf: Uint8Array): { name: string; attr: ParsedAttr } {
  let name = '';
  const attr: ParsedAttr = {};
  let p = 0;
  while (p < buf.length) {
    const [tag, p1] = readVarintNum(buf, p);
    p = p1;
    const fn = tag >>> 3;
    const wt = tag & 7;
    if (fn === 1 && wt === 2) {
      const [len, p2] = readVarintNum(buf, p);
      name = textDecoder.decode(buf.subarray(p2, p2 + len));
      p = p2 + len;
    } else if (fn === 2 && wt === 5) {
      attr.f = readFloat32LE(buf, p);
      p += 4;
    } else if (fn === 3 && wt === 0) {
      const [v, p2] = readVarintNum(buf, p);
      attr.i = v;
      p = p2;
    } else if (fn === 5 && wt === 2) {
      const [len, p2] = readVarintNum(buf, p);
      attr.t = parseTensorProto(buf.subarray(p2, p2 + len)).tensor;
      p = p2 + len;
    } else if (fn === 7) {
      if (!attr.floats) attr.floats = [];
      if (wt === 5) {
        attr.floats.push(readFloat32LE(buf, p));
        p += 4;
      } else if (wt === 2) {
        const [len, p2] = readVarintNum(buf, p);
        attr.floats.push(...parsePackedFloats(buf.subarray(p2, p2 + len)));
        p = p2 + len;
      } else {
        p = skipField(buf, p, wt);
      }
    } else if (fn === 8) {
      if (!attr.ints) attr.ints = [];
      if (wt === 0) {
        const [v, p2] = readVarintNum(buf, p);
        attr.ints.push(v);
        p = p2;
      } else if (wt === 2) {
        const [len, p2] = readVarintNum(buf, p);
        attr.ints.push(...parsePackedVarints(buf.subarray(p2, p2 + len)));
        p = p2 + len;
      } else {
        p = skipField(buf, p, wt);
      }
    } else {
      p = skipField(buf, p, wt);
    }
  }
  return { name, attr };
}

function parseNodeProto(buf: Uint8Array): ParsedNode {
  const inputs: string[] = [];
  const outputs: string[] = [];
  let opType = '';
  const attrs: Record<string, ParsedAttr> = {};
  let p = 0;
  while (p < buf.length) {
    const [tag, p1] = readVarintNum(buf, p);
    p = p1;
    const fn = tag >>> 3;
    const wt = tag & 7;
    if (fn === 1 && wt === 2) {
      const [len, p2] = readVarintNum(buf, p);
      inputs.push(textDecoder.decode(buf.subarray(p2, p2 + len)));
      p = p2 + len;
    } else if (fn === 2 && wt === 2) {
      const [len, p2] = readVarintNum(buf, p);
      outputs.push(textDecoder.decode(buf.subarray(p2, p2 + len)));
      p = p2 + len;
    } else if (fn === 4 && wt === 2) {
      const [len, p2] = readVarintNum(buf, p);
      opType = textDecoder.decode(buf.subarray(p2, p2 + len));
      p = p2 + len;
    } else if (fn === 5 && wt === 2) {
      const [len, p2] = readVarintNum(buf, p);
      const { name, attr } = parseAttributeProto(buf.subarray(p2, p2 + len));
      attrs[name] = attr;
      p = p2 + len;
    } else {
      p = skipField(buf, p, wt);
    }
  }
  return { opType, inputs, outputs, attrs };
}

function parseValueInfoName(buf: Uint8Array): string {
  let p = 0;
  while (p < buf.length) {
    const [tag, p1] = readVarintNum(buf, p);
    p = p1;
    const fn = tag >>> 3;
    const wt = tag & 7;
    if (fn === 1 && wt === 2) {
      const [len, p2] = readVarintNum(buf, p);
      return textDecoder.decode(buf.subarray(p2, p2 + len));
    }
    p = skipField(buf, p, wt);
  }
  return '';
}

function parseOnnxModel(bytes: Uint8Array): ParsedGraph {
  let graphBuf: Uint8Array | null = null;
  let p = 0;
  while (p < bytes.length) {
    const [tag, p1] = readVarintNum(bytes, p);
    p = p1;
    const fn = tag >>> 3;
    const wt = tag & 7;
    if (fn === 7 && wt === 2) {
      const [len, p2] = readVarintNum(bytes, p);
      graphBuf = bytes.subarray(p2, p2 + len);
      p = p2 + len;
    } else {
      p = skipField(bytes, p, wt);
    }
  }
  if (!graphBuf) throw new Error('Invalid ONNX model: missing GraphProto');

  const nodes: ParsedNode[] = [];
  const initializers = new Map<string, PureTensor>();
  const outputs: string[] = [];

  let gp = 0;
  while (gp < graphBuf.length) {
    const [tag, p1] = readVarintNum(graphBuf, gp);
    gp = p1;
    const fn = tag >>> 3;
    const wt = tag & 7;
    if (fn === 1 && wt === 2) {
      const [len, p2] = readVarintNum(graphBuf, gp);
      nodes.push(parseNodeProto(graphBuf.subarray(p2, p2 + len)));
      gp = p2 + len;
    } else if (fn === 5 && wt === 2) {
      const [len, p2] = readVarintNum(graphBuf, gp);
      const { name, tensor } = parseTensorProto(graphBuf.subarray(p2, p2 + len));
      initializers.set(name, tensor);
      gp = p2 + len;
    } else if (fn === 12 && wt === 2) {
      const [len, p2] = readVarintNum(graphBuf, gp);
      outputs.push(parseValueInfoName(graphBuf.subarray(p2, p2 + len)));
      gp = p2 + len;
    } else {
      gp = skipField(graphBuf, gp, wt);
    }
  }

  return { nodes, initializers, outputs };
}

// ==================== Tensor & Operator Helpers ====================

function computeStrides(dims: readonly number[]): number[] {
  const rank = dims.length;
  const strides = new Array<number>(rank);
  let acc = 1;
  for (let i = rank - 1; i >= 0; i--) {
    strides[i] = acc;
    acc *= dims[i];
  }
  return strides;
}

function broadcastShape(a: readonly number[], b: readonly number[]): number[] {
  const rank = Math.max(a.length, b.length);
  const out = new Array<number>(rank);
  for (let i = 0; i < rank; i++) {
    const da = i < rank - a.length ? 1 : a[i - (rank - a.length)];
    const db = i < rank - b.length ? 1 : b[i - (rank - b.length)];
    if (da !== db && da !== 1 && db !== 1) {
      throw new Error(`Incompatible broadcast shapes [${a.join(',')}] vs [${b.join(',')}]`);
    }
    out[i] = Math.max(da, db);
  }
  return out;
}

function alignedBroadcastStrides(dims: readonly number[], outRank: number): number[] {
  const raw = computeStrides(dims);
  const offset = outRank - dims.length;
  const out = new Array<number>(outRank).fill(0);
  for (let i = 0; i < dims.length; i++) {
    out[i + offset] = dims[i] === 1 ? 0 : raw[i];
  }
  return out;
}

function sameShape(a: readonly number[], b: readonly number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function opBinaryFloat(
  a: PureTensor,
  b: PureTensor,
  mode: 'add' | 'sub' | 'mul' | 'div' | 'pow',
): PureTensor {
  const ad = a.data as Float32Array;
  const bd = b.data as Float32Array;
  if (sameShape(a.dims, b.dims)) {
    const n = ad.length;
    const out = new Float32Array(n);
    if (mode === 'add') {
      for (let i = 0; i < n; i++) out[i] = ad[i] + bd[i];
    } else if (mode === 'mul') {
      for (let i = 0; i < n; i++) out[i] = ad[i] * bd[i];
    } else if (mode === 'sub') {
      for (let i = 0; i < n; i++) out[i] = ad[i] - bd[i];
    } else if (mode === 'div') {
      for (let i = 0; i < n; i++) out[i] = ad[i] / bd[i];
    } else {
      for (let i = 0; i < n; i++) out[i] = Math.pow(ad[i], bd[i]);
    }
    return new PureOnnxTensor('float32', out, a.dims);
  }
  if (bd.length === 1) {
    const s = bd[0];
    const n = ad.length;
    const out = new Float32Array(n);
    if (mode === 'add') for (let i = 0; i < n; i++) out[i] = ad[i] + s;
    else if (mode === 'mul') for (let i = 0; i < n; i++) out[i] = ad[i] * s;
    else if (mode === 'sub') for (let i = 0; i < n; i++) out[i] = ad[i] - s;
    else if (mode === 'div') for (let i = 0; i < n; i++) out[i] = ad[i] / s;
    else for (let i = 0; i < n; i++) out[i] = Math.pow(ad[i], s);
    return new PureOnnxTensor('float32', out, a.dims);
  }
  if (ad.length === 1) {
    const s = ad[0];
    const n = bd.length;
    const out = new Float32Array(n);
    if (mode === 'add') for (let i = 0; i < n; i++) out[i] = s + bd[i];
    else if (mode === 'mul') for (let i = 0; i < n; i++) out[i] = s * bd[i];
    else if (mode === 'sub') for (let i = 0; i < n; i++) out[i] = s - bd[i];
    else if (mode === 'div') for (let i = 0; i < n; i++) out[i] = s / bd[i];
    else for (let i = 0; i < n; i++) out[i] = Math.pow(s, bd[i]);
    return new PureOnnxTensor('float32', out, b.dims);
  }

  const outDims = broadcastShape(a.dims, b.dims);
  const rank = outDims.length;
  const total = outDims.reduce((x, y) => x * y, 1);
  const out = new Float32Array(total);
  const aStrides = alignedBroadcastStrides(a.dims, rank);
  const bStrides = alignedBroadcastStrides(b.dims, rank);

  // Fast path for common SE gate broadcast: [B, 3, C, 9] * [B, 1, C, 1]
  if (
    rank === 4 &&
    aStrides[3] === 1 &&
    bStrides[3] === 0 &&
    bStrides[1] === 0
  ) {
    const d0 = outDims[0], d1 = outDims[1], d2 = outDims[2], d3 = outDims[3];
    let oi = 0;
    for (let i0 = 0; i0 < d0; i0++) {
      const a0 = i0 * aStrides[0];
      const b0 = i0 * bStrides[0];
      for (let i1 = 0; i1 < d1; i1++) {
        const a1 = a0 + i1 * aStrides[1];
        for (let i2 = 0; i2 < d2; i2++) {
          const a2 = a1 + i2 * aStrides[2];
          const bv = bd[b0 + i2 * bStrides[2]];
          if (mode === 'mul') {
            for (let i3 = 0; i3 < d3; i3++) out[oi++] = ad[a2 + i3] * bv;
          } else if (mode === 'add') {
            for (let i3 = 0; i3 < d3; i3++) out[oi++] = ad[a2 + i3] + bv;
          } else if (mode === 'sub') {
            for (let i3 = 0; i3 < d3; i3++) out[oi++] = ad[a2 + i3] - bv;
          } else if (mode === 'div') {
            for (let i3 = 0; i3 < d3; i3++) out[oi++] = ad[a2 + i3] / bv;
          } else {
            for (let i3 = 0; i3 < d3; i3++) out[oi++] = Math.pow(ad[a2 + i3], bv);
          }
        }
      }
    }
    return new PureOnnxTensor('float32', out, outDims);
  }

  const coords = new Int32Array(rank);
  for (let oi = 0; oi < total; oi++) {
    let ai = 0;
    let bi = 0;
    for (let d = 0; d < rank; d++) {
      ai += coords[d] * aStrides[d];
      bi += coords[d] * bStrides[d];
    }
    const va = ad[ai];
    const vb = bd[bi];
    out[oi] =
      mode === 'add' ? va + vb
      : mode === 'mul' ? va * vb
      : mode === 'sub' ? va - vb
      : mode === 'div' ? va / vb
      : Math.pow(va, vb);
    for (let d = rank - 1; d >= 0; d--) {
      if (++coords[d] < outDims[d]) break;
      coords[d] = 0;
    }
  }
  return new PureOnnxTensor('float32', out, outDims);
}

function opConv1D(
  x: PureTensor,
  w: PureTensor,
  b: PureTensor | undefined,
  attrs: Record<string, ParsedAttr>,
): PureTensor {
  const [N, cIn, L] = x.dims;
  const [cOut, wCIn, K] = w.dims;
  const group = attrs.group?.i ?? 1;
  const stride = attrs.strides?.ints?.[0] ?? 1;
  const dilation = attrs.dilations?.ints?.[0] ?? 1;
  const padL = attrs.pads?.ints?.[0] ?? 0;
  const padR = attrs.pads?.ints?.[1] ?? padL;
  const outL = Math.floor((L + padL + padR - dilation * (K - 1) - 1) / stride) + 1;

  const xData = x.data as Float32Array;
  const wData = w.data as Float32Array;
  const bData = b ? (b.data as Float32Array) : null;
  const out = new Float32Array(N * cOut * outL);

  if (group === 1 && stride === 1 && dilation === 1) {
    if (K === 1 && padL === 0 && padR === 0) {
      // Fast pointwise Conv1d (k=1)
      for (let n = 0; n < N; n++) {
        const xBatch = n * cIn * L;
        const oBatch = n * cOut * L;
        for (let co = 0; co < cOut; co++) {
          const oBase = oBatch + co * L;
          const bias = bData ? bData[co] : 0;
          for (let l = 0; l < L; l++) out[oBase + l] = bias;
          const wBase = co * cIn;
          for (let ci = 0; ci < cIn; ci++) {
            const wv = wData[wBase + ci];
            const xBase = xBatch + ci * L;
            for (let l = 0; l < L; l++) {
              out[oBase + l] += wv * xData[xBase + l];
            }
          }
        }
      }
      return new PureOnnxTensor('float32', out, [N, cOut, outL]);
    }

    if (K === 3 && padL === 1 && padR === 1 && L === 9) {
      // Ultra-fast register-accumulated Conv1d (k=3, pad=1, L=9) for Mahjong 9-rank suits
      for (let n = 0; n < N; n++) {
        const xBatch = n * cIn * 9;
        const oBatch = n * cOut * 9;
        for (let co = 0; co < cOut; co++) {
          const bias = bData ? bData[co] : 0;
          let o0 = bias, o1 = bias, o2 = bias, o3 = bias, o4 = bias;
          let o5 = bias, o6 = bias, o7 = bias, o8 = bias;
          let wIdx = co * cIn * 3;
          let xBase = xBatch;
          for (let ci = 0; ci < cIn; ci++) {
            const w0 = wData[wIdx];
            const w1 = wData[wIdx + 1];
            const w2 = wData[wIdx + 2];
            wIdx += 3;
            const x0 = xData[xBase];
            const x1 = xData[xBase + 1];
            const x2 = xData[xBase + 2];
            const x3 = xData[xBase + 3];
            const x4 = xData[xBase + 4];
            const x5 = xData[xBase + 5];
            const x6 = xData[xBase + 6];
            const x7 = xData[xBase + 7];
            const x8 = xData[xBase + 8];
            xBase += 9;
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
          const oBase = oBatch + co * 9;
          out[oBase] = o0;
          out[oBase + 1] = o1;
          out[oBase + 2] = o2;
          out[oBase + 3] = o3;
          out[oBase + 4] = o4;
          out[oBase + 5] = o5;
          out[oBase + 6] = o6;
          out[oBase + 7] = o7;
          out[oBase + 8] = o8;
        }
      }
      return new PureOnnxTensor('float32', out, [N, cOut, outL]);
    }

    if (K === 3 && padL === 1 && padR === 1 && L >= 2) {
      // Fast Conv1d (k=3, pad=1, stride=1) — hottest op in ResidualSE
      for (let n = 0; n < N; n++) {
        const xBatch = n * cIn * L;
        const oBatch = n * cOut * L;
        for (let co = 0; co < cOut; co++) {
          const oBase = oBatch + co * L;
          const bias = bData ? bData[co] : 0;
          for (let l = 0; l < L; l++) out[oBase + l] = bias;
          let wIdx = co * cIn * 3;
          for (let ci = 0; ci < cIn; ci++) {
            const w0 = wData[wIdx];
            const w1 = wData[wIdx + 1];
            const w2 = wData[wIdx + 2];
            wIdx += 3;
            const xBase = xBatch + ci * L;
            out[oBase] += w1 * xData[xBase] + w2 * xData[xBase + 1];
            for (let l = 1; l < L - 1; l++) {
              out[oBase + l] +=
                w0 * xData[xBase + l - 1] +
                w1 * xData[xBase + l] +
                w2 * xData[xBase + l + 1];
            }
            out[oBase + L - 1] += w0 * xData[xBase + L - 2] + w1 * xData[xBase + L - 1];
          }
        }
      }
      return new PureOnnxTensor('float32', out, [N, cOut, outL]);
    }
  }

  // General Conv1d fallback
  const cOutPerGroup = cOut / group;
  for (let n = 0; n < N; n++) {
    for (let g = 0; g < group; g++) {
      for (let coLocal = 0; coLocal < cOutPerGroup; coLocal++) {
        const co = g * cOutPerGroup + coLocal;
        const bias = bData ? bData[co] : 0;
        const oBase = (n * cOut + co) * outL;
        for (let ol = 0; ol < outL; ol++) {
          let sum = bias;
          const inStart = ol * stride - padL;
          for (let ciLocal = 0; ciLocal < wCIn; ciLocal++) {
            const ci = g * wCIn + ciLocal;
            const xBase = (n * cIn + ci) * L;
            const wBase = (co * wCIn + ciLocal) * K;
            for (let k = 0; k < K; k++) {
              const il = inStart + k * dilation;
              if (il >= 0 && il < L) {
                sum += xData[xBase + il] * wData[wBase + k];
              }
            }
          }
          out[oBase + ol] = sum;
        }
      }
    }
  }
  return new PureOnnxTensor('float32', out, [N, cOut, outL]);
}

function opGemm(
  a: PureTensor,
  b: PureTensor,
  c: PureTensor | undefined,
  attrs: Record<string, ParsedAttr>,
): PureTensor {
  const alpha = attrs.alpha?.f ?? 1.0;
  const beta = attrs.beta?.f ?? 1.0;
  const transA = (attrs.transA?.i ?? 0) !== 0;
  const transB = (attrs.transB?.i ?? 0) !== 0;

  const M = transA ? a.dims[1] : a.dims[0];
  const K = transA ? a.dims[0] : a.dims[1];
  const N = transB ? b.dims[0] : b.dims[1];

  const ad = a.data as Float32Array;
  const bd = b.data as Float32Array;
  const cd = c ? (c.data as Float32Array) : null;
  const out = new Float32Array(M * N);

  for (let m = 0; m < M; m++) {
    const oRow = m * N;
    for (let n = 0; n < N; n++) {
      let sum = 0;
      if (!transA && transB) {
        const aRow = m * K;
        const bRow = n * K;
        for (let k = 0; k < K; k++) sum += ad[aRow + k] * bd[bRow + k];
      } else if (!transA && !transB) {
        const aRow = m * K;
        for (let k = 0; k < K; k++) sum += ad[aRow + k] * bd[k * N + n];
      } else if (transA && transB) {
        const bRow = n * K;
        for (let k = 0; k < K; k++) sum += ad[k * M + m] * bd[bRow + k];
      } else {
        for (let k = 0; k < K; k++) sum += ad[k * M + m] * bd[k * N + n];
      }
      let val = alpha * sum;
      if (cd && c) {
        let bias = 0;
        if (c.dims.length === 0 || cd.length === 1) bias = cd[0];
        else if (c.dims.length === 1) bias = cd[c.dims[0] === 1 ? 0 : n];
        else {
          const cr = c.dims[0] === 1 ? 0 : m;
          const cc = c.dims[1] === 1 ? 0 : n;
          bias = cd[cr * c.dims[1] + cc];
        }
        val += beta * bias;
      }
      out[oRow + n] = val;
    }
  }
  return new PureOnnxTensor('float32', out, [M, N]);
}

function opMatMul(a: PureTensor, b: PureTensor): PureTensor {
  const aRank = a.dims.length;
  const bRank = b.dims.length;
  const M = a.dims[aRank - 2];
  const K = a.dims[aRank - 1];
  const N = b.dims[bRank - 1];
  const aBatchDims = a.dims.slice(0, aRank - 2);
  const bBatchDims = b.dims.slice(0, bRank - 2);
  const outBatchDims = broadcastShape(aBatchDims, bBatchDims);
  const outDims = [...outBatchDims, M, N];
  const batchRank = outBatchDims.length;
  const batchCount = outBatchDims.reduce((x, y) => x * y, 1);
  const aBatchStrides = alignedBroadcastStrides(aBatchDims, batchRank);
  const bBatchStrides = alignedBroadcastStrides(bBatchDims, batchRank);

  const ad = a.data as Float32Array;
  const bd = b.data as Float32Array;
  const out = new Float32Array(batchCount * M * N);
  const aMatSize = M * K;
  const bMatSize = K * N;
  const oMatSize = M * N;

  const coords = new Int32Array(batchRank);
  for (let bi = 0; bi < batchCount; bi++) {
    let aIdx = 0;
    let bIdx = 0;
    for (let d = 0; d < batchRank; d++) {
      aIdx += coords[d] * aBatchStrides[d];
      bIdx += coords[d] * bBatchStrides[d];
    }
    const aBase = aIdx * aMatSize;
    const bBase = bIdx * bMatSize;
    const oBase = bi * oMatSize;
    for (let m = 0; m < M; m++) {
      const aRow = aBase + m * K;
      const oRow = oBase + m * N;
      for (let k = 0; k < K; k++) {
        const av = ad[aRow + k];
        const bRow = bBase + k * N;
        for (let n = 0; n < N; n++) {
          out[oRow + n] += av * bd[bRow + n];
        }
      }
    }
    for (let d = batchRank - 1; d >= 0; d--) {
      if (++coords[d] < outBatchDims[d]) break;
      coords[d] = 0;
    }
  }
  return new PureOnnxTensor('float32', out, outDims);
}

function opReshape(x: PureTensor, shapeTensor: PureTensor, allowZero: boolean): PureTensor {
  const raw = shapeTensor.data;
  const outDims = new Array<number>(raw.length);
  const total = x.data.length;
  let negIdx = -1;
  let prod = 1;
  for (let i = 0; i < raw.length; i++) {
    const v = Number(raw[i]);
    if (v === -1) {
      negIdx = i;
      outDims[i] = -1;
    } else if (v === 0 && !allowZero) {
      outDims[i] = x.dims[i];
      prod *= outDims[i];
    } else {
      outDims[i] = v;
      prod *= v;
    }
  }
  if (negIdx >= 0) {
    outDims[negIdx] = total / prod;
  }
  return new PureOnnxTensor(x.type, x.data, outDims);
}

function opTranspose(x: PureTensor, perm?: number[]): PureTensor {
  const rank = x.dims.length;
  const p = perm ?? Array.from({ length: rank }, (_, i) => rank - 1 - i);
  const outDims = p.map((axis) => x.dims[axis]);
  const inStrides = computeStrides(x.dims);
  const mappedStrides = p.map((axis) => inStrides[axis]);
  const total = x.data.length;

  const out =
    x.type === 'float32'
      ? new Float32Array(total)
      : x.type === 'int64'
      ? new Int32Array(total)
      : new Uint8Array(total);
  const src = x.data;
  const coords = new Int32Array(rank);
  for (let oi = 0; oi < total; oi++) {
    let ii = 0;
    for (let d = 0; d < rank; d++) ii += coords[d] * mappedStrides[d];
    out[oi] = src[ii];
    for (let d = rank - 1; d >= 0; d--) {
      if (++coords[d] < outDims[d]) break;
      coords[d] = 0;
    }
  }
  return new PureOnnxTensor(x.type, out, outDims);
}

function opReduceMean(
  x: PureTensor,
  axesRaw: number[] | undefined,
  keepdims: boolean,
): PureTensor {
  const rank = x.dims.length;
  const axesSet = new Set<number>(
    (axesRaw ?? Array.from({ length: rank }, (_, i) => i)).map((a) => (a < 0 ? a + rank : a)),
  );
  const outDims: number[] = [];
  const reducedDims: number[] = [];
  let denom = 1;
  for (let d = 0; d < rank; d++) {
    if (axesSet.has(d)) {
      denom *= x.dims[d];
      if (keepdims) outDims.push(1);
    } else {
      outDims.push(x.dims[d]);
      reducedDims.push(d);
    }
  }
  const outSize = outDims.reduce((a, b) => a * b, 1);
  const out = new Float32Array(outSize);
  const outStridesFull = new Array<number>(rank).fill(0);
  {
    const compactStrides = computeStrides(reducedDims.map((d) => x.dims[d]));
    for (let i = 0; i < reducedDims.length; i++) {
      outStridesFull[reducedDims[i]] = compactStrides[i];
    }
  }

  const xd = x.data as Float32Array;
  const coords = new Int32Array(rank);
  const total = xd.length;
  for (let ii = 0; ii < total; ii++) {
    let oi = 0;
    for (let d = 0; d < rank; d++) oi += coords[d] * outStridesFull[d];
    out[oi] += xd[ii];
    for (let d = rank - 1; d >= 0; d--) {
      if (++coords[d] < x.dims[d]) break;
      coords[d] = 0;
    }
  }
  const inv = 1 / denom;
  for (let i = 0; i < outSize; i++) out[i] *= inv;
  return new PureOnnxTensor('float32', out, outDims);
}

function opUnsqueeze(x: PureTensor, axesRaw: number[]): PureTensor {
  const outRank = x.dims.length + axesRaw.length;
  const axes = new Set(axesRaw.map((a) => (a < 0 ? a + outRank : a)));
  const outDims = new Array<number>(outRank);
  let xi = 0;
  for (let d = 0; d < outRank; d++) {
    outDims[d] = axes.has(d) ? 1 : x.dims[xi++];
  }
  return new PureOnnxTensor(x.type, x.data, outDims);
}

function opSqueeze(x: PureTensor, axesRaw?: number[]): PureTensor {
  const rank = x.dims.length;
  const axes = axesRaw ? new Set(axesRaw.map((a) => (a < 0 ? a + rank : a))) : null;
  const outDims = x.dims.filter((dim, idx) => (axes ? !axes.has(idx) : dim !== 1));
  return new PureOnnxTensor(x.type, x.data, outDims);
}

function opSlice(
  x: PureTensor,
  startsT: PureTensor,
  endsT: PureTensor,
  axesT?: PureTensor,
  stepsT?: PureTensor,
): PureTensor {
  const rank = x.dims.length;
  const starts = new Array<number>(rank).fill(0);
  const ends = x.dims.slice();
  const steps = new Array<number>(rank).fill(1);

  const count = startsT.data.length;
  for (let i = 0; i < count; i++) {
    let axis = axesT ? Number(axesT.data[i]) : i;
    if (axis < 0) axis += rank;
    const dim = x.dims[axis];
    const step = stepsT ? Number(stepsT.data[i]) : 1;
    let s = Number(startsT.data[i]);
    let e = Number(endsT.data[i]);
    if (s < 0) s += dim;
    if (e < 0) e += dim;
    if (step > 0) {
      s = Math.max(0, Math.min(dim, s));
      e = Math.max(0, Math.min(dim, e));
    } else {
      s = Math.max(-1, Math.min(dim - 1, s));
      e = Math.max(-1, Math.min(dim - 1, e));
    }
    starts[axis] = s;
    ends[axis] = e;
    steps[axis] = step;
  }

  const outDims = new Array<number>(rank);
  for (let d = 0; d < rank; d++) {
    const step = steps[d];
    const span = step > 0 ? Math.max(0, ends[d] - starts[d]) : Math.max(0, starts[d] - ends[d]);
    outDims[d] = Math.ceil(span / Math.abs(step));
  }
  const total = outDims.reduce((a, b) => a * b, 1);
  const inStrides = computeStrides(x.dims);
  const out =
    x.type === 'float32'
      ? new Float32Array(total)
      : x.type === 'int64'
      ? new Int32Array(total)
      : new Uint8Array(total);
  const src = x.data;
  const coords = new Int32Array(rank);
  for (let oi = 0; oi < total; oi++) {
    let ii = 0;
    for (let d = 0; d < rank; d++) {
      ii += (starts[d] + coords[d] * steps[d]) * inStrides[d];
    }
    out[oi] = src[ii];
    for (let d = rank - 1; d >= 0; d--) {
      if (++coords[d] < outDims[d]) break;
      coords[d] = 0;
    }
  }
  return new PureOnnxTensor(x.type, out, outDims);
}

function opConcat(tensors: PureTensor[], axisAttr: number): PureTensor {
  const rank = tensors[0].dims.length;
  const axis = axisAttr < 0 ? axisAttr + rank : axisAttr;
  const outDims = tensors[0].dims.slice();
  let sumAxis = 0;
  for (const t of tensors) sumAxis += t.dims[axis];
  outDims[axis] = sumAxis;

  let outer = 1;
  for (let d = 0; d < axis; d++) outer *= outDims[d];
  let inner = 1;
  for (let d = axis + 1; d < rank; d++) inner *= outDims[d];

  const total = outer * sumAxis * inner;
  const dtype = tensors[0].type;
  const out =
    dtype === 'float32'
      ? new Float32Array(total)
      : dtype === 'int64'
      ? new Int32Array(total)
      : new Uint8Array(total);

  const outBlock = sumAxis * inner;
  let axisOffset = 0;
  for (const t of tensors) {
    const chunk = t.dims[axis] * inner;
    const src = t.data;
    for (let o = 0; o < outer; o++) {
      const dstStart = o * outBlock + axisOffset * inner;
      const srcStart = o * chunk;
      out.set(src.subarray(srcStart, srcStart + chunk), dstStart);
    }
    axisOffset += t.dims[axis];
  }
  return new PureOnnxTensor(dtype, out, outDims);
}

function opSoftmax(x: PureTensor, axisAttr: number): PureTensor {
  const rank = x.dims.length;
  const axis = axisAttr < 0 ? axisAttr + rank : axisAttr;
  let outer = 1;
  for (let d = 0; d < axis; d++) outer *= x.dims[d];
  const dim = x.dims[axis];
  let inner = 1;
  for (let d = axis + 1; d < rank; d++) inner *= x.dims[d];

  const xd = x.data as Float32Array;
  const out = new Float32Array(xd.length);
  for (let o = 0; o < outer; o++) {
    for (let k = 0; k < inner; k++) {
      const base = o * dim * inner + k;
      let maxVal = -Infinity;
      for (let i = 0; i < dim; i++) {
        const v = xd[base + i * inner];
        if (v > maxVal) maxVal = v;
      }
      let sum = 0;
      for (let i = 0; i < dim; i++) {
        const e = Math.exp(xd[base + i * inner] - maxVal);
        out[base + i * inner] = e;
        sum += e;
      }
      const inv = 1 / sum;
      for (let i = 0; i < dim; i++) {
        out[base + i * inner] *= inv;
      }
    }
  }
  return new PureOnnxTensor('float32', out, x.dims);
}

function opLayerNorm(
  x: PureTensor,
  scale: PureTensor,
  bias: PureTensor | undefined,
  axisAttr: number,
  eps: number,
): PureTensor {
  const rank = x.dims.length;
  const axis = axisAttr < 0 ? axisAttr + rank : axisAttr;
  let outer = 1;
  for (let d = 0; d < axis; d++) outer *= x.dims[d];
  let inner = 1;
  for (let d = axis; d < rank; d++) inner *= x.dims[d];

  const xd = x.data as Float32Array;
  const sd = scale.data as Float32Array;
  const bd = bias ? (bias.data as Float32Array) : null;
  const out = new Float32Array(xd.length);

  for (let o = 0; o < outer; o++) {
    const base = o * inner;
    let mean = 0;
    for (let i = 0; i < inner; i++) mean += xd[base + i];
    mean /= inner;
    let variance = 0;
    for (let i = 0; i < inner; i++) {
      const diff = xd[base + i] - mean;
      variance += diff * diff;
    }
    const invStd = 1 / Math.sqrt(variance / inner + eps);
    for (let i = 0; i < inner; i++) {
      const norm = (xd[base + i] - mean) * invStd;
      out[base + i] = norm * sd[i] + (bd ? bd[i] : 0);
    }
  }
  return new PureOnnxTensor('float32', out, x.dims);
}

function opLess(a: PureTensor, b: PureTensor): PureTensor {
  const outDims = broadcastShape(a.dims, b.dims);
  const rank = outDims.length;
  const total = outDims.reduce((x, y) => x * y, 1);
  const out = new Uint8Array(total);
  const ad = a.data;
  const bd = b.data;
  if (bd.length === 1) {
    const s = Number(bd[0]);
    for (let i = 0; i < total; i++) out[i] = Number(ad[i]) < s ? 1 : 0;
    return new PureOnnxTensor('bool', out, outDims);
  }
  const aStrides = alignedBroadcastStrides(a.dims, rank);
  const bStrides = alignedBroadcastStrides(b.dims, rank);
  const coords = new Int32Array(rank);
  for (let oi = 0; oi < total; oi++) {
    let ai = 0, bi = 0;
    for (let d = 0; d < rank; d++) {
      ai += coords[d] * aStrides[d];
      bi += coords[d] * bStrides[d];
    }
    out[oi] = Number(ad[ai]) < Number(bd[bi]) ? 1 : 0;
    for (let d = rank - 1; d >= 0; d--) {
      if (++coords[d] < outDims[d]) break;
      coords[d] = 0;
    }
  }
  return new PureOnnxTensor('bool', out, outDims);
}

function opWhere(cond: PureTensor, x: PureTensor, y: PureTensor): PureTensor {
  const outDims = broadcastShape(broadcastShape(cond.dims, x.dims), y.dims);
  const rank = outDims.length;
  const total = outDims.reduce((a, b) => a * b, 1);
  const cd = cond.data;
  const xd = x.data;
  const yd = y.data;
  const dtype = y.type;
  const out =
    dtype === 'float32'
      ? new Float32Array(total)
      : dtype === 'int64'
      ? new Int32Array(total)
      : new Uint8Array(total);

  if (sameShape(cond.dims, y.dims) && xd.length === 1) {
    const xv = Number(xd[0]);
    for (let i = 0; i < total; i++) out[i] = cd[i] ? xv : Number(yd[i]);
    return new PureOnnxTensor(dtype, out, outDims);
  }
  const cStrides = alignedBroadcastStrides(cond.dims, rank);
  const xStrides = alignedBroadcastStrides(x.dims, rank);
  const yStrides = alignedBroadcastStrides(y.dims, rank);
  const coords = new Int32Array(rank);
  for (let oi = 0; oi < total; oi++) {
    let ci = 0, xi = 0, yi = 0;
    for (let d = 0; d < rank; d++) {
      ci += coords[d] * cStrides[d];
      xi += coords[d] * xStrides[d];
      yi += coords[d] * yStrides[d];
    }
    out[oi] = cd[ci] ? Number(xd[xi]) : Number(yd[yi]);
    for (let d = rank - 1; d >= 0; d--) {
      if (++coords[d] < outDims[d]) break;
      coords[d] = 0;
    }
  }
  return new PureOnnxTensor(dtype, out, outDims);
}

function opCast(x: PureTensor, to: number): PureTensor {
  if (to === 1) {
    if (x.type === 'float32') return x;
    return new PureOnnxTensor('float32', Float32Array.from(x.data), x.dims);
  }
  if (to === 6 || to === 7) {
    if (x.type === 'int64') return x;
    return new PureOnnxTensor('int64', Int32Array.from(x.data), x.dims);
  }
  if (to === 9) {
    if (x.type === 'bool') return x;
    const out = new Uint8Array(x.data.length);
    for (let i = 0; i < out.length; i++) out[i] = x.data[i] ? 1 : 0;
    return new PureOnnxTensor('bool', out, x.dims);
  }
  throw new Error(`Unsupported ONNX Cast target type: ${to}`);
}

function opGather(data: PureTensor, indices: PureTensor, axisAttr: number): PureTensor {
  const rank = data.dims.length;
  const axis = axisAttr < 0 ? axisAttr + rank : axisAttr;
  const outDims = [...data.dims.slice(0, axis), ...indices.dims, ...data.dims.slice(axis + 1)];
  let outer = 1;
  for (let d = 0; d < axis; d++) outer *= data.dims[d];
  const axisDim = data.dims[axis];
  let inner = 1;
  for (let d = axis + 1; d < rank; d++) inner *= data.dims[d];

  const idxData = indices.data;
  const idxLen = idxData.length;
  const total = outer * idxLen * inner;
  const out =
    data.type === 'float32'
      ? new Float32Array(total)
      : data.type === 'int64'
      ? new Int32Array(total)
      : new Uint8Array(total);
  const src = data.data;

  for (let o = 0; o < outer; o++) {
    for (let i = 0; i < idxLen; i++) {
      let idx = Number(idxData[i]);
      if (idx < 0) idx += axisDim;
      const srcStart = (o * axisDim + idx) * inner;
      const dstStart = (o * idxLen + i) * inner;
      out.set(src.subarray(srcStart, srcStart + inner), dstStart);
    }
  }
  return new PureOnnxTensor(data.type, out, outDims);
}

// ==================== Graph Executor ====================

function executeGraph(
  graph: ParsedGraph,
  feeds: Record<string, PureTensor>,
): Record<string, PureTensor> {
  const env = new Map<string, PureTensor>(graph.initializers);
  for (const [k, v] of Object.entries(feeds)) env.set(k, v);

  const get = (name: string): PureTensor => {
    const t = env.get(name);
    if (!t) throw new Error(`ONNX missing tensor: ${name}`);
    return t;
  };
  const getOpt = (name?: string): PureTensor | undefined => (name ? env.get(name) : undefined);

  for (const node of graph.nodes) {
    const { opType, inputs, outputs, attrs } = node;
    let out: PureTensor;

    switch (opType) {
      case 'Constant': {
        if (attrs.value?.t) out = attrs.value.t;
        else if (attrs.value_float?.f !== undefined)
          out = new PureOnnxTensor('float32', new Float32Array([attrs.value_float.f]), []);
        else if (attrs.value_int?.i !== undefined)
          out = new PureOnnxTensor('int64', new Int32Array([attrs.value_int.i]), []);
        else if (attrs.value_ints?.ints)
          out = new PureOnnxTensor('int64', Int32Array.from(attrs.value_ints.ints), [attrs.value_ints.ints.length]);
        else if (attrs.value_floats?.floats)
          out = new PureOnnxTensor('float32', Float32Array.from(attrs.value_floats.floats), [attrs.value_floats.floats.length]);
        else throw new Error('ONNX Constant missing value attribute');
        break;
      }
      case 'Reshape':
        out = opReshape(get(inputs[0]), get(inputs[1]), (attrs.allowzero?.i ?? 0) !== 0);
        break;
      case 'Transpose':
        out = opTranspose(get(inputs[0]), attrs.perm?.ints);
        break;
      case 'Conv':
        out = opConv1D(get(inputs[0]), get(inputs[1]), getOpt(inputs[2]), attrs);
        break;
      case 'Sigmoid': {
        const x = get(inputs[0]);
        const xd = x.data as Float32Array;
        const res = new Float32Array(xd.length);
        for (let i = 0; i < xd.length; i++) res[i] = 1 / (1 + Math.exp(-xd[i]));
        out = new PureOnnxTensor('float32', res, x.dims);
        break;
      }
      case 'Relu': {
        const x = get(inputs[0]);
        const xd = x.data as Float32Array;
        const res = new Float32Array(xd.length);
        for (let i = 0; i < xd.length; i++) res[i] = xd[i] > 0 ? xd[i] : 0;
        out = new PureOnnxTensor('float32', res, x.dims);
        break;
      }
      case 'Sqrt': {
        const x = get(inputs[0]);
        const xd = x.data as Float32Array;
        const res = new Float32Array(xd.length);
        for (let i = 0; i < xd.length; i++) res[i] = Math.sqrt(xd[i]);
        out = new PureOnnxTensor('float32', res, x.dims);
        break;
      }
      case 'Add':
        out = opBinaryFloat(get(inputs[0]), get(inputs[1]), 'add');
        break;
      case 'Sub':
        out = opBinaryFloat(get(inputs[0]), get(inputs[1]), 'sub');
        break;
      case 'Mul':
        out = opBinaryFloat(get(inputs[0]), get(inputs[1]), 'mul');
        break;
      case 'Div':
        out = opBinaryFloat(get(inputs[0]), get(inputs[1]), 'div');
        break;
      case 'Pow':
        out = opBinaryFloat(get(inputs[0]), get(inputs[1]), 'pow');
        break;
      case 'ReduceMean': {
        const axes = inputs[1]
          ? Array.from(get(inputs[1]).data, Number)
          : attrs.axes?.ints;
        out = opReduceMean(get(inputs[0]), axes, (attrs.keepdims?.i ?? 1) !== 0);
        break;
      }
      case 'Gemm':
        out = opGemm(get(inputs[0]), get(inputs[1]), getOpt(inputs[2]), attrs);
        break;
      case 'MatMul':
        out = opMatMul(get(inputs[0]), get(inputs[1]));
        break;
      case 'Softmax':
        out = opSoftmax(get(inputs[0]), attrs.axis?.i ?? -1);
        break;
      case 'LayerNormalization':
        out = opLayerNorm(
          get(inputs[0]),
          get(inputs[1]),
          getOpt(inputs[2]),
          attrs.axis?.i ?? -1,
          attrs.epsilon?.f ?? 1e-5,
        );
        break;
      case 'Unsqueeze': {
        const axes = inputs[1]
          ? Array.from(get(inputs[1]).data, Number)
          : (attrs.axes?.ints ?? []);
        out = opUnsqueeze(get(inputs[0]), axes);
        break;
      }
      case 'Squeeze': {
        const axes = inputs[1]
          ? Array.from(get(inputs[1]).data, Number)
          : attrs.axes?.ints;
        out = opSqueeze(get(inputs[0]), axes);
        break;
      }
      case 'Slice':
        out = opSlice(
          get(inputs[0]),
          get(inputs[1]),
          get(inputs[2]),
          getOpt(inputs[3]),
          getOpt(inputs[4]),
        );
        break;
      case 'Flatten': {
        const x = get(inputs[0]);
        const rank = x.dims.length;
        const axisRaw = attrs.axis?.i ?? 1;
        const axis = axisRaw < 0 ? axisRaw + rank : axisRaw;
        let d0 = 1;
        for (let i = 0; i < axis; i++) d0 *= x.dims[i];
        let d1 = 1;
        for (let i = axis; i < rank; i++) d1 *= x.dims[i];
        out = new PureOnnxTensor(x.type, x.data, [d0, d1]);
        break;
      }
      case 'Concat':
        out = opConcat(inputs.map(get), attrs.axis?.i ?? 0);
        break;
      case 'Cast':
        out = opCast(get(inputs[0]), attrs.to?.i ?? 1);
        break;
      case 'Less':
        out = opLess(get(inputs[0]), get(inputs[1]));
        break;
      case 'Where':
        out = opWhere(get(inputs[0]), get(inputs[1]), get(inputs[2]));
        break;
      case 'Shape': {
        const x = get(inputs[0]);
        out = new PureOnnxTensor('int64', Int32Array.from(x.dims), [x.dims.length]);
        break;
      }
      case 'Gather':
        out = opGather(get(inputs[0]), get(inputs[1]), attrs.axis?.i ?? 0);
        break;
      case 'ConstantOfShape': {
        const shape = Array.from(get(inputs[0]).data, Number);
        const total = shape.reduce((a, b) => a * b, 1);
        const valT = attrs.value?.t;
        const dtype: DType = valT?.type ?? 'float32';
        const fill = valT ? Number(valT.data[0]) : 0;
        const arr =
          dtype === 'float32'
            ? new Float32Array(total).fill(fill)
            : dtype === 'int64'
            ? new Int32Array(total).fill(fill)
            : new Uint8Array(total).fill(fill);
        out = new PureOnnxTensor(dtype, arr, shape);
        break;
      }
      default:
        throw new Error(`Unsupported ONNX operator in pure runtime: ${opType}`);
    }

    env.set(outputs[0], out);
  }

  const result: Record<string, PureTensor> = {};
  for (const name of graph.outputs) {
    result[name] = get(name);
  }
  return result;
}

/** 创建零外部依赖的纯 TS ONNX Runtime，兼容 loadPolicy() 协议。 */
export function createPureOnnxRuntime(): Runtime<PureOnnxTensor> {
  return {
    Tensor: PureOnnxTensor as unknown as Runtime<PureOnnxTensor>['Tensor'],
    InferenceSession: {
      async create(bytes: Uint8Array) {
        const graph = parseOnnxModel(bytes);
        return {
          async run(feeds: Record<string, PureOnnxTensor>) {
            return executeGraph(graph, feeds);
          },
          async release() {
            // 纯 JS 内存随 GC 自动回收
          },
        };
      },
    },
  };
}
