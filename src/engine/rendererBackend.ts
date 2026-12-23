import * as THREE from 'three/webgpu';

export type ActiveRenderBackend = 'webgpu' | 'webgl2' | 'initializing';

export interface RendererBackendInfo {
  backend: 'webgpu' | 'webgl2';
  isSoftware: boolean;
}

const SOFTWARE_GPU_RE = /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i;

/**
 * 在 `await renderer.init()` 之后读取实际生效的图形后端（WebGPU 或 WebGL 2 回退）
 * 与软件渲染状态，避免额外创建离屏 WebGL2 Canvas 与 `WEBGL_lose_context`。
 */
export function inspectRendererBackend(renderer: THREE.WebGPURenderer): RendererBackendInfo {
  const rawBackend = renderer.backend as {
    isWebGPUBackend?: boolean;
    device?: { adapterInfo?: { description?: string; device?: string; architecture?: string } };
  };

  if (rawBackend?.isWebGPUBackend === true) {
    const info = rawBackend.device?.adapterInfo;
    const desc = [info?.description, info?.device, info?.architecture].filter(Boolean).join(' ');
    return {
      backend: 'webgpu',
      isSoftware: desc.length > 0 && SOFTWARE_GPU_RE.test(desc),
    };
  }

  let isSoftware = false;
  try {
    const gl = renderer.getContext() as WebGL2RenderingContext | null;
    if (gl && typeof gl.getParameter === 'function') {
      const ext = gl.getExtension('WEBGL_debug_renderer_info');
      const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
      const gpu = String(gl.getParameter(param) ?? '');
      isSoftware = SOFTWARE_GPU_RE.test(gpu);
    }
  } catch {
    isSoftware = false;
  }

  return {
    backend: 'webgl2',
    isSoftware,
  };
}
