import { UniformPacker, UniformSchema, UniformValues } from './uniform-packer.js';

export type { UniformType, UniformSchema, UniformValues } from './uniform-packer.js';

const BUILTIN_HEADER = /* wgsl */ `
struct CanvasBuiltins {
  resolution: vec2f,
  dpr: f32,
  _pad: f32,
};

@group(0) @binding(0) var inputSampler: sampler;
@group(0) @binding(1) var inputTex: texture_2d<f32>;
@group(0) @binding(2) var<uniform> canvas: CanvasBuiltins;

struct VertexOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

@vertex
fn _vs_fullscreen(@builtin(vertex_index) idx: u32) -> VertexOut {
  var pos = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var out: VertexOut;
  out.pos = vec4f(pos[idx], 0.0, 1.0);
  out.uv = vec2f(pos[idx].x * 0.5 + 0.5, 0.5 - pos[idx].y * 0.5);
  return out;
}
`;

export interface ShaderConfig<S extends UniformSchema = UniformSchema> {
  wgsl: string;
  uniforms?: S;
  entryPoint?: string;
}

export interface FilterPass {
  shader: CanvasShader;
  uniforms?: UniformValues;
}

export class CanvasShader<S extends UniformSchema = UniformSchema> {
  readonly pipeline: GPURenderPipeline;
  readonly uniformBuffer: GPUBuffer | null = null;
  readonly uniformBindGroup: GPUBindGroup | null = null;
  private readonly packer: UniformPacker | null = null;

  constructor(
    private readonly device: GPUDevice,
    format: GPUTextureFormat,
    group0Layout: GPUBindGroupLayout,
    config: ShaderConfig<S>
  ) {
    const module = device.createShaderModule({
      code: `${BUILTIN_HEADER}\n${config.wgsl}`,
    });

    const bindGroupLayouts: GPUBindGroupLayout[] = [group0Layout];
    let group1Layout: GPUBindGroupLayout | null = null;

    if (config.uniforms && Object.keys(config.uniforms).length > 0) {
      this.packer = new UniformPacker(config.uniforms);
      group1Layout = device.createBindGroupLayout({
        entries: [{
          binding: 0,
          visibility: GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform' },
        }],
      });
      bindGroupLayouts.push(group1Layout);

      this.uniformBuffer = device.createBuffer({
        size: this.packer.byteLength,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      this.uniformBindGroup = device.createBindGroup({
        layout: group1Layout,
        entries: [{ binding: 0, resource: { buffer: this.uniformBuffer } }],
      });
    }

    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts });

    this.pipeline = device.createRenderPipeline({
      layout: pipelineLayout,
      vertex: { module, entryPoint: '_vs_fullscreen' },
      fragment: {
        module,
        entryPoint: config.entryPoint ?? 'main',
        targets: [{ format }],
      },
      primitive: { topology: 'triangle-list' },
    });
  }

  /** Update uniform values directly on the shader instance before drawing */
  setUniforms(values: UniformValues): this {
    if (this.packer && this.uniformBuffer) {
      this.device.queue.writeBuffer(this.uniformBuffer, 0, this.packer.pack(values));
    }
    return this;
  }

  destroy(): void {
    this.uniformBuffer?.destroy();
  }
}

export class WebGPUCanvasFilter {
  private readonly sampler: GPUSampler;
  private readonly builtinBuffer: GPUBuffer;
  private readonly group0Layout: GPUBindGroupLayout;
  private readonly staging2D: OffscreenCanvas;
  private readonly staging2DCtx: OffscreenCanvasRenderingContext2D;
  private readonly outputGPUCanvas: OffscreenCanvas;
  private readonly outputGPUCtx: GPUCanvasContext;
  private readonly texturePool = new Map<string, [GPUTexture, GPUTexture, GPUBindGroup, GPUBindGroup]>();

  private constructor(
    private readonly device: GPUDevice,
    private readonly format: GPUTextureFormat
  ) {
    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    this.builtinBuffer = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.group0Layout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      ],
    });

    this.staging2D = new OffscreenCanvas(1, 1);
    this.staging2DCtx = this.staging2D.getContext('2d')!;

    this.outputGPUCanvas = new OffscreenCanvas(1, 1);
    this.outputGPUCtx = this.outputGPUCanvas.getContext('webgpu')!;
    this.outputGPUCtx.configure({
      device,
      format,
      alphaMode: 'premultiplied',
    });
  }

  static async create(): Promise<WebGPUCanvasFilter> {
    if (!navigator.gpu) throw new Error('WebGPU is not supported in this browser.');
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error('Failed to acquire WebGPU adapter.');
    const device = await adapter.requestDevice();
    const format = navigator.gpu.getPreferredCanvasFormat();
    return new WebGPUCanvasFilter(device, format);
  }

  createShader<S extends UniformSchema>(config: ShaderConfig<S>): CanvasShader<S> {
    return new CanvasShader(this.device, this.format, this.group0Layout, config);
  }

  /** Execute a callback on an isolated 2D layer and composite the shaded result */
  apply(
    targetCtx: CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D,
    passes: FilterPass[],
    drawLayer: (ctx: OffscreenCanvasRenderingContext2D) => void
  ): void {
    const { width, height } = targetCtx.canvas;
    if (width === 0 || height === 0 || passes.length === 0) {
      drawLayer(targetCtx as OffscreenCanvasRenderingContext2D);
      return;
    }

    if (this.staging2D.width !== width || this.staging2D.height !== height) {
      this.staging2D.width = width;
      this.staging2D.height = height;
    }

    this.staging2DCtx.clearRect(0, 0, width, height);
    this.staging2DCtx.save();
    drawLayer(this.staging2DCtx);
    this.staging2DCtx.restore();

    this.shadeSourceCanvas(this.staging2D, targetCtx, passes);
  }

  /** Shade an existing 2D canvas or OffscreenCanvas directly onto targetCtx */
  shadeSourceCanvas(
    sourceCanvas: HTMLCanvasElement | OffscreenCanvas,
    targetCtx: CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D,
    passes: FilterPass[]
  ): void {
    const { width, height } = sourceCanvas;
    if (width === 0 || height === 0 || passes.length === 0) return;

    if (this.outputGPUCanvas.width !== width || this.outputGPUCanvas.height !== height) {
      this.outputGPUCanvas.width = width;
      this.outputGPUCanvas.height = height;
    }

    const [texA, texB, group0A, group0B] = this.getPooledResources(width, height);

    this.device.queue.copyExternalImageToTexture(
      { source: sourceCanvas },
      { texture: texA, premultipliedAlpha: true },
      [width, height]
    );

    const dpr = typeof window !== 'undefined' ? window.devicePixelRatio : 1;
    this.device.queue.writeBuffer(this.builtinBuffer, 0, new Float32Array([width, height, dpr, 0]));

    const encoder = this.device.createCommandEncoder();
    let readGroup0 = group0A;
    let writeGroup0 = group0B;
    let writeTex = texB;

    for (let i = 0; i < passes.length; i++) {
      const { shader, uniforms } = passes[i];
      const isLast = i === passes.length - 1;
      const targetView = isLast
        ? this.outputGPUCtx.getCurrentTexture().createView()
        : writeTex.createView();

      if (uniforms) shader.setUniforms(uniforms);

      const passEncoder = encoder.beginRenderPass({
        colorAttachments: [{
          view: targetView,
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
      });

      passEncoder.setPipeline(shader.pipeline);
      passEncoder.setBindGroup(0, readGroup0);
      if (shader.uniformBindGroup) {
        passEncoder.setBindGroup(1, shader.uniformBindGroup);
      }
      passEncoder.draw(3);
      passEncoder.end();

      [readGroup0, writeGroup0] = [writeGroup0, readGroup0];
      writeTex = writeTex === texB ? texA : texB;
    }

    this.device.queue.submit([encoder.finish()]);

    targetCtx.save();
    targetCtx.setTransform(1, 0, 0, 1, 0, 0);
    targetCtx.drawImage(this.outputGPUCanvas, 0, 0);
    targetCtx.restore();
  }

  private getPooledResources(
    width: number,
    height: number
  ): [GPUTexture, GPUTexture, GPUBindGroup, GPUBindGroup] {
    const key = `${width}x${height}`;
    let entry = this.texturePool.get(key);
    if (!entry) {
      const desc: GPUTextureDescriptor = {
        size: [width, height],
        format: this.format,
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
      };
      const texA = this.device.createTexture(desc);
      const texB = this.device.createTexture(desc);

      const makeGroup0 = (tex: GPUTexture) =>
        this.device.createBindGroup({
          layout: this.group0Layout,
          entries: [
            { binding: 0, resource: this.sampler },
            { binding: 1, resource: tex.createView() },
            { binding: 2, resource: { buffer: this.builtinBuffer } },
          ],
        });

      entry = [texA, texB, makeGroup0(texA), makeGroup0(texB)];
      this.texturePool.set(key, entry);
    }
    return entry;
  }

  destroy(): void {
    for (const [a, b] of this.texturePool.values()) {
      a.destroy();
      b.destroy();
    }
    this.texturePool.clear();
    this.builtinBuffer.destroy();
  }
}
