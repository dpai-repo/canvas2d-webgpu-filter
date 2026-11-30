import { WebGPUCanvasFilter, CanvasShader, ShaderConfig, UniformSchema, FilterPass } from './index.js';

export type FilterInput = CanvasShader | FilterPass | Array<CanvasShader | FilterPass>;

interface LayerFrame {
  canvas: OffscreenCanvas;
  ctx: OffscreenCanvasRenderingContext2D;
  passes: FilterPass[];
}

const activeSingleFilters = new WeakMap<CanvasRenderingContext2D, FilterPass[]>();
const layerStacks = new WeakMap<CanvasRenderingContext2D, LayerFrame[]>();
let sharedEnginePromise: Promise<WebGPUCanvasFilter> | null = null;

function normalizePasses(input: FilterInput): FilterPass[] {
  const list = Array.isArray(input) ? input : [input];
  return list.map((item) => (item instanceof CanvasShader ? { shader: item } : item));
}

function isCustomFilter(val: unknown): val is FilterInput {
  if (val instanceof CanvasShader) return true;
  if (val && typeof val === 'object' && 'shader' in val && (val as FilterPass).shader instanceof CanvasShader) {
    return true;
  }
  return Array.isArray(val) && val.length > 0 && val.every((item) => isCustomFilter(item));
}

function copyContextState(
  from: CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D,
  to: CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D
): void {
  to.setTransform(from.getTransform());
  to.globalAlpha = from.globalAlpha;
  to.globalCompositeOperation = from.globalCompositeOperation;
  to.fillStyle = from.fillStyle;
  to.strokeStyle = from.strokeStyle;
  to.lineWidth = from.lineWidth;
  to.lineCap = from.lineCap;
  to.lineJoin = from.lineJoin;
  to.miterLimit = from.miterLimit;
  to.shadowBlur = from.shadowBlur;
  to.shadowColor = from.shadowColor;
  to.shadowOffsetX = from.shadowOffsetX;
  to.shadowOffsetY = from.shadowOffsetY;
  to.font = from.font;
  to.textAlign = from.textAlign;
  to.textBaseline = from.textBaseline;
}

// Methods forwarded to the active OffscreenCanvas when inside beginFilterLayer()
const FORWARDED_METHODS = [
  'arc', 'arcTo', 'beginPath', 'bezierCurveTo', 'clearRect', 'clip', 'closePath',
  'drawImage', 'ellipse', 'fill', 'fillRect', 'fillText', 'lineTo', 'moveTo',
  'quadraticCurveTo', 'rect', 'resetTransform', 'restore', 'rotate', 'roundRect',
  'save', 'scale', 'setLineDash', 'setTransform', 'stroke', 'strokeRect', 'strokeText',
  'transform', 'translate',
] as const;

// Properties synchronized when inside beginFilterLayer()
const FORWARDED_PROPS = [
  'fillStyle', 'strokeStyle', 'globalAlpha', 'globalCompositeOperation',
  'lineWidth', 'lineCap', 'lineJoin', 'miterLimit', 'lineDashOffset',
  'shadowBlur', 'shadowColor', 'shadowOffsetX', 'shadowOffsetY',
  'font', 'textAlign', 'textBaseline', 'direction', 'imageSmoothingEnabled',
] as const;

export async function installCanvasShaderPolyfill(): Promise<WebGPUCanvasFilter> {
  sharedEnginePromise ??= WebGPUCanvasFilter.create();
  const engine = await sharedEnginePromise;

  const proto = CanvasRenderingContext2D.prototype as any;
  if (proto.__webgpuFilterInstalled) return engine;
  proto.__webgpuFilterInstalled = true;

  // 1. ctx.createCanvasShader()
  proto.createCanvasShader = function <S extends UniformSchema>(config: ShaderConfig<S>) {
    return engine.createShader(config);
  };

  // 2. Multi-draw-call batching: ctx.beginFilterLayer() & ctx.endFilterLayer()
  proto.beginFilterLayer = function (filter: FilterInput) {
    const stack = layerStacks.get(this) ?? [];
    const parentCtx = stack.length > 0 ? stack[stack.length - 1].ctx : this;
    const { width, height } = this.canvas;

    const layerCanvas = new OffscreenCanvas(Math.max(1, width), Math.max(1, height));
    const layerCtx = layerCanvas.getContext('2d')!;
    copyContextState(parentCtx, layerCtx);

    stack.push({
      canvas: layerCanvas,
      ctx: layerCtx,
      passes: normalizePasses(filter),
    });
    layerStacks.set(this, stack);
  };

  proto.endFilterLayer = function () {
    const stack = layerStacks.get(this);
    const frame = stack?.pop();
    if (!frame) {
      throw new Error('endFilterLayer() called without a matching beginFilterLayer().');
    }

    const targetCtx = stack && stack.length > 0 ? stack[stack.length - 1].ctx : this;
    engine.shadeSourceCanvas(frame.canvas, targetCtx, frame.passes);
  };

  // 3. Intercept ctx.filter for single-call convenience
  const nativeFilterDesc = Object.getOwnPropertyDescriptor(CanvasRenderingContext2D.prototype, 'filter')!;
  Object.defineProperty(CanvasRenderingContext2D.prototype, 'filter', {
    get() {
      return activeSingleFilters.get(this) ?? nativeFilterDesc.get!.call(this);
    },
    set(val: unknown) {
      if (isCustomFilter(val)) {
        activeSingleFilters.set(this, normalizePasses(val));
        nativeFilterDesc.set!.call(this, 'none');
      } else {
        activeSingleFilters.delete(this);
        nativeFilterDesc.set!.call(this, val);
      }
    },
  });

  // 4. Intercept state properties when a filter layer is open
  for (const prop of FORWARDED_PROPS) {
    const desc = Object.getOwnPropertyDescriptor(CanvasRenderingContext2D.prototype, prop);
    if (!desc?.get || !desc?.set) continue;

    Object.defineProperty(CanvasRenderingContext2D.prototype, prop, {
      get() {
        const stack = layerStacks.get(this);
        if (stack && stack.length > 0) {
          return (stack[stack.length - 1].ctx as any)[prop];
        }
        return desc.get!.call(this);
      },
      set(val: unknown) {
        const stack = layerStacks.get(this);
        if (stack && stack.length > 0) {
          (stack[stack.length - 1].ctx as any)[prop] = val;
        } else {
          desc.set!.call(this, val);
        }
      },
    });
  }

  // 5. Intercept drawing & transform methods
  const SINGLE_CALL_DRAWS = new Set(['drawImage', 'fillRect', 'strokeRect', 'fillText', 'strokeText', 'fill', 'stroke']);

  for (const method of FORWARDED_METHODS) {
    const original = proto[method] as Function;
    proto[method] = function (...args: unknown[]) {
      // Priority 1: Active multi-draw-call batch layer
      const stack = layerStacks.get(this);
      if (stack && stack.length > 0) {
        const activeLayerCtx = stack[stack.length - 1].ctx as any;
        return activeLayerCtx[method].apply(activeLayerCtx, args);
      }

      // Priority 2: Single-call ctx.filter = shader
      const singlePasses = activeSingleFilters.get(this);
      if (singlePasses && SINGLE_CALL_DRAWS.has(method)) {
        engine.apply(this, singlePasses, (layerCtx) => {
          copyContextState(this, layerCtx);
          (layerCtx as any)[method].apply(layerCtx, args);
        });
        return;
      }

      return original.apply(this, args);
    };
  }

  return engine;
}

declare global {
  interface CanvasRenderingContext2D {
    createCanvasShader<S extends UniformSchema>(config: ShaderConfig<S>): CanvasShader<S>;
    beginFilterLayer(filter: FilterInput): void;
    endFilterLayer(): void;
    filter: string | FilterInput;
  }
}
