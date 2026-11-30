# canvas2d-webgpu-filter

Drop-in WebGPU WGSL fragment shaders for HTML5 Canvas2D with automatic uniform alignment, ping-pong shader chaining, and multi-draw-call batching.

## Installation

Install directly from GitHub:

```bash
npm install github:YOUR_USERNAME/canvas2d-webgpu-filter
```

## Quick Start (Drop-In Polyfill)

```typescript
import { installCanvasShaderPolyfill } from 'canvas2d-webgpu-filter/polyfill';

await installCanvasShaderPolyfill();

const canvas = document.querySelector('canvas')!;
const ctx = canvas.getContext('2d')!;

const waveShader = ctx.createCanvasShader({
  wgsl: `
    struct Uniforms { time: f32 };
    @group(1) @binding(0) var<uniform> u: Uniforms;

    @fragment
    fn main(@location(0) uv: vec2f) -> @location(0) vec4f {
      let offset = sin(uv.y * 25.0 + u.time * 4.0) * 0.015;
      return textureSample(inputTex, inputSampler, uv + vec2f(offset, 0.0));
    }
  `,
  uniforms: { time: 'f32' },
});

function render(now: number) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  waveShader.setUniforms({ time: now / 1000 });

  // Batch multiple draw calls into a single GPU shader pass
  ctx.beginFilterLayer(waveShader);
  ctx.fillStyle = '#1e293b';
  ctx.fillRect(50, 50, 300, 150);
  ctx.fillStyle = '#38bdf8';
  ctx.font = 'bold 28px sans-serif';
  ctx.fillText('Batched WebGPU Layer', 70, 135);
  ctx.endFilterLayer();

  requestAnimationFrame(render);
}
requestAnimationFrame(render);
```
