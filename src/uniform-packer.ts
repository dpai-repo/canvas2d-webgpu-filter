export type UniformType = 'f32' | 'i32' | 'u32' | 'vec2f' | 'vec3f' | 'vec4f';
export type UniformSchema = Record<string, UniformType>;
export type UniformValues = Record<string, number | readonly number[]>;

const TYPE_INFO: Record<UniformType, { size: number; align: number }> = {
  f32:   { size: 4,  align: 4 },
  i32:   { size: 4,  align: 4 },
  u32:   { size: 4,  align: 4 },
  vec2f: { size: 8,  align: 8 },
  vec3f: { size: 12, align: 16 },
  vec4f: { size: 16, align: 16 },
};

export class UniformPacker {
  readonly byteLength: number;
  private readonly layout: Array<{ key: string; type: UniformType; offset: number }> = [];
  private readonly buffer: ArrayBuffer;
  private readonly f32View: Float32Array;
  private readonly i32View: Int32Array;
  private readonly u32View: Uint32Array;

  constructor(schema: UniformSchema) {
    let offset = 0;
    for (const [key, type] of Object.entries(schema)) {
      const info = TYPE_INFO[type];
      offset = Math.ceil(offset / info.align) * info.align;
      this.layout.push({ key, type, offset });
      offset += info.size;
    }
    this.byteLength = Math.max(16, Math.ceil(offset / 16) * 16);
    this.buffer = new ArrayBuffer(this.byteLength);
    this.f32View = new Float32Array(this.buffer);
    this.i32View = new Int32Array(this.buffer);
    this.u32View = new Uint32Array(this.buffer);
  }

  pack(values: UniformValues): ArrayBuffer {
    for (const { key, type, offset } of this.layout) {
      const val = values[key];
      if (val === undefined) continue;
      const idx = offset >> 2;

      if (typeof val === 'number') {
        if (type === 'i32') this.i32View[idx] = val;
        else if (type === 'u32') this.u32View[idx] = val;
        else this.f32View[idx] = val;
      } else {
        for (let i = 0; i < val.length; i++) {
          this.f32View[idx + i] = val[i];
        }
      }
    }
    return this.buffer;
  }
}
