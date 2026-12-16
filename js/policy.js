// The demo policy: one ONNX graph (tools/webdemo/export_policy.py) = student + K conditional-LoRA transition
// adapters + their exit heads, obs normaliser baked in. gate 0 -> the frozen student exactly, gate 1 -> the adapter
// selected per edge (policy.json edge_index).
// `ort` is the onnxruntime-web module (passed in so the same file runs in the browser, a worker and Node).

export class Policy {
  // meta: assets/policy.json (num_adapters, edge_index {'src:tgt': k})
  static async create(ort, modelBytes, spec, meta) {
    const p = new Policy();
    p.ort = ort; p.meta = meta;
    p.sel = new Float32Array(meta.num_adapters);
    p.session = await ort.InferenceSession.create(modelBytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
    const lo = Float32Array.from(spec.action_low), hi = Float32Array.from(spec.action_high);
    p.lo = lo; p.hi = hi;
    p.aMean = lo.map((l, i) => Math.fround(0.5 * Math.fround(hi[i] + l)));
    p.aStd = lo.map((l, i) => Math.fround(0.5 * Math.fround(hi[i] - l)));
    p.gate = new Float32Array(1);
    return p;
  }

  adapterFor(src, tgt) { return this.meta.edge_index[`${src}:${tgt}`] ?? 0; }
  hasEdge(src, tgt) { return `${src}:${tgt}` in this.meta.edge_index; }

  // obs Float32Array(185), ctx Float32Array(80), gate bool, adapter index -> { mean Float32Array(28), exitLogit }
  async run(obs, ctx, gate, adapter = 0) {
    const T = this.ort.Tensor;
    this.gate[0] = gate ? 1 : 0;
    this.sel.fill(0); this.sel[adapter] = 1;
    const out = await this.session.run({ obs: new T('float32', obs, [1, 185]), ctx: new T('float32', ctx, [1, 80]),
      gate: new T('float32', this.gate, [1, 1]), adapter: new T('float32', this.sel, [1, this.sel.length]) });
    return { mean: out.action_mean.data, exitLogit: out.gate_logits.data[1], readyLogit: out.gate_logits.data[0] };
  }

  // char_env._apply_action: PD targets = clip(mean * a_std + a_mean, low, high), float32 as the env
  pdTargets(mean) {
    const a = new Float32Array(mean.length);
    for (let i = 0; i < mean.length; i++) {
      const v = Math.fround(Math.fround(mean[i] * this.aStd[i]) + this.aMean[i]);
      a[i] = Math.min(Math.max(v, this.lo[i]), this.hi[i]);
    }
    return a;
  }
}
