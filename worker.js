importScripts('https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/ort.min.js');
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/';

// MDX-Net vocal separation core: 6144-point STFT (hop 1024), mixed-radix FFT, chunked inference.
const N_FFT = 6144, HOP = 1024, DIM_T = 256;
const PAD = N_FFT >> 1, CHUNK = DIM_T * HOP, VALID = CHUNK - 2 * PAD;
const HALF = N_FFT >> 1, BINS = HALF + 1, M = 2048;

const rev = new Uint16Array(M);
for (let i = 0; i < M; i++) { let r = 0, x = i; for (let b = 0; b < 11; b++) { r = (r << 1) | (x & 1); x >>= 1; } rev[i] = r; }
const cosT = new Float64Array(M >> 1), sinT = new Float64Array(M >> 1);
for (let i = 0; i < (M >> 1); i++) { cosT[i] = Math.cos(2 * Math.PI * i / M); sinT[i] = -Math.sin(2 * Math.PI * i / M); }
const W3r = Math.cos(2 * Math.PI / 3), W3i = -Math.sin(2 * Math.PI / 3);
const W3r2 = Math.cos(4 * Math.PI / 3), W3i2 = -Math.sin(4 * Math.PI / 3);
const cN = new Float64Array(M), sN = new Float64Array(M), cN2 = new Float64Array(M), sN2 = new Float64Array(M);
for (let n = 0; n < M; n++) { const a = 2 * Math.PI * n / N_FFT, b = 2 * a; cN[n] = Math.cos(a); sN[n] = -Math.sin(a); cN2[n] = Math.cos(b); sN2[n] = -Math.sin(b); }

const tRe = new Float64Array(M), tIm = new Float64Array(M);
const win = new Float64Array(N_FFT);
for (let n = 0; n < N_FFT; n++) win[n] = 0.5 - 0.5 * Math.cos(2 * Math.PI * n / N_FFT);
const wsum = new Float64Array((DIM_T - 1) * HOP + N_FFT);
for (let t = 0; t < DIM_T; t++) for (let n = 0; n < N_FFT; n++) wsum[t * HOP + n] += win[n] * win[n];

function fft2048(re, im) {
  for (let i = 0; i < M; i++) { const j = rev[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
  for (let len = 2; len <= M; len <<= 1) {
    const half = len >> 1, step = M / len;
    for (let i = 0; i < M; i += len) {
      for (let j = 0, k = 0; j < half; j++, k += step) {
        const c = cosT[k], s = sinT[k], a = i + j, b = a + half;
        const tr = re[b] * c - im[b] * s, ti = re[b] * s + im[b] * c;
        re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
      }
    }
  }
}

const oRe = new Float64Array(N_FFT), oIm = new Float64Array(N_FFT);
function fft6144(re, im, oRe, oIm) {
  for (let k1 = 0; k1 < 3; k1++) {
    for (let n = 0; n < M; n++) {
      const a0r = re[n], a0i = im[n], b0r = re[M + n], b0i = im[M + n], c0r = re[2 * M + n], c0i = im[2 * M + n];
      let p1r, p1i, p2r, p2i;
      if (k1 === 0) { p1r = b0r; p1i = b0i; p2r = c0r; p2i = c0i; }
      else if (k1 === 1) {
        p1r = b0r * W3r - b0i * W3i; p1i = b0r * W3i + b0i * W3r;
        p2r = c0r * W3r2 - c0i * W3i2; p2i = c0r * W3i2 + c0i * W3r2;
      } else {
        p1r = b0r * W3r2 - b0i * W3i2; p1i = b0r * W3i2 + b0i * W3r2;
        p2r = c0r * W3r - c0i * W3i; p2i = c0r * W3i + c0i * W3r;
      }
      let ar = a0r + p1r + p2r, ai = a0i + p1i + p2i;
      if (k1 === 1) { const t = ar * cN[n] - ai * sN[n]; ai = ar * sN[n] + ai * cN[n]; ar = t; }
      else if (k1 === 2) { const t = ar * cN2[n] - ai * sN2[n]; ai = ar * sN2[n] + ai * cN2[n]; ar = t; }
      tRe[n] = ar; tIm[n] = ai;
    }
    fft2048(tRe, tIm);
    for (let k2 = 0; k2 < M; k2++) { const k = k1 + 3 * k2; oRe[k] = tRe[k2]; oIm[k] = tIm[k2]; }
  }
}

const fRe = new Float64Array(N_FFT), fIm = new Float64Array(N_FFT);
const gRe = new Float64Array(N_FFT), gIm = new Float64Array(N_FFT);
function stftFrame(xL, xR, start, dimF, out, t) {
  for (let n = 0; n < N_FFT; n++) {
    const g = start + n, w = win[n], ok = g >= 0 && g < xL.length;
    fRe[n] = ok ? xL[g] * w : 0; fIm[n] = 0;
    gRe[n] = ok ? xR[g] * w : 0; gIm[n] = 0;
  }
  const sz = dimF * DIM_T;
  fft6144(fRe, fIm, oRe, oIm);
  for (let f = 0; f < dimF; f++) { const idx = f * DIM_T + t; out[idx] = oRe[f]; out[2 * sz + idx] = oIm[f]; }
  fft6144(gRe, gIm, oRe, oIm);
  for (let f = 0; f < dimF; f++) { const idx = f * DIM_T + t; out[sz + idx] = oRe[f]; out[3 * sz + idx] = oIm[f]; }
}

const iRe = new Float64Array(N_FFT), iIm = new Float64Array(N_FFT);
function istftChannel(spec, reBase, imBase, dimF, acc) {
  for (let t = 0; t < DIM_T; t++) {
    iRe.fill(0); iIm.fill(0);
    for (let f = 0; f < dimF; f++) { const idx = f * DIM_T + t; iRe[f] = spec[reBase + idx]; iIm[f] = spec[imBase + idx]; }
    // inverse: conj -> fft -> conj -> /N
    for (let f = 1; f < dimF; f++) { iRe[N_FFT - f] = iRe[f]; iIm[N_FFT - f] = -iIm[f]; }
    for (let n = 0; n < N_FFT; n++) iIm[n] = -iIm[n];
    fft6144(iRe, iIm, oRe, oIm);
    const base = t * HOP;
    for (let n = 0; n < N_FFT; n++) acc[base + n] += (oRe[n] / N_FFT) * win[n];
  }
}

async function separate(dimF, xL, xR, runModel, onProgress, gain) {
  const n = xL.length, sz = dimF * DIM_T;
  const outL = new Int16Array(n), outR = new Int16Array(n);
  const input = new Float32Array(4 * sz);
  const accL = new Float64Array((DIM_T - 1) * HOP + N_FFT);
  const accR = new Float64Array((DIM_T - 1) * HOP + N_FFT);
  const total = Math.ceil(n / VALID);
  for (let c = 0; c < total; c++) {
    const chunkStart = c * VALID, srcStart = chunkStart - PAD;
    input.fill(0);
    for (let t = 0; t < DIM_T; t++) stftFrame(xL, xR, srcStart + t * HOP, dimF, input, t);
    const spec = await runModel(input);
    accL.fill(0); accR.fill(0);
    istftChannel(spec, 0, 2 * sz, dimF, accL);
    istftChannel(spec, sz, 3 * sz, dimF, accR);
    const end = Math.min(chunkStart + VALID, n);
    for (let g = chunkStart; g < end; g++) {
      const i = g - chunkStart + PAD;
      const w = wsum[i] || 1;
      let u = (accL[i] / w) * gain, v = (accR[i] / w) * gain;
      u = u < -1 ? -1 : u > 1 ? 1 : u; v = v < -1 ? -1 : v > 1 ? 1 : v;
      outL[g] = u < 0 ? u * 0x8000 : u * 0x7fff;
      outR[g] = v < 0 ? v * 0x8000 : v * 0x7fff;
    }
    if (onProgress) onProgress(c + 1, total);
    await new Promise(r => setTimeout(r, 0));
  }
  return { outL, outR };
}

let session = null, curDimF = 0;

async function loadModel(url, onP) {
  let cache = null;
  try { cache = await caches.open('models-v1'); } catch (e) {}
  if (cache) { const hit = await cache.match(url); if (hit) { onP(1); return new Uint8Array(await hit.arrayBuffer()); } }
  const res = await fetch(url, { mode: 'cors' });
  if (!res.ok) throw new Error('تحميل الموديل فشل (' + res.status + ')');
  const total = Number(res.headers.get('content-length')) || 0;
  let buf;
  if (res.body && res.body.getReader) {
    const reader = res.body.getReader(); const parts = []; let got = 0;
    for (;;) { const r = await reader.read(); if (r.done) break; parts.push(r.value); got += r.value.length; if (total) onP(got / total); }
    buf = new Uint8Array(got); let o = 0; for (const p of parts) { buf.set(p, o); o += p.length; }
  } else { buf = new Uint8Array(await res.arrayBuffer()); onP(1); }
  if (cache) cache.put(url, new Response(buf.slice().buffer, { headers: { 'content-type': 'application/octet-stream' } })).catch(() => {});
  return buf;
}

self.onmessage = async (ev) => {
  const d = ev.data;
  if (d.type !== 'run') return;
  try {
    if (!session || curDimF !== d.dimF) {
      self.postMessage({ type: 'stage', stage: 'model' });
      const bytes = await loadModel(d.modelUrl, (p) => self.postMessage({ type: 'model', p: p }));
      self.postMessage({ type: 'stage', stage: 'init' });
      session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
      curDimF = d.dimF;
    }
    const inName = session.inputNames[0], outName = session.outputNames[0];
    const dimF = d.dimF;
    const runModel = async (input) => {
      const t = new ort.Tensor('float32', input, [1, 4, dimF, DIM_T]);
      const res = await session.run({ [inName]: t });
      let o = res[outName];
      if ((!o.data || o.data.length === 0) && o.getData) o = await o.getData();
      return o.data;
    };
    const { outL, outR } = await separate(dimF, d.left, d.right, runModel, (i, total) => self.postMessage({ type: 'progress', i: i, total: total }), d.gain);
    self.postMessage({ type: 'done', left: outL, right: outR }, [outL.buffer, outR.buffer]);
  } catch (e) {
    self.postMessage({ type: 'error', message: (e && e.message) ? e.message : String(e) });
  }
};
