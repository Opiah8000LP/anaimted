// Remix Machine: everything runs on this device. No server, API key or account.
const $ = id => document.getElementById(id);
const RATE = 22050, HOP = 512, GRAIN = HOP*2, MAXSEC = 60;
let target = null, source = null, worker = null, current = null, anim = 0;

// ---------- picture trainer (background thread): swaps pixels ----------
function trainer(){
  // Each slot in the target holds exactly one piece of the material.
  // Training = swapping two pieces whenever that makes the result closer.
  let T, S, d, n, perm, cost, total, tried, stale, began, limit, running = false;
  function dist(i, j){ let s = 0; for (let k = 0; k < d; k++){ const v = T[i*d+k] - S[j*d+k]; s += v*v; } return s; }
  onmessage = e => {
    const m = e.data;
    if (m.type === 'stop'){ if (running) finish('Stopped'); return; }
    ({T, S, d, perm} = m); n = perm.length;
    cost = new Float64Array(n); total = 0;
    for (let i = 0; i < n; i++){ cost[i] = dist(i, perm[i]); total += cost[i]; }
    tried = 0; stale = 0; began = Date.now(); limit = m.minutes * 60000; running = true;
    send(''); setTimeout(step, 30);
  };
  function step(){
    if (!running) return;
    const t0 = Date.now();
    while (Date.now() - t0 < 120){
      for (let c = 0; c < 2000; c++){
        const i = Math.random()*n | 0, j = Math.random()*n | 0;
        const a = dist(i, perm[j]), b = dist(j, perm[i]);
        const gain = cost[i] + cost[j] - a - b;
        if (gain > 1e-7){
          const p = perm[i]; perm[i] = perm[j]; perm[j] = p;
          cost[i] = a; cost[j] = b; total -= gain; stale = 0;
        } else stale++;
      }
      tried += 2000;
      if (stale > Math.max(n*60, 3000000)) return finish('Fully trained (no better swaps being found)');
      if (limit && Date.now() - began >= limit) return finish('Time is up');
    }
    send(''); setTimeout(step, 0);
  }
  function send(done){
    postMessage({perm: perm.slice(), tried, error: Math.sqrt(total/n), seconds: (Date.now()-began)/1000, done});
  }
  function finish(why){ running = false; send(why); }
}

// ---------- loading ----------
async function load(file){
  if (file.type.startsWith('image/')) return {kind:'image', img: await createImageBitmap(file)};
  const ctx = new OfflineAudioContext(1, 1, RATE);
  const buf = await ctx.decodeAudioData(await file.arrayBuffer());
  const len = Math.min(buf.length, RATE*MAXSEC), data = new Float32Array(len);
  for (let c = 0; c < buf.numberOfChannels; c++){
    const ch = buf.getChannelData(c);
    for (let i = 0; i < len; i++) data[i] += ch[i] / buf.numberOfChannels;
  }
  return {kind:'sound', data};
}
function drawSquare(ctx, img, size){
  const side = Math.min(img.width, img.height);
  ctx.fillStyle = '#000'; ctx.fillRect(0, 0, size, size);
  ctx.drawImage(img, (img.width-side)/2, (img.height-side)/2, side, side, 0, 0, size, size);
}

// ---------- FFT ----------
function fft(re, im){
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++){
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j){ [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1){
    const ang = -2*Math.PI/len;
    for (let k = 0; k < len/2; k++){
      const wr = Math.cos(ang*k), wi = Math.sin(ang*k);
      for (let i = k; i < n; i += len){
        const j = i + len/2;
        const r = re[j]*wr - im[j]*wi, q = re[j]*wi + im[j]*wr;
        re[j] = re[i]-r; im[j] = im[i]-q; re[i] += r; im[i] += q;
      }
    }
  }
}
const hann = Float32Array.from({length: GRAIN}, (_, i) => 0.5 - 0.5*Math.cos(2*Math.PI*i/GRAIN));
function spectrum(data, start){
  const re = new Float64Array(GRAIN), im = new Float64Array(GRAIN);
  for (let i = 0; i < GRAIN; i++) re[i] = (data[start+i] || 0) * hann[i];
  fft(re, im);
  return Float32Array.from({length: GRAIN/2}, (_, k) => Math.hypot(re[k], im[k]));
}
// frequency bin for position 0..1 on a log scale
const binAt = x => Math.min(GRAIN/2 - 1, Math.floor(2 * Math.pow(GRAIN/4, x)));

// ---------- converting between pictures and sounds ----------
function soundToPicture(data, size){
  const c = document.createElement('canvas'); c.width = c.height = size;
  const ctx = c.getContext('2d'), out = ctx.createImageData(size, size);
  for (let x = 0; x < size; x++){
    const mag = spectrum(data, Math.floor(x/size * Math.max(0, data.length - GRAIN)));
    for (let y = 0; y < size; y++){
      const v = Math.min(1, Math.log1p(mag[binAt(1 - y/size)]) / 5), p = (y*size + x)*4;
      out.data[p]   = 255 * Math.min(1, v*2);
      out.data[p+1] = 255 * Math.max(0, v*2 - 0.7);
      out.data[p+2] = 255 * (v < 0.5 ? v*1.6 : 1.6 - v*1.6 + Math.max(0, v-0.8)*4);
      out.data[p+3] = 255;
    }
  }
  return out;
}
function pictureToSound(img, length){
  const W = 256, H = 64, c = document.createElement('canvas'); c.width = W; c.height = H;
  const ctx = c.getContext('2d'); ctx.drawImage(img, 0, 0, W, H);
  const px = ctx.getImageData(0, 0, W, H).data, data = new Float32Array(length);
  for (let y = 0; y < H; y++){
    const freq = 80 * Math.pow(100, 1 - y/(H-1)), step = 2*Math.PI*freq/RATE, phase = Math.random()*6.28;
    for (let i = 0; i < length; i++){
      const p = (y*W + Math.floor(i/length*W))*4;
      const v = (px[p]*0.3 + px[p+1]*0.59 + px[p+2]*0.11)/255;
      data[i] += v*v*v * Math.sin(phase + step*i);
    }
  }
  let peak = 1e-6; for (const v of data) peak = Math.max(peak, Math.abs(v));
  for (let i = 0; i < length; i++) data[i] *= 0.9/peak;
  return data;
}

function pixelFeatures(px){
  const n = px.length/4, f = new Float32Array(n*3);
  for (let i = 0; i < n; i++){
    const r = px[i*4]/255, g = px[i*4+1]/255, b = px[i*4+2]/255;
    const y = 0.299*r + 0.587*g + 0.114*b;
    f[i*3] = y*1.6; f[i*3+1] = (b-y)*0.6; f[i*3+2] = (r-y)*0.8;
  }
  return f;
}
// match brightest-to-brightest / loudest-to-loudest as a starting point
function headStart(T, S, d, channel){
  const n = T.length/d;
  const order = f => Array.from({length:n}, (_, i) => i).sort((a, b) => f[a*d+channel] - f[b*d+channel]);
  const t = order(T), s = order(S), perm = new Int32Array(n);
  for (let i = 0; i < n; i++) perm[t[i]] = s[i];
  return perm;
}

function toWav(y){
  const v = new DataView(new ArrayBuffer(44 + y.length*2));
  const text = (o, s) => [...s].forEach((c, i) => v.setUint8(o+i, c.charCodeAt(0)));
  text(0,'RIFF'); v.setUint32(4, 36 + y.length*2, true); text(8,'WAVEfmt ');
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, RATE, true); v.setUint32(28, RATE*2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  text(36,'data'); v.setUint32(40, y.length*2, true);
  for (let i = 0; i < y.length; i++) v.setInt16(44+i*2, Math.max(-1, Math.min(1, y[i]))*32767, true);
  return new Blob([v.buffer], {type:'audio/wav'});
}

// ---------- sound: place copies of the clip to rebuild the target ----------
const STEP = 256, BANDS = 48, MAXLEN = 96;

// loudness in each frequency band, one row every STEP samples
function bands(data, frames){
  const out = new Float32Array(frames*BANDS);
  for (let t = 0; t < frames; t++){
    const mag = spectrum(data, t*STEP - GRAIN/2);
    for (let b = 0; b < BANDS; b++){
      const lo = binAt(b/BANDS), hi = Math.max(lo+1, binAt((b+1)/BANDS));
      let s = 0; for (let k = lo; k < hi; k++) s += mag[k]*mag[k];
      out[t*BANDS+b] = Math.pow(s/(hi-lo), 0.3);
    }
  }
  return out;
}
function trimSilence(data){
  let peak = 0; for (const v of data) peak = Math.max(peak, Math.abs(v));
  if (peak < 1e-4) throw new Error('the material sound is silent');
  let a = 0, b = data.length;
  while (Math.abs(data[a]) < peak*0.03) a++;
  while (Math.abs(data[b-1]) < peak*0.03) b--;
  return data.slice(a, b).map(v => v*0.9/peak);
}
function repitch(clip, semitones){
  const rate = Math.pow(2, semitones/12), out = new Float32Array(Math.max(1, Math.floor(clip.length/rate)));
  for (let i = 0; i < out.length; i++){
    const x = i*rate, k = Math.floor(x), f = x - k;
    out[i] = clip[k]*(1-f) + (clip[k+1] || 0)*f;
  }
  return out;
}
// Make a clip longer or shorter without changing its pitch: overlap small windows,
// nudging each one so that it lines up with the one before.
function stretch(clip, factor){
  if (factor === 1) return clip;
  const win = Math.min(512, clip.length) & ~1, hop = win/2;
  if (hop < 8) return clip;
  const length = Math.max(win, Math.round(clip.length*factor)), last = clip.length - win;
  const out = new Float32Array(length), weight = new Float32Array(length);
  let prev = 0;
  for (let o = 0; o < length; o += hop){
    const ideal = Math.min(last, Math.round(o/factor));
    let at = ideal, top = -Infinity;
    if (o > 0) for (let c = Math.max(0, ideal - hop/2); c <= Math.min(last, ideal + hop/2); c += 2){
      let dot = 0, size = 1e-9;
      for (let i = 0; i < hop; i += 2){ const v = clip[c+i]; dot += v*(clip[prev+hop+i] || 0); size += v*v; }
      if (dot/Math.sqrt(size) > top){ top = dot/Math.sqrt(size); at = c; }
    }
    for (let i = 0; i < win && o+i < length; i++){
      const w = 0.5 - 0.5*Math.cos(2*Math.PI*(i+0.5)/win);
      out[o+i] += clip[at+i]*w; weight[o+i] += w;
    }
    prev = at;
  }
  // keep the original attack and fade the very end, so there are no extra pops
  for (let i = 0; i < length; i++) out[i] /= Math.max(weight[i], 0.5);
  for (let i = 0; i < 64 && i < length; i++) out[length-1-i] *= i/64;
  return out;
}
// A short effect is used whole. Longer material is cut into its loudest short pieces.
function makeAtoms(material, followPitch, allowStretch){
  const clip = trimSilence(material);
  let pieces = [clip], pitches = [0];
  if (clip.length > RATE*1.5){
    const size = Math.floor(RATE*0.25), all = [];
    for (let at = 0; at + size <= clip.length; at += size){
      const p = clip.slice(at, at+size);
      for (let i = 0; i < 200; i++){ p[i] *= i/200; p[size-1-i] *= i/200; }
      all.push({p, loud: p.reduce((s, v) => s + v*v, 0)});
    }
    pieces = all.sort((a, b) => b.loud - a.loud).slice(0, 12).map(o => o.p);
    if (followPitch) pitches = [-12,-9,-6,-3,0,3,6,9,12];
  } else if (followPitch){
    pitches = Array.from({length:61}, (_, i) => i - 24);   // 2 octaves down to 3 up
  }
  const long = clip.length > RATE*1.5;
  const factors = !allowStretch ? [1] : long ? [1, 2] : [1, 0.5, 2, 4];
  const atoms = [];
  for (const piece of pieces) for (const semitones of pitches){
    const pitched = repitch(piece, semitones);
    for (const factor of factors){
      // stretched versions of a single effect only need every other pitch
      if (factor !== 1 && !long && semitones % 2) continue;
      const audio = stretch(pitched, factor);
      const len = Math.min(MAXLEN, Math.ceil(audio.length/STEP) + 2);
      atoms.push({audio, len, factor, spec: bands(audio, len)});
    }
  }
  return atoms;
}

// Repeatedly add the single clip (time, pitch, volume) that explains the most of what is still missing.
function placer(){
  const B = 48;
  let used, R, F, atoms, norms, best, pick, hits, start, left, began, limit, max, maxLen, running = false;
  function scoreAt(t){
    best[t] = 0;
    if (used[t] >= 3) return;
    for (let a = 0; a < atoms.length; a++){
      const A = atoms[a].spec, n = Math.min(atoms[a].len, F - t) * B, o = t*B;
      let dot = 0;
      for (let k = 0; k < n; k++) dot += R[o+k]*A[k];
      if (dot > 0){ const s = dot*dot/norms[a]; if (s > best[t]){ best[t] = s; pick[t] = a; } }
    }
  }
  onmessage = e => {
    const m = e.data;
    if (m.type === 'stop'){ if (running) finish('Stopped'); return; }
    ({R, atoms, max} = m); F = R.length/B; hits = [];
    norms = atoms.map(a => a.spec.reduce((s, v) => s + v*v, 0) + 1e-9);
    maxLen = Math.max(...atoms.map(a => a.len));
    start = left = R.reduce((s, v) => s + v*v, 0) + 1e-9;
    used = new Uint8Array(F); best = new Float64Array(F); pick = new Int32Array(F);
    began = Date.now(); limit = m.minutes*60000; running = true;
    for (let t = 0; t < F; t++) scoreAt(t);
    setTimeout(step, 0);
  };
  function step(){
    if (!running) return;
    const t0 = Date.now();
    while (Date.now() - t0 < 200){
      let t = 0; for (let i = 1; i < F; i++) if (best[i] > best[t]) t = i;
      if (best[t] < start*5e-5 || hits.length >= max) return finish('Fully trained');
      if (limit && Date.now() - began >= limit) return finish('Time is up');
      const a = pick[t], A = atoms[a].spec, n = Math.min(atoms[a].len, F - t) * B, o = t*B;
      let dot = 0; for (let k = 0; k < n; k++) dot += R[o+k]*A[k];
      const gain = dot/norms[a];
      for (let k = 0; k < n; k++){
        const before = R[o+k]; R[o+k] -= gain*A[k];
        left += R[o+k]*R[o+k] - before*before;
      }
      hits.push([t, a, gain]);
      for (let u = Math.max(0, t-3); u <= Math.min(F-1, t+3); u++) used[u]++;
      const end = Math.min(F, Math.max(t + 4, t + atoms[a].len));
      for (let u = Math.max(0, t - maxLen + 1); u < end; u++) scoreAt(u);
    }
    send(''); setTimeout(step, 0);
  }
  function send(done){
    postMessage({hits, done, seconds: (Date.now()-began)/1000, score: Math.max(0, 100*(1 - left/start))});
  }
  function finish(why){ running = false; send(why); }
}

function mix(job, hits){
  const y = new Float32Array(job.length);
  for (const [t, a, gain] of hits){
    const clip = job.atoms[a].audio, volume = Math.min(20, Math.pow(gain, 1/0.6)), at = t*STEP;
    for (let i = 0; i < clip.length && at + i < y.length; i++) y[at+i] += clip[i]*volume;
  }
  let peak = 1e-9; for (const v of y) peak = Math.max(peak, Math.abs(v));
  const scale = Math.min(job.peak, 0.95)/peak;
  return y.map(v => v*scale);
}

// ---------- page ----------
for (const [input, box, which] of [['fileT','prevT','T'], ['fileS','prevS','S']]){
  $(input).onchange = async e => {
    const file = e.target.files[0]; if (!file) return;
    if (current) finish('Stopped');
    let item = null;
    try { item = await load(file); } catch {}
    if (which === 'T') target = item; else source = item;
    const holder = $(box); holder.replaceChildren();
    if (!item) holder.textContent = 'Could not read that file. Try a PNG, JPG, MP3 or WAV.';
    else if (item.kind === 'image'){
      const c = document.createElement('canvas'); c.width = c.height = 256;
      drawSquare(c.getContext('2d'), item.img, 256); holder.append(c);
    } else {
      const a = document.createElement('audio'); a.controls = true; a.src = URL.createObjectURL(file); holder.append(a);
    }
    $('start').disabled = !(target && source);
    $('status').textContent = target && source ? 'Ready. Press Start.' : 'Now choose the other file.';
  };
}

function prepare(){
  if (target.kind === 'image'){
    const size = +$('size').value, c = document.createElement('canvas'); c.width = c.height = size;
    const ctx = c.getContext('2d', {willReadFrequently:true});
    drawSquare(ctx, target.img, size);
    const t = ctx.getImageData(0, 0, size, size);
    let s;
    if (source.kind === 'image'){ drawSquare(ctx, source.img, size); s = ctx.getImageData(0, 0, size, size); }
    else s = soundToPicture(source.data, size);
    return {kind:'image', size, pixels:s.data, T:pixelFeatures(t.data), S:pixelFeatures(s.data)};
  }
  const material = source.kind === 'sound' ? source.data : pictureToSound(source.img, RATE);
  const length = target.data.length;
  let peak = 0; for (const v of target.data) peak = Math.max(peak, Math.abs(v));
  if (peak < 1e-4) throw new Error('the target sound is silent');
  return {kind:'sound', length, peak, atoms:makeAtoms(material, $('pitch').checked, $('stretch').checked),
          R:bands(target.data, Math.ceil(length/STEP))};
}

function picture(){
  const {size, pixels, perm} = current || last, out = new ImageData(size, size);
  const a = new Uint32Array(out.data.buffer), b = new Uint32Array(pixels.buffer);
  for (let i = 0; i < perm.length; i++) a[i] = b[perm[i]];
  $('out').getContext('2d').putImageData(out, 0, 0);
}
function wave(y){
  const ctx = $('out').getContext('2d'), w = 512, h = 128;
  ctx.clearRect(0, 0, w, h); ctx.fillStyle = '#7983f5';
  for (let x = 0; x < w; x++){
    let peak = 0;
    for (let i = Math.floor(x/w*y.length); i < (x+1)/w*y.length; i++) peak = Math.max(peak, Math.abs(y[i]));
    ctx.fillRect(x, h/2 - peak*h/2, 1, Math.max(1, peak*h));
  }
}

let last = null;
function finish(why){
  if (!current) return;
  const job = current;
  worker.terminate(); worker = null;
  if (job.kind === 'sound'){
    const y = mix(job, job.hits || []);
    wave(y); job.wav = toWav(y);
    URL.revokeObjectURL($('outA').src);
    $('outA').src = URL.createObjectURL(job.wav); $('outA').hidden = false;
  } else picture();
  last = job; current = null;
  $('status').textContent = `${why} · ${job.stats || ''}`;
  $('start').disabled = false; $('stop').disabled = true; $('save').disabled = false;
  $('replay').disabled = job.kind === 'sound';
}

$('start').onclick = () => {
  cancelAnimationFrame(anim);
  $('start').disabled = true; $('save').disabled = true; $('replay').disabled = true;
  $('outA').pause(); $('outA').hidden = true;
  $('status').textContent = 'Preparing…';
  setTimeout(() => {
    let job;
    try { job = prepare(); }
    catch (err){ $('status').textContent = 'Could not prepare those files: ' + err.message; $('start').disabled = false; return; }
    const isSound = job.kind === 'sound';
    $('out').width = isSound ? 512 : job.size; $('out').height = isSound ? 128 : job.size;
    current = job;
    const code = isSound ? placer : trainer;
    worker = new Worker(URL.createObjectURL(new Blob([`(${code})()`], {type:'text/javascript'})));
    worker.onmessage = e => {
      const m = e.data;
      if (isSound){
        job.hits = m.hits;
        job.stats = `${m.hits.length} clips placed (${m.hits.filter(h => job.atoms[h[1]].factor !== 1).length} stretched) · ${m.seconds.toFixed(0)}s · match ${m.score.toFixed(1)}%`;
        wave(mix(job, m.hits));
      } else {
        job.perm = m.perm;
        job.stats = `${(m.tried/1e6).toFixed(1)}M swaps · ${m.seconds.toFixed(0)}s · match score ${Math.max(0, 100*(1 - m.error/1.6)).toFixed(1)}`;
        picture();
      }
      if (m.done) return finish(m.done);
      $('status').textContent = `Training… ${job.stats}`;
    };
    $('stop').disabled = false;
    const minutes = Math.max(0, +$('mins').value || 0);
    if (isSound){
      worker.postMessage({type:'run', R:job.R, atoms:job.atoms.map(a => ({len:a.len, spec:a.spec})),
                          max:Math.ceil(job.length/RATE*40), minutes});
    } else {
      const n = job.T.length/3;
      job.perm = $('head').checked ? headStart(job.T, job.S, 3, 0) : Int32Array.from({length:n}, (_, i) => i);
      worker.postMessage({type:'run', T:job.T, S:job.S, d:3, perm:job.perm, minutes});
    }
  }, 30);
};
$('stop').onclick = () => worker && worker.postMessage({type:'stop'});

$('replay').onclick = () => {
  cancelAnimationFrame(anim);
  const {size, pixels, perm} = last, ctx = $('out').getContext('2d');
  const src = new Uint32Array(pixels.buffer), t0 = performance.now();
  const frame = now => {
    let t = Math.min(1, Math.max(0, (now - t0)/4000)); t = t*t*(3 - 2*t);
    const out = new ImageData(size, size), a = new Uint32Array(out.data.buffer);
    a.fill(0xff000000);
    for (let i = 0; i < perm.length; i++){
      const p = perm[i];
      const x = Math.round(p%size + (i%size - p%size)*t);
      const y = Math.round((p/size|0) + ((i/size|0) - (p/size|0))*t);
      a[y*size + x] = src[p];
    }
    ctx.putImageData(out, 0, 0);
    if (t < 1) anim = requestAnimationFrame(frame);
  };
  anim = requestAnimationFrame(frame);
};

$('save').onclick = () => {
  const go = blob => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob); a.download = last.kind === 'sound' ? 'remix.wav' : 'remix.png'; a.click();
  };
  if (last.kind === 'sound') go(last.wav);
  else { cancelAnimationFrame(anim); const {size, pixels, perm} = last;
    const out = new ImageData(size, size), a = new Uint32Array(out.data.buffer), b = new Uint32Array(pixels.buffer);
    for (let i = 0; i < perm.length; i++) a[i] = b[perm[i]];
    $('out').getContext('2d').putImageData(out, 0, 0); $('out').toBlob(go); }
};
