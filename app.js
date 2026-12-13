// Remix Machine: everything runs on this device. No server, API key or account.
const $ = id => document.getElementById(id);
const RATE = 22050, HOP = 512, GRAIN = HOP*2, MAXSEC = 60;
const files = {target:null, source:null};
let worker = null, current = null;

// ---------- the trainer (runs in a background thread) ----------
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

// ---------- turning things into comparable pieces ----------
function pixelFeatures(px){
  const n = px.length/4, f = new Float32Array(n*3);
  for (let i = 0; i < n; i++){
    const r = px[i*4]/255, g = px[i*4+1]/255, b = px[i*4+2]/255;
    const y = 0.299*r + 0.587*g + 0.114*b;
    f[i*3] = y*1.6; f[i*3+1] = (b-y)*0.6; f[i*3+2] = (r-y)*0.8;
  }
  return f;
}
const BANDS = 16;
function grainFeatures(data, count){
  const d = BANDS + 1, f = new Float32Array(count*d);
  for (let g = 0; g < count; g++){
    const mag = spectrum(data, g*HOP - HOP);
    let energy = 0;
    for (let b = 0; b < BANDS; b++){
      const lo = binAt(b/BANDS), hi = Math.max(lo+1, binAt((b+1)/BANDS));
      let s = 0; for (let k = lo; k < hi; k++) s += mag[k]*mag[k];
      energy += s;
      f[g*d+b] = Math.log1p(s/(hi-lo)) * 0.12;
    }
    f[g*d+BANDS] = Math.log1p(energy) * 0.5;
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

// ---------- training ----------
function prepare(target, source, pickedSize){
  if (target.kind === 'image'){
    const size = pickedSize, c = document.createElement('canvas'); c.width = c.height = size;
    const ctx = c.getContext('2d', {willReadFrequently:true});
    drawSquare(ctx, target.img, size);
    const t = ctx.getImageData(0, 0, size, size);
    let s;
    if (source.kind === 'image'){ drawSquare(ctx, source.img, size); s = ctx.getImageData(0, 0, size, size); }
    else s = soundToPicture(source.data, size);
    return {kind:'image', size, pixels:s.data, T:pixelFeatures(t.data), S:pixelFeatures(s.data), d:3, channel:0};
  }
  const count = Math.ceil(target.data.length / HOP) + 1;
  let material = source.kind === 'sound' ? source.data : pictureToSound(source.img, target.data.length);
  if (!material.length) throw new Error('empty sound');
  const looped = new Float32Array(count*HOP);
  for (let i = 0; i < looped.length; i++) looped[i] = material[i % material.length];
  return {kind:'sound', count, length:target.data.length, material:looped,
          T:grainFeatures(target.data, count), S:grainFeatures(looped, count), d:BANDS+1, channel:BANDS};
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


// ---------- chat ----------
function el(tag, cls, text){
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
function post(who, text){
  const bot = who === 'bot';
  const msg = el('article', 'msg'), body = el('div', 'body'), name = el('div', 'name', bot ? 'RemixBot' : 'You');
  if (bot) name.append(el('span', 'tag', 'LOCAL'));
  name.append(el('time', '', new Date().toLocaleTimeString([], {hour:'2-digit', minute:'2-digit'})));
  body.append(name, el('div', 'text', text));
  msg.append(el('div', 'avatar ' + who, bot ? 'R' : 'Y'), body);
  $('feed').append(msg);
  scrollDown();
  return body;
}
const scrollDown = () => $('feed').scrollTop = $('feed').scrollHeight;

async function addFile(slot, file){
  let item;
  try { item = await load(file); }
  catch { post('bot', `I couldn't read ${file.name}. Try a PNG, JPG, MP3 or WAV.`); return; }
  files[slot] = item;
  const body = post('you', `${slot === 'target' ? 'Target' : 'Material'}: ${file.name}`);
  const view = el(item.kind === 'image' ? 'canvas' : 'audio', 'attach');
  if (item.kind === 'image'){ view.width = view.height = 192; drawSquare(view.getContext('2d'), item.img, 192); }
  else { view.controls = true; view.src = URL.createObjectURL(file); }
  body.append(view);
  $(slot).classList.add('done');
  if (files.target && files.source) post('bot', 'Got both. Press Start or type /start.');
  else post('bot', slot === 'target' ? 'Now add the material to build it from.' : 'Now add the target to aim for.');
}

// ---------- results ----------
function picture(run){
  const {size, pixels} = run.job, out = new ImageData(size, size);
  const a = new Uint32Array(out.data.buffer), b = new Uint32Array(pixels.buffer);
  for (let i = 0; i < run.perm.length; i++) a[i] = b[run.perm[i]];
  run.canvas.getContext('2d').putImageData(out, 0, 0);
}
function sound(run){
  const {material, length} = run.job, y = new Float32Array(length);
  for (let g = 0; g < run.perm.length; g++){
    const from = run.perm[g]*HOP - HOP, to = g*HOP - HOP;
    for (let i = 0; i < GRAIN; i++){
      const k = to + i;
      if (k >= 0 && k < length) y[k] += (material[from+i] || 0) * hann[i];
    }
  }
  run.wav = toWav(y);
  run.audio.src = URL.createObjectURL(run.wav);
  const ctx = run.canvas.getContext('2d'), w = 512, h = 128;
  ctx.clearRect(0, 0, w, h); ctx.fillStyle = '#2fbf9b';
  for (let x = 0; x < w; x++){
    let peak = 0;
    for (let i = Math.floor(x/w*length); i < (x+1)/w*length; i++) peak = Math.max(peak, Math.abs(y[i]));
    ctx.fillRect(x, h/2 - peak*h/2, 1, Math.max(1, peak*h));
  }
}
function replay(run){
  cancelAnimationFrame(run.anim);
  const {size, pixels} = run.job, perm = run.perm, ctx = run.canvas.getContext('2d');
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
    if (t < 1) run.anim = requestAnimationFrame(frame);
  };
  run.anim = requestAnimationFrame(frame);
}
function save(run){
  const isSound = run.job.kind === 'sound';
  const go = blob => {
    const a = el('a');
    a.href = URL.createObjectURL(blob); a.download = isSound ? 'remix.wav' : 'remix.png'; a.click();
  };
  if (isSound) go(run.wav);
  else { cancelAnimationFrame(run.anim); picture(run); run.canvas.toBlob(go); }
}

// ---------- training ----------
function finish(why){
  if (!current) return;
  const run = current; current = null;
  worker.terminate(); worker = null;
  if (run.job.kind === 'sound') sound(run); else picture(run);
  run.status.textContent = `${why} · ${run.stats}`;
  run.save.disabled = false;
  if (run.replay) run.replay.disabled = false;
  $('stop').disabled = true;
}
function start(){
  if (!files.target || !files.source){ post('bot', 'I need a target and some material first.'); return; }
  if (current) finish('Stopped');
  let job;
  try { job = prepare(files.target, files.source, +$('size').value); }
  catch (err){ post('bot', 'Could not prepare those files: ' + err.message); return; }
  const isSound = job.kind === 'sound';
  const body = post('bot', 'Training…'), card = el('div', 'card'), row = el('div', 'row');
  const run = current = {job, status: body.querySelector('.text'), canvas: el('canvas'), stats: ''};
  run.canvas.width = isSound ? 512 : job.size;
  run.canvas.height = isSound ? 128 : job.size;
  card.append(run.canvas);
  if (isSound){ run.audio = el('audio'); run.audio.controls = true; card.append(run.audio); }
  else { run.replay = el('button', '', 'Replay'); run.replay.onclick = () => replay(run); row.append(run.replay); }
  run.save = el('button', '', 'Download'); run.save.onclick = () => save(run); row.append(run.save);
  for (const b of row.children) b.disabled = true;
  card.append(row); body.append(card); scrollDown();

  const n = job.T.length / job.d;
  run.perm = $('head').checked ? headStart(job.T, job.S, job.d, job.channel)
                               : Int32Array.from({length:n}, (_, i) => i);
  const url = URL.createObjectURL(new Blob([`(${trainer})()`], {type:'text/javascript'}));
  worker = new Worker(url);
  worker.onmessage = e => {
    const m = e.data; run.perm = m.perm;
    run.stats = `${m.seconds.toFixed(0)}s · ${(m.tried/1e6).toFixed(1)}M swaps · score ${Math.max(0, 100*(1 - m.error/(isSound ? 3 : 1.6))).toFixed(2)}`;
    if (m.done) return finish(m.done);
    if (!isSound) picture(run);
    run.status.textContent = `Training… ${run.stats}`;
  };
  $('stop').disabled = false;
  worker.postMessage({type:'run', T:job.T, S:job.S, d:job.d, perm:run.perm, minutes: Math.max(0, +$('mins').value || 0)});
}
function stop(){ if (worker) worker.postMessage({type:'stop'}); }
function reset(){
  if (current) finish('Stopped');
  files.target = files.source = null;
  for (const s of ['target','source']){ $(s).classList.remove('done'); $(s + 'File').value = ''; }
  $('feed').replaceChildren();
  welcome();
}

// ---------- controls ----------
const help = 'Commands: /start, /stop, /minutes 5 (0 = until you stop), /reset, /help';
const welcome = () => post('bot', 'Add a target (what it should look or sound like) and some material (what I build it from). Your files never leave this device.');
for (const slot of ['target','source']){
  $(slot).onclick = () => $(slot + 'File').click();
  $(slot + 'File').onchange = e => { if (e.target.files[0]) addFile(slot, e.target.files[0]); e.target.value = ''; };
}
$('start').onclick = start;
$('stop').onclick = stop;
$('composer').onsubmit = e => {
  e.preventDefault();
  const text = $('command').value.trim(); if (!text) return;
  $('command').value = '';
  post('you', text);
  const [cmd, arg] = text.toLowerCase().split(/\s+/);
  if (cmd === '/start') start();
  else if (cmd === '/stop') stop();
  else if (cmd === '/reset') reset();
  else if (cmd === '/minutes' && Number(arg) >= 0 && arg !== undefined){ $('mins').value = arg; post('bot', `Training time set to ${arg} minutes.`); }
  else if (cmd === '/help') post('bot', help);
  else post('bot', "I only understand commands, I'm not a chatbot. " + help);
};
for (const b of document.querySelectorAll('[data-view]')) b.onclick = () => {
  const about = b.dataset.view === 'about';
  $('about').hidden = !about; $('feed').hidden = about; $('dock').hidden = about;
  $('title').textContent = about ? 'how-it-works' : 'training';
  for (const o of document.querySelectorAll('[data-view]')) o.classList.toggle('active', o === b);
};
document.addEventListener('dragover', e => e.preventDefault());
document.addEventListener('drop', e => {
  e.preventDefault();
  [...e.dataTransfer.files].slice(0, 2).reduce(async (before, file) => {
    await before;
    await addFile(files.target ? 'source' : 'target', file);
  }, Promise.resolve());
});
welcome();
