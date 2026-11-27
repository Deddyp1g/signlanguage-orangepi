'use strict';

function selectFrames(frames, limit) {
  if (!Array.isArray(frames) || limit < 1) return [];
  if (limit === 1) return frames.length ? [frames[0]] : [];
  if (limit === 1) return frames.length ? [frames[0]] : [];
  if (frames.length <= limit) return frames.slice();
  return Array.from({length: limit}, (_, i) => frames[Math.round(i * (frames.length - 1) / (limit - 1))]);
}

function normalizeLimits(data = {}) {
  const targetFrameCount = Number.isInteger(data.target_frame_count) && data.target_frame_count > 0 ? Math.min(52, data.target_frame_count) : 52;
  const maxRecordSeconds = Number.isFinite(data.max_record_seconds) && data.max_record_seconds > 0 ? Math.min(12, data.max_record_seconds) : 12;
  return {targetFrameCount, maxRecordSeconds};
}

async function withTimeout(promise, timeoutMs) {
  return Promise.race([Promise.resolve().then(promise), new Promise((_, reject) => setTimeout(() => reject(new Error('请求超时')), timeoutMs))]);
}

async function requestJSON(fetchImpl, url, options = {}, {timeoutMs = 10000} = {}) {
  const response = await withTimeout(() => fetchImpl(url, options), timeoutMs);
  let data;
  try { data = await withTimeout(() => response.json(), timeoutMs); } catch (error) { throw new Error(`请求失败: ${error.message}`); }
  if (!response.ok) {
    const detail = data.detail || data.message || data.error || '请求失败';
    const message = Array.isArray(detail) ? detail.map(x => `${x.loc?.at(-1) || '参数'}: ${x.msg}`).join('; ') : detail;
    throw new Error(message);
  }
  return data;
}

class FrameBuffer {
  constructor({encode, maxFrames = 180, maxPending = 2, encodeTimeoutMs = 500} = {}) {
    this.encode = encode || (() => Promise.resolve(null)); this.maxFrames = maxFrames; this.maxPending = maxPending; this.encodeTimeoutMs = encodeTimeoutMs;
    this.phase = 'idle'; this.frames = []; this.pending = []; this.generation = 0;
  }
  start() { if (this.phase !== 'idle') return false; this.phase = 'recording'; this.frames = []; this.pending = []; this.generation++; return true; }
  capture() {
    if (this.phase !== 'recording' || this.frames.length + this.pending.length >= this.maxFrames || this.pending.length >= this.maxPending) return false;
    const generation = this.generation; const index = this.frames.length + this.pending.length;
    let task; try { task = Promise.resolve(this.encode(index)); } catch (e) { task = Promise.reject(e); }
    this.pending.push(task);
    const completed = task.then(value => { if (value == null) throw new Error('帧编码失败'); if (this.phase !== 'cancelled' && generation === this.generation) this.frames[index] = value; return value; });
    completed.then(() => { this.pending = this.pending.filter(x => x !== task); }, () => { this.pending = this.pending.filter(x => x !== task); });
    return true;
  }
  async flush() {
    if (!['recording', 'flushing'].includes(this.phase)) return [];
    this.phase = 'flushing'; const generation = this.generation; const tasks = this.pending.slice();
    try {
      const encoded = await Promise.all(tasks.map(task => withTimeout(() => task, this.encodeTimeoutMs)));
      if (generation !== this.generation || this.phase === 'cancelled') return [];
      if (encoded.some(value => value == null)) throw new Error('帧编码返回空数据');
      const result = this.frames.filter(Boolean); this.phase = 'idle'; this.pending = []; this.frames = []; return result;
    } catch (error) { this.phase = 'idle'; this.pending = []; this.frames = []; throw new Error(`帧编码失败: ${error.message}`); }
  }
  cancel() { this.generation++; this.phase = 'cancelled'; this.pending = []; this.frames = []; this.phase = 'idle'; }
}

class JobClient {
  constructor({fetch = globalThis.fetch, delay = ms => new Promise(r => setTimeout(r, ms)), now = () => Date.now(), pollMs = 200, jobTimeoutMs = 30000, maxPollErrors = 3} = {}) { Object.assign(this, {fetch, delay, now, pollMs, jobTimeoutMs, maxPollErrors}); }
  async submit(frames, settings = {}, {onUpdate = () => {}, signal} = {}) {
    const form = new FormData(); selectFrames(frames, 52).forEach((frame, i) => form.append('frames', frame, `${String(i).padStart(5, '0')}.jpg`));
    const uploaded = await requestJSON(this.fetch, '/save_frames_batch', {method: 'POST', body: form, signal});
    const options = new FormData(); options.append('session_id', uploaded.session_id); options.append('gender', settings.gender || '中性'); options.append('voice_library', settings.voiceLibrary || ''); options.append('voice', settings.voice || '');
    const accepted = await requestJSON(this.fetch, '/api/v1/jobs', {method: 'POST', body: options, signal});
    const started = this.now(); let errors = 0; let partial = {};
    while (this.now() - started <= this.jobTimeoutMs) {
      try {
        const job = await requestJSON(this.fetch, `/api/v1/jobs/${accepted.job_id}`, {signal}); errors = 0;
        if (job.result) { partial = {...partial, ...job.result}; onUpdate({...job, result: {...partial}}); }
        if (job.status === 'succeeded') return partial;
        if (job.status === 'failed') { const failure = new Error(`${job.error?.code || '任务失败'}: ${job.error?.message || '识别失败'}`); failure.permanent = true; throw failure; }
      } catch (error) { if (error.permanent || ++errors >= this.maxPollErrors) throw error; }
      await this.delay(this.pollMs);
    }
    throw new Error('任务超时');
  }
}

class AudioChannel {
  constructor({createAudio = () => new Audio(), timeoutMs = 30000} = {}) { this.createAudio = createAudio; this.timeoutMs = timeoutMs; this.busy = false; this.audio = null; }
  play(url) { if (this.busy) return Promise.reject(new Error('已有音频播放')); this.busy = true; const audio = this.audio = this.createAudio(); audio.src = url;
    return new Promise((resolve, reject) => { let timer = setTimeout(() => finish(new Error('音频播放超时')), this.timeoutMs); const cleanup = () => { clearTimeout(timer); audio.removeEventListener?.('ended', ended); audio.removeEventListener?.('error', failed); this.busy = false; this.audio = null; audio.pause?.(); audio.removeAttribute?.('src'); audio.load?.(); }; const finish = error => { cleanup(); error ? reject(error) : resolve(); }; const ended = () => finish(); const failed = () => finish(new Error('音频播放失败')); audio.addEventListener?.('ended', ended); audio.addEventListener?.('error', failed); Promise.resolve(audio.play()).catch(finish); }); }
  stop() { if (this.audio) this.audio.dispatchEvent?.(new Event('error')); else this.busy = false; }
}

class RecordingController {
  constructor({encode, client, audio, timers = globalThis, now = () => Date.now(), onResult = () => {}, onError = () => {}, onState = () => {}, isReady = () => true, targetFrameCount = 52, maxRecordSeconds = 12} = {}) {
    this.buffer = new FrameBuffer({encode, maxFrames: Math.round(maxRecordSeconds * 15)}); this.client = client; this.audio = audio || new AudioChannel(); this.timers = timers; this.now = now; this.onResult = onResult; this.onError = onError; this.onState = onState; this.isReady = isReady; this.targetFrameCount = targetFrameCount; this.maxRecordSeconds = maxRecordSeconds; this.state = 'idle'; this.timer = null; this.auto = null; this.generation = 0; this.settings = {};
  }
  setState(state) { this.state = state; this.onState(state); }
  setLimits(data = {}) { const limits = normalizeLimits(data); this.targetFrameCount = limits.targetFrameCount; this.maxRecordSeconds = limits.maxRecordSeconds; this.buffer.maxFrames = Math.round(limits.maxRecordSeconds * 15); }
  start(settings = {}) { if (this.state !== 'idle' || !this.isReady() || !this.buffer.start()) return false; this.settings = JSON.parse(JSON.stringify(settings)); this.setState('recording'); this.buffer.capture(); this.timer = this.timers.setInterval(() => this.buffer.capture(), 1000 / 15); this.auto = this.timers.setTimeout(() => this.stop(), this.maxRecordSeconds * 1000); return true; }
  async stop() { if (this.state !== 'recording') return; this.setState('processing'); this.timers.clearInterval?.(this.timer); this.timers.clearTimeout?.(this.auto); this.timer = this.auto = null; const gen = ++this.generation; try { const frames = selectFrames(await this.buffer.flush(), this.targetFrameCount); const result = await this.client.submit(frames, this.settings, {signal: (this.abort = new AbortController()).signal, onUpdate: job => { if (gen === this.generation && job.result) { this.onResult(job.result); if (job.stage === 'speech') this.setState('speech'); } }}); if (gen === this.generation) { if (result.audio_url) { this.onResult(result); this.setState('playing'); try { await this.audio.play(result.audio_url); } catch (e) { this.onError(e); } } this.setState('idle'); } } catch (error) { if (gen === this.generation) { this.onError(error); this.setState('idle'); } } }
  cancel() { this.generation++; this.abort?.abort(); this.buffer.cancel(); this.timers.clearInterval?.(this.timer); this.timers.clearTimeout?.(this.auto); this.timer = this.auto = null; this.audio.stop?.(); this.setState('idle'); }
  destroy() { this.cancel(); this.state = 'destroyed'; }
}

const recordingAPI = {selectFrames, normalizeLimits, requestJSON, FrameBuffer, JobClient, AudioChannel, RecordingController};
if (typeof module !== 'undefined' && module.exports) module.exports = recordingAPI;
else if (typeof globalThis !== 'undefined') globalThis.SignRecording = recordingAPI;
