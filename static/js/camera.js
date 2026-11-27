'use strict';
(function (root, factory) {
  const api = factory(root);
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  root.SignCamera = api;
  if (root.document) {
    const start = () => api.boot(root.document);
    if (root.document.readyState === 'loading') root.document.addEventListener('DOMContentLoaded', start, {once: true}); else start();
  }
  }(typeof globalThis !== 'undefined' ? globalThis : this, function (root) {
  const CAMERA_CONSTRAINTS = {video: {width: {ideal: 1280}, height: {ideal: 720}, aspectRatio: {ideal: 16 / 9}}, audio: false};
  const MAX_IMPORTED_FRAMES = 52;
  const MAX_IMPORTED_FRAME_BYTES = 512 * 1024;
  const MAX_IMPORTED_IMAGE_PIXELS = 4_000_000;
  const fileCollator = new Intl.Collator(undefined, {numeric: true, sensitivity: 'base'});
  function naturalSortFiles(files) { return Array.from(files || []).sort((a, b) => fileCollator.compare(a.name || '', b.name || '')); }
  function selectBoundedFiles(files, limit = MAX_IMPORTED_FRAMES) {
    const sorted = naturalSortFiles(files), count = Math.max(1, Math.min(MAX_IMPORTED_FRAMES, Math.floor(limit)));
    if (sorted.length <= count) return sorted;
    if (count === 1) return [sorted[0]];
    return Array.from({length: count}, (_, i) => sorted[Math.round(i * (sorted.length - 1) / (count - 1))]);
  }
  function videoSampleTimes(duration, maxFrames = MAX_IMPORTED_FRAMES) {
    if (!Number.isFinite(duration) || duration <= 0) throw new Error('视频时长无效');
    const count = Math.max(1, Math.min(MAX_IMPORTED_FRAMES, Math.floor(maxFrames)));
    return Array.from({length: count}, (_, i) => duration * (i + 0.5) / count);
  }
  function isSupportedMediaFile(kind, file) {
    if (!file || typeof file.name !== 'string') return false;
    const mime = String(file.type || '').toLowerCase(), name = file.name.toLowerCase();
    if (kind === 'video') return name.endsWith('.mp4') && (!mime || mime === 'video/mp4' || mime === 'application/mp4');
    if (kind === 'images') return /\.(avif|bmp|gif|heic|heif|jpe?g|png|svg|tiff?|webp)$/i.test(name) && (!mime || mime.startsWith('image/'));
    return false;
  }
  function focusMediaStatus(element) {
    if (!element?.focus) return false;
    try { element.focus({preventScroll: true}); } catch (_) { element.focus(); }
    return true;
  }
  function markMediaReady(selection, statusElement) {
    if (!selection) return false;
    selection.ready = true;
    focusMediaStatus(statusElement);
    return true;
  }
  function snapshotSettings(settings) {
    const snapshot = JSON.parse(JSON.stringify(settings || {}));
    const freeze = value => {
      if (!value || typeof value !== 'object' || Object.isFrozen(value)) return value;
      Object.values(value).forEach(freeze);
      return Object.freeze(value);
    };
    return freeze(snapshot);
  }
  async function processImportedFrames(settings, decodeFrames, submitFrames) {
    const capturedSettings = snapshotSettings(settings);
    const frames = await decodeFrames();
    return submitFrames(frames, capturedSettings);
  }
  function abortReason(signal) {
    if (signal?.reason instanceof Error) return signal.reason;
    const error = new Error('素材处理已取消'); error.name = 'AbortError'; return error;
  }
  function throwIfAborted(signal) { if (signal?.aborted) throw abortReason(signal); }
  function waitForEvent(target, eventName, {signal, timeoutMs = 10000, timeoutMessage = '素材解码超时', errorMessage = '素材格式无法解码'} = {}) {
    try { throwIfAborted(signal); } catch (error) { return Promise.reject(error); }
    let cancel;
    const promise = new Promise((resolve, reject) => {
      let timer;
      const cleanup = () => {
        if (timer) clearTimeout(timer);
        target.removeEventListener(eventName, loaded);
        target.removeEventListener('error', failed);
        signal?.removeEventListener('abort', aborted);
      };
      const finish = error => { cleanup(); error ? reject(error) : resolve(); };
      const loaded = () => finish();
      const failed = () => finish(new Error(errorMessage));
      const aborted = () => finish(abortReason(signal));
      cancel = error => finish(error || new Error(errorMessage));
      target.addEventListener(eventName, loaded, {once: true});
      target.addEventListener('error', failed, {once: true});
      signal?.addEventListener('abort', aborted, {once: true});
      timer = setTimeout(() => finish(new Error(timeoutMessage)), Math.max(1, timeoutMs));
    });
    promise.cancel = error => cancel?.(error);
    return promise;
  }
  function waitForVideoMetadata(video, options = {}) {
    if (video && video.readyState >= 1 && Number.isFinite(video.duration)) return Promise.resolve();
    return waitForEvent(video, 'loadedmetadata', {...options, timeoutMessage: options.timeoutMessage || '读取视频超时', errorMessage: options.errorMessage || '视频格式无法解码'});
  }
  function imageDimensions(image) {
    return {width: Number(image?.naturalWidth || image?.width), height: Number(image?.naturalHeight || image?.height)};
  }
  async function hasJpegSignature(file) {
    if (typeof file?.slice !== 'function') return false;
    try {
      const bytes = new Uint8Array(await file.slice(0, 3).arrayBuffer());
      return bytes.length === 3 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff;
    } catch (_) { return false; }
  }
  async function canUploadRawJpeg(file, image) {
    if (!Number.isFinite(file?.size) || file.size < 1 || file.size > MAX_IMPORTED_FRAME_BYTES) return false;
    const {width, height} = imageDimensions(image);
    if (width !== 256 || height !== 256 || width * height > MAX_IMPORTED_IMAGE_PIXELS) return false;
    return hasJpegSignature(file);
  }
  function validateEncodedFrame(blob) {
    if (!blob || blob.size < 1) throw new Error('帧编码失败');
    if (blob.size > MAX_IMPORTED_FRAME_BYTES) throw new Error('单帧超过大小限制');
    return blob;
  }
  function encodeCanvasFrame(source, canvas, {signal, timeoutMs = 10000} = {}) {
    try {
      throwIfAborted(signal);
      if (!canvas?.getContext || !canvas.toBlob) throw new Error('浏览器无法编码图片帧');
      canvas.width = 256; canvas.height = 256;
      const context = canvas.getContext('2d');
      if (!context) throw new Error('浏览器无法创建画布');
      context.drawImage(source, 0, 0, 256, 256);
    } catch (error) { return Promise.reject(error); }
    return new Promise((resolve, reject) => {
      let timer;
      const cleanup = () => { if (timer) clearTimeout(timer); signal?.removeEventListener('abort', aborted); };
      const finish = (error, blob) => { cleanup(); error ? reject(error) : resolve(blob); };
      const aborted = () => finish(abortReason(signal));
      signal?.addEventListener('abort', aborted, {once: true});
      timer = setTimeout(() => finish(new Error('帧编码超时')), Math.max(1, timeoutMs));
      try { canvas.toBlob(blob => blob ? finish(null, blob) : finish(new Error('帧编码失败')), 'image/jpeg', 0.85); }
      catch (error) { finish(error); }
    });
  }
  async function seekVideo(video, time, options = {}) {
    throwIfAborted(options.signal);
    if (Math.abs(Number(video.currentTime) - time) < 0.0001 && video.readyState >= 2) return;
    const seeked = waitForEvent(video, 'seeked', {...options, timeoutMessage: '视频抽帧超时', errorMessage: '视频格式无法解码'});
    try { video.currentTime = time; }
    catch (error) { seeked.cancel(error); throw error; }
    await seeked;
    if (video.readyState < 2) await waitForEvent(video, 'loadeddata', {...options, timeoutMessage: '视频帧解码超时', errorMessage: '视频格式无法解码'});
  }
  async function extractVideoFrames(video, canvas, {signal, timeoutMs = 10000, maxFrames = MAX_IMPORTED_FRAMES} = {}) {
    await waitForVideoMetadata(video, {signal, timeoutMs});
    const frames = [];
    for (const time of videoSampleTimes(video.duration, maxFrames)) {
      throwIfAborted(signal);
      await seekVideo(video, time, {signal, timeoutMs});
      frames.push(await encodeCanvasFrame(video, canvas, {signal, timeoutMs}));
    }
    return frames;
  }
  async function encodeImageSequence(files, canvas, {signal, timeoutMs = 10000, maxFrames = MAX_IMPORTED_FRAMES, ImageCtor = root.Image, URLApi = root.URL} = {}) {
    const selected = selectBoundedFiles(files, maxFrames);
    if (!selected.length) throw new Error('请先选择图片');
    if (selected.some(file => !isSupportedMediaFile('images', file))) throw new Error('图片格式不支持');
    if (!ImageCtor || !URLApi?.createObjectURL || !URLApi?.revokeObjectURL) throw new Error('浏览器不支持图片解码');
    // Decode all selected images together, then preserve the existing ordered
    // raw-JPEG/canvas conversion path when producing the upload list.
    const retained = [];
    let decodingFailed = false;
    const decodedPromises = selected.map(async file => {
      let url;
      try {
        throwIfAborted(signal);
        url = URLApi.createObjectURL(file);
        const image = new ImageCtor();
        const loaded = waitForEvent(image, 'load', {signal, timeoutMs, timeoutMessage: '图片读取超时', errorMessage: '图片格式无法解码'});
        image.src = url;
        await loaded;
        throwIfAborted(signal);
        const {width, height} = imageDimensions(image);
        if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1) throw new Error('图片尺寸无效');
        const item = {file, image, raw: await canUploadRawJpeg(file, image), release: () => { if (url) { URLApi.revokeObjectURL(url); url = null; } }};
        if (decodingFailed) item.release();
        else retained.push(item);
        return item;
      } catch (error) {
        if (url) URLApi.revokeObjectURL(url);
        throw error;
      }
    });
    let decoded;
    try {
      decoded = await Promise.all(decodedPromises);
    } catch (error) {
      decodingFailed = true;
      retained.forEach(item => item.release());
      throw error;
    }
    try {
      const frames = [];
      for (const item of decoded) {
        throwIfAborted(signal);
        frames.push(item.raw ? item.file : validateEncodedFrame(await encodeCanvasFrame(item.image, canvas, {signal, timeoutMs})));
        item.release();
      }
      return frames;
    } finally {
      decoded.forEach(item => item.release());
    }
  }
  function encodeFrame(video, canvas) {
    if (!video || video.readyState < 2) return Promise.resolve(null);
    return encodeCanvasFrame(video, canvas);
  }
  function emotionPresentation(value) {
    const aliases = {sad: '悲伤', '伤心': '悲伤', disgust: '厌恶', happy: '开心', angry: '愤怒', surprise: '惊讶', fear: '恐惧', neutral: '中性'};
    const input = String(value ?? '').trim(), label = aliases[input.toLowerCase()] || input || '未返回情绪';
    const map = {开心: ['fa-smile-o', 'text-yellow-500'], 悲伤: ['fa-frown-o', 'text-blue-500'], 厌恶: ['fa-meh-o', 'text-green-500'], 愤怒: ['fa-frown-o', 'text-red-500'], 惊讶: ['fa-exclamation-circle', 'text-orange-500'], 恐惧: ['fa-exclamation-triangle', 'text-purple-500'], 中性: ['fa-meh-o', 'text-gray-500']};
    const [icon, color] = map[label] || map.中性; return {label, icon, color};
  }
  function operationStatusText(state, {hasMedia = false, cameraOn = false} = {}) {
    return ({recording: '录制中...', processing: '识别中...', recognition_ready: '字幕已到达，语音处理中...', speech: '字幕已显示，语音处理中...', playing: '播放语音...'}[state] || (hasMedia ? '素材已就绪，按 Enter 处理' : cameraOn ? '摄像头已开启' : '摄像头不可用，可导入素材'));
  }
  function resultNoticeText(result) {
    const text = result.generated_sentence ?? result.recognized_text;
    if (typeof text !== 'string' || !text.trim()) return '未识别到有效内容，请重新录制或导入素材重试';
    return '';
  }
  function resultText(result) {
    return result.generated_sentence ?? result.recognized_text;
  }
  function bindRecordingControls({document, window, controller, getSettings = () => ({}), isBlocked = () => false, isMediaReady = () => false, submitMedia = () => false}) {
    let held = false;
    const formTarget = target => Boolean(target?.closest?.('input,select,textarea,button,[contenteditable="true"],[role="dialog"]'));
    const isEnter = event => event?.key === 'Enter' || event?.code === 'Enter';
    const down = event => {
      if (!isEnter(event) || event.repeat || held || isBlocked() || formTarget(event.target)) return;
      held = true;
      if (isMediaReady()) { if (submitMedia(getSettings()) !== false) event.preventDefault(); else held = false; return; }
      if (controller.start(getSettings())) event.preventDefault(); else held = false;
    };
    const release = event => { if (event && !isEnter(event)) return; if (!held) return; held = false; if (controller.state === 'recording') controller.stop(); event?.preventDefault?.(); };
    const up = event => release(event), blur = () => release(), visibility = () => { if (document.hidden) release(); };
    document.addEventListener('keydown', down); document.addEventListener('keyup', up); window.addEventListener('blur', blur); document.addEventListener('visibilitychange', visibility);
    return () => { document.removeEventListener('keydown', down); document.removeEventListener('keyup', up); window.removeEventListener('blur', blur); document.removeEventListener('visibilitychange', visibility); release(); };
  }
  function boot(document) {
    const recording = root.SignRecording;
    if (!recording || !document || document.__signCameraBooted) return;
    document.__signCameraBooted = true;
    const video = document.getElementById('camera-preview'), canvas = document.getElementById('canvas'), status = document.getElementById('status-indicator'), operation = document.getElementById('operation-status');
    const subtitle = document.getElementById('subtitle'), emotion = document.getElementById('emotion-result'), audioStatus = document.getElementById('audio-status'), modal = document.getElementById('settings-modal'), indicator = document.getElementById('recording-indicator');
    const videoInput = document.getElementById('video-input'), imageInput = document.getElementById('image-input'), imagePreview = document.getElementById('media-image-preview');
    const chooseVideo = document.getElementById('choose-video'), chooseImages = document.getElementById('choose-images'), clearMediaButton = document.getElementById('clear-media'), mediaStatus = document.getElementById('media-status');
    const say = text => { if (status) status.textContent = text; if (operation) operation.textContent = text; };
    const setIcon = (name, color) => { if (!audioStatus) return; audioStatus.textContent = ''; const node = document.createElement('i'); node.className = `fa ${name} ${color || ''}`; audioStatus.appendChild(node); };
    let stream = null, cameraOn = false, mediaSelection = null, mediaBusy = false, mediaGeneration = 0, mediaAbort = null;
    let resultNotice = '';
    const settings = {gender: '中性', voiceLibrary: '大模型音库（超拟人）', voice: ''};
    const audio = new recording.AudioChannel(), client = new recording.JobClient();
    const setMediaStatus = text => { if (mediaStatus) mediaStatus.textContent = text; };
    const showEmotion = value => {
      if (!emotion) return;
      const view = emotionPresentation(value);
      emotion.textContent = '';
      const icon = document.createElement('i'); icon.className = `fa ${view.icon} ${view.color} mr-3 text-3xl animate-breathe`;
      const label = document.createElement('span'); label.textContent = view.label;
      emotion.append(icon, label);
    };
    const controller = new recording.RecordingController({encode: () => encodeFrame(video, canvas), client, audio, isReady: () => cameraOn,
      onState: state => {
        indicator?.classList.toggle('hidden', state !== 'recording');
        if (state === 'recording' || state === 'processing') resultNotice = '';
        say((state === 'idle' && resultNotice) || operationStatusText(state, {hasMedia: Boolean(mediaSelection), cameraOn}));
        syncMediaControls();
      },
      onResult: result => {
        resultNotice = resultNoticeText(result);
        const text = resultText(result);
        if (text !== undefined && subtitle) { subtitle.textContent = typeof text === 'string' && text.trim() ? text : '未识别到有效内容，请重试'; subtitle.classList.add('animate-scroll'); }
        if (resultNotice) say(resultNotice);
        if (result.combined_emotion !== undefined) showEmotion(result.combined_emotion);
        if (result.audio_url) setIcon('fa-volume-up', 'text-apple-dark');
      },
      onError: error => { resultNotice = error.message || '处理失败，请重试'; say(resultNotice); setIcon('fa-times-circle', 'text-red-500'); }
    });
    function syncMediaControls() {
      const locked = mediaBusy || controller.state !== 'idle';
      if (chooseVideo) chooseVideo.disabled = locked;
      if (chooseImages) chooseImages.disabled = locked;
      if (videoInput) videoInput.disabled = locked;
      if (imageInput) imageInput.disabled = locked;
      if (clearMediaButton) clearMediaButton.disabled = !mediaSelection && !mediaBusy;
    }
    function revokeMediaUrl(url) { if (url) { try { root.URL.revokeObjectURL(url); } catch (_) {} } }
    function restoreCameraPreview() {
      if (imagePreview) { imagePreview.removeAttribute('src'); imagePreview.classList.add('hidden'); }
      if (video) {
        video.classList.remove('hidden'); video.pause?.(); video.removeAttribute('src'); video.load?.();
        video.autoplay = true; video.srcObject = stream;
        if (stream && cameraOn) Promise.resolve(video.play()).catch(() => {});
      }
    }
    function clearMedia({message, silent = false} = {}) {
      resultNotice = '';
      const hadMedia = Boolean(mediaSelection), wasBusy = mediaBusy;
      mediaGeneration++;
      mediaAbort?.abort(); mediaAbort = null;
      mediaBusy = false;
      revokeMediaUrl(mediaSelection?.url);
      mediaSelection = null;
      if (videoInput) videoInput.value = '';
      if (imageInput) imageInput.value = '';
      restoreCameraPreview();
      if (hadMedia && wasBusy) controller.cancel();
      setMediaStatus(message || '未导入素材');
      syncMediaControls();
      if (!silent) {
        say(message || (cameraOn ? '摄像头已开启' : '摄像头不可用，可导入素材'));
        focusMediaStatus(mediaStatus);
      }
    }
    async function selectVideoFile(file) {
      clearMedia({silent: true});
      if (!file || !isSupportedMediaFile('video', file)) {
        setMediaStatus('仅支持 MP4 视频'); say('素材格式不支持'); focusMediaStatus(mediaStatus); return;
      }
      const generation = mediaGeneration, abort = new AbortController();
      mediaAbort = abort;
      try {
        const url = root.URL.createObjectURL(file);
        mediaSelection = {kind: 'video', files: [file], url, ready: false};
        if (imagePreview) { imagePreview.removeAttribute('src'); imagePreview.classList.add('hidden'); }
        if (video) {
          video.classList.remove('hidden'); video.pause?.(); video.autoplay = false; video.srcObject = null; video.src = url; video.load?.();
        }
        setMediaStatus('正在读取视频...'); say('正在读取视频素材...'); syncMediaControls();
        await waitForVideoMetadata(video, {signal: abort.signal, timeoutMs: 15000});
        throwIfAborted(abort.signal);
        if (!Number.isFinite(video.duration) || video.duration <= 0) throw new Error('视频时长无效或格式不受支持');
        video.pause?.();
        if (generation === mediaGeneration) {
          setMediaStatus(`已选择 ${file.name}，将等间隔处理最多 52 帧`);
          markMediaReady(mediaSelection, mediaStatus);
          say('素材已就绪，按 Enter 处理');
        }
      } catch (error) {
        if (generation === mediaGeneration) clearMedia({message: `视频读取失败: ${error.message}`});
      } finally {
        if (generation === mediaGeneration) { if (mediaAbort === abort) mediaAbort = null; syncMediaControls(); }
      }
    }
    function selectImageFiles(files) {
      const selected = Array.from(files || []);
      clearMedia({silent: true});
      if (!selected.length) return;
      if (selected.some(file => !isSupportedMediaFile('images', file))) {
        setMediaStatus('图片格式不支持'); say('请仅选择图片文件'); focusMediaStatus(mediaStatus); return;
      }
      const sorted = naturalSortFiles(selected);
      try {
        const url = root.URL.createObjectURL(sorted[0]);
        mediaSelection = {kind: 'images', files: sorted, url, ready: false};
        if (video) { video.pause?.(); video.classList.add('hidden'); }
        if (imagePreview) { imagePreview.src = url; imagePreview.classList.remove('hidden'); }
        const count = Math.min(sorted.length, MAX_IMPORTED_FRAMES);
        setMediaStatus(`已选择 ${sorted.length} 张图片，按名称排序，提交 ${count} 帧`);
        markMediaReady(mediaSelection, mediaStatus);
        say('素材已就绪，按 Enter 处理');
      } catch (error) {
        clearMedia({message: `图片读取失败: ${error.message}`});
      }
      syncMediaControls();
    }
    async function processImported(settingsAtEnter) {
      if (!mediaSelection?.ready || mediaBusy || controller.state !== 'idle') return false;
      mediaBusy = true;
      const generation = ++mediaGeneration, selection = mediaSelection, abort = new AbortController();
      mediaAbort = abort;
      syncMediaControls();
      setMediaStatus('正在读取并编码素材...'); say('正在读取素材...');
      const timeout = setTimeout(() => { const error = new Error('素材处理超时'); error.name = 'TimeoutError'; abort.abort(error); }, 120000);
      let failed = false;
      try {
        const submitted = await processImportedFrames(settingsAtEnter, async () => {
          const frames = selection.kind === 'video'
            ? await extractVideoFrames(video, canvas, {signal: abort.signal})
            : await encodeImageSequence(selection.files, canvas, {signal: abort.signal});
          clearTimeout(timeout);
          if (generation !== mediaGeneration) { const error = new Error('素材处理已取消'); error.name = 'AbortError'; throw error; }
          throwIfAborted(abort.signal);
          mediaAbort = null;
          setMediaStatus('素材已编码，正在提交识别任务...'); say('正在提交识别任务...');
          return frames;
        }, (frames, capturedSettings) => controller.submitFrames(frames, capturedSettings));
        if (!submitted) failed = true;
        if (submitted && generation === mediaGeneration) say(resultNotice || '处理完成');
        return submitted;
      } catch (error) {
        failed = true;
        if (generation === mediaGeneration && error.name !== 'AbortError') {
          setMediaStatus(error.message || '素材处理失败'); say(error.message || '素材处理失败'); setIcon('fa-times-circle', 'text-red-500');
        }
        return false;
      } finally {
        clearTimeout(timeout);
        if (generation === mediaGeneration) {
          mediaAbort = null; mediaBusy = false; syncMediaControls();
          if (!failed && mediaSelection) { setMediaStatus('素材已就绪'); if (controller.state === 'idle') say(resultNotice || '素材已就绪，可再次按 Enter 处理'); }
        }
      }
    }
    const controls = bindRecordingControls({
      document, window: root, controller, getSettings: () => settings,
      isMediaReady: () => Boolean(mediaSelection?.ready && !mediaBusy && controller.state === 'idle'),
      submitMedia: processImported,
      isBlocked: () => Boolean(modal && !modal.classList.contains('hidden')) || mediaBusy || controller.state !== 'idle' || Boolean(mediaSelection && !mediaSelection.ready) || (!cameraOn && !mediaSelection)
    });
    chooseVideo?.addEventListener('click', () => videoInput?.click());
    chooseImages?.addEventListener('click', () => imageInput?.click());
    videoInput?.addEventListener('change', () => { const file = videoInput.files?.[0]; if (videoInput.files?.length > 1) { clearMedia({message: '一次只能选择一个 MP4 视频'}); return; } selectVideoFile(file); });
    imageInput?.addEventListener('change', () => selectImageFiles(imageInput.files));
    clearMediaButton?.addEventListener('click', () => clearMedia());
    document.getElementById('settings-btn')?.addEventListener('click', () => modal?.classList.remove('hidden')); document.getElementById('close-settings')?.addEventListener('click', () => modal?.classList.add('hidden'));
    const loadVoices = async () => { const gender = document.getElementById('gender-select'), library = document.getElementById('voice-library-select'), select = document.getElementById('voice-select'); if (!select) return; select.innerHTML = '<option value="">加载中...</option>'; try { const response = await root.fetch(`/api/voices?gender=${encodeURIComponent(gender.value)}&voice_library=${encodeURIComponent(library.value)}`), data = await response.json(); select.innerHTML = '<option value="">请选择音色</option>'; (data.voices || []).forEach(item => { const option = document.createElement('option'); option.value = item.id; option.textContent = `${item.name} | ${item.description}`; select.appendChild(option); }); if (data.voices?.[0]) { select.value = data.voices[0].id; settings.voice = select.value; } } catch (error) { select.innerHTML = '<option value="">获取音色失败</option>'; say(`音色加载失败: ${error.message}`); } };
    document.getElementById('save-settings')?.addEventListener('click', () => { settings.gender = document.getElementById('gender-select').value; settings.voiceLibrary = document.getElementById('voice-library-select').value; settings.voice = document.getElementById('voice-select').value; modal?.classList.add('hidden'); });
    document.getElementById('gender-select')?.addEventListener('change', loadVoices); document.getElementById('voice-library-select')?.addEventListener('change', loadVoices); loadVoices();
    root.fetch('/api/npu_status').then(response => response.json()).then(data => controller.setLimits(data)).catch(() => say('NPU 状态获取失败'));
    const startCamera = async () => {
      try {
        stream = await root.navigator.mediaDevices.getUserMedia(CAMERA_CONSTRAINTS);
        cameraOn = true;
        if (!mediaSelection) { video.srcObject = stream; await video.play(); say('摄像头已开启'); }
      } catch (error) { if (!mediaSelection) say(`摄像头不可用: ${error.message || error.name}，可导入素材`); }
    };
    const cleanup = () => { clearMedia({silent: true}); controls(); controller.destroy(); stream?.getTracks?.().forEach(track => track.stop()); };
    root.addEventListener?.('pagehide', cleanup, {once: true});
    startCamera(); syncMediaControls(); return cleanup;
  }
  return {CAMERA_CONSTRAINTS, MAX_IMPORTED_FRAMES, MAX_IMPORTED_FRAME_BYTES, MAX_IMPORTED_IMAGE_PIXELS, naturalSortFiles, selectBoundedFiles, videoSampleTimes, isSupportedMediaFile, focusMediaStatus, markMediaReady, snapshotSettings, processImportedFrames, waitForVideoMetadata, encodeCanvasFrame, extractVideoFrames, encodeImageSequence, encodeFrame, emotionPresentation, operationStatusText, resultNoticeText, resultText, bindRecordingControls, boot};
}));
