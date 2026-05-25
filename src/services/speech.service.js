const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawn, spawnSync } = require('child_process');
const { EventEmitter } = require('events');
const logger = require('../core/logger').createServiceLogger('SPEECH');
const config = require('../core/config');

let deepgramSdk = null;
try {
  deepgramSdk = require('@deepgram/sdk');
} catch (error) {
  logger.warn('Deepgram SDK unavailable', { error: error.message });
}

let recorder = null;
try {
  recorder = require('node-record-lpcm16');
} catch (error) {
  logger.warn('Local audio recorder dependency unavailable', { error: error.message });
}

class SpeechService extends EventEmitter {
  constructor() {
    super();
    this.recognizer = null;
    this.isRecording = false;
    this.sessionStartTime = null;
    this.retryCount = 0;
    this.maxRetries = 3;
    this.recording = null;
    this.available = false;
    this.provider = 'disabled';
    this.runtimeSettings = {};
    this.segmentBuffers = [];
    this.segmentBytes = 0;
    this.segmentTimer = null;
    this.transcriptionInFlight = false;
    this.pendingFlush = false;
    this.audioProgram = null;
    this.whisperCommand = null;
    this.deepgramApiKey = null;
    this.deepgramLive = null;

    this.initializeClient();
  }

  initializeClient() {
    this._cleanup();
    this.provider = 'disabled';
    this.available = false;
    this.whisperCommand = null;

    const provider = this._getConfiguredProvider();
    this.provider = provider;

    if (provider === 'deepgram') {
      this._initializeDeepgramClient();
      return;
    }

    if (provider === 'whisper') {
      this._initializeWhisperClient();
      return;
    }

    const reason = 'Speech recognition disabled. Set DEEPGRAM_API_KEY or configure local Whisper.';
    logger.warn(reason);
    this.emit('status', reason);
  }

  _initializeDeepgramClient() {
    try {
      if (!deepgramSdk) {
        throw new Error('Deepgram SDK not installed. Run: npm install @deepgram/sdk');
      }

      if (!recorder || typeof recorder.record !== 'function') {
        throw new Error('Local microphone recorder dependency is not installed');
      }

      this.deepgramApiKey = this._getSetting('deepgramApiKey') || process.env.DEEPGRAM_API_KEY;

      if (!this.deepgramApiKey) {
        const reason = 'Deepgram API key not found. Set DEEPGRAM_API_KEY in .env. Speech recognition disabled.';
        logger.warn('Speech service disabled (missing Deepgram API key)');
        this.emit('status', reason);
        return;
      }

      this.available = true;
      logger.info('Deepgram Speech service initialized successfully');
      this.emit('status', 'Deepgram Speech ready');
    } catch (error) {
      logger.error('Failed to initialize Deepgram client', {
        error: error.message,
        stack: error.stack
      });
      this.available = false;
      this.emit('status', 'Deepgram unavailable');
    }
  }

  _initializeWhisperClient() {
    try {
      if (!recorder || typeof recorder.record !== 'function') {
        throw new Error('Local microphone recorder dependency is not installed');
      }

      this.whisperCommand = this._resolveWhisperCommand();
      if (!this.whisperCommand) {
        const reason = 'Local Whisper unavailable. Install the Whisper CLI or set WHISPER_COMMAND.';
        logger.warn(reason);
        this.emit('status', reason);
        return;
      }

      this.available = true;
      logger.info('Local Whisper service initialized successfully', {
        command: [this.whisperCommand.command, ...this.whisperCommand.baseArgs].join(' '),
        model: this._getWhisperModel(),
        language: this._getWhisperLanguage()
      });
      this.emit('status', 'Local Whisper ready');
    } catch (error) {
      logger.error('Failed to initialize local Whisper client', {
        error: error.message,
        stack: error.stack
      });
      this.available = false;
      this.emit('status', 'Local Whisper unavailable');
    }
  }

  startRecording() {
    try {
      if (!this.available) {
        const errorMsg = `Speech provider "${this.provider}" is not available`;
        logger.error(errorMsg);
        this.emit('error', errorMsg);
        return;
      }

      if (this.isRecording) {
        logger.warn('Recording already in progress');
        return;
      }

      this.sessionStartTime = Date.now();
      this.retryCount = 0;

      if (this.provider === 'deepgram') {
        this._startDeepgramRecording();
        return;
      }

      if (this.provider === 'whisper') {
        this._startWhisperRecording();
        return;
      }

      throw new Error(`Unsupported speech provider: ${this.provider}`);
    } catch (error) {
      logger.error('Critical error in startRecording', { error: error.message, stack: error.stack });
      this.emit('error', `Speech recognition failed to start: ${error.message}`);
      this.isRecording = false;
    }
  }

  _startDeepgramRecording() {
    this._cleanup();
    this.isRecording = true;

    const { createClient, LiveTranscriptionEvents } = deepgramSdk;
    const client = createClient(this.deepgramApiKey);

    this.deepgramLive = client.listen.live({
      model: 'nova-2',
      language: 'en-US',
      smart_format: true,
      encoding: 'linear16',
      sample_rate: 16000,
      channels: 1
    });

    this.deepgramLive.on(LiveTranscriptionEvents.Open, () => {
      this._startMicrophoneCapture();
      this.emit('recording-started');
      this.emit('status', 'Deepgram recording started');
      logger.info('Deepgram live transcription connection opened');
      if (global.windowManager) {
        global.windowManager.handleRecordingStarted();
      }
    });

    this.deepgramLive.on(LiveTranscriptionEvents.Transcript, (data) => {
      try {
        const alt = data.channel && data.channel.alternatives && data.channel.alternatives[0];
        const transcript = alt ? alt.transcript : '';
        if (!transcript || !transcript.trim()) {
          return;
        }

        if (data.is_final) {
          this.emit('transcription', transcript.trim());
        } else {
          this.emit('interim-transcription', transcript.trim());
        }
      } catch (error) {
        logger.error('Error handling Deepgram transcript', { error: error.message });
      }
    });

    this.deepgramLive.on(LiveTranscriptionEvents.Error, (error) => {
      logger.error('Deepgram connection error', { error: error.message || error });
      this.emit('error', `Deepgram error: ${error.message || error}`);
      this.stopRecording();
    });

    this.deepgramLive.on(LiveTranscriptionEvents.Close, () => {
      logger.info('Deepgram connection closed');
      if (this.isRecording) {
        this._finalizeStop('Recording stopped');
      }
    });
  }

  _startWhisperRecording() {
    this._cleanup();
    this.isRecording = true;
    this.segmentBuffers = [];
    this.segmentBytes = 0;
    this.transcriptionInFlight = false;
    this.pendingFlush = false;
    this.emit('recording-started');
    this.emit('status', 'Local Whisper recording started');
    this._startMicrophoneCapture();

    const segmentMs = this._getWhisperSegmentMs();
    this.segmentTimer = setInterval(() => {
      this._flushWhisperSegment({ final: false }).catch((error) => {
        logger.error('Whisper segment transcription failed', { error: error.message });
      });
    }, segmentMs);

    if (global.windowManager) {
      global.windowManager.handleRecordingStarted();
    }
  }

  stopRecording() {
    if (!this.isRecording) {
      return;
    }

    this.isRecording = false;
    const sessionDuration = this.sessionStartTime ? Date.now() - this.sessionStartTime : 0;
    logger.info('Stopping speech recognition session', {
      provider: this.provider,
      sessionDuration: `${sessionDuration}ms`
    });

    if (this.provider === 'deepgram') {
      this._stopDeepgramRecording();
      return;
    }

    if (this.provider === 'whisper') {
      this._finalizeWhisperStop();
      return;
    }

    this._finalizeStop('Recording stopped');
  }

  _stopDeepgramRecording() {
    if (this.recording) {
      try {
        this.recording.stop();
      } catch (error) {
        logger.error('Error stopping mic recording', { error: error.message });
      }
      this.recording = null;
    }

    if (this.deepgramLive) {
      try {
        this.deepgramLive.finish();
      } catch (error) {
        logger.error('Error finishing Deepgram connection', { error: error.message });
      }
      this.deepgramLive = null;
    }

    this._finalizeStop('Recording stopped');
  }

  async _finalizeWhisperStop() {
    if (this.segmentTimer) {
      clearInterval(this.segmentTimer);
      this.segmentTimer = null;
    }

    if (this.recording) {
      try {
        this.recording.stop();
      } catch (error) {
        logger.error('Error stopping audio recording', { error: error.message });
      }
      this.recording = null;
    }

    try {
      await this._flushWhisperSegment({ final: true });
    } catch (error) {
      logger.error('Final Whisper transcription failed', { error: error.message });
      this.emit('error', `Whisper transcription failed: ${error.message}`);
    } finally {
      this._finalizeStop('Recording stopped');
    }
  }

  _finalizeStop(statusMessage) {
    this._cleanup();
    this.emit('recording-stopped');
    this.emit('status', statusMessage);
    if (global.windowManager) {
      global.windowManager.handleRecordingStopped();
    }
  }

  _cleanup() {
    if (this.segmentTimer) {
      clearInterval(this.segmentTimer);
      this.segmentTimer = null;
    }

    if (this.deepgramLive) {
      try {
        this.deepgramLive.finish();
      } catch (error) {
        logger.error('Error closing Deepgram connection', { error: error.message });
      }
      this.deepgramLive = null;
    }

    if (this.recording) {
      try {
        this.recording.stop();
      } catch (error) {
        logger.error('Error stopping audio recording', { error: error.message });
      }
      this.recording = null;
    }

    this.segmentBuffers = [];
    this.segmentBytes = 0;
    this.transcriptionInFlight = false;
    this.pendingFlush = false;
    this._audioDataLogged = false;
  }

  async recognizeFromFile(audioFilePath) {
    if (this.provider === 'deepgram') {
      if (!this.deepgramApiKey) {
        throw new Error('Deepgram API key not configured');
      }

      if (!fs.existsSync(audioFilePath)) {
        throw new Error(`Audio file not found: ${audioFilePath}`);
      }

      const { createClient } = deepgramSdk;
      const client = createClient(this.deepgramApiKey);
      const audioBuffer = fs.readFileSync(audioFilePath);

      const { result, error } = await client.listen.prerecorded.transcribeFile(audioBuffer, {
        model: 'nova-2',
        language: 'en-US',
        smart_format: true
      });

      if (error) {
        throw new Error(`Deepgram file transcription error: ${error.message}`);
      }

      const transcript = result &&
        result.results &&
        result.results.channels &&
        result.results.channels[0] &&
        result.results.channels[0].alternatives &&
        result.results.channels[0].alternatives[0] &&
        result.results.channels[0].alternatives[0].transcript;

      return transcript || '';
    }

    if (this.provider === 'whisper') {
      return this._transcribeWhisperFile(audioFilePath);
    }

    throw new Error('Speech service not initialized');
  }

  async testConnection() {
    if (this.provider === 'deepgram') {
      if (!this.deepgramApiKey) {
        return { success: false, message: 'Deepgram API key not configured' };
      }

      try {
        const { createClient } = deepgramSdk;
        const client = createClient(this.deepgramApiKey);
        const { result, error } = await client.manage.getProjects();
        if (error) {
          return { success: false, message: `Deepgram auth failed: ${error.message}` };
        }
        return { success: true, message: 'Deepgram connection test successful' };
      } catch (error) {
        return { success: false, message: error.message };
      }
    }

    if (this.provider === 'whisper') {
      return {
        success: !!this.whisperCommand,
        message: this.whisperCommand ? 'Local Whisper CLI detected' : 'Local Whisper CLI not found'
      };
    }

    return { success: false, message: 'Speech service not initialized' };
  }

  getStatus() {
    return {
      provider: this.provider,
      isRecording: this.isRecording,
      isInitialized: this.provider === 'deepgram' ? !!this.deepgramApiKey : !!this.whisperCommand,
      sessionDuration: this.sessionStartTime ? Date.now() - this.sessionStartTime : 0,
      retryCount: this.retryCount,
      effectiveSettings: {
        speechProvider: this.provider,
        deepgramApiKey: this.deepgramApiKey ? '***' : '',
        whisperCommand: this._getSetting('whisperCommand') || process.env.WHISPER_COMMAND || '',
        whisperModelDir: this._getWhisperModelDir(),
        whisperModel: this._getWhisperModel(),
        whisperLanguage: this._getWhisperLanguage(),
        whisperSegmentMs: String(this._getWhisperSegmentMs())
      },
      config: {
        deepgram: config.get('speech.deepgram') || {},
        whisper: config.get('speech.whisper') || {},
        selectedProvider: this.provider
      }
    };
  }

  isAvailable() {
    if (this.provider === 'deepgram') {
      return !!this.deepgramApiKey && !!this.available;
    }

    if (this.provider === 'whisper') {
      return !!this.whisperCommand && !!this.available;
    }

    return false;
  }

  updateSettings(settings = {}) {
    const speechKeys = ['speechProvider', 'deepgramApiKey', 'whisperCommand', 'whisperModelDir', 'whisperModel', 'whisperLanguage', 'whisperSegmentMs'];
    let changed = false;

    for (const key of speechKeys) {
      if (Object.prototype.hasOwnProperty.call(settings, key)) {
        this.runtimeSettings[key] = settings[key];
        changed = true;
      }
    }

    if (changed) {
      this.initializeClient();
    }

    return this.getStatus();
  }

  _getConfiguredProvider() {
    const provider = String(this._getSetting('speechProvider') || process.env.SPEECH_PROVIDER || '').trim().toLowerCase();

    if (provider === 'deepgram' || provider === 'whisper') {
      return provider;
    }

    const hasDeepgram = !!(this._getSetting('deepgramApiKey') || process.env.DEEPGRAM_API_KEY);

    if (hasDeepgram) {
      return 'deepgram';
    }

    return 'whisper';
  }

  _getWhisperModel() {
    return this._getSetting('whisperModel') || process.env.WHISPER_MODEL || config.get('speech.whisper.model') || 'base';
  }

  _getWhisperModelDir() {
    return this._getSetting('whisperModelDir') || process.env.WHISPER_MODEL_DIR || '';
  }

  _getWhisperLanguage() {
    return this._getSetting('whisperLanguage') || process.env.WHISPER_LANGUAGE || config.get('speech.whisper.language') || 'en';
  }

  _getWhisperSegmentMs() {
    const rawValue = this._getSetting('whisperSegmentMs') || process.env.WHISPER_SEGMENT_MS || config.get('speech.whisper.segmentMs') || 4000;
    const parsed = Number(rawValue);
    return Number.isFinite(parsed) ? Math.max(2000, parsed) : 4000;
  }

  _getSetting(key) {
    const value = this.runtimeSettings[key];
    return value === '' ? null : value;
  }

  _resolveWhisperCommand() {
    const configured = this._getSetting('whisperCommand') || process.env.WHISPER_COMMAND;
    const candidates = [];

    if (configured) {
      candidates.push(...this._expandConfiguredWhisperCandidates(configured));
    }

    candidates.push({ command: 'whisper', baseArgs: [] });
    candidates.push({ command: 'whisper.exe', baseArgs: [] });
    candidates.push({ command: 'py', baseArgs: ['-3', '-m', 'whisper'] });
    candidates.push({ command: 'python3', baseArgs: ['-m', 'whisper'] });
    candidates.push({ command: 'python', baseArgs: ['-m', 'whisper'] });

    for (const candidate of candidates) {
      if (!candidate || !candidate.command) {
        continue;
      }

      const probe = spawnSync(candidate.command, [...candidate.baseArgs, '--help'], {
        encoding: 'utf8',
        timeout: 5000
      });

      const output = `${probe.stdout || ''}\n${probe.stderr || ''}`;
      if (!probe.error && probe.status === 0 && !output.includes('No module named whisper')) {
        return candidate;
      }
    }

    return null;
  }

  _expandConfiguredWhisperCandidates(rawCommand) {
    const parsed = this._parseCommand(rawCommand);
    if (!parsed) {
      return [];
    }

    const candidates = [parsed];
    const resolvedPath = path.resolve(parsed.command);

    if (resolvedPath !== parsed.command) {
      candidates.push({ command: resolvedPath, baseArgs: parsed.baseArgs });
    }

    if (process.platform === 'win32') {
      if (!/\.(exe|cmd|bat)$/i.test(parsed.command)) {
        candidates.push({ command: `${parsed.command}.exe`, baseArgs: parsed.baseArgs });
        candidates.push({ command: `${parsed.command}.cmd`, baseArgs: parsed.baseArgs });
        candidates.push({ command: `${resolvedPath}.exe`, baseArgs: parsed.baseArgs });
        candidates.push({ command: `${resolvedPath}.cmd`, baseArgs: parsed.baseArgs });
      }
    }

    return candidates;
  }

  _parseCommand(rawCommand) {
    const parts = String(rawCommand || '').trim().split(/\s+/).filter(Boolean);
    if (parts.length === 0) {
      return null;
    }

    return {
      command: parts[0],
      baseArgs: parts.slice(1)
    };
  }

  _startMicrophoneCapture() {
    if (recorder && typeof recorder.record === 'function') {
      const available = ['sox', 'rec', 'arecord'].filter(p => {
        const probe = spawnSync(p, ['--help'], { encoding: 'utf8', timeout: 2000 });
        return !probe.error;
      });

      if (available.length > 0) {
        logger.info('Using node-record-lpcm16 for mic capture', { programs: available });
        this._startMicrophoneCaptureWithFallback(available);
        return;
      }
    }

    logger.info('sox/rec/arecord not found — using ffmpeg for mic capture');
    this._startFfmpegCapture();
  }

  _startMicrophoneCaptureWithFallback(programs) {
    const queue = [...programs];

    const tryNextProgram = () => {
      const program = queue.shift();
      if (!program) {
        logger.info('sox/rec/arecord not found — trying ffmpeg capture');
        this._startFfmpegCapture();
        return;
      }

      try {
        this.recording = recorder.record({
          sampleRateHertz: 16000,
          channels: 1,
          threshold: 0,
          verbose: false,
          recordProgram: program,
          silence: '10.0s'
        });

        const stream = this.recording.stream();
        this.audioProgram = program;

        stream.on('error', (error) => {
          logger.error('Audio recording stream error', { error: error.message, program });
          if (this.recording) {
            try {
              this.recording.stop();
            } catch (stopError) {
              logger.error('Error stopping failed recording program', { error: stopError.message });
            }
            this.recording = null;
          }

          if (this.isRecording) {
            tryNextProgram();
          }
        });

        stream.on('data', (chunk) => {
          this._handleAudioChunk(chunk);
        });
      } catch (error) {
        logger.error('Failed to start microphone capture program', { program, error: error.message });
        tryNextProgram();
      }
    };

    tryNextProgram();
  }

  _findFfmpegPath() {
    const candidates = [
      process.env.FFMPEG_PATH,
      process.env.FFMPEG_COMMAND,
      'ffmpeg',
      'ffmpeg.exe'
    ].filter(Boolean);

    for (const candidate of candidates) {
      const probe = spawnSync(candidate, ['-version'], { encoding: 'utf8', timeout: 3000 });
      if (!probe.error && probe.status === 0) {
        return candidate;
      }
    }
    return null;
  }

  _getFfmpegAudioArgs(ffmpegPath) {
    if (process.platform === 'win32') {
      const listResult = spawnSync(ffmpegPath, ['-list_devices', 'true', '-f', 'dshow', '-i', 'dummy'], {
        encoding: 'utf8', timeout: 5000
      });
      const output = `${listResult.stdout || ''}\n${listResult.stderr || ''}`;
      const match = output.match(/"([^"]+)"\s+\(audio\)/);
      const deviceName = match ? match[1] : 'Microphone';
      logger.info('FFmpeg dshow audio device selected', { deviceName });
      return ['-f', 'dshow', '-i', `audio=${deviceName}`];
    }
    if (process.platform === 'darwin') {
      return ['-f', 'avfoundation', '-i', ':0'];
    }
    return ['-f', 'alsa', '-i', 'default'];
  }

  _startFfmpegCapture() {
    const ffmpegPath = this._findFfmpegPath();
    if (!ffmpegPath) {
      this.emit('error', 'No audio capture program found. Install sox (choco install sox) or add FFMPEG_PATH to .env.');
      return;
    }

    try {
      const inputArgs = this._getFfmpegAudioArgs(ffmpegPath);
      const args = [
        ...inputArgs,
        '-acodec', 'pcm_s16le',
        '-ar', '16000',
        '-ac', '1',
        '-f', 's16le',
        '-'
      ];

      logger.info('Starting ffmpeg mic capture', { ffmpegPath, args: args.join(' ') });
      const child = spawn(ffmpegPath, args, { stdio: ['ignore', 'pipe', 'pipe'] });
      this.audioProgram = 'ffmpeg';

      this.recording = {
        stop: () => {
          try { child.kill(); } catch (e) {}
        }
      };

      child.stdout.on('data', (chunk) => {
        this._handleAudioChunk(chunk);
      });

      child.stderr.on('data', () => {});

      child.on('error', (error) => {
        logger.error('FFmpeg capture process error', { error: error.message });
        this.emit('error', `FFmpeg mic capture failed: ${error.message}`);
      });

      child.on('close', (code) => {
        if (this.isRecording) {
          logger.warn('FFmpeg capture stopped unexpectedly', { code });
          this.emit('error', `FFmpeg capture stopped (code ${code})`);
        }
      });
    } catch (error) {
      logger.error('Failed to start ffmpeg capture', { error: error.message });
      this.emit('error', `Failed to start mic capture: ${error.message}`);
    }
  }

  _handleAudioChunk(chunk) {
    if (!chunk || !chunk.length || !this.isRecording) {
      return;
    }

    if (this.provider === 'deepgram' && this.deepgramLive) {
      try {
        this.deepgramLive.send(chunk);
      } catch (error) {
        logger.error('Error sending audio data to Deepgram', { error: error.message });
      }
      return;
    }

    if (this.provider === 'whisper') {
      this.segmentBuffers.push(Buffer.from(chunk));
      this.segmentBytes += chunk.length;
    }
  }

  async _flushWhisperSegment({ final }) {
    if (this.transcriptionInFlight) {
      this.pendingFlush = this.pendingFlush || final;
      return;
    }

    if (!this.segmentBytes) {
      return;
    }

    const audioBuffer = Buffer.concat(this.segmentBuffers, this.segmentBytes);
    this.segmentBuffers = [];
    this.segmentBytes = 0;

    this.transcriptionInFlight = true;

    try {
      const transcript = await this._transcribeWhisperBuffer(audioBuffer);
      if (transcript && transcript.trim()) {
        this.emit('transcription', transcript.trim());
      }
    } finally {
      this.transcriptionInFlight = false;

      if (this.pendingFlush) {
        const shouldRunFinal = this.pendingFlush;
        this.pendingFlush = false;
        await this._flushWhisperSegment({ final: shouldRunFinal });
      }
    }
  }

  async _transcribeWhisperBuffer(audioBuffer) {
    const tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'opencluely-whisper-'));
    const audioFilePath = path.join(tempDir, 'segment.wav');

    try {
      fs.writeFileSync(audioFilePath, this._createWavBuffer(audioBuffer));
      return await this._transcribeWhisperFile(audioFilePath);
    } finally {
      this._removeTempDir(tempDir);
    }
  }

  async _transcribeWhisperFile(audioFilePath) {
    if (!this.whisperCommand) {
      throw new Error('Local Whisper CLI not configured');
    }

    const outputDir = fs.mkdtempSync(path.join(os.tmpdir(), 'opencluely-whisper-out-'));
    const args = [
      ...this.whisperCommand.baseArgs,
      audioFilePath,
      '--model', this._getWhisperModel(),
      '--language', this._getWhisperLanguage(),
      '--task', 'transcribe',
      '--output_format', 'txt',
      '--output_dir', outputDir,
      '--verbose', 'False',
      '--fp16', 'False'
    ];

    if (this._getWhisperModelDir()) {
      args.push('--model_dir', this._getWhisperModelDir());
    }

    try {
      await new Promise((resolve, reject) => {
        const child = spawn(this.whisperCommand.command, args, {
          stdio: ['ignore', 'pipe', 'pipe']
        });

        let stderr = '';
        child.stderr.on('data', (chunk) => {
          stderr += chunk.toString();
        });

        child.on('error', (error) => {
          reject(error);
        });

        child.on('close', (code) => {
          if (code === 0) {
            resolve();
            return;
          }

          reject(new Error(stderr.trim() || `Whisper exited with code ${code}`));
        });
      });

      const transcriptPath = path.join(outputDir, `${path.parse(audioFilePath).name}.txt`);
      if (!fs.existsSync(transcriptPath)) {
        return '';
      }

      return fs.readFileSync(transcriptPath, 'utf8').trim();
    } finally {
      this._removeTempDir(outputDir);
    }
  }

  _createWavBuffer(rawPcmBuffer) {
    const header = Buffer.alloc(44);
    const sampleRate = 16000;
    const channels = 1;
    const bitsPerSample = 16;
    const byteRate = sampleRate * channels * (bitsPerSample / 8);
    const blockAlign = channels * (bitsPerSample / 8);

    header.write('RIFF', 0);
    header.writeUInt32LE(36 + rawPcmBuffer.length, 4);
    header.write('WAVE', 8);
    header.write('fmt ', 12);
    header.writeUInt32LE(16, 16);
    header.writeUInt16LE(1, 20);
    header.writeUInt16LE(channels, 22);
    header.writeUInt32LE(sampleRate, 24);
    header.writeUInt32LE(byteRate, 28);
    header.writeUInt16LE(blockAlign, 32);
    header.writeUInt16LE(bitsPerSample, 34);
    header.write('data', 36);
    header.writeUInt32LE(rawPcmBuffer.length, 40);

    return Buffer.concat([header, rawPcmBuffer]);
  }

  _removeTempDir(tempDir) {
    try {
      fs.rmSync(tempDir, { recursive: true, force: true });
    } catch (error) {
      logger.error('Failed to remove Whisper temp directory', {
        tempDir,
        error: error.message
      });
    }
  }
}

module.exports = new SpeechService();
