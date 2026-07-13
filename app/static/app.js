function voiceStudio(config = {}) {
  const profiles = config.profiles || [];
  const defaultProfileId = config.defaultProfileId || (profiles[0] && profiles[0].id) || 'vas_default';
  const defaultProfile = profiles.find(p => p.id === defaultProfileId) || profiles[0] || { settings: {} };
  const baseSettings = Object.assign({
    emotion: 'none',
    style: 'none',
    prosody_expressive: 'none',
    prosody_speed: 'none',
    prosody_pitch: 'none',
    freeform_tokens: '',
    temperature: 0.55,
    max_new_tokens: 2048,
    candidate_count: 1,
  }, defaultProfile.settings || {});

  return {
    tab: 'speech',
    profiles,
    languages: ['English','Chinese','Japanese','Korean','German','French','Russian','Portuguese','Spanish','Italian','Hindi','Malay','Indonesian','Thai','Vietnamese'],
    profileRecorder: null,
    profileRecordingChunks: [],
    profileRecordingStream: null,
    newProfile: {
      name: '',
      description: '',
      reference_text: '',
      recording: false,
      saving: false,
      audio_blob: null,
      audio_url: '',
      status: 'Record 10–30 seconds of clean speech.',
    },
    speech: {
      profile_id: defaultProfileId,
      script: `Good morning everyone. Today we're announcing something we've been working on for a long time. This is a moment we've been building toward, and I couldn't be more excited to share it with all of you.`,
      preset: 'custom',
      emotion: baseSettings.emotion,
      style: baseSettings.style,
      prosody_expressive: baseSettings.prosody_expressive,
      prosody_speed: baseSettings.prosody_speed,
      prosody_pitch: baseSettings.prosody_pitch,
      freeform_tokens: baseSettings.freeform_tokens,
      temperature: baseSettings.temperature,
      max_new_tokens: baseSettings.max_new_tokens,
      candidate_count: baseSettings.candidate_count,
      loading: false,
      results: [],
      log: '',
      final_prompt: '',
      use_final_prompt_override: false,
    },
    dub: {
      job_id: '',
      asr_mode: 'manual',
      source_language: 'Auto',
      target_language: 'Chinese',
      target_script: '',
      loading: false,
      status: 'Upload media and prepare a job.',
      audio_url: '',
      log: '',
      final_prompt: '',
      use_final_prompt_override: false,
    },
    song: {
      source_language: 'Auto',
      target_language: 'English',
      workflow_level: 'Fast proof',
      lyrics_notes: '',
      phrase_timing_csv: `id,start,end,beats,original,translation,status\nhook_1,12.20,15.80,8,"Example lyric line","Example translation",draft\nverse_1,16.00,19.50,8,"Another line here","Another translation",draft`,
      loading: false,
      status: 'Create a song dub workspace.',
      plan: ''
    },
    init() {
      this.syncFinalPrompt();
      ['script','emotion','style','prosody_expressive','prosody_speed','prosody_pitch','freeform_tokens'].forEach(k => {
        this.$watch(`speech.${k}`, () => this.syncFinalPrompt());
      });
    },
    tabClass(name) {
      return this.tab === name ? 'rounded-xl bg-neutral-900 px-3 py-2 text-white' : 'rounded-xl px-3 py-2 text-neutral-600 hover:bg-neutral-100';
    },
    selectedProfile() {
      return this.profiles.find(p => p.id === this.speech.profile_id) || this.profiles[0] || null;
    },
    previewSelectedProfile() {
      // Selection alone does not overwrite edited settings. Use Apply profile explicitly.
    },
    applySelectedProfile() {
      const p = this.selectedProfile();
      if (!p || !p.settings) return;
      Object.assign(this.speech, {
        emotion: p.settings.emotion || 'none',
        style: p.settings.style || 'none',
        prosody_expressive: p.settings.prosody_expressive || 'none',
        prosody_speed: p.settings.prosody_speed || 'none',
        prosody_pitch: p.settings.prosody_pitch || 'none',
        freeform_tokens: p.settings.freeform_tokens || '',
        temperature: Number(p.settings.temperature ?? 0.55),
        max_new_tokens: Number(p.settings.max_new_tokens ?? 2048),
        candidate_count: Number(p.settings.candidate_count ?? 1),
      });
      this.speech.use_final_prompt_override = false;
      this.syncFinalPrompt();
    },
    async startProfileRecording() {
      if (!navigator.mediaDevices || !window.MediaRecorder) {
        alert('Audio recording is not supported in this browser. Try Chrome/Safari over HTTPS.');
        return;
      }
      try {
        this.profileRecordingStream = await navigator.mediaDevices.getUserMedia({ audio: true });
        this.profileRecordingChunks = [];
        const preferred = ['audio/webm;codecs=opus', 'audio/ogg;codecs=opus', 'audio/mp4'];
        const mimeType = preferred.find(t => MediaRecorder.isTypeSupported(t)) || '';
        this.profileRecorder = new MediaRecorder(this.profileRecordingStream, mimeType ? { mimeType } : undefined);
        this.profileRecorder.ondataavailable = (event) => {
          if (event.data && event.data.size) this.profileRecordingChunks.push(event.data);
        };
        this.profileRecorder.onstop = () => {
          const type = this.profileRecorder?.mimeType || 'audio/webm';
          const blob = new Blob(this.profileRecordingChunks, { type });
          if (this.newProfile.audio_url) URL.revokeObjectURL(this.newProfile.audio_url);
          this.newProfile.audio_blob = blob;
          this.newProfile.audio_url = URL.createObjectURL(blob);
          this.newProfile.status = `Recorded ${(blob.size / 1024).toFixed(1)} KB. Preview, then save.`;
          this.profileRecordingStream?.getTracks?.().forEach(t => t.stop());
          this.profileRecordingStream = null;
        };
        this.profileRecorder.start();
        this.newProfile.recording = true;
        this.newProfile.status = 'Recording… speak naturally for 10–30 seconds.';
      } catch (e) {
        this.newProfile.status = String(e);
      }
    },
    stopProfileRecording() {
      if (this.profileRecorder && this.profileRecorder.state !== 'inactive') {
        this.profileRecorder.stop();
      }
      this.newProfile.recording = false;
    },
    async createProfileFromRecording() {
      const p = this.newProfile;
      if (!p.name.trim()) { alert('Add a profile name first.'); return; }
      if (!p.reference_text.trim()) { alert('Type the words spoken in the recording.'); return; }
      if (!p.audio_blob) { alert('Record audio first.'); return; }
      p.saving = true;
      p.status = 'Processing recorded audio…';
      try {
        const ext = (p.audio_blob.type.includes('ogg') && 'ogg') || (p.audio_blob.type.includes('mp4') && 'm4a') || 'webm';
        const fd = new FormData();
        fd.append('name', p.name.trim());
        fd.append('description', p.description.trim() || 'Recorded in Voice Studio.');
        fd.append('reference_text', p.reference_text.trim());
        fd.append('audio', p.audio_blob, `recording.${ext}`);
        const r = await fetch('/api/voice/profiles', { method: 'POST', body: fd });
        const data = await r.json();
        if (!r.ok) throw new Error(data.detail || 'profile creation failed');
        this.profiles.push(data.profile);
        this.speech.profile_id = data.profile.id;
        this.applySelectedProfile();
        p.status = `Saved ${data.profile.name}. Selected it for testing.`;
        p.name = '';
        p.description = '';
        p.reference_text = '';
        p.audio_blob = null;
        if (p.audio_url) URL.revokeObjectURL(p.audio_url);
        p.audio_url = '';
      } catch (e) {
        p.status = String(e);
      } finally {
        p.saving = false;
      }
    },
    prefix() {
      const s = this.speech;
      let p = '';
      if (s.emotion && s.emotion !== 'none') p += `<|emotion:${s.emotion}|>`;
      if (s.style && s.style !== 'none') p += `<|style:${s.style}|>`;
      if (s.prosody_expressive && s.prosody_expressive !== 'none') p += `<|prosody:${s.prosody_expressive}|>`;
      if (s.prosody_speed && s.prosody_speed !== 'none') p += `<|prosody:${s.prosody_speed}|>`;
      if (s.prosody_pitch && s.prosody_pitch !== 'none') p += `<|prosody:${s.prosody_pitch}|>`;
      if (s.freeform_tokens && s.freeform_tokens.trim()) p += s.freeform_tokens.trim();
      return p;
    },
    syncFinalPrompt() {
      if (!this.speech.use_final_prompt_override) this.speech.final_prompt = this.prefix() + this.speech.script;
    },
    onFinalPromptEdit() {
      const generated = this.prefix() + this.speech.script;
      if (this.speech.final_prompt !== generated) this.speech.use_final_prompt_override = true;
    },
    enableFinalPromptOverride() { this.speech.use_final_prompt_override = true; },
    resetFinalPromptOverride() { this.speech.use_final_prompt_override = false; this.syncFinalPrompt(); },
    insertPauseToken(val) { this.insertAtCursor(`<|prosody:${val}|>`); },
    insertSfxToken(val, onomatopoeia) { this.insertAtCursor(`<|sfx:${val}|>${onomatopoeia} `); },
    insertAtCursor(text) {
      const textarea = this.$refs.scriptTextarea;
      if (!textarea) return;
      const start = textarea.selectionStart;
      const end = textarea.selectionEnd;
      this.speech.script = this.speech.script.substring(0, start) + text + this.speech.script.substring(end);
      this.$nextTick(() => {
        textarea.selectionStart = textarea.selectionEnd = start + text.length;
        textarea.focus();
      });
    },
    async generateSpeech() {
      const s = this.speech;
      s.loading = true;
      s.log = 'Generating…';
      s.results = [];
      try {
        const fd = new FormData();
        ['profile_id','script','emotion','style','prosody_expressive','prosody_speed','prosody_pitch','freeform_tokens','temperature','max_new_tokens','candidate_count','preset'].forEach(k => fd.append(k, s[k]));
        fd.append('use_final_prompt_override', s.use_final_prompt_override ? '1' : '0');
        if (s.use_final_prompt_override) fd.append('final_prompt', s.final_prompt);
        const r = await fetch('/api/speech/generate', { method: 'POST', body: fd });
        const data = await r.json();
        if (!r.ok) throw new Error(data.detail || 'generation failed');
        s.results = data.candidates || [];
        s.log = JSON.stringify({
          job_id: data.job_id,
          profile: data.profile_name || data.profile_id,
          prefix: data.prefix,
          final_prompt_override: data.final_prompt_override || false,
          candidates: s.results.map(c => ({ id: c.candidate_id, ok: c.success, temp: c.temperature, error: c.error }))
        }, null, 2);
      } catch (e) {
        s.log = String(e);
      } finally {
        s.loading = false;
      }
    },
    async prepareDub() {
      const file = this.$refs.dubFile.files[0];
      if (!file) { alert('Upload a file first'); return; }
      const d = this.dub;
      d.loading = true; d.status = 'Preparing…'; d.log = '';
      try {
        const fd = new FormData();
        fd.append('file', file);
        fd.append('source_language', d.source_language);
        fd.append('target_language', d.target_language);
        fd.append('asr_mode', d.asr_mode);
        const r = await fetch('/api/dub/prepare', { method: 'POST', body: fd });
        const data = await r.json();
        if (!r.ok) throw new Error(data.detail || 'prepare failed');
        d.job_id = data.job_id;
        d.target_script = data.transcript || '';
        d.status = `Prepared job ${data.job_id}. Edit target script, then generate.`;
        d.log = JSON.stringify(data, null, 2);
      } catch (e) { d.status = String(e); }
      finally { d.loading = false; }
    },
    async generateDub() {
      const d = this.dub;
      d.loading = true; d.status = 'Generating dub…';
      try {
        const fd = new FormData();
        fd.append('job_id', d.job_id);
        fd.append('target_script', d.target_script);
        fd.append('temperature', this.speech.temperature);
        fd.append('max_new_tokens', this.speech.max_new_tokens);
        ['emotion','style','prosody_expressive','prosody_speed','prosody_pitch','freeform_tokens'].forEach(k => fd.append(k, this.speech[k]));
        const r = await fetch('/api/dub/generate', { method: 'POST', body: fd });
        const data = await r.json();
        if (!r.ok) throw new Error(data.detail || 'dub failed');
        d.audio_url = data.mp3_url || data.wav_url || '';
        d.status = data.success ? `Done: ${data.elapsed_s?.toFixed?.(1) || data.elapsed_s}s` : `Failed: ${data.error}`;
        d.log = JSON.stringify(data, null, 2);
      } catch(e) { d.status = String(e); }
      finally { d.loading = false; }
    },
    async createSongDub() {
      const file = this.$refs.songFile.files[0];
      if (!file) { alert('Upload a song/audio file first'); return; }
      const s = this.song;
      s.loading = true; s.status = 'Creating workspace…';
      try {
        const fd = new FormData();
        fd.append('file', file);
        ['source_language','target_language','lyrics_notes','phrase_timing_csv','workflow_level'].forEach(k => fd.append(k, s[k]));
        const r = await fetch('/api/song-dub/create', { method: 'POST', body: fd });
        const data = await r.json();
        if (!r.ok) throw new Error(data.detail || 'song dub failed');
        s.status = `${data.message} Job: ${data.job_id}`;
        s.plan = data.plan;
      } catch(e) { s.status = String(e); }
      finally { s.loading = false; }
    }
  };
}
