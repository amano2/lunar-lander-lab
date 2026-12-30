// Procedural Web Audio synthesizer for rocket thrusters, ignition, touchdown, and crash.
class RocketAudio {
  constructor() {
    this.ctx = null;
    this.muted = false;
    this.noiseGain = null;
    this.filter = null;
  }

  _ensure() {
    if (this.muted) return false;
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) return false;
      this.ctx = new AudioCtx();

      // Continuous filtered white noise for thruster rumble
      const bufSize = this.ctx.sampleRate * 2;
      const buf = this.ctx.createBuffer(1, bufSize, this.ctx.sampleRate);
      const data = buf.getChannelData(0);
      for (let i = 0; i < bufSize; i++) data[i] = Math.random() * 2 - 1;

      const src = this.ctx.createBufferSource();
      src.buffer = buf;
      src.loop = true;

      this.filter = this.ctx.createBiquadFilter();
      this.filter.type = "lowpass";
      this.filter.frequency.value = 340;

      this.noiseGain = this.ctx.createGain();
      this.noiseGain.gain.value = 0.0;

      src.connect(this.filter);
      this.filter.connect(this.noiseGain);
      this.noiseGain.connect(this.ctx.destination);
      src.start();
    }
    if (this.ctx.state === "suspended") this.ctx.resume();
    return true;
  }

  setMuted(muted) {
    this.muted = muted;
    if (this.noiseGain && this.ctx) {
      this.noiseGain.gain.setTargetAtTime(0, this.ctx.currentTime, 0.04);
    }
  }

  beep(freq = 660, duration = 0.09) {
    if (!this._ensure()) return;
    const osc = this.ctx.createOscillator();
    const g = this.ctx.createGain();
    osc.type = "sine";
    osc.frequency.value = freq;
    g.gain.setValueAtTime(0.08, this.ctx.currentTime);
    g.gain.exponentialRampToValueAtTime(0.001, this.ctx.currentTime + duration);
    osc.connect(g);
    g.connect(this.ctx.destination);
    osc.start();
    osc.stop(this.ctx.currentTime + duration);
  }

  setThrust(action) {
    if (!this._ensure() || !this.noiseGain) return;
    const target = action === 2 ? 0.16 : action === 1 || action === 3 ? 0.07 : 0.0;
    const freq = action === 2 ? 420 : 260;
    this.filter.frequency.setTargetAtTime(freq, this.ctx.currentTime, 0.04);
    this.noiseGain.gain.setTargetAtTime(this.muted ? 0 : target, this.ctx.currentTime, 0.04);
  }

  playOutcome(outcome) {
    this.setThrust(0);
    if (outcome === "landed") {
      this.beep(523, 0.12);
      setTimeout(() => this.beep(659, 0.12), 110);
      setTimeout(() => this.beep(784, 0.22), 220);
    } else if (outcome === "crashed") {
      this.beep(140, 0.35);
    } else if (outcome === "timeout") {
      this.beep(440, 0.2);
    }
  }
}

window.rocketAudio = new RocketAudio();
