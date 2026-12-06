// The sounds, synthesized with WebAudio (nothing to download): the punches,
// the whoosh, the bell, the crowd, the fanfare.

export class Sound {
  private context: AudioContext | null = null;
  private master: GainNode | null = null;
  private crowd: GainNode | null = null;
  private noise: AudioBuffer | null = null;
  muted = false;

  /** Start the audio (browsers allow it only after a click or a key). */
  unlock(): void {
    if (this.context !== null) {
      void this.context.resume();
      return;
    }
    this.context = new AudioContext();
    this.master = this.context.createGain();
    this.master.gain.value = this.muted ? 0 : 0.8;
    this.master.connect(this.context.destination);
    const length = this.context.sampleRate * 2;
    this.noise = this.context.createBuffer(1, length, this.context.sampleRate);
    const data = this.noise.getChannelData(0);
    for (let i = 0; i < length; i++) {
      data[i] = Math.random() * 2 - 1;
    }
    this.startCrowd();
  }

  toggleMute(): boolean {
    this.muted = !this.muted;
    if (this.master !== null) {
      this.master.gain.value = this.muted ? 0 : 0.8;
    }
    return this.muted;
  }

  private startCrowd(): void {
    const c = this.context!;
    const source = c.createBufferSource();
    source.buffer = this.noise;
    source.loop = true;
    const filter = c.createBiquadFilter();
    filter.type = "bandpass";
    filter.frequency.value = 700;
    filter.Q.value = 0.6;
    this.crowd = c.createGain();
    this.crowd.gain.value = 0.05;
    source.connect(filter).connect(this.crowd).connect(this.master!);
    source.start();
  }

  /** Let the crowd roar for a moment. */
  cheer(strength = 1): void {
    if (this.crowd === null || this.context === null) {
      return;
    }
    const t = this.context.currentTime;
    this.crowd.gain.cancelScheduledValues(t);
    this.crowd.gain.setValueAtTime(this.crowd.gain.value, t);
    this.crowd.gain.linearRampToValueAtTime(0.05 + 0.25 * strength, t + 0.15);
    this.crowd.gain.exponentialRampToValueAtTime(0.05, t + 1.8 + strength);
  }

  private noiseBurst(duration: number, frequency: number, gain: number, type: BiquadFilterType = "lowpass", at = 0): void {
    const c = this.context;
    if (c === null) {
      return;
    }
    const t = c.currentTime + at;
    const source = c.createBufferSource();
    source.buffer = this.noise;
    const filter = c.createBiquadFilter();
    filter.type = type;
    filter.frequency.value = frequency;
    const g = c.createGain();
    g.gain.setValueAtTime(gain, t);
    g.gain.exponentialRampToValueAtTime(0.001, t + duration);
    source.connect(filter).connect(g).connect(this.master!);
    source.start(t, Math.random(), duration + 0.05);
  }

  private tone(frequency: number, duration: number, gain: number, type: OscillatorType = "sine", slideTo?: number, at = 0): void {
    const c = this.context;
    if (c === null) {
      return;
    }
    const t = c.currentTime + at;
    const o = c.createOscillator();
    o.type = type;
    o.frequency.setValueAtTime(frequency, t);
    if (slideTo !== undefined) {
      o.frequency.exponentialRampToValueAtTime(slideTo, t + duration);
    }
    const g = c.createGain();
    g.gain.setValueAtTime(0.0001, t);
    g.gain.exponentialRampToValueAtTime(gain, t + 0.005);
    g.gain.exponentialRampToValueAtTime(0.0001, t + duration);
    o.connect(g).connect(this.master!);
    o.start(t);
    o.stop(t + duration + 0.05);
  }

  whoosh(): void {
    this.noiseBurst(0.18, 1800, 0.25, "bandpass");
  }

  /** A blow landing: a thump and a slap; heavier for a critical one. */
  punch(heavy = false): void {
    this.tone(heavy ? 90 : 120, 0.25, 0.9, "sine", 40);
    this.noiseBurst(0.09, heavy ? 2500 : 3500, 0.7);
    this.noiseBurst(0.3, 300, 0.5);
    this.cheer(heavy ? 0.9 : 0.5);
  }

  /** A blow on the guard. */
  block(): void {
    this.tone(220, 0.12, 0.4, "triangle", 160);
    this.noiseBurst(0.06, 1200, 0.3);
  }

  bell(times = 1): void {
    for (let i = 0; i < times; i++) {
      for (const [f, g] of [
        [880, 0.35],
        [1320, 0.15],
        [2210, 0.1],
        [3160, 0.05],
      ]) {
        this.tone(f, 1.6, g, "sine", undefined, i * 0.35);
      }
    }
  }

  tick(): void {
    this.tone(1500, 0.05, 0.12, "square");
  }

  right(): void {
    this.tone(660, 0.12, 0.2, "triangle");
    this.tone(990, 0.18, 0.2, "triangle", undefined, 0.08);
  }

  wrong(): void {
    this.tone(200, 0.35, 0.25, "sawtooth", 110);
  }

  fanfare(): void {
    [523, 659, 784, 1046].forEach((f, i) => this.tone(f, 0.5, 0.25, "triangle", undefined, i * 0.12));
  }
}
