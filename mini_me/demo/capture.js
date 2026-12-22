// Buffer 320 ms of mono PCM on the audio thread. Flush before closing the track.
class JournalCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.samples = new Int16Array(5120);
    this.used = 0;
    this.port.onmessage = () => {
      this.flush();
      this.port.postMessage(null);
      this.done = true;
    };
  }

  flush() {
    if (this.used) this.port.postMessage(this.samples.slice(0, this.used));
    this.used = 0;
  }

  process(inputs) {
    if (this.done) return false;
    const channel = inputs[0]?.[0];
    if (channel) {
      for (const amplitude of channel) {
        this.samples[this.used++] = Math.round(32767 * Math.max(-1, Math.min(1, amplitude)));
        if (this.used === this.samples.length) this.flush();
      }
    }
    return true;
  }
}
registerProcessor("journal-capture", JournalCapture);
