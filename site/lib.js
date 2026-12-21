/* Logic behind the page's interactive parts. No DOM, so it also runs in Node. */
(function (root) {
  "use strict";

  function iou(a, b) {
    const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
    const h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
    if (w <= 0 || h <= 0) return 0;
    const inter = w * h;
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter);
  }

  /* Per-class non-maximum suppression. rows: [label, score, box], highest score first. */
  function nms(rows, minScore, maxIou) {
    const kept = [];
    for (const r of rows) {
      if (r[1] < minScore) continue;
      if (!kept.some(k => k[0] === r[0] && iou(k[2], r[2]) > maxIou)) kept.push(r);
    }
    return kept;
  }

  /* Discrete-event model of streaming/ingest_server.py in front of N detector pods.
     Per stream: one pending frame (newer replaces older), a MAX_FPS limit, one
     Detect call at a time and a deadline. Per pod: one inference at a time.
     Times are in seconds. */
  class IngestSim {
    constructor(p) {
      this.p = Object.assign({ cameras: 4, cameraFps: 15, maxFps: 5, pods: 1, inferS: 0.1, timeoutS: 5 }, p);
      this.t = 0;
      this.events = [];
      this.order = 0;
      this.log = [];              // finished, skipped and timed-out frames, in time order
      this.busy = 0;              // pod-seconds of inference completed
      this.pods = Array.from({ length: this.p.pods }, () => ({ queue: [], job: null }));
      this.streams = Array.from({ length: this.p.cameras }, (_, i) =>
        ({ id: i, seq: 0, pending: null, item: null, state: "idle", nextAllowed: 0, job: null }));
      this.streams.forEach((s, i) => this._at((i / this.p.cameras) / this.p.cameraFps, "frame", s));
    }

    _at(t, kind, ref) {
      const e = { t, n: this.order++, kind, ref };
      let lo = 0, hi = this.events.length;
      while (lo < hi) { const m = (lo + hi) >> 1; if (this.events[m].t <= t) lo = m + 1; else hi = m; }
      this.events.splice(lo, 0, e);
    }

    _emit(kind, s, frame) { this.log.push({ t: this.t, kind, stream: s.id, latency: this.t - frame.received }); }

    advance(until) {
      while (this.events.length && this.events[0].t <= until) {
        const e = this.events.shift();
        this.t = e.t;
        this["_" + e.kind](e.ref);
      }
      this.t = until;
    }

    _frame(s) {
      const frame = { seq: s.seq++, received: this.t };
      if (s.pending) this._emit("skipped", s, s.pending);
      s.pending = frame;
      if (s.state === "idle") this._take(s);
      this._at(this.t + 1 / this.p.cameraFps, "frame", s);
    }

    _take(s) {
      if (!s.pending) { s.state = "idle"; return; }
      s.item = s.pending;
      s.pending = null;
      if (s.nextAllowed > this.t) { s.state = "rate"; this._at(s.nextAllowed, "send", s); } else this._send(s);
    }

    _send(s) {
      if (s.pending) { this._emit("skipped", s, s.item); s.item = s.pending; s.pending = null; }
      s.nextAllowed = this.t + 1 / this.p.maxFps;
      s.state = "waiting";
      const load = p => p.queue.length + (p.job ? 1 : 0);
      const pod = this.pods.reduce((a, b) => (load(b) < load(a) ? b : a));
      const job = { stream: s, frame: s.item, pod, live: true, started: null };
      s.job = job;
      this._at(this.t + this.p.timeoutS, "timeout", job);
      pod.queue.push(job);
      this._start(pod);
    }

    _start(pod) {
      if (pod.job || !pod.queue.length) return;
      pod.job = pod.queue.shift();
      pod.job.started = this.t;
      pod.job.stream.state = "running";
      this._at(this.t + this.p.inferS, "done", pod);
    }

    _done(pod) {
      const job = pod.job;
      pod.job = null;
      this.busy += this.p.inferS;
      if (job.live) {
        job.live = false;
        this._emit("detected", job.stream, job.frame);
        this._take(job.stream);
      }
      this._start(pod);
    }

    /* The server closes the stream with UNAVAILABLE; the camera reconnects at once. */
    _timeout(job) {
      if (!job.live) return;
      job.live = false;
      job.pod.queue = job.pod.queue.filter(j => j !== job);
      const s = job.stream;
      this._emit("timeout", s, job.frame);
      if (s.pending) { this._emit("skipped", s, s.pending); s.pending = null; }
      s.nextAllowed = 0;
      this._take(s);
    }

    busyShare() {
      const running = this.pods.reduce((a, p) => a + (p.job ? this.t - p.job.started : 0), 0);
      return this.t ? (this.busy + running) / (this.t * this.pods.length) : 0;
    }
  }

  const api = { iou, nms, IngestSim };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.SentinelLib = api;
})(this);
