// The navigation simulator of nsp/nav/simulator.py, for the browser.
(function (root) {
  const SPEED = .5, HEAD = .4, BEND = .9, TAU_HEAD = .14, STEER = 1.8, TAU_DC = .2, ARENA = 18, SIGMA = 5;
  const HOLD = 22, END = 64, DT = 10, STEPS = END * 1000 / DT;
  const radiusAt = c => SIGMA * Math.sqrt(-2 * Math.log(c));
  const clip = (x, a, b) => x < a ? a : x > b ? b : x;

  function compile(pack, groups) {
    const at = {}, n = pack.cells.length;
    pack.cells.forEach((c, i) => at[c[0]] = i);
    const col = k => Float64Array.from(pack.cells, c => c[k]);
    const net = {n, at, ids: pack.cells.map(c => c[0]), tau: col(1), leak: col(2), theta: col(3), beta: col(4), gain: col(5), bias: col(6),
      chem: pack.chem.map(([a, b, w]) => [at[a], at[b], w]), gap: pack.gap.map(([a, b, w]) => [at[a], at[b], w]), g: {}};
    for (const k in groups) net.g[k] = groups[k].map(i => at[i]);
    net.from = Int32Array.from(net.chem, e => e[0]); net.to = Int32Array.from(net.chem, e => e[1]); net.w = Float64Array.from(net.chem, e => e[2]);
    net.gapSum = new Float64Array(n);
    for (const [a, b, w] of net.gap) { net.gapSum[a] += w; net.gapSum[b] += w; }
    return net;
  }

  // Seeded Gaussian current, one draw per cell of the full table every 50 ms.
  function noise(seed, sd = .5) {
    let a = seed >>> 0;
    const u = () => { a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
    const out = new Float64Array(END * 20 * 302);
    for (let i = 0; i < out.length; i++) out[i] = sd * Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u());
    return out;
  }

  function start(angle, offset) {
    const r = radiusAt(.5), nx = r * Math.cos(angle), ny = r * Math.sin(angle), heading = Math.atan2(-ny, -nx) + offset;
    return {x: nx - HEAD * Math.cos(heading), y: ny - HEAD * Math.sin(heading), heading};
  }

  // episode: {x, y, heading, cues: [[from, to, "high" or "low"]], touches: [[at, "anterior" or "posterior", strength, duration]]}
  function run(net, ep, current, every = 5) {
    const {n, g, gain, beta, theta, leak, bias, tau, gapSum, ids, from, to, w} = net, dt = DT / 1000;
    const v = Float64Array.from(leak), s = new Float64Array(n), drive = new Float64Array(n);
    const ge = new Float64Array(n), gi = new Float64Array(n), gv = new Float64Array(n);
    const frames = Math.ceil(STEPS / every);
    const out = {t: new Float32Array(frames), x: new Float32Array(frames), y: new Float32Array(frames), th: new Float32Array(frames),
      phi: new Float32Array(frames), c: new Float32Array(frames), vel: new Float32Array(frames), s: new Float32Array(frames * n), n, frames};
    let {x, y, heading: th} = ep, phi = 0, dc = 0, prev = .5;
    const mean = k => { let a = 0; for (const i of g[k]) a += s[i]; return a / g[k].length; };
    const on = (ms, a, b) => ms >= Math.round(a * 1000) && ms < Math.round(b * 1000);
    for (let k = 0; k < STEPS; k++) {
      const ms = k * DT, held = ms < HOLD * 1000;
      drive.fill(0);
      const c = held ? .5 : Math.exp(-((x + HEAD * Math.cos(th + phi)) ** 2 + (y + HEAD * Math.sin(th + phi)) ** 2) / (2 * SIGMA * SIGMA));
      dc += dt / TAU_DC * ((c - prev) / dt - dc); prev = c;
      drive[g.salt[0]] = gain[g.salt[0]] * clip(.2 * c + 8 * Math.max(0, dc), 0, 2);
      drive[g.salt[1]] = gain[g.salt[1]] * clip(.2 * (1 - c) + 8 * Math.max(0, -dc), 0, 2);
      for (const i of g.proprio_dorsal) drive[i] = Math.max(0, -phi / BEND) * gain[i];
      for (const i of g.proprio_ventral) drive[i] = Math.max(0, phi / BEND) * gain[i];
      for (const [a, b, name] of ep.cues) if (on(ms, a, b)) { const i = g.cue[name === "high" ? 0 : 1]; drive[i] += gain[i]; }
      for (const [a, site, amp, len] of ep.touches) if (on(ms, a, a + len)) for (const i of g[site === "anterior" ? "ant_touch" : "post_touch"]) drive[i] += amp * gain[i];
      const row = Math.floor(ms / 50) * 302;
      for (let i = 0; i < n; i++) {
        if (current) drive[i] += current[row + ids[i]];
        s[i] = 1 / (1 + Math.exp(-Math.min(30, Math.max(-30, beta[i] * (v[i] - theta[i])))));
      }
      ge.fill(0); gi.fill(0); gv.fill(0);
      for (let e = 0; e < w.length; e++) if (w[e] > 0) ge[to[e]] += s[from[e]] * w[e]; else gi[to[e]] -= s[from[e]] * w[e];
      for (const [a, b, w] of net.gap) { gv[b] += v[a] * w; gv[a] += v[b] * w; }
      for (let i = 0; i < n; i++) {
        const total = 1 + ge[i] + gi[i] + gapSum[i], inf = (leak[i] + bias[i] + drive[i] - 80 * gi[i] + gv[i]) / total;
        v[i] = Math.min(50, Math.max(-110, inf + (v[i] - inf) * Math.exp(-DT * total / tau[i])));
      }
      let vel = 0;
      if (held) phi = 0;
      else {
        vel = SPEED * (mean("motor_fwd") - mean("motor_bwd"));
        phi = clip(phi + dt / TAU_HEAD * (BEND * (mean("motor_dorsal") - mean("motor_ventral")) - phi), -BEND, BEND);
        th += STEER * Math.max(0, vel) / .25 * phi * dt;
        x = clip(x + vel * Math.cos(th) * dt, -ARENA, ARENA);
        y = clip(y + vel * Math.sin(th) * dt, -ARENA, ARENA);
      }
      if (k % every === 0) {
        const f = k / every;
        out.t[f] = ms / 1000; out.x[f] = x; out.y[f] = y; out.th[f] = th; out.phi[f] = phi; out.c[f] = c; out.vel[f] = vel;
        out.s.set(s, f * n);
      }
    }
    return out;
  }
  root.NSP = {compile, noise, start, run, radiusAt, HOLD, END, HEAD};
})(typeof window === "undefined" ? globalThis : window);
