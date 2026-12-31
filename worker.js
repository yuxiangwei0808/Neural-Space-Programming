importScripts("sim.js");
const nets = {}, noises = {};
let data;
onmessage = ({data: m}) => {
  if (m.data) { data = m.data; return; }
  const net = nets[m.net] ||= NSP.compile(data.nets[m.net], data.groups);
  const run = NSP.run(net, m.episode, noises[m.seed] ||= NSP.noise(m.seed));
  postMessage({key: m.key, slot: m.slot, run}, [run.s.buffer]);
};
