def build():
    neurons = []
    synapses = []
    inputs = []

    def cell(kind, bias=0.0):
        index = len(neurons)
        neurons.append({"type": kind, "tau": 0.1, "bias": bias})
        return index

    def group(kind, bias, count):
        result = []
        for j in range(count):
            result.append(cell(kind, bias))
        return result

    def wire(source, destination, weight):
        synapses.append([source, destination, weight])

    def port(source, destination, weight):
        inputs.append([source, destination, weight])

    sensory = group("E", 0.0, 36)
    counts = []
    for side in range(2):
        counts.append(group("I", 0.0, 36))
        for j in range(36):
            port(36 * side + j, counts[side][j], 12.0)
    present = cell("E")
    reset = cell("I")
    trace = group("E", -1.5, 36)
    for j in range(36):
        port(j, sensory[j], 12.0)
        port(j, present, 1.0)
        port(j, reset, 1.0)
        wire(trace[j], trace[j], 4.0)
        wire(sensory[j], trace[j], 8.0)
        wire(reset, trace[j], -4.0)

    used = group("E", -6.0, 4)
    usedneg = group("I", 0.0, 4)
    selected = group("E", -1.5, 4)
    exact = group("E", -4.0, 4)
    exactneg = group("I", 0.0, 4)
    ready = []
    for i in range(4):
        ready.append(cell("E", 1.0 if i == 0 else 0.0))
    novel = group("E", -1.0, 4)
    drive = group("E", -7.0, 4)
    value = group("E", -1.5, 4)
    valueneg = group("I", 0.0, 4)
    reward = group("E", -7.0, 4)
    punish = group("I", -7.0, 4)
    memory = []

    for i in range(4):
        wire(used[i], used[i], 8.0)
        wire(selected[i], used[i], 4.0)
        port(72, used[i], 4.0)
        port(73, used[i], 4.0)
        wire(used[i], usedneg[i], 4.0)
        wire(usedneg[i], ready[i], -1.0)
        if i > 0:
            wire(used[i - 1], ready[i], 1.0)
        wire(used[i], exact[i], 8.0)
        wire(exact[i], exactneg[i], 4.0)
        wire(ready[i], novel[i], 2.0)
        for j in range(4):
            wire(exactneg[j], novel[i], -2.0)
        wire(exact[i], drive[i], 4.0)
        wire(novel[i], drive[i], 4.0)
        wire(present, drive[i], 4.0)
        wire(selected[i], selected[i], 4.0)
        wire(drive[i], selected[i], 8.0)
        wire(reset, selected[i], -4.0)
        wire(selected[i], reward[i], 4.0)
        wire(selected[i], punish[i], 4.0)
        port(72, reward[i], 4.0)
        port(73, punish[i], 4.0)
        wire(value[i], value[i], 4.0)
        wire(reward[i], value[i], 8.0)
        wire(punish[i], value[i], -8.0)
        wire(value[i], valueneg[i], 4.0)
        memory.append(group("E", -8.0, 36))
        for j in range(36):
            bit = memory[i][j]
            wire(bit, bit, 10.0)
            wire(trace[j], bit, 3.0)
            wire(selected[i], bit, 3.0)
            port(72, bit, 3.0)
            port(73, bit, 3.0)

    missing = []
    for side in range(2):
        missing.append([])
        for i in range(4):
            missing[side].append(group("I", -6.0, 36))
            for j in range(36):
                detector = missing[side][i][j]
                wire(memory[i][j], detector, 12.0)
                port(36 * side + j, detector, -12.0)
                if side == 0:
                    wire(detector, exact[i], -4.0)

    accepted = []
    positive = []
    for side in range(2):
        scores = group("E", 1.5, 4)
        scoreneg = group("I", 0.0, 4)
        for i in range(4):
            wire(scores[i], scoreneg[i], 1.0)
            for j in range(36):
                wire(counts[side][j], scores[i], -1.0 / 12.0)
                wire(missing[side][i][j], scores[i], -1.0 / 6.0)

        firstpos = []
        firstneg = []
        secondpos = []
        secondneg = []
        nearby = []
        for i in range(4):
            best = cell("E", -8.0)
            bestneg = cell("I")
            top = cell("E", -4.0)
            second = cell("E", -1.0)
            close = cell("E", -8.0)
            near = cell("E", -5.0)
            pos = cell("E", -5.0)
            neg = cell("E", -1.0)
            nextpos = cell("E", -5.0)
            nextneg = cell("E", -1.0)
            for j in range(4):
                if i != j:
                    comparison = cell("E", -0.5)
                    wire(scores[i], comparison, 12.0)
                    wire(scoreneg[j], comparison, -12.0)
                    wire(comparison, best, 4.0)
                    wire(comparison, top, 4.0)
            wire(best, bestneg, 4.0)
            wire(top, second, 4.0)
            wire(bestneg, second, -4.0)
            wire(scores[i], close, 12.0)
            wire(best, near, 4.0)
            wire(close, near, 4.0)
            wire(best, pos, 4.0)
            wire(value[i], pos, 4.0)
            wire(best, neg, 4.0)
            wire(valueneg[i], neg, -4.0)
            wire(second, nextpos, 4.0)
            wire(value[i], nextpos, 4.0)
            wire(second, nextneg, 4.0)
            wire(valueneg[i], nextneg, -4.0)
            firstpos.append(pos)
            firstneg.append(neg)
            secondpos.append(nextpos)
            secondneg.append(nextneg)
            nearby.append(near)

        agreepos = cell("E", -8.0)
        agreeneg = cell("E", -8.0)
        port(74, agreepos, 4.0)
        port(74, agreeneg, 4.0)
        for i in range(4):
            wire(firstpos[i], agreepos, 3.0)
            wire(secondpos[i], agreepos, 3.0)
            wire(firstneg[i], agreeneg, 3.0)
            wire(secondneg[i], agreeneg, 3.0)
        accept = cell("E", -1.0)
        for i in range(4):
            wire(nearby[i], accept, 4.0)
        wire(agreepos, accept, 4.0)
        wire/agreeneg if False else 0
        wire(agreeneg, accept, 4.0)
        accepted.append(accept)
        positive.append(firstpos)

    outputs = group("E", -7.0, 2)
    for side in range(2):
        wire(accepted[0], outputs[side], 3.0)
        wire(accepted[1], outputs[side], 3.0)
        for i in range(4):
            wire(positive[side][i], outputs[side], 3.0)
    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}