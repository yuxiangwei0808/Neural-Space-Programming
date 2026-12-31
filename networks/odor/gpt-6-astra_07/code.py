def build():
    n = []
    s = []
    u = []
    def neuron(kind, tau, bias):
        n.append({"type": kind, "tau": tau, "bias": bias})
        return len(n) - 1
    def syn(a, b, w):
        s.append([a, b, w])
    def inp(p, b, w):
        u.append([p, b, w])

    eligibility = []
    for j in range(36):
        a = neuron("E", 1.0, 0.0)
        eligibility.append(a)
        inp(j, a, 2.0)

    sensory = []
    for side in range(2):
        group = []
        for j in range(36):
            a = neuron("E", 0.1, 0.0)
            group.append(a)
            inp(36 * side + j, a, 2.0)
        sensory.append(group)

    write = []
    pending = []
    committed = []
    occupied = []
    for i in range(4):
        bias = -8.0
        if i == 0:
            bias = 0.0
        write.append(neuron("E", 0.1, bias))
        pending.append(neuron("E", 0.1, -8.0))
        committed.append(neuron("E", 0.1, -8.0))
        occupied.append(neuron("I", 0.1, 0.0))
    for i in range(4):
        for p in range(72, 74):
            inp(p, write[i], 6.0)
            inp(p, committed[i], -12.0)
        syn(write[i], pending[i], 12.0)
        syn(pending[i], pending[i], 12.0)
        syn(pending[i], committed[i], 12.0)
        syn(committed[i], committed[i], 12.0)
        syn(committed[i], occupied[i], 1.0)
        syn(occupied[i], write[i], -12.0)
        if i > 0:
            syn(committed[i - 1], write[i], 6.0)

    memory = []
    for i in range(4):
        group = []
        for j in range(36):
            a = neuron("E", 0.1, -8.0)
            group.append(a)
            syn(a, a, 12.0)
            syn(eligibility[j], a, 8.0)
            syn(write[i], a, 6.5)
        memory.append(group)

    value = []
    exact = []
    for i in range(4):
        v = neuron("E", 0.1, -0.5)
        reward = neuron("E", 0.1, -8.0)
        punishment = neuron("I", 0.1, -8.0)
        detector = neuron("E", 0.1, -5.0)
        trace = neuron("E", 1.0, 0.0)
        recognition = neuron("E", 0.1, -1.8)
        value.append(v)
        exact.append(detector)
        syn(v, v, 2.0)
        inp(72, reward, 6.0)
        inp(73, punishment, 6.0)
        syn(write[i], reward, 6.0)
        syn(write[i], punishment, 6.0)
        syn(recognition, reward, 6.0)
        syn(recognition, punishment, 6.0)
        syn(reward, v, 6.0)
        syn(punishment, v, -6.0)
        syn(detector, trace, 1.0)
        syn(trace, recognition, 12.0)

    distance = []
    inhibition = []
    for side in range(2):
        distances = []
        copies = []
        for i in range(4):
            aggregate = neuron("I", 0.1, 0.0)
            d = neuron("E", 0.1, 0.375)
            copy = neuron("I", 0.1, 0.0)
            distances.append(d)
            copies.append(copy)
            syn(aggregate, d, -0.75)
            syn(d, copy, 1.0)
            for j in range(36):
                syn(sensory[side][j], d, 0.0625)
                overlap = neuron("E", 0.1, -8.0)
                inp(36 * side + j, overlap, 6.0)
                syn(memory[i][j], overlap, 6.0)
                syn(overlap, aggregate, 1.0 / 6.0)
                if side == 0:
                    syn(overlap, exact[i], 1.0)
        distance.append(distances)
        inhibition.append(copies)

    outputs = []
    for side in range(2):
        output = neuron("E", 0.1, 0.0)
        outputs.append(output)
        for i in range(4):
            winner = neuron("E", 0.1, -2.0)
            confidence = neuron("E", 0.1, 2.75)
            preference = neuron("E", 0.1, -2.0)
            syn(inhibition[side][i], confidence, -12.0)
            inp(74, confidence, 1.5)
            syn(winner, preference, 1.0)
            syn(confidence, preference, 1.0)
            syn(value[i], preference, 1.0)
            syn(preference, output, 1.0)
            for j in range(4):
                if j != i:
                    comparison = neuron("E", 0.1, -0.25)
                    syn(distance[side][j], comparison, 12.0)
                    syn(inhibition[side][i], comparison, -12.0)
                    syn(comparison, winner, 1.0)

    return {"neurons": n, "synapses": s, "inputs": u, "outputs": outputs}
