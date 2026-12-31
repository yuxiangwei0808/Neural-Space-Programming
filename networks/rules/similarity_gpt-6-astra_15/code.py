def build():
    neurons = []
    synapses = []
    inputs = []

    def unit(kind, bias, tau=0.1):
        index = len(neurons)
        neurons.append({"type": kind, "tau": tau, "bias": bias})
        return index

    def edge(source, destination, weight):
        synapses.append([source, destination, weight])

    def inlet(port, destination, weight):
        inputs.append([port, destination, weight])

    sensors = [[], []]
    inhibitors = [[], []]
    for side in range(2):
        for receptor in range(36):
            excitatory = unit("E", -1.2)
            inhibitory = unit("I", -1.2)
            inlet(36 * side + receptor, excitatory, 4.0)
            inlet(36 * side + receptor, inhibitory, 4.0)
            sensors[side].append(excitatory)
            inhibitors[side].append(inhibitory)

    conditioning = unit("E", -8.0)
    for receptor in range(36):
        coincidence = unit("E", -6.0)
        edge(sensors[0][receptor], coincidence, 4.0)
        edge(sensors[1][receptor], coincidence, 4.0)
        edge(coincidence, conditioning, 2.0)

    flags = []
    flaginhibitors = []
    values = []
    for slot in range(4):
        flag = unit("E", -0.5)
        flaginhibitor = unit("I", -2.0)
        value = unit("E", -0.5)
        edge(flag, flag, 2.0)
        edge(flag, flaginhibitor, 4.0)
        edge(value, value, 2.0)
        flags.append(flag)
        flaginhibitors.append(flaginhibitor)
        values.append(value)

    available = []
    memories = []
    for slot in range(4):
        if slot == 0:
            vacancy = unit("E", 1.0)
        else:
            vacancy = unit("E", -3.0)
            edge(flags[slot - 1], vacancy, 4.0)
        edge(flaginhibitors[slot], vacancy, -4.0)
        available.append(vacancy)
        writing = unit("E", -7.0)
        edge(vacancy, writing, 4.0)
        edge(conditioning, writing, 4.0)
        memory = []
        for receptor in range(36):
            bit = unit("E", -0.5)
            edge(bit, bit, 2.0)
            edge(sensors[0][receptor], bit, 0.45)
            edge(writing, bit, 0.45)
            memory.append(bit)
        memories.append(memory)

    overlaps = [[], []]
    for side in range(2):
        for slot in range(4):
            matches = []
            for receptor in range(36):
                match = unit("E", -6.0)
                edge(memories[slot][receptor], match, 4.0)
                edge(sensors[side][receptor], match, 4.0)
                matches.append(match)
            overlaps[side].append(matches)

    for slot in range(4):
        exact = unit("E", -8.0)
        for receptor in range(36):
            edge(overlaps[0][slot][receptor], exact, 2.0)
        selection = unit("E", -7.0)
        edge(available[slot], selection, 4.0)
        edge(exact, selection, 4.0)
        edge(conditioning, selection, 4.0)
        trace = unit("E", 0.0, 0.5)
        edge(selection, trace, 4.0)
        eligible = unit("E", -1.0)
        edge(trace, eligible, 12.0)
        learning = unit("E", -6.0)
        appetitive = unit("E", -6.0)
        aversive = unit("I", -6.0)
        for target in [learning, appetitive, aversive]:
            edge(eligible, target, 4.0)
        inlet(72, learning, 4.0)
        inlet(73, learning, 4.0)
        inlet(72, appetitive, 4.0)
        inlet(73, aversive, 4.0)
        edge(learning, flags[slot], 4.0)
        edge(appetitive, values[slot], 4.0)
        edge(aversive, values[slot], -4.0)

    near = [[], []]
    nearinhibitors = [[], []]
    broad = [[], []]
    vetoes = [[], []]
    for side in range(2):
        for slot in range(4):
            close = unit("E", -7.0)
            closeinhibitor = unit("I", -7.0)
            distant = unit("E", -3.0)
            veto = unit("I", 1.0)
            for target in [close, closeinhibitor, distant, veto]:
                for receptor in range(36):
                    edge(overlaps[side][slot][receptor], target, 4.0)
                    edge(inhibitors[side][receptor], target, -2.0)
            near[side].append(close)
            nearinhibitors[side].append(closeinhibitor)
            broad[side].append(distant)
            vetoes[side].append(veto)

    confidence = [unit("E", -0.5), unit("E", -0.5)]
    positives = [[], []]
    for side in range(2):
        for slot in range(4):
            ordinary = unit("E", -0.5)
            contextual = unit("E", -6.0)
            edge(near[side][slot], ordinary, 2.0)
            edge(broad[side][slot], contextual, 4.0)
            inlet(74, contextual, 4.0)
            for other in range(4):
                if other != slot:
                    edge(nearinhibitors[side][other], ordinary, -4.0)
                    edge(vetoes[side][other], contextual, -8.0)
            positive = unit("E", -4.5)
            edge(values[slot], positive, 4.0)
            edge(ordinary, positive, 2.0)
            edge(contextual, positive, 2.0)
            edge(ordinary, confidence[side], 2.0)
            edge(contextual, confidence[side], 2.0)
            positives[side].append(positive)

    outputs = [unit("E", -3.5), unit("E", -3.5)]
    for side in range(2):
        edge(confidence[1 - side], outputs[side], 3.0)
        for slot in range(4):
            edge(positives[side][slot], outputs[side], 3.0)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}