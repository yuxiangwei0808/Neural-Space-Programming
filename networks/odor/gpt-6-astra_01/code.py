def build():
    neurons = []
    synapses = []
    inputs = []

    def node(kind, bias=0.0):
        index = len(neurons)
        neurons.append({"type": kind, "tau": 0.1, "bias": float(bias)})
        return index

    def edge(source, destination, weight):
        synapses.append([source, destination, float(weight)])

    def port(source, destination, weight):
        inputs.append([source, destination, float(weight)])

    sensory = []
    for side in range(2):
        row = []
        for receptor in range(36):
            cell = node("E")
            port(36 * side + receptor, cell, 12.0)
            row.append(cell)
        sensory.append(row)

    present = node("E")
    clearing = node("I")
    for receptor in range(36):
        port(receptor, present, 2.0)
        port(receptor, clearing, 2.0)

    buffer = []
    for receptor in range(36):
        cell = node("E", -2.0)
        edge(cell, cell, 6.0)
        edge(sensory[0][receptor], cell, 12.0)
        edge(clearing, cell, -6.0)
        buffer.append(cell)

    memories = []
    locks = []
    occupied = []
    occupiedinhibition = []
    values = []
    for slot in range(4):
        lock = node("I", 1.0)
        locks.append(lock)
        row = []
        for receptor in range(36):
            cell = node("E", -2.0)
            edge(cell, cell, 12.0)
            edge(buffer[receptor], cell, 4.0)
            edge(lock, cell, -6.0)
            row.append(cell)
        memories.append(row)
        cell = node("E", -2.0)
        edge(cell, cell, 6.0)
        occupied.append(cell)
        copy = node("I")
        edge(cell, copy, 12.0)
        occupiedinhibition.append(copy)
        value = node("E", -2.0)
        edge(value, value, 6.0)
        values.append(value)

    matches = []
    for slot in range(4):
        mismatch = node("I", 6.0)
        for receptor in range(36):
            conjunction = node("I", -8.0)
            edge(memories[slot][receptor], conjunction, 6.0)
            edge(buffer[receptor], conjunction, 6.0)
            edge(conjunction, mismatch, -1.0)
        match = node("E", 4.0)
        edge(mismatch, match, -8.0)
        matches.append(match)

    familiar = node("I")
    for slot in range(4):
        edge(matches[slot], familiar, 6.0)

    selectors = []
    for slot in range(4):
        if slot == 0:
            available = node("E", 1.0)
        else:
            available = node("E", -2.0)
            edge(occupied[slot - 1], available, 6.0)
        edge(occupiedinhibition[slot], available, -12.0)
        edge(familiar, available, -12.0)
        sampling = node("E", -8.0)
        edge(matches[slot], sampling, 6.0)
        edge(available, sampling, 6.0)
        edge(present, sampling, 6.0)
        selected = node("E", -2.0)
        edge(selected, selected, 6.0)
        edge(sampling, selected, 12.0)
        edge(clearing, selected, -6.0)
        selectors.append(selected)

    for slot in range(4):
        training = node("E", -8.0)
        release = node("I", -8.0)
        positive = node("E", -8.0)
        negative = node("I", -8.0)
        for cell in [training, release, positive, negative]:
            edge(selectors[slot], cell, 6.0)
        for cell in [training, release]:
            port(72, cell, 6.0)
            port(73, cell, 6.0)
        port(72, positive, 6.0)
        port(73, negative, 6.0)
        edge(training, occupied[slot], 8.0)
        edge(release, locks[slot], -12.0)
        edge(positive, values[slot], 12.0)
        edge(negative, values[slot], -12.0)

    distances = []
    distanceinhibition = []
    for side in range(2):
        excitatory = []
        inhibitory = []
        for slot in range(4):
            distance = node("E", 0.5)
            copy = node("I", 0.5)
            excitatory.append(distance)
            inhibitory.append(copy)
            for receptor in range(36):
                conjunction = node("I", -8.0)
                edge(memories[slot][receptor], conjunction, 6.0)
                edge(sensory[side][receptor], conjunction, 6.0)
                for target in [distance, copy]:
                    edge(sensory[side][receptor], target, 1.0 / 12.0)
                    edge(conjunction, target, -1.0 / 6.0)
        distances.append(excitatory)
        distanceinhibition.append(inhibitory)

    outputs = []
    for side in range(2):
        output = node("E")
        outputs.append(output)
        for slot in range(4):
            eligible = node("E", 3.5)
            edge(distanceinhibition[side][slot], eligible, -12.0)
            port(74, eligible, 2.0)
            winner = node("E", -8.0)
            edge(eligible, winner, 2.6)
            for competitor in range(4):
                if competitor != slot:
                    comparison = node("E", -0.25)
                    edge(distances[side][competitor], comparison, 12.0)
                    edge(distanceinhibition[side][slot], comparison, -12.0)
                    edge(comparison, winner, 2.6)
            appetitive = node("E", -8.0)
            edge(winner, appetitive, 6.0)
            edge(values[slot], appetitive, 6.0)
            edge(appetitive, output, 6.0)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}
