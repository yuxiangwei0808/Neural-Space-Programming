def build():
    neurons = []
    synapses = []
    inputs = []

    def cell(kind, bias):
        index = len(neurons)
        neurons.append({"type": kind, "tau": 0.1, "bias": bias})
        return index

    def edge(source, destination, weight):
        synapses.append([source, destination, weight])

    def inlet(port, destination, weight):
        inputs.append([port, destination, weight])

    presence = cell("E", 0.0)
    resets = [cell("I", 0.0), cell("I", 0.0)]
    working = []
    for side in range(2):
        row = []
        for receptor in range(36):
            port = 36 * side + receptor
            inlet(port, resets[side], 1.0)
            if side == 0:
                inlet(port, presence, 1.0)
            sensor = cell("E", 0.0)
            inlet(port, sensor, 2.0)
            memory = cell("E", -0.5)
            edge(memory, memory, 2.0)
            edge(sensor, memory, 6.0)
            edge(resets[side], memory, -3.0)
            row.append(memory)
        working.append(row)

    patterns = []
    for slot in range(4):
        row = []
        for receptor in range(36):
            memory = cell("E", -0.5)
            edge(memory, memory, 2.0)
            row.append(memory)
        patterns.append(row)

    occupied = []
    snapshots = []
    snapshotCopies = []
    writers = []
    for slot in range(4):
        used = cell("E", -0.5)
        edge(used, used, 2.0)
        occupied.append(used)
        sample = cell("E", -7.0)
        edge(used, sample, 4.0)
        edge(presence, sample, 4.0)
        snapshot = cell("E", -0.5)
        edge(snapshot, snapshot, 2.0)
        edge(sample, snapshot, 6.0)
        snapshots.append(snapshot)
        copy = cell("I", 0.0)
        edge(snapshot, copy, 1.0)
        snapshotCopies.append(copy)
        if slot == 0:
            writer = cell("E", -2.0)
        else:
            writer = cell("E", -6.0)
        writers.append(writer)
        inlet(72, writer, 4.0)
        inlet(73, writer, 4.0)
        edge(copy, writer, -4.0)
        if slot > 0:
            edge(snapshots[slot - 1], writer, 4.0)
        edge(writer, used, 6.0)

    for slot in range(4):
        for receptor in range(36):
            writeBit = cell("E", -7.0)
            edge(working[0][receptor], writeBit, 4.0)
            edge(writers[slot], writeBit, 4.0)
            edge(writeBit, patterns[slot][receptor], 6.0)

    counts = []
    overlap = []
    overlapCopies = []
    for side in range(2):
        count = cell("I", 0.0)
        counts.append(count)
        for receptor in range(36):
            edge(working[side][receptor], count, 1.0 / 12.0)
        scores = []
        copies = []
        for slot in range(4):
            score = cell("E", 0.0)
            copy = cell("I", 0.0)
            scores.append(score)
            copies.append(copy)
            for receptor in range(36):
                match = cell("E", -7.0)
                edge(working[side][receptor], match, 4.0)
                edge(patterns[slot][receptor], match, 4.0)
                edge(match, score, 1.0 / 6.0)
                edge(match, copy, 1.0 / 6.0)
        overlap.append(scores)
        overlapCopies.append(copies)

    close = []
    broad = []
    neighbors = []
    for side in range(2):
        closeRow = []
        broadRow = []
        neighborRow = []
        for slot in range(4):
            near = cell("E", -2.5)
            wide = cell("E", -0.5)
            neighbor = cell("I", 1.0)
            closeRow.append(near)
            broadRow.append(wide)
            neighborRow.append(neighbor)
            for destination in [near, wide, neighbor]:
                edge(overlap[side][slot], destination, 12.0)
                edge(counts[side], destination, -12.0)
        close.append(closeRow)
        broad.append(broadRow)
        neighbors.append(neighborRow)

    values = []
    for slot in range(4):
        exact = cell("E", -4.5)
        edge(overlap[0][slot], exact, 12.0)
        edge(counts[0], exact, -12.0)
        selected = cell("E", 0.0)
        edge(exact, selected, 2.0)
        edge(writers[slot], selected, 2.0)
        reward = cell("E", -6.0)
        punishment = cell("I", -6.0)
        edge(selected, reward, 4.0)
        edge(selected, punishment, 4.0)
        inlet(72, reward, 4.0)
        inlet(73, punishment, 4.0)
        value = cell("E", -0.5)
        edge(value, value, 2.0)
        edge(reward, value, 6.0)
        edge(punishment, value, -6.0)
        values.append(value)

    valid = []
    appetitive = []
    for side in range(2):
        accepted = cell("E", 0.0)
        valid.append(accepted)
        appRow = []
        for slot in range(4):
            unique = cell("E", 1.0)
            for rival in range(4):
                if rival != slot:
                    comparison = cell("I", 0.5)
                    edge(overlap[side][rival], comparison, 12.0)
                    edge(overlapCopies[side][slot], comparison, -12.0)
                    edge(comparison, unique, -4.0)
            ordinary = cell("E", -6.0)
            edge(close[side][slot], ordinary, 4.0)
            edge(unique, ordinary, 4.0)
            extended = cell("E", -6.0)
            edge(broad[side][slot], extended, 4.0)
            inlet(74, extended, 4.0)
            for rival in range(4):
                if rival != slot:
                    edge(neighbors[side][rival], extended, -12.0)
            edge(ordinary, accepted, 1.0)
            edge(extended, accepted, 1.0)
            positive = cell("E", -6.0)
            edge(unique, positive, 4.0)
            edge(values[slot], positive, 4.0)
            appRow.append(positive)
        appetitive.append(appRow)

    outputs = []
    for side in range(2):
        output = cell("E", -8.0)
        outputs.append(output)
        edge(valid[0], output, 4.0)
        edge(valid[1], output, 4.0)
        for slot in range(4):
            edge(appetitive[side][slot], output, 1.0)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}