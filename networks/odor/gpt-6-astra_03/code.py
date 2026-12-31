def build():
    neurons = []
    synapses = []
    inputs = []

    def cell(kind, bias):
        index = len(neurons)
        neurons.append({"type": kind, "tau": 0.1, "bias": bias})
        return index

    def link(source, destination, weight):
        synapses.append([source, destination, weight])

    def port(source, destination, weight):
        inputs.append([source, destination, weight])

    tonic = cell("I", 1.0)
    sensors = []
    for side in range(2):
        row = []
        for receptor in range(36):
            unit = cell("E", -2.0)
            port(36 * side + receptor, unit, 12.0)
            row.append(unit)
        sensors.append(row)

    presence = cell("I", 0.0)
    for receptor in range(36):
        port(receptor, presence, 2.0)

    trace = []
    for receptor in range(36):
        unit = cell("E", -0.5)
        link(unit, unit, 4.0)
        link(sensors[0][receptor], unit, 6.0)
        link(presence, unit, -4.0)
        trace.append(unit)

    memories = []
    occupied = []
    occupiedcopy = []
    for slot in range(4):
        row = []
        for receptor in range(36):
            unit = cell("E", -0.5)
            link(unit, unit, 4.0)
            link(trace[receptor], unit, 2.0)
            row.append(unit)
        memories.append(row)
        unit = cell("E", -0.5)
        link(unit, unit, 2.0)
        occupied.append(unit)
        copy = cell("I", 0.0)
        link(unit, copy, 1.0)
        occupiedcopy.append(copy)

    matches = []
    matchcopies = []
    for slot in range(4):
        coincidence = []
        for receptor in range(36):
            unit = cell("E", -8.0)
            link(memories[slot][receptor], unit, 6.0)
            link(trace[receptor], unit, 6.0)
            coincidence.append(unit)
        positive = cell("E", -8.0)
        negative = cell("I", -8.0)
        link(tonic, positive, -1.0)
        link(tonic, negative, -1.0)
        for unit in coincidence:
            link(unit, positive, 2.0)
            link(unit, negative, 2.0)
        matches.append(positive)
        matchcopies.append(negative)

    empty = []
    for slot in range(4):
        if slot == 0:
            unit = cell("E", 1.0)
        else:
            unit = cell("E", -1.0)
            link(occupied[slot - 1], unit, 2.0)
        link(occupiedcopy[slot], unit, -2.0)
        empty.append(unit)

    candidates = []
    candidatecopies = []
    for slot in range(4):
        positive = cell("E", -1.0)
        negative = cell("I", -1.0)
        for destination in [positive, negative]:
            link(matches[slot], destination, 4.0)
            link(empty[slot], destination, 2.0)
            for source in matchcopies:
                link(source, destination, -2.0)
        candidates.append(positive)
        candidatecopies.append(negative)

    freeze = cell("I", 0.0)
    port(72, freeze, 12.0)
    port(73, freeze, 12.0)
    selection = []
    for slot in range(4):
        setting = cell("E", -3.0)
        clearing = cell("I", 3.0)
        link(candidates[slot], setting, 6.0)
        link(candidatecopies[slot], clearing, -6.0)
        link(freeze, setting, -12.0)
        link(freeze, clearing, -12.0)
        unit = cell("E", -0.5)
        link(unit, unit, 2.0)
        link(setting, unit, 3.0)
        link(clearing, unit, -3.0)
        selection.append(unit)

    values = []
    valuecopies = []
    for slot in range(4):
        writing = cell("E", -8.0)
        writingcopy = cell("I", -8.0)
        for destination in [writing, writingcopy]:
            link(selection[slot], destination, 6.0)
            port(72, destination, 6.0)
            port(73, destination, 6.0)
        link(writing, occupied[slot], 3.0)
        protection = cell("I", 1.0)
        link(writingcopy, protection, -12.0)
        for receptor in range(36):
            link(protection, memories[slot][receptor], -2.0)
        reward = cell("E", -8.0)
        punishment = cell("I", -8.0)
        link(selection[slot], reward, 6.0)
        link(selection[slot], punishment, 6.0)
        port(72, reward, 6.0)
        port(73, punishment, 6.0)
        value = cell("E", -0.5)
        link(value, value, 2.0)
        link(reward, value, 3.0)
        link(punishment, value, -3.0)
        copy = cell("I", 0.0)
        link(value, copy, 1.0)
        values.append(value)
        valuecopies.append(copy)

    outputs = []
    for side in range(2):
        scores = []
        scorecopies = []
        for slot in range(4):
            score = cell("E", 0.0)
            copy = cell("I", 0.0)
            for receptor in range(36):
                unit = cell("E", -8.0)
                link(memories[slot][receptor], unit, 6.0)
                link(sensors[side][receptor], unit, 6.0)
                link(unit, score, 1.0 / 6.0)
                link(unit, copy, 1.0 / 6.0)
            scores.append(score)
            scorecopies.append(copy)

        appetitive = []
        aversive = []
        for slot in range(4):
            winner = cell("E", 1.0)
            for competitor in range(4):
                if competitor != slot:
                    superior = cell("I", -0.5)
                    link(scores[competitor], superior, 12.0)
                    link(scorecopies[slot], superior, -12.0)
                    link(superior, winner, -2.0)
            rejection = cell("I", 3.5)
            for receptor in range(36):
                link(sensors[side][receptor], rejection, 1.0)
            link(scorecopies[slot], rejection, -12.0)
            port(74, rejection, -2.0)

            positive = cell("E", -6.0)
            link(winner, positive, 4.0)
            link(values[slot], positive, 4.0)
            link(rejection, positive, -8.0)
            negative = cell("I", -2.0)
            link(winner, negative, 4.0)
            link(valuecopies[slot], negative, -4.0)
            link(rejection, negative, -8.0)
            appetitive.append(positive)
            aversive.append(negative)

        output = cell("E", 0.0)
        for source in appetitive:
            link(source, output, 2.0)
        for source in aversive:
            link(source, output, -8.0)
        outputs.append(output)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}
