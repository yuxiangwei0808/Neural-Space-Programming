def build():
    neurons = []
    synapses = []
    inputs = []

    def cell(kind, bias):
        neurons.append({"type": kind, "tau": 0.1, "bias": bias})
        return len(neurons) - 1

    def link(source, destination, weight):
        synapses.append([source, destination, weight])

    def port(source, destination, weight):
        inputs.append([source, destination, weight])

    def latch(bias, weight):
        result = cell("E", bias)
        link(result, result, weight)
        return result

    sensors = []
    for receptor in range(72):
        sensor = cell("E", -8.0)
        port(receptor, sensor, 12.0)
        sensors.append(sensor)

    cue = cell("E", 0.0)
    cueInhibition = cell("I", 0.0)
    for receptor in range(36):
        port(receptor, cue, 3.0)
        port(receptor, cueInhibition, 3.0)

    traces = []
    for receptor in range(36):
        trace = latch(-0.5, 2.0)
        link(sensors[receptor], trace, 6.0)
        link(cueInhibition, trace, -3.0)
        traces.append(trace)

    occupied = []
    occupiedInhibition = []
    selections = []
    memories = []
    values = []
    for slot in range(4):
        occupancy = latch(-0.5, 2.0)
        occupancyCopy = cell("I", 0.0)
        link(occupancy, occupancyCopy, 1.0)
        occupied.append(occupancy)
        occupiedInhibition.append(occupancyCopy)

        selection = latch(-0.5, 2.0)
        link(cueInhibition, selection, -3.0)
        selections.append(selection)

        write = cell("E", -8.0)
        link(selection, write, 6.0)
        port(72, write, 6.0)
        port(73, write, 6.0)
        link(write, occupancy, 6.0)

        reward = cell("E", -8.0)
        punishment = cell("I", -8.0)
        link(selection, reward, 6.0)
        link(selection, punishment, 6.0)
        port(72, reward, 6.0)
        port(73, punishment, 6.0)
        value = latch(-0.5, 2.0)
        link(reward, value, 6.0)
        link(punishment, value, -6.0)
        values.append(value)

        memory = []
        for receptor in range(36):
            bit = latch(-2.0, 4.0)
            link(traces[receptor], bit, 1.5)
            link(write, bit, 1.5)
            memory.append(bit)
        memories.append(memory)

    counts = []
    matches = []
    matchInhibition = []
    for side in range(2):
        count = cell("I", 0.0)
        counts.append(count)
        for receptor in range(36):
            link(sensors[36 * side + receptor], count, 1.0 / 12.0)
        sideMatches = []
        sideInhibition = []
        for slot in range(4):
            intersections = []
            inhibitoryIntersections = []
            for receptor in range(36):
                intersection = cell("E", -8.0)
                link(sensors[36 * side + receptor], intersection, 6.0)
                link(memories[slot][receptor], intersection, 6.0)
                inhibitoryIntersection = cell("I", 0.0)
                link(intersection, inhibitoryIntersection, 1.0)
                intersections.append(intersection)
                inhibitoryIntersections.append(inhibitoryIntersection)
            sideMatches.append(intersections)
            sideInhibition.append(inhibitoryIntersections)
        matches.append(sideMatches)
        matchInhibition.append(sideInhibition)

    exactMatches = []
    known = cell("I", 0.0)
    for slot in range(4):
        exact = cell("E", -8.0)
        for receptor in range(36):
            link(matches[0][slot][receptor], exact, 1.6)
        link(exact, known, 4.0)
        exactMatches.append(exact)

    for slot in range(4):
        strength = 4.0
        if slot == 3:
            strength = 3.0
        available = cell("E", 1.0 - strength * slot)
        link(occupiedInhibition[slot], available, -4.0)
        link(known, available, -4.0)
        for earlier in range(slot):
            link(occupied[earlier], available, strength)
        selectionDrive = cell("E", -8.0)
        link(cue, selectionDrive, 6.0)
        link(exactMatches[slot], selectionDrive, 6.0)
        link(available, selectionDrive, 6.0)
        link(selectionDrive, selections[slot], 6.0)

    outputs = []
    for side in range(2):
        output = cell("E", 0.0)
        outputs.append(output)
        for slot in range(4):
            winner = cell("E", -8.0)
            for competitor in range(4):
                if competitor != slot:
                    comparison = cell("E", -1.0)
                    for receptor in range(36):
                        link(matches[side][slot][receptor], comparison, 3.0)
                        link(matchInhibition[side][competitor][receptor], comparison, -3.0)
                    link(comparison, winner, 3.5)
            acceptable = cell("E", -2.5)
            for receptor in range(36):
                link(matches[side][slot][receptor], acceptable, 2.0)
            link(counts[side], acceptable, -12.0)
            port(74, acceptable, 4.0)
            decision = cell("E", -8.0)
            link(winner, decision, 3.5)
            link(acceptable, decision, 3.5)
            link(values[slot], decision, 3.5)
            link(decision, output, 1.0)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}
