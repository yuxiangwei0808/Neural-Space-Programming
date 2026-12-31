def build():
    neurons = []
    synapses = []
    inputs = []

    def node(kind, bias):
        index = len(neurons)
        neurons.append({"type": kind, "tau": 0.1, "bias": bias})
        return index

    def link(source, destination, weight):
        synapses.append([source, destination, weight])

    def port(source, destination, weight):
        inputs.append([source, destination, weight])

    live = []
    for side in range(2):
        row = []
        for receptor in range(36):
            cell = node("E", 0.0)
            port(36 * side + receptor, cell, 12.0)
            row.append(cell)
        live.append(row)

    cue = node("I", 0.0)
    for receptor in range(36):
        port(receptor, cue, 1.0)

    trace = []
    for receptor in range(36):
        cell = node("E", -0.5)
        link(cell, cell, 2.0)
        link(live[0][receptor], cell, 8.0)
        link(cue, cell, -6.0)
        trace.append(cell)

    outcomeValue = node("E", -0.5)
    link(outcomeValue, outcomeValue, 2.0)
    port(72, outcomeValue, 12.0)
    port(73, outcomeValue, -12.0)

    hold = node("E", -0.5)
    link(hold, hold, 2.0)
    link(cue, hold, -6.0)
    port(72, hold, 12.0)
    port(73, hold, 12.0)
    holdCopy = node("I", 0.0)
    link(hold, holdCopy, 1.0)
    sampling = node("I", 1.0)
    link(holdCopy, sampling, -1.0)
    delayed = hold
    for stage in range(3):
        cell = node("E", 0.0)
        link(delayed, cell, 1.0)
        delayed = cell

    memories = []
    values = []
    occupied = []
    occupiedCopies = []
    routes = []
    routeSetters = []

    for slot in range(4):
        route = node("E", -0.5)
        routeSetter = node("E", 0.0)
        link(route, route, 2.0)
        link(routeSetter, route, 8.0)
        link(sampling, route, -4.0)
        link(holdCopy, routeSetter, -1.0)
        routes.append(route)
        routeSetters.append(routeSetter)

        write = node("E", -7.0)
        link(route, write, 4.0)
        link(delayed, write, 4.0)
        link(cue, write, -12.0)
        writeCopy = node("I", 0.0)
        link(write, writeCopy, 1.0)

        occupancy = node("E", -0.5)
        link(occupancy, occupancy, 2.0)
        link(write, occupancy, 4.0)
        occupancyCopy = node("I", 0.0)
        link(occupancy, occupancyCopy, 1.0)
        occupied.append(occupancy)
        occupiedCopies.append(occupancyCopy)

        memory = []
        for receptor in range(36):
            cell = node("E", -0.5)
            setter = node("E", -1.0)
            link(cell, cell, 2.0)
            link(setter, cell, 8.0)
            link(writeCopy, cell, -4.0)
            link(trace[receptor], setter, 1.0)
            link(write, setter, 1.0)
            memory.append(cell)
        memories.append(memory)

        value = node("E", -0.5)
        valueSetter = node("E", -1.0)
        link(value, value, 2.0)
        link(valueSetter, value, 8.0)
        link(writeCopy, value, -4.0)
        link(outcomeValue, valueSetter, 1.0)
        link(write, valueSetter, 1.0)
        values.append(value)

    known = []
    for slot in range(4):
        distance = node("E", 0.6)
        for receptor in range(36):
            intersection = node("I", -1.0)
            link(trace[receptor], intersection, 1.0)
            link(memories[slot][receptor], intersection, 1.0)
            link(trace[receptor], distance, 0.1)
            link(intersection, distance, -0.2)
        far = node("I", -2.5)
        link(distance, far, 12.0)
        match = node("E", 1.0)
        link(far, match, -1.0)
        known.append(match)

    anyKnown = node("I", 0.0)
    for slot in range(4):
        link(known[slot], anyKnown, 2.0)

    for slot in range(4):
        firstFree = node("E", 1.0 - 2.0 * slot)
        link(occupiedCopies[slot], firstFree, -2.0)
        for previous in range(slot):
            link(occupied[previous], firstFree, 2.0)
        candidate = node("E", 0.0)
        link(known[slot], candidate, 2.0)
        link(firstFree, candidate, 1.0)
        link(anyKnown, candidate, -1.0)
        link(candidate, routeSetters[slot], 1.0)

    closeTwo = []
    closeSix = []
    farFour = []
    for side in range(2):
        nearRow = []
        sixRow = []
        fourRow = []
        for slot in range(4):
            distance = node("E", 0.6)
            for receptor in range(36):
                intersection = node("I", -1.0)
                link(live[side][receptor], intersection, 1.0)
                link(memories[slot][receptor], intersection, 1.0)
                link(live[side][receptor], distance, 0.1)
                link(intersection, distance, -0.2)
            thresholds = []
            for level in range(3):
                cutoff = 2 + 2 * level
                far = node("I", -(1.2 * cutoff + 0.1))
                link(distance, far, 12.0)
                thresholds.append(far)
            near = node("E", 1.0)
            link(thresholds[0], near, -1.0)
            six = node("I", 1.0)
            link(thresholds[2], six, -1.0)
            nearRow.append(near)
            sixRow.append(six)
            fourRow.append(thresholds[1])
        closeTwo.append(nearRow)
        closeSix.append(sixRow)
        farFour.append(fourRow)

    votes = []
    invalid = []
    for side in range(2):
        sideVotes = []
        valid = node("I", 0.0)
        for slot in range(4):
            relaxed = node("E", -1.0)
            port(74, relaxed, 2.0)
            link(farFour[side][slot], relaxed, -2.0)
            for other in range(4):
                if other != slot:
                    link(closeSix[side][other], relaxed, -2.0)
            confidence = node("E", 0.0)
            link(closeTwo[side][slot], confidence, 1.0)
            link(relaxed, confidence, 1.0)
            link(confidence, valid, 4.0)
            vote = node("E", -3.0)
            link(values[slot], vote, 2.0)
            link(confidence, vote, 2.0)
            sideVotes.append(vote)
        reject = node("I", 1.0)
        link(valid, reject, -1.0)
        invalid.append(reject)
        votes.append(sideVotes)

    outputs = []
    for side in range(2):
        output = node("E", 0.0)
        for slot in range(4):
            link(votes[side][slot], output, 0.6)
        for other in range(2):
            link(invalid[other], output, -2.0)
        outputs.append(output)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}