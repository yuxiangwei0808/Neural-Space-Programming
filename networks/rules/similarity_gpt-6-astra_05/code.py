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

    present = cell("E", 0.0)
    clearing = cell("I", 0.0)
    for receptor in range(72):
        port(receptor, present, 2.0)
        port(receptor, clearing, 2.0)

    traces = []
    negativeTraces = []
    for side in range(2):
        traceRow = []
        negativeRow = []
        for receptor in range(36):
            sensory = cell("E", 0.0)
            port(36 * side + receptor, sensory, 2.0)
            trace = cell("E", -0.5)
            link(trace, trace, 2.0)
            link(sensory, trace, 6.0)
            link(clearing, trace, -4.0)
            negative = cell("I", 0.0)
            link(trace, negative, 1.0)
            traceRow.append(trace)
            negativeRow.append(negative)
        traces.append(traceRow)
        negativeTraces.append(negativeRow)

    occupied = []
    matches = []
    memories = []
    values = []
    for slot in range(4):
        occupancy = cell("E", -0.5)
        link(occupancy, occupancy, 2.0)
        occupancyInhibitor = cell("I", 0.0)
        link(occupancy, occupancyInhibitor, 1.0)
        if slot == 0:
            vacancy = cell("E", 1.0)
        else:
            vacancy = cell("E", -1.0)
            link(occupied[slot - 1], vacancy, 2.0)
        link(occupancyInhibitor, vacancy, -2.0)
        occupied.append(occupancy)

        match = cell("E", -7.75)
        matches.append(match)
        candidate = cell("E", -6.0)
        link(match, candidate, 4.0)
        link(vacancy, candidate, 4.0)
        link(present, candidate, 4.0)
        eligibility = cell("E", -0.5)
        link(eligibility, eligibility, 2.0)
        link(candidate, eligibility, 6.0)
        link(clearing, eligibility, -4.0)
        eligibilityInhibitor = cell("I", 0.0)
        link(eligibility, eligibilityInhibitor, 1.0)

        writeBlock = cell("I", 6.0)
        link(eligibilityInhibitor, writeBlock, -4.0)
        port(72, writeBlock, -4.0)
        port(73, writeBlock, -4.0)

        outcome = cell("E", -4.0)
        link(eligibility, outcome, 3.0)
        port(72, outcome, 3.0)
        port(73, outcome, 3.0)
        link(outcome, occupancy, 4.0)

        reward = cell("E", -4.0)
        link(eligibility, reward, 3.0)
        port(72, reward, 3.0)
        punishment = cell("I", -4.0)
        link(eligibility, punishment, 3.0)
        port(73, punishment, 3.0)
        value = cell("E", -0.5)
        link(value, value, 2.0)
        link(reward, value, 6.0)
        link(punishment, value, -6.0)
        values.append(value)

        memory = []
        for receptor in range(36):
            bit = cell("E", -2.0)
            link(bit, bit, 12.0)
            link(traces[0][receptor], bit, 4.0)
            link(writeBlock, bit, -5.0)
            memory.append(bit)
        memories.append(memory)

    intersections = []
    averages = []
    closeSignals = []
    nearSignals = []
    distantSignals = []
    for side in range(2):
        intersectionRow = []
        averageRow = []
        closeRow = []
        nearRow = []
        distantRow = []
        for slot in range(4):
            intersection = []
            for receptor in range(36):
                conjunction = cell("E", -3.0)
                link(memories[slot][receptor], conjunction, 2.0)
                link(traces[side][receptor], conjunction, 2.0)
                if side == 0:
                    link(conjunction, matches[slot], 1.5)
                intersection.append(conjunction)
            intersectionRow.append(intersection)

            average = []
            for copy in range(4):
                kind = "E"
                if copy > 1:
                    kind = "I"
                accumulator = cell(kind, 0.0)
                for receptor in range(36):
                    link(intersection[receptor], accumulator, 1.0 / 6.0)
                average.append(accumulator)
            averageRow.append(average)

            close = cell("E", -2.5)
            near = cell("E", -0.5)
            distant = cell("E", -0.5)
            for receptor in range(36):
                link(intersection[receptor], close, 2.0)
                link(negativeTraces[side][receptor], close, -1.0)
                link(intersection[receptor], near, 2.0)
                link(negativeTraces[side][receptor], near, -1.0)
                link(traces[side][receptor], distant, 1.0)
            link(average[2], distant, -12.0)
            closeRow.append(close)
            nearRow.append(near)
            distantRow.append(distant)
        intersections.append(intersectionRow)
        averages.append(averageRow)
        closeSignals.append(closeRow)
        nearSignals.append(nearRow)
        distantSignals.append(distantRow)

    confidence = []
    appetites = []
    for side in range(2):
        sideConfidence = cell("E", 0.0)
        confidence.append(sideConfidence)
        appetiteRow = []
        for slot in range(4):
            closeChoice = cell("E", -7.0)
            link(closeSignals[side][slot], closeChoice, 2.0)
            remoteChoice = cell("E", -8.0)
            link(nearSignals[side][slot], remoteChoice, 1.8)
            port(74, remoteChoice, 1.8)
            for other in range(4):
                if other != slot:
                    closer = cell("E", -2.0)
                    link(averages[side][slot][0], closer, 12.0)
                    link(averages[side][slot][1], closer, 12.0)
                    link(averages[side][other][2], closer, -12.0)
                    link(averages[side][other][3], closer, -12.0)
                    link(closer, closeChoice, 2.0)
                    link(distantSignals[side][other], remoteChoice, 1.8)
            valid = cell("E", -1.0)
            link(closeChoice, valid, 2.0)
            link(remoteChoice, valid, 2.0)
            link(valid, sideConfidence, 1.0)
            appetite = cell("E", -3.0)
            link(valid, appetite, 2.0)
            link(values[slot], appetite, 2.0)
            appetiteRow.append(appetite)
        appetites.append(appetiteRow)

    outputs = []
    for side in range(2):
        output = cell("E", -7.0)
        link(present, output, 3.0)
        link(confidence[1 - side], output, 3.0)
        for slot in range(4):
            link(appetites[side][slot], output, 3.0)
        outputs.append(output)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}