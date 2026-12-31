def unit(neurons, kind, bias):
    neurons.append({"type": kind, "tau": 0.1, "bias": bias})
    return len(neurons) - 1


def build():
    neurons = []
    synapses = []
    inputs = []
    presence = []
    for side in range(2):
        row = []
        for receptor in range(36):
            node = unit(neurons, "E", -8.0)
            inputs.append([36 * side + receptor, node, 12.0])
            row.append(node)
        presence.append(row)

    odor = unit(neurons, "I", 0.0)
    for receptor in range(36):
        inputs.append([receptor, odor, 2.0])
    temporary = []
    for receptor in range(36):
        node = unit(neurons, "E", -0.5)
        synapses.append([node, node, 2.0])
        synapses.append([presence[0][receptor], node, 6.0])
        synapses.append([odor, node, -3.0])
        temporary.append(node)

    outcome = unit(neurons, "E", 0.0)
    appetitive = unit(neurons, "E", 0.0)
    aversive = unit(neurons, "E", 0.0)
    outcomeoff = unit(neurons, "I", 1.0)
    inputs.append([72, outcome, 12.0])
    inputs.append([73, outcome, 12.0])
    inputs.append([72, appetitive, 12.0])
    inputs.append([73, aversive, 12.0])
    inputs.append([72, outcomeoff, -12.0])
    inputs.append([73, outcomeoff, -12.0])

    writing = []
    writinginhibition = []
    closed = []
    for slot in range(4):
        writer = unit(neurons, "E", -3.0)
        inhibitor = unit(neurons, "I", -1.0)
        gate = unit(neurons, "I", 1.0)
        synapses.append([writer, writer, 6.0])
        synapses.append([writer, inhibitor, 4.0])
        synapses.append([inhibitor, gate, -4.0])
        synapses.append([outcome, writer, 2.0])
        synapses.append([outcomeoff, writer, -6.0])
        writing.append(writer)
        writinginhibition.append(inhibitor)
        closed.append(gate)
    for slot in range(4):
        for other in range(4):
            if other != slot:
                synapses.append([writinginhibition[other], writing[slot], -8.0])

    memories = []
    occupied = []
    occupiedinhibition = []
    matches = []
    matchinhibition = []
    for slot in range(4):
        memory = []
        for receptor in range(36):
            node = unit(neurons, "E", -2.0)
            synapses.append([node, node, 8.0])
            synapses.append([temporary[receptor], node, 4.0])
            synapses.append([closed[slot], node, -4.0])
            memory.append(node)
        memories.append(memory)
        occupancy = unit(neurons, "E", 0.0)
        occupancyinhibition = unit(neurons, "I", 0.0)
        for receptor in range(36):
            synapses.append([memory[receptor], occupancy, 1.0])
            synapses.append([memory[receptor], occupancyinhibition, 1.0])
        occupied.append(occupancy)
        occupiedinhibition.append(occupancyinhibition)
        match = unit(neurons, "E", -8.0)
        matchinhibitor = unit(neurons, "I", -8.0)
        for receptor in range(36):
            intersection = unit(neurons, "E", -3.0)
            synapses.append([temporary[receptor], intersection, 2.0])
            synapses.append([memory[receptor], intersection, 2.0])
            synapses.append([intersection, match, 1.55])
            synapses.append([intersection, matchinhibitor, 1.55])
        matches.append(match)
        matchinhibition.append(matchinhibitor)

    values = []
    for slot in range(4):
        available = unit(neurons, "E", 1.0 - 2.0 * slot)
        synapses.append([occupiedinhibition[slot], available, -3.0])
        for previous in range(slot):
            synapses.append([occupied[previous], available, 2.0])
        for other in range(4):
            synapses.append([matchinhibition[other], available, -3.0])
        eligible = unit(neurons, "E", 0.0)
        synapses.append([available, eligible, 1.0])
        synapses.append([matches[slot], eligible, 1.0])
        synapses.append([eligible, writing[slot], 2.0])
        value = unit(neurons, "E", -1.5)
        setter = unit(neurons, "E", -5.0)
        resetter = unit(neurons, "I", -5.0)
        synapses.append([value, value, 4.0])
        synapses.append([writing[slot], setter, 4.0])
        synapses.append([appetitive, setter, 4.0])
        synapses.append([writing[slot], resetter, 4.0])
        synapses.append([aversive, resetter, 4.0])
        synapses.append([setter, value, 6.0])
        synapses.append([resetter, value, -6.0])
        values.append(value)

    distances = []
    negativedistances = []
    for side in range(2):
        row = []
        negativerow = []
        for slot in range(4):
            distance = unit(neurons, "E", 0.375)
            negativedistance = unit(neurons, "I", 0.375)
            for receptor in range(36):
                intersection = unit(neurons, "I", -3.0)
                synapses.append([presence[side][receptor], intersection, 2.0])
                synapses.append([memories[slot][receptor], intersection, 2.0])
                synapses.append([presence[side][receptor], distance, 0.0625])
                synapses.append([presence[side][receptor], negativedistance, 0.0625])
                synapses.append([intersection, distance, -0.125])
                synapses.append([intersection, negativedistance, -0.125])
            row.append(distance)
            negativerow.append(negativedistance)
        distances.append(row)
        negativedistances.append(negativerow)

    farnear = []
    farextended = []
    close = []
    for side in range(2):
        nearrow = []
        extendedrow = []
        closerow = []
        for slot in range(4):
            nearblock = unit(neurons, "I", -2.0)
            extendedblock = unit(neurons, "I", -3.5)
            closeblock = unit(neurons, "I", 5.5)
            synapses.append([distances[side][slot], nearblock, 12.0])
            synapses.append([distances[side][slot], extendedblock, 12.0])
            synapses.append([negativedistances[side][slot], closeblock, -12.0])
            nearrow.append(nearblock)
            extendedrow.append(extendedblock)
            closerow.append(closeblock)
        farnear.append(nearrow)
        farextended.append(extendedrow)
        close.append(closerow)

    accepted = []
    positive = []
    confidence = []
    for side in range(2):
        acceptedrow = []
        positiverow = []
        confident = unit(neurons, "E", 0.0)
        confidence.append(confident)
        for slot in range(4):
            near = unit(neurons, "E", 1.0)
            extended = unit(neurons, "E", -1.0)
            inputs.append([74, extended, 2.0])
            synapses.append([farnear[side][slot], near, -3.0])
            synapses.append([farextended[side][slot], extended, -3.0])
            for other in range(4):
                if other != slot:
                    competitor = unit(neurons, "I", 1.0)
                    synapses.append([distances[side][slot], competitor, 12.0])
                    synapses.append([negativedistances[side][other], competitor, -12.0])
                    synapses.append([competitor, near, -3.0])
                    synapses.append([close[side][other], extended, -3.0])
            accept = unit(neurons, "E", 0.0)
            preferred = unit(neurons, "E", -3.0)
            synapses.append([near, accept, 1.0])
            synapses.append([extended, accept, 1.0])
            synapses.append([accept, confident, 1.0])
            synapses.append([accept, preferred, 2.0])
            synapses.append([values[slot], preferred, 2.0])
            acceptedrow.append(accept)
            positiverow.append(preferred)
        accepted.append(acceptedrow)
        positive.append(positiverow)

    outputs = []
    for side in range(2):
        output = unit(neurons, "E", -3.0)
        synapses.append([confidence[1 - side], output, 2.0])
        for slot in range(4):
            synapses.append([positive[side][slot], output, 2.0])
        outputs.append(output)
    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}