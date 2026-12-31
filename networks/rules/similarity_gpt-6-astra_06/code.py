def build():
    neurons = []
    synapses = []
    inputs = []

    def node(kind, tau, bias):
        index = len(neurons)
        neurons.append({"type": kind, "tau": tau, "bias": bias})
        return index

    def edge(source, destination, weight):
        synapses.append([source, destination, weight])

    def port(source, destination, weight):
        inputs.append([source, destination, weight])

    def latch():
        index = node("E", 0.1, -0.5)
        edge(index, index, 3.0)
        return index

    cues = []
    for side in range(2):
        row = []
        for receptor in range(36):
            trace = node("E", 1.0, 0.0)
            binary = node("E", 0.1, -2.4)
            port(36 * side + receptor, trace, 12.0)
            edge(trace, binary, 12.0)
            row.append(binary)
        cues.append(row)

    memories = []
    for slot in range(4):
        row = []
        for receptor in range(36):
            row.append(latch())
        memories.append(row)

    overlaps = []
    overlapInhibitors = []
    counts = []
    for side in range(2):
        count = node("I", 0.1, 0.0)
        counts.append(count)
        for receptor in range(36):
            edge(cues[side][receptor], count, 1.0 / 12.0)
        row = []
        inhibitoryRow = []
        for slot in range(4):
            overlap = node("E", 0.1, 0.0)
            inhibitor = node("I", 0.1, 0.0)
            edge(overlap, inhibitor, 1.0)
            row.append(overlap)
            inhibitoryRow.append(inhibitor)
            for receptor in range(36):
                coincidence = node("E", 0.1, -2.0)
                edge(memories[slot][receptor], coincidence, 2.0)
                edge(cues[side][receptor], coincidence, 2.0)
                edge(coincidence, overlap, 1.0 / 6.0)
        overlaps.append(row)
        overlapInhibitors.append(inhibitoryRow)

    occupied = []
    occupiedInhibitors = []
    exact = []
    exactInhibitors = []
    free = []
    preparation = []
    addresses = []
    writes = []
    values = []
    valueInhibitors = []
    resting = node("I", 0.1, 1.0)
    port(72, resting, -12.0)
    port(73, resting, -12.0)

    for slot in range(4):
        occupied.append(latch())
        occupiedInhibitors.append(node("I", 0.1, 0.0))
        exact.append(node("E", 0.1, -6.0))
        exactInhibitors.append(node("I", 0.1, 0.0))
        free.append(node("E", 0.1, 1.0 - 2.0 * slot))
        preparation.append(node("E", 0.1, 0.0))
        addresses.append(latch())
        writes.append(node("E", 0.1, -3.0))
        values.append(latch())
        valueInhibitors.append(node("I", 0.1, 0.0))

    for slot in range(4):
        edge(occupied[slot], occupiedInhibitors[slot], 1.0)
        edge(writes[slot], occupied[slot], 4.0)
        edge(overlaps[0][slot], exact[slot], 8.0)
        edge(exact[slot], exactInhibitors[slot], 1.0)
        edge(occupiedInhibitors[slot], free[slot], -2.0)
        for previous in range(slot):
            edge(occupied[previous], free[slot], 2.0)
        edge(exact[slot], preparation[slot], 4.0)
        edge(free[slot], preparation[slot], 2.0)
        for other in range(4):
            if other != slot:
                edge(exactInhibitors[other], preparation[slot], -4.0)
        port(72, preparation[slot], -12.0)
        port(73, preparation[slot], -12.0)
        edge(preparation[slot], addresses[slot], 6.0)
        edge(resting, addresses[slot], -4.0)
        edge(addresses[slot], writes[slot], 2.0)
        port(72, writes[slot], 2.0)
        port(73, writes[slot], 2.0)
        positive = node("E", 0.1, -2.0)
        negative = node("I", 0.1, -2.0)
        edge(writes[slot], positive, 2.0)
        edge(writes[slot], negative, 2.0)
        port(72, positive, 2.0)
        port(73, negative, 2.0)
        edge(positive, values[slot], 4.0)
        edge(negative, values[slot], -8.0)
        edge(values[slot], valueInhibitors[slot], 1.0)
        for receptor in range(36):
            setter = node("E", 0.1, -2.5)
            edge(cues[0][receptor], setter, 2.0)
            edge(writes[slot], setter, 2.0)
            edge(setter, memories[slot][receptor], 4.0)

    winners = []
    near = []
    extended = []
    competitors = []
    for side in range(2):
        winnerRow = []
        nearRow = []
        extendedRow = []
        competitorRow = []
        for slot in range(4):
            winner = node("E", 0.1, 1.0)
            winnerRow.append(winner)
            for other in range(4):
                if other != slot:
                    blocker = node("I", 0.1, 1.0)
                    edge(overlaps[side][other], blocker, 12.0)
                    edge(overlapInhibitors[side][slot], blocker, -12.0)
                    edge(blocker, winner, -2.0)
            ordinary = node("E", 0.1, -3.0)
            distant = node("E", 0.1, -1.0)
            competitor = node("I", 0.1, 2.0)
            nearRow.append(ordinary)
            extendedRow.append(distant)
            competitorRow.append(competitor)
            for destination in [ordinary, distant, competitor]:
                edge(overlaps[side][slot], destination, 12.0)
                edge(counts[side], destination, -12.0)
        winners.append(winnerRow)
        near.append(nearRow)
        extended.append(extendedRow)
        competitors.append(competitorRow)

    appetitive = []
    invalid = []
    for side in range(2):
        invalidSide = node("I", 0.1, 1.0)
        invalid.append(invalidSide)
        appetitiveRow = []
        for slot in range(4):
            contextual = node("E", 0.1, -2.0)
            edge(extended[side][slot], contextual, 2.0)
            port(74, contextual, 2.0)
            for other in range(4):
                if other != slot:
                    edge(competitors[side][other], contextual, -2.0)
            accepted = node("E", 0.1, -3.0)
            edge(winners[side][slot], accepted, 2.0)
            edge(near[side][slot], accepted, 2.0)
            edge(contextual, accepted, 2.0)
            acceptedInhibitor = node("I", 0.1, 0.0)
            edge(accepted, acceptedInhibitor, 1.0)
            edge(acceptedInhibitor, invalidSide, -2.0)
            preference = node("E", 0.1, -2.0)
            edge(accepted, preference, 2.0)
            edge(values[slot], preference, 2.0)
            appetitiveRow.append(preference)
        appetitive.append(appetitiveRow)

    outputs = []
    for side in range(2):
        output = node("E", 0.1, 0.0)
        outputs.append(output)
        for slot in range(4):
            edge(appetitive[side][slot], output, 2.0)
        for other in range(2):
            edge(invalid[other], output, -12.0)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}