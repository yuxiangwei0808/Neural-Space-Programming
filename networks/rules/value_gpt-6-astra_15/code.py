def build():
    neurons = []
    synapses = []
    inputs = []

    def n(kind, bias=0.0, tau=0.1):
        neurons.append({"type": kind, "tau": tau, "bias": bias})
        return len(neurons) - 1

    def s(source, destination, weight):
        synapses.append([source, destination, weight])

    def u(port, destination, weight):
        inputs.append([port, destination, weight])

    sensory = []
    for side in range(2):
        receptors = []
        for receptor in range(36):
            trace = n("E", 0.0, 0.2)
            presence = n("E", -3.8)
            u(36 * side + receptor, trace, 12.0)
            s(trace, trace, 0.8)
            s(trace, presence, 12.0)
            receptors.append(presence)
        sensory.append(receptors)

    occupied = []
    occupiedi = []
    values = []
    valuesi = []
    writers = []
    rewards = []
    punishments = []
    matches = []
    allocators = []
    memories = []
    writegates = []
    for slot in range(4):
        occupied.append(n("E", -0.5))
        occupiedi.append(n("I", -0.5))
        values.append(n("E", -0.5))
        valuesi.append(n("I", -0.5))
        writers.append(n("E", -8.0))
        rewards.append(n("E", -8.0))
        punishments.append(n("I", -8.0))
        matches.append(n("E", -8.0))
        allocators.append(n("E", 1.0 - 2.0 * slot))
        bits = []
        gates = []
        for receptor in range(36):
            bits.append(n("E", -0.5))
            gates.append(n("E", -4.0))
        memories.append(bits)
        writegates.append(gates)

    writing = n("I")
    recognized = n("I")
    for slot in range(4):
        writer = writers[slot]
        s(writer, writing, 2.0)
        s(matches[slot], recognized, 2.0)
        s(writer, writer, 9.0)
        s(writing, writer, -6.0)
        s(matches[slot], writer, 5.0)
        s(allocators[slot], writer, 5.0)
        u(72, writer, 8.0)
        u(73, writer, 8.0)
        s(occupied[slot], occupied[slot], 2.0)
        s(occupied[slot], occupiedi[slot], 2.0)
        s(writer, occupied[slot], 12.0)
        s(writer, occupiedi[slot], 12.0)
        for earlier in range(slot):
            s(occupied[earlier], allocators[slot], 2.0)
        s(occupiedi[slot], allocators[slot], -2.0)
        s(recognized, allocators[slot], -3.0)
        s(writer, rewards[slot], 6.0)
        s(writer, punishments[slot], 6.0)
        u(72, rewards[slot], 6.0)
        u(73, punishments[slot], 6.0)
        s(values[slot], values[slot], 2.0)
        s(values[slot], valuesi[slot], 2.0)
        s(rewards[slot], values[slot], 12.0)
        s(rewards[slot], valuesi[slot], 12.0)
        s(punishments[slot], values[slot], -12.0)
        s(punishments[slot], valuesi[slot], -12.0)
        for receptor in range(36):
            bit = memories[slot][receptor]
            gate = writegates[slot][receptor]
            s(sensory[0][receptor], gate, 3.0)
            s(writer, gate, 3.0)
            s(gate, bit, 12.0)
            s(bit, bit, 2.0)

    scores = []
    scoreis = []
    counts = []
    for side in range(2):
        count = n("I")
        counts.append(count)
        for receptor in range(36):
            s(sensory[side][receptor], count, 1.0 / 12.0)
        scorelist = []
        scoreilist = []
        for slot in range(4):
            score = n("E")
            scorei = n("I")
            scorelist.append(score)
            scoreilist.append(scorei)
            for receptor in range(36):
                intersection = n("E", -4.0)
                s(sensory[side][receptor], intersection, 3.0)
                s(memories[slot][receptor], intersection, 3.0)
                s(intersection, score, 1.0 / 6.0)
                s(intersection, scorei, 1.0 / 6.0)
        scores.append(scorelist)
        scoreis.append(scoreilist)
    for slot in range(4):
        s(scores[0][slot], matches[slot], 10.0)

    appetitive = []
    vetoes = []
    for side in range(2):
        comparisons = []
        for first in range(4):
            row = []
            for second in range(4):
                if first == second:
                    row.append(0)
                else:
                    comparator = n("E", -0.5)
                    s(scores[side][first], comparator, 12.0)
                    s(scoreis[side][second], comparator, -12.0)
                    row.append(comparator)
            comparisons.append(row)

        winners = []
        winneris = []
        runners = []
        for slot in range(4):
            winner = n("E", -7.0)
            winneri = n("I", -7.0)
            winners.append(winner)
            winneris.append(winneri)
            for other in range(4):
                if other != slot:
                    s(comparisons[slot][other], winner, 3.0)
                    s(comparisons[slot][other], winneri, 3.0)
            alternatives = []
            for higher in range(4):
                if higher != slot:
                    runner = n("E", -7.0)
                    s(comparisons[higher][slot], runner, 3.0)
                    for lower in range(4):
                        if lower != slot and lower != higher:
                            s(comparisons[slot][lower], runner, 3.0)
                    alternatives.append(runner)
            runners.append(alternatives)

        firstpositive = n("E")
        firstnegative = n("E")
        secondpositive = n("E")
        secondnegative = n("E")
        appetitive.append(firstpositive)
        for slot in range(4):
            positive = n("E", -4.0)
            negative = n("E", -1.0)
            nextpositive = n("E", -4.0)
            nextnegative = n("E", -1.0)
            s(winners[slot], positive, 3.0)
            s(values[slot], positive, 3.0)
            s(winners[slot], negative, 3.0)
            s(valuesi[slot], negative, -3.0)
            s(values[slot], nextpositive, 3.0)
            s(valuesi[slot], nextnegative, -3.0)
            for alternative in runners[slot]:
                s(alternative, nextpositive, 3.0)
                s(alternative, nextnegative, 3.0)
            s(positive, firstpositive, 3.0)
            s(negative, firstnegative, 3.0)
            s(nextpositive, secondpositive, 3.0)
            s(nextnegative, secondnegative, 3.0)

        near = []
        reachable = []
        for slot in range(4):
            close = n("I", -2.5)
            within = n("I", -0.5)
            s(scores[side][slot], close, 12.0)
            s(counts[side], close, -12.0)
            s(scores[side][slot], within, 12.0)
            s(counts[side], within, -12.0)
            near.append(close)
            reachable.append(within)

        agreementpositive = n("I", -4.0)
        agreementnegative = n("I", -4.0)
        s(firstpositive, agreementpositive, 3.0)
        s(secondpositive, agreementpositive, 3.0)
        s(firstnegative, agreementnegative, 3.0)
        s(secondnegative, agreementnegative, 3.0)

        ambiguous = n("I", 1.0)
        contextveto = n("I", 1.0)
        distanceveto = n("I", 1.0)
        agreementveto = n("I", 1.0)
        u(74, contextveto, -3.0)
        for slot in range(4):
            s(winneris[slot], ambiguous, -3.0)
            s(near[slot], contextveto, -3.0)
            s(near[slot], agreementveto, -3.0)
            s(reachable[slot], distanceveto, -3.0)
        s(agreementpositive, agreementveto, -3.0)
        s(agreementnegative, agreementveto, -3.0)
        vetoes.append(ambiguous)
        vetoes.append(contextveto)
        vetoes.append(distanceveto)
        vetoes.append(agreementveto)

        conflictpositive = n("I", -4.0)
        conflictnegative = n("I", -4.0)
        s(firstpositive, conflictpositive, 3.0)
        s(secondnegative, conflictpositive, 3.0)
        s(firstnegative, conflictnegative, 3.0)
        s(secondpositive, conflictnegative, 3.0)
        for slot in range(4):
            s(near[slot], conflictpositive, -6.0)
            s(near[slot], conflictnegative, -6.0)
        vetoes.append(conflictpositive)
        vetoes.append(conflictnegative)

    outputs = []
    for side in range(2):
        output = n("E", -1.0)
        s(appetitive[side], output, 3.0)
        for veto in vetoes:
            s(veto, output, -6.0)
        outputs.append(output)
    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}