def build():
    neurons = []
    synapses = []
    inputs = []

    def cell(kind="E", bias=0.0, tau=0.1):
        index = len(neurons)
        neurons.append({"type": kind, "tau": tau, "bias": bias})
        return index

    def edge(source, destination, weight):
        synapses.append([source, destination, weight])

    def port(source, destination, weight):
        inputs.append([source, destination, weight])

    traces = []
    bits = []
    for receptor in range(36):
        trace = cell(tau=1.0)
        port(receptor, trace, 2.0)
        bit = cell(bias=-2.0)
        edge(trace, bit, 12.0)
        traces.append(trace)
        bits.append(bit)

    occupied = []
    occupiedi = []
    ready = []
    memories = []
    values = []
    valuesi = []
    for slot in range(4):
        occupation = cell(bias=-3.0)
        edge(occupation, occupation, 12.0)
        port(72, occupation, 2.0)
        port(73, occupation, 2.0)
        occupationi = cell("I")
        edge(occupation, occupationi, 1.0)
        occupied.append(occupation)
        occupiedi.append(occupationi)
        if slot == 0:
            allocation = cell(bias=2.0, tau=1.0)
        else:
            allocation = cell(bias=-2.0, tau=1.0)
            edge(occupied[slot - 1], allocation, 4.0)
        edge(occupationi, allocation, -4.0)
        edge(allocation, occupation, 2.0)
        ready.append(allocation)
        memory = []
        for receptor in range(36):
            bit = cell(bias=-5.0)
            edge(bit, bit, 12.0)
            edge(allocation, bit, 2.0)
            edge(bits[receptor], bit, 2.0)
            port(72, bit, 2.0)
            port(73, bit, 2.0)
            memory.append(bit)
        memories.append(memory)
        value = cell(bias=-1.5)
        edge(value, value, 4.0)
        valuei = cell("I")
        edge(value, valuei, 1.0)
        values.append(value)
        valuesi.append(valuei)

    for slot in range(4):
        overlap = cell()
        for receptor in range(36):
            conjunction = cell(bias=-3.0)
            edge(memories[slot][receptor], conjunction, 2.0)
            edge(bits[receptor], conjunction, 2.0)
            edge(conjunction, overlap, 1.0 / 6.0)
        exact = cell(bias=-7.5)
        edge(overlap, exact, 9.0)
        target = cell(bias=-1.0)
        edge(ready[slot], target, 4.0)
        edge(exact, target, 4.0)
        reward = cell(bias=-6.0)
        punishment = cell("I", bias=-6.0)
        edge(target, reward, 4.0)
        edge(target, punishment, 4.0)
        port(72, reward, 4.0)
        port(73, punishment, 4.0)
        edge(reward, values[slot], 8.0)
        edge(punishment, values[slot], -8.0)

    def side(offset):
        receptors = []
        count = cell("I")
        for receptor in range(36):
            sensory = cell(bias=-3.0)
            port(offset + receptor, sensory, 8.0)
            edge(sensory, count, 1.0 / 12.0)
            receptors.append(sensory)
        overlaps = []
        overlapsi = []
        close = []
        for slot in range(4):
            overlap = cell()
            overlapi = cell("I")
            overlaps.append(overlap)
            overlapsi.append(overlapi)
            for receptor in range(36):
                conjunction = cell(bias=-3.0)
                edge(memories[slot][receptor], conjunction, 2.0)
                edge(receptors[receptor], conjunction, 2.0)
                edge(conjunction, overlap, 1.0 / 6.0)
                edge(conjunction, overlapi, 1.0 / 6.0)
            proximity = cell(bias=-3.0)
            edge(overlap, proximity, 12.0)
            edge(count, proximity, -12.0)
            close.append(proximity)
        comparisons = []
        for first in range(4):
            row = []
            for second in range(4):
                if first == second:
                    row.append(-1)
                else:
                    comparison = cell(bias=-0.5)
                    edge(overlaps[first], comparison, 12.0)
                    edge(overlapsi[second], comparison, -12.0)
                    row.append(comparison)
            comparisons.append(row)
        nearest = []
        runnerup = []
        for slot in range(4):
            winner = cell(bias=-8.0)
            twowins = cell(bias=-4.0)
            loss = cell(bias=-1.0)
            for other in range(4):
                if other != slot:
                    edge(comparisons[slot][other], winner, 4.0)
                    edge(comparisons[slot][other], twowins, 4.0)
                    edge(comparisons[other][slot], loss, 4.0)
            second = cell(bias=-6.0)
            edge(twowins, second, 4.0)
            edge(loss, second, 4.0)
            nearest.append(winner)
            runnerup.append(second)
        firstplus = []
        firstminus = []
        secondplus = []
        secondminus = []
        for slot in range(4):
            positive = cell(bias=-6.0)
            negative = cell(bias=-2.0)
            edge(nearest[slot], positive, 4.0)
            edge(values[slot], positive, 4.0)
            edge(nearest[slot], negative, 4.0)
            edge(valuesi[slot], negative, -4.0)
            firstplus.append(positive)
            firstminus.append(negative)
            positive = cell(bias=-6.0)
            negative = cell(bias=-2.0)
            edge(runnerup[slot], positive, 4.0)
            edge(values[slot], positive, 4.0)
            edge(runnerup[slot], negative, 4.0)
            edge(valuesi[slot], negative, -4.0)
            secondplus.append(positive)
            secondminus.append(negative)
        local = cell()
        for proximity in close:
            edge(proximity, local, 4.0)
        agreeplus = cell(bias=-8.0)
        agreeminus = cell(bias=-8.0)
        port(74, agreeplus, 4.0)
        port(74, agreeminus, 4.0)
        for slot in range(4):
            edge(firstplus[slot], agreeplus, 4.0)
            edge(secondplus[slot], agreeplus, 4.0)
            edge(firstminus[slot], agreeminus, 4.0)
            edge(secondminus[slot], agreeminus, 4.0)
        valid = cell(bias=-1.0)
        edge(local, valid, 4.0)
        edge(agreeplus, valid, 4.0)
        edge(agreeminus, valid, 4.0)
        return [valid, firstplus, firstminus]

    left = side(0)
    right = side(36)
    leftout = cell(bias=-7.0)
    rightout = cell(bias=-7.0)
    edge(left[0], leftout, 2.0)
    edge(right[0], leftout, 2.0)
    edge(left[0], rightout, 2.0)
    edge(right[0], rightout, 2.0)
    for slot in range(4):
        edge(left[1][slot], leftout, 2.0)
        edge(right[2][slot], leftout, 2.0)
        edge(right[1][slot], rightout, 2.0)
        edge(left[2][slot], rightout, 2.0)
    return {"neurons": neurons, "synapses": synapses,
            "inputs": inputs, "outputs": [leftout, rightout]}