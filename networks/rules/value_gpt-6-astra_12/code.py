def build():
    neurons = []
    synapses = []
    inputs = []

    def unit(kind, bias=0.0, tau=0.1):
        neurons.append({"type": kind, "tau": tau, "bias": bias})
        return len(neurons) - 1

    def link(source, destination, weight):
        synapses.append([source, destination, weight])

    def port(number, destination, weight):
        inputs.append([number, destination, weight])

    def latch():
        cell = unit("E", -0.5)
        link(cell, cell, 2.0)
        return cell

    odor = unit("I")
    for p in range(72):
        port(p, odor, 2.0)

    decoded = []
    for side in range(2):
        row = []
        for receptor in range(36):
            p = 36 * side + receptor
            trace = unit("E", 0.0, 0.5)
            present = unit("E", -1.2)
            port(p, trace, 2.0)
            port(p, present, 12.0)
            link(trace, present, 12.0)
            link(odor, present, -6.0)
            row.append(present)
        decoded.append(row)

    known = unit("I")
    outcome = unit("E", 0.0, 0.5)
    after = unit("E", -1.0)
    port(72, outcome, 1.0)
    port(73, outcome, 1.0)
    link(outcome, after, 8.0)
    port(72, after, -12.0)
    port(73, after, -12.0)

    filled = []
    selection = []
    values = []
    negativeValues = []
    exact = []
    for j in range(4):
        occupied = latch()
        occupiedCopy = unit("I")
        pending = latch()
        if j == 0:
            select = unit("E", -4.0)
        else:
            select = unit("E", -8.0)
            link(filled[j - 1], select, 4.0)
        commit = unit("E", -6.0)
        value = latch()
        valueCopy = unit("I")
        identity = unit("E", -5.0)
        reward = unit("E", -8.0)
        punishment = unit("I", -8.0)

        link(occupied, occupiedCopy, 1.0)
        link(occupiedCopy, select, -12.0)
        link(known, select, -12.0)
        port(72, select, 6.0)
        port(73, select, 6.0)
        link(select, pending, 8.0)
        link(pending, commit, 4.0)
        link(after, commit, 4.0)
        link(commit, occupied, 8.0)
        link(value, valueCopy, 1.0)
        link(identity, known, 2.0)
        link(identity, reward, 4.0)
        link(identity, punishment, 4.0)
        link(select, reward, 4.0)
        link(select, punishment, 4.0)
        port(72, reward, 6.0)
        port(73, punishment, 6.0)
        link(reward, value, 8.0)
        link(punishment, value, -12.0)

        filled.append(occupied)
        selection.append(select)
        values.append(value)
        negativeValues.append(valueCopy)
        exact.append(identity)

    memories = []
    for j in range(4):
        row = []
        for receptor in range(36):
            bit = latch()
            write = unit("E", -6.0)
            link(decoded[0][receptor], write, 4.0)
            link(selection[j], write, 4.0)
            link(write, bit, 8.0)
            row.append(bit)
        memories.append(row)

    appetitive = []
    invalid = []
    for side in range(2):
        count = unit("I")
        for receptor in range(36):
            link(decoded[side][receptor], count, 1.0 / 12.0)

        matches = []
        overlaps = []
        winners = []
        top = []
        close = []
        broad = []
        for j in range(4):
            overlap = unit("I")
            winner = unit("E", 1.0)
            rank = unit("E", 3.0)
            near = unit("E", -2.5)
            wide = unit("E", -0.5)
            row = []
            for receptor in range(36):
                match = unit("E", -6.0)
                link(memories[j][receptor], match, 4.0)
                link(decoded[side][receptor], match, 4.0)
                link(match, overlap, 1.0 / 6.0)
                link(match, near, 2.0)
                link(match, wide, 2.0)
                if side == 0:
                    link(match, exact[j], 2.0)
                row.append(match)
            link(count, near, -12.0)
            link(count, wide, -12.0)
            if side == 0:
                link(count, exact[j], -12.0)
            matches.append(row)
            overlaps.append(overlap)
            winners.append(winner)
            top.append(rank)
            close.append(near)
            broad.append(wide)

        for j in range(4):
            for competitor in range(4):
                if competitor != j:
                    comparison = unit("I", 1.0)
                    for receptor in range(36):
                        link(matches[competitor][receptor], comparison, 2.0)
                    link(overlaps[j], comparison, -12.0)
                    link(comparison, winners[j], -2.0)
                    link(comparison, top[j], -2.0)

        chosenPositive = []
        ordinary = []
        extended = []
        samePositive = unit("E", -5.0)
        sameNegative = unit("E", -5.0)
        for j in range(4):
            choice = unit("E", -6.0)
            link(winners[j], choice, 4.0)
            link(values[j], choice, 4.0)
            chosenPositive.append(choice)

            reliable = unit("I", -6.0)
            link(winners[j], reliable, 4.0)
            link(close[j], reliable, 4.0)
            ordinary.append(reliable)

            candidate = unit("E", -6.0)
            link(winners[j], candidate, 4.0)
            link(broad[j], candidate, 4.0)
            extended.append(candidate)

            positive = unit("E", -6.0)
            negative = unit("E", -2.0)
            link(top[j], positive, 4.0)
            link(values[j], positive, 4.0)
            link(top[j], negative, 4.0)
            link(negativeValues[j], negative, -4.0)
            link(positive, samePositive, 4.0)
            link(negative, sameNegative, 4.0)

        contextual = unit("I", -7.0)
        port(74, contextual, 3.0)
        link(samePositive, contextual, 3.0)
        link(sameNegative, contextual, 3.0)
        for j in range(4):
            link(extended[j], contextual, 3.0)

        veto = unit("I", 2.0)
        for j in range(4):
            link(ordinary[j], veto, -4.0)
        link(contextual, veto, -4.0)
        invalid.append(veto)
        appetitive.append(chosenPositive)

    outputs = []
    for side in range(2):
        output = unit("E", -0.5)
        for j in range(4):
            link(appetitive[side][j], output, 2.0)
        link(invalid[0], output, -3.0)
        link(invalid[1], output, -3.0)
        outputs.append(output)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}