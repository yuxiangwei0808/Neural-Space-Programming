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

    presence = [[], []]
    for side in range(2):
        for receptor in range(36):
            node = cell("E", -7.0)
            port(36 * side + receptor, node, 12.0)
            presence[side].append(node)

    activity = cell("E", 0.0)
    for receptor in range(72):
        port(receptor, activity, 1.0)

    mismatches = []
    for receptor in range(36):
        for side in range(2):
            node = cell("I", -4.2)
            port(36 * side + receptor, node, 12.0)
            port(36 * (1 - side) + receptor, node, -12.0)
            mismatches.append(node)

    conditioning = cell("E", -2.0)
    conditioningnegative = cell("I", -2.0)
    for node in [conditioning, conditioningnegative]:
        link(activity, node, 4.0)
        for mismatch in mismatches:
            link(mismatch, node, -12.0)

    counts = []
    for side in range(2):
        node = cell("I", 0.0)
        for receptor in range(36):
            link(presence[side][receptor], node, 1.0 / 12.0)
        counts.append(node)

    filled = []
    fillednegative = []
    values = []
    valuesnegative = []
    eligibility = []
    for slot in range(4):
        occupied = cell("E", -0.5)
        occupiednegative = cell("I", 0.0)
        value = cell("E", -0.5)
        valuenegative = cell("I", 0.0)
        trace = cell("E", -0.5)
        link(occupied, occupied, 2.0)
        link(occupied, occupiednegative, 1.0)
        link(value, value, 2.0)
        link(value, valuenegative, 1.0)
        link(trace, trace, 2.0)
        link(conditioningnegative, trace, -3.0)
        filled.append(occupied)
        fillednegative.append(occupiednegative)
        values.append(value)
        valuesnegative.append(valuenegative)
        eligibility.append(trace)

    allocation = []
    memories = []
    for slot in range(4):
        allocate = cell("E", 2.0 - 2.5 * (slot + 1))
        link(conditioning, allocate, 2.5)
        link(fillednegative[slot], allocate, -3.0)
        for previous in range(slot):
            link(filled[previous], allocate, 2.5)
        allocation.append(allocate)
        memory = []
        for receptor in range(36):
            node = cell("E", -4.5)
            link(node, node, 8.0)
            link(allocate, node, 4.0)
            link(presence[0][receptor], node, 4.0)
            memory.append(node)
        memories.append(memory)

    overlaps = [[], []]
    scores = [[], []]
    for side in range(2):
        for slot in range(4):
            matches = []
            for receptor in range(36):
                node = cell("E", -6.0)
                link(presence[side][receptor], node, 4.0)
                link(memories[slot][receptor], node, 4.0)
                matches.append(node)
            overlaps[side].append(matches)
            positive = cell("E", 0.5)
            negative = cell("I", 0.5)
            for node in [positive, negative]:
                link(counts[side], node, -1.0)
                for match in matches:
                    link(match, node, 1.0 / 6.0)
            scores[side].append([positive, negative])

    for slot in range(4):
        recognition = cell("E", -4.5)
        for match in overlaps[0][slot]:
            link(match, recognition, 1.0)
        recognizedtraining = cell("E", -7.0)
        link(recognition, recognizedtraining, 3.0)
        link(conditioning, recognizedtraining, 3.0)
        link(filled[slot], recognizedtraining, 3.0)
        selected = cell("E", 0.0)
        link(allocation[slot], selected, 3.0)
        link(recognizedtraining, selected, 3.0)
        link(selected, eligibility[slot], 6.0)

        appetitive = cell("E", -3.0)
        aversive = cell("I", -3.0)
        outcome = cell("E", -3.0)
        for node in [appetitive, aversive, outcome]:
            link(eligibility[slot], node, 2.0)
        port(72, appetitive, 2.0)
        port(73, aversive, 2.0)
        port(72, outcome, 2.0)
        port(73, outcome, 2.0)
        link(appetitive, values[slot], 4.0)
        link(aversive, values[slot], -4.0)
        link(outcome, filled[slot], 4.0)

    pairs = []
    for first in range(4):
        for second in range(first + 1, 4):
            positive = cell("E", -4.0)
            negative = cell("E", 2.0)
            link(values[first], positive, 3.0)
            link(values[second], positive, 3.0)
            link(valuesnegative[first], negative, -3.0)
            link(valuesnegative[second], negative, -3.0)
            pairs.append([first, second, positive, negative])

    valid = []
    positivewinners = [[], []]
    for side in range(2):
        comparisons = []
        for first in range(4):
            row = []
            for second in range(4):
                if first == second:
                    row.append(-1)
                else:
                    node = cell("E", -0.5)
                    link(scores[side][first][0], node, 12.0)
                    link(scores[side][second][1], node, -12.0)
                    row.append(node)
            comparisons.append(row)

        nearaccepted = []
        faraccepted = []
        for slot in range(4):
            winner = cell("E", -7.0)
            for other in range(4):
                if other != slot:
                    link(comparisons[slot][other], winner, 3.0)
            near = cell("E", -8.0)
            far = cell("E", -6.5)
            link(scores[side][slot][0], near, 11.25)
            link(scores[side][slot][0], far, 12.0)
            nearwinner = cell("E", -4.0)
            farwinner = cell("E", -4.0)
            positivewinner = cell("E", -4.0)
            link(winner, nearwinner, 3.0)
            link(near, nearwinner, 3.0)
            link(winner, farwinner, 3.0)
            link(far, farwinner, 3.0)
            link(winner, positivewinner, 3.0)
            link(values[slot], positivewinner, 3.0)
            nearaccepted.append(nearwinner)
            faraccepted.append(farwinner)
            positivewinners[side].append(positivewinner)

        contextpairs = []
        for pair in pairs:
            first = pair[0]
            second = pair[1]
            nearestpair = cell("E", -8.0)
            for other in range(4):
                if other != first and other != second:
                    link(comparisons[first][other], nearestpair, 2.5)
                    link(comparisons[second][other], nearestpair, 2.5)
            contextual = cell("E", -7.0)
            link(nearestpair, contextual, 3.0)
            link(pair[2], contextual, 3.0)
            link(pair[3], contextual, 3.0)
            port(74, contextual, 3.0)
            contextpairs.append(contextual)

        farpermission = cell("E", -4.0)
        for node in contextpairs:
            link(node, farpermission, 3.0)
        for node in faraccepted:
            link(node, farpermission, 3.0)
        accepted = cell("E", 0.0)
        link(farpermission, accepted, 3.0)
        for node in nearaccepted:
            link(node, accepted, 3.0)
        valid.append(accepted)

    outputs = []
    for side in range(2):
        node = cell("E", -7.0)
        link(valid[0], node, 3.0)
        link(valid[1], node, 3.0)
        for winner in positivewinners[side]:
            link(winner, node, 3.0)
        outputs.append(node)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}