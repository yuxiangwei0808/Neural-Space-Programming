def build():
    neurons = []
    synapses = []
    inputs = []

    def node(kind, bias=0.0, tau=0.1):
        neurons.append({"type": kind, "tau": tau, "bias": bias})
        return len(neurons) - 1

    def bank(count, kind, bias=0.0, tau=0.1):
        result = []
        for j in range(count):
            result.append(node(kind, bias, tau))
        return result

    def connect(source, destination, weight):
        synapses.append([source, destination, weight])

    def port(source, destination, weight):
        inputs.append([source, destination, weight])

    sense = [bank(36, "E", -8.0), bank(36, "E", -8.0)]
    common = bank(36, "E", -7.0)
    conditioning = node("E", -4.5)
    filled = bank(4, "E", -0.5)
    fullcopy = bank(4, "I")
    available = [node("E", 1.5)]
    for j in range(3):
        available.append(node("E", -0.5))
    writer = bank(4, "E", -2.5)
    memory = []
    for j in range(4):
        memory.append(bank(36, "E", -2.5))

    matches = []
    matchcopy = []
    for side in range(2):
        positive = []
        negative = []
        for j in range(4):
            positive.append(bank(36, "E", -2.5))
            negative.append(bank(36, "I", -2.5))
        matches.append(positive)
        matchcopy.append(negative)

    count = bank(2, "I")
    recognition = bank(4, "E", -7.5)
    eligibility = bank(4, "E", -2.5, 1.0)
    outcome = bank(4, "E", -8.0)
    reward = bank(4, "E", -8.0)
    punishment = bank(4, "I", -8.0)
    value = bank(4, "E", -0.5)
    valuecopy = bank(4, "I")

    comparisons = []
    for side in range(2):
        matrix = []
        for j in range(4):
            row = []
            for k in range(4):
                if j == k:
                    row.append(-1)
                else:
                    row.append(node("E", -0.5))
            matrix.append(row)
        comparisons.append(matrix)

    nearest = []
    leading = []
    near = []
    normalpositive = []
    normalnegative = []
    leadingpositive = []
    leadingnegative = []
    for side in range(2):
        nearest.append(bank(4, "E", -4.5))
        leading.append(bank(4, "E", -2.5))
        near.append(bank(4, "E", -2.5))
        normalpositive.append(bank(4, "E", -4.5))
        normalnegative.append(bank(4, "E", -2.5))
        leadingpositive.append(bank(4, "E", -2.5))
        leadingnegative.append(bank(4, "E", -0.5))

    consensuspositive = bank(2, "E", -4.5)
    consensusnegative = bank(2, "E", -4.5)
    trustedpositive = bank(2, "E", -0.5)
    trustednegative = bank(2, "E", -0.5)
    outputs = bank(2, "E", -2.5)

    for receptor in range(36):
        port(receptor, sense[0][receptor], 12.0)
        port(36 + receptor, sense[1][receptor], 12.0)
        port(receptor, common[receptor], 5.0)
        port(36 + receptor, common[receptor], 5.0)
        connect(common[receptor], conditioning, 1.0)

    for j in range(4):
        connect(filled[j], filled[j], 2.0)
        connect(outcome[j], filled[j], 8.0)
        connect(filled[j], fullcopy[j], 1.0)
        connect(fullcopy[j], available[j], -2.0)
        if j > 0:
            connect(filled[j - 1], available[j], 2.0)
        connect(available[j], writer[j], 2.0)
        connect(conditioning, writer[j], 2.0)
        connect(writer[j], eligibility[j], 2.0)
        connect(recognition[j], eligibility[j], 2.0)
        connect(conditioning, eligibility[j], 2.0)
        connect(eligibility[j], outcome[j], 10.0)
        connect(eligibility[j], reward[j], 10.0)
        connect(eligibility[j], punishment[j], 10.0)
        port(72, outcome[j], 6.0)
        port(73, outcome[j], 6.0)
        port(72, reward[j], 6.0)
        port(73, punishment[j], 6.0)
        connect(value[j], value[j], 2.0)
        connect(reward[j], value[j], 8.0)
        connect(punishment[j], value[j], -8.0)
        connect(value[j], valuecopy[j], 1.0)
        for receptor in range(36):
            connect(memory[j][receptor], memory[j][receptor], 4.0)
            connect(sense[0][receptor], memory[j][receptor], 2.0)
            connect(writer[j], memory[j][receptor], 2.0)
            connect(matches[0][j][receptor], recognition[j], 1.5)

    for side in range(2):
        for receptor in range(36):
            connect(sense[side][receptor], count[side], 1.0 / 12.0)
        for j in range(4):
            for receptor in range(36):
                connect(memory[j][receptor], matches[side][j][receptor], 2.0)
                connect(sense[side][receptor], matches[side][j][receptor], 2.0)
                connect(memory[j][receptor], matchcopy[side][j][receptor], 2.0)
                connect(sense[side][receptor], matchcopy[side][j][receptor], 2.0)
                connect(matches[side][j][receptor], near[side][j], 2.0)
            connect(count[side], near[side][j], -12.0)
            for k in range(4):
                if j != k:
                    comparison = comparisons[side][j][k]
                    for receptor in range(36):
                        connect(matches[side][j][receptor], comparison, 2.0)
                        connect(matchcopy[side][k][receptor], comparison, -2.0)
                    connect(comparison, nearest[side][j], 2.0)
                    connect(comparison, leading[side][j], 2.0)

            connect(nearest[side][j], normalpositive[side][j], 2.0)
            connect(near[side][j], normalpositive[side][j], 2.0)
            connect(value[j], normalpositive[side][j], 2.0)
            connect(nearest[side][j], normalnegative[side][j], 2.0)
            connect(near[side][j], normalnegative[side][j], 2.0)
            connect(valuecopy[j], normalnegative[side][j], -2.0)
            connect(leading[side][j], leadingpositive[side][j], 2.0)
            connect(value[j], leadingpositive[side][j], 2.0)
            connect(leading[side][j], leadingnegative[side][j], 2.0)
            connect(valuecopy[j], leadingnegative[side][j], -2.0)
            connect(leadingpositive[side][j], consensuspositive[side], 2.0)
            connect(leadingnegative[side][j], consensusnegative[side], 2.0)
            connect(normalpositive[side][j], trustedpositive[side], 2.0)
            connect(normalnegative[side][j], trustednegative[side], 2.0)

        port(74, consensuspositive[side], 2.0)
        port(74, consensusnegative[side], 2.0)
        connect(consensuspositive[side], trustedpositive[side], 2.0)
        connect(consensusnegative[side], trustednegative[side], 2.0)

    connect(trustedpositive[0], outputs[0], 2.0)
    connect(trustednegative[1], outputs[0], 2.0)
    connect(trustedpositive[1], outputs[1], 2.0)
    connect(trustednegative[0], outputs[1], 2.0)
    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}