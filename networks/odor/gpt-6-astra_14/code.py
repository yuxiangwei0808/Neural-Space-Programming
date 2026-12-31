def unit(neurons, kind, tau, bias):
    neurons.append({"type": kind, "tau": tau, "bias": bias})
    return len(neurons) - 1

def bank(neurons, count, kind, tau, bias):
    result = []
    for j in range(count):
        result.append(unit(neurons, kind, tau, bias))
    return result

def grid(neurons, rows, columns, kind, tau, bias):
    result = []
    for j in range(rows):
        result.append(bank(neurons, columns, kind, tau, bias))
    return result

def wire(edges, source, destination, weight):
    edges.append([source, destination, weight])

def build():
    neurons = []
    synapses = []
    inputs = []
    trace = bank(neurons, 36, "E", 1.0, 0.0)
    feature = bank(neurons, 36, "E", 0.1, -1.5)
    memory = grid(neurons, 4, 36, "E", 0.1, -8.0)
    eligibility = grid(neurons, 4, 36, "E", 0.1, -8.0)
    matches = []
    for side in range(2):
        matches.append(grid(neurons, 4, 36, "E", 0.1, -8.0))
    presence = grid(neurons, 2, 36, "E", 0.1, -1.0)
    count = grid(neurons, 2, 4, "E", 0.1, 0.0)
    opposing = grid(neurons, 2, 4, "I", 0.1, 0.0)
    total = bank(neurons, 2, "I", 0.1, 0.0)
    comparisons = grid(neurons, 8, 3, "E", 0.1, -0.5)
    valid = grid(neurons, 2, 4, "E", 0.1, -3.0)
    winner = grid(neurons, 2, 4, "E", 0.1, -7.0)
    action = grid(neurons, 2, 4, "E", 0.1, -5.0)
    outputs = bank(neurons, 2, "E", 0.1, 0.0)
    recognized = bank(neurons, 4, "E", 0.1, -8.0)
    pending = bank(neurons, 4, "E", 0.1, -8.0)
    committed = bank(neurons, 4, "E", 0.1, -8.0)
    transfer = bank(neurons, 4, "E", 0.1, -4.0)
    occupied = bank(neurons, 4, "I", 0.1, 0.0)
    writer = bank(neurons, 4, "E", 0.1, -8.0)
    value = bank(neurons, 4, "E", 0.1, -0.5)
    reward = bank(neurons, 4, "E", 0.1, -8.0)
    punishment = bank(neurons, 4, "I", 0.1, -8.0)

    for receptor in range(36):
        wire(inputs, receptor, trace[receptor], 2.0)
        wire(synapses, trace[receptor], feature[receptor], 10.0)
        for side in range(2):
            wire(inputs, 36 * side + receptor, presence[side][receptor], 3.0)
            wire(synapses, presence[side][receptor], total[side], 1.0 / 12.0)

    for slot in range(4):
        wire(synapses, pending[slot], pending[slot], 12.0)
        wire(synapses, committed[slot], committed[slot], 12.0)
        wire(synapses, pending[slot], transfer[slot], 12.0)
        wire(synapses, transfer[slot], committed[slot], 12.0)
        wire(synapses, committed[slot], occupied[slot], 12.0)
        wire(synapses, occupied[slot], writer[slot], -12.0)
        for outcome in range(72, 74):
            wire(inputs, outcome, transfer[slot], -12.0)
            if slot == 0:
                wire(inputs, outcome, pending[slot], 12.0)
                wire(inputs, outcome, writer[slot], 12.0)
            else:
                wire(inputs, outcome, pending[slot], 6.0)
                wire(inputs, outcome, writer[slot], 6.0)
        if slot > 0:
            wire(synapses, committed[slot - 1], pending[slot], 6.0)
            wire(synapses, committed[slot - 1], writer[slot], 6.0)

        wire(synapses, value[slot], value[slot], 2.0)
        wire(synapses, writer[slot], reward[slot], 3.0)
        wire(synapses, writer[slot], punishment[slot], 3.0)
        wire(synapses, recognized[slot], reward[slot], 3.0)
        wire(synapses, recognized[slot], punishment[slot], 3.0)
        wire(inputs, 72, reward[slot], 7.0)
        wire(inputs, 73, punishment[slot], 7.0)
        wire(synapses, reward[slot], value[slot], 12.0)
        wire(synapses, punishment[slot], value[slot], -12.0)

        for receptor in range(36):
            bit = memory[slot][receptor]
            gate = eligibility[slot][receptor]
            wire(synapses, bit, bit, 12.0)
            wire(synapses, writer[slot], bit, 7.0)
            wire(synapses, feature[receptor], bit, 7.0)
            wire(synapses, bit, gate, 7.0)
            wire(synapses, feature[receptor], gate, 7.0)
            wire(synapses, gate, recognized[slot], 1.5)
            for side in range(2):
                match = matches[side][slot][receptor]
                wire(synapses, bit, match, 7.0)
                wire(inputs, 36 * side + receptor, match, 6.0)
                wire(synapses, match, count[side][slot], 1.0 / 6.0)
                wire(synapses, match, opposing[side][slot], 1.0 / 6.0)

    for side in range(2):
        for slot in range(4):
            wire(synapses, count[side][slot], valid[side][slot], 12.0)
            wire(synapses, total[side], valid[side][slot], -12.0)
            wire(inputs, 74, valid[side][slot], 2.0)
            wire(synapses, valid[side][slot], winner[side][slot], 2.0)
            position = 0
            for competitor in range(4):
                if competitor != slot:
                    comparison = comparisons[4 * side + slot][position]
                    position = position + 1
                    wire(synapses, count[side][slot], comparison, 12.0)
                    wire(synapses, opposing[side][competitor], comparison, -12.0)
                    wire(synapses, comparison, winner[side][slot], 2.0)
            wire(synapses, winner[side][slot], action[side][slot], 3.0)
            wire(synapses, value[slot], action[side][slot], 3.0)
            wire(synapses, action[side][slot], outputs[side], 1.0)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}
