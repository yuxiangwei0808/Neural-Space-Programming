def build():
    neurons = []
    synapses = []
    inputs = []

    def neuron(kind, bias=0.0, tau=0.1):
        index = len(neurons)
        neurons.append({"type": kind, "tau": tau, "bias": bias})
        return index

    def edge(source, destination, weight):
        synapses.append([source, destination, weight])

    def port(source, destination, weight):
        inputs.append([source, destination, weight])

    stimulus = neuron("I")
    for p in range(72):
        port(p, stimulus, 1.0)
    outcome = neuron("I")
    port(72, outcome, 12.0)
    port(73, outcome, 12.0)

    traces = []
    for p in range(36):
        cell = neuron("E", 0.0, 1.0)
        port(p, cell, 12.0)
        traces.append(cell)

    occupied = []
    occupied_i = []
    selected = []
    for a in range(4):
        cell = neuron("E", -0.5)
        edge(cell, cell, 2.0)
        occupied.append(cell)
        copy = neuron("I")
        edge(cell, copy, 1.0)
        occupied_i.append(copy)
        cell = neuron("E", -0.5)
        edge(cell, cell, 2.0)
        edge(stimulus, cell, -8.0)
        selected.append(cell)

    for a in range(4):
        bias = 1.0
        if a > 0:
            bias = -5.0
        available = neuron("E", bias)
        edge(occupied_i[a], available, -12.0)
        if a > 0:
            edge(occupied[a - 1], available, 6.0)
        trigger = neuron("E", -8.0)
        edge(available, trigger, 6.0)
        port(72, trigger, 6.0)
        port(73, trigger, 6.0)
        edge(trigger, selected[a], 6.0)
        commit = neuron("E", -2.0)
        edge(selected[a], commit, 6.0)
        edge(outcome, commit, -12.0)
        edge(commit, occupied[a], 6.0)

    memories = []
    for a in range(4):
        row = []
        for p in range(36):
            bit = neuron("E", -0.5)
            edge(bit, bit, 2.0)
            write = neuron("E", -8.0)
            edge(traces[p], write, 8.0)
            edge(selected[a], write, 7.0)
            edge(write, bit, 6.0)
            row.append(bit)
        memories.append(row)

    overlaps = []
    overlaps_i = []
    counts_i = []
    for side in range(2):
        count = neuron("I")
        counts_i.append(count)
        for p in range(36):
            presence = neuron("E", -4.0)
            port(36 * side + p, presence, 12.0)
            edge(presence, count, 1.0 / 12.0)
        row = []
        inverse_row = []
        for a in range(4):
            total = neuron("E")
            inverse = neuron("I")
            row.append(total)
            inverse_row.append(inverse)
            for p in range(36):
                coincidence = neuron("E", -8.0)
                edge(memories[a][p], coincidence, 6.0)
                port(36 * side + p, coincidence, 6.1)
                edge(coincidence, total, 1.0 / 6.0)
                edge(coincidence, inverse, 1.0 / 6.0)
        overlaps.append(row)
        overlaps_i.append(inverse_row)

    values = []
    values_i = []
    for a in range(4):
        exact = neuron("E", -8.0)
        edge(overlaps[0][a], exact, 9.0)
        eligibility = neuron("E", 0.0, 1.0)
        edge(exact, eligibility, 1.0)
        eligible = neuron("E", -1.0)
        edge(eligibility, eligible, 8.0)
        value = neuron("E", -0.5)
        edge(value, value, 2.0)
        inverse = neuron("I")
        edge(value, inverse, 1.0)
        values.append(value)
        values_i.append(inverse)
        positive = neuron("E", -8.0)
        negative = neuron("I", -8.0)
        for gate in [positive, negative]:
            edge(eligible, gate, 6.0)
            edge(selected[a], gate, 6.0)
        port(72, positive, 6.0)
        port(73, negative, 6.0)
        edge(positive, value, 8.0)
        edge(negative, value, -8.0)

    evidence = []
    for side in range(2):
        positive_evidence = neuron("E")
        negative_evidence = neuron("E")
        evidence.append([positive_evidence, negative_evidence])
        comparisons = []
        for a in range(4):
            row = []
            for b in range(4):
                cell = -1
                if a != b:
                    cell = neuron("E", -0.5)
                    edge(overlaps[side][a], cell, 12.0)
                    edge(overlaps_i[side][b], cell, -12.0)
                row.append(cell)
            comparisons.append(row)

        for a in range(4):
            close = neuron("E", -2.75)
            edge(overlaps[side][a], close, 12.0)
            edge(counts_i[side], close, -12.0)
            nearest = neuron("E", -8.0)
            edge(close, nearest, 2.5)
            for b in range(4):
                if a != b:
                    edge(comparisons[a][b], nearest, 2.5)
            positive = neuron("E", -8.0)
            edge(nearest, positive, 6.0)
            edge(values[a], positive, 6.0)
            edge(positive, positive_evidence, 1.0)
            negative = neuron("E", -2.0)
            edge(nearest, negative, 6.0)
            edge(values_i[a], negative, -6.0)
            edge(negative, negative_evidence, 1.0)

        for a in range(4):
            for b in range(a + 1, 4):
                nearest_pair = neuron("E", -8.0)
                for c in range(4):
                    if c != a and c != b:
                        edge(comparisons[a][c], nearest_pair, 2.5)
                        edge(comparisons[b][c], nearest_pair, 2.5)
                positive = neuron("E", -8.0)
                edge(nearest_pair, positive, 2.5)
                edge(values[a], positive, 2.5)
                edge(values[b], positive, 2.5)
                port(74, positive, 2.5)
                edge(positive, positive_evidence, 1.0)
                negative = neuron("E", -3.0)
                edge(nearest_pair, negative, 2.5)
                edge(values_i[a], negative, -2.5)
                edge(values_i[b], negative, -2.5)
                port(74, negative, 2.5)
                edge(negative, negative_evidence, 1.0)

    left = neuron("E", -8.0)
    right = neuron("E", -8.0)
    edge(evidence[0][0], left, 6.0)
    edge(evidence[1][1], left, 6.0)
    edge(evidence[1][0], right, 6.0)
    edge(evidence[0][1], right, 6.0)
    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": [left, right]}