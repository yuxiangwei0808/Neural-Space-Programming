def build():
    neurons = []
    synapses = []
    inputs = []

    def cell(kind, bias):
        neurons.append({'type': kind, 'tau': 0.1, 'bias': bias})
        return len(neurons) - 1

    def layer(size, kind, bias):
        result = []
        for position in range(size):
            result.append(cell(kind, bias))
        return result

    def bank(rows, columns, kind, bias):
        result = []
        for position in range(rows):
            result.append(layer(columns, kind, bias))
        return result

    def wire(source, destination, weight):
        synapses.append([source, destination, weight])

    def port(source, destination, weight):
        inputs.append([source, destination, weight])

    receptors = bank(2, 36, 'E', -1.0)
    differences = bank(2, 36, 'E', -1.0)
    mismatch = cell('I', 0.0)
    odor = cell('E', -0.5)
    delay = cell('E', 0.0)
    conditioning = cell('E', -2.0)
    totals = layer(2, 'I', 0.0)
    patterns = bank(4, 36, 'E', -2.5)
    filled = layer(4, 'E', -1.5)
    filledcopy = layer(4, 'I', 0.0)
    allocation = []
    for slot in range(4):
        allocation.append(cell('E', -1.0 - 2.0 * slot))
    exact = layer(4, 'E', -8.0)
    selection = layer(4, 'E', -2.0)
    selectioncopy = layer(4, 'I', 0.0)
    eligible = layer(4, 'E', -1.5)
    fillgate = layer(4, 'E', -2.0)
    positivegate = layer(4, 'E', -2.0)
    negativegate = layer(4, 'I', -2.0)
    value = layer(4, 'E', -1.5)
    coincidence = []
    for side in range(2):
        coincidence.append(bank(4, 36, 'E', -1.0))
    scores = bank(2, 4, 'E', 0.5)
    positive = bank(2, 4, 'E', 0.0)
    negative = bank(2, 4, 'I', 0.0)
    winners = bank(2, 4, 'E', -6.0)
    near = bank(2, 4, 'E', -5.5)
    within = bank(2, 4, 'E', -7.0)
    broad = bank(2, 4, 'E', -5.0)
    anyfour = layer(2, 'E', 0.0)
    ambiguity = layer(2, 'I', -1.0)
    wide = layer(2, 'E', -2.0)
    confidence = layer(2, 'E', 0.0)
    valid = layer(2, 'E', -2.0)
    chosenvalue = bank(2, 4, 'E', -2.0)
    both = cell('E', -2.0)
    outputs = layer(2, 'E', -4.0)

    for side in range(2):
        for receptor in range(36):
            source = 36 * side + receptor
            opposite = 36 * (1 - side) + receptor
            port(source, receptors[side][receptor], 4.0)
            port(source, differences[side][receptor], 3.0)
            port(opposite, differences[side][receptor], -5.0)
            wire(differences[side][receptor], mismatch, 2.0)
            wire(receptors[side][receptor], odor, 0.25)
            wire(receptors[side][receptor], totals[side], 1.0 / 12.0)
    wire(odor, delay, 1.0)
    wire(delay, conditioning, 4.0)
    wire(mismatch, conditioning, -12.0)
    port(72, conditioning, -12.0)
    port(73, conditioning, -12.0)

    for slot in range(4):
        wire(filled[slot], filled[slot], 4.0)
        wire(filled[slot], filledcopy[slot], 1.0)
        wire(fillgate[slot], filled[slot], 4.0)
        wire(filled[slot], exact[slot], 4.0 / 3.0)
        wire(conditioning, allocation[slot], 2.0)
        wire(filledcopy[slot], allocation[slot], -4.0)
        for previous in range(slot):
            wire(filled[previous], allocation[slot], 2.0)
        port(72, allocation[slot], -12.0)
        port(73, allocation[slot], -12.0)
        wire(allocation[slot], selection[slot], 2.0)
        wire(exact[slot], selection[slot], 2.0)
        wire(conditioning, selection[slot], 2.0)
        port(72, selection[slot], -12.0)
        port(73, selection[slot], -12.0)
        wire(selection[slot], selectioncopy[slot], 1.0)
        wire(selection[slot], eligible[slot], 4.0)
        wire(eligible[slot], eligible[slot], 4.0)
        for other in range(4):
            if other != slot:
                wire(selectioncopy[other], eligible[slot], -6.0)
        wire(eligible[slot], fillgate[slot], 2.0)
        wire(eligible[slot], positivegate[slot], 2.0)
        wire(eligible[slot], negativegate[slot], 2.0)
        port(72, fillgate[slot], 2.0)
        port(73, fillgate[slot], 2.0)
        port(72, positivegate[slot], 2.0)
        port(73, negativegate[slot], 2.0)
        wire(value[slot], value[slot], 4.0)
        wire(positivegate[slot], value[slot], 4.0)
        wire(negativegate[slot], value[slot], -6.0)
        for receptor in range(36):
            memory = patterns[slot][receptor]
            wire(memory, memory, 5.0)
            wire(allocation[slot], memory, 2.3)
            port(receptor, memory, 2.0)
            for side in range(2):
                conjunction = coincidence[side][slot][receptor]
                wire(memory, conjunction, 1.0)
                wire(receptors[side][receptor], conjunction, 1.0)
                wire(conjunction, scores[side][slot], 1.0 / 6.0)
            wire(coincidence[0][slot][receptor], exact[slot], 4.0 / 3.0)

    for side in range(2):
        for slot in range(4):
            score = scores[side][slot]
            wire(totals[side], score, -1.0)
            wire(score, positive[side][slot], 1.0)
            wire(score, negative[side][slot], 1.0)
            for other in range(4):
                if other != slot:
                    comparison = cell('E', -0.5)
                    wire(positive[side][slot], comparison, 12.0)
                    wire(negative[side][other], comparison, -12.0)
                    wire(comparison, winners[side][slot], 3.0)
            wire(score, near[side][slot], 8.0)
            wire(score, within[side][slot], 12.0)
            wire(score, broad[side][slot], 12.0)
            wire(near[side][slot], confidence[side], 1.0)
            wire(within[side][slot], anyfour[side], 1.0)
            wire(broad[side][slot], ambiguity[side], 1.0)
            wire(winners[side][slot], valid[side], 2.0)
            wire(winners[side][slot], chosenvalue[side][slot], 2.0)
            wire(value[slot], chosenvalue[side][slot], 2.0)
            wire(chosenvalue[side][slot], outputs[side], 3.0)
        wire(anyfour[side], wide[side], 2.0)
        wire(ambiguity[side], wide[side], -4.0)
        port(74, wide[side], 2.0)
        wire(wide[side], confidence[side], 1.0)
        wire(confidence[side], valid[side], 2.0)
        wire(valid[side], both, 2.0)
        wire(both, outputs[side], 3.0)

    return {'neurons': neurons, 'synapses': synapses, 'inputs': inputs, 'outputs': outputs}