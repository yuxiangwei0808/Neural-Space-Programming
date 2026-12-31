def build():
    neurons = []
    synapses = []
    inputs = []

    def cell(kind, bias=0.0, tau=0.1):
        index = len(neurons)
        neurons.append({"type": kind, "tau": tau, "bias": bias})
        return index

    def wire(source, destination, weight):
        synapses.append([source, destination, weight])

    def port(source, destination, weight):
        inputs.append([source, destination, weight])

    present = cell("E")
    adaptation = cell("I", 0.0, 0.5)
    reset = cell("I", -6.0)
    for p in range(72):
        port(p, present, 2.0)
    wire(present, adaptation, 1.0)
    wire(present, reset, 12.0)
    wire(adaptation, reset, -12.0)

    receptors = []
    inhibition = []
    for side in range(2):
        excitation = []
        suppression = []
        for j in range(36):
            a = cell("E", -1.0)
            b = cell("I", -1.0)
            port(36 * side + j, a, 12.0)
            port(36 * side + j, b, 12.0)
            excitation.append(a)
            suppression.append(b)
        receptors.append(excitation)
        inhibition.append(suppression)

    working = []
    for j in range(36):
        a = cell("E")
        wire(a, a, 1.0)
        wire(reset, a, -8.0)
        port(j, a, 12.0)
        working.append(a)

    memories = []
    for slot in range(4):
        pattern = []
        for j in range(36):
            a = cell("E", -3.0)
            wire(a, a, 6.0)
            wire(working[j], a, 2.0)
            pattern.append(a)
        memories.append(pattern)

    training = []
    recognized = []
    recognition = []
    occupied = []
    for slot in range(4):
        matches = []
        for j in range(36):
            a = cell("E", -6.0)
            wire(working[j], a, 4.0)
            wire(memories[slot][j], a, 4.0)
            matches.append(a)
        training.append(matches)
        a = cell("E", -8.0)
        b = cell("I", -8.0)
        c = cell("I", -1.0)
        for j in range(36):
            wire(matches[j], a, 1.5)
            wire(matches[j], b, 1.5)
            wire(memories[slot][j], c, 2.0)
        recognized.append(a)
        recognition.append(b)
        occupied.append(c)

    available = []
    priority = []
    for slot in range(4):
        a = cell("E", 1.0)
        b = cell("I", 1.0)
        wire(occupied[slot], a, -12.0)
        wire(occupied[slot], b, -12.0)
        for earlier in range(slot):
            wire(priority[earlier], a, -12.0)
            wire(priority[earlier], b, -12.0)
        available.append(a)
        priority.append(b)

    addresses = []
    for slot in range(4):
        a = cell("E")
        wire(available[slot], a, 1.0)
        wire(recognized[slot], a, 2.0)
        for other in range(4):
            if other != slot:
                wire(recognition[other], a, -2.0)
        addresses.append(a)

    outcome = cell("E")
    port(72, outcome, 12.0)
    port(73, outcome, 12.0)
    reward = cell("E", 0.0, 0.3)
    punishment = cell("E", 0.0, 0.3)
    port(72, reward, 1.0)
    port(73, punishment, 1.0)

    selected = []
    exclusion = []
    for slot in range(4):
        a = cell("E", -3.0)
        b = cell("I")
        wire(a, a, 6.0)
        wire(a, b, 1.0)
        wire(addresses[slot], a, 2.0)
        wire(outcome, a, 2.0)
        wire(reset, a, -12.0)
        selected.append(a)
        exclusion.append(b)
    for slot in range(4):
        for other in range(4):
            if other != slot:
                wire(exclusion[other], selected[slot], -6.0)

    values = []
    negatives = []
    for slot in range(4):
        write = cell("E", -5.0)
        positive = cell("E", -5.0)
        negative = cell("I", -5.0)
        wire(selected[slot], write, 4.0)
        wire(reward, write, 4.0)
        wire(punishment, write, 4.0)
        wire(selected[slot], positive, 4.0)
        wire(reward, positive, 4.0)
        wire(selected[slot], negative, 4.0)
        wire(punishment, negative, 4.0)
        for j in range(36):
            wire(write, memories[slot][j], 2.0)
        a = cell("E", -0.5)
        b = cell("I")
        wire(a, a, 2.0)
        wire(positive, a, 12.0)
        wire(negative, a, -12.0)
        wire(a, b, 1.0)
        values.append(a)
        negatives.append(b)

    outputs = []
    for side in range(2):
        matches = []
        scores = []
        opposing = []
        for slot in range(4):
            pattern = []
            for j in range(36):
                a = cell("E", -6.0)
                wire(receptors[side][j], a, 4.0)
                wire(memories[slot][j], a, 4.0)
                pattern.append(a)
            matches.append(pattern)
            a = cell("E")
            b = cell("I")
            for j in range(36):
                wire(pattern[j], a, 1.0 / 6.0)
                wire(pattern[j], b, 1.0 / 6.0)
            scores.append(a)
            opposing.append(b)

        positive = []
        negative = []
        for slot in range(4):
            winner = cell("E", 1.0)
            for other in range(4):
                if other != slot:
                    competitor = cell("I", -0.5)
                    wire(scores[other], competitor, 12.0)
                    wire(opposing[slot], competitor, -12.0)
                    wire(competitor, winner, -12.0)
            close = cell("E", -3.0)
            for j in range(36):
                wire(matches[slot][j], close, 2.0)
                wire(inhibition[side][j], close, -1.0)
            port(74, close, 12.0)
            a = cell("E", -10.0)
            b = cell("I", -6.0)
            wire(winner, a, 4.0)
            wire(close, a, 4.0)
            wire(values[slot], a, 4.0)
            wire(winner, b, 4.0)
            wire(close, b, 4.0)
            wire(negatives[slot], b, -4.0)
            positive.append(a)
            negative.append(b)
        output = cell("E", 0.5)
        for slot in range(4):
            wire(positive[slot], output, 0.5)
            wire(negative[slot], output, -0.5)
        outputs.append(output)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}
