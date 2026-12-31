def build():
    neurons = []
    synapses = []
    inputs = []

    def cell(kind, bias=0.0):
        index = len(neurons)
        neurons.append({"type": kind, "tau": 0.1, "bias": float(bias)})
        return index

    def wire(source, destination, weight):
        synapses.append([source, destination, float(weight)])

    def port(source, destination, weight):
        inputs.append([source, destination, float(weight)])

    constant = cell("I", 1.0)
    cues = []
    traces = []
    for side in range(2):
        cue = [cell("E"), cell("I")]
        cues.append(cue)
        bank = []
        for receptor in range(36):
            channel = 36 * side + receptor
            sensor = cell("E", -4.0)
            port(channel, sensor, 12.0)
            port(channel, cue[0], 2.0)
            port(channel, cue[1], 2.0)
            trace = [cell("E", -0.5), cell("I", -0.5)]
            for destination in trace:
                wire(trace[0], destination, 2.0)
                wire(sensor, destination, 6.0)
                wire(cue[1], destination, -4.0)
            bank.append(trace)
        traces.append(bank)

    memories = []
    occupied = []
    selected = []
    targets = []
    writes = []
    values = []
    for slot in range(4):
        occupation = [cell("E", -1.5), cell("I", -1.5)]
        occupied.append(occupation)
        selection = cell("E", -0.5)
        selected.append(selection)
        wire(selection, selection, 2.0)
        wire(cues[0][1], selection, -4.0)
        target = cell("E", -0.5)
        targets.append(target)
        wire(selection, target, 2.0)
        writing = cell("E", -2.5)
        writes.append(writing)
        wire(target, writing, 2.0)
        port(72, writing, 2.0)
        port(73, writing, 2.0)
        for destination in occupation:
            wire(occupation[0], destination, 4.0)
            wire(writing, destination, 3.0)
        memory = []
        for receptor in range(36):
            bit = cell("E", -3.0)
            wire(bit, bit, 6.0)
            wire(traces[0][receptor][0], bit, 2.0)
            wire(writing, bit, 2.5)
            memory.append(bit)
        memories.append(memory)
        reward = cell("E", -2.5)
        punishment = cell("I", -2.5)
        wire(target, reward, 2.0)
        wire(target, punishment, 2.0)
        port(72, reward, 2.0)
        port(73, punishment, 2.0)
        value = cell("E", -0.5)
        wire(value, value, 2.0)
        wire(reward, value, 6.0)
        wire(punishment, value, -6.0)
        values.append(value)

    for slot in range(4):
        chooser = cell("E", -2.0 * slot - 1.0)
        wire(cues[0][0], chooser, 2.0)
        wire(occupied[slot][1], chooser, -2.0)
        for earlier in range(slot):
            wire(occupied[earlier][0], chooser, 2.0)
        wire(chooser, selected[slot], 6.0)

    scores = []
    for side in range(2):
        bank = []
        for slot in range(4):
            score = [cell("E", 0.5), cell("I", 0.5)]
            for receptor in range(36):
                overlap = cell("E", -3.0)
                wire(traces[side][receptor][0], overlap, 2.0)
                wire(memories[slot][receptor], overlap, 2.0)
                for destination in score:
                    wire(overlap, destination, 1.0 / 6.0)
                    wire(traces[side][receptor][1], destination, -1.0 / 12.0)
            bank.append(score)
        scores.append(bank)

    for slot in range(4):
        exact = cell("E", -8.0)
        wire(scores[0][slot][0], exact, 12.0)
        wire(constant, exact, -2.5)
        wire(exact, targets[slot], 2.0)

    valid = []
    appetitive = []
    for side in range(2):
        winners = []
        close = []
        moderate = []
        nearby = []
        for slot in range(4):
            winner = cell("E", -4.5)
            for other in range(4):
                if other != slot:
                    comparison = cell("E", -0.5)
                    wire(scores[side][slot][0], comparison, 12.0)
                    wire(scores[side][other][1], comparison, -12.0)
                    wire(comparison, winner, 2.0)
            winners.append(winner)
            near = cell("E", -8.0)
            middle = cell("E", -6.5)
            neighbor = cell("I", -4.5)
            wire(scores[side][slot][0], near, 12.0)
            wire(scores[side][slot][0], middle, 12.0)
            wire(scores[side][slot][0], neighbor, 12.0)
            close.append(near)
            moderate.append(middle)
            nearby.append(neighbor)
        accepted = []
        positive = []
        for slot in range(4):
            exception = cell("E", -2.5)
            port(74, exception, 2.0)
            wire(moderate[slot], exception, 2.0)
            for other in range(4):
                if other != slot:
                    wire(nearby[other], exception, -2.0)
            allowance = cell("E", -0.5)
            wire(close[slot], allowance, 2.0)
            wire(exception, allowance, 2.0)
            acceptance = cell("E", -2.5)
            wire(winners[slot], acceptance, 2.0)
            wire(allowance, acceptance, 2.0)
            accepted.append(acceptance)
            preference = cell("E", -2.5)
            wire(winners[slot], preference, 2.0)
            wire(values[slot], preference, 2.0)
            positive.append(preference)
        valid.append(accepted)
        appetitive.append(positive)

    outputs = []
    for side in range(2):
        output = cell("E", -4.5)
        for slot in range(4):
            wire(appetitive[side][slot], output, 2.0)
            wire(valid[0][slot], output, 2.0)
            wire(valid[1][slot], output, 2.0)
        outputs.append(output)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}