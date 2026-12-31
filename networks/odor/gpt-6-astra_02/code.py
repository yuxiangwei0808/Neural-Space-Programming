def build():
    neurons = []
    synapses = []
    inputs = []

    def node(kind='E', tau=0.1, bias=0.0):
        index = len(neurons)
        neurons.append({'type': kind, 'tau': tau, 'bias': bias})
        return index

    def wire(source, destination, weight):
        synapses.append([source, destination, weight])

    def port(source, destination, weight):
        inputs.append([source, destination, weight])

    cues = []
    negatives = []
    for side in range(2):
        row = []
        negrow = []
        for receptor in range(36):
            presence = node(bias=-2.0)
            trace = node(tau=0.7)
            cue = node(bias=-2.4)
            negative = node('I')
            port(36 * side + receptor, presence, 12.0)
            wire(presence, trace, 1.0)
            wire(trace, cue, 12.0)
            wire(cue, negative, 1.0)
            row.append(cue)
            negrow.append(negative)
        cues.append(row)
        negatives.append(negrow)

    flags = []
    flagcopies = []
    writes = []
    locks = []
    for slot in range(4):
        flag = node(bias=-8.0)
        copy = node('I')
        wire(flag, flag, 12.0)
        wire(flag, copy, 12.0)
        port(72, flag, -12.0)
        port(73, flag, -12.0)
        flags.append(flag)
        flagcopies.append(copy)

    for slot in range(4):
        write = node(tau=0.2, bias=0.0 if slot == 0 else -8.0)
        copy = node('I')
        lock = node('I', bias=1.0)
        port(72, write, 8.0)
        port(73, write, 8.0)
        wire(flagcopies[slot], write, -12.0)
        if slot > 0:
            wire(flags[slot - 1], write, 8.0)
        wire(write, flags[slot], 12.0)
        wire(write, copy, 12.0)
        wire(copy, lock, -12.0)
        writes.append(write)
        locks.append(lock)

    memories = []
    for slot in range(4):
        row = []
        for receptor in range(36):
            bit = node(bias=-1.0)
            wire(bit, bit, 6.0)
            wire(cues[0][receptor], bit, 2.0)
            wire(locks[slot], bit, -2.0)
            row.append(bit)
        memories.append(row)

    matches = []
    scores = []
    scorecopies = []
    for side in range(2):
        matchrow = []
        scorerow = []
        copyrow = []
        for slot in range(4):
            bits = []
            score = node()
            copy = node('I')
            for receptor in range(36):
                match = node(bias=-3.0)
                wire(memories[slot][receptor], match, 2.0)
                wire(cues[side][receptor], match, 2.0)
                wire(match, score, 1.0 / 6.0)
                wire(match, copy, 1.0 / 6.0)
                bits.append(match)
            matchrow.append(bits)
            scorerow.append(score)
            copyrow.append(copy)
        matches.append(matchrow)
        scores.append(scorerow)
        scorecopies.append(copyrow)

    values = []
    for slot in range(4):
        recognition = node(bias=-7.0)
        eligible = node()
        reward = node(bias=-8.0)
        punishment = node('I', bias=-8.0)
        value = node(bias=-1.5)
        wire(scores[0][slot], recognition, 8.0)
        wire(recognition, eligible, 8.0)
        wire(writes[slot], eligible, 8.0)
        wire(eligible, reward, 8.0)
        wire(eligible, punishment, 8.0)
        port(72, reward, 8.0)
        port(73, punishment, 8.0)
        wire(value, value, 4.0)
        wire(reward, value, 8.0)
        wire(punishment, value, -8.0)
        values.append(value)

    outputs = []
    for side in range(2):
        output = node()
        outputs.append(output)
        for slot in range(4):
            winner = node(bias=-8.0)
            for other in range(4):
                if other != slot:
                    comparison = node(bias=-0.5)
                    wire(scores[side][slot], comparison, 12.0)
                    wire(scorecopies[side][other], comparison, -12.0)
                    wire(comparison, winner, 4.0)
            quality = node(bias=-7.0)
            for receptor in range(36):
                wire(matches[side][slot][receptor], quality, 4.0)
                wire(negatives[side][receptor], quality, -2.0)
            port(74, quality, 8.0)
            choice = node(bias=-8.0)
            wire(winner, choice, 4.0)
            wire(quality, choice, 4.0)
            wire(values[slot], choice, 4.0)
            wire(choice, output, 1.0)

    return {'neurons': neurons, 'synapses': synapses, 'inputs': inputs, 'outputs': outputs}
