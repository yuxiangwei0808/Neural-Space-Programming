def build():
    neurons = []
    synapses = []
    inputs = []

    def n(kind, bias=0.0):
        neurons.append({"type": kind, "tau": 0.1, "bias": bias})
        return len(neurons) - 1

    def s(source, destination, weight):
        synapses.append([source, destination, weight])

    def u(port, destination, weight):
        inputs.append([port, destination, weight])

    presence = []
    absence = []
    for side in range(2):
        row = []
        inhibitory = []
        for receptor in range(36):
            a = n("E", -2.0)
            b = n("I", -2.0)
            u(36 * side + receptor, a, 12.0)
            u(36 * side + receptor, b, 12.0)
            row.append(a)
            inhibitory.append(b)
        presence.append(row)
        absence.append(inhibitory)

    differences = []
    for side in range(2):
        for receptor in range(36):
            a = n("I", -1.5)
            u(36 * side + receptor, a, 4.0)
            u(36 * (1 - side) + receptor, a, -4.0)
            differences.append(a)

    bilateral = n("E", -3.0)
    conditioning = n("E", -2.0)
    for port in range(72):
        u(port, bilateral, 0.5)
    for a in differences:
        s(a, bilateral, -12.0)
    s(bilateral, conditioning, 3.0)

    filled = []
    filledi = []
    eligible = []
    write = []
    exact = []
    selected = []
    selectedi = []
    for slot in range(4):
        filled.append(n("E", -3.0))
        filledi.append(n("I"))
        eligible.append(n("E", -0.5))
        if slot == 0:
            write.append(n("E", -1.0))
        else:
            write.append(n("E", -3.0))
        exact.append(n("E", -8.0))
        selected.append(n("E", -5.0))
        selectedi.append(n("I"))

    for slot in range(4):
        s(filled[slot], filled[slot], 5.0)
        s(eligible[slot], filled[slot], 2.0)
        u(72, filled[slot], 2.0)
        u(73, filled[slot], 2.0)
        s(filled[slot], filledi[slot], 1.0)
        s(conditioning, write[slot], 2.0)
        s(filledi[slot], write[slot], -4.0)
        if slot > 0:
            s(filled[slot - 1], write[slot], 2.0)
        s(conditioning, selected[slot], 2.0)
        s(filled[3], selected[slot], 2.0)
        s(exact[slot], selected[slot], 2.0)
        s(write[slot], selectedi[slot], 1.0)
        s(selected[slot], selectedi[slot], 1.0)
        s(eligible[slot], eligible[slot], 2.0)
        s(write[slot], eligible[slot], 4.0)
        s(selected[slot], eligible[slot], 4.0)
        for other in range(4):
            if other != slot:
                s(selectedi[other], eligible[slot], -4.0)

    memories = []
    for slot in range(4):
        row = []
        for receptor in range(36):
            a = n("E", -3.0)
            s(a, a, 5.0)
            s(presence[0][receptor], a, 2.0)
            s(write[slot], a, 2.0)
            row.append(a)
        memories.append(row)

    intersections = []
    scores = []
    scoresi = []
    for slot in range(4):
        sides = []
        totals = []
        inhibitory = []
        for side in range(2):
            row = []
            a = n("E")
            b = n("I")
            totals.append(a)
            inhibitory.append(b)
            for receptor in range(36):
                c = n("E", -8.0)
                s(memories[slot][receptor], c, 6.0)
                s(presence[side][receptor], c, 6.0)
                s(c, a, 1.0 / 6.0)
                s(c, b, 1.0 / 6.0)
                row.append(c)
            sides.append(row)
        intersections.append(sides)
        scores.append(totals)
        scoresi.append(inhibitory)
        s(totals[0], exact[slot], 12.0)

    appetitive = []
    aversive = []
    for slot in range(4):
        a = n("E", -0.5)
        b = n("E", -0.5)
        appetitive.append(a)
        aversive.append(b)
        s(a, a, 2.0)
        s(b, b, 2.0)
        positive = n("E", -6.0)
        positivei = n("I", -6.0)
        negative = n("E", -6.0)
        negativei = n("I", -6.0)
        for gate in [positive, positivei]:
            s(eligible[slot], gate, 4.0)
            u(72, gate, 4.0)
        for gate in [negative, negativei]:
            s(eligible[slot], gate, 4.0)
            u(73, gate, 4.0)
        s(positive, a, 4.0)
        s(negativei, a, -4.0)
        s(negative, b, 4.0)
        s(positivei, b, -4.0)

    outputs = [n("E", 0.5), n("E", 0.5)]
    for side in range(2):
        for slot in range(4):
            winner = n("E", -8.0)
            for other in range(4):
                if other != slot:
                    comparison = n("E", -0.5)
                    s(scores[slot][side], comparison, 12.0)
                    s(scoresi[other][side], comparison, -12.0)
                    s(comparison, winner, 4.0)
            confidence = n("E", -3.0)
            u(74, confidence, 2.0)
            for receptor in range(36):
                s(intersections[slot][side][receptor], confidence, 2.0)
                s(absence[side][receptor], confidence, -1.0)
            positive = n("E", -8.0)
            negative = n("I", -8.0)
            for gate in [positive, negative]:
                s(winner, gate, 4.0)
                s(confidence, gate, 4.0)
            s(appetitive[slot], positive, 4.0)
            s(aversive[slot], negative, 4.0)
            s(positive, outputs[side], 0.5)
            s(negative, outputs[side], -0.5)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}
