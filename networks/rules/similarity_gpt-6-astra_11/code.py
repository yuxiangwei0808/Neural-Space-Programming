def build():
    neurons = []
    synapses = []
    inputs = []

    def cell(kind, bias):
        index = len(neurons)
        neurons.append({"type": kind, "tau": 0.1, "bias": bias})
        return index

    def group(count, kind, bias):
        result = []
        for j in range(count):
            result.append(cell(kind, bias))
        return result

    def wire(source, destination, weight):
        synapses.append([source, destination, weight])

    def drive(port, destination, weight):
        inputs.append([port, destination, weight])

    cue = cell("E", -0.5)
    for receptor in range(36):
        drive(receptor, cue, 2.0)

    senses = []
    for side in range(2):
        row = group(36, "E", -0.5)
        senses.append(row)
        for receptor in range(36):
            drive(36 * side + receptor, row[receptor], 2.0)

    complements = group(36, "I", -0.5)
    cache = group(36, "E", -0.5)
    clearing = group(36, "I", -2.0)
    for receptor in range(36):
        drive(receptor, complements[receptor], 2.0)
        wire(cue, clearing[receptor], 4.0)
        wire(complements[receptor], clearing[receptor], -4.0)
        wire(cache[receptor], cache[receptor], 2.0)
        wire(senses[0][receptor], cache[receptor], 3.0)
        wire(clearing[receptor], cache[receptor], -4.0)

    memories = []
    for slot in range(4):
        row = group(36, "E", -6.0)
        memories.append(row)
        for receptor in range(36):
            wire(row[receptor], row[receptor], 12.0)
            wire(cache[receptor], row[receptor], 4.0)

    occupied = group(4, "E", -2.0)
    occupiedCopies = group(4, "I", 0.0)
    for slot in range(4):
        wire(occupied[slot], occupied[slot], 8.0)
        wire(occupied[slot], occupiedCopies[slot], 1.0)

    counts = group(2, "I", 0.0)
    for side in range(2):
        for receptor in range(36):
            wire(senses[side][receptor], counts[side], 1.0 / 12.0)

    intersections = []
    for side in range(2):
        rows = []
        for slot in range(4):
            row = group(36, "E", -5.0)
            rows.append(row)
            for receptor in range(36):
                wire(memories[slot][receptor], row[receptor], 3.0)
                wire(senses[side][receptor], row[receptor], 4.0)
        intersections.append(rows)

    distances = []
    for side in range(2):
        levels = []
        for level in range(4):
            row = group(4, "E", 2.0 * level - 5.0)
            levels.append(row)
            for slot in range(4):
                wire(counts[side], row[slot], -12.0)
                for receptor in range(36):
                    wire(intersections[side][slot][receptor], row[slot], 2.0)
        distances.append(levels)

    matched = cell("I", -0.5)
    for slot in range(4):
        wire(distances[0][0][slot], matched, 2.0)

    novel = []
    for slot in range(4):
        if slot == 0:
            node = cell("E", 1.0)
        else:
            node = cell("E", -1.0)
            wire(occupied[slot - 1], node, 2.0)
        novel.append(node)
        wire(occupiedCopies[slot], node, -4.0)
        wire(matched, node, -4.0)

    selection = group(4, "E", 0.0)
    selectionCopies = group(4, "I", 0.0)
    setting = group(4, "E", -7.0)
    resetting = group(4, "I", -3.0)
    address = group(4, "E", -0.5)
    for slot in range(4):
        wire(distances[0][0][slot], selection[slot], 1.0)
        wire(novel[slot], selection[slot], 1.0)
        wire(selection[slot], selectionCopies[slot], 1.0)
        wire(cue, setting[slot], 4.0)
        wire(selection[slot], setting[slot], 4.0)
        wire(cue, resetting[slot], 4.0)
        wire(selectionCopies[slot], resetting[slot], -4.0)
        wire(address[slot], address[slot], 2.0)
        wire(setting[slot], address[slot], 3.0)
        wire(resetting[slot], address[slot], -3.0)

    writing = group(4, "E", -4.0)
    rewarding = group(4, "E", -4.0)
    punishing = group(4, "I", -4.0)
    values = group(4, "E", -0.5)
    for slot in range(4):
        wire(address[slot], writing[slot], 3.0)
        drive(72, writing[slot], 3.0)
        drive(73, writing[slot], 3.0)
        wire(writing[slot], occupied[slot], 4.0)
        for receptor in range(36):
            wire(writing[slot], memories[slot][receptor], 4.0)
        wire(address[slot], rewarding[slot], 3.0)
        wire(address[slot], punishing[slot], 3.0)
        drive(72, rewarding[slot], 3.0)
        drive(73, punishing[slot], 3.0)
        wire(values[slot], values[slot], 2.0)
        wire(rewarding[slot], values[slot], 3.0)
        wire(punishing[slot], values[slot], -3.0)

    exactPresent = group(2, "I", -0.5)
    crowded = group(2, "I", -6.0)
    candidates = []
    for side in range(2):
        for slot in range(4):
            wire(distances[side][0][slot], exactPresent[side], 2.0)
            wire(distances[side][3][slot], crowded[side], 4.0)
        basic = group(4, "E", -1.0)
        extended = group(4, "E", -4.0)
        row = group(4, "E", -0.5)
        candidates.append(row)
        for slot in range(4):
            wire(distances[side][1][slot], basic[slot], 3.0)
            wire(exactPresent[side], basic[slot], -4.0)
            wire(distances[side][2][slot], extended[slot], 3.0)
            wire(crowded[side], extended[slot], -6.0)
            drive(74, extended[slot], 3.0)
            wire(distances[side][0][slot], row[slot], 2.0)
            wire(basic[slot], row[slot], 2.0)
            wire(extended[slot], row[slot], 2.0)

    ambiguous = group(2, "I", -6.0)
    accepted = group(2, "I", -2.0)
    readings = []
    for side in range(2):
        row = group(4, "E", -4.0)
        readings.append(row)
        for slot in range(4):
            wire(candidates[side][slot], ambiguous[side], 4.0)
            wire(candidates[side][slot], accepted[side], 3.0)
            wire(candidates[side][slot], row[slot], 3.0)
            wire(values[slot], row[slot], 3.0)
        wire(ambiguous[side], accepted[side], -12.0)

    declining = cell("I", 3.0)
    for side in range(2):
        wire(accepted[side], declining, -2.0)

    outputs = group(2, "E", -4.0)
    for side in range(2):
        wire(cue, outputs[side], 3.0)
        wire(declining, outputs[side], -12.0)
        for slot in range(4):
            wire(readings[side][slot], outputs[side], 3.0)

    return {"neurons": neurons, "synapses": synapses, "inputs": inputs, "outputs": outputs}