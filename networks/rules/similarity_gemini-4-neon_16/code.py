def addNeuron(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx


def addSyn(synapses, src, dst, weight):
    synapses.append([src, dst, weight])


def addInp(inputs, port, dst, weight):
    inputs.append([port, dst, weight])


def buildSide(neurons, synapses, inputs, portOffset, mem, occBar, val):
    xI = []
    for r in range(36):
        xi = addNeuron(neurons, "I", 0.1, -1.5)
        xI.append(xi)
        addInp(inputs, portOffset + r, xi, 5.0)

    conjC = []
    for s in range(4):
        cRow = []
        for r in range(36):
            c = addNeuron(neurons, "E", 0.1, -8.0)
            cRow.append(c)
            addInp(inputs, portOffset + r, c, 6.0)
            addSyn(synapses, mem[s][r], c, 6.0)
        conjC.append(cRow)

    d2 = []
    d4 = []
    d6 = []
    for s in range(4):
        n2 = addNeuron(neurons, "E", 0.1, -6.5)
        n4 = addNeuron(neurons, "E", 0.1, -2.5)
        n6 = addNeuron(neurons, "E", 0.1, 1.5)
        d2.append(n2)
        d4.append(n4)
        d6.append(n6)
        addSyn(synapses, occBar[s], n2, -12.0)
        addSyn(synapses, occBar[s], n4, -12.0)
        addSyn(synapses, occBar[s], n6, -12.0)
        for r in range(36):
            addSyn(synapses, conjC[s][r], n2, 4.0)
            addSyn(synapses, conjC[s][r], n4, 4.0)
            addSyn(synapses, conjC[s][r], n6, 4.0)
            addSyn(synapses, xI[r], n2, -2.0)
            addSyn(synapses, xI[r], n4, -2.0)
            addSyn(synapses, xI[r], n6, -2.0)

    naGe1E = addNeuron(neurons, "E", 0.1, -1.5)
    naGe1I = addNeuron(neurons, "I", 0.1, -1.5)
    naGe2I = addNeuron(neurons, "I", 0.1, -5.5)
    nbGe1E = addNeuron(neurons, "E", 0.1, -1.5)
    ncGe2I = addNeuron(neurons, "I", 0.1, -5.5)
    for s in range(4):
        addSyn(synapses, d2[s], naGe1E, 4.0)
        addSyn(synapses, d2[s], naGe1I, 4.0)
        addSyn(synapses, d2[s], naGe2I, 4.0)
        addSyn(synapses, d4[s], nbGe1E, 4.0)
        addSyn(synapses, d6[s], ncGe2I, 4.0)

    avClose = []
    avFar = []
    for s in range(4):
        ac = addNeuron(neurons, "E", 0.1, -8.0)
        addSyn(synapses, d2[s], ac, 6.0)
        addSyn(synapses, val[s], ac, 6.0)
        avClose.append(ac)
        af = addNeuron(neurons, "E", 0.1, -8.0)
        addSyn(synapses, d4[s], af, 6.0)
        addSyn(synapses, val[s], af, 6.0)
        avFar.append(af)

    validClose = addNeuron(neurons, "E", 0.1, -2.0)
    addSyn(synapses, naGe1E, validClose, 6.0)
    addSyn(synapses, naGe2I, validClose, -8.0)

    validFar = addNeuron(neurons, "E", 0.1, -8.0)
    addInp(inputs, 74, validFar, 6.0)
    addSyn(synapses, nbGe1E, validFar, 6.0)
    addSyn(synapses, naGe1I, validFar, -10.0)
    addSyn(synapses, ncGe2I, validFar, -10.0)

    appCloseValid = addNeuron(neurons, "E", 0.1, -1.5)
    for s in range(4):
        addSyn(synapses, avClose[s], appCloseValid, 4.0)
    addSyn(synapses, naGe2I, appCloseValid, -12.0)

    appFarValid = addNeuron(neurons, "E", 0.1, -7.5)
    addInp(inputs, 74, appFarValid, 6.0)
    for s in range(4):
        addSyn(synapses, avFar[s], appFarValid, 4.0)
    addSyn(synapses, naGe1I, appFarValid, -12.0)
    addSyn(synapses, ncGe2I, appFarValid, -12.0)

    return (validClose, validFar, appCloseValid, appFarValid)


def build():
    neurons = []
    synapses = []
    inputs = []

    odorAnyI = addNeuron(neurons, "I", 0.1, -1.5)
    for p in range(72):
        addInp(inputs, p, odorAnyI, 4.0)

    outAnyI = addNeuron(neurons, "I", 0.1, -2.0)
    addInp(inputs, 72, outAnyI, 6.0)
    addInp(inputs, 73, outAnyI, 6.0)

    silTimer = addNeuron(neurons, "E", 0.4, 1.0)
    addSyn(synapses, odorAnyI, silTimer, -12.0)
    addSyn(synapses, outAnyI, silTimer, -12.0)

    bufResetI = addNeuron(neurons, "I", 0.1, -5.5)
    addSyn(synapses, silTimer, bufResetI, 10.0)
    addSyn(synapses, odorAnyI, bufResetI, -12.0)
    addSyn(synapses, outAnyI, bufResetI, -12.0)

    buf = []
    for r in range(36):
        b = addNeuron(neurons, "E", 0.1, -3.0)
        buf.append(b)
        addSyn(synapses, b, b, 6.0)
        addInp(inputs, r, b, 2.5)
        addInp(inputs, 36 + r, b, 2.5)
        addSyn(synapses, bufResetI, b, -10.0)

    occPre = []
    commit = []
    occ = []
    occI = []
    occBar = []
    firstEmpty = []
    alloc = []
    match = []
    sel = []
    vSet = []
    vRst = []
    val = []

    for s in range(4):
        occPre.append(addNeuron(neurons, "E", 0.1, -2.0))
        commit.append(addNeuron(neurons, "E", 0.1, -2.0))
        occ.append(addNeuron(neurons, "E", 0.1, -2.0))
        occI.append(addNeuron(neurons, "I", 0.1, -2.0))
        occBar.append(addNeuron(neurons, "I", 0.1, 3.0))
        feBias = 3.0 if s == 0 else -2.0
        firstEmpty.append(addNeuron(neurons, "E", 0.1, feBias))
        alloc.append(addNeuron(neurons, "E", 0.1, -8.0))
        match.append(addNeuron(neurons, "E", 0.1, -7.0))
        sel.append(addNeuron(neurons, "E", 0.1, -2.0))
        vSet.append(addNeuron(neurons, "E", 0.1, -8.0))
        vRst.append(addNeuron(neurons, "I", 0.1, -8.0))
        val.append(addNeuron(neurons, "E", 0.1, -2.0))

    for s in range(4):
        addSyn(synapses, occPre[s], occPre[s], 5.0)
        addSyn(synapses, alloc[s], occPre[s], 6.0)

        addSyn(synapses, occPre[s], commit[s], 5.0)
        addSyn(synapses, outAnyI, commit[s], -10.0)

        addSyn(synapses, occ[s], occ[s], 5.0)
        addSyn(synapses, commit[s], occ[s], 6.0)

        addSyn(synapses, occ[s], occI[s], 6.0)
        addSyn(synapses, occI[s], occBar[s], -6.0)

        addSyn(synapses, occI[s], firstEmpty[s], -6.0)
        if s > 0:
            addSyn(synapses, occ[s - 1], firstEmpty[s], 6.0)

        addSyn(synapses, firstEmpty[s], alloc[s], 6.0)
        addInp(inputs, 72, alloc[s], 6.0)
        addInp(inputs, 73, alloc[s], 6.0)

        addSyn(synapses, occBar[s], match[s], -12.0)

        addSyn(synapses, firstEmpty[s], sel[s], 6.0)
        addSyn(synapses, match[s], sel[s], 6.0)

        addSyn(synapses, sel[s], vSet[s], 6.0)
        addInp(inputs, 72, vSet[s], 6.0)

        addSyn(synapses, sel[s], vRst[s], 6.0)
        addInp(inputs, 73, vRst[s], 6.0)

        addSyn(synapses, val[s], val[s], 5.0)
        addSyn(synapses, vSet[s], val[s], 7.0)
        addSyn(synapses, vRst[s], val[s], -9.0)

    mem = []
    for s in range(4):
        mRow = []
        for r in range(36):
            m = addNeuron(neurons, "E", 0.1, -7.0)
            mRow.append(m)
            addSyn(synapses, m, m, 12.0)
            addSyn(synapses, buf[r], m, 5.5)
            addSyn(synapses, alloc[s], m, 5.5)
            k = addNeuron(neurons, "E", 0.1, -8.0)
            addSyn(synapses, buf[r], k, 6.0)
            addSyn(synapses, m, k, 6.0)
            addSyn(synapses, k, match[s], 1.5)
        mem.append(mRow)

    sideL = buildSide(neurons, synapses, inputs, 0, mem, occBar, val)
    sideR = buildSide(neurons, synapses, inputs, 36, mem, occBar, val)

    outL = addNeuron(neurons, "E", 0.1, -8.0)
    addSyn(synapses, sideR[0], outL, 6.0)
    addSyn(synapses, sideR[1], outL, 6.0)
    addSyn(synapses, sideL[2], outL, 6.0)
    addSyn(synapses, sideL[3], outL, 6.0)

    outR = addNeuron(neurons, "E", 0.1, -8.0)
    addSyn(synapses, sideL[0], outR, 6.0)
    addSyn(synapses, sideL[1], outR, 6.0)
    addSyn(synapses, sideR[2], outR, 6.0)
    addSyn(synapses, sideR[3], outR, 6.0)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [outL, outR],
    }