def addN(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx


def addS(synapses, src, dst, w):
    synapses.append([src, dst, w])


def addI(inputs, port, dst, w):
    inputs.append([port, dst, w])


def build():
    neurons = []
    synapses = []
    inputs = []
    tau = 0.1

    constI = addN(neurons, "I", tau, 2.0)
    odorOnI = addN(neurons, "I", tau, -4.0)
    outcomeOnI = addN(neurons, "I", tau, -2.0)

    for i in range(36):
        addI(inputs, i, odorOnI, 12.0)
    addI(inputs, 72, outcomeOnI, 12.0)
    addI(inputs, 73, outcomeOnI, 12.0)

    xEL = []
    xIL = []
    xIR = []
    buf = []
    for i in range(36):
        el = addN(neurons, "E", tau, -4.0)
        il = addN(neurons, "I", tau, -4.0)
        ir = addN(neurons, "I", tau, -4.0)
        b = addN(neurons, "E", tau, -2.0)
        xEL.append(el)
        xIL.append(il)
        xIR.append(ir)
        buf.append(b)
        addI(inputs, i, el, 12.0)
        addI(inputs, i, il, 12.0)
        addI(inputs, 36 + i, ir, 12.0)
        addS(synapses, b, b, 4.0)
        addS(synapses, el, b, 8.0)
        addS(synapses, odorOnI, b, -4.0)

    mem = []
    pendO = []
    commO = []
    commOI = []
    emptyI = []
    valPos = []
    valNeg = []
    bufAnd = []
    matchE = []
    matchI = []
    isFree = []
    newSlot = []
    gateAppE = []
    gateAppI = []
    gateAvE = []
    gateAvI = []

    for s in range(4):
        ms = []
        bas = []
        for i in range(36):
            ms.append(addN(neurons, "E", tau, -5.0))
            bas.append(addN(neurons, "E", tau, -6.0))
        mem.append(ms)
        bufAnd.append(bas)
        pendO.append(addN(neurons, "E", tau, -3.0))
        commO.append(addN(neurons, "E", tau, -2.0))
        commOI.append(addN(neurons, "I", tau, -2.0))
        emptyI.append(addN(neurons, "I", tau, 2.0))
        valPos.append(addN(neurons, "E", tau, -2.0))
        valNeg.append(addN(neurons, "E", tau, -2.0))
        matchE.append(addN(neurons, "E", tau, -7.5))
        matchI.append(addN(neurons, "I", tau, -7.5))
        if s == 0:
            isFree.append(addN(neurons, "E", tau, 2.0))
        else:
            isFree.append(addN(neurons, "E", tau, -2.0))
        newSlot.append(addN(neurons, "E", tau, -7.0))
        gateAppE.append(addN(neurons, "E", tau, -8.0))
        gateAppI.append(addN(neurons, "I", tau, -8.0))
        gateAvE.append(addN(neurons, "E", tau, -8.0))
        gateAvI.append(addN(neurons, "I", tau, -8.0))

    for s in range(4):
        for i in range(36):
            m = mem[s][i]
            ba = bufAnd[s][i]
            addS(synapses, m, m, 12.0)
            addS(synapses, buf[i], m, 4.0)
            addS(synapses, newSlot[s], m, 4.0)
            addS(synapses, buf[i], ba, 4.0)
            addS(synapses, m, ba, 4.0)
            addS(synapses, ba, matchE[s], 1.5)
            addS(synapses, ba, matchI[s], 1.5)

        addS(synapses, emptyI[s], matchE[s], -10.0)
        addS(synapses, emptyI[s], matchI[s], -10.0)

        addS(synapses, pendO[s], pendO[s], 8.0)
        addS(synapses, newSlot[s], pendO[s], 6.0)

        addS(synapses, commO[s], commO[s], 8.0)
        addS(synapses, pendO[s], commO[s], 4.0)
        addS(synapses, outcomeOnI, commO[s], -6.0)

        addS(synapses, commO[s], commOI[s], 6.0)
        addS(synapses, commOI[s], emptyI[s], -6.0)

        if s > 0:
            addS(synapses, commO[s - 1], isFree[s], 4.0)
        addS(synapses, commOI[s], isFree[s], -6.0)
        for k in range(4):
            addS(synapses, matchI[k], isFree[s], -6.0)

        addI(inputs, 72, newSlot[s], 6.0)
        addI(inputs, 73, newSlot[s], 6.0)
        addS(synapses, isFree[s], newSlot[s], 4.0)

        addI(inputs, 72, gateAppE[s], 7.0)
        addS(synapses, isFree[s], gateAppE[s], 3.0)
        addS(synapses, matchE[s], gateAppE[s], 3.0)

        addI(inputs, 72, gateAppI[s], 7.0)
        addS(synapses, isFree[s], gateAppI[s], 3.0)
        addS(synapses, matchE[s], gateAppI[s], 3.0)

        addI(inputs, 73, gateAvE[s], 7.0)
        addS(synapses, isFree[s], gateAvE[s], 3.0)
        addS(synapses, matchE[s], gateAvE[s], 3.0)

        addI(inputs, 73, gateAvI[s], 7.0)
        addS(synapses, isFree[s], gateAvI[s], 3.0)
        addS(synapses, matchE[s], gateAvI[s], 3.0)

        addS(synapses, valPos[s], valPos[s], 4.0)
        addS(synapses, gateAppE[s], valPos[s], 6.0)
        addS(synapses, gateAvI[s], valPos[s], -8.0)

        addS(synapses, valNeg[s], valNeg[s], 4.0)
        addS(synapses, gateAvE[s], valNeg[s], 6.0)
        addS(synapses, gateAppI[s], valNeg[s], -8.0)

    xISides = [xIL, xIR]
    validSide = []
    hasAppE = []
    hasAppI = []
    hasAvE = []
    hasAvI = []

    for h in range(2):
        portOff = 36 * h
        xI = xISides[h]

        ge4 = []
        ge3 = []
        ge2 = []
        ge0 = []

        for s in range(4):
            g4 = addN(neurons, "E", tau, -4.5)
            g3 = addN(neurons, "E", tau, -7.5)
            g2 = addN(neurons, "E", tau, -4.5)
            g0 = addN(neurons, "E", tau, 3.0)
            ge4.append(g4)
            ge3.append(g3)
            ge2.append(g2)
            ge0.append(g0)

            addS(synapses, constI, g4, -6.0)
            addS(synapses, emptyI[s], g4, -12.0)
            addS(synapses, emptyI[s], g3, -12.0)
            addS(synapses, emptyI[s], g2, -12.0)
            addS(synapses, emptyI[s], g0, -12.0)

            for i in range(36):
                at = addN(neurons, "E", tau, -6.0)
                addI(inputs, portOff + i, at, 8.0)
                addS(synapses, mem[s][i], at, 6.0)
                addS(synapses, constI, at, -5.0)

                addS(synapses, at, g4, 6.0)
                addS(synapses, at, g3, 6.0)
                addS(synapses, at, g2, 6.0)
                addS(synapses, at, g0, 6.0)

                addS(synapses, xI[i], g4, -3.0)
                addS(synapses, xI[i], g3, -3.0)
                addS(synapses, xI[i], g2, -3.0)
                addS(synapses, xI[i], g0, -3.0)

        anyGe4I = addN(neurons, "I", tau, -2.0)
        anyGe3I = addN(neurons, "I", tau, -2.0)
        anyGe2I = addN(neurons, "I", tau, -2.0)
        anyGe4E = addN(neurons, "E", tau, -2.0)
        anyGe2E = addN(neurons, "E", tau, -2.0)
        multiGe0I = addN(neurons, "I", tau, -6.0)

        for s in range(4):
            addS(synapses, ge4[s], anyGe4I, 4.0)
            addS(synapses, ge3[s], anyGe3I, 4.0)
            addS(synapses, ge2[s], anyGe2I, 4.0)
            addS(synapses, ge4[s], anyGe4E, 4.0)
            addS(synapses, ge2[s], anyGe2E, 4.0)
            addS(synapses, ge0[s], multiGe0I, 4.0)

        validCtx1 = addN(neurons, "E", tau, -6.0)
        addI(inputs, 74, validCtx1, 4.0)
        addS(synapses, anyGe2E, validCtx1, 4.0)
        addS(synapses, multiGe0I, validCtx1, -8.0)

        valH = addN(neurons, "E", tau, -2.0)
        addS(synapses, anyGe4E, valH, 4.0)
        addS(synapses, validCtx1, valH, 4.0)
        validSide.append(valH)

        haE = addN(neurons, "E", tau, -2.0)
        haI = addN(neurons, "I", tau, -2.0)
        hvE = addN(neurons, "E", tau, -2.0)
        hvI = addN(neurons, "I", tau, -2.0)
        hasAppE.append(haE)
        hasAppI.append(haI)
        hasAvE.append(hvE)
        hasAvI.append(hvI)

        for s in range(4):
            wa = addN(neurons, "E", tau, -6.0)
            wv = addN(neurons, "E", tau, -6.0)

            addS(synapses, ge2[s], wa, 8.0)
            addS(synapses, ge3[s], wa, 4.0)
            addS(synapses, ge4[s], wa, 4.0)
            addS(synapses, anyGe2I, wa, -4.0)
            addS(synapses, anyGe3I, wa, -4.0)
            addS(synapses, anyGe4I, wa, -4.0)
            addS(synapses, valPos[s], wa, 4.0)

            addS(synapses, ge2[s], wv, 8.0)
            addS(synapses, ge3[s], wv, 4.0)
            addS(synapses, ge4[s], wv, 4.0)
            addS(synapses, anyGe2I, wv, -4.0)
            addS(synapses, anyGe3I, wv, -4.0)
            addS(synapses, anyGe4I, wv, -4.0)
            addS(synapses, valNeg[s], wv, 4.0)

            addS(synapses, wa, haE, 4.0)
            addS(synapses, wa, haI, 4.0)
            addS(synapses, wv, hvE, 4.0)
            addS(synapses, wv, hvI, 4.0)

    outL = addN(neurons, "E", tau, -6.0)
    outR = addN(neurons, "E", tau, -6.0)

    addS(synapses, validSide[0], outL, 3.0)
    addS(synapses, validSide[1], outL, 3.0)
    addS(synapses, hasAppE[0], outL, 3.0)
    addS(synapses, hasAvE[1], outL, 3.0)
    addS(synapses, hasAvI[0], outL, -6.0)
    addS(synapses, hasAppI[1], outL, -6.0)
    addS(synapses, constI, outL, -4.5)

    addS(synapses, validSide[0], outR, 3.0)
    addS(synapses, validSide[1], outR, 3.0)
    addS(synapses, hasAppE[1], outR, 3.0)
    addS(synapses, hasAvE[0], outR, 3.0)
    addS(synapses, hasAvI[1], outR, -6.0)
    addS(synapses, hasAppI[0], outR, -6.0)
    addS(synapses, constI, outR, -4.5)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [outL, outR],
    }