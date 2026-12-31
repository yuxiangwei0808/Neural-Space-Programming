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
    numRec = 36
    numSlots = 4
    tau = 0.1

    xLI = []
    xRI = []
    xLR = []
    buf = []
    for i in range(numRec):
        nL = addN(neurons, "I", tau, -1.5)
        addI(inputs, i, nL, 5.0)
        xLI.append(nL)

        nR = addN(neurons, "I", tau, -1.5)
        addI(inputs, numRec + i, nR, 5.0)
        xRI.append(nR)

        nLR = addN(neurons, "E", tau, -8.0)
        addI(inputs, i, nLR, 6.0)
        addI(inputs, numRec + i, nLR, 6.0)
        xLR.append(nLR)

        nBuf = addN(neurons, "E", tau, -2.0)
        buf.append(nBuf)

    odorOnI = addN(neurons, "I", tau, -4.0)
    for i in range(numRec):
        addI(inputs, i, odorOnI, 1.0)
        addI(inputs, numRec + i, odorOnI, 1.0)

    for i in range(numRec):
        addS(synapses, buf[i], buf[i], 4.0)
        addS(synapses, odorOnI, buf[i], -8.0)
        addS(synapses, xLR[i], buf[i], 12.0)

    mem = []
    andB = []
    match = []
    occPre = []
    occ = []
    occI = []
    free = []
    sel = []
    setPosI = []
    setNegI = []
    valP = []
    valN = []

    for m in range(numSlots):
        mRow = []
        abRow = []
        for i in range(numRec):
            mRow.append(addN(neurons, "E", tau, -6.0))
            abRow.append(addN(neurons, "E", tau, -4.5))
        mem.append(mRow)
        andB.append(abRow)
        match.append(addN(neurons, "E", tau, -8.0))
        occPre.append(addN(neurons, "E", tau, -4.0))
        occ.append(addN(neurons, "E", tau, -2.0))
        occI.append(addN(neurons, "I", tau, -0.5))
        if m == 0:
            free.append(addN(neurons, "E", tau, 1.5))
        else:
            free.append(addN(neurons, "E", tau, -1.0))
        sel.append(addN(neurons, "E", tau, -1.0))
        setPosI.append(addN(neurons, "I", tau, -3.5))
        setNegI.append(addN(neurons, "I", tau, -3.5))
        valP.append(addN(neurons, "E", tau, -2.5))
        valN.append(addN(neurons, "E", tau, -2.5))

    anyMatchI = addN(neurons, "I", tau, -0.5)

    for m in range(numSlots):
        for i in range(numRec):
            addS(synapses, mem[m][i], mem[m][i], 10.0)
            addS(synapses, buf[i], mem[m][i], 2.5)
            addS(synapses, sel[m], mem[m][i], 2.5)
            addI(inputs, 72, mem[m][i], 2.5)
            addI(inputs, 73, mem[m][i], 2.5)

            addS(synapses, buf[i], andB[m][i], 3.5)
            addS(synapses, mem[m][i], andB[m][i], 3.5)
            addS(synapses, andB[m][i], match[m], 1.75)

        addS(synapses, match[m], anyMatchI, 2.0)

        addS(synapses, occPre[m], occPre[m], 8.0)
        addS(synapses, sel[m], occPre[m], 3.0)
        addI(inputs, 72, occPre[m], 3.0)
        addI(inputs, 73, occPre[m], 3.0)

        addS(synapses, occ[m], occ[m], 8.0)
        addS(synapses, occPre[m], occ[m], 3.5)
        addI(inputs, 72, occ[m], -4.0)
        addI(inputs, 73, occ[m], -4.0)

        addS(synapses, occ[m], occI[m], 2.0)

        if m == 0:
            addS(synapses, occI[0], free[0], -3.0)
        else:
            addS(synapses, occ[m - 1], free[m], 2.5)
            addS(synapses, occI[m], free[m], -3.0)

        addS(synapses, match[m], sel[m], 6.0)
        addS(synapses, free[m], sel[m], 2.5)
        addS(synapses, anyMatchI, sel[m], -3.0)

        addS(synapses, sel[m], setPosI[m], 3.0)
        addI(inputs, 72, setPosI[m], 3.0)
        addS(synapses, sel[m], setNegI[m], 3.0)
        addI(inputs, 73, setNegI[m], 3.0)

        addS(synapses, valP[m], valP[m], 5.0)
        addS(synapses, sel[m], valP[m], 1.9)
        addS(synapses, setNegI[m], valP[m], -12.0)
        addI(inputs, 72, valP[m], 1.9)

        addS(synapses, valN[m], valN[m], 5.0)
        addS(synapses, sel[m], valN[m], 1.9)
        addS(synapses, setPosI[m], valN[m], -12.0)
        addI(inputs, 73, valN[m], 1.9)

    valid = []
    posE = []
    posI = []
    negE = []
    negI = []

    for s in range(2):
        portOff = s * numRec
        if s == 0:
            xSI = xLI
        else:
            xSI = xRI

        le2 = []
        le4 = []
        le6 = []
        winPos = []
        winNeg = []

        for m in range(numSlots):
            nLe2 = addN(neurons, "E", tau, -6.5)
            nLe4 = addN(neurons, "E", tau, -2.5)
            nLe6 = addN(neurons, "E", tau, 1.5)
            le2.append(nLe2)
            le4.append(nLe4)
            le6.append(nLe6)

            for i in range(numRec):
                nAnd = addN(neurons, "E", tau, -6.0)
                addI(inputs, portOff + i, nAnd, 4.5)
                addS(synapses, mem[m][i], nAnd, 4.0)

                addS(synapses, nAnd, nLe2, 4.0)
                addS(synapses, nAnd, nLe4, 4.0)
                addS(synapses, nAnd, nLe6, 4.0)

                addS(synapses, xSI[i], nLe2, -2.0)
                addS(synapses, xSI[i], nLe4, -2.0)
                addS(synapses, xSI[i], nLe6, -2.0)

            winPos.append(addN(neurons, "E", tau, -7.5))
            winNeg.append(addN(neurons, "E", tau, -7.5))

        nAnyLe2E = addN(neurons, "E", tau, -0.5)
        nAnyLe2I = addN(neurons, "I", tau, -0.5)
        nAnyLe4E = addN(neurons, "E", tau, -0.5)
        nTwoLe6I = addN(neurons, "I", tau, -2.5)

        for m in range(numSlots):
            addS(synapses, le2[m], nAnyLe2E, 2.0)
            addS(synapses, le2[m], nAnyLe2I, 2.0)
            addS(synapses, le4[m], nAnyLe4E, 2.0)
            addS(synapses, le6[m], nTwoLe6I, 2.0)

        nValid4 = addN(neurons, "E", tau, -3.0)
        addS(synapses, nAnyLe4E, nValid4, 2.5)
        addI(inputs, 74, nValid4, 2.5)
        addS(synapses, nTwoLe6I, nValid4, -4.0)

        nValid = addN(neurons, "E", tau, -0.5)
        addS(synapses, nAnyLe2E, nValid, 2.0)
        addS(synapses, nValid4, nValid, 2.0)
        valid.append(nValid)

        nPosE = addN(neurons, "E", tau, -0.5)
        nPosI = addN(neurons, "I", tau, -0.5)
        nNegE = addN(neurons, "E", tau, -0.5)
        nNegI = addN(neurons, "I", tau, -0.5)
        posE.append(nPosE)
        posI.append(nPosI)
        negE.append(nNegE)
        negI.append(nNegI)

        for m in range(numSlots):
            addS(synapses, valP[m], winPos[m], 6.5)
            addS(synapses, le2[m], winPos[m], 4.5)
            addS(synapses, le4[m], winPos[m], 2.5)
            addS(synapses, nAnyLe2I, winPos[m], -3.0)

            addS(synapses, valN[m], winNeg[m], 6.5)
            addS(synapses, le2[m], winNeg[m], 4.5)
            addS(synapses, le4[m], winNeg[m], 2.5)
            addS(synapses, nAnyLe2I, winNeg[m], -3.0)

            addS(synapses, winPos[m], nPosE, 2.0)
            addS(synapses, winPos[m], nPosI, 2.0)
            addS(synapses, winNeg[m], nNegE, 2.0)
            addS(synapses, winNeg[m], nNegI, 2.0)

    outL = addN(neurons, "E", tau, -6.5)
    addS(synapses, valid[0], outL, 2.0)
    addS(synapses, valid[1], outL, 2.0)
    addS(synapses, posE[0], outL, 2.0)
    addS(synapses, negE[1], outL, 2.0)
    addS(synapses, negI[0], outL, -6.0)
    addS(synapses, posI[1], outL, -6.0)

    outR = addN(neurons, "E", tau, -6.5)
    addS(synapses, valid[0], outR, 2.0)
    addS(synapses, valid[1], outR, 2.0)
    addS(synapses, posE[1], outR, 2.0)
    addS(synapses, negE[0], outR, 2.0)
    addS(synapses, negI[1], outR, -6.0)
    addS(synapses, posI[0], outR, -6.0)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [outL, outR],
    }