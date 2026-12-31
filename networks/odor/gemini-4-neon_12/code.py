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

    nRec = 36
    nSlots = 4
    nLevels = 5
    tau = 0.1

    xL = []
    xLI = []
    xR = []
    xRI = []
    for i in range(nRec):
        xL.append(addN(neurons, "E", tau, -2.0))
        xLI.append(addN(neurons, "I", tau, -2.0))
        xR.append(addN(neurons, "E", tau, -2.0))
        xRI.append(addN(neurons, "I", tau, -2.0))
    odorOnI = addN(neurons, "I", tau, -2.0)

    buf = []
    for i in range(nRec):
        buf.append(addN(neurons, "E", tau, -1.5))

    mem = []
    andL = []
    andR = []
    for s in range(nSlots):
        mRow = []
        aLRow = []
        aRRow = []
        for i in range(nRec):
            mRow.append(addN(neurons, "E", tau, -5.5))
            aLRow.append(addN(neurons, "E", tau, -4.0))
            aRRow.append(addN(neurons, "E", tau, -4.0))
        mem.append(mRow)
        andL.append(aLRow)
        andR.append(aRRow)

    matchNow = []
    bufMatch = []
    pend = []
    occ = []
    occI = []
    nextFree = []
    writeNew = []
    targetSlot = []
    for s in range(nSlots):
        matchNow.append(addN(neurons, "E", tau, -6.75))
        bufMatch.append(addN(neurons, "E", tau, -1.5))
        pend.append(addN(neurons, "E", tau, -3.0))
        occ.append(addN(neurons, "E", tau, -2.5))
        occI.append(addN(neurons, "I", tau, -2.5))
        if s == 0:
            nextFree.append(addN(neurons, "E", tau, 1.5))
        else:
            nextFree.append(addN(neurons, "E", tau, -2.5))
        writeNew.append(addN(neurons, "E", tau, -7.5))
        targetSlot.append(addN(neurons, "E", tau, -0.5))
    anyMatchI = addN(neurons, "I", tau, -0.5)

    setAppE = []
    setAppI = []
    setAveE = []
    setAveI = []
    app = []
    ave = []
    appI = []
    aveI = []
    notAppI = []
    notAveI = []
    for s in range(nSlots):
        setAppE.append(addN(neurons, "E", tau, -5.5))
        setAppI.append(addN(neurons, "I", tau, -5.5))
        setAveE.append(addN(neurons, "E", tau, -5.5))
        setAveI.append(addN(neurons, "I", tau, -5.5))
        app.append(addN(neurons, "E", tau, -2.5))
        ave.append(addN(neurons, "E", tau, -2.5))
        appI.append(addN(neurons, "I", tau, -0.5))
        aveI.append(addN(neurons, "I", tau, -0.5))
        notAppI.append(addN(neurons, "I", tau, 1.5))
        notAveI.append(addN(neurons, "I", tau, 1.5))

    slotAppL = []
    slotAveL = []
    slotAppR = []
    slotAveR = []
    for s in range(nSlots):
        rAppL = []
        rAveL = []
        rAppR = []
        rAveR = []
        for k in range(nLevels):
            b = 1.5 * k - 7.75
            rAppL.append(addN(neurons, "E", tau, b))
            rAveL.append(addN(neurons, "E", tau, b))
            rAppR.append(addN(neurons, "E", tau, b))
            rAveR.append(addN(neurons, "E", tau, b))
        slotAppL.append(rAppL)
        slotAveL.append(rAveL)
        slotAppR.append(rAppR)
        slotAveR.append(rAveR)

    appLE = []
    appLI = []
    aveLE = []
    aveLI = []
    appRE = []
    appRI = []
    aveRE = []
    aveRI = []
    for k in range(nLevels):
        if k <= 2:
            lb = -0.5
        else:
            lb = -7.75
        appLE.append(addN(neurons, "E", tau, lb))
        appLI.append(addN(neurons, "I", tau, lb))
        aveLE.append(addN(neurons, "E", tau, lb))
        aveLI.append(addN(neurons, "I", tau, lb))
        appRE.append(addN(neurons, "E", tau, lb))
        appRI.append(addN(neurons, "I", tau, lb))
        aveRE.append(addN(neurons, "E", tau, lb))
        aveRI.append(addN(neurons, "I", tau, lb))

    outL = addN(neurons, "E", tau, -0.5)
    outR = addN(neurons, "E", tau, -0.5)

    for i in range(nRec):
        addI(inputs, i, xL[i], 5.0)
        addI(inputs, i, xLI[i], 5.0)
        addI(inputs, 36 + i, xR[i], 5.0)
        addI(inputs, 36 + i, xRI[i], 5.0)
        addI(inputs, i, odorOnI, 1.0)

        addS(synapses, buf[i], buf[i], 4.0)
        addS(synapses, xL[i], buf[i], 8.0)
        addS(synapses, odorOnI, buf[i], -4.0)

    for s in range(nSlots):
        for i in range(nRec):
            addS(synapses, mem[s][i], mem[s][i], 12.0)
            addS(synapses, buf[i], mem[s][i], 4.0)
            addS(synapses, writeNew[s], mem[s][i], 4.0)

            addS(synapses, xL[i], andL[s][i], 3.0)
            addS(synapses, mem[s][i], andL[s][i], 3.0)
            addS(synapses, xR[i], andR[s][i], 3.0)
            addS(synapses, mem[s][i], andR[s][i], 3.0)

            addS(synapses, andL[s][i], matchNow[s], 1.5)

        addS(synapses, bufMatch[s], bufMatch[s], 4.0)
        addS(synapses, matchNow[s], bufMatch[s], 8.0)
        addS(synapses, odorOnI, bufMatch[s], -4.0)
        addS(synapses, bufMatch[s], anyMatchI, 2.0)

        addS(synapses, pend[s], pend[s], 8.0)
        addS(synapses, writeNew[s], pend[s], 6.0)

        addS(synapses, occ[s], occ[s], 10.0)
        addS(synapses, pend[s], occ[s], 4.0)
        addI(inputs, 72, occ[s], -6.0)
        addI(inputs, 73, occ[s], -6.0)
        addS(synapses, occ[s], occI[s], 6.0)

        if s > 0:
            addS(synapses, occ[s - 1], nextFree[s], 4.0)
        addS(synapses, occI[s], nextFree[s], -4.0)
        addS(synapses, anyMatchI, nextFree[s], -4.0)

        addS(synapses, nextFree[s], writeNew[s], 5.0)
        addI(inputs, 72, writeNew[s], 5.0)
        addI(inputs, 73, writeNew[s], 5.0)

        addS(synapses, nextFree[s], targetSlot[s], 2.0)
        addS(synapses, bufMatch[s], targetSlot[s], 2.0)

        addS(synapses, targetSlot[s], setAppE[s], 4.0)
        addI(inputs, 72, setAppE[s], 4.0)
        addS(synapses, targetSlot[s], setAppI[s], 4.0)
        addI(inputs, 72, setAppI[s], 4.0)

        addS(synapses, targetSlot[s], setAveE[s], 4.0)
        addI(inputs, 73, setAveE[s], 4.0)
        addS(synapses, targetSlot[s], setAveI[s], 4.0)
        addI(inputs, 73, setAveI[s], 4.0)

        addS(synapses, app[s], app[s], 6.0)
        addS(synapses, setAppE[s], app[s], 6.0)
        addS(synapses, setAveI[s], app[s], -6.0)

        addS(synapses, ave[s], ave[s], 6.0)
        addS(synapses, setAveE[s], ave[s], 6.0)
        addS(synapses, setAppI[s], ave[s], -6.0)

        addS(synapses, app[s], appI[s], 2.0)
        addS(synapses, ave[s], aveI[s], 2.0)
        addS(synapses, appI[s], notAppI[s], -2.0)
        addS(synapses, aveI[s], notAveI[s], -2.0)

        for k in range(nLevels):
            for i in range(nRec):
                addS(synapses, andL[s][i], slotAppL[s][k], 3.0)
                addS(synapses, xLI[i], slotAppL[s][k], -1.5)
                addS(synapses, andL[s][i], slotAveL[s][k], 3.0)
                addS(synapses, xLI[i], slotAveL[s][k], -1.5)

                addS(synapses, andR[s][i], slotAppR[s][k], 3.0)
                addS(synapses, xRI[i], slotAppR[s][k], -1.5)
                addS(synapses, andR[s][i], slotAveR[s][k], 3.0)
                addS(synapses, xRI[i], slotAveR[s][k], -1.5)

            addS(synapses, notAppI[s], slotAppL[s][k], -12.0)
            addS(synapses, notAveI[s], slotAveL[s][k], -12.0)
            addS(synapses, notAppI[s], slotAppR[s][k], -12.0)
            addS(synapses, notAveI[s], slotAveR[s][k], -12.0)

    for k in range(nLevels):
        if k <= 2:
            wOr = 2.0
        else:
            wOr = 1.75
            addI(inputs, 74, appLE[k], 7.25)
            addI(inputs, 74, appLI[k], 7.25)
            addI(inputs, 74, aveLE[k], 7.25)
            addI(inputs, 74, aveLI[k], 7.25)
            addI(inputs, 74, appRE[k], 7.25)
            addI(inputs, 74, appRI[k], 7.25)
            addI(inputs, 74, aveRE[k], 7.25)
            addI(inputs, 74, aveRI[k], 7.25)

        for s in range(nSlots):
            addS(synapses, slotAppL[s][k], appLE[k], wOr)
            addS(synapses, slotAppL[s][k], appLI[k], wOr)
            addS(synapses, slotAveL[s][k], aveLE[k], wOr)
            addS(synapses, slotAveL[s][k], aveLI[k], wOr)
            addS(synapses, slotAppR[s][k], appRE[k], wOr)
            addS(synapses, slotAppR[s][k], appRI[k], wOr)
            addS(synapses, slotAveR[s][k], aveRE[k], wOr)
            addS(synapses, slotAveR[s][k], aveRI[k], wOr)

        addS(synapses, appLE[k], outL, 1.5)
        addS(synapses, aveRE[k], outL, 1.5)
        addS(synapses, aveLI[k], outL, -1.5)
        addS(synapses, appRI[k], outL, -1.5)

        addS(synapses, appRE[k], outR, 1.5)
        addS(synapses, aveLE[k], outR, 1.5)
        addS(synapses, aveRI[k], outR, -1.5)
        addS(synapses, appLI[k], outR, -1.5)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [outL, outR],
    }
