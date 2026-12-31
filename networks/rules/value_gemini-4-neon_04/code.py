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
    nSlot = 4

    iOdor = addN(neurons, "I", 0.1, -0.5)
    for p in range(72):
        addI(inputs, p, iOdor, 1.0)

    eCond = []
    buf = []
    for i in range(nRec):
        ec = addN(neurons, "E", 0.15, -5.0)
        addI(inputs, i, ec, 4.0)
        addI(inputs, nRec + i, ec, 4.0)
        eCond.append(ec)

        bi = addN(neurons, "E", 0.1, -2.0)
        addS(synapses, bi, bi, 4.0)
        addS(synapses, ec, bi, 9.0)
        addS(synapses, iOdor, bi, -4.0)
        buf.append(bi)

    xL = []
    xR = []
    for i in range(nRec):
        xl = addN(neurons, "E", 0.1, -2.0)
        addI(inputs, i, xl, 6.0)
        xL.append(xl)

        xr = addN(neurons, "E", 0.1, -2.0)
        addI(inputs, nRec + i, xr, 6.0)
        xR.append(xr)

    mem = []
    oMaster = []
    oSlave = []
    ioSlave = []
    firstEmpty = []
    aBuf = []
    match = []
    target = []
    iSetApp = []
    iSetAv = []
    vPos = []
    vNeg = []
    feBiases = [1.5, -1.5, -4.5, -7.5]

    for m in range(nSlot):
        mRow = []
        abRow = []
        for i in range(nRec):
            mRow.append(addN(neurons, "E", 0.1, -5.8))
            abRow.append(addN(neurons, "E", 0.1, -3.5))
        mem.append(mRow)
        aBuf.append(abRow)
        oMaster.append(addN(neurons, "E", 0.1, -3.5))
        oSlave.append(addN(neurons, "E", 0.1, -2.5))
        ioSlave.append(addN(neurons, "I", 0.1, -0.5))
        firstEmpty.append(addN(neurons, "E", 0.1, feBiases[m]))
        match.append(addN(neurons, "E", 0.1, -7.6))
        target.append(addN(neurons, "E", 0.1, -1.0))
        iSetApp.append(addN(neurons, "I", 0.1, -3.5))
        iSetAv.append(addN(neurons, "I", 0.1, -3.5))
        vPos.append(addN(neurons, "E", 0.1, -3.5))
        vNeg.append(addN(neurons, "E", 0.1, -3.5))

    iAnyMatch = addN(neurons, "I", 0.1, -0.5)

    for m in range(nSlot):
        for i in range(nRec):
            mi = mem[m][i]
            addS(synapses, mi, mi, 10.0)
            addS(synapses, target[m], mi, 2.5)
            addS(synapses, buf[i], mi, 2.5)
            addI(inputs, 72, mi, 2.5)
            addI(inputs, 73, mi, 2.5)

            abi = aBuf[m][i]
            addS(synapses, buf[i], abi, 2.5)
            addS(synapses, mi, abi, 2.5)
            addS(synapses, abi, match[m], 1.15)

        addS(synapses, oMaster[m], oMaster[m], 8.0)
        addS(synapses, target[m], oMaster[m], 2.5)
        addI(inputs, 72, oMaster[m], 2.5)
        addI(inputs, 73, oMaster[m], 2.5)

        addS(synapses, oSlave[m], oSlave[m], 6.0)
        addS(synapses, oMaster[m], oSlave[m], 4.0)
        addI(inputs, 72, oSlave[m], -5.0)
        addI(inputs, 73, oSlave[m], -5.0)

        addS(synapses, oSlave[m], ioSlave[m], 2.0)

        for prev in range(m):
            addS(synapses, oSlave[prev], firstEmpty[m], 3.0)
        addS(synapses, ioSlave[m], firstEmpty[m], -3.0)

        addS(synapses, oSlave[m], match[m], 1.9)
        addS(synapses, match[m], iAnyMatch, 2.0)

        addS(synapses, match[m], target[m], 6.0)
        addS(synapses, firstEmpty[m], target[m], 2.5)
        addS(synapses, iAnyMatch, target[m], -3.5)

        addS(synapses, target[m], iSetApp[m], 2.5)
        addI(inputs, 72, iSetApp[m], 2.5)

        addS(synapses, target[m], iSetAv[m], 2.5)
        addI(inputs, 73, iSetAv[m], 2.5)

        addS(synapses, vPos[m], vPos[m], 5.0)
        addS(synapses, target[m], vPos[m], 2.5)
        addS(synapses, iSetAv[m], vPos[m], -12.0)
        addI(inputs, 72, vPos[m], 2.5)

        addS(synapses, vNeg[m], vNeg[m], 5.0)
        addS(synapses, target[m], vNeg[m], 2.5)
        addS(synapses, iSetApp[m], vNeg[m], -12.0)
        addI(inputs, 73, vNeg[m], 2.5)

    xSides = [xL, xR]
    thetaBiases = [-6.5, -2.5, 1.5, 5.5]
    sideApp = []
    sideAv = []

    for side in range(2):
        xVec = xSides[side]
        iCard = []
        for c in range(4):
            ic = addN(neurons, "I", 0.1, 0.0)
            for i in range(nRec):
                addS(synapses, xVec[i], ic, 0.05)
            iCard.append(ic)

        aSide = []
        for m in range(nSlot):
            aRow = []
            for i in range(nRec):
                ai = addN(neurons, "E", 0.1, -1.08)
                addS(synapses, xVec[i], ai, 1.05)
                addS(synapses, mem[m][i], ai, 1.05)
                aRow.append(ai)
            aSide.append(aRow)

        dvPosE = []
        dvNegE = []
        dvPosI = []
        dvNegI = []

        for tIdx in range(4):
            tb = thetaBiases[tIdx]
            peRow = []
            neRow = []
            piRow = []
            niRow = []
            for m in range(nSlot):
                dm = addN(neurons, "E", 0.1, tb)
                for i in range(nRec):
                    addS(synapses, aSide[m][i], dm, 4.0)
                for c in range(4):
                    addS(synapses, iCard[c], dm, -10.0)

                pe = addN(neurons, "E", 0.1, -5.5)
                addS(synapses, dm, pe, 3.5)
                addS(synapses, vPos[m], pe, 3.5)
                peRow.append(pe)

                ne = addN(neurons, "E", 0.1, -5.5)
                addS(synapses, dm, ne, 3.5)
                addS(synapses, vNeg[m], ne, 3.5)
                neRow.append(ne)

                if tIdx != 1:
                    pi = addN(neurons, "I", 0.1, -5.5)
                    addS(synapses, dm, pi, 3.5)
                    addS(synapses, vPos[m], pi, 3.5)
                    piRow.append(pi)

                    ni = addN(neurons, "I", 0.1, -5.5)
                    addS(synapses, dm, ni, 3.5)
                    addS(synapses, vNeg[m], ni, 3.5)
                    niRow.append(ni)

            dvPosE.append(peRow)
            dvNegE.append(neRow)
            dvPosI.append(piRow)
            dvNegI.append(niRow)

        closeApp = addN(neurons, "E", 0.1, -1.5)
        closeAv = addN(neurons, "E", 0.1, -1.5)
        for m in range(nSlot):
            addS(synapses, dvPosE[0][m], closeApp, 4.0)
            addS(synapses, dvNegI[0][m], closeApp, -8.0)
            addS(synapses, dvNegE[0][m], closeAv, 4.0)
            addS(synapses, dvPosI[0][m], closeAv, -8.0)

        topApp6 = addN(neurons, "E", 0.1, -7.8)
        addI(inputs, 74, topApp6, 3.9)
        topApp8 = addN(neurons, "E", 0.1, -7.8)
        addI(inputs, 74, topApp8, 3.9)
        topAv6 = addN(neurons, "E", 0.1, -7.8)
        addI(inputs, 74, topAv6, 3.9)
        topAv8 = addN(neurons, "E", 0.1, -7.8)
        addI(inputs, 74, topAv8, 3.9)

        for m in range(nSlot):
            addS(synapses, dvPosE[1][m], topApp6, 1.7)
            addS(synapses, dvPosE[2][m], topApp6, 1.7)
            addS(synapses, dvNegI[2][m], topApp6, -5.0)

            addS(synapses, dvPosE[1][m], topApp8, 1.7)
            addS(synapses, dvPosE[3][m], topApp8, 1.7)
            addS(synapses, dvNegI[3][m], topApp8, -5.0)

            addS(synapses, dvNegE[1][m], topAv6, 1.7)
            addS(synapses, dvNegE[2][m], topAv6, 1.7)
            addS(synapses, dvPosI[2][m], topAv6, -5.0)

            addS(synapses, dvNegE[1][m], topAv8, 1.7)
            addS(synapses, dvNegE[3][m], topAv8, 1.7)
            addS(synapses, dvPosI[3][m], topAv8, -5.0)

        sApp = addN(neurons, "E", 0.1, -0.3)
        addS(synapses, closeApp, sApp, 3.0)
        addS(synapses, topApp6, sApp, 3.0)
        addS(synapses, topApp8, sApp, 3.0)
        sideApp.append(sApp)

        sAv = addN(neurons, "E", 0.1, -0.3)
        addS(synapses, closeAv, sAv, 3.0)
        addS(synapses, topAv6, sAv, 3.0)
        addS(synapses, topAv8, sAv, 3.0)
        sideAv.append(sAv)

    outL = addN(neurons, "E", 0.1, -3.5)
    addS(synapses, sideApp[0], outL, 3.0)
    addS(synapses, sideAv[1], outL, 3.0)

    outR = addN(neurons, "E", 0.1, -3.5)
    addS(synapses, sideApp[1], outR, 3.0)
    addS(synapses, sideAv[0], outR, 3.0)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [outL, outR],
    }