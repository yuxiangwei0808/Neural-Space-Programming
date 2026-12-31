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

    bothE = []
    for i in range(36):
        u = addN(neurons, "E", tau, -7.5)
        bothE.append(u)
        addI(inputs, i, u, 6.0)
        addI(inputs, 36 + i, u, 6.0)

    condOnI = addN(neurons, "I", tau, -8.0)
    for i in range(36):
        addS(synapses, bothE[i], condOnI, 2.0)

    buf = []
    for i in range(36):
        u = addN(neurons, "E", tau, -3.5)
        buf.append(u)
        addS(synapses, u, u, 7.0)
        addS(synapses, bothE[i], u, 12.0)
        addS(synapses, condOnI, u, -6.0)

    ctxE = addN(neurons, "E", tau, -1.5)
    addI(inputs, 74, ctxE, 3.0)

    mem = []
    for s in range(4):
        row = []
        for i in range(36):
            u = addN(neurons, "E", tau, -6.5)
            row.append(u)
            addS(synapses, u, u, 12.0)
            addS(synapses, buf[i], u, 5.0)
        mem.append(row)

    match = []
    for s in range(4):
        u = addN(neurons, "E", tau, -3.5)
        match.append(u)
        addS(synapses, u, u, 7.0)
        addS(synapses, condOnI, u, -6.0)

    anyMatchI = addN(neurons, "I", tau, -2.0)
    for s in range(4):
        addS(synapses, match[s], anyMatchI, 4.0)

    occ = []
    occI = []
    for s in range(4):
        u = addN(neurons, "E", tau, -3.5)
        occ.append(u)
        addS(synapses, u, u, 7.0)
        ui = addN(neurons, "I", tau, -2.0)
        occI.append(ui)
        addS(synapses, u, ui, 4.0)

    alloc = []
    for s in range(4):
        b = 2.0 if s == 0 else -2.0
        a = addN(neurons, "E", tau, b)
        alloc.append(a)
        if s > 0:
            addS(synapses, occ[s - 1], a, 4.0)
        addS(synapses, occI[s], a, -4.0)
        addS(synapses, anyMatchI, a, -4.0)

    writeEn = []
    occPend = []
    occComm = []
    for s in range(4):
        we = addN(neurons, "E", tau, -7.5)
        writeEn.append(we)
        addS(synapses, alloc[s], we, 5.0)
        addI(inputs, 72, we, 5.0)
        addI(inputs, 73, we, 5.0)
        for i in range(36):
            addS(synapses, we, mem[s][i], 5.0)

        op = addN(neurons, "E", tau, -3.5)
        occPend.append(op)
        addS(synapses, op, op, 7.0)
        addS(synapses, we, op, 10.0)

        oc = addN(neurons, "E", tau, -2.0)
        occComm.append(oc)
        addS(synapses, op, oc, 4.0)
        addI(inputs, 72, oc, -8.0)
        addI(inputs, 73, oc, -8.0)
        addS(synapses, oc, occ[s], 6.0)

    target = []
    valPos = []
    valNeg = []
    for s in range(4):
        tg = addN(neurons, "E", tau, -1.5)
        target.append(tg)
        addS(synapses, alloc[s], tg, 3.0)
        addS(synapses, match[s], tg, 3.0)

        sp = addN(neurons, "E", tau, -7.5)
        addS(synapses, tg, sp, 5.0)
        addI(inputs, 72, sp, 5.0)

        cp = addN(neurons, "I", tau, -7.5)
        addS(synapses, tg, cp, 5.0)
        addI(inputs, 73, cp, 5.0)

        sn = addN(neurons, "E", tau, -7.5)
        addS(synapses, tg, sn, 5.0)
        addI(inputs, 73, sn, 5.0)

        cn = addN(neurons, "I", tau, -7.5)
        addS(synapses, tg, cn, 5.0)
        addI(inputs, 72, cn, 5.0)

        vp = addN(neurons, "E", tau, -3.5)
        valPos.append(vp)
        addS(synapses, vp, vp, 7.0)
        addS(synapses, sp, vp, 10.0)
        addS(synapses, cp, vp, -10.0)

        vn = addN(neurons, "E", tau, -3.5)
        valNeg.append(vn)
        addS(synapses, vn, vn, 7.0)
        addS(synapses, sn, vn, 10.0)
        addS(synapses, cn, vn, -10.0)

    thresholds = [2, 3, 4, 6, 8]
    sidePos = []
    sideNeg = []

    for h in range(2):
        basePort = 36 * h
        qI = []
        for i in range(36):
            u = addN(neurons, "I", tau, -2.0)
            qI.append(u)
            addI(inputs, basePort + i, u, 4.0)

        andMat = []
        for s in range(4):
            row = []
            for i in range(36):
                u = addN(neurons, "E", tau, -7.0)
                row.append(u)
                addI(inputs, basePort + i, u, 5.0)
                addS(synapses, mem[s][i], u, 5.0)
            andMat.append(row)

        dle = []
        for s in range(4):
            row = []
            for tVal in thresholds:
                u = addN(neurons, "E", tau, float(2 * tVal - 11))
                row.append(u)
                for i in range(36):
                    addS(synapses, andMat[s][i], u, 4.0)
                    addS(synapses, qI[i], u, -2.0)
            dle.append(row)

        if h == 0:
            for s in range(4):
                addS(synapses, dle[s][0], match[s], 12.0)

        winPosE = []
        winPosI = []
        winNegE = []
        winNegI = []
        for s in range(4):
            wpe = addN(neurons, "E", tau, -6.0)
            winPosE.append(wpe)
            addS(synapses, dle[s][0], wpe, 4.0)
            addS(synapses, valPos[s], wpe, 4.0)

            wpi = addN(neurons, "I", tau, -6.0)
            winPosI.append(wpi)
            addS(synapses, dle[s][0], wpi, 4.0)
            addS(synapses, valPos[s], wpi, 4.0)

            wne = addN(neurons, "E", tau, -6.0)
            winNegE.append(wne)
            addS(synapses, dle[s][0], wne, 4.0)
            addS(synapses, valNeg[s], wne, 4.0)

            wni = addN(neurons, "I", tau, -6.0)
            winNegI.append(wni)
            addS(synapses, dle[s][0], wni, 4.0)
            addS(synapses, valNeg[s], wni, 4.0)

        anyLe3I = addN(neurons, "I", tau, -2.0)
        anyLe4E = addN(neurons, "E", tau, -2.0)
        for s in range(4):
            addS(synapses, dle[s][1], anyLe3I, 4.0)
            addS(synapses, dle[s][2], anyLe4E, 4.0)

        isDist4Ctx1 = addN(neurons, "E", tau, -6.0)
        addS(synapses, anyLe4E, isDist4Ctx1, 4.0)
        addS(synapses, ctxE, isDist4Ctx1, 4.0)
        addS(synapses, anyLe3I, isDist4Ctx1, -6.0)

        caseBPos = []
        caseBNeg = []
        for tIdx in [3, 4]:
            cbP = addN(neurons, "E", tau, -8.0)
            caseBPos.append(cbP)
            cbN = addN(neurons, "E", tau, -8.0)
            caseBNeg.append(cbN)
            addS(synapses, isDist4Ctx1, cbP, 4.0)
            addS(synapses, isDist4Ctx1, cbN, 4.0)
            for s in range(4):
                vpe = addN(neurons, "E", tau, -6.0)
                addS(synapses, dle[s][tIdx], vpe, 4.0)
                addS(synapses, valPos[s], vpe, 4.0)

                vpi = addN(neurons, "I", tau, -6.0)
                addS(synapses, dle[s][tIdx], vpi, 4.0)
                addS(synapses, valPos[s], vpi, 4.0)

                vne = addN(neurons, "E", tau, -6.0)
                addS(synapses, dle[s][tIdx], vne, 4.0)
                addS(synapses, valNeg[s], vne, 4.0)

                vni = addN(neurons, "I", tau, -6.0)
                addS(synapses, dle[s][tIdx], vni, 4.0)
                addS(synapses, valNeg[s], vni, 4.0)

                addS(synapses, vpe, cbP, 3.0)
                addS(synapses, vni, cbP, -6.0)
                addS(synapses, vne, cbN, 3.0)
                addS(synapses, vpi, cbN, -6.0)

        spSide = addN(neurons, "E", tau, -2.0)
        sidePos.append(spSide)
        snSide = addN(neurons, "E", tau, -2.0)
        sideNeg.append(snSide)
        for s in range(4):
            addS(synapses, winPosE[s], spSide, 4.0)
            addS(synapses, winNegI[s], spSide, -12.0)
            addS(synapses, winNegE[s], snSide, 4.0)
            addS(synapses, winPosI[s], snSide, -12.0)
        for k in range(2):
            addS(synapses, caseBPos[k], spSide, 4.0)
            addS(synapses, caseBNeg[k], snSide, 4.0)

    outL = addN(neurons, "E", tau, -6.0)
    addS(synapses, sidePos[0], outL, 4.0)
    addS(synapses, sideNeg[1], outL, 4.0)

    outR = addN(neurons, "E", tau, -6.0)
    addS(synapses, sidePos[1], outR, 4.0)
    addS(synapses, sideNeg[0], outR, 4.0)

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [outL, outR],
    }