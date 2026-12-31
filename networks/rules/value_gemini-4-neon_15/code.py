def addn(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx


def build():
    neurons = []
    synapses = []
    inputs = []

    le = []
    li = []
    re = []
    ri = []
    for i in range(36):
        nle = addn(neurons, "E", 0.1, -1.5)
        nli = addn(neurons, "I", 0.1, -1.5)
        nre = addn(neurons, "E", 0.1, -1.5)
        nri = addn(neurons, "I", 0.1, -1.5)
        le.append(nle)
        li.append(nli)
        re.append(nre)
        ri.append(nri)
        inputs.append([i, nle, 4.0])
        inputs.append([i, nli, 4.0])
        inputs.append([36 + i, nre, 4.0])
        inputs.append([36 + i, nri, 4.0])

    xiAll = [li, ri]

    odorSide = [addn(neurons, "E", 0.1, -0.5), addn(neurons, "E", 0.1, -0.5)]
    for i in range(36):
        inputs.append([i, odorSide[0], 1.0])
        inputs.append([36 + i, odorSide[1], 1.0])

    blank1 = addn(neurons, "E", 0.25, 1.0)
    blank2 = addn(neurons, "E", 0.25, -0.5)
    rstTimeout = addn(neurons, "E", 0.1, -4.8)
    rstI = addn(neurons, "I", 0.1, -0.5)
    synapses.append([blank1, blank2, 1.5])
    synapses.append([blank2, rstTimeout, 10.0])
    synapses.append([rstTimeout, rstI, 2.0])
    for p in range(74):
        inputs.append([p, blank1, -12.0])
        inputs.append([p, blank2, -12.0])
        inputs.append([p, rstTimeout, -12.0])
        inputs.append([p, rstI, -12.0])

    tr = []
    for i in range(36):
        nt = addn(neurons, "E", 0.1, -2.5)
        tr.append(nt)
        synapses.append([nt, nt, 6.0])
        synapses.append([le[i], nt, 2.0])
        synapses.append([re[i], nt, 2.0])
        synapses.append([rstI, nt, -10.0])

    mem = []
    for s in range(4):
        row = []
        for i in range(36):
            nm = addn(neurons, "E", 0.1, -2.5)
            row.append(nm)
            synapses.append([nm, nm, 6.0])
            synapses.append([tr[i], nm, 2.0])
        mem.append(row)

    full = []
    mdrive = []
    vapp = []
    vav = []

    anyMatchI = addn(neurons, "I", 0.1, -0.5)

    for s in range(4):
        nfp = addn(neurons, "E", 0.1, -2.5)
        nfg = addn(neurons, "E", 0.1, -1.5)
        nf = addn(neurons, "E", 0.1, -2.5)
        nfi = addn(neurons, "I", 0.1, -0.5)
        full.append(nf)
        synapses.append([nfp, nfp, 6.0])
        synapses.append([nfp, nfg, 3.0])
        inputs.append([72, nfg, -12.0])
        inputs.append([73, nfg, -12.0])
        synapses.append([nf, nf, 6.0])
        synapses.append([nfg, nf, 6.0])
        synapses.append([nf, nfi, 2.0])

        if s == 0:
            nnx = addn(neurons, "E", 0.1, 1.5)
            synapses.append([nfi, nnx, -4.0])
        else:
            nnx = addn(neurons, "E", 0.1, -1.5)
            synapses.append([full[s - 1], nnx, 3.0])
            synapses.append([nfi, nnx, -6.0])

        nmd = addn(neurons, "E", 0.1, -7.6)
        nma = addn(neurons, "E", 0.1, -2.5)
        mdrive.append(nmd)
        synapses.append([nma, nma, 6.0])
        synapses.append([nmd, nma, 4.0])
        synapses.append([rstI, nma, -10.0])
        synapses.append([nma, anyMatchI, 2.0])

        nsel = addn(neurons, "E", 0.1, -1.5)
        synapses.append([nma, nsel, 10.0])
        synapses.append([nnx, nsel, 3.0])
        synapses.append([anyMatchI, nsel, -6.0])

        nwp = addn(neurons, "E", 0.1, -7.5)
        synapses.append([nnx, nwp, 5.0])
        synapses.append([anyMatchI, nwp, -10.0])
        inputs.append([72, nwp, 5.0])
        inputs.append([73, nwp, 5.0])
        synapses.append([nwp, nfp, 6.0])
        for i in range(36):
            synapses.append([nwp, mem[s][i], 2.0])

        nwae = addn(neurons, "E", 0.1, -6.0)
        nwai = addn(neurons, "I", 0.1, -6.0)
        nwve = addn(neurons, "E", 0.1, -6.0)
        nwvi = addn(neurons, "I", 0.1, -6.0)
        synapses.append([nsel, nwae, 4.0])
        synapses.append([nsel, nwai, 4.0])
        synapses.append([nsel, nwve, 4.0])
        synapses.append([nsel, nwvi, 4.0])
        inputs.append([72, nwae, 4.0])
        inputs.append([72, nwai, 4.0])
        inputs.append([73, nwve, 4.0])
        inputs.append([73, nwvi, 4.0])

        nvp = addn(neurons, "E", 0.1, -2.5)
        nvv = addn(neurons, "E", 0.1, -2.5)
        vapp.append(nvp)
        vav.append(nvv)
        synapses.append([nvp, nvp, 6.0])
        synapses.append([nwae, nvp, 6.0])
        synapses.append([nwvi, nvp, -10.0])
        synapses.append([nvv, nvv, 6.0])
        synapses.append([nwve, nvv, 6.0])
        synapses.append([nwai, nvv, -10.0])

    inv6 = 1.0 / 6.0
    keAll = []
    valApp = []
    valAv = []

    for side in range(2):
        offset = 36 * side
        keSide = []
        kiSide = []
        closeSide = []

        for s in range(4):
            nke = addn(neurons, "E", 0.1, 0.0)
            nki = addn(neurons, "I", 0.1, 0.0)
            ncl = addn(neurons, "E", 0.1, -6.0)
            keSide.append(nke)
            kiSide.append(nki)
            closeSide.append(ncl)

            for i in range(36):
                na = addn(neurons, "E", 0.1, -7.5)
                inputs.append([offset + i, na, 5.0])
                synapses.append([mem[s][i], na, 6.0])
                synapses.append([na, nke, inv6])
                synapses.append([na, nki, inv6])
                synapses.append([na, ncl, 4.0])
                synapses.append([xiAll[side][i], ncl, -2.0])

        keAll.append(keSide)

        oppApp = []
        oppAv = []
        for t in range(4):
            oaRow = []
            ovRow = []
            for s in range(4):
                if t == s:
                    oaRow.append(-1)
                    ovRow.append(-1)
                else:
                    nge = addn(neurons, "E", 0.1, 1.5)
                    synapses.append([keSide[t], nge, 12.0])
                    synapses.append([kiSide[s], nge, -12.0])

                    noa = addn(neurons, "I", 0.1, -7.5)
                    synapses.append([vav[t], noa, 3.0])
                    synapses.append([vapp[s], noa, 3.0])
                    synapses.append([nge, noa, 3.0])

                    nov = addn(neurons, "I", 0.1, -7.5)
                    synapses.append([vapp[t], nov, 3.0])
                    synapses.append([vav[s], nov, 3.0])
                    synapses.append([nge, nov, 3.0])

                    oaRow.append(noa)
                    ovRow.append(nov)
            oppApp.append(oaRow)
            oppAv.append(ovRow)

        nva = addn(neurons, "E", 0.1, -1.0)
        nvvOut = addn(neurons, "E", 0.1, -1.0)
        valApp.append(nva)
        valAv.append(nvvOut)

        nwa = addn(neurons, "E", 0.1, -7.5)
        nwv = addn(neurons, "E", 0.1, -7.5)
        inputs.append([74, nwa, 3.0])
        inputs.append([74, nwv, 3.0])
        synapses.append([full[3], nwa, 3.0])
        synapses.append([full[3], nwv, 3.0])
        synapses.append([odorSide[side], nwa, 3.0])
        synapses.append([odorSide[side], nwv, 3.0])
        synapses.append([nwa, nva, 3.0])
        synapses.append([nwv, nvvOut, 3.0])

        for s in range(4):
            nsa = addn(neurons, "E", 0.1, -7.5)
            nsv = addn(neurons, "E", 0.1, -7.5)
            synapses.append([vapp[s], nsa, 3.0])
            synapses.append([closeSide[s], nsa, 3.0])
            synapses.append([full[3], nsa, 3.0])
            synapses.append([vav[s], nsv, 3.0])
            synapses.append([closeSide[s], nsv, 3.0])
            synapses.append([full[3], nsv, 3.0])
            synapses.append([nsa, nva, 3.0])
            synapses.append([nsv, nvvOut, 3.0])

            for t in range(4):
                if t != s:
                    synapses.append([oppApp[t][s], nsa, -3.0])
                    synapses.append([oppAv[t][s], nsv, -3.0])
                    synapses.append([oppApp[t][s], nwa, -3.0])
                    synapses.append([oppAv[t][s], nwv, -3.0])

    for s in range(4):
        synapses.append([keAll[0][s], mdrive[s], 4.5])
        synapses.append([keAll[1][s], mdrive[s], 4.5])

    outL = addn(neurons, "E", 0.1, -4.5)
    outR = addn(neurons, "E", 0.1, -4.5)
    synapses.append([valApp[0], outL, 3.0])
    synapses.append([valAv[1], outL, 3.0])
    synapses.append([valApp[1], outR, 3.0])
    synapses.append([valAv[0], outR, 3.0])

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [outL, outR],
    }