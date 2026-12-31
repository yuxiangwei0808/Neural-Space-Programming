def addn(neurons, ntype, tau, bias):
    idx = len(neurons)
    neurons.append({"type": ntype, "tau": tau, "bias": bias})
    return idx


def build():
    neurons = []
    synapses = []
    inputs = []

    li = []
    ri = []
    for i in range(36):
        li.append(addn(neurons, "I", 0.1, -1.5))
        ri.append(addn(neurons, "I", 0.1, -1.5))

    idle1 = addn(neurons, "E", 0.35, 1.0)
    clearbuf = addn(neurons, "I", 0.1, -7.6)
    odortimer = addn(neurons, "E", 0.33, -0.5)
    noodori = addn(neurons, "I", 0.1, 1.0)
    selanyi = addn(neurons, "I", 0.1, -2.5)
    odorready = addn(neurons, "E", 0.1, -8.0)

    buf = []
    for i in range(36):
        buf.append(addn(neurons, "E", 0.1, -3.0))

    mem = []
    occ = []
    occi = []
    vp = []
    vm = []
    exactmatch = []
    firstfree = []
    sel = []
    writeen = []
    writeapp = []
    writeavs = []
    resetapp = []
    resetavs = []
    pl = []
    pr = []

    for s in range(4):
        mslot = []
        plslot = []
        prslot = []
        for i in range(36):
            mslot.append(addn(neurons, "E", 0.1, -3.0))
            plslot.append(addn(neurons, "E", 0.1, -7.0))
            prslot.append(addn(neurons, "E", 0.1, -7.0))
        mem.append(mslot)
        pl.append(plslot)
        pr.append(prslot)
        occ.append(addn(neurons, "E", 0.1, -3.0))
        occi.append(addn(neurons, "I", 0.1, -1.0))
        vp.append(addn(neurons, "E", 0.1, -2.0))
        vm.append(addn(neurons, "E", 0.1, -2.0))
        exactmatch.append(addn(neurons, "E", 0.1, -7.5))
        firstfree.append(addn(neurons, "E", 0.1, 1.0 - 2.0 * s))
        sel.append(addn(neurons, "E", 0.1, -3.0))
        writeen.append(addn(neurons, "E", 0.1, -5.0))
        writeapp.append(addn(neurons, "E", 0.1, -5.0))
        writeavs.append(addn(neurons, "E", 0.1, -5.0))
        resetapp.append(addn(neurons, "I", 0.1, -5.0))
        resetavs.append(addn(neurons, "I", 0.1, -5.0))

    anyexacti = addn(neurons, "I", 0.1, -1.0)

    near = []
    nearappe = []
    nearappi = []
    nearavse = []
    nearavsi = []
    nearbiases = [-8.0, -4.0, -4.0]
    for side in range(2):
        nside = []
        ae1 = []
        ai1 = []
        ve1 = []
        vi1 = []
        for ridx in range(3):
            nrad = []
            ae2 = []
            ai2 = []
            ve2 = []
            vi2 = []
            for s in range(4):
                nrad.append(addn(neurons, "E", 0.1, nearbiases[ridx]))
                ae2.append(addn(neurons, "E", 0.1, -4.5))
                ai2.append(addn(neurons, "I", 0.1, -4.5))
                ve2.append(addn(neurons, "E", 0.1, -4.5))
                vi2.append(addn(neurons, "I", 0.1, -4.5))
            nside.append(nrad)
            ae1.append(ae2)
            ai1.append(ai2)
            ve1.append(ve2)
            vi1.append(vi2)
        near.append(nside)
        nearappe.append(ae1)
        nearappi.append(ai1)
        nearavse.append(ve1)
        nearavsi.append(vi1)

    strongapp = []
    strongavs = []
    ctx6app = []
    ctx6avs = []
    ctx8app = []
    ctx8avs = []
    sideapp = []
    sideavs = []
    for side in range(2):
        strongapp.append(addn(neurons, "E", 0.1, -1.5))
        strongavs.append(addn(neurons, "E", 0.1, -1.5))
        ctx6app.append(addn(neurons, "E", 0.1, -7.5))
        ctx6avs.append(addn(neurons, "E", 0.1, -7.5))
        ctx8app.append(addn(neurons, "E", 0.1, -7.5))
        ctx8avs.append(addn(neurons, "E", 0.1, -7.5))
        sideapp.append(addn(neurons, "E", 0.1, -1.5))
        sideavs.append(addn(neurons, "E", 0.1, -1.5))

    outl = addn(neurons, "E", 0.1, -4.5)
    outr = addn(neurons, "E", 0.1, -4.5)

    for i in range(36):
        inputs.append([i, li[i], 4.0])
        inputs.append([36 + i, ri[i], 4.0])
        inputs.append([i, odortimer, 0.5])
        inputs.append([i, noodori, -0.5])
        inputs.append([i, buf[i], 5.5])
        synapses.append([buf[i], buf[i], 6.0])
        synapses.append([clearbuf, buf[i], -8.0])

    for p in range(72):
        inputs.append([p, idle1, -4.0])
        inputs.append([p, clearbuf, -4.0])
    for p in [72, 73]:
        inputs.append([p, idle1, -12.0])
        inputs.append([p, clearbuf, -12.0])
        inputs.append([p, odorready, -12.0])

    synapses.append([idle1, clearbuf, 10.0])
    synapses.append([odortimer, odorready, 10.0])
    synapses.append([noodori, odorready, -6.0])
    synapses.append([selanyi, odorready, -10.0])

    for s in range(4):
        synapses.append([sel[s], selanyi, 4.0])
        synapses.append([exactmatch[s], anyexacti, 6.0])

        synapses.append([occ[s], occ[s], 6.0])
        synapses.append([writeen[s], occ[s], 6.0])
        synapses.append([occ[s], occi[s], 4.0])

        synapses.append([vp[s], vp[s], 4.0])
        synapses.append([writeapp[s], vp[s], 5.0])
        synapses.append([resetapp[s], vp[s], -6.0])

        synapses.append([vm[s], vm[s], 4.0])
        synapses.append([writeavs[s], vm[s], 5.0])
        synapses.append([resetavs[s], vm[s], -6.0])

        for j in range(s):
            synapses.append([occ[j], firstfree[s], 2.0])
        synapses.append([occi[s], firstfree[s], -6.0])
        synapses.append([anyexacti, firstfree[s], -6.0])

        synapses.append([sel[s], sel[s], 6.0])
        synapses.append([odorready, sel[s], 2.5])
        synapses.append([exactmatch[s], sel[s], 2.5])
        synapses.append([firstfree[s], sel[s], 2.5])
        synapses.append([clearbuf, sel[s], -8.0])

        synapses.append([sel[s], writeen[s], 4.0])
        inputs.append([72, writeen[s], 4.0])
        inputs.append([73, writeen[s], 4.0])

        synapses.append([sel[s], writeapp[s], 4.0])
        inputs.append([72, writeapp[s], 4.0])

        synapses.append([sel[s], writeavs[s], 4.0])
        inputs.append([73, writeavs[s], 4.0])

        synapses.append([sel[s], resetapp[s], 4.0])
        inputs.append([73, resetapp[s], 4.0])

        synapses.append([sel[s], resetavs[s], 4.0])
        inputs.append([72, resetavs[s], 4.0])

        for i in range(36):
            synapses.append([mem[s][i], mem[s][i], 6.0])
            synapses.append([buf[i], mem[s][i], 2.2])
            synapses.append([writeen[s], mem[s][i], 2.2])

            inputs.append([i, pl[s][i], 5.0])
            synapses.append([mem[s][i], pl[s][i], 4.5])

            inputs.append([36 + i, pr[s][i], 5.0])
            synapses.append([mem[s][i], pr[s][i], 4.5])

            synapses.append([pl[s][i], exactmatch[s], 1.5])

    psides = [pl, pr]
    xisides = [li, ri]
    wplist = [4.8, 5.0, 5.0]
    wxlist = [-2.4, -2.5, -2.5]
    wolist = [0.0, 5.25, 10.25]

    for side in range(2):
        for ridx in range(3):
            wp = wplist[ridx]
            wx = wxlist[ridx]
            wo = wolist[ridx]
            for s in range(4):
                ndst = near[side][ridx][s]
                for i in range(36):
                    synapses.append([psides[side][s][i], ndst, wp])
                    synapses.append([xisides[side][i], ndst, wx])
                if wo > 0.0:
                    synapses.append([occ[s], ndst, wo])

                synapses.append([ndst, nearappe[side][ridx][s], 3.0])
                synapses.append([vp[s], nearappe[side][ridx][s], 3.0])

                synapses.append([ndst, nearappi[side][ridx][s], 3.0])
                synapses.append([vp[s], nearappi[side][ridx][s], 3.0])

                synapses.append([ndst, nearavse[side][ridx][s], 3.0])
                synapses.append([vm[s], nearavse[side][ridx][s], 3.0])

                synapses.append([ndst, nearavsi[side][ridx][s], 3.0])
                synapses.append([vm[s], nearavsi[side][ridx][s], 3.0])

        inputs.append([74, ctx6app[side], 3.0])
        inputs.append([74, ctx6avs[side], 3.0])
        inputs.append([74, ctx8app[side], 3.0])
        inputs.append([74, ctx8avs[side], 3.0])

        for s in range(4):
            synapses.append([nearappe[side][0][s], strongapp[side], 3.0])
            synapses.append([nearavsi[side][0][s], strongapp[side], -10.0])

            synapses.append([nearavse[side][0][s], strongavs[side], 3.0])
            synapses.append([nearappi[side][0][s], strongavs[side], -10.0])

            synapses.append([nearappe[side][1][s], ctx6app[side], 3.0])
            synapses.append([nearavsi[side][1][s], ctx6app[side], -10.0])

            synapses.append([nearavse[side][1][s], ctx6avs[side], 3.0])
            synapses.append([nearappi[side][1][s], ctx6avs[side], -10.0])

            synapses.append([nearappe[side][2][s], ctx8app[side], 3.0])
            synapses.append([nearavsi[side][2][s], ctx8app[side], -10.0])

            synapses.append([nearavse[side][2][s], ctx8avs[side], 3.0])
            synapses.append([nearappi[side][2][s], ctx8avs[side], -10.0])

        synapses.append([strongapp[side], sideapp[side], 3.0])
        synapses.append([ctx6app[side], sideapp[side], 3.0])
        synapses.append([ctx8app[side], sideapp[side], 3.0])

        synapses.append([strongavs[side], sideavs[side], 3.0])
        synapses.append([ctx6avs[side], sideavs[side], 3.0])
        synapses.append([ctx8avs[side], sideavs[side], 3.0])

    synapses.append([sideapp[0], outl, 3.0])
    synapses.append([sideavs[1], outl, 3.0])

    synapses.append([sideapp[1], outr, 3.0])
    synapses.append([sideavs[0], outr, 3.0])

    return {
        "neurons": neurons,
        "synapses": synapses,
        "inputs": inputs,
        "outputs": [outl, outr],
    }