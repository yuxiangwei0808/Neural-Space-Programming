def build(context):
    n = int(context['n'])
    fixed = np.asarray(context['fixed_signs'], dtype=np.int8)
    signs = np.where(fixed == 0, 1, fixed).astype(np.int8)
    interneurons = [int(i) for i in context['idx_interneurons']]
    used = np.zeros(n, dtype=np.bool_)
    tau = np.full(n, 60.0)
    leak = np.full(n, -65.0)
    theta = np.full(n, -45.0)
    beta = np.full(n, 0.8)
    gain = np.zeros(n)
    bias = np.zeros(n)

    def population(count, polarity):
        cells = []
        for cell in interneurons:
            if len(cells) < count and not used[cell] and fixed[cell] == polarity:
                cells.append(cell)
                used[cell] = True
        for cell in interneurons:
            if len(cells) < count and not used[cell] and fixed[cell] == 0:
                cells.append(cell)
                used[cell] = True
        signs[cells] = polarity
        return cells

    layout = [
        ('everL', 1), ('everR', 1),
        ('mismatch', 1), ('mismatchI', -1), ('matchI', -1),
        ('toward', 1), ('away', 1),
        ('firstL', 1), ('firstR', 1),
        ('lockL', -1), ('lockR', -1), ('defaultL', -1),
        ('antReverse', 1), ('postReverse', 1),
        ('antAccelerate', 1), ('postAccelerate', 1),
        ('reverse', 1), ('reverseI', -1), ('accelerate', 1),
        ('pinch', 1), ('arrest', 1), ('arrestI', -1),
        ('releaseI', -1),
        ('turnMemory', 1), ('turnDelay', 1),
        ('turnRelay', 1), ('turnReset', -1)
    ]
    nodes = {}
    size = len(interneurons) // len(layout)
    remainder = len(interneurons) % len(layout)
    for index, specification in enumerate(layout):
        name, polarity = specification
        nodes[name] = population(size + int(index < remainder), polarity)

    sources = []
    destinations = []
    weights = []

    def wire(src, dst, total):
        for destination in dst:
            count = len(src) - int(destination in src)
            for source in src:
                if source != destination:
                    sources.append(int(source))
                    destinations.append(int(destination))
                    weights.append(float(total) / count)

    salt = [int(i) for i in context['idx_salt']]
    anterior = [int(i) for i in context['idx_ant_touch']]
    posterior = [int(i) for i in context['idx_post_touch']]
    cue = [int(i) for i in context['idx_cue']]
    forward = [int(i) for i in context['idx_motor_fwd']]
    backward = [int(i) for i in context['idx_motor_bwd']]
    dorsal = [int(i) for i in context['idx_motor_dorsal']]
    ventral = [int(i) for i in context['idx_motor_ventral']]

    for key in ('idx_salt', 'idx_ant_touch', 'idx_post_touch', 'idx_cue'):
        cells = [int(i) for i in context[key]]
        gain[cells] = 60.0
        tau[cells] = 20.0
        leak[cells] = -65.0
        theta[cells] = -40.0
        beta[cells] = 0.8
    theta[salt] = -48.0
    beta[salt] = 0.5
    theta[salt[1]] = -52.0

    leak[forward] = -45.0
    theta[forward] = -47.0
    beta[forward] = 0.55
    tau[forward] = 80.0
    leak[backward] = -65.0
    theta[backward] = -40.0
    beta[backward] = 0.8
    tau[backward] = 60.0
    for cells in (dorsal, ventral):
        leak[cells] = -54.8
        theta[cells] = -45.0
        beta[cells] = 0.3
        tau[cells] = 60.0

    for name in ('everL', 'everR', 'firstL', 'firstR', 'arrest'):
        tau[nodes[name]] = 100.0
        wire(nodes[name], nodes[name], 1.0)
    tau[nodes['turnMemory']] = 80.0
    wire(nodes['turnMemory'], nodes['turnMemory'], 1.0)

    # Recurrent occurrence memories distinguish equal and unequal words.
    wire([cue[0]], nodes['everL'], 0.9)
    wire([cue[1]], nodes['everR'], 0.9)
    theta[nodes['mismatch']] = -42.0
    wire(nodes['everL'], nodes['mismatch'], 0.38)
    wire(nodes['everR'], nodes['mismatch'], 0.38)
    wire(nodes['mismatch'], nodes['mismatchI'], 1.0)
    leak[nodes['matchI']] = -35.0
    wire(nodes['mismatchI'], nodes['matchI'], 4.0)

    # Attraction detects smaller declines; avoidance retains its prior threshold.
    wire([salt[1]], nodes['toward'], 6.0)
    wire([salt[0]], nodes['away'], 4.0)
    wire(nodes['mismatchI'], nodes['toward'], 12.0)
    wire(nodes['matchI'], nodes['away'], 10.0)
    wire(nodes['toward'], nodes['turnMemory'], 0.9)
    wire(nodes['away'], nodes['turnMemory'], 0.9)
    wire(nodes['turnMemory'], dorsal, 0.6)

    # Weaker excitation of the delay population prolongs each recurrent turn.
    # Delayed inhibition terminates the pulse and supplies a sampling interval.
    for name in ('turnDelay', 'turnRelay', 'turnReset'):
        tau[nodes[name]] = 250.0
    leak[nodes['turnReset']] = -55.0
    wire(nodes['turnMemory'], nodes['turnDelay'], 0.42)
    wire(nodes['turnDelay'], nodes['turnRelay'], 2.0)
    wire(nodes['turnRelay'], nodes['turnReset'], 2.0)
    wire(nodes['turnReset'], nodes['turnMemory'], 4.0)

    # Cross-inhibition protects the first-letter memory from the second pulse.
    wire([cue[0]], nodes['firstL'], 0.9)
    wire([cue[1]], nodes['firstR'], 0.9)
    wire(nodes['firstL'], nodes['lockL'], 1.0)
    wire(nodes['firstR'], nodes['lockR'], 1.0)
    wire(nodes['lockL'], nodes['firstR'], 4.0)
    wire(nodes['lockR'], nodes['firstL'], 4.0)
    leak[nodes['defaultL']] = -35.0
    wire(nodes['lockR'], nodes['defaultL'], 4.0)

    # Context selects one reversal branch and one acceleration branch.
    wire(anterior, nodes['antReverse'], 0.9)
    wire(posterior, nodes['postReverse'], 0.9)
    wire(anterior, nodes['antAccelerate'], 0.9)
    wire(posterior, nodes['postAccelerate'], 0.9)
    wire(nodes['lockR'], nodes['antReverse'], 10.0)
    wire(nodes['lockR'], nodes['postAccelerate'], 10.0)
    wire(nodes['defaultL'], nodes['postReverse'], 10.0)
    wire(nodes['defaultL'], nodes['antAccelerate'], 10.0)

    wire(nodes['antReverse'], nodes['reverse'], 1.0)
    wire(nodes['postReverse'], nodes['reverse'], 1.0)
    wire(nodes['reverse'], nodes['reverseI'], 1.0)
    wire(nodes['reverse'], backward, 3.0)
    wire(nodes['reverseI'], forward, 4.0)
    wire(nodes['antAccelerate'], nodes['accelerate'], 1.0)
    wire(nodes['postAccelerate'], nodes['accelerate'], 1.0)
    wire(nodes['accelerate'], forward, 1.0)

    # Touch coincidence sets a persistent arrest; cue coincidence clears it.
    theta[nodes['pinch']] = -42.0
    wire(anterior, nodes['pinch'], 0.38)
    wire(posterior, nodes['pinch'], 0.38)
    wire(nodes['pinch'], nodes['arrest'], 0.9)
    wire(nodes['arrest'], nodes['arrestI'], 1.0)
    wire(nodes['arrestI'], forward, 4.0)
    wire(nodes['arrestI'], backward, 6.0)
    theta[nodes['releaseI']] = -42.0
    wire([cue[0]], nodes['releaseI'], 0.38)
    wire([cue[1]], nodes['releaseI'], 0.38)
    wire(nodes['releaseI'], nodes['arrest'], 4.0)

    groups = [
        {'family': 'B1', 'cells': nodes['everL']},
        {'family': 'B1', 'cells': nodes['everR']},
        {'family': 'B2', 'cells': nodes['antReverse']},
        {'family': 'B2', 'cells': nodes['postReverse']},
        {'family': 'B3', 'cells': nodes['pinch']},
        {'family': 'B3', 'cells': nodes['arrest']},
        {'family': 'B4', 'cells': nodes['antAccelerate']},
        {'family': 'B4', 'cells': nodes['postAccelerate']}
    ]
    return {
        'parameters': {
            'tau_m': tau,
            'e_leak': leak,
            'theta': theta,
            'beta': beta,
            'input_gain': gain,
            'bias': bias
        },
        'signs': signs,
        'chem_sources': np.asarray(sources, dtype=np.int32),
        'chem_destinations': np.asarray(destinations, dtype=np.int32),
        'chem_weights': np.asarray(weights, dtype=np.float64),
        'gap_u': np.zeros(0, dtype=np.int32),
        'gap_v': np.zeros(0, dtype=np.int32),
        'gap_weights': np.zeros(0, dtype=np.float64),
        'groups': groups
    }
