COUNT = 6

def geometry():
    jitter = np.random.uniform(-.05, .05, COUNT)
    parts = []
    for i in range(COUNT):
        w, d, h = (random.uniform(.1, .3), random.uniform(.1, .3), random.uniform(.1, .5))
        parts.append(gf.box((w, d, h), at=(-.5 + .2 * i + jitter[i], random.uniform(-.2, .2), h / 2)))
    return gf.assembly(parts)
