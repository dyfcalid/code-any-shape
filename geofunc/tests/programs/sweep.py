def geometry():
    path = gf.qbezier((-.5, 0, 0), (0, .5, .2), (.5, 0, 0), segments=12)
    return gf.sweep(path,
        gf.circle(.05, segments=12), caps=True)
