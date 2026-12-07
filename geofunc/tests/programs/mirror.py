def geometry():
    half = gf.solid([gf.polygon([(.05, 0), (.5, 0), (.5, .2), (.2, .5), (.05, .5)])], .2)
    return gf.assembly([half,
        gf.mirror(half, plane='X', keep=False)])
