def geometry():
    ring = gf.place(gf.torus(.3, .08), rotation=(math.pi / 2, 0, 0))
    return gf.assembly([ring,
        gf.icosphere(.15),
        gf.cone(.2, .05, .3, at=(.6, 0, 0), segments=24),
        gf.sphere(.12, at=(-.6, 0, 0), scale=(1, 1, 1.5))])
