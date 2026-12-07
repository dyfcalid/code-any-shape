def geometry():
    lens = gf.intersect([gf.box((.8, .8, .8)),
        gf.sphere(.5)])
    capsule = gf.hull([gf.sphere(.12, at=[(0, 0, -.25), (0, 0, .25)], segments=24, rings=12)])
    return gf.assembly([lens,
        gf.place(capsule, at=(.8, 0, 0))])
