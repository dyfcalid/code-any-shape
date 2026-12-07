def geometry():
    return gf.union([gf.box((1, .3, .2), at=(0, 0, .1)),
        gf.cylinder(.12, .6, at=(0, 0, .3), segments=32),
        gf.sphere(.2, at=(.35, 0, .2))])
