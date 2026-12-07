def geometry():
    hub = gf.cylinder(.4, .1, at=(0, 0, .05), segments=48)
    knobs = gf.polar(gf.cylinder(.06, .16, at=(.4, 0, .06), segments=16), 8)
    return gf.union([hub, knobs])
