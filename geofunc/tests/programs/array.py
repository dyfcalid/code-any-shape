STEP = .2

def geometry():
    plate = gf.box((1, .5, .1), at=(0, 0, .05))
    ribs = gf.array(gf.box((.04, .4, .15), at=(-.4, 0, .15)), 5, (STEP, 0, 0))
    return gf.union([plate, ribs])
