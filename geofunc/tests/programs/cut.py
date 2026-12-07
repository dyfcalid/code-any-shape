PLATE = (1, .7, .2)

def geometry():
    plate = gf.box(PLATE, at=(0, 0, .1))
    return gf.cut(plate, [gf.cylinder(.18, .4, at=(.2, 0, .1)),
        gf.box((.25, .25, .4), at=(-.25, .1, .1))])
